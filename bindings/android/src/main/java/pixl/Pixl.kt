package pixl

import org.json.JSONObject
import org.json.JSONTokener

/** A refusal or a failure, in the engine's own words. */
class PixlException(
    /** The `PixlError` variant: `InvalidRequest`, `Cancelled` and so on. */
    val code: String,
    message: String,
    /** The variant with its fields. */
    val detail: JSONObject,
) : Exception(message) {
    /** The request field an `InvalidRequest` names. */
    val field: String?
        get() = detail.optJSONObject("InvalidRequest")?.optString("field")
}

/**
 * One thing that is not JSON: a file's bytes, samples, a graph, a font, a model,
 * a GPU session, a cache. Its memory goes when it is closed and the last call
 * using it is over; nothing else frees it. Any number of threads may use it.
 */
class PixlObject internal constructor(raw: Long) : AutoCloseable {
    internal val handle = Handle(raw, Native::objectFree)

    /** A file, or raw samples; copied. */
    constructor(data: ByteArray) : this(Native.objectFromBytes(data))

    /** A sound's samples; copied. */
    constructor(samples: FloatArray) : this(Native.objectFromFloats(samples))

    /** The bytes of a bytes object; null for another kind. */
    val byteCount: Long? get() = handle.use { Native.objectByteCount(it) }.takeIf { it >= 0 }

    /** The samples of a floats object; null for another kind. */
    val floatCount: Long? get() = handle.use { Native.objectFloatCount(it) }.takeIf { it >= 0 }

    /** Copies bytes into all of `into`, from the `from`-th on. */
    fun read(into: ByteArray, from: Long = 0) =
        require(handle.use { Native.readBytes(it, from, into) }) { "holds no such bytes" }

    /**
     * Copies samples into all of `into`, from the `from`-th on. A picture may
     * be larger than an app's Java heap: read it in parts.
     */
    fun read(into: FloatArray, from: Long = 0) =
        require(handle.use { Native.readFloats(it, from, into) }) { "holds no such samples" }

    /**
     * Asks the calls holding this cancel token to stop. `false` for another kind
     * of object.
     */
    fun cancel(): Boolean = handle.use { Native.cancel(it) }

    /** The steps those calls have done, and all they have laid out. */
    val progress: Pair<Long, Long>?
        get() {
            val both = LongArray(2)
            return if (handle.use { Native.progress(it, both) }) both[0] to both[1] else null
        }

    override fun close() = handle.close()
}

/**
 * What a call made: its report (`JSONObject`, `JSONArray`, a string, a number,
 * a Boolean or `JSONObject.NULL`), and objects under the names the next call
 * takes. Closing it closes them.
 */
class PixlReply(val report: Any, val objects: Map<String, PixlObject>) : AutoCloseable {
    override fun close() = objects.values.forEach { it.close() }
}

object Pixl {
    /**
     * Makes one of the engine's calls (docs/engine/bindings.md) on this thread,
     * to its end: keep it off the main one. To stop it, attach a `cancel` object
     * (the call `cancel` makes one) and call [PixlObject.cancel] on that.
     */
    fun call(
        name: String,
        request: JSONObject = JSONObject(),
        objects: Map<String, PixlObject> = emptyMap(),
    ): PixlReply {
        val given = objects.entries.toList()
        val names = (listOf(name) + given.map { it.key }).map {
            require(Char(0) !in it) { "a name with a zero in it" }
            it.encodeToByteArray()
        }
        val held = ArrayList<Handle>(given.size)
        try {
            val raws = LongArray(given.size) { i ->
                val handle = given[i].value.handle
                val raw = handle.hold()
                held.add(handle)
                raw
            }
            return open(Native.call(names.toTypedArray(), request.toString().encodeToByteArray(), raws))
        } finally {
            held.forEach { it.release() }
        }
    }

    private fun open(reply: Long): PixlReply {
        try {
            val report = JSONTokener(Native.replyJson(reply).decodeToString()).nextValue()
            if (!Native.replyOk(reply)) {
                val e = report as JSONObject
                throw PixlException(e.getString("code"), e.getString("message"), e.optJSONObject("detail") ?: JSONObject())
            }
            val objects = (0 until Native.replyCount(reply)).associate { i ->
                Native.replyName(reply, i).decodeToString() to PixlObject(Native.replyObject(reply, i))
            }
            return PixlReply(report, objects)
        } finally {
            Native.replyFree(reply)
        }
    }
}
