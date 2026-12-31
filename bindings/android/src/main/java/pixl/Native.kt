package pixl

import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/** `pixl_jni.c`, function for function. A `Long` is a pointer; 0 is null. */
internal object Native {
    init {
        System.loadLibrary("pixl_jni")
    }

    @JvmStatic external fun call(names: Array<ByteArray>, request: ByteArray, objects: LongArray): Long
    @JvmStatic external fun replyOk(reply: Long): Boolean
    @JvmStatic external fun replyJson(reply: Long): ByteArray
    @JvmStatic external fun replyCount(reply: Long): Int
    @JvmStatic external fun replyName(reply: Long, i: Int): ByteArray
    @JvmStatic external fun replyObject(reply: Long, i: Int): Long
    @JvmStatic external fun replyFree(reply: Long)

    @JvmStatic external fun objectFromBytes(data: ByteArray): Long
    @JvmStatic external fun objectFromFloats(data: FloatArray): Long
    @JvmStatic external fun objectByteCount(obj: Long): Long
    @JvmStatic external fun objectFloatCount(obj: Long): Long
    @JvmStatic external fun readBytes(obj: Long, from: Long, into: ByteArray): Boolean
    @JvmStatic external fun readFloats(obj: Long, from: Long, into: FloatArray): Boolean
    @JvmStatic external fun cancel(obj: Long): Boolean
    @JvmStatic external fun progress(obj: Long, into: LongArray): Boolean
    @JvmStatic external fun objectFree(obj: Long)

    @JvmStatic external fun programTake(obj: Long): Long
    @JvmStatic external fun programFree(program: Long)
    @JvmStatic external fun playerNew(program: Long): Long
    @JvmStatic external fun playerFree(player: Long)
    @JvmStatic external fun playerPlay(player: Long)
    @JvmStatic external fun playerStop(player: Long)
    @JvmStatic external fun playerSeek(player: Long, at: Long)
    @JvmStatic external fun playerLoop(player: Long, start: Long, end: Long): Boolean
    @JvmStatic external fun playerClearLoop(player: Long)
    @JvmStatic external fun playerPosition(player: Long): Long
    @JvmStatic external fun playerLatency(player: Long): Long
    @JvmStatic external fun playerChannels(player: Long): Int
    @JvmStatic external fun playerSwap(player: Long, program: Long, fade: Int): Long
    @JvmStatic external fun playerRetired(player: Long): Long
    @JvmStatic external fun playerProcess(
        player: Long,
        input: FloatBuffer?,
        inputChannels: Int,
        events: ByteBuffer,
        eventCount: Int,
        output: FloatBuffer,
        frames: Int,
    ): Boolean
}

/**
 * A native pointer, freed once: when it has been closed and the last use that
 * began before that is over.
 */
internal class Handle(private val raw: Long, private val free: (Long) -> Unit) : AutoCloseable {
    /** The owner's hold and one for each use; at 0 it is freed. */
    private val holds = AtomicInteger(1)
    private val closed = AtomicBoolean()

    /** The pointer, held until [release]. */
    fun hold(): Long {
        while (true) {
            val n = holds.get()
            check(n > 0 && !closed.get()) { "closed" }
            if (holds.compareAndSet(n, n + 1)) return raw
        }
    }

    fun release() {
        if (holds.decrementAndGet() == 0) free(raw)
    }

    inline fun <R> use(block: (Long) -> R): R {
        val raw = hold()
        try {
            return block(raw)
        } finally {
            release()
        }
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) release()
    }
}
