package pixl

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicLong

/** A compiled program between threads. Make and close it off the audio thread. */
class PixlProgram internal constructor(pointer: Long) : AutoCloseable {
    /** 0 once a player has it or it is closed. */
    private val raw = AtomicLong(pointer)

    /** The program inside the object the call `compile_audio` made, once. */
    constructor(made: PixlObject) : this(made.handle.use { Native.programTake(it) }) {
        require(raw.get() != 0L) { "holds no program, or it was taken" }
    }

    internal fun take(): Long = raw.getAndSet(0).also { check(it != 0L) { "the program was taken or closed" } }

    internal fun giveBack(program: Long) = raw.set(program)

    override fun close() = Native.programFree(raw.getAndSet(0))
}

/** A block's notes, up to `capacity` of them, written without allocating. */
class PixlEvents(private val capacity: Int) {
    internal val packed: ByteBuffer =
        ByteBuffer.allocateDirect(capacity * SIZE).order(ByteOrder.nativeOrder())
    var count = 0
        private set

    fun clear() {
        count = 0
    }

    /** `key` down `at` frames into the block, at `velocity` above 0 and at most 1. */
    fun noteOn(at: Int, channel: Int, key: Int, velocity: Float) = add(at, 0, velocity, channel, key)

    fun noteOff(at: Int, channel: Int, key: Int) = add(at, 1, 0f, channel, key)

    /** Every note of `channel` moved by `semitones`. */
    fun bend(at: Int, channel: Int, semitones: Float) = add(at, 2, semitones, channel, 0)

    /** Every note of `channel` released. */
    fun allOff(at: Int, channel: Int) = add(at, 3, 0f, channel, 0)

    /** A `PixlEvent` of `pixl.h`, whose layout `pixl_jni.c` asserts. */
    private fun add(at: Int, kind: Int, value: Float, channel: Int, key: Int) {
        check(count < capacity) { "more events than it holds" }
        require(at >= 0) { "at" }
        require(channel in 0..255 && key in 0..255) { "channel and key are 0..255" }
        val start = count * SIZE
        packed.putInt(start, at).putInt(start + 4, kind).putFloat(start + 8, value)
        packed.put(start + 12, channel.toByte()).put(start + 13, key.toByte())
        count += 1
    }

    private companion object {
        const val SIZE = 16
    }
}

/**
 * Plays programs block by block. One thread at a time uses it; close it once
 * that thread has stopped. No function here waits or takes a lock, but a Java
 * thread can be paused by the garbage collector: keep a few blocks ahead, or call
 * `pixl.h` from an AAudio callback of your own.
 */
class PixlPlayer(program: PixlProgram) : AutoCloseable {
    private val handle = Handle(Native.playerNew(program.take()), Native::playerFree)
    private val noEvents = PixlEvents(1)

    /** The samples of a frame. */
    val channels: Int = handle.use { Native.playerChannels(it) }

    /** The next frame to play. */
    val position: Long get() = handle.use { Native.playerPosition(it) }

    /** Frames the sound comes out late by. */
    val latency: Long get() = handle.use { Native.playerLatency(it) }

    fun play() = handle.use { Native.playerPlay(it) }

    fun stop() = handle.use { Native.playerStop(it) }

    fun seek(frame: Long) = handle.use { Native.playerSeek(it, frame) }

    /** Plays `frames` over and over once its end is reached; null plays on. */
    fun loop(frames: LongRange?) = handle.use {
        if (frames == null) {
            Native.playerClearLoop(it)
        } else {
            require(Native.playerLoop(it, frames.first, frames.last + 1)) { "an empty loop" }
        }
    }

    /**
     * Plays `program` from the next block, fading over `fade` frames. `false`,
     * and `program` still the caller's, while the last swap fades or its program
     * was not collected ([retired]), or when the rate or the channels differ.
     */
    fun swap(program: PixlProgram, fade: Int): Boolean {
        require(fade >= 0) { "fade" }
        val refused = handle.use { Native.playerSwap(it, program.take(), fade) }
        if (refused != 0L) program.giveBack(refused)
        return refused == 0L
    }

    /** The program the last swap replaced, once faded out, to close on another thread. */
    fun retired(): PixlProgram? {
        val old = handle.use { Native.playerRetired(it) }
        return if (old == 0L) null else PixlProgram(old)
    }

    /**
     * The next `frames` frames into `output` from its start, interleaved by
     * [channels]; `input` is as many frames of `inputChannels`. The buffers are
     * direct, in the machine's byte order, and large enough.
     */
    fun process(
        output: FloatBuffer,
        frames: Int,
        events: PixlEvents = noEvents,
        input: FloatBuffer? = null,
        inputChannels: Int = 0,
    ) {
        val order = ByteOrder.nativeOrder()
        require(output.order() == order && (input == null || input.order() == order)) { "byte order" }
        val made = handle.use {
            Native.playerProcess(it, input, inputChannels, events.packed, events.count, output, frames)
        }
        require(made) { "a buffer that is not direct or too small, more than 1024 events, or a value out of range" }
    }

    override fun close() = handle.close()
}
