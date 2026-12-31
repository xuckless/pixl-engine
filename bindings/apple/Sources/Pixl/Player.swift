import PixlC

/// A compiled program between threads. Make it and let it go off the audio
/// thread.
public final class PixlProgram: @unchecked Sendable {
    fileprivate var raw: OpaquePointer?

    /// The program inside the object the call `compile_audio` made, once;
    /// `nil` when it is gone.
    public init?(_ object: PixlObject) {
        guard let raw = pixl_program_take(object.raw) else { return nil }
        self.raw = raw
    }

    deinit { pixl_program_free(raw) }
}

/// Plays programs block by block. One thread at a time uses it; `raw` is what
/// an audio thread calls the C functions of `pixl.h` with, since a Swift class
/// may retain, lock or allocate there. Let it go once that thread has stopped.
public final class PixlPlayer: @unchecked Sendable {
    public let raw: OpaquePointer

    /// Takes `program`: stopped, at frame 0. `nil` when it was already taken.
    public init?(_ program: PixlProgram) {
        guard let raw = pixl_player_new(program.raw) else { return nil }
        program.raw = nil
        self.raw = raw
    }

    deinit { pixl_player_free(raw) }

    /// The next `frames` frames, interleaved: for playing off the audio
    /// thread. `events` are frames into the block.
    public func process(frames: Int, events: [PixlEvent] = []) -> [Float] {
        let count = frames * Int(pixl_player_channels(raw))
        return [Float](unsafeUninitializedCapacity: count) { out, made in
            out.initialize(repeating: 0)
            _ = pixl_player_process(raw, nil, 0, events, events.count, out.baseAddress, frames)
            made = count
        }
    }
}
