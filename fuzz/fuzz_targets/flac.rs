//! A FLAC file: its metadata, a seek and every block, whole and in part.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::pixl_audio::flac::decode;

/// Samples a decode may hold.
const MOST: u64 = 1 << 22;

fuzz_target!(|data: &[u8]| {
    let Ok(whole) = decode(data, None, MOST) else {
        // A damaged end must not hide the seek from the fuzzer.
        let _ = decode(data, Some(100..200), MOST);
        return;
    };
    let frames = whole.pcm.frames() as u64;
    if frames > 2 {
        let part = decode(data, Some(1..frames - 1), MOST).expect("a part of a sound file");
        let ch = usize::from(whole.pcm.channels);
        assert!(part.pcm.samples == whole.pcm.samples[ch..whole.pcm.samples.len() - ch]);
    }
});
