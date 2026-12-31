//! PIXL's EXIF reader and metadata writer on any bytes: the input is the
//! payload of a JPEG APP1 `Exif\0\0` segment, wrapped in a tiny valid JPEG and
//! run through `probe` and `convert` with every metadata block carried.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::{convert, probe, InputFormat, Source};

/// A tiny 8-bit 4:2:0 JPEG, used only as the container around the fuzzed EXIF
/// segment.
const JPEG: &[u8] = include_bytes!("../parser-seeds/jpeg/tiny.jpg");
/// APP1 length (2) + `Exif\0\0` (6) leaves this much of a 65535-byte segment.
const MAX_EXIF: usize = 65535 - 2 - 6;

fuzz_target!(|data: &[u8]| {
    let n = data.len().min(MAX_EXIF);
    let mut file = Vec::with_capacity(JPEG.len() + 4 + 6 + n);
    file.extend_from_slice(&JPEG[..2]); // SOI
    file.extend_from_slice(&[0xFF, 0xE1]);
    file.extend_from_slice(&((2 + 6 + n) as u16).to_be_bytes());
    file.extend_from_slice(b"Exif\0\0");
    file.extend_from_slice(&data[..n]);
    file.extend_from_slice(&JPEG[2..]);
    let _ = probe(Source::Bytes(file.clone()));
    let _ = convert(pixl_engine_fuzz::request(&file, InputFormat::Jpeg));
});
