//! `probe` on any bytes: for a RAW, LibRaw's container parse and PIXL's
//! reading of what it states (levels, matrices, EXIF, previews listed), or
//! PIXL's own DNG walker. No photosite is decoded, so it runs fast.
#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::{probe, Source};

fuzz_target!(|data: &[u8]| {
    let _ = probe(Source::Bytes(data.to_vec()));
});
