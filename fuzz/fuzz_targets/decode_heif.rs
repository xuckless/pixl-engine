//! A heif file through `probe` and `convert`: the decoder, the metadata and
//! colour readers, and for a file with a gain map its readers and the
//! applied rendition. See `pixl_engine_fuzz::probe_and_convert`.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::InputFormat;

fuzz_target!(|data: &[u8]| {
    pixl_engine_fuzz::probe_and_convert(data, InputFormat::Heif);
});
