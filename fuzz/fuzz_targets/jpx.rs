//! A JPEG 2000 file or codestream through the decoder itself.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    pixl_engine::pdf_fuzz::jpx(data);
});
