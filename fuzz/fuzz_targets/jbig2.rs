//! A JBIG2 image's segments through the decoder itself.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    pixl_engine::pdf_fuzz::jbig2(data);
});
