//! A Type 1 font program and its glyphs' charstrings.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    pixl_engine::pdf_fuzz::type1(data);
});
