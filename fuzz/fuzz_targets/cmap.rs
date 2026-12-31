//! An embedded CMap, and the codes it splits a string into.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    pixl_engine::pdf_fuzz::cmap(data);
});
