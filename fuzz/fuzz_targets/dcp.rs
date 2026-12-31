//! A `.dcp` camera profile through `read_camera_profile`: the TIFF IFD
//! reader and every table it parses.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::read_camera_profile;

fuzz_target!(|data: &[u8]| {
    let _ = read_camera_profile(data.to_vec());
});
