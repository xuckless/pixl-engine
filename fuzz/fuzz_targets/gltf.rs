//! A glTF scene through `graph_from_gltf`: the `.gltf` JSON and the `.glb`
//! container, accessors, skins, one animation and the embedded pictures. No
//! pixels are rendered.

#![no_main]

use std::collections::HashMap;

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::lower::gltf::{graph_from_gltf, GltfAnimation, GltfFile};
use pixl_engine::graph::{Rect, Uid};
use pixl_engine_fuzz::LIMITS;

fuzz_target!(|data: &[u8]| {
    let external = HashMap::new();
    let file = if data.starts_with(b"glTF") {
        GltfFile::Binary(data)
    } else {
        GltfFile::Json {
            json: data,
            external: &external,
        }
    };
    let _ = graph_from_gltf(
        file,
        Rect::new(0, 0, 64, 64),
        GltfAnimation::Index(0),
        Uid(0),
        Some(&LIMITS),
    );
});
