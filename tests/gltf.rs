//! `graph_from_gltf`: what it refuses, names in `skipped` and shares.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value as Json, json};

use pixl_engine::PixlError;
use pixl_engine::graph::lower::gltf::{GltfAnimation, GltfFile, GltfImport, graph_from_gltf};
use pixl_engine::graph::{Rect, Uid};

/// Vertices of the one buffer (all at the origin), then the indices 0, 1, 2.
const VERTICES: usize = 3000;

fn file() -> Json {
    let at = VERTICES * 12;
    json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"uri": "b", "byteLength": at + 6}],
        "bufferViews": [
            {"buffer": 0, "byteLength": at},
            {"buffer": 0, "byteOffset": at, "byteLength": 6}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": VERTICES, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ]
    })
}

fn import(file: &Json, animation: GltfAnimation) -> Result<GltfImport, PixlError> {
    let mut bytes = vec![0u8; VERTICES * 12];
    bytes.extend([0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()));
    let external = HashMap::from([("b".to_string(), bytes)]);
    let json = file.to_string();
    graph_from_gltf(
        GltfFile::Json {
            json: json.as_bytes(),
            external: &external,
        },
        Rect::new(0, 0, 8, 8),
        animation,
        Uid(1),
        None,
    )
}

/// `file()` with a textured material on its primitive.
fn textured(sampler: Json) -> Json {
    let mut f = file();
    f["meshes"][0]["primitives"][0]["material"] = json!(0);
    f["materials"] = json!([{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]);
    f["textures"] = json!([{"source": 0, "sampler": 0}]);
    f["samplers"] = json!([sampler]);
    f
}

fn with_material(material: Json) -> Json {
    let mut f = file();
    f["meshes"][0]["primitives"][0]["material"] = json!(0);
    f["materials"] = json!([material]);
    f
}

fn with_targets(targets: Vec<Json>) -> Json {
    let mut f = file();
    f["meshes"][0]["primitives"][0]["targets"] = Json::Array(targets);
    f
}

#[test]
fn an_invalid_or_amplifying_file_is_refused_by_field() {
    let mut signed = file();
    signed["accessors"][1]["componentType"] = json!(5122);
    let mut step = file();
    step["animations"] = json!([{
        "samplers": [{"input": 0, "output": 0, "interpolation": "step"}],
        "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
    }]);
    for (file, animation, want) in [
        (signed, GltfAnimation::None, "accessors[1].componentType"),
        (
            step,
            GltfAnimation::Index(0),
            "animations[0].samplers[0].interpolation",
        ),
        (
            textured(json!({"wrapS": 1})),
            GltfAnimation::None,
            "samplers[0].wrapS",
        ),
        (
            textured(json!({"magFilter": 1})),
            GltfAnimation::None,
            "samplers[0].magFilter",
        ),
        (
            with_material(json!({"pbrMetallicRoughness": {"baseColorFactor": [-1, 0, 0, 1]}})),
            GltfAnimation::None,
            "materials[0].pbrMetallicRoughness.baseColorFactor",
        ),
        (
            with_material(json!({"emissiveFactor": [0, -1, 0]})),
            GltfAnimation::None,
            "materials[0].emissiveFactor",
        ),
        (
            with_targets(vec![json!({})]),
            GltfAnimation::None,
            "meshes[0].primitives[0].targets[0]",
        ),
        // 3000 vertices × 20 000 targets × 24 bytes is past 1 GiB.
        (
            with_targets(vec![json!({"POSITION": 0}); 20_000]),
            GltfAnimation::None,
            "meshes[0].primitives[0].targets",
        ),
    ] {
        match import(&file, animation) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
            other => panic!("{want}: {:?}", other.map(|i| i.skipped)),
        }
    }
}

#[test]
fn unread_morph_attributes_are_named() {
    let file = with_targets(vec![json!({"TANGENT": 0, "TEXCOORD_0": 0})]);
    let skipped = import(&file, GltfAnimation::None).unwrap().skipped;
    for name in ["TANGENT", "TEXCOORD_0"] {
        let line = format!("meshes[0].primitives[0].targets[0].{name}: not read");
        assert!(skipped.contains(&line), "{skipped:?}");
    }
}

#[test]
fn primitives_of_the_same_accessors_share_their_triangles() {
    let mut file = file();
    let one = file["meshes"][0]["primitives"][0].clone();
    file["meshes"][0]["primitives"] = json!([one, one]);
    let meshes = import(&file, GltfAnimation::None).unwrap().meshes;
    assert!(Arc::ptr_eq(
        &meshes["mesh0/primitive0"],
        &meshes["mesh0/primitive1"]
    ));
}
