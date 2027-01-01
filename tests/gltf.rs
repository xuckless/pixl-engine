//! `graph_from_gltf`: what it refuses, names in `skipped` and shares.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value as Json, json};

use pixl_engine::PixlError;
use pixl_engine::graph::lower::gltf::{GltfAnimation, GltfFile, GltfImport, graph_from_gltf};
use pixl_engine::graph::nodes::scene::TextureInput;
use pixl_engine::graph::value::{CoordinateSet, Shading};
use pixl_engine::graph::{NodeKind, Rect, Uid};

/// Vertices of the one buffer (all at the origin), then the indices 0, 1, 2.
const VERTICES: usize = 3000;

/// A 2 × 2 RGB PNG.
const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGNITEpOSU1jSM/IzMrOAQAhDwTPLXuBOAAAAABJRU5ErkJggg==";

fn file() -> Json {
    let at = VERTICES * 12;
    json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        // "s" is a sparse accessor's: indices 1, 2, 2, 3000 and two vectors.
        "buffers": [{"uri": "b", "byteLength": at + 6}, {"uri": "s", "byteLength": 32}],
        "bufferViews": [
            {"buffer": 0, "byteLength": at},
            {"buffer": 0, "byteOffset": at, "byteLength": 6},
            {"buffer": 1, "byteLength": 8},
            {"buffer": 1, "byteOffset": 8, "byteLength": 24}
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
    let mut sparse: Vec<u8> = [1u16, 2, 2, 3000]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    sparse.extend(
        [1f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes()),
    );
    let external = HashMap::from([("b".to_string(), bytes), ("s".to_string(), sparse)]);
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
    f["images"] = json!([{"uri": PNG}]);
    f["samplers"] = json!([sampler]);
    f
}

/// `file()` with two positions stated sparsely, the indices from byte `from`.
fn sparse(count: usize, from: usize) -> Json {
    let mut f = file();
    f["accessors"][0]["sparse"] = json!({
        "count": count,
        "indices": {"bufferView": 2, "byteOffset": from, "componentType": 5123},
        "values": {"bufferView": 3}
    });
    f
}

/// `sparse(2, 0)` with `value` at `pointer`.
fn bad_sparse(pointer: &str, key: &str, value: Json) -> Json {
    let mut f = sparse(2, 0);
    let part = f.pointer_mut(pointer).expect("a part of the file");
    part[key] = value;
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
            sparse(0, 0),
            GltfAnimation::None,
            "accessors[0].sparse.count",
        ),
        (
            sparse(VERTICES + 1, 0),
            GltfAnimation::None,
            "accessors[0].sparse.count",
        ),
        // Indices 2, 2: not increasing.
        (
            sparse(2, 2),
            GltfAnimation::None,
            "accessors[0].sparse.indices",
        ),
        // Indices 2, 3000: past the accessor.
        (
            sparse(2, 4),
            GltfAnimation::None,
            "accessors[0].sparse.indices",
        ),
        // Past the view.
        (
            sparse(2, 6),
            GltfAnimation::None,
            "accessors[0].sparse.indices",
        ),
        (
            bad_sparse("/accessors/0/sparse/indices", "componentType", json!(5122)),
            GltfAnimation::None,
            "accessors[0].sparse.indices.componentType",
        ),
        (
            bad_sparse("/accessors/0/sparse/indices", "bufferView", json!(9)),
            GltfAnimation::None,
            "accessors[0].sparse.indices.bufferView",
        ),
        (
            bad_sparse("/accessors/0/sparse/values", "byteOffset", json!(8)),
            GltfAnimation::None,
            "accessors[0].sparse.values",
        ),
        (
            bad_sparse("/bufferViews/2", "byteStride", json!(4)),
            GltfAnimation::None,
            "bufferViews[2].byteStride",
        ),
        (
            with_material(
                json!({"extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": -1}}}),
            ),
            GltfAnimation::None,
            "materials[0].extensions.KHR_materials_emissive_strength.emissiveStrength",
        ),
        (
            {
                let mut f = textured(json!({}));
                f["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] =
                    json!(1);
                f
            },
            GltfAnimation::None,
            "meshes[0].primitives[0].material.base_colour_texture",
        ),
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

/// Sparse elements stand over the dense ones, or over zeros with no view.
#[test]
fn a_sparse_accessor_moves_the_vertices_it_names() {
    let mut over_zeros = sparse(2, 0);
    over_zeros["accessors"][0]
        .as_object_mut()
        .expect("an accessor")
        .remove("bufferView");
    for file in [sparse(2, 0), over_zeros] {
        let meshes = import(&file, GltfAnimation::None).unwrap().meshes;
        // The triangle 0, 1, 2, flat: a vertex a corner.
        assert_eq!(
            meshes["mesh0/primitive0"].positions,
            [[0.0; 3], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        );
    }
}

/// `KHR_texture_transform` (its `texCoord` over the reference's) and
/// `KHR_materials_emissive_strength` as the material states them.
#[test]
fn a_texture_transform_and_an_emissive_strength_reach_the_material() {
    let mut file = textured(json!({}));
    file["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = json!(2);
    file["accessors"]
        .as_array_mut()
        .expect("accessors")
        .push(json!({"bufferView": 0, "componentType": 5126, "count": VERTICES, "type": "VEC2"}));
    file["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = json!({
        "index": 0,
        "extensions": {"KHR_texture_transform": {
            "offset": [0, 1], "rotation": std::f64::consts::FRAC_PI_2, "scale": [0.5, 0.5],
            "texCoord": 1
        }}
    });
    file["materials"][0]["normalTexture"] = json!({"index": 0, "texCoord": 2});
    // White is white in either set of primaries.
    file["materials"][0]["emissiveFactor"] = json!([1, 1, 1]);
    file["materials"][0]["extensions"] =
        json!({"KHR_materials_emissive_strength": {"emissiveStrength": 4}});
    let import = import(&file, GltfAnimation::None).unwrap();
    assert_eq!(
        import.skipped,
        [
            "materials[0].normalTexture: texCoord 2 (only TEXCOORD_0 and TEXCOORD_1 are read); untextured"
        ]
    );
    let material = import
        .graph
        .nodes
        .iter()
        .find_map(|n| {
            let NodeKind::SceneMesh(m) = &*n.kind else {
                return None;
            };
            Some(&m.material)
        })
        .expect("a mesh");
    let TextureInput::Port { sampler } = material.base_colour_texture else {
        panic!("untextured");
    };
    let read = sampler.coordinates;
    assert_eq!(read.set, CoordinateSet::Second);
    assert_eq!((read.offset, read.scale), ([0.0, 1.0], [0.5, 0.5]));
    assert!(
        (read.rotate_degrees - 90.0).abs() < 1e-4,
        "{}",
        read.rotate_degrees
    );
    let Shading::MetallicRoughness { emissive, .. } = material.shading else {
        panic!("unlit");
    };
    assert!(
        emissive.iter().all(|c| (c - 4.0).abs() < 1e-4),
        "{emissive:?}"
    );
}
