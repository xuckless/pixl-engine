//! Scenes and deep pictures through the public graph API: closed forms.

#[path = "common/graph.rs"]
mod graph;

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value as Json, json};

use pixl_engine::graph::nodes::pixel_source::{CallerPixels, PixelSamples};
use pixl_engine::graph::value::{MeshGeometry, MorphTarget, SceneContent, SkinVertex};
use pixl_engine::graph::{
    Graph, ImageValue, Input, Node, NodeKind, Output, Placement, Rect, RenderCache, RenderRequest,
    RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{Limits, PathOp, PixlError, Rational, Threads, Time, VectorPath};

const SIDE: u32 = 48;

fn node(uid: u64, kind: Json, edges: &[(&str, u64)]) -> Node {
    Node {
        uid: Uid(uid.into()),
        name: format!("n{uid}"),
        kind: serde_json::from_value::<NodeKind>(kind.clone())
            .unwrap_or_else(|e| panic!("{kind}: {e}"))
            .into(),
        curves: Vec::new(),
        inputs: edges
            .iter()
            .map(|(port, from)| Input {
                port: (*port).into(),
                from: Uid((*from).into()),
            })
            .collect(),
    }
}

fn request(
    nodes: &[Node],
    of: u64,
    mesh: Option<MeshGeometry>,
    limits: Option<Limits>,
) -> RenderRequest {
    RenderRequest {
        graph: Arc::new(Graph {
            nodes: nodes.to_vec(),
            outputs: vec![Output {
                name: "image".into(),
                from: Uid(of.into()),
            }],
        }),
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(3),
        limits,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: Default::default(),
            plugins: Default::default(),
            frame_sources: Default::default(),
            audio_sources: Default::default(),
            files: Default::default(),
            model_sessions: Vec::new(),
            fonts: Default::default(),
            gpu_frames: Default::default(),
            meshes: mesh
                .into_iter()
                .map(|m| ("mesh".to_string(), Arc::new(m)))
                .collect(),
            pixels: Default::default(),
        },
    }
}

/// Node `of`'s picture; `mesh` is `Resources::meshes["mesh"]`.
fn picture(nodes: &[Node], of: u64, mesh: Option<MeshGeometry>) -> Arc<ImageValue> {
    let report = render(request(nodes, of, mesh, None)).unwrap();
    match &report.outputs[0].1 {
        Value::Image(i) => i.clone(),
        other => panic!("expected an image, got {other:?}"),
    }
}

fn samples(i: &ImageValue) -> (Vec<f32>, Vec<f32>) {
    (
        i.rgb.cpu().unwrap().to_vec(),
        i.alpha.as_ref().unwrap().cpu().unwrap().to_vec(),
    )
}

fn colour() -> Json {
    json!({"headroom_nits": 10000.0, "referred": "Display", "unbounded": true})
}

fn pose(uid: u64, translate: [f64; 3], rotate: [f64; 3]) -> Node {
    node(
        uid,
        json!({"Transform3": {"translate": translate, "rotate": rotate,
            "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
        &[],
    )
}

/// An orthographic camera at the origin looking along −Z, four units high.
fn camera(uid: u64, at: u64) -> Node {
    camera_over(uid, at, SIDE)
}

/// That camera, its frame `side` pixels across.
fn camera_over(uid: u64, at: u64, side: u32) -> Node {
    node(
        uid,
        json!({"Camera": {"projection": {"Orthographic": {"height": 4.0, "depth": "Unclipped"}},
            "depth_of_field": "Off", "frame": {"x": 0, "y": 0, "width": side, "height": side}}}),
        &[("transform", at)],
    )
}

fn material(shading: Json, alpha: f32) -> Json {
    json!({"base_colour": [0.8, 0.6, 0.4], "alpha": alpha,
        "base_colour_texture": "Untextured",
        "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
            "occlusion": "Untextured", "emissive": "Untextured"},
        "shading": shading,
        "alpha_mode": if alpha < 1.0 { "Blend" } else { "Opaque" }, "faces": "Both"})
}

fn matt() -> Json {
    json!({"MetallicRoughness": {"metallic": 0.0, "roughness": 1.0, "emissive": [0.0, 0.0, 0.0]}})
}

fn mesh(uid: u64, geometry: Json, material: Json, at: u64) -> Node {
    node(
        uid,
        json!({"SceneMesh": {"geometry": geometry, "morph": [], "skin": "AsBound",
            "material": material}}),
        &[("transform", at)],
    )
}

fn scene_render(uid: u64, scene: u64, camera: u64, shadows: Json) -> Node {
    node(
        uid,
        json!({"SceneRender": {"antialiasing": "RotatedGrid4", "shadows": shadows,
            "reflections": "None", "exposure_stops": 0.0, "colour": colour()}}),
        &[("scene", scene), ("camera", camera)],
    )
}

/// A deep scene flattened is the scene rendered, bit for bit, and two scenes
/// merged deep are the two rendered as one.
#[test]
fn deep_is_the_render_and_merges_by_depth() {
    let deep = |uid, scene| {
        node(
            uid,
            json!({"SceneDeep": {"antialiasing": "RotatedGrid4", "shadows": "None",
                "reflections": "None"}}),
            &[("scene", scene), ("camera", 9)],
        )
    };
    let plane = json!({"Primitive": {"Plane": {"width": 3.0, "height": 3.0}}});
    let nodes = vec![
        pose(1, [0.0, 0.0, 0.0], [0.0; 3]),
        // Two glass sheets that cross, and a box between.
        pose(2, [0.0, 0.0, -5.0], [0.0, 50.0, 3.0]),
        pose(3, [0.0, 0.0, -5.0], [10.0, -40.0, 0.0]),
        pose(4, [0.2, 0.1, -5.5], [20.0, 30.0, 0.0]),
        mesh(5, plane.clone(), material(json!("Unlit"), 0.4), 2),
        mesh(6, plane, material(json!("Unlit"), 0.7), 3),
        mesh(
            7,
            json!({"Primitive": {"Box": {"size": [1.0, 1.0, 1.0]}}}),
            material(json!("Unlit"), 1.0),
            4,
        ),
        camera(9, 1),
        node(
            10,
            json!({"SceneMerge": {}}),
            &[("scenes", 5), ("scenes", 6), ("scenes", 7)],
        ),
        scene_render(11, 10, 9, json!("None")),
        deep(12, 10),
        node(
            13,
            json!({"DeepFlatten": {"colour": colour()}}),
            &[("deep", 12)],
        ),
        deep(14, 5),
        node(
            15,
            json!({"SceneMerge": {}}),
            &[("scenes", 6), ("scenes", 7)],
        ),
        deep(16, 15),
        node(17, json!({"DeepMerge": {}}), &[("deep", 16), ("deep", 14)]),
        node(
            18,
            json!({"DeepFlatten": {"colour": colour()}}),
            &[("deep", 17)],
        ),
    ];
    let rendered = samples(&picture(&nodes, 11, None));
    assert!(rendered.1.iter().any(|a| *a > 0.0 && *a < 1.0));
    assert_eq!(rendered, samples(&picture(&nodes, 13, None)));
    assert_eq!(rendered, samples(&picture(&nodes, 18, None)));
}

/// One flat picture at a depth, blended over another, is `Composite`.
#[test]
fn a_deep_layer_blends_as_composite_does() {
    let solid = |uid, rgb: [f32; 3], alpha: f32| {
        node(
            uid,
            json!({"Solid": {"rect": {"x": 0, "y": 0, "width": 8, "height": 8}, "rgb": rgb,
                "alpha": alpha, "colour": colour()}}),
            &[],
        )
    };
    let multiply = json!({"mode": "Multiply", "space": "LinearWorking"});
    let nodes = vec![
        solid(1, [0.5, 0.25, 0.8], 0.5),
        solid(2, [0.4, 0.9, 0.1], 0.6),
        node(
            3,
            json!({"Composite": {"blend": multiply, "opacity": 0.75}}),
            &[("under", 1), ("over", 2)],
        ),
        node(
            4,
            json!({"DeepFromImage": {"pattern": "Centre", "depth": {"At": {"depth": 3.0}}}}),
            &[("image", 2)],
        ),
        node(
            5,
            json!({"DeepLayer": {"blend": multiply, "opacity": 0.75}}),
            &[("deep", 4)],
        ),
        node(
            6,
            json!({"DeepFlatten": {"colour": colour()}}),
            &[("deep", 5), ("under", 1)],
        ),
    ];
    let (flat, stacked) = (picture(&nodes, 6, None), picture(&nodes, 3, None));
    let ((rgb, alpha), (want, want_alpha)) = (samples(&flat), samples(&stacked));
    for (a, b) in rgb.iter().zip(&want).chain(alpha.iter().zip(&want_alpha)) {
        assert!((a - b).abs() < 1e-5, "{a} for {b}");
    }
}

/// A box over a sheet, lit from 45° aside: black where its outline falls, and
/// elsewhere the sheet as it is without shadows. A box beside the view is not
/// drawn and throws its outline into it all the same.
#[test]
fn a_box_throws_its_outline_along_the_light() {
    let nodes = |box_x: f64, shadows: Json| {
        vec![
            pose(1, [0.0, 0.0, 0.0], [0.0; 3]),
            pose(2, [0.0, 0.0, -10.0], [0.0; 3]),
            pose(3, [box_x, 0.0, -8.0], [0.0; 3]),
            mesh(
                4,
                json!({"Primitive": {"Plane": {"width": 4.0, "height": 4.0}}}),
                material(matt(), 1.0),
                2,
            ),
            mesh(
                5,
                json!({"Primitive": {"Box": {"size": [1.0, 1.0, 0.2]}}}),
                material(matt(), 1.0),
                3,
            ),
            // 45° off in x: the shadow falls two units beside the box.
            pose(6, [0.0; 3], [0.0, 45.0, 0.0]),
            node(
                7,
                json!({"SceneLight": {"light": {"colour": [1.0, 1.0, 1.0],
                    "kind": {"Directional": {"illuminance_lux": 300.0}}}}}),
                &[("transform", 6)],
            ),
            node(
                8,
                json!({"SceneMerge": {}}),
                &[("scenes", 4), ("scenes", 5), ("scenes", 7)],
            ),
            camera(9, 1),
            scene_render(10, 8, 9, shadows),
        ]
    };
    // The light looks along −Z turned 45° about +Y: towards −X.
    let at = |x: f64, y: f64| {
        let px = |v: f64| ((v + 2.0) / 4.0 * f64::from(SIDE)) as usize;
        (px(-y) * SIDE as usize + px(x)) * 3
    };
    // The view is ±2 wide: the second box stands wholly right of it.
    for (box_x, dark, lit) in [
        (0.0, [-1.8, 0.0], [[1.5, 0.0], [-1.8, 1.5]]),
        (2.8, [0.8, 0.0], [[-1.5, 0.0], [0.8, 1.5]]),
    ] {
        let (open, _) = samples(&picture(&nodes(box_x, json!("None")), 10, None));
        let maps = json!({"Maps": {"size": 512, "bias": 0.0, "softness": 0}});
        let (cast, _) = samples(&picture(&nodes(box_x, maps), 10, None));
        let shadow = at(dark[0], dark[1]);
        assert!(open[shadow] > 0.0, "{box_x}");
        assert_eq!(cast[shadow], 0.0, "{box_x}");
        for [x, y] in lit {
            assert_eq!(cast[at(x, y)], open[at(x, y)], "{box_x}: {x},{y}");
        }
    }
}

/// The shadow maps and the reflections' tree a caller's cache keeps for a
/// scene are the ones a render without it makes, through a moved camera and
/// after the light, a caster or a mirrored box moves.
#[test]
fn kept_maps_and_tree_are_the_made_ones() {
    let nodes = |eye: f64, turn: f64, caster: f64, seen: f64| {
        let shape = json!({"Primitive": {"Box": {"size": [1.0, 1.0, 0.2]}}});
        vec![
            pose(1, [eye, 0.0, 0.0], [0.0; 3]),
            pose(2, [0.0, 0.0, -10.0], [0.0; 3]),
            pose(3, [caster, -1.0, -8.0], [0.0; 3]),
            pose(4, [0.0, 1.0, -5.0], [-45.0, 0.0, 0.0]),
            pose(5, [seen, 4.0, -5.0], [0.0; 3]),
            pose(6, [0.0; 3], [0.0, turn, 0.0]),
            mesh(7, plane(4.0), material(matt(), 1.0), 2),
            mesh(8, shape.clone(), material(matt(), 1.0), 3),
            mesh(9, plane(2.0), material(metal(0.0), 1.0), 4),
            mesh(10, shape, material(json!("Unlit"), 1.0), 5),
            node(
                11,
                json!({"SceneLight": {"light": {"colour": [1.0, 1.0, 1.0],
                    "kind": {"Directional": {"illuminance_lux": 300.0}}}}}),
                &[("transform", 6)],
            ),
            node(
                12,
                json!({"SceneMerge": {}}),
                &[
                    ("scenes", 7),
                    ("scenes", 8),
                    ("scenes", 9),
                    ("scenes", 10),
                    ("scenes", 11),
                ],
            ),
            camera(13, 1),
            node(
                14,
                json!({"SceneRender": {"antialiasing": "RotatedGrid4",
                    "shadows": {"Maps": {"size": 128, "bias": 0.0, "softness": 1}},
                    "reflections": traced(1), "exposure_stops": 0.0, "colour": colour()}}),
                &[("scene", 12), ("camera", 13)],
            ),
        ]
    };
    let cache = RenderCache::new(64 << 20);
    let bits = |i: &ImageValue| {
        let (rgb, alpha) = samples(i);
        rgb.iter()
            .chain(&alpha)
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    let mut before = Vec::new();
    for (name, eye, turn, caster, seen) in [
        ("first", 0.0, 45.0, 1.0, 0.0),
        ("camera", 0.25, 45.0, 1.0, 0.0),
        ("light", 0.25, 30.0, 1.0, 0.0),
        ("caster", 0.25, 30.0, 0.5, 0.0),
        ("mirrored", 0.25, 30.0, 0.5, 0.75),
    ] {
        let nodes = nodes(eye, turn, caster, seen);
        let mut kept = request(&nodes, 14, None, None);
        kept.cache = Some(cache.clone());
        let report = render(kept).unwrap();
        let Value::Image(held) = &report.outputs[0].1 else {
            panic!("expected an image");
        };
        let made = bits(&picture(&nodes, 14, None));
        assert_eq!(bits(held), made, "{name}");
        // Each step shows, so a stale map or tree would too.
        assert_ne!(made, before, "{name}");
        before = made;
    }
}

/// One triangle pair whose one joint and one morph target each move it as a
/// transform does.
#[test]
fn a_joint_and_a_morph_target_move_a_mesh() {
    let quad = MeshGeometry {
        positions: vec![
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        uvs: vec![[0.0; 2]; 4],
        second_uvs: Vec::new(),
        indices: vec![0, 1, 2, 0, 2, 3],
        skin: vec![
            SkinVertex {
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            };
            4
        ],
        targets: vec![MorphTarget {
            positions: vec![[1.0, 0.0, 0.0]; 4],
            normals: vec![[0.0; 3]; 4],
        }],
    };
    let shaped = |uid, morph: f64, skin: Json, edges: &[(&str, u64)]| {
        node(
            uid,
            json!({"SceneMesh": {"geometry": {"Resource": {"key": "mesh"}}, "morph": [morph],
                "skin": skin, "material": material(json!("Unlit"), 1.0)}}),
            edges,
        )
    };
    let identity: Vec<f64> = (0..16).map(|k| f64::from(u8::from(k % 5 == 0))).collect();
    let posed = json!({"Posed": {"inverse_bind": [identity]}});
    let nodes = vec![
        pose(1, [0.0; 3], [0.0; 3]),
        pose(2, [0.5, 0.0, -5.0], [0.0; 3]),
        pose(3, [-0.5, 0.0, -5.0], [0.0; 3]),
        camera(9, 1),
        shaped(4, 0.0, json!("AsBound"), &[("transform", 2)]),
        shaped(5, 1.0, json!("AsBound"), &[("transform", 3)]),
        shaped(6, 0.0, posed, &[("joints", 2)]),
        scene_render(14, 4, 9, json!("None")),
        scene_render(15, 5, 9, json!("None")),
        scene_render(16, 6, 9, json!("None")),
    ];
    let of = |uid| samples(&picture(&nodes, uid, Some(quad.clone())));
    let moved = of(14);
    assert!(moved.1.contains(&1.0));
    assert_eq!(moved, of(15));
    assert_eq!(moved, of(16));
}

/// glTF 2.0: a negative determinant reverses the winding, so a mirrored mesh
/// (by its node or by its joint) keeps and lights the same outward faces.
#[test]
fn a_mirrored_mesh_is_drawn_and_lit_as_the_mesh() {
    let quad = MeshGeometry {
        positions: vec![
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        uvs: vec![[0.0; 2]; 4],
        second_uvs: Vec::new(),
        indices: vec![0, 1, 2, 0, 2, 3],
        skin: vec![
            SkinVertex {
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            };
            4
        ],
        targets: Vec::new(),
    };
    let front = {
        let mut m = material(matt(), 1.0);
        m["faces"] = json!("Front");
        m
    };
    let shaped = |uid, skin: Json, edges: &[(&str, u64)]| {
        node(
            uid,
            json!({"SceneMesh": {"geometry": {"Resource": {"key": "mesh"}}, "morph": [],
                "skin": skin, "material": front}}),
            edges,
        )
    };
    let identity: Vec<f64> = (0..16).map(|k| f64::from(u8::from(k % 5 == 0))).collect();
    let mirror = node(
        3,
        json!({"Transform3": {"translate": [0.0, 0.0, -5.0], "rotate": [0.0, 0.0, 0.0],
            "scale": [-1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
        &[],
    );
    let lit = |uid, mesh| {
        [
            node(
                uid,
                json!({"SceneMerge": {}}),
                &[("scenes", mesh), ("scenes", 7)],
            ),
            scene_render(uid + 10, uid, 9, json!("None")),
        ]
    };
    let mut nodes = vec![
        pose(1, [0.0; 3], [0.0; 3]),
        pose(2, [0.0, 0.0, -5.0], [0.0; 3]),
        mirror,
        node(
            7,
            json!({"SceneLight": {"light": {"colour": [1.0, 1.0, 1.0],
                "kind": {"Directional": {"illuminance_lux": 300.0}}}}}),
            &[("transform", 1)],
        ),
        camera(9, 1),
        shaped(4, json!("AsBound"), &[("transform", 2)]),
        shaped(5, json!("AsBound"), &[("transform", 3)]),
        shaped(
            6,
            json!({"Posed": {"inverse_bind": [identity]}}),
            &[("joints", 3)],
        ),
    ];
    nodes.extend(lit(20, 4));
    nodes.extend(lit(21, 5));
    nodes.extend(lit(22, 6));
    let of = |uid| samples(&picture(&nodes, uid, Some(quad.clone())));
    let (plain, coverage) = of(30);
    assert!(plain.iter().any(|v| *v > 0.0));
    for mirrored in [of(31), of(32)] {
        assert_eq!(mirrored.1, coverage);
        for (a, b) in mirrored.0.iter().zip(&plain) {
            assert!((a - b).abs() < 1e-6, "{a} for {b}");
        }
    }
}

/// A point light 8 units straight above a matt plane, seen head on:
/// Lambert plus GGX at normal incidence is `(0.96·c + 0.01)/π` (roughness 1),
/// times `I/d²`, over 203 cd/m²; KHR_lights_punctual's range window is
/// `1 − (d/range)⁴`, not squared.
#[test]
fn a_point_lights_range_window_is_gltfs() {
    for (range, window) in [
        (json!("Unbounded"), 1.0),
        (json!({"Window": {"distance": 10.0}}), 1.0 - 0.8f32.powi(4)),
    ] {
        let nodes = vec![
            pose(1, [0.0; 3], [0.0; 3]),
            pose(2, [0.0, 0.0, -10.0], [0.0; 3]),
            pose(3, [0.0, 0.0, -2.0], [0.0; 3]),
            mesh(
                4,
                json!({"Primitive": {"Plane": {"width": 4.0, "height": 4.0}}}),
                material(matt(), 1.0),
                2,
            ),
            node(
                7,
                // 64 × 203 candela: irradiance / 203 is 1 at 8 units.
                json!({"SceneLight": {"light": {"colour": [1.0, 1.0, 1.0],
                    "kind": {"Point": {"intensity_candela": 12992.0, "range": range}}}}}),
                &[("transform", 3)],
            ),
            node(
                8,
                json!({"SceneMerge": {}}),
                &[("scenes", 4), ("scenes", 7)],
            ),
            camera(9, 1),
            scene_render(10, 8, 9, json!("None")),
        ];
        let (rgb, _) = samples(&picture(&nodes, 10, None));
        let middle = (SIDE / 2 * SIDE + SIDE / 2) as usize * 3;
        let want = (0.96 * 0.8 + 0.01) / std::f32::consts::PI * window;
        assert!(
            (rgb[middle] - want).abs() < 5e-4,
            "{range}: {} for {want}",
            rgb[middle]
        );
    }
}

/// Two half-clear triangles that share a diagonal cover every sample of the
/// square once (the top-left rule).
#[test]
fn a_shared_edge_is_covered_once() {
    let nodes = vec![
        pose(1, [0.0; 3], [0.0; 3]),
        pose(2, [0.0, 0.0, -5.0], [0.0; 3]),
        mesh(
            4,
            json!({"Primitive": {"Plane": {"width": 8.0, "height": 8.0}}}),
            material(json!("Unlit"), 0.5),
            2,
        ),
        camera(9, 1),
        scene_render(10, 4, 9, json!("None")),
    ];
    let (_, alpha) = samples(&picture(&nodes, 10, None));
    assert!(alpha.iter().all(|a| *a == 0.5));
}

/// Six 512² maps of a point light are one over `6 × 512²` pixels less one.
#[test]
fn shadow_maps_are_held_to_the_limits_together() {
    let nodes = vec![
        pose(1, [0.0; 3], [0.0; 3]),
        node(
            7,
            json!({"SceneLight": {"light": {"colour": [1.0, 1.0, 1.0],
                "kind": {"Point": {"intensity_candela": 1.0, "range": "Unbounded"}}}}}),
            &[("transform", 1)],
        ),
        camera(9, 1),
        scene_render(
            10,
            7,
            9,
            json!({"Maps": {"size": 512, "bias": 0.0, "softness": 0}}),
        ),
    ];
    let cap = |max_pixels| {
        render(request(
            &nodes,
            10,
            None,
            Some(Limits {
                max_pixels,
                max_side: 512,
            }),
        ))
    };
    assert!(cap(6 * 512 * 512).is_ok());
    match cap(6 * 512 * 512 - 1) {
        Err(PixlError::TooLarge { field, .. }) => {
            assert!(field.ends_with("shadows.Maps.size"), "{field}")
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

/// A holdout in front leaves what it lets through; one behind takes nothing.
#[test]
fn a_deep_holdout_cuts_only_what_it_is_in_front_of() {
    let solid = |uid, alpha: f32| {
        node(
            uid,
            json!({"Solid": {"rect": {"x": 0, "y": 0, "width": 2, "height": 2},
                "rgb": [0.5, 0.25, 0.125], "alpha": alpha, "colour": colour()}}),
            &[],
        )
    };
    let at = |uid, image, depth: f32| {
        node(
            uid,
            json!({"DeepFromImage": {"pattern": "Centre", "depth": {"At": {"depth": depth}}}}),
            &[("image", image)],
        )
    };
    for (depth, alpha) in [(2.0, 0.5f32), (5.0, 1.0)] {
        let nodes = vec![
            solid(1, 1.0),
            solid(2, 0.5),
            at(3, 1, 3.0),
            at(4, 2, depth),
            node(
                5,
                json!({"DeepHoldout": {}}),
                &[("deep", 3), ("holdout", 4)],
            ),
            node(
                6,
                json!({"DeepFlatten": {"colour": colour()}}),
                &[("deep", 5)],
            ),
        ];
        let (_, got) = samples(&picture(&nodes, 6, None));
        assert_eq!(got, vec![alpha; 4], "holdout at {depth}");
    }
}

/// A layer that does not move is the same layer under a shutter, and an
/// opacity scales what a layer covers, not each surface in it.
#[test]
fn a_deep_shutter_and_a_deep_opacity_keep_a_layers_coverage() {
    let solid = |uid, grey: f32, alpha: f32| {
        node(
            uid,
            json!({"Solid": {"rect": {"x": 0, "y": 0, "width": 8, "height": 8},
                "rgb": [grey, grey, grey], "alpha": alpha, "colour": colour()}}),
            &[],
        )
    };
    let at = |uid, depth: f32, of| {
        node(
            uid,
            json!({"DeepFromImage": {"pattern": "Centre", "depth": {"At": {"depth": depth}}}}),
            &[("image", of)],
        )
    };
    let layer = |uid, mode: &str, of| {
        node(
            uid,
            json!({"DeepLayer": {"blend": {"mode": mode, "space": "LinearWorking"},
                "opacity": 0.5}}),
            &[("deep", of)],
        )
    };
    let flatten = |uid, inputs: &[(&str, u64)]| {
        node(uid, json!({"DeepFlatten": {"colour": colour()}}), inputs)
    };
    let nodes = vec![
        solid(1, 0.8, 1.0),
        solid(2, 0.5, 1.0),
        at(3, 3.0, 2),
        node(
            4,
            json!({"DeepShutter": {"shutter": {"span": 0.5, "samples": 2}}}),
            &[("deep", 3)],
        ),
        layer(5, "Multiply", 4),
        flatten(6, &[("deep", 5), ("under", 1)]),
        flatten(7, &[("deep", 5)]),
        // Two half surfaces cover 3/4; half of that layer covers 3/8.
        solid(8, 0.5, 0.5),
        at(9, 2.0, 8),
        at(10, 4.0, 8),
        node(11, json!({"DeepMerge": {}}), &[("deep", 9), ("deep", 10)]),
        layer(12, "Normal", 11),
        flatten(13, &[("deep", 12)]),
    ];
    // Multiply at half opacity: 0.8 / 2 + 0.8 · 0.5 / 2.
    for (of, rgb, alpha) in [(6, Some(0.6), 1.0), (7, None, 0.5), (13, None, 0.375)] {
        let (got, cover) = samples(&picture(&nodes, of, None));
        for v in got {
            assert!(
                rgb.is_none_or(|want: f32| (v - want).abs() < 1e-6),
                "{of}: {v}"
            );
        }
        for a in cover {
            assert!((a - alpha).abs() < 1e-6, "{of}: {a} for {alpha}");
        }
    }
}

/// What a holdout in front, or at the same depth, hides of a fragment is its
/// alpha; a holdout behind hides nothing.
#[test]
fn a_holdout_cuts_by_what_is_in_front() {
    let solid = |uid, alpha: f32| {
        node(
            uid,
            json!({"Solid": {"rect": {"x": 0, "y": 0, "width": 8, "height": 8},
                "rgb": [0.5, 0.5, 0.5], "alpha": alpha, "colour": colour()}}),
            &[],
        )
    };
    let at = |uid, depth: f32, of| {
        node(
            uid,
            json!({"DeepFromImage": {"pattern": "Centre", "depth": {"At": {"depth": depth}}}}),
            &[("image", of)],
        )
    };
    for (depth, alpha) in [(1.0, 0.6), (2.0, 0.6), (3.0, 0.8)] {
        let nodes = vec![
            solid(1, 0.8),
            solid(2, 0.25),
            at(3, 2.0, 1),
            at(4, depth, 2),
            node(
                5,
                json!({"DeepHoldout": {}}),
                &[("deep", 3), ("holdout", 4)],
            ),
            node(
                6,
                json!({"DeepFlatten": {"colour": colour()}}),
                &[("deep", 5)],
            ),
        ];
        for a in samples(&picture(&nodes, 6, None)).1 {
            assert!((a - alpha).abs() < 1e-6, "holdout at {depth}: {a}");
        }
    }
}

/// The quad that fills [`camera`]'s frame at the origin, facing it, its
/// corners `(u, v)` from the top-left.
fn filling(uvs: Vec<[f32; 2]>, second_uvs: Vec<[f32; 2]>) -> MeshGeometry {
    MeshGeometry {
        positions: vec![
            [-2.0, 2.0, 0.0],
            [-2.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
            [2.0, 2.0, 0.0],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        uvs,
        second_uvs,
        indices: vec![0, 1, 2, 0, 2, 3],
        skin: Vec::new(),
        targets: Vec::new(),
    }
}

const CORNERS: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];

/// A request for node `of`, with `texels` (RGB, row by row) as the square
/// picture under `"t"`.
fn textured_request(
    nodes: &[Node],
    of: u64,
    mesh: MeshGeometry,
    texels: Vec<f32>,
) -> RenderRequest {
    let side = (texels.len() / 3).isqrt() as u32;
    let mut req = request(nodes, of, Some(mesh), None);
    req.resources.pixels.insert(
        "t".into(),
        Arc::new(CallerPixels {
            width: side,
            height: side,
            channels: 3,
            samples: PixelSamples::F32(texels),
        }),
    );
    req
}

fn texels_node(uid: u64) -> Node {
    node(
        uid,
        json!({"PixelSource": {"key": "t", "colour": {"WorkingLinear": {"peak_nits": 1000.0}},
            "range": "Full", "alpha": "None"}}),
        &[],
    )
}

fn read(set: &str, offset: [f32; 2], rotate: f32, scale: [f32; 2]) -> Json {
    json!({"Port": {"sampler": {"resampler": "Nearest", "wrap": ["Repeat", "Repeat"],
        "coordinates": {"set": set, "offset": offset, "rotate_degrees": rotate, "scale": scale}}}})
}

/// The `KHR_texture_transform` README's examples: offset (0, 1), turned a
/// quarter, halved, shows the lower-left quadrant turned 90° clockwise; offset
/// (0, 1) with scale (1, −1) is the picture upside down.
#[test]
fn a_texture_is_read_at_its_set_moved_as_stated() {
    // Texel (x, y) of a 4 × 4 picture is the colour (0.2 x, 0.2 y, 0.1).
    let texels: Vec<f32> = (0..16)
        .flat_map(|i| [0.2 * (i % 4) as f32, 0.2 * (i / 4) as f32, 0.1])
        .collect();
    // The texels seen top-left, top-right, bottom-left and bottom-right.
    let cases = [
        // The first set is all (0, 0) here.
        ("First", [0.0; 2], 0.0, [1.0; 2], [[0, 0]; 4]),
        (
            "Second",
            [0.0; 2],
            0.0,
            [1.0; 2],
            [[1, 1], [2, 1], [1, 2], [2, 2]],
        ),
        // The quadrant's bottom-left (texel 0, 3) comes to the top-left.
        (
            "Second",
            [0.0, 1.0],
            90.0,
            [0.5; 2],
            [[0, 3], [0, 2], [1, 3], [1, 2]],
        ),
        (
            "Second",
            [0.0, 1.0],
            0.0,
            [1.0, -1.0],
            [[1, 2], [2, 2], [1, 1], [2, 1]],
        ),
    ];
    for (set, offset, rotate, scale, seen) in cases {
        let mut m = material(json!("Unlit"), 1.0);
        m["base_colour"] = json!([1.0, 1.0, 1.0]);
        m["base_colour_texture"] = read(set, offset, rotate, scale);
        let nodes = vec![
            pose(1, [0.0; 3], [0.0; 3]),
            pose(2, [0.0, 0.0, -5.0], [0.0; 3]),
            camera(9, 1),
            texels_node(3),
            node(
                4,
                json!({"SceneMesh": {"geometry": {"Resource": {"key": "mesh"}}, "morph": [],
                    "skin": "AsBound", "material": m}}),
                &[("transform", 2), ("base_colour_texture", 3)],
            ),
            scene_render(14, 4, 9, json!("None")),
        ];
        let mesh = filling(vec![[0.0; 2]; 4], CORNERS.to_vec());
        let report = render(textured_request(&nodes, 14, mesh, texels.clone())).unwrap();
        let Value::Image(image) = &report.outputs[0].1 else {
            panic!("expected an image");
        };
        let rgb = samples(image).0;
        for ((x, y), [tx, ty]) in [(14, 14), (33, 14), (14, 33), (33, 33)]
            .into_iter()
            .zip(seen)
        {
            let at = 3 * (y * SIDE as usize + x);
            let want = [0.2 * tx as f32, 0.2 * ty as f32, 0.1];
            for c in 0..3 {
                assert!(
                    (rgb[at + c] - want[c]).abs() < 1e-5,
                    "{set} {offset:?} {rotate} {scale:?} at ({x}, {y}): {:?} not {want:?}",
                    &rgb[at..at + 3]
                );
            }
        }
    }
}

/// A normal map that leans wholly along its `u`, lit from below: unmoved its
/// `u` runs to the right (the light grazes), turned a quarter it runs down (the
/// surface faces the light), and the other way up (it faces away).
#[test]
fn a_normal_map_bends_along_its_own_moved_coordinates() {
    let lean = [1.0f32, 0.5, 0.5].repeat(4);
    for (rotate, lit) in [(0.0, false), (90.0, true), (-90.0, false)] {
        let mut m = material(matt(), 1.0);
        let mut port = read("First", [0.0; 2], rotate, [1.0; 2]);
        port["Port"]["scale"] = json!(1.0);
        m["maps"]["normal"] = port;
        let nodes = vec![
            pose(1, [0.0; 3], [0.0; 3]),
            pose(2, [0.0, 0.0, -5.0], [0.0; 3]),
            // Down its −Z turned a quarter about X: straight up.
            pose(5, [0.0; 3], [90.0, 0.0, 0.0]),
            camera(9, 1),
            texels_node(3),
            node(
                4,
                json!({"SceneMesh": {"geometry": {"Resource": {"key": "mesh"}}, "morph": [],
                    "skin": "AsBound", "material": m}}),
                &[("transform", 2), ("normal_texture", 3)],
            ),
            node(
                7,
                json!({"SceneLight": {"light": {"colour": [1.0, 1.0, 1.0],
                    "kind": {"Directional": {"illuminance_lux": 600.0}}}}}),
                &[("transform", 5)],
            ),
            node(
                8,
                json!({"SceneMerge": {}}),
                &[("scenes", 4), ("scenes", 7)],
            ),
            scene_render(14, 8, 9, json!("None")),
        ];
        let mesh = filling(CORNERS.to_vec(), Vec::new());
        let report = render(textured_request(&nodes, 14, mesh, lean.clone())).unwrap();
        let Value::Image(image) = &report.outputs[0].1 else {
            panic!("expected an image");
        };
        let red = samples(image).0[3 * (24 * SIDE as usize + 24)];
        match lit {
            true => assert!(red > 0.1, "{rotate}: {red}"),
            false => assert!(red < 1e-3, "{rotate}: {red}"),
        }
    }
}

#[test]
fn second_coordinates_a_mesh_does_not_have_are_refused() {
    let mut m = material(json!("Unlit"), 1.0);
    m["base_colour_texture"] = read("Second", [0.0; 2], 0.0, [1.0; 2]);
    let nodes = vec![
        texels_node(3),
        node(
            4,
            json!({"SceneMesh": {"geometry": {"Resource": {"key": "mesh"}}, "morph": [],
                "skin": "AsBound", "material": m}}),
            &[("base_colour_texture", 3)],
        ),
        pose(1, [0.0; 3], [0.0; 3]),
        camera(9, 1),
        scene_render(14, 4, 9, json!("None")),
    ];
    let mesh = filling(CORNERS.to_vec(), Vec::new());
    match render(textured_request(&nodes, 14, mesh, vec![0.5; 12])) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert!(field.ends_with("material.base_colour_texture"), "{field}")
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

/// The panorama size the tests make.
const PANORAMA: (u32, u32) = (256, 128);

/// The panorama `of` a direction, at its texels' centres: its middle −Z, its
/// top +Y.
fn panorama(of: impl Fn([f64; 3]) -> [f64; 3]) -> CallerPixels {
    let (w, h) = PANORAMA;
    let samples = (0..w * h)
        .flat_map(|i| {
            let round = ((f64::from(i % w) + 0.5) / f64::from(w) - 0.5) * std::f64::consts::TAU;
            let down = (f64::from(i / w) + 0.5) / f64::from(h) * std::f64::consts::PI;
            of([
                down.sin() * round.sin(),
                down.cos(),
                -down.sin() * round.cos(),
            ])
            .map(|v| v as f32)
        })
        .collect();
    CallerPixels {
        width: w,
        height: h,
        channels: 3,
        samples: PixelSamples::F32(samples),
    }
}

/// Node `uid` reads `Resources::pixels["pano"]`, and `uid + 1` is its
/// environment.
fn environment(uid: u64, brightness: f32, background: &str) -> [Node; 2] {
    [
        node(
            uid,
            json!({"PixelSource": {"key": "pano", "range": "Full", "alpha": "None",
                "colour": {"WorkingLinear": {"peak_nits": 1000.0}}}}),
            &[],
        ),
        node(
            uid + 1,
            json!({"SceneEnvironment": {"brightness": brightness, "background": background}}),
            &[("image", uid)],
        ),
    ]
}

/// Node `of`'s picture over the panorama, as `change` states the request.
fn lit_by(
    nodes: &[Node],
    of: u64,
    pano: &CallerPixels,
    change: impl FnOnce(&mut RenderRequest),
) -> Arc<ImageValue> {
    let mut req = request(nodes, of, None, None);
    req.resources
        .pixels
        .insert("pano".into(), Arc::new(pano.clone()));
    change(&mut req);
    match &render(req).unwrap().outputs[0].1 {
        Value::Image(i) => i.clone(),
        other => panic!("expected an image, got {other:?}"),
    }
}

/// The split sum's analytic fit (Karis 2014): the scale and offset on `f0`.
fn split_sum(n_v: f64, roughness: f64) -> (f64, f64) {
    let r = [
        1.0 - roughness,
        0.0425 - 0.0275 * roughness,
        1.04 - 0.572 * roughness,
        0.022 * roughness - 0.04,
    ];
    let glance = (r[0] * r[0]).min((-9.28 * n_v).exp2()) * r[0] + r[1];
    (r[2] - 1.04 * glance, r[3] + 1.04 * glance)
}

fn traced(samples: u32) -> Json {
    json!({"Traced": {"samples": samples, "max_roughness": 1.0, "bias": 0.001}})
}

fn mirroring(uid: u64, scene: u64, camera: u64, reflections: Json) -> Node {
    node(
        uid,
        json!({"SceneRender": {"antialiasing": "RotatedGrid4", "shadows": "None",
            "reflections": reflections, "exposure_stops": 0.0, "colour": colour()}}),
        &[("scene", scene), ("camera", camera)],
    )
}

fn metal(roughness: f32) -> Json {
    json!({"MetallicRoughness": {"metallic": 1.0, "roughness": roughness,
        "emissive": [0.0, 0.0, 0.0]}})
}

fn plane(side: f64) -> Json {
    json!({"Primitive": {"Plane": {"width": side, "height": side}}})
}

/// A shown panorama is read along each pixel's ray, turned with the camera;
/// shown ones add, a hidden one is not seen.
#[test]
fn the_background_is_the_panorama_along_the_ray() {
    // Ramps in longitude and latitude, so a bilinear read is exact.
    let pano = panorama(|d| {
        [
            d[0].atan2(-d[2]) / std::f64::consts::TAU + 0.5,
            d[1].acos() / std::f64::consts::PI,
            0.25,
        ]
    });
    let yaw = 30f64;
    let mut nodes = vec![
        pose(1, [0.0; 3], [0.0, yaw, 0.0]),
        node(
            9,
            json!({"Camera": {"projection": {"Perspective": {
                    "field_of_view": {"VerticalDegrees": {"degrees": 60.0}},
                    "near": 0.1, "far": "Infinite"}},
                "depth_of_field": "Off",
                "frame": {"x": 0, "y": 0, "width": SIDE, "height": SIDE}}}),
            &[("transform", 1)],
        ),
        node(
            10,
            json!({"SceneMerge": {}}),
            &[("scenes", 3), ("scenes", 5), ("scenes", 7)],
        ),
        node(
            11,
            json!({"SceneRender": {"antialiasing": "Centre", "shadows": "None",
                "reflections": "None", "exposure_stops": 0.0, "colour": colour()}}),
            &[("scene", 10), ("camera", 9)],
        ),
    ];
    nodes.extend(environment(2, 0.5, "Shown"));
    nodes.extend(environment(4, 0.25, "Shown"));
    nodes.extend(environment(6, 3.0, "Hidden"));
    let (rgb, alpha) = samples(&lit_by(&nodes, 11, &pano, |_| {}));
    assert!(alpha.iter().all(|a| *a == 1.0));
    let k = f64::from(SIDE) / 2.0 / 30f64.to_radians().tan();
    let (s, c) = yaw.to_radians().sin_cos();
    for (x, y) in [(0, 0), (24, 24), (47, 5), (9, 40)] {
        let at = |v: u32| (f64::from(v) + 0.5 - f64::from(SIDE) / 2.0) / k;
        // The ray (dx, −dy, −1), turned about +Y.
        let d = [at(x) * c - s, -at(y), -at(x) * s - c];
        let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let want = [
            d[0].atan2(-d[2]) / std::f64::consts::TAU + 0.5,
            (d[1] / length).acos() / std::f64::consts::PI,
            0.25,
        ];
        let i = (y * SIDE + x) as usize * 3;
        for (got, want) in rgb[i..i + 3].iter().zip(want) {
            let want = 0.75 * want;
            assert!(
                (f64::from(*got) - want).abs() < 1e-4,
                "{x},{y}: {got} for {want}"
            );
        }
    }
}

/// A mirror at 45° looks straight up at an unlit box above the view: the box
/// shows where its reflection stands, scaled by the split sum, and beside it
/// the mirror shows nothing. A sheet between them composites when it blends,
/// and is not there when its mask cuts it or only its back is met.
#[test]
fn a_mirror_shows_what_it_faces() {
    let own = |rgb: [f32; 3], alpha: f32| {
        let mut m = material(json!("Unlit"), alpha);
        m["base_colour"] = json!(rgb);
        m
    };
    let mirror = [0.8f32, 0.6, 0.4];
    let (box_, sheet) = ([0.2f32, 0.7, 0.9], [0.9f32, 0.1, 0.5]);
    let n_v = std::f64::consts::FRAC_1_SQRT_2;
    let (scale, offset) = split_sum(n_v, 0.0);
    let masked = json!({"Mask": {"cutoff": 0.6}});
    // The sheet's alpha mode and faces, and how much of it is there.
    for (name, mode, faces, cover) in [
        ("blended", json!("Blend"), "Both", 0.5),
        ("masked out", masked, "Both", 0.0),
        ("met from behind", json!("Blend"), "Front", 0.0),
    ] {
        let mut glass = own(sheet, 0.5);
        glass["alpha_mode"] = mode;
        glass["faces"] = json!(faces);
        let nodes = vec![
            pose(1, [0.0; 3], [0.0; 3]),
            pose(2, [0.0, 0.0, -5.0], [-45.0, 0.0, 0.0]),
            pose(3, [0.0, 3.0, -5.0], [0.0; 3]),
            pose(4, [0.0, 2.5, -5.0], [-90.0, 0.0, 0.0]),
            mesh(5, plane(4.0), material(metal(0.0), 1.0), 2),
            mesh(
                6,
                json!({"Primitive": {"Box": {"size": [1.0, 0.2, 1.0]}}}),
                own(box_, 1.0),
                3,
            ),
            mesh(7, plane(6.0), glass, 4),
            camera(9, 1),
            node(
                10,
                json!({"SceneMerge": {}}),
                &[("scenes", 5), ("scenes", 6), ("scenes", 7)],
            ),
            mirroring(11, 10, 9, traced(1)),
        ];
        let (rgb, _) = samples(&picture(&nodes, 11, None));
        let at = |x: f64, y: f64| {
            let px = |v: f64| ((v + 2.0) / 4.0 * f64::from(SIDE)) as usize;
            (px(-y) * SIDE as usize + px(x)) * 3
        };
        for (x, y, on_box) in [(0.0, 0.0, true), (1.2, 0.0, false), (0.0, 1.0, false)] {
            for ch in 0..3 {
                let behind = if on_box { f64::from(box_[ch]) } else { 0.0 };
                let seen = cover * f64::from(sheet[ch]) + (1.0 - cover) * behind;
                let want = (f64::from(mirror[ch]) * scale + offset) * seen;
                let got = f64::from(rgb[at(x, y) + ch]);
                assert!(
                    (got - want).abs() < 1e-5,
                    "{name}, {x},{y}: {got} for {want}"
                );
            }
        }
    }
}

/// A rough mirror with nothing to meet but a panorama converges to the
/// integral its blurred maps are of: ∫ L D n·l / ∫ D n·l over the
/// hemisphere, GGX with n = v.
#[test]
fn traced_roughness_is_the_prefiltered_integral() {
    let light = |d: [f64; 3]| [d[2] * d[2], 0.5 + 0.5 * d[0], d[1].max(0.0)];
    let roughness = 0.6f32;
    let mut nodes = vec![
        pose(1, [0.0; 3], [0.0; 3]),
        pose(2, [0.0, 0.0, -5.0], [0.0; 3]),
        mesh(5, plane(3.0), material(metal(roughness), 1.0), 2),
        camera(9, 1),
        node(
            10,
            json!({"SceneMerge": {}}),
            &[("scenes", 5), ("scenes", 4)],
        ),
        mirroring(11, 10, 9, traced(256)),
    ];
    nodes.extend(environment(3, 1.0, "Hidden"));
    let (rgb, _) = samples(&lit_by(&nodes, 11, &panorama(light), |_| {}));

    let a2 = f64::from(roughness).powi(4);
    let (rings, round) = (400, 400);
    let (mut sum, mut whole) = ([0.0f64; 3], 0.0f64);
    for i in 0..rings {
        let theta = (f64::from(i) + 0.5) / f64::from(rings) * std::f64::consts::FRAC_PI_2;
        let n_h = (theta / 2.0).cos();
        let w = a2 / (n_h * n_h * (a2 - 1.0) + 1.0).powi(2) * theta.cos() * theta.sin();
        for j in 0..round {
            let phi = (f64::from(j) + 0.5) / f64::from(round) * std::f64::consts::TAU;
            let l = light([
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            ]);
            for (s, l) in sum.iter_mut().zip(l) {
                *s += w * l;
            }
            whole += w;
        }
    }
    let (scale, offset) = split_sum(1.0, f64::from(roughness));
    let middle = (SIDE / 2 * SIDE + SIDE / 2) as usize * 3;
    for ((got, sum), f0) in rgb[middle..middle + 3].iter().zip(sum).zip([0.8, 0.6, 0.4]) {
        let want = (f0 * scale + offset) * sum / whole;
        assert!((f64::from(*got) - want).abs() < 0.01, "{got} for {want}");
    }
}

/// With a background and traced reflections: deep and flattened is the
/// render, one thread is eight, and a region is the full render cut.
#[test]
fn reflections_and_background_are_exact() {
    let pano = panorama(|d| [0.5 + 0.4 * d[0], 0.5 + 0.4 * d[1], 0.5 + 0.4 * d[2]]);
    let mut nodes = vec![
        pose(1, [0.0; 3], [0.0; 3]),
        pose(2, [-0.3, 0.0, -5.0], [-20.0, 35.0, 0.0]),
        pose(3, [0.8, 0.4, -4.0], [15.0, 20.0, 0.0]),
        mesh(5, plane(2.5), material(metal(0.3), 1.0), 2),
        mesh(
            6,
            json!({"Primitive": {"Box": {"size": [0.8, 0.8, 0.8]}}}),
            material(metal(0.0), 0.6),
            3,
        ),
        camera(9, 1),
        node(
            10,
            json!({"SceneMerge": {}}),
            &[("scenes", 5), ("scenes", 6), ("scenes", 8)],
        ),
        mirroring(11, 10, 9, traced(8)),
        node(
            12,
            json!({"SceneDeep": {"antialiasing": "RotatedGrid4", "shadows": "None",
                "reflections": traced(8)}}),
            &[("scene", 10), ("camera", 9)],
        ),
        node(
            13,
            json!({"DeepFlatten": {"colour": colour()}}),
            &[("deep", 12)],
        ),
    ];
    nodes.extend(environment(7, 1.0, "Shown"));
    let of = |uid, threads, roi| {
        samples(&lit_by(&nodes, uid, &pano, |r| {
            r.threads = Threads::Scoped(threads);
            r.roi = roi;
        }))
    };
    let whole = of(11, 1, None);
    assert_eq!(whole, of(11, 8, None));
    assert_eq!(whole, of(13, 3, None));
    let cut = Rect::new(7, 11, 23, 19);
    let (rgb, alpha) = of(11, 3, Some(cut));
    for j in 0..19 {
        let at = (11 + j) * SIDE as usize + 7;
        assert_eq!(
            rgb[j * 23 * 3..(j + 1) * 23 * 3],
            whole.0[at * 3..(at + 23) * 3]
        );
        assert_eq!(alpha[j * 23..(j + 1) * 23], whole.1[at..at + 23]);
    }
}

/// A traced reflection's numbers are refused by their fields.
#[test]
fn reflections_are_refused_by_field() {
    for (samples, max_roughness, bias, field) in [
        (0, 0.5, 0.0, "reflections.Traced.samples"),
        (257, 0.5, 0.0, "reflections.Traced.samples"),
        (1, 1.5, 0.0, "reflections.Traced.max_roughness"),
        (1, 0.5, -1.0, "reflections.Traced.bias"),
    ] {
        let reflections = json!({"Traced": {"samples": samples,
            "max_roughness": max_roughness, "bias": bias}});
        let nodes = vec![
            pose(1, [0.0; 3], [0.0; 3]),
            mesh(5, plane(1.0), material(metal(0.0), 1.0), 1),
            camera(9, 1),
            mirroring(11, 5, 9, reflections),
        ];
        match render(request(&nodes, 11, None, None)) {
            Err(PixlError::InvalidRequest { field: got, .. }) => {
                assert!(got.ends_with(field), "{got}")
            }
            other => panic!("{field}: {:?}", other.map(|_| ())),
        }
    }
}

/// A scene at a proxy scale is the scene through a camera of that many pixels:
/// a picture in it stands where it stood, placed alone or beside a mesh.
#[test]
fn a_scene_at_a_proxy_scale_is_its_cameras_smaller_frame() {
    for of in [11, 12] {
        let nodes = |side: u32| {
            vec![
                pose(1, [0.0; 3], [0.0; 3]),
                pose(2, [-1.5, -1.0, 0.0], [0.0; 3]),
                node(
                    3,
                    json!({"Solid": {"rgb": [0.9, 0.3, 0.1], "alpha": 1.0, "colour": colour(),
                        "rect": {"x": 0, "y": 0, "width": 2, "height": 2}}}),
                    &[],
                ),
                node(
                    4,
                    json!({"SceneImagePlane": {"resampler": "Nearest", "opacity": 1.0,
                        "shading": "Unlit"}}),
                    &[("image", 3), ("transform", 2)],
                ),
                pose(5, [1.0, 0.5, -1.0], [0.0, 0.0, 20.0]),
                mesh(
                    6,
                    json!({"Primitive": {"Box": {"size": [1.0, 1.0, 1.0]}}}),
                    material(json!("Unlit"), 1.0),
                    5,
                ),
                node(
                    7,
                    json!({"SceneMerge": {}}),
                    &[("scenes", 4), ("scenes", 6)],
                ),
                camera_over(9, 1, side),
                scene_render(11, 4, 9, json!("None")),
                scene_render(12, 7, 9, json!("None")),
            ]
        };
        let report = render(RenderRequest {
            scale: Rational { num: 1, den: 2 },
            ..request(&nodes(SIDE), of, None, None)
        });
        let Value::Image(half) = &report.unwrap().outputs[0].1 else {
            panic!("a picture")
        };
        let want = picture(&nodes(SIDE / 2), of, None);
        assert_eq!(half.rect, want.rect);
        assert_eq!(samples(half), samples(&want), "node {of}");
        assert!(samples(half).1.contains(&1.0));
    }
}

/// A matt white-dielectric plane facing an orthographic camera, lit at the
/// middle pixel's centre. At roughness 1 GGX's `D` is `1/π` and its
/// visibility `0.5/(n·l + n·v)`, so with the eye on the normal (`n·v = 1`,
/// `v·h = √((1 + n·l)/2)`) the radiance is `E/203 · n·l · ((1 − F)·c + F·vis)/π`,
/// `F = 0.04 + 0.96·(1 − v·h)⁵`. `E` is the lux of a directional light, or
/// `I/d²` of a point or spot (here `d² = 2`, 45° off the normal). A spot is
/// whole inside its inner cone and `((cos θ − cos outer)/(cos inner − cos
/// outer))²` between the two (`KHR_lights_punctual`).
#[test]
fn each_punctual_light_lights_a_matt_plane_by_its_formula() {
    // The middle pixel's centre is (1/24, −1/24): one unit aside and above it.
    let beside = [1.0 + 1.0 / 24.0, -1.0 / 24.0, -4.0];
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let cone = |inner: f32, outer: f32| {
        json!({"Spot": {"intensity_candela": 812.0, "range": "Unbounded",
            "inner_cone_degrees": inner, "outer_cone_degrees": outer}})
    };
    let sun = json!({"Directional": {"illuminance_lux": 609.0}});
    let falloff = ((half - 0.5) / (3f64.sqrt() / 2.0 - 0.5)).powi(2);
    // The light, its pose, `E/203` and `n·l`.
    let cases = [
        ("sun head on", sun.clone(), [0.0; 3], [0.0; 3], 3.0, 1.0),
        ("sun at 60°", sun, [0.0; 3], [0.0, 60.0, 0.0], 3.0, 0.5),
        (
            "point",
            json!({"Point": {"intensity_candela": 812.0, "range": "Unbounded"}}),
            beside,
            [0.0; 3],
            2.0,
            half,
        ),
        (
            "spot, inside",
            cone(60.0, 80.0),
            beside,
            [0.0; 3],
            2.0,
            half,
        ),
        (
            "spot, falling off",
            cone(30.0, 60.0),
            beside,
            [0.0; 3],
            2.0 * falloff,
            half,
        ),
    ];
    let colour_of_light = [1.0, 0.5, 0.25];
    for (name, kind, at, turn, strength, n_l) in cases {
        let nodes = vec![
            pose(1, [0.0; 3], [0.0; 3]),
            pose(2, [0.0, 0.0, -5.0], [0.0; 3]),
            pose(3, at, turn),
            mesh(
                4,
                json!({"Primitive": {"Plane": {"width": 4.0, "height": 4.0}}}),
                material(matt(), 1.0),
                2,
            ),
            node(
                7,
                json!({"SceneLight": {"light": {"colour": colour_of_light, "kind": kind}}}),
                &[("transform", 3)],
            ),
            node(
                8,
                json!({"SceneMerge": {}}),
                &[("scenes", 4), ("scenes", 7)],
            ),
            camera(9, 1),
            scene_render(10, 8, 9, json!("None")),
        ];
        let (rgb, _) = samples(&picture(&nodes, 10, None));
        let middle = (SIDE / 2 * SIDE + SIDE / 2) as usize * 3;
        let fresnel = 0.04 + 0.96 * (1.0 - ((1.0 + n_l) / 2.0f64).sqrt()).powi(5);
        let visibility = 0.5 / (n_l + 1.0);
        for (c, (base, tint)) in [0.8, 0.6, 0.4].into_iter().zip(colour_of_light).enumerate() {
            let brdf = (1.0 - fresnel) * base + fresnel * visibility;
            let want = strength * n_l * brdf * tint / std::f64::consts::PI;
            let got = f64::from(rgb[middle + c]);
            // A pixel is a mean over its samples, which the spot's fall-off
            // across it lifts by 0.41%.
            assert!(
                (got - want).abs() <= 5e-3 * want,
                "{name} channel {c}: {got} for {want}"
            );
        }
    }
}

/// A pinhole of 90° vertical field over 48 pixels puts the point `(x, y, −z)`
/// at column `24 + 24·x/z`. A plane 1.3 wide centred at `x = 0.3` therefore has
/// its sides at `x = −0.35` and `0.95`; a side pixel's coverage places each to a
/// quarter of a pixel.
#[test]
fn a_meshs_edges_project_by_the_pinhole_formula() {
    for depth in [4.0, 8.0] {
        let nodes = vec![
            pose(1, [0.0; 3], [0.0; 3]),
            pose(2, [0.3, 0.0, -depth], [0.0; 3]),
            mesh(
                4,
                json!({"Primitive": {"Plane": {"width": 1.3, "height": 1.0}}}),
                material(json!("Unlit"), 1.0),
                2,
            ),
            node(
                9,
                json!({"Camera": {"projection": {"Perspective": {
                    "field_of_view": {"VerticalDegrees": {"degrees": 90.0}},
                    "near": 0.1, "far": "Infinite"}},
                    "depth_of_field": "Off",
                    "frame": {"x": 0, "y": 0, "width": SIDE, "height": SIDE}}}),
                &[("transform", 1)],
            ),
            scene_render(10, 4, 9, json!("None")),
        ];
        let (_, alpha) = samples(&picture(&nodes, 10, None));
        let row = &alpha[(SIDE / 2 * SIDE) as usize..][..SIDE as usize];
        let first = row.iter().position(|a| *a > 0.0).unwrap();
        let last = row.iter().rposition(|a| *a > 0.0).unwrap();
        for (got, x) in [
            ((first + 1) as f64 - f64::from(row[first]), -0.35),
            (last as f64 + f64::from(row[last]), 0.95),
        ] {
            let want = 24.0 + 24.0 * x / depth;
            assert!(
                (got - want).abs() <= 0.25,
                "depth {depth}: {got} for {want}"
            );
        }
    }
}

/// The orthographic camera shows 4 units over 48 pixels, 12 pixels a unit. A
/// 2 × 2 picture posed at canvas `(−1.5, −1)` (world `y` up is canvas `y` down)
/// covers columns 6 to 30 and rows 12 to 36, its left column the first twelve
/// pixels of that.
#[test]
fn an_image_plane_shows_its_picture_where_its_pose_puts_it() {
    let (left, right) = ([0.9, 0.3, 0.1], [0.2, 0.5, 0.7]);
    let solid = |uid, rgb: [f32; 3], x: i32, width: u32| {
        node(
            uid,
            json!({"Solid": {"rgb": rgb, "alpha": 1.0, "colour": colour(),
                "rect": {"x": x, "y": 0, "width": width, "height": 2}}}),
            &[],
        )
    };
    let nodes = vec![
        pose(1, [0.0; 3], [0.0; 3]),
        pose(2, [-1.5, -1.0, 0.0], [0.0; 3]),
        solid(3, left, 0, 2),
        solid(4, right, 1, 1),
        node(
            5,
            json!({"Composite": {"blend": {"mode": "Normal", "space": "LinearWorking"},
                "opacity": 1.0}}),
            &[("under", 3), ("over", 4)],
        ),
        node(
            6,
            json!({"SceneImagePlane": {"resampler": "Nearest", "opacity": 1.0,
                "shading": "Unlit"}}),
            &[("image", 5), ("transform", 2)],
        ),
        camera(9, 1),
        scene_render(10, 6, 9, json!("None")),
    ];
    let (rgb, alpha) = samples(&picture(&nodes, 10, None));
    for (i, a) in alpha.iter().enumerate() {
        let (x, y) = (i % SIDE as usize, i / SIDE as usize);
        let inside = (6..30).contains(&x) && (12..36).contains(&y);
        assert_eq!(*a, if inside { 1.0 } else { 0.0 }, "({x}, {y})");
        if inside {
            let want = if x < 18 { left } else { right };
            for (got, want) in rgb[i * 3..i * 3 + 3].iter().zip(want) {
                assert!((got - want).abs() < 1e-6, "({x}, {y}): {got} for {want}");
            }
        }
    }
}

/// Node 2: `path` (node 1) as a solid `depth` deep.
fn extrusion(path: &VectorPath, depth: f64, bevel: &Json, sides: &Json) -> [Node; 2] {
    [
        node(1, json!({"PathLiteral": {"path": path}}), &[]),
        node(
            2,
            json!({"SceneExtrude": {"depth": depth, "bevel": bevel, "sides": sides,
                "material": material(json!("Unlit"), 1.0)}}),
            &[("geometry", 1)],
        ),
    ]
}

/// The square `0..4`, with or without the hole `1..3`, 2 deep. A point is in
/// the solid when it is inside the outline moved in by the bevel's inset at
/// its distance from the nearer cap; the mesh must have exactly the corners of
/// those outlines, face out of that solid and close over it.
#[test]
fn an_extruded_square_is_a_closed_solid_facing_out() {
    const DEPTH: f64 = 2.0;
    let h = std::f64::consts::FRAC_1_SQRT_2;
    // (distance from a cap, inset there), from the cap inwards.
    let square: &[(f64, f64)] = &[(0.0, 0.0)];
    let chamfer: &[(f64, f64)] = &[(0.0, 0.25), (0.25, 0.0)];
    // Two steps round a quarter circle of radius 0.5.
    let round: &[(f64, f64)] = &[(0.0, 0.5), (0.5 * (1.0 - h), 0.5 * (1.0 - h)), (0.5, 0.0)];
    let cut = json!({"Chamfer": {"size": 0.25}});
    let curve = json!({"Round": {"radius": 0.5, "segments": 2}});
    let flat = json!("Flat");
    let smooth = json!({"Smooth": {"max_degrees": 30.0}});
    for (name, holed, bevel, profile, sides) in [
        ("square", false, json!("None"), square, &flat),
        // Corners of 90° are past 30°: smoothing leaves them sharp.
        ("sharp", false, json!("None"), square, &smooth),
        ("hole", true, json!("None"), square, &flat),
        ("chamfer", false, cut.clone(), chamfer, &flat),
        ("round", false, curve, round, &flat),
        ("chamfered hole", true, cut, chamfer, &flat),
    ] {
        let mut subpaths = vec![graph::rect(0.0, 0.0, 4.0, 4.0, PathOp::Combine)];
        if holed {
            subpaths.push(graph::rect(1.0, 1.0, 3.0, 3.0, PathOp::Subtract));
        }
        let nodes = extrusion(&graph::path(subpaths), DEPTH, &bevel, sides);
        let report = render(request(&nodes, 2, None, None)).unwrap();
        let Value::Scene(scene) = &report.outputs[0].1 else {
            panic!("{name}: no scene");
        };
        let SceneContent::Mesh { geometry, .. } = &scene.nodes[0].content else {
            panic!("{name}: no mesh");
        };
        let positions: Vec<[f64; 3]> = geometry
            .positions
            .iter()
            .map(|p| p.map(f64::from))
            .collect();

        // The corners, in the solid's frame (x, −y, z). The caps of a holed
        // outline are also cut above and below the hole's sides.
        let mut corners = Vec::new();
        for (i, &(d, inset)) in profile.iter().enumerate() {
            let (outer, inner) = ([inset, 4.0 - inset], [1.0 - inset, 3.0 + inset]);
            let mut ring = Vec::new();
            for x in 0..2 {
                for y in 0..2 {
                    ring.push([outer[x], outer[y]]);
                    if holed {
                        ring.push([inner[x], inner[y]]);
                        if i == 0 {
                            ring.push([inner[x], outer[y]]);
                        }
                    }
                }
            }
            for [x, y] in ring {
                corners.extend([[x, -y, -d], [x, -y, d - DEPTH]]);
            }
        }
        let same = |a: &[f64; 3], b: &[f64; 3]| (0..3).all(|c| (a[c] - b[c]).abs() < 1e-5);
        for p in &positions {
            assert!(corners.iter().any(|c| same(c, p)), "{name}: {p:?} added");
        }
        for c in &corners {
            assert!(
                positions.iter().any(|p| same(c, p)),
                "{name}: {c:?} missing"
            );
        }

        let solid = |p: [f64; 3]| {
            let (x, y, z) = (p[0], -p[1], p[2]);
            if !(z < 0.0 && z > -DEPTH) {
                return false;
            }
            let t = (-z).min(DEPTH + z);
            let inset = profile
                .windows(2)
                .find(|w| t < w[1].0)
                .map_or(profile[profile.len() - 1].1, |w| {
                    w[0].1 + (t - w[0].0) / (w[1].0 - w[0].0) * (w[1].1 - w[0].1)
                });
            let within = |v: f64, from: f64, to: f64| v > from && v < to;
            let hole =
                holed && within(x, 1.0 - inset, 3.0 + inset) && within(y, 1.0 - inset, 3.0 + inset);
            within(x, inset, 4.0 - inset) && within(y, inset, 4.0 - inset) && !hole
        };
        let key = |p: [f64; 3]| p.map(|c| (c * 1e5).round() as i64);
        let mut edges: HashMap<([i64; 3], [i64; 3]), u32> = HashMap::new();
        for triangle in geometry.indices.as_chunks::<3>().0 {
            let v = triangle.map(|i| positions[i as usize]);
            let along = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|c| b[c] - a[c]);
            let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let (a, b) = (along(v[0], v[1]), along(v[0], v[2]));
            let cross = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            let normal = cross.map(|c| c / dot(cross, cross).sqrt());
            for i in triangle {
                let stated = geometry.normals[*i as usize].map(f64::from);
                assert!(same(&stated, &normal), "{name}: {stated:?} for {normal:?}");
            }
            let centre = [0, 1, 2].map(|c| (v[0][c] + v[1][c] + v[2][c]) / 3.0);
            let off = |by: f64| [0, 1, 2].map(|c| centre[c] + by * normal[c]);
            assert!(
                solid(off(-0.01)) && !solid(off(0.01)),
                "{name}: the face at {centre:?} does not face out"
            );
            // Each side of the triangle, cut at every corner lying on it: a
            // cap may meet two of a neighbour's edges with one of its own.
            for k in 0..3 {
                let (from, to) = (v[k], v[(k + 1) % 3]);
                let d = along(from, to);
                let mut cuts: Vec<(f64, [i64; 3])> = positions
                    .iter()
                    .filter_map(|&p| {
                        let t = dot(along(from, p), d) / dot(d, d);
                        let on = [0, 1, 2].map(|c| from[c] + t * d[c]);
                        (t > 1e-6 && t < 1.0 - 1e-6 && same(&on, &p)).then_some((t, key(p)))
                    })
                    .collect();
                cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
                cuts.dedup_by_key(|c| c.1);
                let mut at = key(from);
                for next in cuts.iter().map(|c| c.1).chain([key(to)]) {
                    *edges.entry((at, next)).or_default() += 1;
                    at = next;
                }
            }
        }
        for (&(a, b), &count) in &edges {
            assert_eq!(
                (count, edges.get(&(b, a))),
                (1, Some(&1)),
                "{name}: the edge {a:?} to {b:?}"
            );
        }
    }
}

#[test]
fn an_extrusion_is_refused_by_field() {
    let square = || graph::path(vec![graph::rect(0.0, 0.0, 4.0, 4.0, PathOp::Combine)]);
    let inverted = VectorPath {
        inverted: true,
        ..square()
    };
    let none = json!("None");
    let flat = json!("Flat");
    let round = |segments| json!({"Round": {"radius": 0.5, "segments": segments}});
    let smooth = |degrees| json!({"Smooth": {"max_degrees": degrees}});
    for (path, depth, bevel, sides, field) in [
        (square(), 0.0, none.clone(), flat.clone(), "depth"),
        (square(), -1.0, none.clone(), flat.clone(), "depth"),
        // Both ends are bevelled: 1.5 twice is past the depth of 2.
        (
            square(),
            2.0,
            json!({"Chamfer": {"size": 1.5}}),
            flat.clone(),
            "bevel",
        ),
        (square(), 2.0, round(0), flat.clone(), "bevel.segments"),
        (square(), 2.0, round(65), flat.clone(), "bevel.segments"),
        (
            square(),
            2.0,
            none.clone(),
            smooth(0.0),
            "sides.Smooth.max_degrees",
        ),
        (
            square(),
            2.0,
            none.clone(),
            smooth(181.0),
            "sides.Smooth.max_degrees",
        ),
        (inverted, 2.0, none, flat, "geometry"),
    ] {
        let nodes = extrusion(&path, depth, &bevel, &sides);
        match render(request(&nodes, 2, None, None)) {
            Err(PixlError::InvalidRequest { field: got, .. }) => {
                assert!(got.ends_with(field), "{got} for {field}");
            }
            other => panic!("{field}: {:?}", other.map(|_| ())),
        }
    }
}

/// A small shape on a large page is made round itself alone, whether it is
/// moved into the page or posed in a scene, and the picture is the one made
/// from the whole page's: asked for by name, a node is made as asked.
#[test]
fn a_moved_shape_is_made_where_it_has_paint() {
    const PAGE: u32 = 400;
    // A 40 × 30 rectangle at (200, 150).
    let corners = [
        [200.0, 150.0],
        [240.0, 150.0],
        [240.0, 180.0],
        [200.0, 180.0],
    ];
    let knots: Vec<Json> = corners
        .iter()
        .map(|c| json!({"anchor": c, "in_ctrl": c, "out_ctrl": c}))
        .collect();
    let path = json!({"subpaths": [{"knots": knots, "closed": true, "op": "Combine"}],
        "fill_rule": "NonZero", "inverted": false});
    let shape = |uid: u64, rgb: [f32; 3]| {
        let fill = json!({"VectorFill": {"canvas": [PAGE, PAGE], "paint": {"Solid": rgb}}});
        [
            node(uid + 1, json!({"PathLiteral": {"path": path}}), &[]),
            node(uid, fill, &[("geometry", uid + 1)]),
        ]
    };
    let clear = json!({"Solid": {"rect": {"x": 0, "y": 0, "width": PAGE, "height": PAGE},
        "rgb": [0.0, 0.0, 0.0], "alpha": 0.0, "colour": colour()}});
    for resampler in ["Nearest", "Bilinear", "CatmullRom", "Lanczos3"] {
        let plane = json!({"SceneImagePlane": {"resampler": resampler, "opacity": 0.8,
            "shading": "Unlit"}});
        let mut nodes = vec![
            node(20, clear.clone(), &[]),
            pose(21, [30.0, -12.5, 0.0], [0.0, 0.0, 25.0]),
            node(
                22,
                json!({"Place": {"resampler": resampler}}),
                &[("image", 10), ("transform", 21)],
            ),
            node(
                23,
                json!({"Composite": {"blend": {"mode": "Normal", "space": "LinearWorking"},
                "opacity": 1.0}}),
                &[("under", 20), ("over", 22)],
            ),
            pose(30, [-180.0, -165.0, 0.0], [0.0, 35.0, 0.0]),
            pose(31, [-220.0, -155.0, 0.0], [20.0, 0.0, 0.0]),
            node(32, plane.clone(), &[("image", 10), ("transform", 30)]),
            node(33, plane, &[("image", 12), ("transform", 31)]),
            node(
                34,
                json!({"SceneMerge": {}}),
                &[("scenes", 32), ("scenes", 33)],
            ),
            pose(35, [0.0; 3], [0.0; 3]),
            node(
                36,
                json!({"Camera": {"projection": {"Orthographic": {"height": 80.0,
                    "depth": "Unclipped"}}, "depth_of_field": "Off",
                    "frame": {"x": 0, "y": 0, "width": 96, "height": 96}}}),
                &[("transform", 35)],
            ),
            scene_render(37, 34, 36, json!("None")),
        ];
        nodes.extend(shape(10, [0.9, 0.2, 0.1]));
        nodes.extend(shape(12, [0.1, 0.3, 0.8]));
        for (out, drawn) in [(23, vec![10u64]), (37, vec![10, 12])] {
            let run = |whole: bool| {
                let mut req = request(&nodes, out, None, None);
                if whole {
                    for &uid in &drawn {
                        let name = format!("whole{uid}");
                        std::sync::Arc::make_mut(&mut req.graph)
                            .outputs
                            .push(Output {
                                name: name.clone(),
                                from: Uid(uid.into()),
                            });
                        req.outputs.push(name);
                    }
                }
                let report = render(req).unwrap();
                let Value::Image(image) = &report.outputs[0].1 else {
                    panic!("a picture");
                };
                let made: Vec<usize> = report
                    .nodes
                    .iter()
                    .filter(|n| n.kind == "VectorFill" || n.kind == "Place")
                    .filter_map(|n| Some(n.rect?.pixels()))
                    .collect();
                (samples(image), made)
            };
            let what = format!("{resampler}, {out}");
            let ((rgb, alpha), made) = run(false);
            let (whole, full) = run(true);
            assert!(alpha.iter().any(|a| *a > 0.5), "{what}: nothing is drawn");
            // Of 160,000: the shape, and the clear pixels a tap may read.
            assert!(made.iter().all(|n| *n <= 92 * 82), "{what}: {made:?}");
            assert!(full.contains(&((PAGE * PAGE) as usize)), "{what}: {full:?}");
            for (a, b) in rgb.iter().zip(&whole.0).chain(alpha.iter().zip(&whole.1)) {
                assert!((a - b).abs() <= 2e-6, "{what}: {a} for {b}");
            }
        }
    }
}
