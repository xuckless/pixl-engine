//! Scenes and deep pictures through the public graph API: closed forms.

use std::sync::Arc;

use serde_json::{Value as Json, json};

use pixl_engine::graph::nodes::pixel_source::{CallerPixels, PixelSamples};
use pixl_engine::graph::value::{MeshGeometry, MorphTarget, SkinVertex};
use pixl_engine::graph::{
    Graph, ImageValue, Input, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan,
    Resources, Uid, Value, render,
};
use pixl_engine::{Limits, PixlError, Rational, Threads, Time};

const SIDE: u32 = 48;

fn node(uid: u64, kind: Json, edges: &[(&str, u64)]) -> Node {
    Node {
        uid: Uid(uid.into()),
        name: format!("n{uid}"),
        kind: serde_json::from_value::<NodeKind>(kind.clone())
            .unwrap_or_else(|e| panic!("{kind}: {e}")),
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
        graph: Graph {
            nodes: nodes.to_vec(),
            outputs: vec![Output {
                name: "image".into(),
                from: Uid(of.into()),
            }],
        },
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
    node(
        uid,
        json!({"Camera": {"projection": {"Orthographic": {"height": 4.0, "depth": "Unclipped"}},
            "depth_of_field": "Off", "frame": {"x": 0, "y": 0, "width": SIDE, "height": SIDE}}}),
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
            "exposure_stops": 0.0, "colour": colour()}}),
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
            json!({"SceneDeep": {"antialiasing": "RotatedGrid4", "shadows": "None"}}),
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
/// elsewhere the sheet as it is without shadows.
#[test]
fn a_box_throws_its_outline_along_the_light() {
    let nodes = |shadows: Json| {
        vec![
            pose(1, [0.0, 0.0, 0.0], [0.0; 3]),
            pose(2, [0.0, 0.0, -10.0], [0.0; 3]),
            pose(3, [0.0, 0.0, -8.0], [0.0; 3]),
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
    let (open, _) = samples(&picture(&nodes(json!("None")), 10, None));
    let maps = json!({"Maps": {"size": 512, "bias": 0.0, "softness": 0}});
    let (cast, _) = samples(&picture(&nodes(maps), 10, None));
    // The light looks along −Z turned 45° about +Y: towards −X.
    let at = |x: f64, y: f64| {
        let px = |v: f64| ((v + 2.0) / 4.0 * f64::from(SIDE)) as usize;
        (px(-y) * SIDE as usize + px(x)) * 3
    };
    let shadow = at(-1.8, 0.0);
    assert!(open[shadow] > 0.0);
    assert_eq!(cast[shadow], 0.0);
    for clear in [at(1.5, 0.0), at(-1.8, 1.5)] {
        assert_eq!(cast[clear], open[clear]);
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
fn textured_request(nodes: &[Node], of: u64, mesh: MeshGeometry, texels: Vec<f32>) -> RenderRequest {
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
        for ((x, y), [tx, ty]) in [(14, 14), (33, 14), (14, 33), (33, 33)].into_iter().zip(seen) {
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
            node(8, json!({"SceneMerge": {}}), &[("scenes", 4), ("scenes", 7)]),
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
