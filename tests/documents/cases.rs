//! One graph a layer kind, and the stacks they make: what `tests/documents.rs`
//! holds to the CPU's contracts and `tests/gpu.rs` to the CPU.

use pixl_engine::graph::lower::comp::graph_from_comp;
use pixl_engine::graph::lower::document::graph_from_document;
use pixl_engine::graph::lower::timeline::{graph_from_timeline, still_key};
use pixl_engine::graph::{Graph, Node, NodeKind, Resources, Uid};
use pixl_engine::{Cicp, CompLibrary, Depth, FontData, FontFormat, Image, Meta, Time};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

pub const SIZE: [u32; 2] = [96, 60];

/// A case: its name, graph, output and time.
pub struct Case {
    pub name: String,
    pub graph: Graph,
    pub output: &'static str,
    pub at: Time,
}

const FONT: &str = "made";
const PICTURE: [u32; 2] = [40, 30];

fn samples() -> Vec<u8> {
    let [w, h] = PICTURE;
    (0..w * h)
        .flat_map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let ring = ((x - 20.0).hypot(y - 15.0) * 0.9).sin();
            [
                (6.0 * x) as u8,
                (127.0 + 120.0 * ring) as u8,
                (8.0 * y) as u8,
                (255.0 * (1.3 - (x - 20.0).hypot(y - 15.0) / 16.0).clamp(0.0, 1.0)) as u8,
            ]
        })
        .collect()
}

fn png() -> Vec<u8> {
    let [w, h] = PICTURE;
    let mut bytes = Vec::new();
    let mut e = png::Encoder::new(&mut bytes, w, h);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    let mut writer = e.write_header().expect("a PNG header");
    writer
        .write_image_data(&samples())
        .expect("a PNG's samples");
    writer.finish().expect("a PNG's end");
    bytes
}

/// What the graphs read by key: the made font, and the timeline's stills, sRGB.
pub fn resources() -> Resources {
    let font = FontData::parse(crate::font::colour_font(), FontFormat::OpenType, 0)
        .expect("the made font");
    let still = Arc::new(Image {
        width: PICTURE[0],
        height: PICTURE[1],
        channels: 4,
        depth: Depth::Eight,
        data: samples(),
        meta: Meta {
            cicp: Some(Cicp {
                primaries: 1,
                transfer: 13,
                matrix: 0,
                full_range: true,
            }),
            ..Meta::default()
        },
    });
    Resources {
        stills: [0, 1]
            .map(|clip| (still_key(0, clip), still.clone()))
            .into(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files: HashMap::new(),
        model_sessions: Vec::new(),
        fonts: [(FONT.to_string(), Arc::new(font))].into(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    }
}

fn placed(offset: [f32; 2], scale: f32, turn: f32) -> Value {
    json!({"offset": offset, "scale": [scale, scale], "rotation_degrees": turn, "anchor": [0.0, 0.0], "warp": null})
}

fn layer(name: &str, kind: Value) -> Value {
    json!({"name": name, "enabled": true, "opacity": 1.0, "blend": {"mode": "Normal", "space": "LinearWorking"},
        "mask": null, "transform": placed([0.0, 0.0], 1.0, 0.0), "kind": kind, "styles": [], "liquify": []})
}

fn with(mut layer: Value, fields: Value) -> Value {
    for (k, v) in fields.as_object().expect("fields") {
        layer[k] = v.clone();
    }
    layer
}

fn path(points: &[[f32; 2]], closed: bool) -> Value {
    let knots: Vec<Value> = points
        .iter()
        .map(
            |p| json!({"anchor": p, "in_ctrl": [p[0] - 4.0, p[1]], "out_ctrl": [p[0] + 4.0, p[1]]}),
        )
        .collect();
    json!({"subpaths": [{"closed": closed, "knots": knots, "op": "Combine"}], "fill_rule": "NonZero", "inverted": false})
}

fn font() -> Value {
    json!({"Resource": {"key": FONT, "fallback_fonts": []}})
}

fn strokes() -> Value {
    let dab = |x: f32, y: f32| json!({"x": x, "y": y, "radius": 0.1, "pressure": 0.9});
    json!({"strokes": [{"dabs": [dab(0.25, 0.3), dab(0.5, 0.6), dab(0.8, 0.4)], "softness": 0.4, "flow": 0.8}]})
}

/// Every layer kind, by name: what draws, then what works on what is below.
fn layers() -> Vec<(&'static str, Value)> {
    let image = json!({"PngBytes": png()});
    let blob = path(
        &[[20.0, 12.0], [70.0, 16.0], [60.0, 50.0], [28.0, 44.0]],
        true,
    );
    let stops = json!([{"position": 0.0, "colour": [0.9, 0.2, 0.1]}, {"position": 1.0, "colour": [0.1, 0.3, 0.9]}]);
    let stroke = |align: &str, dashes: Value| {
        json!({"width": 3.0, "paint": {"Solid": [0.9, 0.8, 0.2]}, "opacity": 0.9, "align": align, "cap": "Round",
            "join": "Round", "miter_limit": 4.0, "dashes": dashes, "dash_offset": 0.0, "width_profile": null})
    };
    let varied = |cap: &str, dashes: Value, align: Value| {
        with(
            stroke("Centre", dashes),
            json!({"cap": cap, "align": align, "dash_offset": 0.6, "paint": {"Pattern": {"source": image, "scale": [1.0, 1.0]}},
                "width_profile": {"points": [[0.1, 0.5], [0.5, 2.0], [0.9, 0.5]]}}),
        )
    };
    let open = path(&[[14.0, 40.0], [40.0, 14.0], [82.0, 46.0]], false);
    let srgb = json!({"Encoded": {"space": "Srgb", "intent": "RelativeColorimetric", "black_point_compensation": false}});
    let grade = json!({"space": srgb, "ops": [{"Cdl": {"slope": {"r": 1.4, "g": 1.4, "b": 1.4}, "offset": {"r": 0.02, "g": 0.02, "b": 0.02}, "power": {"r": 0.9, "g": 0.9, "b": 0.9}, "saturation": 1.2}}]});
    let paint = |tip: Value| {
        json!({"Paint": {"colour": [0.2, 0.7, 0.9], "strokes": strokes(), "pen": "Unstated", "tip": tip,
            "dynamics": {"seed": 3, "size_jitter": 0.3, "opacity_jitter": 0.2, "scatter": 0.2}}})
    };
    let child = with(
        layer(
            "child",
            json!({"Vector": {"path": blob, "fill": {"Solid": [0.8, 0.1, 0.5]}, "stroke": null}}),
        ),
        json!({"opacity": 0.8, "blend": {"mode": "Multiply", "space": srgb}}),
    );
    vec![
        (
            "solid",
            with(
                layer("solid", json!({"Solid": {"colour": [0.3, 0.5, 0.2]}})),
                json!({"opacity": 0.6}),
            ),
        ),
        (
            "gradient",
            layer(
                "gradient",
                json!({"Gradient": {"from": [0.9, 0.7, 0.4], "to": [0.1, 0.2, 0.5], "start": [0.0, 0.0], "end": [1.0, 1.0]}}),
            ),
        ),
        (
            "image",
            with(
                layer(
                    "image",
                    json!({"Image": {"source": image, "resampler": "Bilinear"}}),
                ),
                json!({"transform": placed([24.0, 9.0], 1.4, 12.0), "opacity": 0.9}),
            ),
        ),
        (
            "smart_image",
            with(
                layer(
                    "smart_image",
                    json!({"SmartImage": {"source": image, "resampler": "CatmullRom", "filters": [grade]}}),
                ),
                json!({"transform": placed([30.0, 6.0], 1.2, 0.0)}),
            ),
        ),
        (
            "vector",
            layer(
                "vector",
                json!({"Vector": {"path": blob, "stroke": stroke("Centre", json!([])),
            "fill": {"LinearGradient": {"stops": stops, "start": [20.0, 12.0], "end": [70.0, 50.0]}}}}),
            ),
        ),
        (
            "vector_stack",
            layer(
                "vector_stack",
                json!({"VectorStack": {"path": blob,
            "fills": [{"Solid": [0.1, 0.4, 0.3]}, {"RadialGradient": {"stops": stops, "centre": [45.0, 30.0], "radius": 25.0}}],
            "strokes": [stroke("Outside", json!([])), stroke("Centre", json!([2.0, 1.3]))]}}),
            ),
        ),
        (
            "strokes_varied",
            layer(
                "strokes_varied",
                json!({"VectorStack": {"path": open, "fills": [{"Pattern": {"source": image, "scale": [0.4, 0.7]}}], "strokes": [
                    varied("Butt", json!([]), json!("Centre")),
                    varied("Square", json!([3.0, 0.8, 0.5, 0.8]), json!("Centre"))]}}),
            ),
        ),
        (
            "loop_varied",
            layer(
                "loop_varied",
                json!({"VectorStack": {"path": blob, "fills": [], "strokes": [
                    varied("Round", json!([]), json!("Inside")),
                    varied("Round", json!([1.5, 1.0]), json!("Outside"))]}}),
            ),
        ),
        (
            "text",
            layer(
                "text",
                json!({"Text": {"text": "ABBA", "at": [8.0, 38.0], "size_px": 18.0, "colour": [1.0, 1.0, 1.0], "font": font(), "frames": []}}),
            ),
        ),
        (
            "text_on_path",
            layer(
                "text_on_path",
                json!({"TextOnPath": {"text": "ABABA", "path": path(&[[10.0, 40.0], [50.0, 20.0], [88.0, 42.0]], false),
            "size_px": 12.0, "colour": [1.0, 0.9, 0.2], "font": font(), "start_offset": 6.0}}),
            ),
        ),
        ("paint_round", layer("paint_round", paint(json!("Round")))),
        (
            "paint_flat",
            layer(
                "paint_flat",
                paint(json!({"Flat": {"angle_degrees": 30.0}})),
            ),
        ),
        (
            "pattern_paint",
            layer(
                "pattern_paint",
                json!({"PatternPaint": {"source": image, "strokes": strokes(), "scale": 0.5}}),
            ),
        ),
        (
            "masked",
            with(
                layer("masked", json!({"Solid": {"colour": [0.9, 0.2, 0.2]}})),
                json!({"mask": radial(), "blend": {"mode": "Screen", "space": srgb}}),
            ),
        ),
        (
            "styled",
            with(
                layer(
                    "styled",
                    json!({"Vector": {"path": blob, "fill": {"Solid": [0.5, 0.5, 0.9]}, "stroke": null}}),
                ),
                json!({"styles": [
                {"DropShadow": {"colour": [0.0, 0.0, 0.0], "opacity": 0.6, "offset": [3.0, 4.0], "radius": 3.0}},
                {"OuterGlow": {"colour": [1.0, 0.9, 0.5], "opacity": 0.5, "radius": 4.0}},
                {"InnerGlow": {"colour": [0.9, 1.0, 0.9], "opacity": 0.5, "radius": 3.0}},
                {"Bevel": {"size": 3.0, "highlight": [1.0, 1.0, 1.0], "shadow": [0.0, 0.0, 0.1], "angle_degrees": 120.0}},
                {"Stroke": {"width": 2.0, "paint": {"Solid": [0.1, 0.1, 0.1]}, "align": "Outside"}}]}),
            ),
        ),
        (
            "warped",
            with(
                layer(
                    "warped",
                    json!({"Image": {"source": image, "resampler": "Bilinear"}}),
                ),
                json!({
            "transform": {"offset": [20.0, 8.0], "scale": [1.5, 1.5], "rotation_degrees": -8.0, "anchor": [0.0, 0.0],
                "warp": {"cols": 3, "rows": 2, "offsets": [[0.0, 0.0], [2.0, 3.0], [0.0, 0.0], [0.0, 0.0], [-2.0, 2.0], [1.0, 0.0]]}},
            "liquify": [{"dabs": [{"x": 0.5, "y": 0.5, "radius": 0.3, "push": [3.0, -2.0]}]}]}),
            ),
        ),
        (
            "group",
            with(
                layer(
                    "group",
                    json!({"Group": {"isolation": "Isolated", "children": [child]}}),
                ),
                json!({"opacity": 0.7, "transform": placed([4.0, 3.0], 0.9, 5.0)}),
            ),
        ),
        (
            "pass_through",
            layer(
                "pass_through",
                json!({"Group": {"isolation": "PassThrough", "children": [child]}}),
            ),
        ),
        (
            "pass_through_faded",
            with(
                layer(
                    "pass_through_faded",
                    json!({"Group": {"isolation": "PassThrough", "children": [child]}}),
                ),
                json!({"opacity": 0.5, "mask": radial()}),
            ),
        ),
        (
            "adjustment",
            layer(
                "adjustment",
                json!({"Adjustment": {"layer": {"name": "grade", "enabled": true, "mask": radial(), "opacity": 0.8,
            "blend": {"mode": "Normal", "space": "LinearWorking"}, "stages": [grade]}}}),
            ),
        ),
        (
            "smudge",
            layer(
                "smudge",
                json!({"Smudge": {"strokes": strokes(), "strength": 0.7}}),
            ),
        ),
        (
            "mixer",
            layer(
                "mixer",
                json!({"Mixer": {"colour": [0.9, 0.3, 0.1], "strokes": strokes(), "mix_strength": 0.5}}),
            ),
        ),
        (
            "erase",
            layer("erase", json!({"Erase": {"strokes": strokes()}})),
        ),
    ]
}

fn radial() -> Value {
    json!({"edge": null, "invert": false, "components": [{"mode": "Add", "opacity": 1.0, "invert": false, "refine": null, "smooth": 0.0, "contrast": 0.0, "shift": 0.0,
        "feather": {"radius": 0.05, "edge": "Zero"},
        "shape": {"RadialGradient": {"centre": {"x": 0.5, "y": 0.5}, "radii": {"x": 0.7, "y": 0.4}, "rotation": 15.0, "feather": 0.4, "ramp": "Smoothstep"}}}]})
}

/// The nodes of `graph` that read a file or a still, as a device render names
/// them: those inside a `Subgraph` by the ids they get when it is inlined.
#[allow(dead_code)] // only the device suite places nodes
pub fn sources(graph: &Graph, within: Option<Uid>) -> Vec<Uid> {
    let of = |n: &Node| {
        let uid = within.map_or(n.uid, |outer| Uid::derive(outer, &n.uid.to_string()));
        match &*n.kind {
            NodeKind::RasterImage(_) | NodeKind::Still(_) => vec![uid],
            NodeKind::Subgraph(inner) => sources(&inner.graph, Some(uid)),
            _ => Vec::new(),
        }
    };
    graph.nodes.iter().flat_map(of).collect()
}

fn document(name: &str, layers: Vec<Value>) -> Case {
    let stated = json!({"width": SIZE[0], "height": SIZE[1], "layers": layers});
    let document = serde_json::from_value(stated).unwrap_or_else(|e| panic!("{name}: {e}"));
    Case {
        name: format!("document_{name}"),
        graph: graph_from_document(&document, Uid(0), None)
            .unwrap_or_else(|e| panic!("{name}: {e}")),
        output: "picture",
        at: Time::ZERO,
    }
}

fn seconds(num: i64, den: u32) -> Value {
    json!({"ticks": num, "timescale": den})
}

/// From `from` to `to` over the first two seconds.
fn moving(from: Value, to: Value) -> Value {
    let key = |at: i64, value: &Value| json!({"at": seconds(at, 1), "value": value, "easing": "Smoothstep"});
    json!({"Animated": {"keys": [key(0, &from), key(2, &to)]}})
}

fn comps() -> Vec<Case> {
    let kinds: HashMap<_, _> = layers().into_iter().collect();
    let still = json!({"opacity": null, "offset": null, "scale": null, "rotation_degrees": null});
    let of = |name: &str, kind: Value| {
        json!({"name": name, "kind": kind, "parent": null, "matte": null, "depth": null, "transform4": null,
            "animation": still, "expressions": [], "motion_blur": null, "enabled": true})
    };
    let drawn = |name: &str, kind: &str| of(name, json!({"Document": kinds[kind]}));
    let comp = |name: &str, ordering: &str, layers: Vec<Value>| json!({"name": name, "width": SIZE[0], "height": SIZE[1], "layers": layers, "ordering": ordering});
    let ground = || drawn("ground", "gradient");
    let nested = comp("library", "Painter", vec![ground(), drawn("word", "text")]);
    let cases = [
        (
            "animated",
            "Painter",
            vec![
                ground(),
                with(
                    drawn("shape", "vector"),
                    json!({"animation": {
            "opacity": moving(json!(0.2), json!(1.0)), "offset": moving(json!([0.0, 0.0]), json!([20.0, 8.0])),
            "scale": moving(json!([1.0, 1.0]), json!([0.6, 0.8])), "rotation_degrees": moving(json!(0.0), json!(40.0))}}),
                ),
            ],
        ),
        (
            "parented",
            "Painter",
            vec![
                ground(),
                with(
                    of("null", json!("Null")),
                    json!({"animation": {
            "opacity": null, "offset": moving(json!([0.0, 0.0]), json!([16.0, 6.0])), "scale": null, "rotation_degrees": null}}),
                ),
                with(drawn("shape", "image"), json!({"parent": "null"})),
            ],
        ),
        (
            "matte_luma",
            "Painter",
            vec![
                drawn("ground", "gradient"),
                with(
                    drawn("shape", "solid"),
                    json!({"matte": {"source": "ground", "mode": "Luma"}}),
                ),
            ],
        ),
        (
            "matte_alpha",
            "Painter",
            vec![
                drawn("shape", "vector"),
                with(
                    drawn("over", "solid"),
                    json!({"matte": {"source": "shape", "mode": "AlphaInverted"}}),
                ),
            ],
        ),
        (
            "motion_blur",
            "Painter",
            vec![
                ground(),
                with(
                    drawn("shape", "vector"),
                    json!({"motion_blur": {"span_secs": 0.5, "samples": 5},
            "animation": {"opacity": null, "offset": moving(json!([0.0, 0.0]), json!([40.0, 0.0])), "scale": null, "rotation_degrees": null}}),
                ),
            ],
        ),
        (
            "expression",
            "Painter",
            vec![
                ground(),
                with(
                    drawn("shape", "vector"),
                    json!({"expressions": [{"target": "OffsetX", "expr": "10 * time"}]}),
                ),
            ],
        ),
        (
            "nested",
            "DepthSorted",
            vec![
                with(
                    of("inner", json!({"CompRef": "library"})),
                    json!({"depth": 5.0}),
                ),
                with(drawn("shape", "styled"), json!({"depth": 1.0})),
            ],
        ),
    ];
    let mut library = CompLibrary::empty();
    library
        .add(serde_json::from_value(nested).expect("the nested comp"))
        .expect("a library of one");
    cases
        .into_iter()
        .map(|(name, ordering, layers)| {
            let comp = serde_json::from_value(comp(name, ordering, layers))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            Case {
                name: format!("comp_{name}"),
                graph: graph_from_comp(&comp, &library, Uid(0))
                    .unwrap_or_else(|e| panic!("{name}: {e}")),
                output: "image",
                at: Time {
                    ticks: 3,
                    timescale: 4,
                },
            }
        })
        .collect()
}

/// Two clips crossfading under a title that dips in, on a graded track.
fn timeline() -> Case {
    let clip = |name: &str, source: Value, start: i64, length: i64, ins: Value, out: Value| {
        json!({"name": name, "source": source, "start": seconds(start, 1), "duration": seconds(length, 1), "trim_start": seconds(0, 1),
            "speed": {"Constant": {"num": 1, "den": 1}}, "between": "Asked", "reverse": false, "freeze_at": null, "opacity": {"Constant": 0.9},
            "offset": moving(json!([0.0, 0.0]), json!([10.0, 4.0])), "transition_in": ins, "transition_out": out})
    };
    let still = json!({"Still": {"PngBytes": png()}});
    let title = json!({"Title": {"text": "BAB", "at": [10.0, 40.0], "size_px": 16.0, "colour": [1.0, 1.0, 1.0], "font": font()}});
    let fade = json!({"kind": "Crossfade", "duration": seconds(1, 1)});
    let dip = json!({"kind": {"DipToColour": [0.8, 0.1, 0.1]}, "duration": seconds(2, 1)});
    let grade = json!({"layers": [{"name": "track", "enabled": true, "mask": null, "opacity": 1.0, "blend": {"mode": "Normal", "space": "LinearWorking"},
        "stages": [{"space": "LinearWorking", "ops": [{"Cdl": {"slope": {"r": 1.4, "g": 1.4, "b": 1.4}, "offset": {"r": 0.02, "g": 0.02, "b": 0.02}, "power": {"r": 0.9, "g": 0.9, "b": 0.9}, "saturation": 1.2}}]}]}]});
    let track = |name: &str, grade: Value, clips: Vec<Value>| json!({"name": name, "disabled": false, "grade": grade, "clips": clips});
    let stated = json!({"width": SIZE[0], "height": SIZE[1], "fps": {"fps": {"num": 24, "den": 1}}, "audio_tracks": [], "video_tracks": [
        track("pictures", grade, vec![clip("a", still.clone(), 0, 2, json!(null), fade.clone()), clip("b", still, 2, 2, fade, json!(null))]),
        track("titles", json!(null), vec![clip("t", title, 1, 3, dip, json!(null))]),
    ]});
    let timeline = serde_json::from_value(stated).unwrap_or_else(|e| panic!("timeline: {e}"));
    Case {
        name: "timeline".into(),
        graph: graph_from_timeline(&timeline, Uid(0)).unwrap_or_else(|e| panic!("timeline: {e}")),
        output: "image",
        at: Time {
            ticks: 7,
            timescale: 4,
        },
    }
}

pub fn cases() -> Vec<Case> {
    let all = layers();
    let ground = all[1].1.clone();
    let mut cases: Vec<Case> = all
        .iter()
        .map(|(name, l)| document(name, vec![ground.clone(), l.clone()]))
        .collect();
    let stack = |keep: &dyn Fn(&str) -> bool| -> Vec<Value> {
        all.iter()
            .filter(|(n, _)| keep(n))
            .map(|(_, l)| l.clone())
            .collect()
    };
    cases.push(document("bare", stack(&|n| n == "vector")));
    cases.push(document("every_layer", stack(&|n| n != "solid")));
    cases.extend(comps());
    cases.push(timeline());
    cases
}
