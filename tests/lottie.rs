//! `export_lottie`: a comp written as Lottie 5.7.4 JSON, driven through
//! the public API. Expected values come from the stated formulas (the
//! document transform restated in Lottie terms, sRGB encoding of linear
//! grey, normalised Bézier tangents from the easing derivatives), not
//! copied from the implementation's output.

use pixl_engine::*;
use serde_json::Value;

fn idt() -> LayerTransform {
    LayerTransform {
        offset: [0.0, 0.0],
        scale: [1.0, 1.0],
        rotation_degrees: 0.0,
        anchor: [0.0, 0.0],
        warp: None,
    }
}

fn doc_layer(name: &str, kind: DocumentLayerKind) -> DocumentLayer {
    DocumentLayer {
        name: name.to_string(),
        enabled: true,
        opacity: 1.0,
        blend: Blend::NORMAL,
        mask: None,
        transform: idt(),
        styles: Vec::new(),
        liquify: Vec::new(),
        kind,
    }
}

fn no_anim() -> AnimLayer {
    AnimLayer {
        opacity: None,
        offset: None,
        scale: None,
        rotation_degrees: None,
    }
}

fn comp_layer(name: &str, kind: CompKind) -> CompLayer {
    CompLayer {
        name: name.to_string(),
        kind,
        parent: None,
        matte: None,
        depth: None,
        transform4: None,
        animation: no_anim(),
        expressions: Vec::new(),
        motion_blur: None,
        enabled: true,
        space: None,
    }
}

fn solid(name: &str, colour: [f32; 3]) -> CompLayer {
    comp_layer(
        name,
        CompKind::Document(doc_layer(name, DocumentLayerKind::Solid { colour })),
    )
}

fn comp(name: &str, w: u32, h: u32, layers: Vec<CompLayer>) -> Comp {
    Comp {
        name: name.to_string(),
        width: w,
        height: h,
        layers,
        ordering: LayerOrdering::Painter,
    }
}

fn request(c: Comp) -> LottieExportRequest {
    LottieExportRequest {
        comp: c,
        library: CompLibrary::empty(),
        start: Time::ZERO,
        end: Time {
            ticks: 1,
            timescale: 1,
        },
        fps: FrameRate::FPS_30,
        limits: None,
        cancel: None,
    }
}

fn export(c: Comp) -> (Value, LottieExportReport) {
    let report = export_lottie(request(c)).unwrap();
    let value: Value = serde_json::from_str(&report.json).unwrap();
    (value, report)
}

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn solid_layers_are_ty1_with_srgb_colours() {
    let c = comp(
        "Solids",
        100,
        80,
        vec![
            solid("red", [1.0, 0.0, 0.0]),
            solid("grey", [0.5, 0.5, 0.5]),
        ],
    );
    let (v, report) = export(c);
    assert_eq!(v["v"], "5.7.4");
    assert_eq!(v["fr"], 30.0);
    assert_eq!(v["ip"], 0);
    assert_eq!(v["op"], 30);
    assert_eq!(v["w"], 100);
    assert_eq!(v["h"], 80);
    assert_eq!(v["nm"], "Solids");
    assert!(report.skipped.is_empty(), "{:?}", report.skipped);
    assert_eq!(report.stats.layers, 2);
    assert_eq!(report.stats.comps, 0);
    assert_eq!(report.stats.keyframes, 0);

    let layers = v["layers"].as_array().unwrap();
    // Lottie lists the topmost first, so the comp's last layer leads.
    let red = &layers[1];
    assert_eq!(red["ty"], 1);
    assert_eq!(red["ind"], 1);
    // Linear PixlRGB red is outside sRGB gamut and clamps to pure red.
    assert_eq!(red["sc"], "#ff0000");
    assert_eq!(red["sw"], 100);
    assert_eq!(red["sh"], 80);
    assert_eq!(red["ks"]["o"], serde_json::json!({"a": 0, "k": 100.0}));
    assert_eq!(red["ks"]["p"]["k"], serde_json::json!([0.0, 0.0]));

    // Linear grey 0.5 on the neutral axis encodes to sRGB ~0.7354.
    let hex = layers[0]["sc"].as_str().unwrap();
    assert_eq!(layers[0]["ty"], 1);
    for i in 0..3 {
        let byte = u8::from_str_radix(&hex[1 + i * 2..3 + i * 2], 16).unwrap();
        let encoded = f64::from(byte) / 255.0;
        let expect = 1.055 * 0.5f64.powf(1.0 / 2.4) - 0.055;
        assert!(approx(encoded, expect, 0.01), "{encoded} vs {expect}");
    }
}

#[test]
fn vector_rect_is_a_shape_group_with_path_fill_and_stroke() {
    let corner = |p: [f32; 2]| Knot {
        anchor: p,
        in_ctrl: p,
        out_ctrl: p,
    };
    let path = VectorPath {
        subpaths: vec![Subpath {
            closed: true,
            knots: vec![
                corner([10.0, 10.0]),
                corner([50.0, 10.0]),
                corner([50.0, 30.0]),
                corner([10.0, 30.0]),
            ],
            op: PathOp::Combine,
        }],
        fill_rule: FillRule::EvenOdd,
        inverted: false,
    };
    let stroke = VectorStroke {
        width: 2.0,
        paint: VectorPaint::Solid([0.0, 0.0, 1.0]),
        opacity: 0.5,
        align: StrokeAlign::Centre,
        cap: LineCap::Round,
        join: LineJoin::Miter,
        miter_limit: 4.0,
        dashes: vec![0.5, 1.5],
        dash_offset: 0.25,
        width_profile: None,
    };
    let mut layer = comp_layer(
        "rect",
        CompKind::Document(doc_layer(
            "rect",
            DocumentLayerKind::Vector {
                path,
                fill: Some(VectorPaint::Solid([1.0, 0.0, 0.0])),
                stroke: Some(stroke),
            },
        )),
    );
    layer.animation.offset = Some(Param::Constant([3.0, 4.0]));
    // Wrap the transform offset through the document layer instead:
    // a Constant animation leaves the wrapped value (comp semantics),
    // so state the offset on the layer.
    if let CompKind::Document(dl) = &mut layer.kind {
        dl.transform.offset = [3.0, 4.0];
        dl.transform.anchor = [2.0, 1.0];
    }
    let (v, report) = export(comp("Shapes", 100, 100, vec![layer]));
    assert!(report.skipped.is_empty(), "{:?}", report.skipped);
    let l = &v["layers"][0];
    assert_eq!(l["ty"], 4);
    // ks.p = anchor + offset; ks.a = anchor.
    assert_eq!(l["ks"]["a"]["k"], serde_json::json!([2.0, 1.0]));
    assert_eq!(l["ks"]["p"]["k"], serde_json::json!([5.0, 5.0]));
    assert_eq!(l["ks"]["s"]["k"], serde_json::json!([100.0, 100.0]));

    let shapes = l["shapes"].as_array().unwrap();
    assert_eq!(shapes.len(), 1);
    assert_eq!(shapes[0]["ty"], "gr");
    let it = shapes[0]["it"].as_array().unwrap();
    let sh = it.iter().find(|i| i["ty"] == "sh").unwrap();
    let k = &sh["ks"]["k"];
    assert_eq!(k["c"], true);
    let verts = k["v"].as_array().unwrap();
    assert_eq!(verts.len(), 4);
    assert_eq!(verts[0], serde_json::json!([10.0, 10.0]));
    assert_eq!(verts[2], serde_json::json!([50.0, 30.0]));
    // Corner knots: zero tangents.
    assert_eq!(k["i"][0], serde_json::json!([0.0, 0.0]));
    assert_eq!(k["o"][1], serde_json::json!([0.0, 0.0]));

    let fl = it.iter().find(|i| i["ty"] == "fl").unwrap();
    assert_eq!(fl["r"], 2); // EvenOdd
    let fc = fl["c"]["k"].as_array().unwrap();
    assert_eq!(fc.len(), 4);
    assert!(approx(fc[0].as_f64().unwrap(), 1.0, 1e-4));
    assert_eq!(fc[3], 1.0);

    let st = it.iter().find(|i| i["ty"] == "st").unwrap();
    assert_eq!(st["w"]["k"], 2.0);
    assert_eq!(st["o"]["k"], 50.0);
    assert_eq!(st["lc"], 2); // Round
    assert_eq!(st["lj"], 1); // Miter
    let d = st["d"].as_array().unwrap();
    // Dashes are width multiples in the document, px in Lottie.
    assert_eq!(d[0]["n"], "d");
    assert_eq!(d[0]["v"]["k"], 1.0);
    assert_eq!(d[1]["n"], "g");
    assert_eq!(d[1]["v"]["k"], 3.0);
    assert_eq!(d[2]["n"], "o");
    assert_eq!(d[2]["v"]["k"], 0.5);
    assert_eq!(it.last().unwrap()["ty"], "tr");
    // The earlier item draws on top: the stroke before the fill.
    let order: Vec<_> = it.iter().map(|i| i["ty"].as_str().unwrap()).collect();
    assert_eq!(order, ["sh", "st", "fl", "tr"]);
}

#[test]
fn animated_opacity_exports_keyframes_with_normalised_tangents() {
    let mut layer = solid("fade", [0.0, 0.0, 0.0]);
    layer.animation.opacity = Some(Param::Animated(Track {
        keys: vec![
            Keyframe {
                at: Time::ZERO,
                value: 1.0,
                easing: Easing::Linear,
            },
            Keyframe {
                at: Time {
                    ticks: 1,
                    timescale: 1,
                },
                value: 0.0,
                easing: Easing::Linear,
            },
        ],
    }));
    let (v, report) = export(comp("Fade", 16, 16, vec![layer]));
    assert_eq!(report.stats.keyframes, 2);
    let o = &v["layers"][0]["ks"]["o"];
    assert_eq!(o["a"], 1);
    let keys = o["k"].as_array().unwrap();
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0]["t"], 0);
    assert_eq!(keys[0]["s"], serde_json::json!([100.0]));
    assert_eq!(keys[1]["t"], 30);
    assert_eq!(keys[1]["s"], serde_json::json!([0.0]));
    // Linear segment: handles at 1/3 and 2/3 of (segment, delta).
    assert!(approx(
        keys[0]["o"]["x"][0].as_f64().unwrap(),
        1.0 / 3.0,
        0.001
    ));
    assert!(approx(
        keys[0]["o"]["y"][0].as_f64().unwrap(),
        1.0 / 3.0,
        0.001
    ));
    assert!(approx(
        keys[0]["i"]["x"][0].as_f64().unwrap(),
        2.0 / 3.0,
        0.001
    ));
    assert!(approx(
        keys[0]["i"]["y"][0].as_f64().unwrap(),
        2.0 / 3.0,
        0.001
    ));
    // A segment's tangents stand on the key it leaves.
    assert!(keys[1].get("i").is_none() && keys[1].get("o").is_none());
}

#[test]
fn animated_offset_keys_position_as_anchor_plus_offset() {
    let mut layer = solid("mover", [0.0, 0.0, 0.0]);
    if let CompKind::Document(dl) = &mut layer.kind {
        dl.transform.anchor = [10.0, 20.0];
    }
    layer.animation.offset = Some(Param::Animated(Track {
        keys: vec![
            Keyframe {
                at: Time::ZERO,
                value: [1.0, 2.0],
                easing: Easing::Smoothstep,
            },
            Keyframe {
                at: Time {
                    ticks: 1,
                    timescale: 1,
                },
                value: [11.0, 22.0],
                easing: Easing::Linear,
            },
        ],
    }));
    let (v, _report) = export(comp("Move", 100, 100, vec![layer]));
    let p = &v["layers"][0]["ks"]["p"];
    assert_eq!(p["a"], 1);
    let keys = p["k"].as_array().unwrap();
    assert_eq!(keys[0]["s"], serde_json::json!([11.0, 22.0]));
    assert_eq!(keys[1]["s"], serde_json::json!([21.0, 42.0]));
    // Smoothstep out of the first key: out tangent y = 0 (flat start).
    assert!(approx(keys[0]["o"]["y"][0].as_f64().unwrap(), 0.0, 0.001));
    assert!(approx(keys[0]["o"]["y"][1].as_f64().unwrap(), 0.0, 0.001));
    assert!(approx(
        keys[0]["o"]["x"][0].as_f64().unwrap(),
        1.0 / 3.0,
        0.001
    ));
}

#[test]
fn null_parent_link_uses_one_based_ind() {
    let mut child = solid("child", [1.0, 0.0, 0.0]);
    child.parent = Some("ctrl".to_string());
    let null = comp_layer("ctrl", CompKind::Null);
    let (v, _) = export(comp("Parented", 10, 10, vec![null, child]));
    let layers = v["layers"].as_array().unwrap();
    assert_eq!(layers[1]["ty"], 3);
    assert_eq!(layers[1]["ind"], 1);
    assert_eq!(layers[0]["parent"], 1);
    assert_eq!(layers[0]["ind"], 2);
}

#[test]
fn matte_writes_tt_and_td() {
    let mut subject = solid("subject", [1.0, 1.0, 1.0]);
    subject.matte = Some(MatteRef {
        source: "mask-src".to_string(),
        mode: MatteMode::Alpha,
    });
    let src = solid("mask-src", [1.0, 0.0, 0.0]);
    let other = solid("other", [0.0, 0.0, 0.0]);
    let (v, _) = export(comp("Matted", 10, 10, vec![subject, other, src]));
    let layers = v["layers"].as_array().unwrap();
    // The matte source stands directly above its layer, for players
    // that ignore `tp`.
    let names: Vec<_> = layers.iter().map(|l| l["nm"].as_str().unwrap()).collect();
    assert_eq!(names, ["other", "mask-src", "subject"]);
    assert_eq!(layers[2]["tt"], 1);
    assert_eq!(layers[2]["tp"], 3);
    assert_eq!(layers[1]["td"], 1);
    assert!(layers[1].get("hd").is_none());
}

#[test]
fn compref_becomes_precomp_asset() {
    let inner = comp("inner", 20, 20, vec![solid("in", [0.0, 1.0, 0.0])]);
    let mut library = CompLibrary::empty();
    library.add(inner).unwrap();
    let outer_layer = comp_layer("nested", CompKind::CompRef("inner".to_string()));
    let mut req = request(comp("Outer", 40, 40, vec![outer_layer]));
    req.library = library;
    let report = export_lottie(req).unwrap();
    let v: Value = serde_json::from_str(&report.json).unwrap();
    assert_eq!(report.stats.comps, 1);
    assert_eq!(report.stats.layers, 2); // the precomp layer + its solid
    let l = &v["layers"][0];
    assert_eq!(l["ty"], 0);
    assert_eq!(l["refId"], "comp_inner");
    let assets = v["assets"].as_array().unwrap();
    assert_eq!(assets.len(), 1);
    assert_eq!(assets[0]["id"], "comp_inner");
    assert_eq!(assets[0]["w"], 20);
    assert_eq!(assets[0]["layers"][0]["ty"], 1);
    assert_eq!(assets[0]["layers"][0]["nm"], "in");
}

#[test]
fn adjustment_and_text_on_path_are_skipped_with_hidden_nulls() {
    let mut prim = Primary::IDENTITY;
    prim.exposure = 1.0;
    let gl = GradeLayer {
        name: "adj".to_string(),
        enabled: true,
        opacity: 1.0,
        mask: None,
        blend: Blend::NORMAL,
        stages: vec![GradeStage {
            space: GradeSpace::LinearWorking,
            ops: vec![GradeOp::Primary(prim)],
        }],
    };
    let adj = comp_layer(
        "adj",
        CompKind::Document(doc_layer(
            "adj",
            DocumentLayerKind::Adjustment { layer: gl },
        )),
    );
    let on_path = comp_layer(
        "label",
        CompKind::Document(doc_layer(
            "label",
            DocumentLayerKind::TextOnPath {
                text: "HI".to_string(),
                path: VectorPath {
                    subpaths: Vec::new(),
                    fill_rule: FillRule::NonZero,
                    inverted: false,
                },
                size_px: 12.0,
                colour: [1.0, 0.0, 0.0],
                font: TextFont::Resource {
                    key: "made".to_string(),
                    fallback_fonts: Vec::new(),
                },
                start_offset: 0.0,
            },
        )),
    );
    let (v, report) = export(comp("Skips", 10, 10, vec![adj, on_path]));
    assert!(
        report
            .skipped
            .iter()
            .any(|s| s.contains("adj") && s.contains("adjustment")),
        "{:?}",
        report.skipped
    );
    assert!(
        report.skipped.iter().any(|s| s.contains("text on a path")),
        "{:?}",
        report.skipped
    );
    let layers = v["layers"].as_array().unwrap();
    assert_eq!(layers.len(), 2);
    for l in layers {
        assert_eq!(l["ty"], 3);
        assert_eq!(l["hd"], 1);
    }
}

#[test]
fn text_layer_is_ty5_with_minimal_document() {
    let layer = comp_layer(
        "title",
        CompKind::Document(doc_layer(
            "title",
            DocumentLayerKind::Text {
                text: "HEL\nLO".to_string(),
                at: [4.0, 6.0],
                size_px: 20.0,
                colour: [1.0, 0.0, 0.0],
                font: TextFont::Resource {
                    key: "made".to_string(),
                    fallback_fonts: Vec::new(),
                },
                frames: Vec::new(),
            },
        )),
    );
    let (v, report) = export(comp("Texty", 100, 50, vec![layer]));
    let l = &v["layers"][0];
    assert_eq!(l["ty"], 5);
    let s = &l["t"]["d"]["k"][0]["s"];
    // Lottie breaks a line on a carriage return.
    assert_eq!(s["t"], "HEL\rLO");
    assert_eq!(s["lh"], 25.0);
    assert_eq!(s["f"], "");
    assert_eq!(s["s"], 20.0);
    let fc = s["fc"].as_array().unwrap();
    assert!(approx(fc[0].as_f64().unwrap(), 1.0, 1e-4));
    // `t.p` is Lottie's text path; `at` and a 0.8 size ascent put the
    // baseline origin there through the anchor.
    assert!(l["t"].get("p").is_none());
    assert_eq!(l["ks"]["a"]["k"], serde_json::json!([-4.0, -22.0]));
    assert!(
        report
            .skipped
            .iter()
            .any(|x| x.contains("substitute a font")),
        "{:?}",
        report.skipped
    );
}

#[test]
fn malformed_time_range_is_refused_by_end() {
    let c = comp("Bad", 10, 10, vec![solid("a", [0.0, 0.0, 0.0])]);
    let mut req = request(c);
    req.end = Time::ZERO;
    match export_lottie(req) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "end"),
        other => panic!("expected InvalidRequest(end), got {other:?}"),
    }
}

#[test]
fn zero_fps_is_refused_by_fps() {
    let c = comp("Bad", 10, 10, vec![solid("a", [0.0, 0.0, 0.0])]);
    let mut req = request(c);
    // Not made by `FrameRate::new`, which refuses it.
    req.fps = FrameRate {
        fps: Rational { num: 0, den: 1 },
    };
    match export_lottie(req) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "fps"),
        other => panic!("expected InvalidRequest(fps), got {other:?}"),
    }
}

#[test]
fn comp_cycle_is_refused_by_graph_with_chain() {
    let mut library = CompLibrary::empty();
    // a -> b -> a through CompRefs.
    let a = comp(
        "a",
        10,
        10,
        vec![comp_layer("to-b", CompKind::CompRef("b".to_string()))],
    );
    let b = comp(
        "b",
        10,
        10,
        vec![comp_layer("to-a", CompKind::CompRef("a".to_string()))],
    );
    library.add(a).unwrap();
    library.add(b).unwrap();
    let root = comp(
        "root",
        10,
        10,
        vec![comp_layer("entry", CompKind::CompRef("a".to_string()))],
    );
    let mut req = request(root);
    req.library = library;
    match export_lottie(req) {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert_eq!(field, "graph");
            assert!(detail.contains("a -> b -> a"), "{detail}");
        }
        other => panic!("expected InvalidRequest(graph), got {other:?}"),
    }
}

#[test]
fn cancelled_token_stops_the_export() {
    let c = comp("C", 10, 10, vec![solid("a", [0.0, 0.0, 0.0])]);
    let mut req = request(c);
    let token = CancelToken::new();
    token.cancel();
    req.cancel = Some(token);
    match export_lottie(req) {
        Err(PixlError::Cancelled { .. }) => {}
        other => panic!("expected Cancelled, got {other:?}"),
    }
}

#[test]
fn a_vector_stack_lists_its_topmost_paint_first() {
    let path = VectorPath {
        subpaths: Vec::new(),
        fill_rule: FillRule::NonZero,
        inverted: false,
    };
    let layer = comp_layer(
        "stack",
        CompKind::Document(doc_layer(
            "stack",
            DocumentLayerKind::VectorStack {
                path,
                // Painted in order: black, then white over it.
                fills: vec![VectorPaint::Solid([0.0; 3]), VectorPaint::Solid([1.0; 3])],
                strokes: Vec::new(),
            },
        )),
    );
    let (v, _) = export(comp("Stack", 10, 10, vec![layer]));
    let shapes = v["layers"][0]["shapes"].as_array().unwrap();
    let red = |i: usize| shapes[i]["it"][0]["c"]["k"][0].as_f64().unwrap();
    assert!(approx(red(0), 1.0, 1e-4) && approx(red(1), 0.0, 1e-4));
}

#[test]
fn a_moving_scale_about_an_anchor_keys_the_anchor() {
    let mut layer = solid("grow", [0.0; 3]);
    if let CompKind::Document(dl) = &mut layer.kind {
        dl.transform.anchor = [12.0, 6.0];
    }
    let key = |ticks: i64, value: [f32; 2]| Keyframe {
        at: Time {
            ticks,
            timescale: 30,
        },
        value,
        easing: Easing::Linear,
    };
    layer.animation.scale = Some(Param::Animated(Track {
        keys: vec![key(0, [1.0, 2.0]), key(2, [3.0, 2.0])],
    }));
    let (v, _) = export(comp("Grow", 20, 20, vec![layer]));
    let a = &v["layers"][0]["ks"]["a"];
    assert_eq!(a["a"], 1);
    let keys = a["k"].as_array().unwrap();
    // anchor / scale on each frame: x scale 1, 2, 3.
    for (i, want) in [[12.0, 3.0], [6.0, 3.0], [4.0, 3.0]].iter().enumerate() {
        assert_eq!(keys[i]["t"], i);
        assert_eq!(keys[i]["s"], serde_json::json!(want));
    }
    assert_eq!(keys.len(), 3);
}

/// Ten layers into the next comp, sixteen deep: 1e16 paths through 17 comps.
#[test]
fn a_comp_under_many_layers_is_checked_once() {
    let mut library = CompLibrary::empty();
    for c in 1..17 {
        let layers = if c == 16 {
            vec![solid("leaf", [0.0; 3])]
        } else {
            (0..10)
                .map(|i| comp_layer(&format!("l{i}"), CompKind::CompRef(format!("c{}", c + 1))))
                .collect()
        };
        library.add(comp(&format!("c{c}"), 4, 4, layers)).unwrap();
    }
    let layers = (0..10)
        .map(|i| comp_layer(&format!("l{i}"), CompKind::CompRef("c1".to_string())))
        .collect();
    let mut req = request(comp("root", 4, 4, layers));
    req.library = library;
    let report = export_lottie(req).unwrap();
    assert_eq!(report.stats.comps, 16);
    assert_eq!(report.stats.layers, 16 * 10 + 1);
}
