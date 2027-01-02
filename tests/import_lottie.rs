//! Import through the public API: small files written here, whose pixels
//! follow from what they say. Every picture is 20 × 20.

#[path = "common/import.rs"]
mod import;

#[path = "common/font.rs"]
mod font;

use import::{alpha, output, picture};
use pixl_engine::graph::lower::comp::graph_from_comp;
use pixl_engine::graph::lower::lottie::{
    LottieFont, LottieFonts, LottieImportReport, LottieImportRequest, graph_from_lottie,
};
use pixl_engine::graph::{Resources, Uid};
use pixl_engine::{
    AnimLayer, Blend, Comp, CompKind, CompLayer, CompLibrary, DocumentLayer, DocumentLayerKind,
    Easing, FillRule, FontData, FontFormat, FrameRate, Keyframe, Knot, LayerOrdering,
    LayerTransform, Limits, LineCap, LineJoin, LottieExportRequest, Param, PathOp, PixlError,
    Resampler, Source, StrokeAlign, Subpath, Time, Track, UnknownFamily, VectorPaint, VectorPath,
    VectorStroke, export_lottie,
};
use std::sync::Arc;

fn imported(
    json: &str,
    limits: Option<Limits>,
    rows: Vec<LottieFont>,
) -> Result<LottieImportReport, PixlError> {
    graph_from_lottie(
        LottieImportRequest {
            source: Source::Bytes(json.as_bytes().to_vec()),
            resampler: Resampler::Bilinear,
            pictures: Vec::new(),
            fonts: LottieFonts {
                rows,
                unknown: UnknownFamily::Refuse,
            },
            limits,
            cancel: None,
        },
        Uid(1),
    )
}

/// `json` as an animation, all of it taken.
fn lottie(json: &str) -> LottieImportReport {
    let report = imported(json, None, Vec::new()).unwrap();
    assert_eq!(report.skipped, Vec::<String>::new());
    report
}

/// Three copies six apart that fade to nothing, a composition held at the
/// second its remap states (its square is there from frame 5 on), and a bar
/// whose gradient's opacity runs from 0 to 1.
#[test]
fn a_lottie_repeats_remaps_and_fades() {
    let report = lottie(
        r##"{"fr":10,"ip":0,"op":30,"w":20,"h":20,
        "assets":[{"id":"c","layers":[{"ty":1,"ip":5,"op":10,"sw":4,"sh":4,"sc":"#000000","ks":{"p":{"k":[10,14]}}}]}],
        "layers":[
        {"ty":4,"ip":0,"op":30,"ks":{},"shapes":[
            {"ty":"rc","p":{"k":[2,5]},"s":{"k":[4,4]},"r":{"k":0}},
            {"ty":"fl","c":{"k":[1,1,1]},"o":{"k":100}},
            {"ty":"rp","c":{"k":3},"o":{"k":0},"m":1,"tr":{"p":{"k":[6,0]},"so":{"k":100},"eo":{"k":0}}}]},
        {"ty":0,"refId":"c","ip":0,"op":30,"w":20,"h":20,"tm":{"k":0.7},"ks":{}},
        {"ty":4,"ip":0,"op":30,"ks":{"p":{"k":[0,9]}},"shapes":[
            {"ty":"rc","p":{"k":[10,1]},"s":{"k":[20,2]},"r":{"k":0}},
            {"ty":"gf","t":1,"o":{"k":100},"s":{"k":[0,0]},"e":{"k":[20,0]},
             "g":{"p":1,"k":{"k":[0,1,1,1,0,0,1,1]}}}]}]}"##,
    );
    let i = picture(report.graph, Resources::empty(), Time::ZERO);
    for (x, y, want) in [
        (2, 5, 1.0),
        (8, 5, 2.0 / 3.0),
        (14, 5, 1.0 / 3.0),
        (5, 5, 0.0),
        (12, 16, 1.0),
        (8, 16, 0.0),
        (4, 9, 4.5 / 20.0),
        (15, 9, 15.5 / 20.0),
    ] {
        assert!((alpha(&i, x, y) - want).abs() < 1e-3, "({x}, {y})");
    }
}

/// A square of 10 that slides from x 0 to 10 over ten frames, under a parent
/// 5 down, half opaque, shown from frame 0 to 20.
#[test]
fn a_lottie_layer_moves_and_ends() {
    let json = r##"{"fr":10,"ip":0,"op":30,"w":20,"h":20,"layers":[
        {"ty":4,"ind":1,"parent":2,"ip":0,"op":20,
         "ks":{"p":{"a":1,"k":[{"t":0,"s":[0,0]},{"t":10,"s":[10,0]}]}},
         "shapes":[{"ty":"gr","it":[
            {"ty":"rc","p":{"k":[5,5]},"s":{"k":[10,10]},"r":{"k":0}},
            {"ty":"fl","c":{"k":[1,1,1]},"o":{"k":50}},
            {"ty":"tr"}]}]},
        {"ty":3,"ind":2,"ks":{"p":{"k":[0,5]}}}]}"##;
    let report = lottie(json);
    let at = |frame: i64| {
        let t = Time::new(frame, 10).unwrap();
        picture(report.graph.clone(), Resources::empty(), t)
    };
    let half = at(5);
    for (x, y, want) in [
        (2, 10, 0.0),
        (7, 10, 0.5),
        (13, 10, 0.5),
        (17, 10, 0.0),
        (7, 2, 0.0),
    ] {
        assert!((alpha(&half, x, y) - want).abs() < 1e-6, "({x}, {y})");
    }
    assert_eq!(alpha(&at(20), 13, 10), 0.0);
}

/// The layers of a 20 × 20 animation at ten frames a second.
fn animation(assets: &str, layers: &str) -> String {
    format!(r#"{{"fr":10,"ip":0,"op":30,"w":20,"h":20,"assets":[{assets}],"layers":[{layers}]}}"#)
}

/// A shape layer of `items`, moved by the `ks` fields.
fn shape(ks: &str, items: &str) -> String {
    format!(r#"{{"ty":4,"ip":0,"op":30,"ks":{{{ks}}},"shapes":[{items}]}}"#)
}

/// A closed polygon of straight sides, or an open one.
fn polygon(points: &[[u32; 2]], closed: bool) -> String {
    let zero = vec![[0, 0]; points.len()];
    format!(r#"{{"k":{{"v":{points:?},"i":{zero:?},"o":{zero:?},"c":{closed}}}}}"#)
}

/// A rectangle of `size` about `centre`, its corners rounded by `round`.
fn rect(centre: [u32; 2], size: [u32; 2], round: u32) -> String {
    format!(r#"{{"ty":"rc","p":{{"k":{centre:?}}},"s":{{"k":{size:?}}},"r":{{"k":{round}}}}}"#)
}

fn oval(size: u32, direction: u32) -> String {
    format!(r#"{{"ty":"el","d":{direction},"p":{{"k":[10,10]}},"s":{{"k":[{size},{size}]}}}}"#)
}

/// A star (`kind` 1) or polygon (2) of four points about the middle.
fn burst(kind: u32) -> String {
    format!(
        r#"{{"ty":"sr","sy":{kind},"pt":{{"k":4}},"p":{{"k":[10,10]}},"or":{{"k":8}},"ir":{{"k":2}},"r":{{"k":0}}}}"#
    )
}

const WHITE: &str = r#"{"ty":"fl","c":{"k":[1,1,1]},"o":{"k":100}}"#;

/// Animations whose alpha at a frame follows from their geometry.
#[test]
fn a_lottie_draws_what_its_geometry_says() {
    let block = |w| rect([1, 1], [w, 2], 0);
    let line = polygon(&[[0, 10], [20, 10]], false);
    let stroke = |extra: &str| {
        format!(r#"{{"ty":"st","c":{{"k":[1,1,1]}},"o":{{"k":100}},"w":{{"k":4}},"lc":1{extra}}}"#)
    };
    let trimmed = |offset: u32| {
        shape(
            "",
            &format!(
                r#"{{"ty":"sh","ks":{line}}},{{"ty":"tm","s":{{"k":25}},"e":{{"k":75}},"o":{{"k":{offset}}}}},{}"#,
                stroke("")
            ),
        )
    };
    let dashed = shape(
        "",
        &format!(
            r#"{{"ty":"sh","ks":{line}}},{}"#,
            stroke(r#","d":[{"n":"d","v":{"k":4}},{"n":"g","v":{"k":4}}]"#)
        ),
    );
    let solid = |extra: &str| {
        format!(r##"{{"ty":1,"ip":0,"op":30,"sw":20,"sh":20,"sc":"#ffffff","ks":{{}}{extra}}}"##)
    };
    let mask = |mode: &str, from: u32, to: u32, extra: &str| {
        let path = polygon(&[[from, 0], [to, 0], [to, 20], [from, 20]], true);
        format!(r#"{{"mode":"{mode}","pt":{path}{extra}}}"#)
    };
    let masked = |masks: &[String]| solid(&format!(r#","masksProperties":[{}]"#, masks.join(",")));
    let matted = |kind: u32| {
        let source =
            r##"{"ty":1,"ind":1,"td":1,"ip":0,"op":30,"sw":10,"sh":20,"sc":"#808080","ks":{}}"##;
        format!("{source},{}", solid(&format!(r#","tt":{kind},"tp":1"#)))
    };
    let grey = 128.0 / 255.0;
    let easing = r#""p":{"a":1,"k":[{"t":0,"s":[0,0],"o":{"x":0.3333333333,"y":1},"i":{"x":0.6666666667,"y":1}},{"t":10,"s":[16,0]}]}"#;
    let bent = r#""p":{"a":1,"k":[{"t":0,"s":[0,0],"to":[0,12],"ti":[0,12]},{"t":10,"s":[16,0]}]}"#;
    let grows =
        |to: &str| format!(r#""s":{{"a":1,"k":[{{"t":0,"s":[{to}]}},{{"t":10,"s":[100,100]}}]}}"#);
    let scaled = |ks: &str| shape(ks, &format!("{},{WHITE}", rect([10, 10], [20, 20], 0)));
    #[allow(clippy::type_complexity)]
    let cases: Vec<(&str, String, i64, Vec<(usize, usize, f32)>)> = vec![
        // 1 − (1 − ½)³ of 16 is 14.
        (
            "easing",
            shape(easing, &format!("{},{WHITE}", block(2))),
            5,
            vec![(13, 1, 0.0), (14, 1, 1.0), (15, 1, 1.0), (16, 1, 0.0)],
        ),
        // Half the length of a symmetric curve is its middle: (8, 9).
        (
            "motion path",
            shape(bent, &format!("{},{WHITE}", block(2))),
            5,
            vec![(8, 9, 1.0), (9, 10, 1.0), (7, 9, 0.0), (8, 8, 0.0)],
        ),
        // 45 degrees of skew takes (x, y) to (x − y, y).
        (
            "skew",
            shape(
                r#""sk":{"k":45}"#,
                &format!("{},{WHITE}", rect([10, 4], [4, 8], 0)),
            ),
            0,
            vec![(8, 1, 1.0), (11, 1, 0.0), (3, 6, 1.0), (8, 6, 0.0)],
        ),
        (
            "trim",
            trimmed(0),
            0,
            vec![(2, 9, 0.0), (10, 9, 1.0), (17, 9, 0.0)],
        ),
        (
            "trim wraps",
            trimmed(180),
            0,
            vec![(2, 9, 1.0), (10, 9, 0.0), (17, 9, 1.0)],
        ),
        (
            "dashes",
            dashed,
            0,
            vec![(2, 9, 1.0), (6, 9, 0.0), (10, 9, 1.0), (14, 9, 0.0)],
        ),
        (
            "add and subtract",
            masked(&[mask("a", 0, 12, ""), mask("s", 8, 20, "")]),
            0,
            vec![(3, 3, 1.0), (10, 3, 0.0), (15, 3, 0.0)],
        ),
        (
            "intersect",
            masked(&[mask("a", 0, 12, ""), mask("i", 8, 20, "")]),
            0,
            vec![(3, 3, 0.0), (10, 3, 1.0), (15, 3, 0.0)],
        ),
        (
            "inverted mask",
            masked(&[mask("a", 0, 12, r#","inv":true"#)]),
            0,
            vec![(3, 3, 0.0), (15, 3, 1.0)],
        ),
        (
            "mask opacity",
            masked(&[mask("a", 0, 12, r#","o":{"k":50}"#)]),
            0,
            vec![(3, 3, 0.5), (15, 3, 0.0)],
        ),
        ("alpha matte", matted(1), 0, vec![(3, 3, 1.0), (15, 3, 0.0)]),
        (
            "inverted alpha matte",
            matted(2),
            0,
            vec![(3, 3, 0.0), (15, 3, 1.0)],
        ),
        ("luma matte", matted(3), 0, vec![(3, 3, grey), (15, 3, 0.0)]),
        (
            "inverted luma matte",
            matted(4),
            0,
            vec![(3, 3, 1.0 - grey), (15, 3, 1.0)],
        ),
        (
            "ellipse",
            shape("", &format!("{},{WHITE}", oval(12, 1))),
            0,
            vec![(9, 9, 1.0), (4, 4, 0.0), (10, 17, 0.0)],
        ),
        (
            "a reversed ellipse cuts a hole",
            shape("", &format!("{},{},{WHITE}", oval(16, 1), oval(8, 3))),
            0,
            vec![(10, 10, 0.0), (10, 3, 1.0)],
        ),
        (
            "rounded rectangle",
            shape("", &format!("{},{WHITE}", rect([10, 10], [16, 16], 8))),
            0,
            vec![(2, 2, 0.0), (10, 10, 1.0)],
        ),
        // Four points 8 out: the diamond |x − 10| + |y − 10| ≤ 8.
        (
            "polygon",
            shape("", &format!("{},{WHITE}", burst(2))),
            0,
            vec![(10, 10, 1.0), (13, 6, 1.0), (4, 4, 0.0)],
        ),
        // The star's sides run in to 2 from the centre between the points.
        (
            "star",
            shape("", &format!("{},{WHITE}", burst(1))),
            0,
            vec![(9, 9, 1.0), (13, 6, 0.0), (4, 4, 0.0)],
        ),
        // A scale keyed from nothing draws nothing there and half way through.
        (
            "zero scale",
            scaled(&grows("0,0")),
            0,
            vec![(0, 0, 0.0), (10, 10, 0.0)],
        ),
        (
            "half scale",
            scaled(&grows("0,0")),
            5,
            vec![(5, 5, 1.0), (15, 15, 0.0)],
        ),
        // A flip passes through a scale of nothing.
        ("flip", scaled(&grows("-100,100")), 5, vec![(10, 10, 0.0)]),
    ];
    for (name, layers, frame, probes) in cases {
        let report = lottie(&animation("", &layers));
        let i = picture(
            report.graph,
            Resources::empty(),
            Time::new(frame, 10).unwrap(),
        );
        for (x, y, want) in probes {
            let got = alpha(&i, x, y);
            assert!((got - want).abs() < 2e-3, "{name} ({x}, {y}): {got}");
        }
    }
}

/// A radial gradient's highlight half way out: black at the focus (14.5,
/// 10.5), and at the centre 4 of the 12 from there to the circle along the
/// ray. A third of the way is a third into the sixth of the 16 pieces (sRGB
/// codes 5/16 to 6/16), straight in linear light.
#[test]
fn a_lottie_radial_gradient_starts_at_its_highlight() {
    let fill = r#"{"ty":"gf","t":2,"s":{"k":[10.5,10.5]},"e":{"k":[18.5,10.5]},"h":{"k":50},"g":{"p":2,"k":{"k":[0,0,0,0,1,1,1,1]}}}"#;
    let items = format!("{},{fill}", rect([10, 10], [20, 20], 0));
    let report = lottie(&animation("", &shape("", &items)));
    let i = picture(report.graph, Resources::empty(), Time::ZERO);
    let light = |code: f32| ((code + 0.055) / 1.055).powf(2.4);
    let (below, above) = (light(5.0 / 16.0), light(6.0 / 16.0));
    for (x, want) in [(14, 0.0), (10, below + (above - below) / 3.0)] {
        let got = i.rgb.cpu().unwrap()[(10 * 20 + x) * 3];
        assert!((got - want).abs() < 2e-3, "({x}, 10): {got} for {want}");
    }
}

/// A line of text stands on its baseline: the made font's "A" is the square
/// from 0.1 to 0.9 of the size across and 0 to 0.8 above the baseline.
#[test]
fn a_lottie_text_stands_on_its_baseline() {
    let layer = r#"{"ty":5,"ip":0,"op":30,"ks":{"p":{"k":[5,15]}},"t":{"d":{"k":[{"t":0,"s":{"t":"A","f":"F","s":10,"fc":[1,1,1]}}]}}}"#;
    let rows = vec![LottieFont {
        name: "F".into(),
        font: "made".into(),
        fallback_fonts: Vec::new(),
    }];
    let report = imported(&animation("", layer), None, rows).unwrap();
    assert_eq!(report.skipped, Vec::<String>::new());
    let made = FontData::parse(font::colour_font(), FontFormat::OpenType, 0).unwrap();
    let resources = Resources {
        fonts: [("made".to_string(), Arc::new(made))].into(),
        ..Resources::empty()
    };
    let i = picture(report.graph, resources, Time::ZERO);
    for (x, y, want) in [
        (10, 10, 1.0),
        (10, 14, 1.0),
        (10, 15, 0.0),
        (10, 6, 0.0),
        (5, 10, 0.0),
        (14, 10, 0.0),
    ] {
        let got = alpha(&i, x, y);
        assert!((got - want).abs() < 2e-3, "({x}, {y}): {got}");
    }
}

/// A precomposition that starts at frame 5 and runs twice as long: its own
/// frames 2..4 are the outer 9..13.
#[test]
fn a_lottie_precomposition_starts_late_and_stretched() {
    let inner =
        r##"{"id":"c","layers":[{"ty":1,"ip":2,"op":4,"sw":20,"sh":20,"sc":"#000000","ks":{}}]}"##;
    let layer = r#"{"ty":0,"refId":"c","ip":0,"op":30,"st":5,"sr":2,"w":20,"h":20,"ks":{}}"#;
    let report = lottie(&animation(inner, layer));
    for (frame, want) in [(8, 0.0), (9, 1.0), (12, 1.0), (13, 0.0)] {
        let at = Time::new(frame, 10).unwrap();
        let i = picture(report.graph.clone(), Resources::empty(), at);
        assert_eq!(alpha(&i, 10, 10), want, "frame {frame}");
    }
}

#[test]
fn a_lottie_names_auto_orient_as_skipped() {
    let layer = r##"{"ty":1,"ao":1,"ip":0,"op":30,"sw":4,"sh":4,"sc":"#000000","ks":{}}"##;
    let report = imported(&animation("", layer), None, Vec::new()).unwrap();
    assert!(
        report.skipped.iter().any(|s| s.contains("auto-orient")),
        "{:?}",
        report.skipped
    );
}

/// Layers of one asset share one decoded picture, and two assets' pixels
/// count together.
#[test]
fn a_lottie_picture_is_held_once() {
    // A 1 × 1 white RGB PNG.
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC";
    let asset =
        |id: &str| format!(r#"{{"id":"{id}","w":1,"h":1,"p":"data:image/png;base64,{PNG}"}}"#);
    let layer = |id: &str| format!(r#"{{"ty":2,"refId":"{id}","ip":0,"op":30,"ks":{{}}}}"#);
    let file = |assets: &[&str], layers: &[&str]| {
        let assets: Vec<String> = assets.iter().map(|a| asset(a)).collect();
        let layers: Vec<String> = layers.iter().map(|l| layer(l)).collect();
        format!(
            r#"{{"fr":10,"ip":0,"op":30,"w":1,"h":1,"assets":[{}],"layers":[{}]}}"#,
            assets.join(","),
            layers.join(",")
        )
    };
    let one = Some(Limits {
        max_pixels: 1,
        max_side: 16,
    });
    let report = imported(&file(&["a"], &["a", "a", "a"]), one, Vec::new()).unwrap();
    assert_eq!(report.skipped, Vec::<String>::new());
    assert_eq!(report.stills.len(), 1);
    match imported(&file(&["a", "b"], &["a", "b"]), one, Vec::new()) {
        Err(PixlError::TooLarge { pixels, .. }) => assert_eq!(pixels, 2),
        other => panic!("expected TooLarge, got {:?}", other.map(|r| r.skipped)),
    }
}

/// What one small file can multiply is refused, not built.
#[test]
fn a_lottie_that_multiplies_is_refused() {
    let square = rect([10, 10], [4, 4], 0);
    let repeated = |of: &str, n: usize| vec![of; n].join(",");
    let stops: Vec<String> = (0..300)
        .map(|i| format!("{},1,1,1", f64::from(i) / 300.0))
        .collect();
    let gradient = format!(
        r#"{square},{{"ty":"gf","t":1,"s":{{"k":[0,0]}},"e":{{"k":[20,0]}},"g":{{"p":300,"k":{{"k":[{}]}}}}}}"#,
        stops.join(",")
    );
    let long: Vec<[u32; 2]> = (0..20_001).map(|i| [i % 20, i / 2000]).collect();
    for (name, items) in [
        (
            "repeaters",
            format!(
                "{square},{}",
                repeated(r#"{"ty":"rp","c":{"k":1}}"#, 90_000)
            ),
        ),
        (
            "styles times paths",
            format!("{},{}", repeated(&square, 3000), repeated(WHITE, 3000)),
        ),
        ("stops", gradient),
        (
            "vertices",
            format!(r#"{{"ty":"sh","ks":{}}},{WHITE}"#, polygon(&long, true)),
        ),
    ] {
        match imported(&animation("", &shape("", &items)), None, Vec::new()) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "source", "{name}"),
            other => panic!("{name}: {:?}", other.map(|r| r.skipped)),
        }
    }
}

// ── Export, imported and drawn ───────────────────────────────────────────────

fn document(name: &str, kind: DocumentLayerKind, transform: LayerTransform) -> CompLayer {
    CompLayer {
        name: name.into(),
        kind: CompKind::Document(DocumentLayer {
            name: name.into(),
            enabled: true,
            opacity: 1.0,
            blend: Blend::NORMAL,
            mask: None,
            transform,
            styles: Vec::new(),
            liquify: Vec::new(),
            kind,
        }),
        ..nested(name, "")
    }
}

fn nested(name: &str, comp: &str) -> CompLayer {
    CompLayer {
        name: name.into(),
        kind: CompKind::CompRef(comp.into()),
        parent: None,
        matte: None,
        depth: None,
        transform4: None,
        animation: AnimLayer {
            opacity: None,
            offset: None,
            scale: None,
            rotation_degrees: None,
        },
        expressions: Vec::new(),
        motion_blur: None,
        enabled: true,
        space: None,
    }
}

fn unmoved() -> LayerTransform {
    LayerTransform {
        offset: [0.0, 0.0],
        scale: [1.0, 1.0],
        rotation_degrees: 0.0,
        anchor: [0.0, 0.0],
        warp: None,
    }
}

/// A grey rectangle `[x0, y0, x1, y1]`, with a grey outline of width 4.
fn boxed(at: [f32; 4], fill: f32, outline: Option<f32>) -> DocumentLayerKind {
    let [x0, y0, x1, y1] = at;
    let knots = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        .into_iter()
        .map(|p| Knot {
            anchor: p,
            in_ctrl: p,
            out_ctrl: p,
        })
        .collect();
    DocumentLayerKind::Vector {
        path: VectorPath {
            subpaths: vec![Subpath {
                closed: true,
                knots,
                op: PathOp::Combine,
            }],
            fill_rule: FillRule::NonZero,
            inverted: false,
        },
        fill: Some(VectorPaint::Solid([fill; 3])),
        stroke: outline.map(|grey| VectorStroke {
            width: 4.0,
            paint: VectorPaint::Solid([grey; 3]),
            opacity: 1.0,
            align: StrokeAlign::Centre,
            cap: LineCap::Butt,
            join: LineJoin::Miter,
            miter_limit: 4.0,
            dashes: Vec::new(),
            dash_offset: 0.0,
            width_profile: None,
        }),
    }
}

fn square_comp(name: &str, layers: Vec<CompLayer>) -> Comp {
    Comp {
        name: name.into(),
        width: 20,
        height: 20,
        layers,
        ordering: LayerOrdering::Painter,
    }
}

/// A comp drawn by itself and drawn from its Lottie export show the same
/// greys where its geometry says: stacking, stroke over fill, a scale about an
/// anchor, and an eased slide inside a nested comp from a start past 0.
#[test]
fn a_lottie_export_draws_as_its_comp_does() {
    let key = |seconds: i64, value: [f32; 2]| Keyframe {
        at: Time {
            ticks: seconds,
            timescale: 1,
        },
        value,
        easing: Easing::EaseOutCubic,
    };
    let mut slider = document(
        "slider",
        boxed([0.0, 14.0, 4.0, 18.0], 0.9, None),
        unmoved(),
    );
    slider.animation.offset = Some(Param::Animated(Track {
        keys: vec![key(1, [0.0, 0.0]), key(2, [8.0, 0.0])],
    }));
    let inner = square_comp("inner", vec![slider]);
    let comp = square_comp(
        "outer",
        vec![
            document(
                "ground",
                DocumentLayerKind::Solid { colour: [0.2; 3] },
                unmoved(),
            ),
            document(
                "framed",
                boxed([3.0, 3.0, 11.0, 11.0], 0.5, Some(0.05)),
                unmoved(),
            ),
            document(
                "scaled",
                boxed([0.0, 0.0, 2.0, 2.0], 0.7, None),
                LayerTransform {
                    offset: [12.0, 1.0],
                    scale: [3.0, 3.0],
                    anchor: [2.0, 2.0],
                    ..unmoved()
                },
            ),
            nested("nested", "inner"),
        ],
    );
    let mut library = CompLibrary::empty();
    library.add(inner).unwrap();
    let seconds = |ticks| Time {
        ticks,
        timescale: 1,
    };
    let exported = export_lottie(LottieExportRequest {
        comp: comp.clone(),
        library: library.clone(),
        start: seconds(1),
        end: seconds(2),
        fps: FrameRate::FPS_30,
        limits: None,
        cancel: None,
    })
    .unwrap();
    assert_eq!(exported.skipped, Vec::<String>::new());
    // Half way: 8 · (1 − ½³) = 7.
    let at = Time {
        ticks: 3,
        timescale: 2,
    };
    let drawn = output(
        "image",
        graph_from_comp(&comp, &library, Uid(1)).unwrap(),
        Resources::empty(),
        at,
    );
    let back = picture(lottie(&exported.json).graph, Resources::empty(), at);
    for (x, y, want) in [
        (18, 10, 0.2),
        (6, 6, 0.5),
        (4, 6, 0.05),
        (16, 4, 0.7),
        (8, 15, 0.9),
        (10, 15, 0.9),
        (5, 15, 0.2),
        (12, 15, 0.2),
    ] {
        for (which, i) in [("comp", &drawn), ("lottie", &back)] {
            let got = i.rgb.cpu().unwrap()[(y * 20 + x) * 3];
            // A colour is eight bits in a solid and four decimals elsewhere.
            assert!((got - want).abs() < 6e-3, "{which} ({x}, {y}): {got}");
        }
    }
}
