//! Documents and the document nodes held to values worked out from their
//! stated formulas (W3C compositing, the Gaussian, areas), and the fields
//! they refuse.

#[path = "common/font.rs"]
mod font;

use pixl_engine::graph::cache::RenderCache;
use pixl_engine::graph::lower::LowerBuilder;
use pixl_engine::graph::lower::document::graph_from_document;
use pixl_engine::graph::nodes::pixel_source::{CallerPixels, PixelSamples};
use pixl_engine::graph::query::GraphView;
use pixl_engine::graph::{
    Edit, Graph, ImageValue, NodeKind, Output, Placement, Rect, RenderReport, RenderRequest,
    RenderSpan, Resources, Uid, Value, apply_edits, render,
};
use pixl_engine::{
    FontData, FontFormat, GradeOp, GradeSpace, GradeStage, LayerStyle, PixlError, Primary,
    Rational, Threads, Time,
};
use serde_json::{Value as Json, json};
use std::sync::Arc;

fn resources() -> Resources {
    Resources {
        stills: Default::default(),
        plugins: Default::default(),
        frame_sources: Default::default(),
        audio_sources: Default::default(),
        files: Default::default(),
        model_sessions: Vec::new(),
        fonts: [
            ("made", font::spaced_font()),
            ("colour", font::colour_font()),
        ]
        .map(|(name, bytes)| {
            let font = FontData::parse(bytes, FontFormat::OpenType, 0).expect("the made font");
            (name.to_string(), Arc::new(font))
        })
        .into(),
        gpu_frames: Default::default(),
        meshes: Default::default(),
        pixels: Default::default(),
    }
}

fn request(graph: Graph, roi: Option<Rect>, cache: Option<Arc<RenderCache>>) -> RenderRequest {
    RenderRequest {
        graph: graph.into(),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(3),
        limits: None,
        cancel: None,
        cache,
        resources: resources(),
    }
}

fn report(
    graph: Graph,
    roi: Option<Rect>,
    cache: Option<Arc<RenderCache>>,
) -> Result<RenderReport, PixlError> {
    render(request(graph, roi, cache))
}

/// The picture at the proxy scale `1 / den`.
fn proxy(graph: Graph, den: i64) -> Arc<ImageValue> {
    let done = render(RenderRequest {
        scale: Rational { num: 1, den },
        ..request(graph, None, None)
    });
    image(done.expect("renders").outputs.remove(0).1)
}

fn run(graph: Graph, roi: Option<Rect>) -> Result<Value, PixlError> {
    let report = report(graph, roi, None)?;
    Ok(report.outputs.into_iter().next().expect("one output").1)
}

/// The graph of `nodes` (name, kind, inputs), its output the last.
fn graph(nodes: &[(&str, Json, &[(&str, &str)])]) -> Graph {
    let mut b = LowerBuilder::new(Uid(0));
    let mut last = Uid(0);
    for (name, kind, inputs) in nodes {
        let kind: NodeKind = serde_json::from_value(kind.clone()).expect(name);
        let inputs: Vec<(&str, Uid)> = inputs.iter().map(|(p, n)| (*p, b.uid(n))).collect();
        last = b.add(name, kind, &inputs, Vec::new());
    }
    b.finish(&[("out", last)])
}

fn image(v: Value) -> Arc<ImageValue> {
    match v {
        Value::Image(i) => i,
        other => panic!("not an image: {other:?}"),
    }
}

/// Colour and alpha at canvas pixel `(x, y)`.
fn px(i: &ImageValue, x: i64, y: i64) -> [f32; 4] {
    let k = (y - i.rect.y) as usize * i.rect.width as usize + (x - i.rect.x) as usize;
    let rgb = i.rgb.cpu().expect("cpu");
    let ch = usize::from(i.channels);
    let a = i.alpha.as_ref().map_or(1.0, |a| a.cpu().expect("cpu")[k]);
    [rgb[k * ch], rgb[k * ch + 1], rgb[k * ch + 2], a]
}

#[track_caller]
fn close(got: &[f32], want: &[f32], tol: f32) {
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() <= tol),
        "{got:?} is not {want:?}"
    );
}

// ── Documents ────────────────────────────────────────────────────────────

fn blend(mode: &str) -> Json {
    json!({"mode": mode, "space": "LinearWorking"})
}

fn moved(offset: [f32; 2]) -> Json {
    json!({"offset": offset, "scale": [1.0, 1.0], "rotation_degrees": 0.0, "anchor": [0.0, 0.0], "warp": null})
}

fn layer(kind: Json, fields: Json) -> Json {
    let mut l = json!({"name": "l", "enabled": true, "opacity": 1.0, "blend": blend("Normal"),
        "mask": null, "transform": moved([0.0, 0.0]), "kind": kind, "styles": [], "liquify": []});
    for (k, v) in fields.as_object().expect("fields") {
        l[k] = v.clone();
    }
    l
}

fn solid(c: [f32; 3], fields: Json) -> Json {
    layer(json!({"Solid": {"colour": c}}), fields)
}

fn group(children: Vec<Json>, fields: Json) -> Json {
    layer(
        json!({"Group": {"isolation": "PassThrough", "children": children}}),
        fields,
    )
}

fn dab() -> Json {
    json!({"strokes": [{"dabs": [{"x": 0.5, "y": 0.5, "radius": 0.3, "pressure": 1.0}], "softness": 0.0, "flow": 1.0}]})
}

fn png_bytes(colour: png::ColorType, w: u32, h: u32, samples: &[u8]) -> Json {
    let mut bytes = Vec::new();
    let mut e = png::Encoder::new(&mut bytes, w, h);
    e.set_color(colour);
    e.set_depth(png::BitDepth::Eight);
    let mut writer = e.write_header().expect("a PNG header");
    writer.write_image_data(samples).expect("samples");
    writer.finish().expect("end");
    json!({ "PngBytes": bytes })
}

fn picture(source: Json) -> Json {
    json!({"Image": {"source": source, "resampler": "Bilinear"}})
}

/// A `w × h` opaque white PNG.
fn white(w: u32, h: u32) -> Json {
    let samples = vec![255u8; (w * h * 3) as usize];
    picture(png_bytes(png::ColorType::Rgb, w, h, &samples))
}

fn lower(size: [u32; 2], layers: Vec<Json>) -> Result<Graph, PixlError> {
    let d = json!({"width": size[0], "height": size[1], "layers": layers});
    let mut g = graph_from_document(
        &serde_json::from_value(d).expect("a document"),
        Uid(0),
        None,
    )?;
    g.outputs[0].name = "out".into();
    Ok(g)
}

fn drawn(size: [u32; 2], layers: Vec<Json>) -> Arc<ImageValue> {
    let i = image(run(lower(size, layers).expect("lowers"), None).expect("renders"));
    assert_eq!(i.rect, Rect::new(0, 0, size[0], size[1]));
    i
}

const UNDER: [f32; 3] = [0.8, 0.4, 0.2];
const OVER: [f32; 3] = [0.2, 0.6, 1.0];

#[test]
fn multiply_over_a_translucent_backdrop_is_the_w3c_formula() {
    let i = drawn(
        [4, 4],
        vec![
            solid(UNDER, json!({"opacity": 0.5})),
            solid(OVER, json!({"opacity": 0.5, "blend": blend("Multiply")})),
        ],
    );
    // s = 0.5, ab = 0.5: αo = 0.75.
    let c: Vec<f32> = (0..3)
        .map(|k| 0.25 * (OVER[k] + OVER[k] * UNDER[k] + UNDER[k]) / 0.75)
        .collect();
    close(&px(&i, 1, 1), &[c[0], c[1], c[2], 0.75], 1e-6);
}

#[test]
fn a_pass_through_group_mixes_its_result_with_the_backdrop() {
    let erase = layer(json!({"Erase": {"strokes": dab()}}), json!({}));
    let half = json!({"opacity": 0.5});
    // An erase inside: half of it, not none of it.
    let i = drawn(
        [40, 40],
        vec![solid(UNDER, json!({})), group(vec![erase], half.clone())],
    );
    close(&px(&i, 20, 20), &[0.8, 0.4, 0.2, 0.5], 1e-6);
    close(&px(&i, 1, 1), &[0.8, 0.4, 0.2, 1.0], 1e-6);
    // Nothing done inside leaves a translucent backdrop's alpha alone.
    let off = solid(OVER, json!({"enabled": false}));
    let i = drawn(
        [4, 4],
        vec![solid(UNDER, half.clone()), group(vec![off], half.clone())],
    );
    close(&px(&i, 1, 1), &[0.8, 0.4, 0.2, 0.5], 1e-6);
    // Premultiplied: α = 0.5 + 0.5(1 − 0.5), C = (0.5·0.5·Cu + 0.5·1·Co)/α.
    let i = drawn(
        [4, 4],
        vec![
            solid(UNDER, half.clone()),
            group(vec![solid(OVER, json!({}))], half),
        ],
    );
    let c: Vec<f32> = (0..3)
        .map(|k| (0.25 * UNDER[k] + 0.5 * OVER[k]) / 0.75)
        .collect();
    close(&px(&i, 1, 1), &[c[0], c[1], c[2], 0.75], 1e-6);
}

fn left_half() -> Json {
    let p = |x: f32, y: f32| json!({"x": x, "y": y});
    json!({"edge": null, "invert": false, "space": null, "components": [{"mode": "Add", "opacity": 1.0,
        "invert": false, "refine": null, "smooth": 0.0, "contrast": 0.0, "shift": 0.0,
        "feather": {"radius": 0.0, "edge": "Zero"},
        "shape": {"Polygon": {"fill_rule": "NonZero", "contours": [{"points":
            [p(0.0, 0.0), p(0.5, 0.0), p(0.5, 1.0), p(0.0, 1.0)]}]}}}]})
}

#[test]
fn a_mask_is_in_fractions_of_the_canvas_whatever_lies_below() {
    let red = [1.0, 0.0, 0.0];
    for bottom in [
        // Hangs 20 px past the canvas.
        solid([0.0; 3], json!({"transform": moved([20.0, 0.0])})),
        // Covers 4 × 4 of it.
        layer(white(4, 4), json!({})),
    ] {
        let i = drawn(
            [40, 20],
            vec![bottom, solid(red, json!({"mask": left_half()}))],
        );
        close(&px(&i, 15, 10), &[1.0, 0.0, 0.0, 1.0], 1e-6);
        assert!(
            px(&i, 25, 10)[1] == px(&i, 25, 10)[0],
            "{:?}",
            px(&i, 25, 10)
        );
    }
}

/// The normalised Gaussian's sum over the taps `from..=to` within `⌈3σ⌉`.
fn taps(sigma: f64, from: i64, to: i64) -> f64 {
    let k = (3.0 * sigma).ceil() as i64;
    let g = |j: i64| (-((j * j) as f64) / (2.0 * sigma * sigma)).exp();
    (from.max(-k)..=to.min(k)).map(g).sum::<f64>() / (-k..=k).map(g).sum::<f64>()
}

#[test]
fn a_style_paints_outside_a_small_picture() {
    // 8 × 8 white at (16, 16): it covers 16..24 both ways.
    let styled = |style: Json| {
        drawn(
            [40, 40],
            vec![layer(
                white(8, 8),
                json!({"transform": moved([16.0, 16.0]), "styles": [style]}),
            )],
        )
    };
    let glow =
        styled(json!({"OuterGlow": {"colour": [1.0, 0.0, 0.0], "opacity": 1.0, "radius": 2.0}}));
    // Left of and right of the picture, two pixels out: taps into 0..8.
    let a = (taps(2.0, 2, 9) * taps(2.0, -4, 3)) as f32;
    close(&px(&glow, 14, 20), &[1.0, 0.0, 0.0, a], 1e-6);
    close(&px(&glow, 25, 20), &[1.0, 0.0, 0.0, a], 1e-6);

    let stroke = styled(
        json!({"Stroke": {"width": 3.0, "paint": {"Solid": [0.0, 1.0, 0.0]}, "align": "Outside"}}),
    );
    close(&px(&stroke, 14, 20), &[0.0, 1.0, 0.0, 1.0], 1e-6);
    close(&px(&stroke, 25, 20), &[0.0, 1.0, 0.0, 1.0], 1e-6);
    assert_eq!(px(&stroke, 11, 20)[3], 0.0);

    let shadow = styled(
        json!({"DropShadow": {"colour": [0.0, 0.0, 0.0], "opacity": 0.5, "offset": [5.0, 0.0], "radius": 0.0}}),
    );
    close(&px(&shadow, 26, 20), &[0.0, 0.0, 0.0, 0.5], 1e-6);
    assert_eq!(px(&shadow, 30, 20)[3], 0.0);

    let inner =
        styled(json!({"InnerGlow": {"colour": [0.0, 0.0, 0.0], "opacity": 1.0, "radius": 2.0}}));
    // Black at 1 − blurred alpha over the white, at pixel (0, 4) of the picture.
    let w = 1.0 - (1.0 - taps(2.0, 0, 7) * taps(2.0, -4, 3)) as f32;
    close(&px(&inner, 16, 20), &[w, w, w, 1.0], 1e-4);

    let overlay = styled(json!({"OverlayFill": {"paint": {"Solid": [0.0, 0.0, 1.0]}}}));
    close(&px(&overlay, 20, 20), &[0.0, 0.0, 1.0, 1.0], 1e-6);
    assert_eq!(px(&overlay, 14, 20)[3], 0.0);
}

#[test]
fn dissolve_takes_one_layer_whole_at_each_pixel_about_as_often_as_its_opacity() {
    let i = drawn(
        [40, 40],
        vec![
            solid(UNDER, json!({})),
            solid(OVER, json!({"opacity": 0.5, "blend": blend("Dissolve")})),
        ],
    );
    let mut over = 0u32;
    for y in 0..40 {
        for x in 0..40 {
            let p = px(&i, x, y);
            let is = |c: [f32; 3]| (0..3).all(|k| (p[k] - c[k]).abs() < 1e-6);
            assert!(is(UNDER) || is(OVER), "{p:?}");
            over += u32::from(is(OVER));
        }
    }
    // Binomial(1600, ½): σ = 20; five of them.
    assert!((700..=900).contains(&over), "{over}");
}

#[test]
fn a_field_a_layer_does_not_read_is_refused_by_name() {
    let base = || solid(UNDER, json!({}));
    let erase = |f: Json| layer(json!({"Erase": {"strokes": dab()}}), f);
    let grade = json!({"Adjustment": {"layer": {"name": "g", "enabled": true, "mask": null, "opacity": 1.0,
        "blend": blend("Normal"), "stages": []}}});
    let smudge =
        |strokes: Json, f: Json| layer(json!({"Smudge": {"strokes": strokes, "strength": 0.5}}), f);
    let text = json!({"Text": {"text": "A", "at": [5.0, 5.0], "size_px": 8.0, "colour": [1.0, 1.0, 1.0],
        "font": {"Resource": {"key": "f", "fallback_fonts": []}},
        "frames": [{"rect": [0.0, 0.0, 10.0, 10.0], "align": "Left"}]}});
    let dense: Vec<Json> = (0..1000)
        .map(|i| json!({"x": (i % 2) as f32, "y": (i % 2) as f32, "radius": 1.0, "pressure": 1.0}))
        .collect();
    let dense = json!({"strokes": [{"dabs": dense, "softness": 0.0, "flow": 1.0}]});
    let glow = json!({"OuterGlow": {"colour": [1.0, 1.0, 1.0], "opacity": 1.0, "radius": 1e9}});
    for (field, over) in [
        (
            "layers[1].blend.mode",
            erase(json!({"blend": blend("Multiply")})),
        ),
        (
            "layers[1].transform",
            erase(json!({"transform": moved([5.0, 0.0])})),
        ),
        (
            "layers[1].transform",
            group(vec![base()], json!({"transform": moved([5.0, 0.0])})),
        ),
        (
            "layers[1].blend.mode",
            group(vec![base()], json!({"blend": blend("Multiply")})),
        ),
        (
            "layers[1].styles",
            layer(grade, json!({"styles": [glow.clone()]})),
        ),
        (
            "layers[1].transform",
            smudge(dab(), json!({"transform": moved([20.0, 0.0])})),
        ),
        ("layers[1].opacity", solid(OVER, json!({"opacity": -1.0}))),
        (
            "layers[1].opacity",
            group(vec![base()], json!({"opacity": 5.0})),
        ),
        ("layers[1].kind.at", layer(text, json!({}))),
        (
            "layers[1].styles[0].radius",
            solid(OVER, json!({"styles": [glow]})),
        ),
    ] {
        match lower([40, 40], vec![base(), over]) {
            Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field),
            other => panic!("{field}: {other:?}"),
        }
    }
    let g = lower([400, 400], vec![base(), smudge(dense, json!({}))]).expect("lowers");
    let err = run(g, None).expect_err("past the stroke cover").to_string();
    assert!(err.contains("strokes.strokes"), "{err}");
}

// ── Nodes ────────────────────────────────────────────────────────────────

fn blank(rect: [i64; 4], alpha: f32) -> Json {
    json!({"Solid": {"rect": {"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]},
        "rgb": [0.0, 0.0, 0.0], "alpha": alpha,
        "colour": {"headroom_nits": null, "referred": "Display", "unbounded": false}}})
}

/// The plane `op` makes of a `side × side` plane that is 1 on `lit`.
fn plane_of(side: i64, lit: [i64; 4], op: Json) -> impl Fn(i64, i64) -> f32 {
    let over = json!({"Composite": {"blend": blend("Normal"), "opacity": 1.0}});
    let g = graph(&[
        ("zero", blank([0, 0, side, side], 0.0), &[]),
        ("one", blank(lit, 1.0), &[]),
        ("both", over, &[("under", "zero"), ("over", "one")]),
        ("plane", json!({"AlphaToPlane": {}}), &[("image", "both")]),
        ("op", op, &[("plane", "plane")]),
    ]);
    let Value::Plane(p) = run(g, None).expect("renders") else {
        panic!("not a plane")
    };
    move |x, y| p.data[((y - p.rect.y) * i64::from(p.rect.width) + (x - p.rect.x)) as usize]
}

#[test]
fn plane_blur_offset_and_band_are_their_formulas() {
    let g = |d: i64| taps(1.5, d, d) as f32;
    for at in [10, 0] {
        let p = plane_of(21, [at, at, 1, 1], json!({"PlaneBlur": {"sigma": 1.5}}));
        for (dx, dy) in [(0, 0), (1, 0), (2, 3), (5, 5), (6, 0)] {
            close(&[p(at + dx, at + dy)], &[g(dx) * g(dy)], 1e-7);
        }
    }
    let p = plane_of(
        21,
        [10, 10, 1, 1],
        json!({"PlaneOffset": {"offset": [0.5, 0.0]}}),
    );
    close(
        &[p(9, 10), p(10, 10), p(11, 10), p(12, 10)],
        &[0.0, 0.5, 0.5, 0.0],
        1e-7,
    );

    // A square on 5..15: how far outside (3, 4) and inside (5, 6, 7) paint.
    for (align, width, want) in [
        ("Outside", 2.0, [1.0, 1.0, 0.0, 0.0, 0.0]),
        ("Inside", 2.0, [0.0, 0.0, 1.0, 1.0, 0.0]),
        ("Centre", 2.0, [0.0, 1.0, 1.0, 0.0, 0.0]),
    ] {
        let p = plane_of(
            21,
            [5, 5, 10, 10],
            json!({"PlaneStrokeBand": {"width": width, "align": align}}),
        );
        close(&[3, 4, 5, 6, 7].map(|x| p(x, 10)), &want, 1e-6);
    }
}

#[test]
fn a_bevel_lit_from_above_highlights_the_top_and_shades_the_bottom() {
    for (side, top, bottom) in [("Highlight", true, false), ("Shadow", false, true)] {
        let over = json!({"Composite": {"blend": blend("Normal"), "opacity": 1.0}});
        let g = graph(&[
            ("zero", blank([0, 0, 21, 21], 0.0), &[]),
            ("one", blank([5, 5, 11, 11], 1.0), &[]),
            ("both", over, &[("under", "zero"), ("over", "one")]),
            ("plane", json!({"AlphaToPlane": {}}), &[("image", "both")]),
            (
                "blur",
                json!({"PlaneBlur": {"sigma": 2.0}}),
                &[("plane", "plane")],
            ),
            (
                "bevel",
                json!({"PlaneBevel": {"size": 2.0, "angle_degrees": 270.0, "side": side}}),
                &[("plane", "plane"), ("blurred", "blur")],
            ),
        ]);
        let Value::Plane(p) = run(g, None).expect("renders") else {
            panic!("not a plane")
        };
        let at = |x: usize, y: usize| p.data[y * 21 + x];
        assert_eq!(at(10, 5) > 0.5, top, "{side}: {}", at(10, 5));
        assert_eq!(at(10, 15) > 0.5, bottom, "{side}: {}", at(10, 15));
    }
}

#[test]
fn seam_carve_takes_the_flat_column_and_a_region_is_the_cut() {
    // Column 2 is the only one whose neighbours agree.
    let columns = [0u8, 120, 120, 120, 255];
    let mut bytes = Vec::new();
    let mut e = png::Encoder::new(&mut bytes, 5, 4);
    e.set_color(png::ColorType::Grayscale);
    e.set_depth(png::BitDepth::Eight);
    let mut writer = e.write_header().expect("a PNG header");
    writer
        .write_image_data(&columns.repeat(4))
        .expect("samples");
    writer.finish().expect("end");
    let source = json!({"RasterImage": {"source": {"PngBytes": bytes}, "size": [5, 4]}});
    let carve = json!({"SeamCarve": {"target_width": 4, "target_height": 4}});
    let whole = image(run(graph(&[("in", source.clone(), &[])]), None).expect("reads"));
    let carved = |roi| {
        let g = graph(&[
            ("in", source.clone(), &[]),
            ("carve", carve.clone(), &[("image", "in")]),
        ]);
        image(run(g, roi).expect("carves"))
    };
    let full = carved(None);
    for (x, from) in [0, 1, 3, 4].into_iter().enumerate() {
        assert_eq!(px(&full, x as i64, 2), px(&whole, from, 2), "column {x}");
    }
    let roi = Rect::new(1, 1, 2, 2);
    let part = carved(Some(roi));
    assert_eq!(part.rect, roi);
    assert_eq!(
        part.rgb.cpu().expect("cpu").len(),
        4 * usize::from(part.channels)
    );
    assert_eq!(px(&part, 2, 2), px(&full, 2, 2));

    let sized = |w: u32, h: u32| {
        let carve = json!({"SeamCarve": {"target_width": w, "target_height": h}});
        let g = graph(&[
            ("in", source.clone(), &[]),
            ("carve", carve, &[("image", "in")]),
        ]);
        run(g, None)
    };
    let same = image(sized(5, 4).expect("the same size"));
    for x in 0..5 {
        assert_eq!(px(&same, x, 2), px(&whole, x, 2), "column {x}");
    }
    for (w, h, field) in [
        (6, 4, "target_width"),
        (5, 5, "target_height"),
        (0, 4, "target_width"),
        (5, 0, "target_height"),
    ] {
        match sized(w, h) {
            Err(PixlError::InvalidRequest { field: f, .. }) => {
                assert!(f.ends_with(field), "{field}: {f}")
            }
            other => panic!("{field}: {other:?}"),
        }
    }
}

fn corner(x: f32, y: f32) -> Json {
    json!({"anchor": [x, y], "in_ctrl": [x, y], "out_ctrl": [x, y]})
}

fn square(at: f32, side: f32) -> Json {
    let (a, b) = (at, at + side);
    json!({"PathLiteral": {"path": {"subpaths": [{"closed": true, "op": "Combine",
        "knots": [corner(a, a), corner(b, a), corner(b, b), corner(a, b)]}],
        "fill_rule": "NonZero", "inverted": false}}})
}

/// The area a fill of `nodes`' last geometry covers on a 50 × 50 canvas.
fn area(nodes: Vec<(&str, Json, &[(&str, &str)])>, last: &str) -> f64 {
    let fill = json!({"VectorFill": {"canvas": [50, 50], "paint": {"Solid": [1.0, 1.0, 1.0]}}});
    let inputs = [("geometry", last)];
    // Rebound so the list's lifetime may shrink to `inputs`'.
    let mut nodes: Vec<(&str, Json, &[(&str, &str)])> = nodes;
    nodes.push(("fill", fill, &inputs));
    let i = image(run(graph(&nodes), None).expect("renders"));
    let alpha = i.alpha.as_ref().expect("alpha").cpu().expect("cpu");
    alpha.iter().map(|&a| f64::from(a)).sum()
}

#[test]
fn shapes_cover_their_areas() {
    let shape = |s: Json| json!({"PathLiveShape": {"shape": s}});
    let ellipse = shape(json!({"Ellipse": {"rect": [5.0, 5.0, 40.0, 30.0]}}));
    let got = area(vec![("g", ellipse, &[])], "g");
    let want = std::f64::consts::PI * 20.0 * 15.0;
    assert!((got - want).abs() < want * 0.01, "ellipse {got}");
    // Four sides in a circle of radius 20: a diamond of area 2r².
    let diamond =
        shape(json!({"Polygon": {"rect": [5.0, 5.0, 40.0, 40.0], "sides": 4, "star_ratio": 1.0}}));
    let got = area(vec![("g", diamond, &[])], "g");
    assert!((got - 800.0).abs() < 8.0, "diamond {got}");
    // Two 20 px squares overlapping by 10 × 10.
    let union = json!({"PathBoolean": {"op": "Union", "resolution": 4.0}});
    let got = area(
        vec![
            ("a", square(5.0, 20.0), &[] as &[_]),
            ("b", square(15.0, 20.0), &[] as &[_]),
            ("u", union, &[("a", "a"), ("b", "b")]),
        ],
        "u",
    );
    assert!((got - 700.0).abs() < 7.0, "union {got}");
}

#[test]
fn outlines_corners_and_offsets_cover_their_areas() {
    let line = json!({"PathLiteral": {"path": {"subpaths": [{"closed": false, "op": "Combine",
        "knots": [corner(10.0, 25.0), corner(30.0, 25.0)]}],
        "fill_rule": "NonZero", "inverted": false}}});
    let stroke = json!({"width": 4.0, "paint": {"Solid": [1.0, 1.0, 1.0]}, "opacity": 1.0,
        "align": "Centre", "cap": "Butt", "join": "Miter", "miter_limit": 4.0, "dashes": [],
        "dash_offset": 0.0, "width_profile": null});
    // A 20 px square at 15..35, and the line 20 × 4.
    for (name, source, op, want) in [
        (
            "outline",
            line,
            json!({"PathOutlineStroke": {"stroke": stroke}}),
            80.0,
        ),
        (
            "rounded",
            square(15.0, 20.0),
            json!({"PathRoundedCorners": {"radius": 5.0}}),
            400.0 - (4.0 - std::f64::consts::PI) * 25.0,
        ),
        (
            "offset",
            square(15.0, 20.0),
            json!({"PathOffset": {"distance": 5.0, "join": "Miter"}}),
            900.0,
        ),
    ] {
        let got = area(
            vec![("p", source, &[] as &[_]), ("op", op, &[("geometry", "p")])],
            "op",
        );
        assert!(
            (got - want).abs() < want * 0.01,
            "{name} {got} is not {want}"
        );
    }
}

#[test]
fn a_radial_gradient_is_linear_in_the_distance_over_the_radius() {
    let fill = json!({"RadialGradientFill": {"canvas": [21, 1], "centre": [0.5, 0.5], "radius": 10.0,
        "stops": [{"position": 0.0, "colour": [0.0, 0.0, 0.0]},
            {"position": 1.0, "colour": [1.0, 1.0, 1.0]}]}});
    let i = image(run(graph(&[("fill", fill, &[])]), None).expect("renders"));
    for (x, v) in [(0, 0.0), (5, 0.5), (10, 1.0), (20, 1.0)] {
        close(&px(&i, x, 0), &[v, v, v, 1.0], 1e-6);
    }
}

#[test]
fn a_liquify_dab_reads_its_centre_from_one_push_back() {
    let over = json!({"Composite": {"blend": blend("Normal"), "opacity": 1.0}});
    // The dab's centre is that of pixel (10, 10), and (8, 10) is the lit one.
    let liquify = json!({"Liquify": {"resampler": "Nearest",
        "strokes": [{"dabs": [{"x": 0.5, "y": 0.5, "radius": 0.3, "push": [2.0, 0.0]}]}]}});
    let g = graph(&[
        ("zero", blank([0, 0, 21, 21], 0.0), &[]),
        ("one", blank([8, 10, 1, 1], 1.0), &[]),
        ("both", over, &[("under", "zero"), ("over", "one")]),
        ("liquify", liquify, &[("image", "both")]),
    ]);
    let i = image(run(g, None).expect("renders"));
    assert_eq!(px(&i, 10, 10)[3], 1.0);
    assert_eq!(px(&i, 0, 0)[3], 0.0);
}

/// A push over a ramp reads the ramp's value one displacement back: the push
/// times the falloff `u²(3 − 2u)`, `u = 1 − distance / radius`.
#[test]
fn a_liquify_push_moves_a_ramp_by_its_slope_times_the_falloff() {
    // 0 at the first pixel's centre to 1 at the last's: 1/20 a pixel.
    let ramp = json!({"LinearGradientFill": {"canvas": [21, 21], "start": [0.5, 0.0],
        "end": [20.5, 0.0], "stops": [{"position": 0.0, "colour": [0.0, 0.0, 0.0]},
            {"position": 1.0, "colour": [1.0, 1.0, 1.0]}]}});
    let liquify = json!({"Liquify": {"resampler": "Bilinear",
        "strokes": [{"dabs": [{"x": 0.5, "y": 0.5, "radius": 0.3, "push": [1.5, 0.0]}]}]}});
    let g = graph(&[
        ("ramp", ramp, &[]),
        ("liquify", liquify, &[("image", "ramp")]),
    ]);
    let i = image(run(g, None).expect("renders"));
    // The dab is on pixel (10, 10), its radius 0.3 · 21.
    for x in [10, 13, 7, 18] {
        let u = (1.0 - f64::from((x - 10i32).abs()) / (f64::from(0.3f32) * 21.0)).max(0.0);
        let v = ((f64::from(x) - 1.5 * u * u * (3.0 - 2.0 * u)) / 20.0) as f32;
        close(&px(&i, x.into(), 10), &[v, v, v, 1.0], 1e-5);
    }
}

/// A straight edge under a blur is the Gaussian's running sum `h`; the light
/// at 240° faces its slope down by sin 60°, and the amount is
/// `clamp(|∇h| · (2·size + 1)) · sin 60° · alpha`.
#[test]
fn a_bevel_of_a_straight_edge_is_its_light_and_normal() {
    // Rows 5..=15 at alpha 0.5, the full width.
    let h = |y: i64| 0.5 * taps(2.0, 5 - y, 15 - y);
    for (side, lit) in [("Highlight", [5, 6, 8]), ("Shadow", [15, 14, 12])] {
        let over = json!({"Composite": {"blend": blend("Normal"), "opacity": 1.0}});
        let g = graph(&[
            ("zero", blank([0, 0, 21, 21], 0.0), &[]),
            ("one", blank([0, 5, 21, 11], 0.5), &[]),
            ("both", over, &[("under", "zero"), ("over", "one")]),
            ("plane", json!({"AlphaToPlane": {}}), &[("image", "both")]),
            (
                "blur",
                json!({"PlaneBlur": {"sigma": 2.0}}),
                &[("plane", "plane")],
            ),
            (
                "bevel",
                json!({"PlaneBevel": {"size": 2.0, "angle_degrees": 240.0, "side": side}}),
                &[("plane", "plane"), ("blurred", "blur")],
            ),
        ]);
        let Value::Plane(p) = run(g, None).expect("renders") else {
            panic!("not a plane")
        };
        let at = |y: i64| p.data[(y * 21 + 10) as usize];
        for y in lit {
            let slope = ((h(y + 1) - h(y - 1)) / 2.0).abs();
            let want = (slope * 5.0).min(1.0) * 60f64.to_radians().sin() * 0.5;
            close(&[at(y)], &[want as f32], 1e-5);
        }
        // The other edge faces away, and outside the silhouette is nothing.
        for y in lit.map(|y| 20 - y).into_iter().chain([4, 16]) {
            assert_eq!(at(y), 0.0, "{side}: row {y}");
        }
    }
}

/// sRGB's decoding (IEC 61966-2-1).
fn decoded(code: u8) -> f64 {
    let v = f64::from(code) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// A grey `2 × 2` tile as RGBA codes: its colour and alpha tell where a
/// texel landed.
const TEXELS: [[u8; 2]; 4] = [[255, 255], [0, 255], [188, 255], [128, 128]];

fn tile() -> Json {
    let samples: Vec<u8> = TEXELS.iter().flat_map(|&[v, a]| [v, v, v, a]).collect();
    png_bytes(png::ColorType::Rgba, 2, 2, &samples)
}

/// Texel `k` of [`TEXELS`], linear: grey is grey in PixlRGB.
fn texel(k: usize) -> [f32; 4] {
    let [v, a] = TEXELS[k];
    let v = decoded(v) as f32;
    [v, v, v, f32::from(a) / 255.0]
}

#[test]
fn a_tile_lands_where_its_scale_and_steps_put_it() {
    // Painted at two canvas pixels a texel from the canvas's corner.
    let paint = json!({"PatternPaint": {"canvas": [8, 8], "source": tile(), "scale": 2.0,
        "strokes": {"strokes": [{"dabs": [{"x": 0.5, "y": 0.5, "radius": 0.5, "pressure": 1.0}],
            "softness": 0.0, "flow": 1.0}]}}});
    let i = image(run(graph(&[("paint", paint, &[])]), None).expect("renders"));
    for (x, y) in [(2, 2), (3, 3), (4, 3), (5, 2), (2, 4), (4, 4), (5, 5)] {
        let k = (y / 2 % 2) * 2 + x / 2 % 2;
        close(&px(&i, x as i64, y as i64), &texel(k), 1e-3);
    }
    assert_eq!(px(&i, 0, 0)[3], 0.0, "outside the stroke");

    // A copy every three pixels from `from`: a column and a row between them
    // are clear. Whole steps keep the cell's samples, the copy at (0, 0) cut
    // from it and the others one copy moved.
    let cell = json!({"RasterImage": {"source": tile(), "size": [2, 2]}});
    for (from, resampler) in [(1, "Nearest"), (0, "Bilinear"), (1, "Lanczos3")] {
        let tiled = json!({"TileImage": {"canvas": [8, 6], "origin": [from as f64, 0.0],
            "steps": [[3.0, 0.0], [0.0, 3.0]], "resampler": resampler}});
        let g = graph(&[
            ("cell", cell.clone(), &[]),
            ("tiled", tiled, &[("image", "cell")]),
        ]);
        let i = image(run(g, None).expect("renders"));
        for y in 0..6usize {
            for x in 0..8usize {
                let (u, v) = ((x + 3 - from) % 3, y % 3);
                let got = px(&i, x as i64, y as i64);
                if u < 2 && v < 2 {
                    close(&got, &texel(v * 2 + u), 1e-3);
                } else {
                    assert!(got[3].abs() < 1e-6, "({x}, {y}) is between copies");
                }
            }
        }
    }
}

/// A COLR glyph is its layers in order, each in its CPAL colour, met in
/// linear light: the square in (30, 80, 200) under the triangle in
/// (240, 220, 20) at alpha 128/255.
#[test]
fn a_colour_glyph_is_its_layers_in_the_palettes_linear_colours() {
    // Linear sRGB → XYZ (IEC 61966-2-1), then XYZ → PixlRGB
    // (docs/pixlrgb/README.md).
    let to_xyz = [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ];
    let to_pixl = [
        [0.9768075112, 0.2414872446, -0.1560061742],
        [-0.4884438167, 1.3598071400, 0.0958968251],
        [0.0016544875, -0.0032141070, 0.9197322996],
    ];
    let linear = |codes: [u8; 3]| {
        let times = |m: [[f64; 3]; 3], v: [f64; 3]| {
            m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
        };
        times(to_pixl, times(to_xyz, codes.map(decoded)))
    };
    // At 100 px to the 1000-unit em, from (10, 90) on the baseline.
    let run_of = json!({"GlyphRun": {"glyphs": [{"font": "colour", "glyph_id": 3,
        "origin": [10.0, 90.0], "size_px": 100.0, "rotation_radians": 0.0}]}});
    let paint = json!({"GlyphColourLayers": {"canvas": [110, 110], "palette": 0,
        "foreground": [0.0, 0.0, 0.0], "resampler": "Bilinear"}});
    let g = graph(&[("run", run_of, &[]), ("paint", paint, &[("glyphs", "run")])]);
    let i = image(run(g, None).expect("renders"));
    let (under, top) = (linear([30, 80, 200]), linear([240, 220, 20]));
    let a = 128.0 / 255.0;
    let both = [0, 1, 2].map(|c| top[c] * a + under[c] * (1.0 - a));
    for (x, y, colour, alpha) in [(95, 15, under, 1.0), (50, 50, both, 1.0), (34, 92, top, a)] {
        let [r, g, b] = colour.map(|v| v as f32);
        close(&px(&i, x, y), &[r, g, b, alpha as f32], 2e-3);
    }
    assert_eq!(px(&i, 5, 5)[3], 0.0, "outside both outlines");
}

#[test]
fn a_path_group_moves_its_knots_by_the_transform() {
    let t = json!({"Transform3": {"translate": [3.0, 4.0, 0.0], "rotate": [0.0, 0.0, 0.0],
        "scale": [2.0, 2.0, 1.0], "anchor": [0.0, 0.0, 0.0]}});
    let g = graph(&[
        ("path", square(1.0, 2.0), &[]),
        ("t", t, &[]),
        (
            "group",
            json!({"PathGroup": {"meeting": "AsStated"}}),
            &[("paths", "path"), ("transform", "t")],
        ),
    ]);
    let Value::Geometry(p) = run(g, None).expect("renders") else {
        panic!("not geometry")
    };
    let at: Vec<[f32; 2]> = p.subpaths[0].knots.iter().map(|k| k.anchor).collect();
    assert_eq!(at, [[5.0, 6.0], [9.0, 6.0], [9.0, 10.0], [5.0, 10.0]]);
}

#[test]
fn a_constant_warp_is_a_translation() {
    let source = json!({"RasterImage": {"source": white(4, 4)["Image"]["source"], "size": [4, 4]}});
    let warp = json!({"WarpGrid": {"grid": {"cols": 2, "rows": 2, "offsets": [[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [2.0, 0.0]]},
        "resampler": "Nearest"}});
    let g = graph(&[("in", source, &[]), ("warp", warp, &[("image", "in")])]);
    let i = image(run(g, None).expect("renders"));
    assert_eq!(px(&i, 1, 1)[3], 0.0);
    close(&px(&i, 2, 1), &[1.0, 1.0, 1.0, 1.0], 1e-5);
    close(&px(&i, 5, 1), &[1.0, 1.0, 1.0, 1.0], 1e-5);
}

#[test]
fn an_unbounded_size_is_refused_before_it_is_allocated() {
    let source = ("in", blank([0, 0, 4, 4], 1.0), &[] as &[(&str, &str)]);
    let plane = (
        "plane",
        json!({"AlphaToPlane": {}}),
        &[("image", "in")] as &[_],
    );
    let shape = |sides: u32| json!({"PathLiveShape": {"shape": {"Polygon": {"rect": [0.0, 0.0, 10.0, 10.0], "sides": sides, "star_ratio": 0.5}}}});
    for (field, nodes) in [
        (
            "sigma",
            vec![
                source.clone(),
                plane.clone(),
                (
                    "b",
                    json!({"PlaneBlur": {"sigma": 1e9}}),
                    &[("plane", "plane")] as &[_],
                ),
            ],
        ),
        (
            "radius",
            vec![
                source.clone(),
                (
                    "g",
                    json!({"Glow": {"radius": 1e9, "strength": 1.0, "colour": null}}),
                    &[("image", "in")] as &[_],
                ),
            ],
        ),
        (
            "shape.Polygon.sides",
            vec![("s", shape(u32::MAX), &[] as &[_])],
        ),
        ("shape.Polygon.sides", vec![("s", shape(2), &[] as &[_])]),
        (
            "radius",
            vec![(
                "g",
                json!({"RadialGradientFill": {"canvas": [4, 4], "centre": [2.0, 2.0],
                    "radius": 0.0, "stops": [{"position": 0.0, "colour": [0.0, 0.0, 0.0]}]}}),
                &[] as &[_],
            )],
        ),
        (
            "angle_degrees",
            vec![
                source.clone(),
                plane.clone(),
                (
                    "bevel",
                    // Past `f32`'s range: infinite once read.
                    json!({"PlaneBevel": {"size": 2.0, "angle_degrees": 1e39,
                        "side": "Shadow"}}),
                    &[("plane", "plane"), ("blurred", "plane")] as &[_],
                ),
            ],
        ),
    ] {
        let err = run(graph(&nodes), None).expect_err(field).to_string();
        assert!(err.contains(field), "{field}: {err}");
    }
}

// ── Layers ───────────────────────────────────────────────────────────────

const RED: [f32; 3] = [1.0, 0.0, 0.0];
const GREEN: [f32; 3] = [0.0, 1.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];
const CLEAR: [f32; 4] = [0.0; 4];

fn opaque([r, g, b]: [f32; 3]) -> [f32; 4] {
    [r, g, b, 1.0]
}

/// A closed rectangle, `op` among its path's loops.
fn loop_of([x0, y0, x1, y1]: [f32; 4], op: &str) -> Json {
    json!({"closed": true, "op": op,
        "knots": [corner(x0, y0), corner(x1, y0), corner(x1, y1), corner(x0, y1)]})
}

fn path_of(loops: Vec<Json>, fill_rule: &str) -> Json {
    json!({"subpaths": loops, "fill_rule": fill_rule, "inverted": false})
}

fn filled(path: Json, colour: [f32; 3]) -> Json {
    layer(
        json!({"Vector": {"path": path, "fill": {"Solid": colour}, "stroke": null}}),
        json!({}),
    )
}

fn boxed(rect: [f32; 4], colour: [f32; 3]) -> Json {
    filled(path_of(vec![loop_of(rect, "Combine")], "NonZero"), colour)
}

/// Dabs of `(x, y, radius)` at full pressure.
fn strokes(dabs: &[[f32; 3]], softness: f32, flow: f32) -> Json {
    let dabs: Vec<Json> = dabs
        .iter()
        .map(|[x, y, radius]| json!({"x": x, "y": y, "radius": radius, "pressure": 1.0}))
        .collect();
    json!({"strokes": [{"dabs": dabs, "softness": softness, "flow": flow}]})
}

fn still_dynamics(seed: u32) -> Json {
    json!({"seed": seed, "size_jitter": 0.0, "opacity_jitter": 0.0, "scatter": 0.0})
}

fn paint(colour: [f32; 3], strokes: Json, dynamics: Json, tip: Json) -> Json {
    layer(
        json!({"Paint": {"colour": colour, "strokes": strokes, "pen": "Unstated",
            "dynamics": dynamics, "tip": tip}}),
        json!({}),
    )
}

/// sRGB's transfer (IEC 61966-2-1), there and back.
fn encode(v: f64) -> f64 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn decode(v: f64) -> f64 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// A grade layer of one exposure stop in the working space.
fn one_stop() -> GradeStage {
    let mut primary = Primary::IDENTITY;
    primary.exposure = 1.0;
    GradeStage {
        space: GradeSpace::LinearWorking,
        ops: vec![GradeOp::Primary(primary)],
    }
}

#[test]
fn layers_composite_to_their_values() {
    let srgb = json!({"Encoded": {"space": "Srgb", "intent": "RelativeColorimetric",
        "black_point_compensation": false}});
    // Greys keep their value across the primaries, so this is the transfer.
    let multiplied = decode(encode(0.5) * encode(0.25)) as f32;
    let exposed = json!({"Adjustment": {"layer": {"name": "g", "enabled": true, "mask": null,
        "opacity": 1.0, "blend": blend("Normal"), "stages": [one_stop()]}}});
    let isolated = json!({"Group": {"isolation": "Isolated", "children": [solid(RED, json!({}))]}});
    let line = json!({"subpaths": [{"closed": false, "op": "Combine",
        "knots": [corner(2.0, 8.0), corner(14.0, 8.0)]}], "fill_rule": "NonZero", "inverted": false});
    let stroke = json!({"width": 3.0, "paint": {"Solid": RED}, "opacity": 1.0, "align": "Centre",
        "cap": "Round", "join": "Round", "miter_limit": 10.0, "dashes": [], "dash_offset": 0.0,
        "width_profile": null});
    let stroked = layer(
        json!({"Vector": {"path": line, "fill": null, "stroke": stroke}}),
        json!({}),
    );
    // Four Bezier quarters of a circle of radius 6 about (22, 8).
    let k = 6.0 * 0.552_284_7;
    let at =
        |a: [f32; 2], i: [f32; 2], o: [f32; 2]| json!({"anchor": a, "in_ctrl": i, "out_ctrl": o});
    let ellipse = path_of(
        vec![json!({"closed": true, "op": "Combine", "knots": [
            at([22.0, 2.0], [22.0 - k, 2.0], [22.0 + k, 2.0]),
            at([28.0, 8.0], [28.0, 8.0 - k], [28.0, 8.0 + k]),
            at([22.0, 14.0], [22.0 + k, 14.0], [22.0 - k, 14.0]),
            at([16.0, 8.0], [16.0, 8.0 + k], [16.0, 8.0 - k])]})],
        "NonZero",
    );
    let holed = |rule: &str, op: &str| {
        let loops = vec![
            loop_of([2.0, 2.0, 14.0, 14.0], "Combine"),
            loop_of([6.0, 6.0, 10.0, 10.0], op),
        ];
        vec![solid(BLUE, json!({})), filled(path_of(loops, rule), RED)]
    };
    let mut turned = boxed([4.0, 4.0, 20.0, 8.0], RED);
    turned["transform"]["rotation_degrees"] = json!(90.0);
    turned["transform"]["anchor"] = json!([12.0, 12.0]);
    let mut warped = boxed([8.0, 8.0, 24.0, 24.0], [1.0; 3]);
    warped["transform"]["warp"] = json!({"cols": 2, "rows": 2,
        "offsets": [[0.0, 0.0], [0.0, 0.0], [8.0, 0.0], [8.0, 0.0]]});
    let tipped = |dab: [f32; 3], tip: Json| {
        let strokes = strokes(&[dab], 0.0, 1.0);
        vec![
            solid(BLUE, json!({})),
            paint(RED, strokes, still_dynamics(0), tip),
        ]
    };
    let square = [0.5, 0.5, 0.25];
    let flat = [32.5 / 64.0, 32.5 / 64.0, 0.25];
    let green = strokes(&[[0.1, 0.5, 0.08], [0.9, 0.5, 0.08]], 0.0, 1.0);
    let erase = layer(
        json!({"Erase": {"strokes": strokes(&[[0.5, 0.5, 0.15]], 0.0, 1.0)}}),
        json!({"opacity": 0.5}),
    );
    for (name, size, layers, tol, probes) in [
        (
            "normal over",
            [8, 8],
            vec![
                solid([0.25, 0.5, 0.75], json!({})),
                solid([1.0, 0.0, 0.5], json!({})),
            ],
            1e-6,
            vec![
                ([0, 0], [1.0, 0.0, 0.5, 1.0]),
                ([7, 7], [1.0, 0.0, 0.5, 1.0]),
            ],
        ),
        (
            "half opacity",
            [8, 8],
            vec![
                solid([0.5, 0.25, 0.0], json!({})),
                solid([1.0, 0.5, 0.25], json!({"opacity": 0.5})),
            ],
            1e-6,
            vec![([3, 3], [0.75, 0.375, 0.125, 1.0])],
        ),
        (
            "multiply in encoded sRGB",
            [8, 8],
            vec![
                solid([0.5; 3], json!({})),
                solid(
                    [0.25; 3],
                    json!({"blend": {"mode": "Multiply", "space": srgb}}),
                ),
            ],
            1e-4,
            vec![([4, 4], opaque([multiplied; 3]))],
        ),
        (
            "an isolated group's opacity",
            [8, 8],
            vec![
                solid([0.0; 3], json!({})),
                layer(isolated, json!({"opacity": 0.5})),
            ],
            1e-6,
            vec![([4, 4], [0.5, 0.0, 0.0, 1.0])],
        ),
        (
            "a disabled layer",
            [8, 8],
            vec![
                solid([0.25, 0.5, 0.75], json!({})),
                solid(RED, json!({"enabled": false})),
            ],
            1e-6,
            vec![([4, 4], [0.25, 0.5, 0.75, 1.0])],
        ),
        (
            "an adjustment of one stop",
            [8, 8],
            vec![
                solid([0.25, 0.125, 0.5], json!({})),
                layer(exposed, json!({})),
            ],
            1e-6,
            vec![([4, 4], [0.5, 0.25, 1.0, 1.0])],
        ),
        (
            "a paint stroke",
            [32, 16],
            vec![
                solid(BLUE, json!({})),
                paint(GREEN, green, still_dynamics(0), json!("Round")),
            ],
            1e-6,
            vec![([16, 8], opaque(GREEN)), ([16, 2], opaque(BLUE))],
        ),
        (
            "an eraser halves alpha and keeps colour",
            [32, 32],
            vec![solid(RED, json!({})), erase],
            1e-6,
            vec![([16, 16], [1.0, 0.0, 0.0, 0.5]), ([2, 2], opaque(RED))],
        ),
        (
            "a filled rectangle and ellipse",
            [30, 16],
            vec![
                solid(BLUE, json!({})),
                boxed([2.0, 2.0, 14.0, 14.0], RED),
                filled(ellipse, GREEN),
            ],
            1e-6,
            vec![
                ([8, 8], opaque(RED)),
                ([1, 1], opaque(BLUE)),
                ([22, 8], opaque(GREEN)),
                ([16, 2], opaque(BLUE)),
            ],
        ),
        (
            "a stroke alone",
            [16, 16],
            vec![solid(BLUE, json!({})), stroked],
            1e-6,
            vec![([8, 8], opaque(RED)), ([8, 12], opaque(BLUE))],
        ),
        (
            "an even-odd hole",
            [16, 16],
            holed("EvenOdd", "Join"),
            1e-6,
            vec![([8, 8], opaque(BLUE)), ([4, 4], opaque(RED))],
        ),
        (
            "a subtracted hole",
            [16, 16],
            holed("NonZero", "Subtract"),
            1e-6,
            vec![([8, 8], opaque(BLUE)), ([4, 4], opaque(RED))],
        ),
        (
            "a quarter turn about an anchor",
            [24, 24],
            vec![solid(BLUE, json!({})), turned],
            1e-6,
            vec![([18, 12], opaque(RED)), ([12, 6], opaque(BLUE))],
        ),
        (
            "a warp grid bows the bottom edge",
            [32, 32],
            vec![solid([0.0; 3], json!({})), warped],
            1e-6,
            vec![([10, 20], opaque([0.0; 3])), ([10, 10], opaque([1.0; 3]))],
        ),
        (
            "a round tip misses the corner",
            [64, 64],
            tipped(square, json!("Round")),
            1e-6,
            vec![([44, 44], opaque(BLUE))],
        ),
        (
            "a square tip covers it",
            [64, 64],
            tipped(square, json!({"Square": {"angle_degrees": 0.0}})),
            1e-6,
            vec![([44, 44], opaque(RED)), ([32, 32], opaque(RED))],
        ),
        (
            "a round tip misses the bar's corner",
            [64, 64],
            tipped(flat, json!("Round")),
            1e-6,
            vec![([48, 36], opaque(BLUE))],
        ),
        (
            "a flat tip is a bar",
            [64, 64],
            tipped(flat, json!({"Flat": {"angle_degrees": 0.0}})),
            1e-6,
            vec![([48, 36], opaque(RED)), ([48, 40], opaque(BLUE))],
        ),
    ] {
        let i = drawn(size, layers);
        for ([x, y], want) in probes {
            let got = px(&i, x, y);
            assert!(
                got.iter().zip(want).all(|(g, w)| (g - w).abs() <= tol),
                "{name} ({x}, {y}): {got:?} is not {want:?}"
            );
        }
    }
}

#[test]
fn a_gradient_layer_ramps_between_its_points_and_holds_past_them() {
    let g = json!({"Gradient": {"from": [0.0, 0.0, 0.0], "to": [1.0, 1.0, 1.0],
        "start": [2.0, 4.0], "end": [14.0, 4.0]}});
    let i = drawn([16, 8], vec![layer(g, json!({}))]);
    close(&px(&i, 0, 4), &opaque([0.0; 3]), 1e-6);
    close(&px(&i, 15, 4), &opaque([1.0; 3]), 1e-6);
    let mid = px(&i, 8, 4)[0];
    assert!(mid > 0.3 && mid < 0.7, "{mid}");
}

#[test]
fn an_image_layer_lands_where_its_offset_says() {
    let samples: Vec<u8> = (0..12).flat_map(|i| [20 * i, 255 - 20 * i, 90]).collect();
    let source = picture(png_bytes(png::ColorType::Rgb, 4, 3, &samples));
    let origin = drawn([4, 3], vec![layer(source.clone(), json!({}))]);
    assert_eq!(px(&origin, 0, 0)[3], 1.0);
    let shifted = layer(source, json!({"transform": moved([3.0, 2.0])}));
    let i = drawn([10, 7], vec![solid([0.0; 3], json!({})), shifted]);
    for (x, y) in [(0, 0), (9, 6)] {
        assert_eq!(px(&i, x, y), opaque([0.0; 3]), "outside ({x}, {y})");
    }
    for y in 0..3 {
        for x in 0..4 {
            close(&px(&i, x + 3, y + 2), &px(&origin, x, y), 1e-6);
        }
    }
}

#[test]
fn a_smart_image_filter_grades_its_own_pixels() {
    let source = png_bytes(png::ColorType::Rgb, 8, 8, &[96; 192]);
    let plain = drawn([8, 8], vec![layer(picture(source.clone()), json!({}))]);
    let smart = json!({"SmartImage": {"source": source, "resampler": "Bilinear",
        "filters": [one_stop()]}});
    let graded = drawn([8, 8], vec![layer(smart, json!({}))]);
    let (a, b) = (px(&plain, 4, 4), px(&graded, 4, 4));
    assert!(a[0] > 0.01 && a[0] < 0.45, "{a:?}");
    close(&b, &[2.0 * a[0], 2.0 * a[1], 2.0 * a[2], a[3]], 1e-5);
}

#[test]
fn a_bevel_an_overlay_and_a_liquify_change_the_layer_they_are_on() {
    let grey = |styles: Json| {
        let mut l = boxed([8.0, 8.0, 24.0, 24.0], [0.5; 3]);
        l["styles"] = styles;
        drawn([32, 32], vec![l])
    };
    let i = grey(json!([{"Bevel": {"size": 2.0, "highlight": [1.0, 1.0, 1.0],
        "shadow": [0.0, 0.0, 0.0], "angle_degrees": 270.0}}]));
    let (top, bottom) = (px(&i, 16, 8)[0], px(&i, 16, 23)[0]);
    assert!(top > 0.6 && bottom < 0.4, "{top} {bottom}");

    let i = grey(json!([{"OverlayFill": {"paint": {"LinearGradient": {
        "stops": [{"position": 0.0, "colour": RED}, {"position": 1.0, "colour": BLUE}],
        "start": [8.0, 16.0], "end": [24.0, 16.0]}}}}]));
    let p = px(&i, 12, 16);
    assert!(p[0] > p[2] + 0.2 && p[0] < 0.95 && p[3] == 1.0, "{p:?}");
    assert_eq!(px(&i, 4, 16)[3], 0.0);

    let mut pushed = boxed([8.0, 8.0, 24.0, 24.0], [1.0; 3]);
    pushed["liquify"] =
        json!([{"dabs": [{"x": 0.5, "y": 0.5, "radius": 0.9, "push": [6.0, 0.0]}]}]);
    let i = drawn([32, 32], vec![solid([0.0; 3], json!({})), pushed]);
    close(&px(&i, 10, 16), &opaque([0.0; 3]), 1e-6);
    assert!(px(&i, 25, 16)[0] > 0.3, "{:?}", px(&i, 25, 16));
}

#[test]
fn a_smudge_and_a_mixer_carry_colour_along_the_stroke() {
    let dabs = |x: f32, step: f32, radius: f32| -> Vec<[f32; 3]> {
        (0..9).map(|i| [x + step * i as f32, 0.5, radius]).collect()
    };
    // Red left of x = 32, blue right of it.
    let smudge = json!({"Smudge": {"strokes": strokes(&dabs(0.25, 0.0625, 0.08), 0.0, 1.0),
        "strength": 0.5}});
    let i = drawn(
        [64, 32],
        vec![
            solid(RED, json!({})),
            boxed([32.0, 0.0, 64.0, 32.0], BLUE),
            layer(smudge, json!({})),
        ],
    );
    let (dragged, further) = (px(&i, 32, 16), px(&i, 37, 16));
    assert!(dragged[0] > 0.5 && dragged[2] < 0.5, "{dragged:?}");
    assert!(further[0] > 0.1 && further[0] < dragged[0], "{further:?}");
    close(&px(&i, 34, 4), &opaque(BLUE), 1e-6);
    close(&px(&i, 20, 16), &opaque(RED), 1e-6);

    let mixer = json!({"Mixer": {"colour": GREEN,
        "strokes": strokes(&dabs(0.12, 0.095, 0.12), 0.0, 1.0), "mix_strength": 0.5}});
    let i = drawn(
        [64, 32],
        vec![solid(BLUE, json!({})), layer(mixer, json!({}))],
    );
    let (start, end) = (px(&i, 7, 16), px(&i, 56, 16));
    assert!(
        (start[1] - 1.0).abs() < 1e-6 && start[2] < 0.05,
        "{start:?}"
    );
    assert!(end[2] > 0.9 && end[1] < 0.1, "{end:?}");
    close(&px(&i, 7, 4), &opaque(BLUE), 1e-6);
}

#[test]
fn a_pattern_repeats_at_its_scale() {
    // The tile is 640 px; at 20 / 640 its period is 20 px.
    let stamp = |x: f32| {
        layer(
            json!({"PatternPaint": {"source": {"Png": "tests/images/noisy_red.png"},
                "strokes": strokes(&[[x / 64.0, 16.5 / 32.0, 0.03]], 0.0, 1.0),
                "scale": 0.03125}}),
            json!({}),
        )
    };
    let i = drawn([64, 32], vec![stamp(10.5), stamp(30.5)]);
    assert!(px(&i, 10, 16)[3] > 0.0, "{:?}", px(&i, 10, 16));
    close(&px(&i, 10, 16), &px(&i, 30, 16), 1e-6);
    assert_eq!(px(&i, 40, 4), CLEAR);
}

#[test]
fn paint_dynamics_at_zero_read_no_seed_and_jitter_is_the_seeds() {
    let bits = |seed: u32, jitter: [f32; 3]| {
        let dabs = [
            [0.15, 0.5, 0.12],
            [0.35, 0.4, 0.1],
            [0.55, 0.6, 0.14],
            [0.75, 0.45, 0.09],
            [0.9, 0.55, 0.11],
        ];
        let dynamics = json!({"seed": seed, "size_jitter": jitter[0],
            "opacity_jitter": jitter[1], "scatter": jitter[2]});
        let painted = paint(GREEN, strokes(&dabs, 0.4, 0.9), dynamics, json!("Round"));
        let i = drawn([48, 32], vec![solid(BLUE, json!({})), painted]);
        let rgb = i.rgb.cpu().expect("cpu");
        rgb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    let (still, jitter) = ([0.0; 3], [0.9, 0.9, 0.2]);
    assert!(
        bits(0, still) == bits(u32::MAX, still),
        "no jitter, no seed"
    );
    let seven = bits(7, jitter);
    assert!(seven == bits(7, jitter), "one seed, one picture");
    assert!(seven != bits(8, jitter), "another seed");
    assert!(seven != bits(7, still), "the jitter moves dabs");
}

#[test]
fn text_layers_set_their_glyphs_where_the_font_puts_them() {
    // At 10 px "A" is a square 8 px a side from 1 px right of the pen up
    // from the baseline, "B" a triangle; each advances 10 px.
    let font = json!({"Resource": {"key": "made", "fallback_fonts": []}});
    let text = |text: &str, at: [f32; 2], frames: &[([f32; 4], &str)]| {
        let frames: Vec<Json> = frames
            .iter()
            .map(|(rect, align)| json!({"rect": rect, "align": align}))
            .collect();
        json!({"Text": {"text": text, "at": at, "size_px": 10.0, "colour": RED, "font": font,
            "frames": frames}})
    };
    let along = |a: [f32; 2], b: [f32; 2]| {
        json!({"TextOnPath": {"text": "A", "size_px": 10.0, "colour": RED, "font": font,
            "start_offset": 0.0, "path": {"subpaths": [{"closed": false, "op": "Combine",
                "knots": [corner(a[0], a[1]), corner(b[0], b[1])]}],
                "fill_rule": "NonZero", "inverted": false}}})
    };
    let one = |align| text("A", [0.0, 0.0], &[([0.0, 0.0, 40.0, 20.0], align)]);
    let chain = [
        ([0.0, 0.0, 25.0, 13.0], "Left"),
        ([32.0, 0.0, 30.0, 20.0], "Left"),
    ];
    for (name, size, kind, on, off) in [
        (
            "a point",
            [16, 16],
            text("A", [2.0, 2.0], &[]),
            vec![[7, 7]],
            vec![[15, 15]],
        ),
        (
            "a wrapped second line",
            [64, 40],
            text("AAAA BBBB", [0.0, 0.0], &[([0.0, 0.0, 45.0, 40.0], "Left")]),
            vec![[5, 5], [4, 18]],
            vec![[25, 11], [4, 12]],
        ),
        ("left", [48, 24], one("Left"), vec![[5, 5]], vec![[20, 5]]),
        (
            "centre",
            [48, 24],
            one("Centre"),
            vec![[20, 5]],
            vec![[5, 5]],
        ),
        (
            "right",
            [48, 24],
            one("Right"),
            vec![[35, 5]],
            vec![[20, 5]],
        ),
        (
            "overflow into the next frame",
            [64, 24],
            text("AA AA", [0.0, 0.0], &chain),
            vec![[5, 5], [15, 5], [37, 5], [47, 5]],
            vec![[27, 5]],
        ),
        (
            "on a level path",
            [64, 40],
            along([2.0, 20.0], [60.0, 20.0]),
            vec![[7, 16]],
            vec![[7, 21], [7, 11]],
        ),
        (
            "turned with the tangent",
            [48, 48],
            along([5.0, 35.0], [35.0, 5.0]),
            vec![[5, 28]],
            vec![[10, 31]],
        ),
    ] {
        let i = drawn(size, vec![layer(kind, json!({}))]);
        for [x, y] in on {
            let p = px(&i, x, y);
            assert!(
                p.iter().zip(opaque(RED)).all(|(g, w)| (g - w).abs() < 1e-6),
                "{name} ({x}, {y}): {p:?}"
            );
        }
        for [x, y] in off {
            assert_eq!(px(&i, x, y)[3], 0.0, "{name} ({x}, {y})");
        }
    }
}

#[test]
fn styles_grids_and_layer_kinds_are_refused_by_field() {
    let white = || boxed([8.0, 8.0, 24.0, 24.0], [1.0; 3]);
    let styled = |style: Json| {
        let mut l = white();
        l["styles"] = json!([style]);
        l
    };
    let mut warped = white();
    warped["transform"]["warp"] = json!({"cols": 2, "rows": 2, "offsets": [[0.0, 0.0]]});
    let mut pushed = white();
    pushed["liquify"] =
        json!([{"dabs": [{"x": 0.5, "y": 0.5, "radius": 0.0, "push": [1.0, 0.0]}]}]);
    let smudge = layer(
        json!({"Smudge": {"strokes": dab(), "strength": 0.5}}),
        json!({"transform": moved([1.0, 0.0])}),
    );
    let pattern = layer(
        json!({"PatternPaint": {"source": {"Png": "tests/images/grey_rgb_icc.png"},
            "strokes": dab(), "scale": 0.0}}),
        json!({}),
    );
    let ring = path_of(vec![loop_of([2.0, 2.0, 20.0, 20.0], "Combine")], "NonZero");
    let closed = layer(
        json!({"TextOnPath": {"text": "A", "path": ring, "size_px": 8.0, "colour": RED,
            "font": {"Resource": {"key": "made", "fallback_fonts": []}}, "start_offset": 0.0}}),
        json!({}),
    );
    let refused = |name: &str, graph: Result<Graph, PixlError>, field: &str| match graph
        .and_then(|g| run(g, None))
    {
        Err(PixlError::InvalidRequest { field: f, .. }) => {
            assert!(f.ends_with(field), "{name}: {f}")
        }
        other => panic!("{name}: {other:?}"),
    };
    for (name, layers, field) in [
        (
            "a shadow's opacity",
            vec![styled(json!({"DropShadow": {"colour": RED, "opacity": 1.5,
                "offset": [0.0, 0.0], "radius": 1.0}}))],
            "opacity",
        ),
        (
            "a stroke of no width",
            vec![styled(
                json!({"Stroke": {"width": 0.0, "paint": {"Solid": BLUE},
                "align": "Centre"}}),
            )],
            "width",
        ),
        (
            "a negative glow",
            vec![styled(
                json!({"OuterGlow": {"colour": GREEN, "opacity": 1.0,
                "radius": -1.0}}),
            )],
            "layers[0].styles[0].radius",
        ),
        ("a short warp grid", vec![warped], "grid.offsets"),
        (
            "a liquify dab of no radius",
            vec![pushed],
            "strokes[0].dabs[0].radius",
        ),
        (
            "a moved smudge",
            vec![solid([0.0; 3], json!({})), smudge],
            "layers[1].transform",
        ),
        ("a pattern at scale 0", vec![pattern], "scale"),
        ("text along a closed path", vec![closed], "path"),
    ] {
        refused(name, lower([32, 32], layers), field);
    }

    // JSON states no NaN.
    let stated = json!({"width": 32, "height": 32, "layers": [white()]});
    let mut document: pixl_engine::Document = serde_json::from_value(stated).expect("a document");
    document.layers[0].styles = vec![LayerStyle::Bevel {
        size: 1.0,
        highlight: [1.0, f32::NAN, 1.0],
        shadow: [0.0; 3],
        angle_degrees: 0.0,
    }];
    let graph = graph_from_document(&document, Uid(0), None).map(|mut g| {
        g.outputs[0].name = "out".into();
        g
    });
    refused("a bevel's highlight", graph, "paint[1]");
}

// ── Paths made on their own box ──────────────────────────────────────────

/// `graph` rendered with every node an output besides `out`: an output is
/// made on its whole rectangle, so no path is cut to its box.
fn on_whole_canvases(graph: Graph, den: i64) -> RenderReport {
    let mut graph = graph;
    let every: Vec<Output> = graph
        .nodes
        .iter()
        .map(|n| Output {
            name: n.uid.to_string(),
            from: n.uid,
        })
        .collect();
    let mut asked = vec!["out".to_string()];
    asked.extend(every.iter().map(|o| o.name.clone()));
    graph.outputs.extend(every);
    render(RenderRequest {
        outputs: asked,
        scale: Rational { num: 1, den },
        ..request(graph, None, None)
    })
    .expect("renders")
}

/// The pixels made by every node of `kind`.
fn made(report: &RenderReport, kind: &str) -> usize {
    report
        .nodes
        .iter()
        .filter(|n| n.kind == kind)
        .filter_map(|n| n.rect)
        .map(Rect::pixels)
        .sum()
}

#[test]
fn paths_made_on_their_own_box_are_the_paths_made_on_the_canvas() {
    let stroke = |width: f32, align: &str, cap: &str, dashes: &[f32], profile: Json| {
        json!({"width": width, "paint": {"Solid": BLUE}, "opacity": 0.75, "align": align,
            "cap": cap, "join": "Miter", "miter_limit": 10.0, "dashes": dashes,
            "dash_offset": 0.25, "width_profile": profile})
    };
    let open = |knots: Vec<Json>| json!({"closed": false, "op": "Combine", "knots": knots});
    let bent = path_of(
        vec![open(vec![
            corner(12.0, 50.0),
            corner(40.0, 12.0),
            corner(44.0, 52.0),
        ])],
        "NonZero",
    );
    // A leaf whose handles reach well past it.
    let leaf = path_of(
        vec![json!({"closed": true, "op": "Combine", "knots": [
            {"anchor": [20.0, 30.0], "in_ctrl": [30.0, 60.0], "out_ctrl": [30.0, 0.0]},
            {"anchor": [70.0, 30.0], "in_ctrl": [60.0, 0.0], "out_ctrl": [60.0, 60.0]}]})],
        "NonZero",
    );
    let drawn_by = |path: &Json, fill: Json, stroke: Json| {
        layer(
            json!({"Vector": {"path": path, "fill": fill, "stroke": stroke}}),
            json!({}),
        )
    };
    let mut inverted = path_of(
        vec![loop_of([30.0, 20.0, 50.0, 40.0], "Combine")],
        "NonZero",
    );
    inverted["inverted"] = json!(true);
    let text = layer(
        json!({"Text": {"text": "AB", "at": [30.0, 20.0], "size_px": 20.0, "colour": RED,
            "font": {"Resource": {"key": "made", "fallback_fonts": []}}, "frames": []}}),
        json!({}),
    );
    let mut styled = boxed([30.3, 20.7, 50.1, 40.9], RED);
    styled["styles"] = json!([
        {"DropShadow": {"colour": BLUE, "opacity": 0.5, "offset": [9.0, 7.0], "radius": 2.0}},
        {"Stroke": {"width": 3.0, "paint": {"Solid": BLUE}, "align": "Outside"}}]);
    let mut masked = boxed([10.0, 10.0, 80.0, 40.0], RED);
    masked["mask"] = left_half();
    let mut dissolved = boxed([10.5, 10.0, 60.0, 40.0], RED);
    dissolved["blend"] = blend("Dissolve");
    dissolved["opacity"] = json!(0.5);
    let cases = [
        (
            "two squares",
            vec![
                boxed([4.3, 5.7, 20.1, 18.9], RED),
                boxed([50.5, 30.0, 70.0, 50.0], BLUE),
            ],
        ),
        (
            "a fill under a wide mitred stroke",
            vec![drawn_by(
                &bent,
                json!({"Solid": RED}),
                stroke(
                    7.0,
                    "Centre",
                    "Square",
                    &[],
                    json!({"points": [[0.0, 1.0], [1.0, 2.0]]}),
                ),
            )],
        ),
        (
            "dashes outside a leaf",
            vec![drawn_by(
                &leaf,
                Json::Null,
                stroke(5.0, "Outside", "Round", &[2.0, 1.0], Json::Null),
            )],
        ),
        (
            "a curved fill",
            vec![drawn_by(&leaf, json!({"Solid": RED}), Json::Null)],
        ),
        ("an inverted fill", vec![filled(inverted, RED)]),
        ("text", vec![text]),
        ("styles", vec![styled]),
        ("a mask", vec![masked]),
        ("a dissolve", vec![dissolved]),
        (
            "shapes off the canvas's edges",
            vec![
                boxed([-10.0, -10.0, 6.5, 6.5], RED),
                boxed([200.0, 200.0, 220.0, 220.0], BLUE),
            ],
        ),
    ];
    let every: Vec<Json> = cases
        .iter()
        .flat_map(|(_, layers)| layers.clone())
        .collect();
    for (name, layers) in cases.iter().cloned().chain([("all of them", every)]) {
        for den in [1, 3] {
            let graph = lower([96, 64], layers.clone()).expect(name);
            let whole = on_whole_canvases(graph.clone(), den);
            let want = image(whole.outputs[0].1.clone());
            let got = proxy(graph, den);
            assert_eq!(got.rect, want.rect, "{name} at 1/{den}");
            assert_eq!(
                got.rgb.cpu().unwrap(),
                want.rgb.cpu().unwrap(),
                "{name} at 1/{den}"
            );
            let alpha = |i: &ImageValue| i.alpha.as_ref().map(|a| a.cpu().unwrap().to_vec());
            assert_eq!(alpha(&got), alpha(&want), "{name} at 1/{den}");
        }
    }
}

#[test]
fn a_hundred_small_shapes_are_made_on_a_hundred_small_boxes() {
    // 4 × 4 squares on whole pixels; each box is a pixel wider all round.
    let layers = (0..100)
        .map(|k| {
            let (x, y) = (2.0 + 25.0 * (k % 10) as f32, 2.0 + 25.0 * (k / 10) as f32);
            boxed([x, y, x + 4.0, y + 4.0], RED)
        })
        .collect();
    let done = report(lower([256, 256], layers).expect("lowers"), None, None).expect("renders");
    assert_eq!(made(&done, "VectorFill"), 100 * 6 * 6);
    let picture = image(done.outputs[0].1.clone());
    assert_eq!(picture.rect, Rect::new(0, 0, 256, 256));
    assert_eq!(px(&picture, 229, 229), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(px(&picture, 232, 232)[3], 0.0);
}

/// The geometry `nodes` end in, as "path", filled white over a clear
/// `96 × 96` solid.
fn over_clear<'a>(mut nodes: Vec<(&'a str, Json, &'a [(&'a str, &'a str)])>) -> Graph {
    let fill = json!({"VectorFill": {"canvas": [96, 96], "paint": {"Solid": [1.0, 1.0, 1.0]}}});
    let over = json!({"Composite": {"blend": blend("Normal"), "opacity": 1.0}});
    nodes.extend([
        ("clear", blank([0, 0, 96, 96], 0.0), &[] as &[(&str, &str)]),
        ("fill", fill, &[("geometry", "path")]),
        ("over", over, &[("under", "clear"), ("over", "fill")]),
    ]);
    graph(&nodes)
}

fn literal(path: Json) -> Json {
    json!({"PathLiteral": {"path": path}})
}

#[test]
fn a_dragged_corner_is_never_clipped_by_where_it_was() {
    let cache = RenderCache::new(1 << 24);
    for to in [12.0, 60.0, 30.0, 90.0, 12.0] {
        let square = path_of(vec![loop_of([4.0, 4.0, to, to], "Combine")], "NonZero");
        let graph = over_clear(vec![("path", literal(square), &[])]);
        let done = report(graph, None, Some(Arc::clone(&cache))).expect("renders");
        let picture = image(done.outputs[0].1.clone());
        let at = to as i64;
        assert_eq!(px(&picture, at - 1, at - 1)[3], 1.0, "inside {to}");
        assert_eq!(px(&picture, at, at)[3], 0.0, "outside {to}");
    }
}

#[test]
fn an_inverted_path_takes_the_canvas_and_an_empty_one_a_pixel() {
    let mut inverted = path_of(
        vec![loop_of([30.0, 30.0, 40.0, 40.0], "Combine")],
        "NonZero",
    );
    inverted["inverted"] = json!(true);
    // Two squares that do not meet have an empty intersection.
    let apart = |x: f32| {
        literal(path_of(
            vec![loop_of([x, 10.0, x + 8.0, 18.0], "Combine")],
            "NonZero",
        ))
    };
    let meet = json!({"PathBoolean": {"op": "Intersect", "resolution": 1.0}});
    let ports: &[(&str, &str)] = &[("a", "a"), ("b", "b")];
    for (nodes, pixels, corner_alpha) in [
        (vec![("path", literal(inverted), &[] as &[_])], 96 * 96, 1.0),
        (
            vec![
                ("a", apart(10.0), &[] as &[_]),
                ("b", apart(50.0), &[]),
                ("path", meet, ports),
            ],
            1,
            0.0,
        ),
    ] {
        let done = report(over_clear(nodes), None, None).expect("renders");
        assert_eq!(made(&done, "VectorFill"), pixels);
        let picture = image(done.outputs[0].1.clone());
        assert_eq!(picture.rect, Rect::new(0, 0, 96, 96));
        assert_eq!(px(&picture, 95, 95)[3], corner_alpha);
    }
}

// ── Edits, the cache and bounds ──────────────────────────────────────────

/// A layer is drawn just before it is laid down, so a page of many layers
/// holds the picture so far and one layer, never all of them.
#[test]
fn a_layer_is_drawn_just_before_it_is_laid_down() {
    let layers = (0..6)
        .map(|k| solid([0.1 * k as f32, 0.5, 0.25], json!({"opacity": 0.5})))
        .collect();
    let mut graph = lower([8, 8], layers).expect("lowers");
    // The order a graph lists its nodes in says nothing.
    graph
        .nodes
        .sort_by_key(|n| matches!(*n.kind, NodeKind::Composite(_)));
    let made = report(graph, None, None).expect("renders").nodes;
    let waiting = made.iter().scan(0i32, |drawn, n| {
        *drawn += if n.kind == "Composite" { -1 } else { 1 };
        Some(*drawn)
    });
    assert!(waiting.max() <= Some(2), "{made:?}");
}

/// A layer dragged in a stack: what lies under it is made once more at most,
/// whatever its depth, and the picture is the one no cache gives.
#[test]
fn a_dragged_layer_keeps_one_picture_of_what_is_under_it() {
    let layers = (0..6)
        .map(|k| solid([0.1 * k as f32, 0.5, 0.25], json!({"opacity": 0.5})))
        .collect();
    let base = lower([8, 8], layers).expect("lowers");
    let stack: Vec<Uid> = base
        .nodes
        .iter()
        .filter(|n| matches!(*n.kind, NodeKind::Composite(_)))
        .map(|n| n.uid)
        .collect();
    let dragged = stack[stack.len() - 2];
    let cache = RenderCache::new(1 << 20);
    let made = |opacity: f32| {
        let edit = Edit::SetParam {
            uid: dragged,
            path: "/opacity".into(),
            value: json!(opacity),
        };
        let graph = apply_edits(&base, &[edit]).expect("applies").0;
        let drawn = |cache| report(graph.clone(), None, cache).expect("renders");
        let (kept, plain) = (drawn(Some(cache.clone())), drawn(None));
        assert_eq!(
            image(kept.outputs[0].1.clone()).rgb.cpu().expect("host"),
            image(plain.outputs[0].1.clone()).rgb.cpu().expect("host"),
            "at {opacity}"
        );
        let blended = |n: &&pixl_engine::graph::NodeReport| stack.contains(&n.uid) && !n.cache_hit;
        kept.nodes.iter().filter(blended).count()
    };
    assert_eq!(made(0.1), stack.len(), "the first render makes every layer");
    assert_eq!(made(0.2), stack.len(), "the second finds what is dragged");
    assert_eq!(made(0.3), 2, "then the dragged layer and the one over it");
    assert_eq!(made(0.4), 2);
}

#[test]
fn an_edit_is_rendered_past_the_cache_and_its_inverse_restores_the_picture() {
    let under = solid([0.5, 0.25, 0.0], json!({}));
    let over = solid([1.0, 0.5, 0.25], json!({}));
    let base = lower([8, 8], vec![under, over]).expect("lowers");
    let top = base.outputs[0].from;
    let composite = base
        .nodes
        .iter()
        .rev()
        .find(|n| matches!(*n.kind, NodeKind::Composite(_)))
        .expect("a composite")
        .uid;
    let cache = RenderCache::new(1 << 20);
    let shown = |g: &Graph| {
        let r = report(g.clone(), None, Some(cache.clone())).expect("renders");
        let hit = r.nodes.iter().any(|n| n.uid == top && n.cache_hit);
        let value = r.outputs.into_iter().next().expect("one output").1;
        (px(&image(value), 3, 3), hit)
    };
    let before = opaque([1.0, 0.5, 0.25]);
    assert_eq!(shown(&base), (before, false));
    assert_eq!(shown(&base), (before, true), "the same graph");

    let set = |path: &str, value: Json| Edit::SetParam {
        uid: composite,
        path: path.into(),
        value,
    };
    let (faded, undo) = apply_edits(&base, &[set("/opacity", json!(0.5))]).expect("applies");
    assert_eq!(shown(&faded), ([0.75, 0.375, 0.125, 1.0], false));
    let (back, _) = apply_edits(&faded, &undo).expect("undoes");
    assert_eq!(shown(&back).0, before);

    for (name, edit, field) in [
        ("no such leaf", set("/nothing", json!(1.0)), "edits[0].path"),
        (
            "another type",
            set("/opacity", json!("half")),
            "edits[0].value",
        ),
    ] {
        match apply_edits(&base, &[edit]) {
            Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field, "{name}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn a_placed_picture_is_bounded_by_where_it_lies() {
    let source = picture(png_bytes(png::ColorType::Rgb, 4, 2, &[128; 24]));
    let l = layer(source, json!({"transform": moved([5.0, 7.0])}));
    let g = lower([20, 20], vec![l]).expect("lowers");
    let place = g
        .nodes
        .iter()
        .find(|n| matches!(*n.kind, NodeKind::Place(_)))
        .expect("a placement")
        .uid;
    let view = GraphView::new(&g, &resources());
    assert_eq!(
        view.bounds(place, Time::ZERO).expect("bounds"),
        Rect::new(5, 7, 4, 2)
    );
    match view.bounds(Uid(u128::MAX), Time::ZERO) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "node"),
        other => panic!("{other:?}"),
    }
}

/// A solid is its rectangle at the render's scale, as every canvas is.
#[test]
fn a_solid_layer_is_the_size_of_its_proxy() {
    let red = || layer(json!({"Solid": {"colour": [1.0, 0.0, 0.0]}}), json!({}));
    // 4.5 rounds away from zero.
    for layers in [vec![red()], vec![red(), red()]] {
        let i = proxy(lower([9, 8], layers).expect("lowers"), 2);
        assert_eq!(i.rect, Rect::new(0, 0, 5, 4));
        assert!(i.rgb.cpu().unwrap().chunks(3).all(|p| p == [1.0, 0.0, 0.0]));
    }
}

/// A white 12 × 8 picture 24 px right of and 12 px below the corner of a
/// ramp `(x + ½) / 48`: at 1/2 it is 6 × 4 at (12, 6), the ramp still under it.
#[test]
fn a_picture_at_a_proxy_scale_keeps_its_place() {
    let ramp = layer(
        json!({"Gradient": {"from": [0.0, 0.0, 0.0], "to": [1.0, 1.0, 1.0],
            "start": [0.0, 0.0], "end": [48.0, 0.0]}}),
        json!({}),
    );
    let mut picture = layer(white(12, 8), json!({}));
    picture["transform"] = moved([24.0, 12.0]);
    for den in [1, 2] {
        let layers = vec![ramp.clone(), picture.clone()];
        let i = proxy(lower([48, 36], layers).expect("lowers"), den);
        assert_eq!(i.rect, Rect::new(0, 0, 48 / den as u32, 36 / den as u32));
        for y in 0..i64::from(i.rect.height) {
            for x in 0..i64::from(i.rect.width) {
                let at = |v: i64| v * den;
                let inside = (24..36).contains(&at(x)) && (12..20).contains(&at(y));
                let v = if inside {
                    1.0
                } else {
                    (x as f32 + 0.5) * den as f32 / 48.0
                };
                close(&px(&i, x, y)[..3], &[v; 3], 1e-4);
            }
        }
    }
}

/// The samples come through untouched at 1/1. At 1/3 the triangle filter,
/// three samples either side, keeps a ramp a ramp where it stays inside.
#[test]
fn a_source_ramp_is_the_same_ramp_at_a_third() {
    let samples: Vec<f32> = (0..48 * 12)
        .flat_map(|i| [((i % 48) as f32 + 0.5) / 48.0; 3])
        .collect();
    let at = |den: i64| {
        let source = json!({"PixelSource": {"key": "ramp", "range": "Full", "alpha": "None",
            "colour": {"WorkingLinear": {"peak_nits": 203.0}}}});
        let mut r = request(graph(&[("in", source, &[])]), None, None);
        r.scale = Rational { num: 1, den };
        r.resources.pixels.insert(
            "ramp".into(),
            Arc::new(CallerPixels {
                width: 48,
                height: 12,
                channels: 3,
                samples: PixelSamples::F32(samples.clone()),
            }),
        );
        image(render(r).expect("renders").outputs.remove(0).1)
    };
    let full = at(1);
    assert_eq!(full.rgb.cpu().expect("cpu"), &samples[..]);
    let third = at(3);
    assert_eq!(third.rect, Rect::new(0, 0, 16, 4));
    for x in 1..15 {
        let v = (x as f32 + 0.5) * 3.0 / 48.0;
        close(&px(&third, x, 2)[..3], &[v; 3], 1e-5);
    }
}

/// A shadow 4 px to the right: the warp of a styled shape reads the shape and
/// what the shadow reaches, not the canvas.
#[test]
fn a_styled_shape_warps_over_what_it_reaches_not_the_canvas() {
    let mut shape = boxed([8.0, 8.0, 24.0, 24.0], RED);
    shape["styles"] = json!([{"DropShadow": {"colour": BLUE, "opacity": 1.0,
        "offset": [4.0, 0.0], "radius": 0.0}}]);
    shape["transform"]["warp"] = json!({"cols": 2, "rows": 2,
        "offsets": [[0.0, 0.0], [8.0, 0.0], [0.0, 0.0], [8.0, 0.0]]});
    let graph = lower([128, 64], vec![shape]).expect("lowers");
    let warp = graph
        .nodes
        .iter()
        .find(|n| matches!(*n.kind, NodeKind::WarpGrid(_)))
        .expect("a warp");
    let from = warp.inputs[0].from;
    let cut = graph
        .nodes
        .iter()
        .find(|n| n.uid == from)
        .expect("its input");
    let NodeKind::Crop(cut) = &*cut.kind else {
        panic!("the warp reads the canvas: {:?}", cut.kind);
    };
    // The shape's box is 7..25, its shadow ends at 28.
    let r = cut.rect;
    assert!(
        r.x <= 8 && (28..64).contains(&r.right()) && (24..48).contains(&r.bottom()),
        "{r:?}"
    );
}

/// A ramp is `(x + ½) / 60` at canvas column `x`, so a proxy's column is
/// `(x + ½) · den / 60`.
#[test]
fn a_crop_at_a_proxy_scale_cuts_the_scaled_rectangle() {
    let ramp = json!({"LinearGradientFill": {"canvas": [60, 36], "start": [0.0, 0.0], "end": [60.0, 0.0],
        "stops": [{"position": 0.0, "colour": [0.0, 0.0, 0.0]},
            {"position": 1.0, "colour": [1.0, 1.0, 1.0]}]}});
    let crop = json!({"Crop": {"rect": {"x": 12, "y": 6, "width": 24, "height": 18}}});
    for (den, rect) in [(2, Rect::new(6, 3, 12, 9)), (3, Rect::new(4, 2, 8, 6))] {
        let g = graph(&[
            ("ramp", ramp.clone(), &[]),
            ("crop", crop.clone(), &[("image", "ramp")]),
        ]);
        let i = proxy(g, den);
        assert_eq!(i.rect, rect, "1/{den}");
        for x in rect.x..rect.right() {
            let v = (x as f32 + 0.5) * den as f32 / 60.0;
            close(&px(&i, x, rect.y)[..3], &[v; 3], 1e-6);
        }
    }
}

fn lit(rect: [i64; 4], v: f32) -> Json {
    let mut s = blank(rect, 1.0);
    s["Solid"]["rgb"] = json!([v, v, v]);
    s
}

#[test]
fn a_placement_moves_by_its_scaled_offset_at_a_proxy_scale() {
    let t = json!({"Transform3": {"translate": [8.0, 4.0, 0.0], "rotate": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}});
    let g = graph(&[
        ("in", lit([0, 0, 12, 8], 1.0), &[]),
        ("t", t, &[]),
        (
            "place",
            json!({"Place": {"resampler": "Nearest"}}),
            &[("image", "in"), ("transform", "t")],
        ),
    ]);
    let i = proxy(g, 2);
    assert_eq!(i.rect, Rect::new(4, 2, 6, 4));
    close(&px(&i, 4, 2), &[1.0; 4], 1e-6);
    close(&px(&i, 9, 5), &[1.0; 4], 1e-6);
}

/// An effect's pixel lengths are the canvas's: at 1/2 it is the half-size
/// picture under half the lengths.
#[test]
fn effect_lengths_scale_with_a_proxy() {
    let one: &[(&str, &str)] = &[("image", "both")];
    let glow = |radius: f64| json!({"Glow": {"radius": radius, "strength": 1.0, "colour": null}});
    let rays = |length: f64| json!({"LightRays": {"direction": [1.0, 0.0], "length": length, "strength": 1.0}});
    let noise = |scale: f64| {
        json!({"FractalNoise": {"seed": 1, "octaves": 2, "scale": scale, "gain": 0.5,
            "animation": "Still"}})
    };
    let shift = |scale: f64| json!({"Displacement": {"scale": scale}});
    for (name, full, halved, ports) in [
        ("glow", glow(4.0), glow(2.0), one),
        ("light rays", rays(6.0), rays(3.0), one),
        ("noise", noise(8.0), noise(4.0), one),
        (
            "displacement",
            shift(6.0),
            shift(3.0),
            &[("image", "both"), ("map", "both")],
        ),
    ] {
        let made = |k: i64, payload: Json| {
            graph(&[
                ("under", lit([0, 0, 8 * k, 8 * k], 0.1), &[]),
                ("over", lit([2 * k, 2 * k, 4 * k, 4 * k], 0.9), &[]),
                (
                    "both",
                    json!({"Composite": {"blend": blend("Normal"), "opacity": 1.0}}),
                    &[("under", "under"), ("over", "over")],
                ),
                ("effect", payload, ports),
            ])
        };
        let small = proxy(made(2, full), 2);
        let want = proxy(made(1, halved), 1);
        assert_eq!(small.rect, want.rect, "{name}");
        let rgb = |i: &ImageValue| i.rgb.cpu().expect("cpu").to_vec();
        close(&rgb(&small), &rgb(&want), 1e-6);
    }
}

/// At 125 px "A" on a level path at y = 120 is the square 12.5..112.5 ×
/// 20..120, so the box a warp and a push span is 11..114 × 19..121. Its left
/// edge ramps in coverage from 0 at 11.5 to 1 at 13.5: an output pixel shows
/// the ramp at the source point the stated formula sends it to. (Over the
/// canvas, not the letters, each row below would read otherwise.)
#[test]
fn a_warp_and_a_push_on_text_span_its_letters() {
    let text = json!({"TextOnPath": {"text": "A", "size_px": 125.0, "colour": RED,
        "font": {"Resource": {"key": "made", "fallback_fonts": []}}, "start_offset": 0.0,
        "path": path_of(vec![json!({"closed": false, "op": "Combine",
            "knots": [corner(0.0, 120.0), corner(128.0, 120.0)]})], "NonZero")}});
    let mut warped = moved([0.0, 0.0]);
    warped["warp"] = json!({"cols": 2, "rows": 2,
        "offsets": [[0.0, 0.0], [51.5, 0.0], [0.0, 0.0], [51.5, 0.0]]});
    let dabs = json!([{"dabs": [{"x": 0.0, "y": 0.5, "radius": 0.5, "push": [20.0, 0.0]}]}]);
    // The grid's offset runs 0..51.5 across the box's 103 px.
    let warp: fn(f64) -> f64 = |p| p - 51.5 * ((p - 11.0) / 103.0).clamp(0.0, 1.0);
    // The dab: at the box's left middle (11, 70), radius half its 102 px side.
    let push: fn(f64) -> f64 = |p| {
        let u = (1.0 - (p - 11.0).hypot(0.5) / 51.0).clamp(0.0, 1.0);
        p - 20.0 * u * u * (3.0 - 2.0 * u)
    };
    for (name, fields, source, xs) in [
        ("warp", json!({"transform": warped}), warp, [13, 14, 17, 40]),
        ("push", json!({"liquify": dabs}), push, [26, 27, 28, 40]),
    ] {
        let i = drawn([128, 128], vec![layer(text.clone(), fields)]);
        for x in xs {
            let want = ((source(f64::from(x) + 0.5) - 11.5) / 2.0).clamp(0.0, 1.0) as f32;
            let got = px(&i, i64::from(x), 70)[3];
            assert!((got - want).abs() < 1e-4, "{name} x {x}: {got} != {want}");
        }
    }
}
