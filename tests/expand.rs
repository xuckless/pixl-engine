//! Canvas expansion on the graph: what was there renders as it did, moved by
//! the margins, and the margin mask selects exactly the new area.

#[path = "common/font.rs"]
mod font;

use std::collections::HashMap;
use std::sync::Arc;

use pixl_engine::graph::lower::LowerBuilder;
use pixl_engine::graph::lower::document::{graph_from_document, margin_mask_nodes};
use pixl_engine::graph::nodes::document::linear_gradient_fill::LinearGradientFill;
use pixl_engine::graph::nodes::document::paint_fill::PaintFill;
use pixl_engine::graph::nodes::document::tile_image::TileImage;
use pixl_engine::graph::nodes::planes::mask_rect::MaskRect;
use pixl_engine::graph::nodes::subgraph::Subgraph;
use pixl_engine::graph::{
    Graph, NodeKind, Placement, RenderRequest, RenderSpan, Resources, Uid, Value, apply_edits,
    render,
};
use pixl_engine::{
    FontData, FontFormat, GradientStopPaint, Margins, PixlError, Rational, Resampler, Threads,
    Time, VectorPaint, expand_canvas_edits,
};
use serde_json::{Value as Json, json};

const OLD: [u32; 2] = [32, 16];
const MARGINS: Margins = Margins {
    left: 16,
    top: 8,
    right: 16,
    bottom: 8,
};

fn stops() -> Vec<GradientStopPaint> {
    vec![
        GradientStopPaint {
            position: 0.0,
            colour: [0.0, 0.25, 1.0],
        },
        GradientStopPaint {
            position: 1.0,
            colour: [1.0, 0.5, 0.0],
        },
    ]
}

fn gradient(canvas: [u32; 2]) -> NodeKind {
    NodeKind::LinearGradientFill(LinearGradientFill {
        canvas,
        stops: stops(),
        start: [0.0, 0.0],
        end: [canvas[0] as f32, canvas[1] as f32],
    })
}

fn value(graph: &Graph) -> Value {
    let report = render(RenderRequest {
        graph: graph.clone().into(),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files: HashMap::new(),
            model_sessions: Vec::new(),
            fonts: [(
                "made".to_string(),
                Arc::new(
                    FontData::parse(font::colour_font(), FontFormat::OpenType, 0)
                        .expect("the made font"),
                ),
            )]
            .into(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })
    .unwrap_or_else(|e| panic!("{e:?}"));
    report.outputs.into_iter().next().expect("one output").1
}

/// Colour and alpha of each pixel of `window`, in a picture `width` wide.
fn pixels(graph: &Graph, window: [u32; 4]) -> Vec<f32> {
    let Value::Image(img) = value(graph) else {
        panic!("not an image")
    };
    let rgb = img.rgb.cpu().unwrap();
    let alpha = img.alpha.as_ref().map(|a| a.cpu().unwrap());
    let [x0, y0, w, h] = window;
    let mut out = Vec::new();
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            let k = (y * img.rect.width + x) as usize;
            out.extend_from_slice(&rgb[k * 3..k * 3 + 3]);
            out.push(alpha.map_or(1.0, |a| a[k]));
        }
    }
    out
}

/// `graph`'s picture, expanded, holds the old one at (left, top); the
/// inverse edits give the graph back.
fn holds_the_old_picture(name: &str, graph: Graph) {
    let edits = expand_canvas_edits(&graph, OLD, MARGINS).unwrap();
    let (after, inverse) = apply_edits(&graph, &edits).unwrap();
    let was = pixels(&graph, [0, 0, OLD[0], OLD[1]]);
    let is = pixels(&after, [MARGINS.left, MARGINS.top, OLD[0], OLD[1]]);
    for (i, (a, b)) in was.iter().zip(&is).enumerate() {
        assert!((a - b).abs() < 1e-6, "{name}: sample {i}: {a} became {b}");
    }
    assert_eq!(apply_edits(&after, &inverse).unwrap().0, graph, "{name}");
}

#[test]
fn a_painted_coverage_keeps_its_paint_and_shape() {
    let mut b = LowerBuilder::new(Uid(1));
    let frame = b.add("frame", gradient(OLD), &[], Vec::new());
    let coverage = b.add(
        "coverage",
        NodeKind::MaskRect(MaskRect {
            x0: 0.25,
            y0: 0.25,
            x1: 0.75,
            y1: 0.75,
        }),
        &[("frame", frame)],
        Vec::new(),
    );
    let fill = b.add(
        "fill",
        NodeKind::PaintFill(PaintFill {
            canvas: OLD,
            paint: VectorPaint::LinearGradient {
                stops: stops(),
                start: [0.0, 0.0],
                end: [32.0, 16.0],
            },
        }),
        &[("coverage", coverage)],
        Vec::new(),
    );
    holds_the_old_picture("painted coverage", b.finish(&[("out", fill)]));
}

#[test]
fn a_tiling_moves_its_lattice_and_leaves_its_cell() {
    let mut cell = LowerBuilder::new(Uid(2));
    let drawn = cell.add("cell", gradient([8, 8]), &[], Vec::new());
    let mut b = LowerBuilder::new(Uid(1));
    let cell = b.add(
        "cell",
        NodeKind::Subgraph(Subgraph {
            graph: Box::new(cell.finish(&[("picture", drawn)])),
            output: "picture".into(),
        }),
        &[],
        Vec::new(),
    );
    let tiled = b.add(
        "tiled",
        NodeKind::TileImage(TileImage {
            canvas: OLD,
            origin: [0.0, 0.0],
            steps: [[8.0, 0.0], [0.0, 8.0]],
            resampler: Resampler::Nearest,
        }),
        &[("image", cell)],
        Vec::new(),
    );
    holds_the_old_picture("tiling", b.finish(&[("out", tiled)]));
}

#[test]
fn the_margin_mask_is_the_new_area() {
    let new = [64, 32];
    let mut b = LowerBuilder::new(Uid(1));
    let frame = b.add("frame", gradient(new), &[], Vec::new());
    let mask = margin_mask_nodes((OLD[0], OLD[1]), MARGINS, Uid(3), frame, &mut b).unwrap();
    let Value::Plane(plane) = value(&b.finish(&[("out", mask)])) else {
        panic!("not a plane")
    };
    for y in 0..new[1] {
        for x in 0..new[0] {
            let inside = (16..48).contains(&x) && (8..24).contains(&y);
            let want = if inside { 0.0 } else { 1.0 };
            let got = plane.data[(y * new[0] + x) as usize];
            assert!((got - want).abs() < 1e-6, "{x},{y}: {got}");
        }
    }
}

fn png(colour: png::ColorType, w: u32, h: u32, samples: &[u8]) -> Json {
    let mut bytes = Vec::new();
    let mut e = png::Encoder::new(&mut bytes, w, h);
    e.set_color(colour);
    e.set_depth(png::BitDepth::Eight);
    let mut writer = e.write_header().expect("a PNG header");
    writer.write_image_data(samples).expect("samples");
    writer.finish().expect("end");
    json!({ "PngBytes": bytes })
}

fn layer(kind: Json, fields: Json) -> Json {
    let mut l = json!({"name": "l", "enabled": true, "opacity": 1.0,
        "blend": {"mode": "Normal", "space": "LinearWorking"}, "mask": null,
        "transform": {"offset": [0.0, 0.0], "scale": [1.0, 1.0], "rotation_degrees": 0.0,
            "anchor": [0.0, 0.0], "warp": null},
        "kind": kind, "styles": [], "liquify": []});
    for (k, v) in fields.as_object().expect("fields") {
        l[k] = v.clone();
    }
    l
}

fn solid(c: [f32; 3], fields: Json) -> Json {
    layer(json!({"Solid": {"colour": c}}), fields)
}

fn masked(shape: Json) -> Json {
    json!({"mask": {"edge": null, "invert": false, "space": null, "components": [{"mode": "Add",
        "opacity": 1.0, "invert": false, "refine": null, "smooth": 0.0, "contrast": 0.0,
        "shift": 0.0, "feather": {"radius": 0.0, "edge": "Zero"}, "shape": shape}]}})
}

/// A polygon over x 0.25..0.5 and y 0.25..0.75 of the canvas.
fn polygon() -> Json {
    let p = |x: f32, y: f32| json!({"x": x, "y": y});
    masked(
        json!({"Polygon": {"fill_rule": "NonZero", "contours": [{"points":
        [p(0.25, 0.25), p(0.5, 0.25), p(0.5, 0.75), p(0.25, 0.75)]}]}}),
    )
}

fn rect_vector() -> Json {
    let corner = |x: f32, y: f32| json!({"anchor": [x, y], "in_ctrl": [x, y], "out_ctrl": [x, y]});
    layer(
        json!({"Vector": {"path": {"subpaths": [{"closed": true, "op": "Combine", "knots":
                [corner(4.0, 4.0), corner(8.0, 4.0), corner(8.0, 8.0), corner(4.0, 8.0)]}],
            "fill_rule": "NonZero", "inverted": false},
            "fill": {"Solid": [0.0, 1.0, 0.0]}, "stroke": null}}),
        json!({}),
    )
}

/// The document of `layers` on the old canvas, its output named "out".
fn lowered(layers: Vec<Json>) -> Graph {
    let d = json!({"width": OLD[0], "height": OLD[1], "layers": layers});
    let d = serde_json::from_value(d).expect("a document");
    let mut graph = graph_from_document(&d, Uid(0), None).expect("lowers");
    graph.outputs[0].name = "out".into();
    graph
}

/// Every positioned thing a document lowers to moves with the margins exactly
/// once, and what each leaves in the new corner is what it covers there.
#[test]
fn every_document_layer_moves_once() {
    let picture = || {
        let samples: Vec<u8> = (0..4 * 3)
            .flat_map(|i| [20 * i, 255 - 20 * i, 90])
            .collect();
        layer(
            json!({"Image": {"source": png(png::ColorType::Rgb, 4, 3, &samples),
                "resampler": "Bilinear"}}),
            json!({}),
        )
    };
    let mut placed = picture();
    placed["transform"]["offset"] = json!([3.0, 2.0]);
    let left: Vec<u8> = (0..OLD[0] * OLD[1])
        .map(|i| if i % OLD[0] < OLD[0] / 2 { 255 } else { 0 })
        .collect();
    let raster = masked(json!({"Raster": {
        "source": png(png::ColorType::Grayscale, OLD[0], OLD[1], &left),
        "resampler": "Nearest"}}));
    let text = json!({"Text": {"text": "A", "at": [2.0, 2.0], "size_px": 10.0,
        "colour": [1.0, 0.0, 0.0], "font": {"Resource": {"key": "made", "fallback_fonts": []}},
        "frames": []}});
    let adjust = |mask: Json, op: Json| {
        json!({"Adjustment": {"layer": {"name": "g", "enabled": true, "mask": mask,
            "opacity": 1.0, "blend": {"mode": "Normal", "space": "LinearWorking"},
            "stages": [{"space": "LinearWorking", "ops": [op]}]}}})
    };
    let fill = json!({"Fill": {"colour": {"r": 0.0, "g": 1.0, "b": 0.0}, "space": "LinearSrgb"}});
    let inside = polygon()["mask"].take();
    let masked_group = json!({"Masked": {"mask": inside, "opacity": 1.0, "ops": [fill]}});
    let grade = adjust(Json::Null, fill.clone());
    let group = json!({"Group": {"isolation": "PassThrough", "children": [rect_vector()]}});
    let red = || solid([1.0, 0.0, 0.0], json!({}));
    let blue = |mask: Json| solid([0.0, 0.0, 1.0], mask);
    const CLEAR: [f32; 4] = [0.0; 4];
    const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    for (name, layers, corner) in [
        ("an image", vec![picture()], CLEAR),
        ("a placed image", vec![placed], CLEAR),
        ("a vector", vec![rect_vector()], CLEAR),
        ("a pass-through group", vec![layer(group, json!({}))], CLEAR),
        ("a text", vec![layer(text, json!({}))], CLEAR),
        ("a solid", vec![red()], RED),
        ("a polygon mask", vec![red(), blue(polygon())], RED),
        ("a raster mask", vec![red(), blue(raster)], RED),
        (
            "an adjustment's layer mask",
            vec![red(), layer(grade, polygon())],
            RED,
        ),
        (
            "a mask inside an adjustment",
            vec![red(), layer(adjust(inside, fill), json!({}))],
            RED,
        ),
        (
            "a masked group inside an adjustment",
            vec![red(), layer(adjust(Json::Null, masked_group), json!({}))],
            RED,
        ),
    ] {
        let graph = lowered(layers);
        let edits = expand_canvas_edits(&graph, OLD, MARGINS).unwrap();
        let (after, _) = apply_edits(&graph, &edits).unwrap();
        let got = pixels(&after, [0, 0, 1, 1]);
        // A clear corner states no colour.
        assert!(
            got[3] == corner[3] && (corner == CLEAR || got == corner),
            "{name}: {got:?}"
        );
        holds_the_old_picture(name, graph);
    }
}

#[test]
fn refusals_name_their_fields() {
    let mut b = LowerBuilder::new(Uid(1));
    let frame = b.add("frame", gradient(OLD), &[], Vec::new());
    let depth: NodeKind = serde_json::from_value(json!({"MaskDepthRange": {"depth": {
        "depth": {"Raster": png(png::ColorType::Grayscale, 2, 2, &[128; 4])},
        "quantity": "Depth", "near": 0.2, "far": 0.8, "softness": 0.1,
        "resampler": "Nearest"}}}))
    .unwrap();
    let mask = b.add("depth", depth, &[("frame", frame)], Vec::new());
    let deep = b.finish(&[("out", mask)]);
    let zero = Margins {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    let flat = lowered(vec![solid([0.0; 3], json!({}))]);
    for (graph, old, margins, field) in [
        (&flat, OLD, zero, "margins"),
        (&flat, [0, 16], MARGINS, "old_canvas"),
        (&deep, OLD, MARGINS, "MaskDepthRange"),
    ] {
        match expand_canvas_edits(graph, old, margins) {
            Err(PixlError::InvalidRequest { field: f, .. }) => {
                assert!(f.ends_with(field), "{field}: {f}")
            }
            other => panic!("{field}: {other:?}"),
        }
    }
}
