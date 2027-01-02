//! Held measurements: what Dehaze and Denoise measured on a render of the
//! whole frame, carried by a later request. In the graph era a held value is
//! a caller-owned `RenderCache::pin` on the measuring node's UID: the node
//! is not evaluated and its pinned value stands in for its output; a re-pin
//! changes its key so everything downstream recomputes.
//!
//! - A pinned render is the render that made it, bit for bit, at any thread
//!   count.
//! - A pin holds through a change upstream of it.
//! - A pin of the wrong type is refused; a re-pin invalidates downstream
//!   cached outputs.
//! - With a pin, a region render is the full render, cut.

use pixl_engine::graph::cache::RenderCache;
use pixl_engine::graph::lower::convert::{LoweredConvert, graph_from_convert_request};
use pixl_engine::graph::render::{
    Placement as GraphPlacement, RenderReport, RenderRequest, RenderSpan, Resources, render,
};
use pixl_engine::graph::{NodeKind, Output, Rect, Uid, Value};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

/// The 640 × 640 photo, graded, out as F32 linear PixlRGB (the egress
/// rounds nothing there).
fn request(name: &str, grade: Grade) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(fixture(name)),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::LinearPixlRgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        raw: None,
        upscaler: None,
        grade: Some(grade),
        dither: Dither::None,
        hdr: None,
        threads: 4,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance: None,
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: None,
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

const SOFA: &str = "noisy_red.png";

fn stage(ops: Vec<GradeOp>) -> GradeStage {
    GradeStage {
        space: GradeSpace::LinearWorking,
        ops,
    }
}

fn grade(stages: Vec<GradeStage>) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages,
        }],
    }
}

fn dehaze(amount: f32, radius: f32) -> GradeOp {
    GradeOp::Dehaze(Dehaze {
        amount,
        radius,
        smoothing: None,
    })
}

fn denoise(luminance: f32, colour: f32, reach: f32) -> GradeOp {
    GradeOp::Denoise(Denoise {
        luminance,
        luminance_detail: 0.5,
        colour,
        colour_detail: 0.5,
        reach,
    })
}

fn exposure(stops: f32) -> GradeOp {
    GradeOp::Primary(Primary {
        exposure: stops,
        ..Primary::IDENTITY
    })
}

fn measures(ops: &[GradeOp]) -> bool {
    ops.iter().any(|op| match op {
        GradeOp::Dehaze(_) | GradeOp::Denoise(_) => true,
        GradeOp::Masked { ops, .. } => measures(ops),
        _ => false,
    })
}

struct Setup {
    lowered: LoweredConvert,
    /// The measuring `GradeOps` nodes, as `(uid, graph output name)`.
    measuring: Vec<(Uid, String)>,
    /// The pre-sink raster image output, for region cuts.
    image: String,
}

fn setup(name: &str, g: Grade) -> Setup {
    let req = request(name, g);
    let info = probe(req.source.clone()).unwrap();
    let mut lowered = graph_from_convert_request(&req, &info, Uid::derive(Uid(0), "held")).unwrap();
    let measuring: Vec<(Uid, String)> = lowered
        .graph
        .nodes
        .iter()
        .filter_map(|n| match &*n.kind {
            NodeKind::GradeOps(g) if measures(&g.ops) => {
                let out = format!("node:{}", n.uid);
                Some((n.uid, out))
            }
            _ => None,
        })
        .collect();
    for (uid, out) in &measuring {
        lowered.graph.outputs.push(Output {
            name: out.clone(),
            from: *uid,
        });
    }
    let sink_image = lowered
        .graph
        .nodes
        .iter()
        .find(|n| n.kind.name() == "EncodeFile")
        .and_then(|n| n.inputs.iter().find(|i| i.port == "image"))
        .map(|i| i.from)
        .expect("a sink image");
    lowered.graph.outputs.push(Output {
        name: "image".into(),
        from: sink_image,
    });
    Setup {
        lowered,
        measuring,
        image: "image".into(),
    }
}

fn resources(l: &LoweredConvert) -> Resources {
    Resources {
        stills: l.stills.clone(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files: l.files.clone(),
        model_sessions: Vec::new(),
        fonts: HashMap::new(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    }
}

fn render_setup(
    s: &Setup,
    outputs: Vec<String>,
    threads: u32,
    roi: Option<Rect>,
    cache: Option<Arc<RenderCache>>,
) -> Result<RenderReport, PixlError> {
    render(RenderRequest {
        graph: s.lowered.graph.clone().into(),
        outputs,
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: GraphPlacement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache,
        resources: resources(&s.lowered),
    })
}

fn file_bytes(report: &RenderReport) -> Vec<u8> {
    match report
        .outputs
        .iter()
        .find(|(n, _)| n == "file")
        .map(|(_, v)| v)
    {
        Some(Value::Encoded(b)) => b.as_ref().clone(),
        other => panic!("no encoded file: {other:?}"),
    }
}

fn pins_from(s: &Setup, report: &RenderReport) -> Vec<(Uid, Value)> {
    s.measuring
        .iter()
        .map(|(uid, name)| {
            let v = report
                .outputs
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v.clone())
                .expect("the measuring node's output");
            (*uid, v)
        })
        .collect()
}

fn render_cut(
    s: &Setup,
    cache: Option<Arc<RenderCache>>,
    roi: Option<Rect>,
) -> (Vec<f32>, RenderReport) {
    let mut outputs = vec![s.image.clone()];
    outputs.extend(s.measuring.iter().map(|(_, n)| n.clone()));
    let report = render_setup(s, outputs, 4, roi, cache).unwrap();
    let img = match report
        .outputs
        .iter()
        .find(|(n, _)| n == &s.image)
        .map(|(_, v)| v)
    {
        Some(Value::Image(img)) => img,
        other => panic!("no image: {other:?}"),
    };
    (img.rgb.cpu().unwrap().to_vec(), report)
}

#[test]
fn a_pinned_render_is_the_render_that_made_it() {
    for (name, g) in [
        ("dehaze", grade(vec![stage(vec![dehaze(0.4, 0.02)])])),
        ("adding haze", grade(vec![stage(vec![dehaze(-0.4, 0.02)])])),
        ("denoise", grade(vec![stage(vec![denoise(0.6, 0.5, 0.1)])])),
        (
            "both, with an op before",
            grade(vec![
                stage(vec![exposure(0.3), denoise(0.6, 0.0, 0.1)]),
                stage(vec![dehaze(0.3, 0.03)]),
            ]),
        ),
    ] {
        let s = setup(SOFA, g.clone());
        let mut outputs = vec!["file".into()];
        outputs.extend(s.measuring.iter().map(|(_, n)| n.clone()));
        let report = render_setup(&s, outputs.clone(), 4, None, None).unwrap();
        let made = file_bytes(&report);
        let pins = pins_from(&s, &report);
        assert!(!pins.is_empty(), "{name}");
        let cache = RenderCache::new(usize::MAX);
        for (uid, value) in pins {
            cache.pin(uid, value);
        }
        for threads in [1, 8] {
            let again =
                render_setup(&s, outputs.clone(), threads, None, Some(cache.clone())).unwrap();
            assert!(
                file_bytes(&again) == made,
                "{name} at {threads} thread(s): the pinned render differs"
            );
            for (uid, _) in &s.measuring {
                let n = again.nodes.iter().find(|n| n.uid == *uid).unwrap();
                assert!(n.cache_hit, "{name}: the pinned node was re-evaluated");
            }
        }
    }
}

#[test]
fn a_pinned_measurement_holds_through_a_change_before_it() {
    let at = |stops| {
        grade(vec![
            stage(vec![exposure(stops)]),
            stage(vec![dehaze(0.4, 0.02)]),
        ])
    };
    let before = setup(SOFA, at(0.0));
    let mut outputs = vec!["file".into()];
    outputs.extend(before.measuring.iter().map(|(_, n)| n.clone()));
    let report = render_setup(&before, outputs.clone(), 4, None, None).unwrap();
    let original = file_bytes(&report);
    let pins = pins_from(&before, &report);
    assert!(!pins.is_empty());
    let cache = RenderCache::new(usize::MAX);
    for (uid, value) in pins {
        cache.pin(uid, value);
    }

    // A stop brighter: measured fresh the picture moves; pinned it keeps
    // the earlier render's measuring node output.
    let after = setup(SOFA, at(1.0));
    let fresh = render_setup(&after, outputs.clone(), 4, None, None).unwrap();
    let kept = render_setup(&after, outputs, 4, None, Some(cache)).unwrap();
    assert!(
        file_bytes(&fresh) != file_bytes(&kept),
        "the pin is the earlier render's"
    );
    assert!(
        file_bytes(&kept) == original,
        "the pinned output stands in for the node's output"
    );
}

#[test]
fn a_pin_of_the_wrong_type_is_refused_and_a_repin_changes_the_downstream_key() {
    let s = setup(SOFA, grade(vec![stage(vec![dehaze(0.4, 0.02)])]));
    let mut outputs = vec!["file".into()];
    outputs.extend(s.measuring.iter().map(|(_, n)| n.clone()));
    let report = render_setup(&s, outputs.clone(), 4, None, None).unwrap();
    let (uid, value) = pins_from(&s, &report).into_iter().next().unwrap();

    let cache = RenderCache::new(usize::MAX);
    cache.pin(uid, Value::Scalar(1.0));
    match render_setup(&s, outputs.clone(), 4, None, Some(cache.clone())).unwrap_err() {
        PixlError::Invariant { stage, detail } => {
            assert_eq!(stage, format!("nodes[{uid}]"));
            assert!(detail.contains("a pin of the wrong type"), "{detail}");
        }
        other => panic!("a wrong-typed pin was not refused by its node: {other:?}"),
    }
    cache.clear();

    cache.pin(uid, value.clone());
    let first = render_setup(&s, outputs.clone(), 4, None, Some(cache.clone())).unwrap();
    let first_bytes = file_bytes(&first);
    let sink = first
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .unwrap()
        .uid;
    assert!(
        !first
            .nodes
            .iter()
            .find(|n| n.uid == sink)
            .unwrap()
            .cache_hit
    );
    let second = render_setup(&s, outputs.clone(), 4, None, Some(cache.clone())).unwrap();
    assert!(
        second
            .nodes
            .iter()
            .find(|n| n.uid == sink)
            .unwrap()
            .cache_hit
    );

    // Re-pinning the same value gives it a new serial key: everything
    // downstream recomputes.
    cache.pin(uid, value);
    let third = render_setup(&s, outputs, 4, None, Some(cache)).unwrap();
    assert!(file_bytes(&third) == first_bytes);
    assert!(
        !third
            .nodes
            .iter()
            .find(|n| n.uid == sink)
            .unwrap()
            .cache_hit,
        "a re-pin changes the key downstream"
    );
}

#[test]
fn with_a_pin_a_region_is_the_full_render_cut() {
    for (name, g) in [
        (
            "dehaze",
            grade(vec![
                stage(vec![dehaze(0.4, 0.02)]),
                stage(vec![exposure(0.2)]),
            ]),
        ),
        (
            "denoise",
            grade(vec![
                stage(vec![denoise(0.6, 0.5, 0.08)]),
                stage(vec![exposure(0.2)]),
            ]),
        ),
    ] {
        let s = setup(SOFA, g);
        let (full, report) = render_cut(&s, None, None);
        let pins = pins_from(&s, &report);
        assert!(!pins.is_empty(), "{name}");
        let cache = RenderCache::new(usize::MAX);
        for (uid, value) in pins {
            cache.pin(uid, value);
        }
        let (x, y, w, h) = (150i64, 210i64, 200u32, 140u32);
        let roi = Rect::new(x, y, w, h);
        let (cut, report) = render_cut(&s, Some(cache), Some(roi));
        for (uid, _) in &s.measuring {
            assert!(
                report
                    .nodes
                    .iter()
                    .find(|n| n.uid == *uid)
                    .unwrap()
                    .cache_hit,
                "{name}: the pin was evaluated"
            );
        }
        let mut want = Vec::with_capacity(w as usize * h as usize * 3);
        for yy in 0..h as i64 {
            let row = (y + yy) as usize * 640;
            for xx in 0..w as i64 {
                let at = (row + (x + xx) as usize) * 3;
                want.extend_from_slice(&full[at..at + 3]);
            }
        }
        let apart = cut
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            apart, 0,
            "{name}: {apart} samples apart from the full render, cut"
        );
    }
}

/// A pin is the caller's cache object, never part of a request.
#[test]
fn held_is_never_serialised() {
    let req = request(SOFA, grade(vec![stage(vec![dehaze(0.4, 0.02)])]));
    let json = serde_json::to_string(&req).expect("serialised");
    assert!(!json.contains("\"held\""), "{json}");
    let back: ConvertRequest = serde_json::from_str(&json).expect("read back");
    assert_eq!(back, req);
}
