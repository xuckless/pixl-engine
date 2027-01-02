//! `ModelSession`: a model the caller loads once and hands to each request.
//!
//! Every model kind runs on a session exactly as it runs on a fresh load —
//! the same bytes — and its report says it loaded nothing and how long it
//! waited. A session is used only where a model's `ModelRef` equals its own,
//! and one session serves calls one at a time.
//!
//! Needs the `enhance` feature and `sh tests/models/fetch.sh`; a missing
//! asset fails the test, it never skips.

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::{onnx, onnx_mut};

use pixl_engine::graph::Placement;
use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::framing::Framing as FramingNode;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;

use std::path::PathBuf;
use std::sync::Arc;

#[path = "common/convert.rs"]
mod harness;
use harness::{ConvertReport, EnhanceStepReport, ModelStepReport, convert, encode_pixels};

fn bare(mut e: PixlError, plan_stage: &str) -> PixlError {
    match &mut e {
        PixlError::InvalidRequest { field, .. } => {
            if let Some(rest) = field.strip_prefix("nodes[")
                && let Some(end) = rest.find("].")
            {
                *field = rest[end + 2..].to_string();
            }
        }
        PixlError::Cancelled { stage } if stage.starts_with("nodes[") => {
            *stage = plan_stage.into();
        }
        _ => {}
    }
    e
}

fn resources(
    files: HashMap<String, Arc<Vec<u8>>>,
    sessions: Vec<Arc<ModelSession>>,
    plugins: HashMap<String, Arc<dyn PluginOp>>,
) -> Resources {
    Resources {
        stills: HashMap::new(),
        plugins,
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files,
        model_sessions: sessions,
        fonts: HashMap::new(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    }
}

fn add_node(nodes: &mut Vec<Node>, path: &str, kind: NodeKind, inputs: &[(&str, Uid)]) -> Uid {
    let uid = Uid::derive(Uid(92), path);
    nodes.push(Node {
        uid,
        name: path.into(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: inputs
            .iter()
            .map(|(port, from)| Input {
                port: (*port).into(),
                from: *from,
            })
            .collect(),
    });
    uid
}

#[allow(clippy::too_many_arguments)]
fn source_chain(
    nodes: &mut Vec<Node>,
    files: &mut HashMap<String, Arc<Vec<u8>>>,
    source: Source,
    input: InputFormat,
    raw: Option<&RawMode>,
    gain_map: Option<&GainMapMode>,
    orientation: Orientation,
    lens: Option<&LensCorrection>,
    cancel: Option<&Arc<CancelToken>>,
    what: &str,
) -> Result<Uid, PixlError> {
    if cancel.is_some_and(|t| t.is_cancelled()) {
        return Err(PixlError::Cancelled {
            stage: "decode".into(),
        });
    }
    let probe_source = source.clone();
    let file = match source {
        Source::Path(p) => FileSource::Path(p),
        Source::Bytes(b) => {
            files.insert("src".into(), Arc::new(b));
            FileSource::Key("src".into())
        }
    };
    let mut info = None;
    let mut cur = match (raw, input) {
        (Some(RawMode::EmbeddedPreview), InputFormat::Raw) => add_node(
            nodes,
            "source",
            NodeKind::RawEmbeddedPreview(RawEmbeddedPreview {
                source: file,
                colour: SourceColour::Embedded,
                scale: DecodeScale::Full,
            }),
            &[],
        ),
        (Some(_), InputFormat::Raw) => {
            return Err(PixlError::InvalidRequest {
                field: "raw".into(),
                detail: format!(
                    "{what} reads display-referred pixels — develop with RawMode::Develop or RawMode::EmbeddedPreview"
                ),
            });
        }
        (Some(_), _) => {
            return Err(PixlError::InvalidRequest {
                field: "raw".into(),
                detail: format!("a raw mode only applies to a RAW source, but input is {input:?}"),
            });
        }
        (None, InputFormat::Raw) => {
            return Err(PixlError::InvalidRequest {
                field: "raw".into(),
                detail: "a RAW source cannot be analysed without a raw mode".into(),
            });
        }
        (None, input) => {
            let p = probe(probe_source)?;
            if p.transfer != SignalTransfer::Sdr {
                return Err(PixlError::Unsupported {
                    operation: format!("{what} of an hdr source"),
                    detail: "the source is HDR; this analysis reads display-referred pixels — tone map it to SDR first".into(),
                });
            }
            let colour = if p.has_icc || p.has_cicp {
                SourceColour::Embedded
            } else {
                SourceColour::Stated {
                    space: ColourSpaceRef::Srgb,
                }
            };
            let gain_map = gain_map.map(|m| match m {
                GainMapMode::Base => SourceGainMap::Base,
                GainMapMode::Apply { headroom_stops, .. } => SourceGainMap::Apply {
                    headroom_stops: *headroom_stops,
                },
            });
            info = Some(p);
            add_node(
                nodes,
                "source",
                NodeKind::DecodeFile(DecodeFile {
                    source: file,
                    input,
                    colour,
                    gain_map,
                    scale: DecodeScale::Full,
                }),
                &[],
            )
        }
    };
    if orientation != Orientation::Normal {
        cur = add_node(
            nodes,
            "framing",
            NodeKind::Framing(FramingNode {
                exif_orientation_reset: false,
                framing: Framing {
                    orientation,
                    rotate_degrees: 0.0,
                    rotate_resampler: Resampler::Lanczos3,
                    crop: None,
                    transform: None,
                    outside: None,
                },
            }),
            &[("image", cur)],
        );
    }
    if let Some(lens) = lens {
        let channels = match &info {
            Some(i) if matches!(i.channels, 1 | 2) => 1,
            _ => 3,
        };
        cur = add_node(
            nodes,
            "lens",
            NodeKind::LensCorrection(LensNode {
                lens: lens.clone(),
                channels,
            }),
            &[("image", cur)],
        );
    }
    Ok(cur)
}

#[derive(Clone)]
struct SegmentRequest {
    source: Source,
    input: InputFormat,
    raw: Option<RawMode>,
    gain_map: Option<GainMapMode>,
    orientation: Orientation,
    lens: Option<LensCorrection>,
    region: Option<Region>,
    segmenter: Segmenter,
    upsample: PlaneUpsample,
    refine: Option<Refine>,
    png: PlanePng,
    threads: u32,
    limits: Option<Limits>,
    sessions: Vec<Arc<ModelSession>>,
    bounds_at: Option<f32>,
    plane_longest: Option<u32>,
    cancel: Option<Arc<CancelToken>>,
}

fn segment(r: SegmentRequest) -> Result<SegmentReport, PixlError> {
    let SegmentRequest {
        source,
        input,
        raw,
        gain_map,
        orientation,
        lens,
        region,
        segmenter,
        upsample,
        refine,
        png,
        threads,
        limits,
        sessions,
        bounds_at,
        plane_longest,
        cancel,
    } = r;
    let mut nodes = Vec::new();
    let mut files = HashMap::new();
    let image = source_chain(
        &mut nodes,
        &mut files,
        source,
        input,
        raw.as_ref(),
        gain_map.as_ref(),
        orientation,
        lens.as_ref(),
        cancel.as_ref(),
        "segment",
    )?;
    let analysis = add_node(
        &mut nodes,
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysis {
            analysis: ImageAnalysisKind::Segment(SegmentFrame {
                region,
                segmenter,
                upsample,
                refine,
                bounds_at,
                png,
                plane_longest,
            }),
        }),
        &[("image", image)],
    );
    let graph = Graph {
        nodes,
        outputs: vec![Output {
            name: "analysis".into(),
            from: analysis,
        }],
    };
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["analysis".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits,
        cancel,
        cache: None,
        resources: resources(files, sessions, HashMap::new()),
    })
    .map_err(|e| bare(e, "decode"))?;
    match &report.outputs[0].1 {
        Value::Measurement(m) => {
            m.downcast_ref::<SegmentReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "not SegmentReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("not a measurement: {other:?}"),
        }),
    }
}

fn asset(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/models")
        .join(name);
    assert!(
        path.exists(),
        "missing {}: run tests/models/fetch.sh to download the models and ONNX Runtime",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn synthetic(name: &str) -> String {
    asset(&format!("synthetic/{name}.onnx"))
}

fn runtime_library() -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/models/onnxruntime/lib");
    for name in [
        "libonnxruntime.dylib",
        "libonnxruntime.so",
        "onnxruntime.dll",
    ] {
        let candidate = dir.join(name);
        if candidate.exists() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    panic!(
        "no ONNX Runtime library under {}: run tests/models/fetch.sh",
        dir.display()
    );
}

fn model(path: String) -> ModelRef {
    ModelRef::Onnx(OnnxModel {
        model_path: path,
        runtime_library: runtime_library(),
        provider: ExecutionProvider::Cpu,
        session: SessionSpec {
            threads: 2,
            optimisation: GraphOptimisation::All,
            deterministic: true,
            intra_op_spinning: false,
            cpu_arena: true,
            dimensions: Vec::new(),
        },
    })
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

/// A `w × h` 8-bit RGB PNG with a pattern in every channel.
fn picture(w: u32, h: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[
                ((x * 7 + y * 3) % 256) as u8,
                ((x * 2 + y * 11) % 256) as u8,
                (40 + (x + y) % 160) as u8,
            ]);
        }
    }
    let img = Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    encode_pixels(&img, &png_encode(), &img.meta).unwrap()
}

fn request(png: Vec<u8>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(png),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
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

fn restorer(path: String) -> EnhanceStep {
    EnhanceStep::Model(EnhancerRef {
        model: model(path),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        tiling: ModelInput::Dynamic {
            tile: 32,
            overlap: 4,
            multiple: 1,
        },
        strength: 1.0,
        conditioning: vec![],
    })
}

fn upscaler() -> UpscalerRef {
    UpscalerRef {
        model: model(synthetic("nearest2_nchw_f32")),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        scale: 2,
        tiling: ModelInput::Dynamic {
            tile: 32,
            overlap: 4,
            multiple: 1,
        },
        then: None,
        alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
    }
}

fn inpainter() -> InpainterRef {
    InpainterRef {
        model: model(synthetic("inpaint_const_nchw_f32")),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("image"),
        mask: MaskTensor {
            name: "mask".into(),
            layout: TensorLayout::Nchw,
            element: TensorElement::F32,
            hole: 1.0,
            keep: 0.0,
        },
        output: TensorSpec::nchw_rgb_unit("output"),
        size: SegmentSize::LongestSide {
            longest: 96,
            multiple: 8,
        },
        fit: SegmentFit::Letterbox {
            fill: Rgb {
                r: 0.5,
                g: 0.5,
                b: 0.5,
            },
            anchor: LetterboxAnchor::Centre,
        },
        resampler: Resampler::Lanczos3,
    }
}

fn removal(model: InpainterRef) -> Retouch {
    Retouch {
        space: GradeSpace::Encoded {
            space: ColourSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        },
        steps: vec![RetouchStep::Remove(AiRemove {
            shape: SpotShape::Circle {
                centre: Point { x: 0.5, y: 0.5 },
                radius: 0.1,
            },
            feather: Feather::NONE,
            refine: None,
            opacity: 1.0,
            context: 0.5,
            model,
        })],
    }
}

fn segmenter() -> SegmentRequest {
    SegmentRequest {
        source: Source::Bytes(picture(80, 60)),
        input: InputFormat::Png,
        raw: None,
        gain_map: None,
        orientation: Orientation::Normal,
        lens: None,
        region: None,
        segmenter: Segmenter::Classes(ClassSegmenter {
            model: model(synthetic("identity1_nchw_f32")),
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit("input"),
            scale: InputScale::Unit,
            size: SegmentSize::Fixed {
                width: 40,
                height: 30,
            },
            fit: SegmentFit::Stretch,
            resampler: Resampler::Bilinear,
            outputs: vec![PlaneSource {
                tensor: "output".into(),
                layout: TensorLayout::Nchw,
                activation: Activation::None,
                quantity: PlaneQuantity::Coverage,
                planes: vec![PlaneName {
                    indices: vec![0],
                    name: "red".into(),
                }],
            }],
        }),
        upsample: PlaneUpsample::Resample {
            kernel: Resampler::Bilinear,
        },
        refine: None,
        png: PlanePng {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        threads: 4,
        limits: None,
        sessions: Vec::new(),
        bounds_at: None,
        plane_longest: None,
        cancel: None,
    }
}

fn load(m: ModelRef) -> Arc<ModelSession> {
    ModelSession::load(m, None).expect("load the session")
}

fn refusal(r: ConvertRequest) -> String {
    match convert(r) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected a refusal by field, got {other:?}"),
    }
}

fn step(r: &ConvertReport, i: usize) -> &ModelStepReport {
    match &r.enhance[i] {
        EnhanceStepReport::Model(m) | EnhanceStepReport::Upscale(m) => m,
        other => panic!("step {i} is {other:?}"),
    }
}

#[test]
fn every_model_kind_runs_on_a_session_exactly_as_on_a_fresh_load() {
    // An enhance step.
    let mut fresh = request(picture(70, 50));
    fresh.enhance = Some(vec![restorer(synthetic("invert1_nchw_f32"))]);
    let mut held = fresh.clone();
    let invert = load(model(synthetic("invert1_nchw_f32")));
    assert_eq!(invert.model(), model(synthetic("invert1_nchw_f32")));
    held.sessions = vec![invert.clone()];
    let (a, b) = (convert(fresh).unwrap(), convert(held).unwrap());
    assert_eq!(a.output, b.output);
    assert_eq!(step(&a, 0).session_wait_ms, None);
    assert_eq!(step(&b, 0).model_load_ms, 0);
    assert!(step(&b, 0).session_wait_ms.is_some());

    // The AI resampler.
    let mut fresh = request(picture(70, 50));
    fresh.resize = Resize::Scale { factor: 2.0 };
    fresh.resampler = Resampler::Ai;
    fresh.upscaler = Some(upscaler());
    let mut held = fresh.clone();
    held.sessions = vec![load(upscaler().model)];
    let (a, b) = (convert(fresh).unwrap(), convert(held).unwrap());
    assert_eq!(a.output, b.output);
    let (ua, ub) = (a.upscale.unwrap(), b.upscale.unwrap());
    assert_eq!((ua.session_wait_ms, ub.model_load_ms), (None, 0));
    assert!(ub.session_wait_ms.is_some());

    // An AI remove.
    let mut fresh = request(picture(120, 90));
    fresh.retouch = Some(removal(inpainter()));
    let mut held = fresh.clone();
    held.sessions = vec![load(inpainter().model)];
    let (a, b) = (convert(fresh).unwrap(), convert(held).unwrap());
    assert_eq!(a.output, b.output);
    let remove = |r: &ConvertReport| r.retouch.as_ref().unwrap().steps[0].remove.clone().unwrap();
    assert_eq!(remove(&a).session_wait_ms, None);
    assert_eq!(remove(&b).load_ms, 0);
    assert!(remove(&b).session_wait_ms.is_some());
    assert!(
        b.retouch.as_ref().unwrap().steps[0]
            .line
            .contains("on a session"),
        "{}",
        b.retouch.as_ref().unwrap().steps[0].line
    );

    // A segmenter.
    let fresh = segmenter();
    let mut held = fresh.clone();
    let Segmenter::Classes(c) = &fresh.segmenter;
    held.sessions = vec![load(c.model.clone())];
    let (a, b) = (segment(fresh).unwrap(), segment(held).unwrap());
    assert_eq!(a.planes, b.planes);
    assert_eq!((a.session_wait_ms, b.model_load_ms), (None, 0));
    assert!(b.session_wait_ms.is_some());
}

#[test]
fn one_session_serves_every_step_of_its_model_in_turn() {
    let invert = load(model(synthetic("invert1_nchw_f32")));
    let mut fresh = request(picture(70, 50));
    fresh.enhance = Some(vec![
        restorer(synthetic("invert1_nchw_f32")),
        restorer(synthetic("identity1_nchw_f32")),
        restorer(synthetic("invert1_nchw_f32")),
    ]);
    let mut held = fresh.clone();
    held.sessions = vec![invert];
    let (a, b) = (convert(fresh).unwrap(), convert(held).unwrap());
    assert_eq!(a.output, b.output);
    assert!(step(&b, 0).session_wait_ms.is_some());
    assert_eq!(step(&b, 1).session_wait_ms, None);
    assert!(step(&b, 2).session_wait_ms.is_some());
}

#[test]
fn calls_on_one_session_from_two_threads_queue_and_agree() {
    let r = segmenter();
    let Segmenter::Classes(c) = &r.segmenter;
    let session = load(c.model.clone());
    let alone = segment(r.clone()).unwrap().planes;
    let reports: Vec<SegmentReport> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let mut r = r.clone();
                r.sessions = vec![session.clone()];
                scope.spawn(move || segment(r).unwrap())
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for report in reports {
        assert_eq!(report.planes, alone);
        assert!(report.session_wait_ms.is_some());
    }
}

#[test]
fn a_session_serves_only_a_model_whose_ref_is_its_own() {
    let invert = load(model(synthetic("invert1_nchw_f32")));
    let base = || {
        let mut r = request(picture(40, 30));
        r.enhance = Some(vec![restorer(synthetic("invert1_nchw_f32"))]);
        r
    };
    // A session of a model the request does not run.
    let mut r = base();
    r.sessions = vec![load(model(synthetic("identity1_nchw_f32")))];
    assert_eq!(refusal(r), "sessions[0]");
    // Two sessions of one model.
    let mut r = base();
    r.sessions = vec![invert.clone(), load(model(synthetic("invert1_nchw_f32")))];
    assert_eq!(refusal(r), "sessions[1]");
    // The same file under another thread count is another model.
    let mut other = model(synthetic("invert1_nchw_f32"));
    onnx_mut(&mut other).session.threads = 3;
    let mut r = base();
    r.sessions = vec![load(other)];
    assert_eq!(refusal(r), "sessions[0]");
    // A request that runs no model takes no session.
    let mut r = request(picture(40, 30));
    r.sessions = vec![invert.clone()];
    assert_eq!(refusal(r), "sessions[0]");
    // A graph's sessions are every node's: one that no model of the analysis
    // matches is left unused, and the segmenter is loaded for the render.
    let mut s = segmenter();
    s.sessions = vec![invert];
    assert_eq!(segment(s).unwrap().session_wait_ms, None);
}

#[test]
fn a_session_is_still_checked_against_what_the_request_says() {
    // A ×1 model's session handed to a request that describes it as ×2.
    let identity = model(synthetic("identity1_nchw_f32"));
    let mut r = request(picture(40, 30));
    r.resize = Resize::Scale { factor: 2.0 };
    r.resampler = Resampler::Ai;
    r.upscaler = Some(UpscalerRef {
        model: identity.clone(),
        ..upscaler()
    });
    r.sessions = vec![load(identity)];
    assert_eq!(refusal(r), "upscaler.scale");
    // And under a wrong input name, as a fresh load would be.
    let invert = model(synthetic("invert1_nchw_f32"));
    let mut r = request(picture(40, 30));
    let EnhanceStep::Model(mut e) = restorer(onnx(&invert).model_path.clone()) else {
        unreachable!()
    };
    e.input.name = "image".into();
    r.enhance = Some(vec![EnhanceStep::Model(e)]);
    r.sessions = vec![load(invert)];
    assert_eq!(refusal(r), "enhance[0].input.name");
}

#[test]
fn loading_a_session_is_refused_by_the_field_to_fix() {
    let field = |r: Result<Arc<ModelSession>, PixlError>| match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    };
    let mut m = model(synthetic("invert1_nchw_f32"));
    onnx_mut(&mut m).model_path = String::new();
    assert_eq!(field(ModelSession::load(m, None)), "model.model_path");
    let mut m = model(synthetic("invert1_nchw_f32"));
    onnx_mut(&mut m).session.threads = 0;
    assert_eq!(field(ModelSession::load(m, None)), "model.session.threads");
    // The runtime is loaded once per process; another one is refused.
    let loaded = load(model(synthetic("invert1_nchw_f32")));
    assert!(format!("{loaded:?}").contains("invert1_nchw_f32"));
    let mut m = model(synthetic("invert1_nchw_f32"));
    onnx_mut(&mut m).runtime_library = "/elsewhere/libonnxruntime.so".into();
    assert_eq!(field(ModelSession::load(m, None)), "model.runtime_library");
    // A file that is not there is the model's failure, named.
    match ModelSession::load(model("/nonexistent/model.onnx".into()), None) {
        Err(PixlError::Model { stage, .. }) => assert_eq!(stage, "load-model"),
        other => panic!("expected a load failure, got {other:?}"),
    }
}

/// Pass 114: `intra_op_spinning` is how ONNX Runtime's workers wait between
/// runs, never what they compute. The same model and picture give the same
/// bytes either way; the field is part of `ModelRef`'s equality, so a
/// session loaded one way is refused for a request asking the other.
#[test]
fn intra_op_spinning_never_changes_a_sample_and_a_session_is_held_to_it() {
    let with = |on: bool| {
        let mut m = model(synthetic("invert1_nchw_f32"));
        onnx_mut(&mut m).session.intra_op_spinning = on;
        let EnhanceStep::Model(mut step) = restorer(synthetic("invert1_nchw_f32")) else {
            unreachable!("restorer is a model step")
        };
        step.model = m;
        let mut r = request(picture(70, 50));
        r.enhance = Some(vec![EnhanceStep::Model(step)]);
        r
    };
    let (off, on) = (convert(with(false)).unwrap(), convert(with(true)).unwrap());
    assert!(off.output.is_some());
    assert_eq!(off.output, on.output);

    let mut spinning = model(synthetic("invert1_nchw_f32"));
    onnx_mut(&mut spinning).session.intra_op_spinning = true;
    let mut held = with(false);
    held.sessions = vec![load(spinning)];
    assert_eq!(refusal(held), "sessions[0]");
}

/// Pass 130: `cpu_arena` is where ONNX Runtime keeps a run's working memory,
/// never what it computes. The same model and picture give the same bytes
/// with it on and off, on a request's own session and on a caller's that
/// has dropped (the drop hands its memory back); the field is part of
/// `ModelRef`'s equality, so a session loaded one way is refused for a
/// request asking the other.
#[test]
fn cpu_arena_never_changes_a_sample_and_a_session_is_held_to_it() {
    let with = |on: bool| {
        let mut m = model(synthetic("invert1_nchw_f32"));
        onnx_mut(&mut m).session.cpu_arena = on;
        let EnhanceStep::Model(mut step) = restorer(synthetic("invert1_nchw_f32")) else {
            unreachable!("restorer is a model step")
        };
        step.model = m;
        let mut r = request(picture(70, 50));
        r.enhance = Some(vec![EnhanceStep::Model(step)]);
        r
    };
    let (off, on) = (convert(with(false)).unwrap(), convert(with(true)).unwrap());
    assert!(off.output.is_some());
    assert_eq!(off.output, on.output);

    let mut arena_off = model(synthetic("invert1_nchw_f32"));
    onnx_mut(&mut arena_off).session.cpu_arena = false;
    let mut held = with(false);
    held.sessions = vec![load(arena_off.clone())];
    assert_eq!(convert(held).unwrap().output, off.output);

    let mut asks_on = with(true);
    asks_on.sessions = vec![load(arena_off)];
    assert_eq!(refusal(asks_on), "sessions[0]");
}

/// OBS-5: a call waiting for a caller's session another call is running on
/// stops waiting when its token is cancelled, long before the other call
/// lets the session go; and a load cancelled before it starts loads nothing.
#[test]
fn a_call_waiting_for_a_busy_session_stops_when_cancelled_and_a_cancelled_load_loads_nothing() {
    use std::time::{Duration, Instant};
    let token = CancelToken::new();
    token.cancel();
    match ModelSession::load(model(synthetic("invert1_nchw_f32")), Some(token)) {
        Err(PixlError::Cancelled { stage }) => assert_eq!(stage, "load"),
        other => panic!("expected a cancelled load, got {other:?}"),
    }

    let invert = load(model(synthetic("invert1_nchw_f32")));
    // Thousands of 32 px windows: seconds on the session.
    let mut slow = request(picture(2400, 2400));
    slow.enhance = Some(vec![restorer(synthetic("invert1_nchw_f32"))]);
    slow.sessions = vec![invert.clone()];
    let counter = CancelToken::new();
    slow.cancel = Some(counter.clone());
    let alone = Instant::now();
    let report = convert(slow.clone()).expect("the slow call");
    let takes = alone.elapsed();
    // The token counts the graph's nodes beside the model's windows.
    let nodes = counter.progress().total - u64::from(step(&report, 0).tiles);
    let mut waiting = request(picture(70, 50));
    waiting.enhance = Some(vec![restorer(synthetic("invert1_nchw_f32"))]);
    waiting.sessions = vec![invert];
    let token = CancelToken::new();
    waiting.cancel = Some(token.clone());
    // More done than the graph has nodes means a finished window, so the slow
    // call holds the session, which a fixed sleep cannot promise (the graph
    // path spends a varying share of the run before the model).
    let slow_token = CancelToken::new();
    slow.cancel = Some(slow_token.clone());
    let (first, second, back) = std::thread::scope(|s| {
        let first = s.spawn(|| convert(slow).expect("the slow call"));
        let deadline = Instant::now() + takes * 4 + Duration::from_secs(5);
        while slow_token.progress().done <= nodes {
            assert!(
                Instant::now() < deadline,
                "the slow call never ran a window"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        // The slow call holds the session by now (its report says it hardly
        // waited); this one queues behind it, and is cancelled while it
        // waits.
        let queued = Instant::now();
        let t = token.clone();
        s.spawn(move || {
            // Long enough to reach the queue, and a small part of the slow
            // call's windows (a share of `takes` was not: most of it can be
            // outside the model).
            std::thread::sleep(Duration::from_millis(40));
            t.cancel();
        });
        let second = convert(waiting);
        let back = queued.elapsed();
        (first.join().expect("the slow thread"), second, back)
    });
    assert!(
        step(&first, 0).session_wait_ms.unwrap_or(0) < (takes / 8).as_millis() as u64,
        "the slow call took the session first"
    );
    match second {
        Err(PixlError::Cancelled { stage }) => assert_eq!(stage, "enhance"),
        other => panic!(
            "expected the waiting call cancelled, got {:?}",
            other.map(|r| r.enhance)
        ),
    }
    assert!(
        back < takes / 2 + Duration::from_millis(200),
        "the waiting call came back after {back:?}; the slow one takes {takes:?}"
    );
}
