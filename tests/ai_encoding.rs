//! Pass 137: a model's stated input encoding, through the engine.
//! `ModelSpace::PixlRgb { encoding: ModelEncoding::Log { gain, peak } }` shows
//! a model the working space's linear samples through a stated curve, so a
//! `RawMode::Scene` frame goes through the enhance chain with what lies
//! above white and below black kept; and, from 0.21.0 (E70), so does a
//! float file (a float TIFF), moved into the working space as the ingest
//! moves it. What it must do:
//! - an identity step returns a Scene frame, above white and below black;
//! - the same bytes at any request thread count, and a region is the full
//!   render, cut;
//! - a graph that states its space (`pixl.model_space` in its metadata) runs
//!   in no other, and `PixlRgb` needs a graph that states it;
//! - refuse by field what it does not take: an upscaler, an inpainter, a
//!   measured noise, a landmarker, a Scene frame or a float file into an
//!   encoded space;
//! - count what it clamps: a sample past the peak on the way in, an answer
//!   past ±1 or not a number on the way out.
//!
//! The graphs are the committed synthetic ones (`tests/models/synthetic/`,
//! `make.py`): an identity, a 3 × 3 mean and `3·√x − 1`, each stating the
//! log curve at gain 64, peak 64. The curve's own numbers are held by
//! `the_log_curve_is_the_committed_vectors` (`src/ai/mod.rs`), which the
//! trainer's suite reads too.

#![cfg(feature = "enhance")]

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
use std::sync::Arc;

use std::path::PathBuf;

#[path = "common/convert.rs"]
mod harness;
use harness::{
    ConvertReport, EnhanceStepReport, ModelStepReport, convert, decode_png, encode_pixels,
    encode_tiff_float, pq_eotf,
};

const CR2: &str = "../raws/nikon_df_portrait.NEF";

const LOG64: ModelEncoding = ModelEncoding::Log {
    gain: 64.0,
    peak: 64.0,
};
const PIXLRGB: ModelSpace = ModelSpace::PixlRgb { encoding: LOG64 };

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

#[derive(Clone)]
struct FaceRequest {
    source: Source,
    input: InputFormat,
    raw: Option<RawMode>,
    gain_map: Option<GainMapMode>,
    orientation: Orientation,
    lens: Option<LensCorrection>,
    region: Option<Region>,
    detector: FaceDetector,
    landmarks: Option<FaceLandmarker>,
    threads: u32,
    limits: Option<Limits>,
    sessions: Vec<Arc<ModelSession>>,
    cancel: Option<Arc<CancelToken>>,
}

fn faces(r: FaceRequest) -> Result<FaceReport, PixlError> {
    let FaceRequest {
        source,
        input,
        raw,
        gain_map,
        orientation,
        lens,
        region,
        detector,
        landmarks,
        threads,
        limits,
        sessions,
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
        "faces",
    )?;
    let analysis = add_node(
        &mut nodes,
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysis {
            analysis: ImageAnalysisKind::Faces(FacesFrame {
                region,
                detector,
                landmarks,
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
            m.downcast_ref::<FaceReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "not FaceReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("not a measurement: {other:?}"),
        }),
    }
}

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn existing(path: PathBuf, fetch: &str) -> String {
    assert!(path.exists(), "missing {}: {fetch}", path.display());
    path.to_string_lossy().into_owned()
}

fn fixture(name: &str) -> String {
    existing(repo("tests/images").join(name), "a committed fixture")
}

fn asset(name: &str) -> String {
    existing(
        repo("tests/models").join(name),
        "run tests/models/fetch.sh to download the models and ONNX Runtime",
    )
}

fn synthetic(name: &str) -> String {
    asset(&format!("synthetic/{name}.onnx"))
}

fn runtime_library() -> String {
    let dir = repo("tests/models/onnxruntime/lib");
    [
        "libonnxruntime.so",
        "libonnxruntime.dylib",
        "onnxruntime.dll",
    ]
    .iter()
    .map(|n| dir.join(n))
    .find(|p| p.exists())
    .unwrap_or_else(|| {
        panic!(
            "no ONNX Runtime under {}: run tests/models/fetch.sh",
            dir.display()
        )
    })
    .to_string_lossy()
    .into_owned()
}

fn model(path: String) -> ModelRef {
    ModelRef::Onnx(OnnxModel {
        model_path: path,
        runtime_library: runtime_library(),
        provider: ExecutionProvider::Cpu,
        session: SessionSpec {
            threads: 4,
            optimisation: GraphOptimisation::All,
            deterministic: true,
            intra_op_spinning: false,
            cpu_arena: true,
            dimensions: Vec::new(),
        },
    })
}

fn dynamic(tile: u32, overlap: u32) -> ModelInput {
    ModelInput::Dynamic {
        tile,
        overlap,
        multiple: 1,
    }
}

fn enhancer(graph: &str, tiling: ModelInput, space: ModelSpace, strength: f32) -> EnhancerRef {
    EnhancerRef {
        model: model(synthetic(graph)),
        model_space: space,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        tiling,
        strength,
        conditioning: Vec::new(),
    }
}

/// A ×1 model step over a synthetic graph.
fn step(graph: &str, tiling: ModelInput, space: ModelSpace, strength: f32) -> EnhanceStep {
    EnhanceStep::Model(enhancer(graph, tiling, space, strength))
}

fn upscaler(space: ModelSpace) -> UpscalerRef {
    UpscalerRef {
        model: model(synthetic("nearest2_nchw_f32")),
        model_space: space,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        scale: 2,
        tiling: dynamic(64, 8),
        then: None,
        alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
    }
}

fn request(source: Source, input: InputFormat) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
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

/// A Scene develop that keeps what lies above white (`Unclipped`), at
/// `resolution`. The fixture as shot lies in 0–0.92 throughout, so the white
/// is stated far from the shot's (1700 K, tint −0.1): the balance takes a
/// channel past white, and the camera's matrix takes colours below black.
fn scene_mode(resolution: RawResolution, demosaic: SceneDemosaic) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::Stated {
            temperature_kelvin: 1700.0,
            tint: -0.1,
        },
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic,
    }
}

/// The CR2 as a Scene frame of 4 × 4 blocks (about 1500 × 1000), through
/// `steps`, written as `f32` samples in linear PixlRGB.
fn scene(steps: Option<Vec<EnhanceStep>>, threads: u32) -> ConvertRequest {
    ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        // Encode::Pixels reports its colour description (metadata.icc).
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        raw: Some(scene_mode(
            RawResolution::Binned { factor: 4 },
            SceneDemosaic::Classic,
        )),
        enhance: steps,
        threads,
        ..request(Source::Path(fixture(CR2)), InputFormat::Raw)
    }
}

/// A frame's samples, its size and the report.
fn frame(r: ConvertRequest) -> (Vec<f32>, (usize, usize), ConvertReport) {
    let mut report = convert(r).expect("the convert");
    let px = report.pixels.as_ref().expect("Encode::Pixels' description");
    let size = (px.width as usize, px.height as usize);
    let samples = report
        .output
        .take()
        .expect("the samples")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    (samples, size, report)
}

fn step_report(r: &ConvertReport, i: usize) -> &ModelStepReport {
    match &r.enhance[i] {
        EnhanceStepReport::Model(m) | EnhanceStepReport::Upscale(m) => m,
        other => panic!("step {i} is {other:?}"),
    }
}

/// The field a refusal names (`unsupported: <operation>` for one that names
/// none).
fn refused<T: std::fmt::Debug>(result: Result<T, PixlError>) -> String {
    match result {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => format!("unsupported: {operation}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// The log curve at gain 64, peak 64, in `f64`: what the model is shown for
/// a linear sample.
fn shown(x: f32) -> f64 {
    let n = (64.0f64 * 64.0).ln_1p();
    ((64.0 * f64::from(x.abs().min(64.0))).ln_1p() / n).copysign(f64::from(x))
}

/// A `w × h` 8-bit RGB PNG whose pixels are `f(x, y)`.
fn png_of(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&f(x, y));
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
    encode_pixels(
        &img,
        &Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        &img.meta,
    )
    .unwrap()
}

/// A soft picture with every channel's whole range in it.
fn picture() -> Vec<u8> {
    png_of(97, 61, |x, y| {
        [
            (x * 255 / 96) as u8,
            (y * 255 / 60) as u8,
            ((x * 7 + y * 13) % 256) as u8,
        ]
    })
}

fn chain(png: &[u8], steps: Vec<EnhanceStep>) -> ConvertRequest {
    ConvertRequest {
        enhance: Some(steps),
        ..request(Source::Bytes(png.to_vec()), InputFormat::Png)
    }
}

#[test]
fn an_identity_step_keeps_a_scene_frame_above_white_and_below_black() {
    let (plain, size, _) = frame(scene(None, 4));
    let (kept, ksize, report) = frame(scene(
        Some(vec![step(
            "identity1_pixlrgb_log64",
            dynamic(128, 8),
            PIXLRGB,
            1.0,
        )]),
        4,
    ));
    assert_eq!(size, ksize);
    // The frame holds what an encoded space would have clipped.
    let above = plain.iter().filter(|&&v| v > 1.0).count();
    let below = plain.iter().filter(|&&v| v < 0.0).count();
    let past = plain.iter().filter(|&&v| v.abs() > 64.0).count() as u64;
    assert!(
        above > 100 && below > 100,
        "the fixture has {above} samples above white and {below} below black"
    );
    // Each sample comes back: the encoded value is an `f32` (and, where two
    // tiles cross-fade, their equal answers sum to within a step of
    // themselves), and the way back multiplies that step by the curve's slope.
    let mut worst = 0f32;
    for (a, b) in plain.iter().zip(&kept) {
        let want = a.clamp(-64.0, 64.0);
        let off = (b - want).abs() / (want.abs() + 0.02);
        worst = worst.max(off);
        assert!(off <= 3e-6, "{a} came back {b}");
    }
    let kept_above = kept.iter().filter(|&&v| v > 1.0).count();
    let kept_below = kept.iter().filter(|&&v| v < 0.0).count();
    assert_eq!((kept_above, kept_below), (above, below));
    let m = step_report(&report, 0);
    assert_eq!(
        m.model_space,
        "linear PixlRGB through a log curve (gain 64, peak 64), −1–1"
    );
    assert_eq!(
        (m.input_clipped, m.output_clamped, m.non_finite),
        (past, 0, 0)
    );
    assert_eq!((m.scale, m.strength), (1, 1.0));
    assert!(report.loss.synthesised);
    let (lo, hi) = plain
        .iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    eprintln!(
        "{}×{}: {above} samples above white (to {hi}), {below} below black (to {lo}), {past} past the peak; worst relative difference {worst:.2e}, {} tiles",
        size.0, size.1, m.tiles
    );
}

/// A neighbourhood model blended at 0.6: the curve, the tiles and the blend
/// are per sample or exact sums, so the request's threads change nothing.
#[test]
fn a_scene_step_is_identical_whatever_the_request_threads() {
    let steps = || {
        Some(vec![step(
            "mean3_pixlrgb_log64",
            dynamic(96, 16),
            PIXLRGB,
            0.6,
        )])
    };
    let (plain, _, _) = frame(scene(None, 4));
    let (one, size, r1) = frame(scene(steps(), 1));
    let (seven, size7, r7) = frame(scene(steps(), 7));
    assert_eq!(size, size7);
    assert!(
        one.iter()
            .zip(&seven)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "1 and 7 request threads differ"
    );
    let (m1, m7) = (step_report(&r1, 0), step_report(&r7, 0));
    assert_eq!(
        (m1.input_clipped, m1.output_clamped, m1.non_finite, m1.tiles),
        (m7.input_clipped, m7.output_clamped, m7.non_finite, m7.tiles)
    );
    assert!(m1.tiles > 20, "{} tiles", m1.tiles);
    // The model did something, and what it made is still a Scene frame.
    let moved = plain
        .iter()
        .zip(&one)
        .filter(|(a, b)| (**a - **b).abs() > 1e-3)
        .count();
    assert!(moved > plain.len() / 20, "{moved} samples moved");
    assert!(one.iter().all(|v| v.is_finite()));
    assert!(one.iter().any(|&v| v > 1.0) && one.iter().any(|&v| v < 0.0));
}

#[test]
fn a_region_of_a_scene_step_is_the_full_render_cut() {
    // Two steps, so a part runs through a move between them too: the mean
    // blended at 0.6, then the identity.
    let steps = || {
        Some(vec![
            step("mean3_pixlrgb_log64", dynamic(96, 16), PIXLRGB, 0.6),
            step("identity1_pixlrgb_log64", dynamic(64, 8), PIXLRGB, 1.0),
        ])
    };
    let (full, (w, _), whole) = frame(scene(steps(), 4));
    for region in [
        Region {
            x: 201,
            y: 117,
            width: 160,
            height: 120,
            margin: 0,
        },
        // A corner: the frame's own edge on two sides.
        Region {
            x: 0,
            y: 0,
            width: 70,
            height: 50,
            margin: 0,
        },
    ] {
        let (cut, (rw, rh), part) = frame(ConvertRequest {
            region: Some(region),
            ..scene(steps(), 4)
        });
        assert_eq!((rw, rh), (region.width as usize, region.height as usize));
        for y in 0..rh {
            let at = ((region.y as usize + y) * w + region.x as usize) * 3;
            assert!(
                full[at..at + rw * 3]
                    .iter()
                    .zip(&cut[y * rw * 3..(y + 1) * rw * 3])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{region:?}: row {y} is not the full render's"
            );
        }
        // The Enhance node's reach is Whole (docs/engine/enhance-ai.md):
        // the chain makes the whole output and the render cuts the
        // region, so every window ran and the tiles count is the whole
        // run's. The samples above are the full render's, cut.
        assert_eq!(
            step_report(&part, 0).tiles,
            step_report(&whole, 0).tiles,
            "{region:?}: {} tiles of {}",
            step_report(&part, 0).tiles,
            step_report(&whole, 0).tiles
        );
    }
}

/// A fixed-class segmenter over `graph`, on a 64 × 64 grid.
fn segmenter(graph: &str, space: ModelSpace) -> ClassSegmenter {
    ClassSegmenter {
        model: model(synthetic(graph)),
        model_space: space,
        input: TensorSpec::nchw_rgb_unit("input"),
        scale: InputScale::Unit,
        size: SegmentSize::Fixed {
            width: 64,
            height: 64,
        },
        fit: SegmentFit::Stretch,
        resampler: Resampler::Nearest,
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
    }
}

fn segment_request(png: Vec<u8>, segmenter: ClassSegmenter) -> SegmentRequest {
    SegmentRequest {
        source: Source::Bytes(png),
        input: InputFormat::Png,
        raw: None,
        gain_map: None,
        orientation: Orientation::Normal,
        lens: None,
        region: None,
        segmenter: Segmenter::Classes(segmenter),
        upsample: PlaneUpsample::Resample {
            kernel: Resampler::Nearest,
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

#[test]
fn a_graph_pinned_to_another_space_is_refused_by_model_space() {
    let png = picture();
    let one = |graph: &str, space: ModelSpace| {
        convert(chain(&png, vec![step(graph, dynamic(64, 8), space, 1.0)]))
    };
    let log = |gain, peak| ModelSpace::PixlRgb {
        encoding: ModelEncoding::Log { gain, peak },
    };
    // A graph that states the log curve runs through it and no other.
    for space in [ModelSpace::Srgb, log(64.0, 32.0), log(32.0, 64.0)] {
        assert_eq!(
            refused(one("identity1_pixlrgb_log64", space)),
            "enhance[0].model_space",
            "{space:?}"
        );
    }
    // A graph that states sRGB runs in sRGB.
    assert_eq!(
        refused(one("identity1_srgb_pinned", PIXLRGB)),
        "enhance[0].model_space"
    );
    one("identity1_srgb_pinned", ModelSpace::Srgb).expect("the space the graph states");
    // A graph that states nothing is taken at the request's word in an
    // encoded space, as every graph was; PixlRgb needs one that states it.
    one("identity1_nchw_f32", ModelSpace::Srgb).expect("an unpinned graph in sRGB");
    assert_eq!(
        refused(one("identity1_nchw_f32", PIXLRGB)),
        "enhance[0].model_space"
    );
    // The second step's graph is held to its own field.
    assert_eq!(
        refused(convert(chain(
            &png,
            vec![
                step("identity1_pixlrgb_log64", dynamic(64, 8), PIXLRGB, 1.0),
                step("identity1_srgb_pinned", dynamic(64, 8), PIXLRGB, 1.0),
            ]
        ))),
        "enhance[1].model_space"
    );

    // Stated as the graph states it, an SDR picture comes back through the
    // curve to the code it was (linear PixlRGB and back, rounded once).
    let report = one("identity1_pixlrgb_log64", PIXLRGB).expect("the space the graph states");
    let m = step_report(&report, 0);
    assert_eq!((m.input_clipped, m.output_clamped, m.non_finite), (0, 0, 0));
    let (src, out) = (
        decode_png(&png).unwrap(),
        decode_png(report.output.as_deref().unwrap()).unwrap(),
    );
    assert_eq!((out.width, out.height, out.channels), (97, 61, 3));
    let worst = src
        .data
        .iter()
        .zip(&out.data)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(worst <= 1, "{worst} codes from the source");

    // The calls that show a frame to a grid hold their graph the same way.
    let grey = png_of(64, 64, |_, _| [128, 128, 128]);
    assert_eq!(
        refused(segment(segment_request(
            grey.clone(),
            segmenter("identity1_nchw_f32", PIXLRGB)
        ))),
        "segmenter.model_space"
    );
    assert_eq!(
        refused(segment(segment_request(
            grey.clone(),
            segmenter("identity1_pixlrgb_log64", ModelSpace::Srgb)
        ))),
        "segmenter.model_space"
    );
    // And show it the curve: mid grey (sRGB 128, 0.2158 linear) reads 0.324.
    let report = segment(segment_request(
        grey,
        segmenter("identity1_pixlrgb_log64", PIXLRGB),
    ))
    .expect("segment through the curve");
    assert_eq!(
        report.model_space,
        "linear PixlRGB through a log curve (gain 64, peak 64), −1–1"
    );
    assert_eq!(report.input_clipped, 0);
    let linear = ((128.0f64 / 255.0 + 0.055) / 1.055).powf(2.4);
    let want = shown(linear as f32);
    assert!((want - 0.324).abs() < 1e-3, "{want}");
    let plane = decode_png(&report.planes[0].png).unwrap();
    for c in plane.data.as_chunks::<2>().0 {
        let got = f64::from(u16::from_ne_bytes([c[0], c[1]])) / 65535.0;
        assert!((got - want).abs() < 2e-4, "{got} against {want}");
    }

    // A learned demosaic's graph is held to its mosaic encoding
    // (`a_curve_keeps_a_mosaic_above_white_and_below_black` in
    // src/raw/demosaic_model.rs runs one through a curve).
    let demosaic = |graph: String, tiling: ModelInput, encoding: MosaicEncoding| ConvertRequest {
        raw: Some(scene_mode(
            RawResolution::Full,
            SceneDemosaic::Model(DemosaicModel {
                model: model(graph),
                cfa: RawCfa::Bayer,
                input: "mosaic".into(),
                output: "rgb".into(),
                tiling,
                encoding,
                noise: DemosaicNoise::None,
            }),
        )),
        region: Some(Region {
            x: 1200,
            y: 804,
            width: 64,
            height: 64,
            margin: 0,
        }),
        ..scene(None, 4)
    };
    let curve = |gain, peak| MosaicEncoding::Curve {
        encoding: ModelEncoding::Log { gain, peak },
    };
    let fixed = ModelInput::Fixed {
        width: 512,
        height: 512,
        overlap: 32,
    };
    assert_eq!(
        refused(convert(demosaic(
            asset("demosaicnet_bayer.onnx"),
            fixed,
            curve(16.0, 8.0)
        ))),
        "raw.demosaic.encoding"
    );
    let planes = || synthetic("planes3_identity_curve");
    let windows = ModelInput::Dynamic {
        tile: 128,
        overlap: 8,
        multiple: 2,
    };
    for encoding in [MosaicEncoding::Demosaicnet, curve(16.0, 4.0)] {
        assert_eq!(
            refused(convert(demosaic(planes(), windows, encoding))),
            "raw.demosaic.encoding",
            "{encoding:?}"
        );
    }
    let report = convert(demosaic(planes(), windows, curve(16.0, 8.0)))
        .expect("the encoding the graph states");
    let m = report.raw.unwrap().demosaic_model.unwrap();
    // A curve measures nothing: there is no k.
    assert_eq!(m.input_scale, 1.0);
}

#[test]
fn every_scene_refusal_names_its_field() {
    let png = picture();
    let tiling = dynamic(64, 8);
    let srgb = || step("identity1_nchw_f32", tiling, ModelSpace::Srgb, 1.0);
    let pixlrgb = || step("identity1_pixlrgb_log64", tiling, PIXLRGB, 1.0);
    let log = |gain, peak| ModelSpace::PixlRgb {
        encoding: ModelEncoding::Log { gain, peak },
    };

    // A Scene frame goes through PixlRgb steps alone: the step to change.
    for (steps, field) in [
        (vec![srgb()], "enhance[0].model_space"),
        (vec![pixlrgb(), srgb()], "enhance[1].model_space"),
        (
            vec![pixlrgb(), EnhanceStep::Upscale(upscaler(ModelSpace::Srgb))],
            "enhance[1]",
        ),
    ] {
        assert_eq!(refused(convert(scene(Some(steps), 4))), field);
    }
    // No upscaling model takes one.
    assert_eq!(
        refused(convert(ConvertRequest {
            resize: Resize::Scale { factor: 2.0 },
            resampler: Resampler::Ai,
            upscaler: Some(upscaler(ModelSpace::Srgb)),
            ..scene(None, 4)
        })),
        "resampler"
    );

    // The curve's own numbers.
    for (space, field) in [
        (log(0.0, 64.0), "enhance[0].model_space.encoding.gain"),
        (log(-2.0, 64.0), "enhance[0].model_space.encoding.gain"),
        (log(f32::NAN, 64.0), "enhance[0].model_space.encoding.gain"),
        (log(64.0, 0.5), "enhance[0].model_space.encoding.peak"),
        (
            log(64.0, f32::INFINITY),
            "enhance[0].model_space.encoding.peak",
        ),
    ] {
        let bad = vec![step("identity1_pixlrgb_log64", tiling, space, 1.0)];
        assert_eq!(refused(convert(chain(&png, bad.clone()))), field);
        assert_eq!(refused(convert(scene(Some(bad), 4))), field);
    }

    // What does not take the curve: an upscaler, in the chain and as the
    // resampler; an inpainter; a step that measures its noise.
    assert_eq!(
        refused(convert(chain(
            &png,
            vec![EnhanceStep::Upscale(upscaler(PIXLRGB))]
        ))),
        "enhance[0].model_space"
    );
    assert_eq!(
        refused(convert(ConvertRequest {
            resize: Resize::Scale { factor: 2.0 },
            resampler: Resampler::Ai,
            upscaler: Some(upscaler(PIXLRGB)),
            ..request(Source::Bytes(png.clone()), InputFormat::Png)
        })),
        "upscaler.model_space"
    );
    assert_eq!(
        refused(convert(ConvertRequest {
            retouch: Some(Retouch {
                space: GradeSpace::LinearWorking,
                steps: vec![RetouchStep::Remove(AiRemove {
                    shape: SpotShape::Circle {
                        centre: Point { x: 0.5, y: 0.5 },
                        radius: 0.1,
                    },
                    feather: Feather::NONE,
                    refine: None,
                    opacity: 1.0,
                    context: 1.0,
                    model: InpainterRef {
                        model: model(synthetic("inpaint_const_nchw_f32")),
                        model_space: PIXLRGB,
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
                        fit: SegmentFit::Stretch,
                        resampler: Resampler::Lanczos3,
                    },
                })],
            }),
            ..request(Source::Bytes(png.clone()), InputFormat::Png)
        })),
        "retouch.steps[0].model.model_space"
    );
    for conditioning in [
        Conditioning::Channel {
            value: ConditionValue::MeasuredNoise { gain: 1.33 },
        },
        Conditioning::Tensor {
            name: "sigma".into(),
            value: ConditionValue::MeasuredNoise { gain: 1.33 },
        },
    ] {
        let measuring = EnhanceStep::Model(EnhancerRef {
            conditioning: vec![conditioning],
            ..enhancer("identity1_pixlrgb_log64", tiling, PIXLRGB, 1.0)
        });
        assert_eq!(
            refused(convert(chain(&png, vec![measuring]))),
            "enhance[0].conditioning[0].value"
        );
    }

    // A landmarker reads its crops in the detector's space and states none.
    let face_model = |name: &str| model(asset(name));
    let faces_with = |space: ModelSpace, landmarks: bool| FaceRequest {
        source: Source::Bytes(png.clone()),
        input: InputFormat::Png,
        raw: None,
        gain_map: None,
        orientation: Orientation::Normal,
        lens: None,
        region: None,
        detector: FaceDetector {
            model: face_model("face_detection_yunet_2023mar.onnx"),
            decoder: FaceDecoder::YuNet2023,
            model_space: space,
            grid: 640,
            resampler: Resampler::Bilinear,
            score: 0.9,
            nms_iou: 0.3,
            top_k: 5000,
            max_faces: 64,
        },
        landmarks: landmarks.then(|| FaceLandmarker {
            model: face_model("face_landmarks.onnx"),
            decoder: LandmarkDecoder::FaceMeshV2,
            crop_scale: 1.5,
            blendshapes: None,
        }),
        threads: 4,
        limits: None,
        sessions: Vec::new(),
        cancel: None,
    };
    assert_eq!(refused(faces(faces_with(PIXLRGB, true))), "landmarks");
    assert_eq!(
        refused(faces(faces_with(log(64.0, 0.0), false))),
        "detector.model_space.encoding.peak"
    );
    // YuNet's graph states no space, so the curve is refused when it loads.
    assert_eq!(
        refused(faces(faces_with(PIXLRGB, false))),
        "detector.model_space"
    );

    // A Scene frame is still no segmenter's, whatever its space; and a PQ
    // source is still refused for the chain, whatever the steps' space.
    assert_eq!(
        refused(segment(SegmentRequest {
            source: Source::Path(fixture(CR2)),
            input: InputFormat::Raw,
            raw: Some(scene_mode(
                RawResolution::Binned { factor: 4 },
                SceneDemosaic::Classic
            )),
            ..segment_request(Vec::new(), segmenter("identity1_pixlrgb_log64", PIXLRGB))
        })),
        "raw"
    );
    // A PQ source goes through PixlRgb steps only with `hdr` (F7; the
    // contract is `a_pq_source_through_a_pixlrgb_step_stays_hdr`).
    assert_eq!(
        refused(convert(ConvertRequest {
            enhance: Some(vec![pixlrgb()]),
            metadata: MetadataPolicy::preserve_all(),
            ..request(Source::Path(fixture("pq_test.heic")), InputFormat::Heif)
        })),
        "hdr"
    );
}

/// The PQ fixture (it peaks at 203 cd/m²) through `steps` under
/// `Preserve`, its working white `white` cd/m², to a 16-bit PQ PNG. With no
/// steps an identity grade stands in (it touches no sample), so `hdr` is
/// used and the frame takes the same way in and out of the working space.
fn pq(steps: Option<Vec<EnhanceStep>>, white: f32, threads: u32) -> ConvertRequest {
    ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        grade: steps.is_none().then(|| Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Primary(Primary::IDENTITY)],
                }],
            }],
        }),
        enhance: steps,
        hdr: Some(HdrWorking {
            reference_white_nits: white,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        }),
        threads,
        ..request(Source::Path(fixture("pq_test.heic")), InputFormat::Heif)
    }
}

/// A 16-bit PQ PNG's samples in cd/m².
fn pq_nits(png: &[u8]) -> Vec<f32> {
    let img = decode_png(png).unwrap();
    img.data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| pq_eotf(f32::from(u16::from_ne_bytes([c[0], c[1]])) / 65535.0))
        .collect()
}

/// F7 (decision 46, "HDR images preserved"): a PQ source through a step
/// shown `ModelSpace::PixlRgb` enters the working space as the colour stage
/// enters it and stays HDR. The graph's 1.0 is a fixed 203 cd/m² (BT.2408;
/// docs/engine/graph.md), so `hdr` must state 203 — any other white is
/// refused by `hdr.reference_white_nits`. Under the curve's peak the
/// identity hands every highlight back as the plain HDR conversion makes
/// it. The same bytes at any thread count.
#[test]
fn a_pq_source_through_a_pixlrgb_step_stays_hdr() {
    let id = || {
        vec![step(
            "identity1_pixlrgb_log64",
            dynamic(64, 8),
            PIXLRGB,
            1.0,
        )]
    };

    // White at the graph's 203 cd/m²: the fixture peaks at about its
    // white, far under the test curve's peak of 64 in linear units, so
    // nothing is counted.
    let plain = pq_nits(&convert(pq(None, 203.0, 4)).unwrap().output.unwrap());
    let report = convert(pq(Some(id()), 203.0, 4)).unwrap();
    let m = step_report(&report, 0);
    assert_eq!(m.input_clipped, 0);
    assert_eq!(m.output_clamped, 0);
    let through = pq_nits(report.output.as_ref().unwrap());
    assert_eq!(plain.len(), through.len());
    let top = plain.iter().copied().fold(0.0f32, f32::max);
    assert!(top > 150.0, "the fixture's highlights reach {top} cd/m²");
    let worst = plain
        .iter()
        .zip(&through)
        .map(|(&a, &b)| (a - b).abs() / a.max(0.05))
        .fold(0.0f32, f32::max);
    assert!(
        worst < 2e-3,
        "the identity moved a sample by {worst} of itself"
    );

    // Any other white is refused by its field: the graph's 1.0 is 203
    // cd/m² (BT.2408), and the lowering holds `hdr` to it. What lies
    // past a curve's peak is counted and held there, as the Scene
    // identity tests show
    // (`an_identity_step_keeps_a_scene_frame_above_white_and_below_black`,
    // `an_answer_past_the_peak_or_not_a_number_is_counted`); a PQ
    // fixture peaking at its white cannot reach this curve's peak by
    // restating the white.
    assert_eq!(
        refused(convert(pq(Some(id()), 20.0, 4))),
        "hdr.reference_white_nits"
    );
    assert_eq!(
        refused(convert(pq(Some(id()), 1.0, 4))),
        "hdr.reference_white_nits"
    );

    // The thread count changes no sample.
    let one = convert(pq(Some(id()), 203.0, 1)).unwrap().output.unwrap();
    let four = convert(pq(Some(id()), 203.0, 4)).unwrap().output.unwrap();
    assert!(one == four, "1 thread against 4");
}

/// F7's refusals, each by its field: a step that clips at white, a policy
/// that leaves HDR, and `hdr` left out.
#[test]
fn every_hdr_chain_refusal_names_its_field() {
    let tiling = dynamic(64, 8);
    let pixlrgb = || step("identity1_pixlrgb_log64", tiling, PIXLRGB, 1.0);
    let srgb = || step("identity1_nchw_f32", tiling, ModelSpace::Srgb, 1.0);
    for (steps, field) in [
        (vec![srgb()], "enhance[0].model_space"),
        (vec![pixlrgb(), srgb()], "enhance[1].model_space"),
        (
            vec![pixlrgb(), EnhanceStep::Upscale(upscaler(PIXLRGB))],
            "enhance[1].model_space",
        ),
        (
            vec![pixlrgb(), EnhanceStep::Upscale(upscaler(ModelSpace::Srgb))],
            "enhance[1]",
        ),
    ] {
        assert_eq!(refused(convert(pq(Some(steps), 203.0, 4))), field);
    }
    assert_eq!(
        refused(convert(ConvertRequest {
            hdr: None,
            ..pq(Some(vec![pixlrgb()]), 203.0, 4)
        })),
        "hdr"
    );
    assert_eq!(
        refused(convert(ConvertRequest {
            hdr: None,
            colour: ColourPolicy::ToneMap {
                to: ColourSpaceRef::Srgb,
                operator: ToneMapOperator::Bt2390,
                mode: ToneMapMode::MaxRgb,
                source_peak: Peak::Nits(1000.0),
                target_peak_nits: 203.0,
                gamut: GamutMap::Clip,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            ..pq(Some(vec![pixlrgb()]), 203.0, 4)
        })),
        "unsupported: enhance of an hdr source"
    );
}

/// `3·√x − 1` answers not a number below zero and past 1 above 4/9: what a
/// model answers out of range is clamped, counted, and still a number.
#[test]
fn an_answer_past_the_peak_or_not_a_number_is_counted() {
    let (plain, size, _) = frame(scene(None, 4));
    // No overlap: every sample is answered by one window, once.
    let (out, osize, report) = frame(scene(
        Some(vec![step(
            "overshoot1_pixlrgb_log64",
            dynamic(512, 0),
            PIXLRGB,
            1.0,
        )]),
        4,
    ));
    assert_eq!(size, osize);
    let m = step_report(&report, 0);
    // Not a number: every sample below black. Past 1: every sample shown
    // above 4/9 (0.614 linear); a sample within 1e-4 of it may fall either
    // way in the model's `f32`.
    let nan = plain.iter().filter(|&&v| v < 0.0).count() as u64;
    let surely = plain
        .iter()
        .filter(|&&v| shown(v) > 4.0 / 9.0 + 1e-4)
        .count() as u64;
    let maybe = plain
        .iter()
        .filter(|&&v| shown(v) > 4.0 / 9.0 - 1e-4)
        .count() as u64;
    assert!(
        nan > 100 && surely > 1000,
        "{nan} below black, {surely} past 1"
    );
    assert_eq!(m.non_finite, nan);
    assert!(
        (nan + surely..=nan + maybe).contains(&m.output_clamped),
        "{} clamped, {nan} not numbers and {surely}–{maybe} past 1",
        m.output_clamped
    );
    assert_eq!(
        m.input_clipped,
        plain.iter().filter(|&&v| v.abs() > 64.0).count() as u64
    );
    // Every written sample is a number, inside the curve's range: what was
    // not a number is 0, what was past 1 is the peak.
    assert!(out.iter().all(|v| v.is_finite() && v.abs() <= 64.0));
    for (a, b) in plain.iter().zip(&out) {
        if *a < 0.0 {
            assert_eq!(*b, 0.0, "{a} was answered not a number");
        } else if shown(*a) > 4.0 / 9.0 + 1e-4 {
            assert_eq!(*b, 64.0, "{a} was answered past 1");
        }
    }
    eprintln!(
        "{}×{}: {} answers not numbers, {} clamped in all, {} samples past the peak on the way in",
        size.0, size.1, m.non_finite, m.output_clamped, m.input_clipped
    );
}

// ── E70 (0.21.0): a float file through a PixlRgb chain ───────────────────────

/// A 97 × 61 float TIFF with no profile (so TIFF's assumed sRGB encoding),
/// its samples from below black to about 3.15 encoded (about 16 linear):
/// what an integer file could not hold, both ways out of range.
fn float_tiff() -> Vec<u8> {
    let (w, h) = (97u32, 61u32);
    let n = (w * h) as f32;
    let values: Vec<f32> = (0..w * h)
        .flat_map(|i| {
            let t = i as f32 / n;
            // A checker on the ramp, so a neighbourhood model moves it.
            let checker = ((i % w + i / w) % 2) as f32 * 0.3;
            [0.0f32, 0.05, 0.1].map(|c| -0.25 + 3.0 * t + checker + c)
        })
        .collect();
    let img = Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::F32,
        data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        meta: Meta::default(),
    };
    encode_tiff_float(&img, TiffCompression::Deflate, &Meta::default()).unwrap()
}

/// `tiff` through `steps`, written as `f32` samples in its own encoding.
fn float_file(tiff: Vec<u8>, steps: Option<Vec<EnhanceStep>>, threads: u32) -> ConvertRequest {
    ConvertRequest {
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
        enhance: steps,
        threads,
        ..request(Source::Bytes(tiff), InputFormat::Tiff)
    }
}

#[test]
fn an_identity_step_keeps_a_float_file_above_white_and_below_black() {
    let tiff = float_tiff();
    let (plain, size, _) = frame(float_file(tiff.clone(), None, 4));
    let (kept, ksize, report) = frame(float_file(
        tiff,
        Some(vec![step(
            "identity1_pixlrgb_log64",
            dynamic(64, 8),
            PIXLRGB,
            1.0,
        )]),
        4,
    ));
    assert_eq!(size, ksize);
    let above = plain.iter().filter(|&&v| v > 1.0).count();
    let below = plain.iter().filter(|&&v| v < 0.0).count();
    assert!(
        above > 1000 && below > 100,
        "{above} samples above white, {below} below black"
    );
    // Each sample comes back through the source's curve, the working
    // space's move and the log curve, both ways: within a few `f32` steps.
    let mut worst = 0f32;
    for (a, b) in plain.iter().zip(&kept) {
        let off = (b - a).abs() / (a.abs() + 0.02);
        worst = worst.max(off);
        assert!(off <= 2e-5, "{a} came back {b}");
    }
    eprintln!("identity round trip: worst relative difference {worst:.2e}");
    assert!(kept.iter().all(|v| v.is_finite()));
    assert!(kept.iter().any(|&v| v > 3.0), "nothing above 3 came back");
    let m = step_report(&report, 0);
    assert_eq!(
        (m.input_clipped, m.output_clamped, m.non_finite),
        (0, 0, 0),
        "nothing lies past the peak"
    );
    assert!(report.loss.synthesised);
    assert_eq!(report.depth, Depth::F32);
}

#[test]
fn a_float_file_step_is_identical_whatever_the_request_threads() {
    let tiff = float_tiff();
    let steps = || {
        Some(vec![step(
            "mean3_pixlrgb_log64",
            dynamic(48, 16),
            PIXLRGB,
            0.6,
        )])
    };
    let (plain, _, _) = frame(float_file(tiff.clone(), None, 4));
    let (one, size, _) = frame(float_file(tiff.clone(), steps(), 1));
    let (seven, size7, _) = frame(float_file(tiff, steps(), 7));
    assert_eq!(size, size7);
    assert!(
        one.iter()
            .zip(&seven)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "1 and 7 request threads differ"
    );
    // The model did something (the checker is smoothed), and what it made
    // still lies above white and below black.
    let moved = plain
        .iter()
        .zip(&one)
        .filter(|(a, b)| (**a - **b).abs() > 1e-3)
        .count();
    assert!(moved > plain.len() / 4, "{moved} samples moved");
    assert!(one.iter().all(|v| v.is_finite()));
    assert!(one.iter().any(|&v| v > 1.0) && one.iter().any(|&v| v < 0.0));
}

#[test]
fn a_region_of_a_float_file_step_is_the_full_render_cut() {
    // The model's reach on a float source: the Enhance node's reach is
    // Whole, so a region renders the whole chain and is cut, and its
    // samples are the full render's, bit for bit.
    let tiff = float_tiff();
    let steps = || {
        Some(vec![
            step("mean3_pixlrgb_log64", dynamic(32, 8), PIXLRGB, 0.6),
            step("identity1_pixlrgb_log64", dynamic(32, 8), PIXLRGB, 1.0),
        ])
    };
    let (full, (w, _), whole) = frame(float_file(tiff.clone(), steps(), 4));
    for region in [
        Region {
            x: 41,
            y: 23,
            width: 30,
            height: 20,
            margin: 0,
        },
        // A corner: the frame's own edge on two sides.
        Region {
            x: 0,
            y: 0,
            width: 17,
            height: 13,
            margin: 0,
        },
    ] {
        let (cut, (rw, rh), part) = frame(ConvertRequest {
            region: Some(region),
            ..float_file(tiff.clone(), steps(), 4)
        });
        assert_eq!((rw, rh), (region.width as usize, region.height as usize));
        for y in 0..rh {
            let at = ((region.y as usize + y) * w + region.x as usize) * 3;
            assert!(
                full[at..at + rw * 3]
                    .iter()
                    .zip(&cut[y * rw * 3..(y + 1) * rw * 3])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{region:?}: row {y} is not the full render's"
            );
        }
        // The Enhance node's reach is Whole (docs/engine/enhance-ai.md):
        // the chain makes the whole output and the render cuts the
        // region, so every window ran at both steps and the tiles
        // counts are the whole run's. The samples above are the full
        // render's, cut.
        let (part_tiles, whole_tiles) = (step_report(&part, 0).tiles, step_report(&whole, 0).tiles);
        assert_eq!(
            part_tiles, whole_tiles,
            "{region:?}: {part_tiles} tiles of {whole_tiles}"
        );
    }
}

/// Playroom's path: a RAW's Scene frame written as a float TIFF, then the
/// step run on that file, is the step run on the Scene develop itself — to
/// what the TIFF's profile (its matrix in `s15Fixed16`) moves.
#[test]
fn a_scene_frame_through_a_float_tiff_is_the_scene_step() {
    let steps = || {
        Some(vec![step(
            "mean3_pixlrgb_log64",
            dynamic(96, 16),
            PIXLRGB,
            0.6,
        )])
    };
    let written = convert(ConvertRequest {
        encode: Encode::Tiff {
            compression: TiffCompression::Deflate,
        },
        ..scene(None, 4)
    })
    .expect("the Scene frame as a float TIFF");
    assert_eq!(written.depth, Depth::F32);
    let tiff = written.output.expect("the TIFF's bytes");
    let (direct, size, _) = frame(scene(steps(), 4));
    let (through, tsize, report) = frame(float_file(tiff, steps(), 4));
    assert_eq!(size, tsize);
    let mut worst = 0f32;
    for (a, b) in direct.iter().zip(&through) {
        let off = (a - b).abs() / a.abs().max(1.0);
        worst = worst.max(off);
        assert!(off <= 2e-4, "{a} through the TIFF is {b}");
    }
    assert!(through.iter().any(|&v| v > 1.0) && through.iter().any(|&v| v < 0.0));
    eprintln!(
        "{}×{}: worst difference {worst:.2e}, {} tiles",
        size.0,
        size.1,
        step_report(&report, 0).tiles
    );
}

#[test]
fn every_float_file_refusal_names_its_field() {
    let tiling = dynamic(64, 8);
    let pixlrgb = || step("identity1_pixlrgb_log64", tiling, PIXLRGB, 1.0);
    for (steps, field) in [
        (
            vec![step("identity1_nchw_f32", tiling, ModelSpace::Srgb, 1.0)],
            "enhance[0].model_space",
        ),
        (
            vec![
                pixlrgb(),
                step("identity1_nchw_f32", tiling, ModelSpace::Srgb, 1.0),
            ],
            "enhance[1].model_space",
        ),
        (
            vec![pixlrgb(), EnhanceStep::Upscale(upscaler(ModelSpace::Srgb))],
            "enhance[1]",
        ),
    ] {
        assert_eq!(
            refused(convert(float_file(float_tiff(), Some(steps), 4))),
            field
        );
    }
    // No upscaling model takes one, as the resampler either.
    assert_eq!(
        refused(convert(ConvertRequest {
            resize: Resize::Scale { factor: 2.0 },
            resampler: Resampler::Ai,
            upscaler: Some(upscaler(ModelSpace::Srgb)),
            ..float_file(float_tiff(), None, 4)
        })),
        "resampler"
    );
}
