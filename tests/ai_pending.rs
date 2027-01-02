//! The roster's `pending` models (Pass 91), run through the engine on the
//! test photograph beside the shipped model each could replace, by the refs
//! `tests/models/roster.json` carries for both: quality against the
//! truth, the model's time, the file's size. Each prints its rows of the
//! comparison table and asserts the model does
//! what it is for.
//!
//! NAFNet SIDD and SPAN are PIXL's exports (`tests/models/export/`)
//! on `models-r1`; BiRefNet lite and Depth Anything
//! V2 S come from their authors' pinned URLs. `tests/models/fetch.sh` fetches
//! all four as it fetches the other models, so these tests run with the
//! rest, and a missing file fails them:
//!
//! ```sh
//! cargo test --profile ci --features enhance --test ai_pending -- --nocapture
//! ```

#![cfg(feature = "enhance")]

use pixl_engine::graph::Placement;
use pixl_engine::graph::Value as GraphValue;
use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::framing::Framing as FramingNode;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::prompt_segment::PromptSegment;
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value, json};
use std::path::PathBuf;

#[path = "common/convert.rs"]
mod harness;
use harness::{EnhanceStepReport, convert, decode_any, decode_png, encode_pixels};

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

#[derive(Clone)]
struct PromptEmbeddingRequest {
    source: Source,
    input: InputFormat,
    raw: Option<RawMode>,
    gain_map: Option<GainMapMode>,
    orientation: Orientation,
    lens: Option<LensCorrection>,
    encoder: PromptEncoder,
    guide: bool,
    threads: u32,
    limits: Option<Limits>,
    sessions: Vec<Arc<ModelSession>>,
    cancel: Option<Arc<CancelToken>>,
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

fn prompt_embedding(r: PromptEmbeddingRequest) -> Result<Arc<PromptEmbedding>, PixlError> {
    let PromptEmbeddingRequest {
        source,
        input,
        raw,
        gain_map,
        orientation,
        lens,
        encoder,
        guide,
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
        "prompt embedding",
    )?;
    let analysis = add_node(
        &mut nodes,
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysis {
            analysis: ImageAnalysisKind::PromptEmbedding { encoder, guide },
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
        GraphValue::Measurement(m) => {
            Arc::clone(m)
                .downcast::<PromptEmbedding>()
                .map_err(|_| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not PromptEmbedding".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("the analysis output is {other:?}, not a Measurement"),
        }),
    }
}

struct EmbeddingPlugin(Arc<PromptEmbedding>);

impl PluginOp for EmbeddingPlugin {
    fn build(&self, _params: &serde_json::Value) -> Result<Arc<dyn Op>, PixlError> {
        Ok(Arc::new(EmbeddingOp(self.0.clone())))
    }
}

struct EmbeddingOp(Arc<PromptEmbedding>);

impl Op for EmbeddingOp {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Measurement
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<GraphValue, PixlError> {
        Ok(GraphValue::Measurement(
            self.0.clone() as Arc<dyn std::any::Any + Send + Sync>
        ))
    }
}

fn segment_prompt(r: PromptSegmentRequest) -> Result<PromptSegmentReport, PixlError> {
    let PromptSegmentRequest {
        embedding,
        decoder,
        prompt,
        candidates,
        activation,
        upsample,
        bounds_at,
        png,
        threads,
        sessions,
        plane_longest,
        cancel,
    } = r;
    let Some(embedding) = embedding else {
        return Err(PixlError::InvalidRequest {
            field: "embedding".into(),
            detail: "a decode needs the embedding prompt_embedding made of the frame".into(),
        });
    };
    if cancel.as_ref().is_some_and(|t| t.is_cancelled()) {
        return Err(PixlError::Cancelled {
            stage: "model".into(),
        });
    }
    let mut nodes = Vec::new();
    let embed_uid = add_node(
        &mut nodes,
        "embedding",
        NodeKind::Plugin(PluginNode {
            id: "embedding".into(),
            params: serde_json::json!({}),
        }),
        &[],
    );
    let request = PromptSegmentRequest {
        embedding: None,
        decoder,
        prompt,
        candidates,
        activation,
        upsample,
        bounds_at,
        png,
        threads,
        sessions: Vec::new(),
        plane_longest,
        cancel: None,
    };
    let seg = add_node(
        &mut nodes,
        "prompt_segment",
        NodeKind::PromptSegment(PromptSegment { request }),
        &[("embedding", embed_uid)],
    );
    let graph = Graph {
        nodes,
        outputs: vec![Output {
            name: "result".into(),
            from: seg,
        }],
    };
    let mut plugins: HashMap<String, Arc<dyn PluginOp>> = HashMap::new();
    plugins.insert(
        "embedding".into(),
        Arc::new(EmbeddingPlugin(embedding)) as Arc<dyn PluginOp>,
    );
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["result".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel,
        cache: None,
        resources: resources(HashMap::new(), sessions, plugins),
    })
    .map_err(|e| bare(e, "model"))?;
    match &report.outputs[0].1 {
        GraphValue::Measurement(m) => {
            m.downcast_ref::<PromptSegmentReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not PromptSegmentReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("the analysis output is {other:?}, not a Measurement"),
        }),
    }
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
        GraphValue::Measurement(m) => {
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

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn asset(name: &str) -> String {
    let path = repo("tests/models").join(name);
    assert!(
        path.exists(),
        "missing {}: a shipped model comes from tests/models/fetch.sh, a pending one from its script in tests/models/export/",
        path.display()
    );
    path.to_string_lossy().into_owned()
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

/// The roster entry `id`, from `models`, `pending` or `on_demand`.
fn entry(id: &str) -> Value {
    let roster: Value =
        serde_json::from_str(&std::fs::read_to_string(repo("tests/models/roster.json")).unwrap())
            .unwrap();
    ["models", "pending", "on_demand"]
        .iter()
        .flat_map(|l| roster[*l].as_array().unwrap().clone())
        .find(|m| m["id"] == id)
        .unwrap_or_else(|| panic!("no roster entry {id}"))
}

/// `value` with every `{"$file": name}` made the file's path here and every
/// `{"$host": key}` a test host's value, as `index.js`'s `ref()` fills them.
fn fill(value: &Value, host: &Value) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$file") => {
            json!(asset(map["$file"].as_str().unwrap()))
        }
        Value::Object(map) if map.len() == 1 && map.contains_key("$host") => {
            host[map["$host"].as_str().unwrap()].clone()
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), fill(v, host)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(|v| fill(v, host)).collect()),
        other => other.clone(),
    }
}

/// The entry's ref as the engine's type, filled; `noise` is DRUNet's σ.
fn reference<T: serde::de::DeserializeOwned>(id: &str, noise: f32) -> T {
    reference_with(id, json!({ "Stated": { "value": noise } }))
}

/// The same, with DRUNet's σ plane as any `ConditionValue`.
fn reference_with<T: serde::de::DeserializeOwned>(id: &str, noise: Value) -> T {
    let host = json!({
        "runtime_library": runtime_library(),
        "provider": "Cpu",
        "session": { "threads": 8, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] },
        "noise": noise,
        "quality": { "Stated": { "value": 0.8 } },
    });
    serde_json::from_value(fill(&entry(id)["ref"], &host))
        .unwrap_or_else(|e| panic!("{id}'s ref: {e}"))
}

/// The entry's files together, in MB.
fn megabytes(id: &str) -> f64 {
    entry(id)["files"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f.get("support").is_none())
        .map(|f| {
            std::fs::metadata(asset(f["name"].as_str().unwrap()))
                .unwrap()
                .len() as f64
        })
        .sum::<f64>()
        / 1e6
}

// ── Pictures ─────────────────────────────────────────────────────────────────

const JPEG: &str = "tests/images/jpeg_test.jpeg"; // 6000×4000, Display P3

/// Where the test windows sit in the photograph (as `tests/ai_exported.rs`):
/// the most detailed, a median one, a flat sky.
const WINDOWS: [(&str, (usize, usize)); 3] = [
    ("detailed", (3500, 1200)),
    ("median", (3500, 3200)),
    ("sky", (2400, 200)),
];

fn decode(bytes: &[u8], input: InputFormat) -> Image {
    decode_any(input, bytes).unwrap()
}

fn photo() -> Image {
    decode(&std::fs::read(repo(JPEG)).unwrap(), InputFormat::Jpeg)
}

/// A `w`×`h` 8-bit window of `src` at `(x0, y0)`, no colour description.
fn window(src: &Image, (x0, y0): (usize, usize), w: usize, h: usize) -> Image {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in y0..y0 + h {
        let row = (y * src.width as usize + x0) * 3;
        data.extend_from_slice(&src.data[row..row + w * 3]);
    }
    Image {
        width: w as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    }
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn png_of(img: &Image) -> Vec<u8> {
    encode_pixels(img, &png_encode(), &img.meta).unwrap()
}

fn psnr(a: &Image, b: &Image) -> f64 {
    assert_eq!(
        (a.width, a.height, a.data.len()),
        (b.width, b.height, b.data.len())
    );
    let mse = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum::<f64>()
        / a.data.len() as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

/// `img` with Gaussian noise of σ `sigma` codes (seeded, Box–Muller),
/// stored as 8 bits.
fn noisy(img: &Image, sigma: f64, seed: u64) -> Image {
    let mut z = seed | 1;
    let mut uniform = || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let data = img
        .data
        .iter()
        .map(|&v| {
            let g = (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos();
            (v as f64 + sigma * g).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    Image {
        data,
        meta: Default::default(),
        ..*img
    }
}

fn request(source: Vec<u8>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(source),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        encode: png_encode(),
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 8,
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

/// `img` through one enhance step: the result and the model's time.
fn enhanced(img: &Image, step: EnhanceStep) -> (Image, u64) {
    let report = convert(ConvertRequest {
        enhance: Some(vec![step]),
        ..request(png_of(img))
    })
    .expect("the enhance step");
    let ms = match &report.enhance[0] {
        EnhanceStepReport::Model(m) | EnhanceStepReport::Upscale(m) => m.model_ms,
        EnhanceStepReport::JpegReconstruct(_) => 0,
    };
    (
        decode(report.output.as_deref().unwrap(), InputFormat::Png),
        ms,
    )
}

/// `img` resized to `w`×`h` with Lanczos3.
fn resized(img: &Image, w: u32, h: u32) -> Image {
    let report = convert(ConvertRequest {
        resize: Resize::Exact {
            width: w,
            height: h,
        },
        ..request(png_of(img))
    })
    .unwrap();
    decode(report.output.as_deref().unwrap(), InputFormat::Png)
}

// ── Denoise: NAFNet SIDD against DRUNet ──────────────────────────────────────

/// SCUNet was a third column until it was retired (2026-10-07, too
/// slow to ship; kept as a distillation teacher):
/// 28.92 / 31.27 / 45.22 dB (detailed / median / sky) against NAFNet SIDD's
/// 25.25 / 27.54 / 34.66 and DRUNet's 29.81 / 32.18 / 39.16.
#[test]
fn nafnet_sidd_against_drunet_on_gaussian_noise() {
    let src = photo();
    let sigma = 25.0;
    eprintln!("| window | noisy | NAFNet SIDD | DRUNet (told σ) | ms: NAFNet / DRUNet |");
    for (i, (name, at)) in WINDOWS.iter().enumerate() {
        let clean = window(&src, *at, 512, 384);
        let dirty = noisy(&clean, sigma, 7 + i as u64);
        let run = |id: &str| {
            enhanced(
                &dirty,
                EnhanceStep::Model(reference(id, (sigma / 255.0) as f32)),
            )
        };
        let (nafnet, t_n) = run("nafnet-sidd-w32");
        let (drunet, t_d) = run("drunet-color");
        let p0 = psnr(&dirty, &clean);
        let (pn, pd) = (psnr(&nafnet, &clean), psnr(&drunet, &clean));
        eprintln!("| {name} | {p0:.2} dB | {pn:.2} | {pd:.2} | {t_n} / {t_d} |");
        assert!(pn > p0 + 1.0, "{name}: NAFNet {pn} against noisy {p0}");
    }
    eprintln!(
        "files: NAFNet SIDD {:.1} MB, DRUNet {:.1} MB",
        megabytes("nafnet-sidd-w32"),
        megabytes("drunet-color")
    );
}

/// The PNGs an LMDB database's file holds, in file order (each value
/// stored whole: from its signature to the end of its IEND chunk).
fn pngs_in(path: &std::path::Path) -> Vec<Vec<u8>> {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|_| panic!("missing {}: run tests/noise/fetch.sh", path.display()));
    let (sig, end) = (b"\x89PNG\r\n\x1a\n", b"IEND");
    let find = |from: usize, pat: &[u8]| {
        bytes[from..]
            .windows(pat.len())
            .position(|w| w == pat)
            .map(|i| i + from)
    };
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(i) = find(at, sig) {
        let j = find(i, end).expect("a PNG without its IEND") + 8;
        out.push(bytes[i..j].to_vec());
        at = j;
    }
    out
}

/// Real noise (2026-10-04: "Only SIDD's validation set"): SIDD's
/// sRGB validation blocks (`tests/noise/`), noisy and ground truth, through
/// each denoiser by its roster ref. DRUNet measures its σ (gain 1/0.75, as
/// the roster's tests do), since the noise is not stated. NAFNet SIDD was
/// trained on SIDD, so this is its best case. Every tenth block by default
/// (128 of 1280); `PIXL_SIDD_ALL=1` takes all of them.
///
/// SCUNet was a third column until it was retired (2026-10-07, too
/// slow to ship; kept as a distillation teacher):
/// 35.43 dB in 872 ms a block, against NAFNet SIDD's 39.98 dB in 83 ms
/// (noisy 23.77 dB).
#[test]
#[ignore = "a measurement, by hand: sh tests/noise/fetch.sh first"]
fn the_denoisers_on_sidds_real_noise() {
    let dir = repo("tests/noise");
    let (noisy, truth) = (
        pngs_in(&dir.join("sidd_val_noisy.mdb")),
        pngs_in(&dir.join("sidd_val_gt.mdb")),
    );
    assert_eq!((noisy.len(), truth.len()), (1280, 1280));
    // File order is the keys' string order; block n is at its rank there.
    let mut names: Vec<String> = (0..1280)
        .map(|n| format!("ValidationBlocksSrgb_{n}"))
        .collect();
    let numbered = names.clone();
    names.sort();
    let at = |n: usize| names.iter().position(|k| *k == numbered[n]).unwrap();
    let step = if std::env::var("PIXL_SIDD_ALL").is_ok() {
        1
    } else {
        10
    };
    let models: [(&str, Value); 2] = [
        ("nafnet-sidd-w32", Value::Null),
        (
            "drunet-color",
            json!({ "MeasuredNoise": { "gain": 1.0 / 0.75 } }),
        ),
    ];
    let (mut before, mut sums, mut ms, mut blocks) = (0f64, [0f64; 2], [0u64; 2], 0usize);
    for n in (0..1280).step_by(step) {
        let i = at(n);
        let (dirty, clean) = (
            decode(&noisy[i], InputFormat::Png),
            decode(&truth[i], InputFormat::Png),
        );
        before += psnr(&dirty, &clean);
        for (k, (id, noise)) in models.iter().enumerate() {
            let step = EnhanceStep::Model(if noise.is_null() {
                reference(id, 0.0)
            } else {
                reference_with(id, noise.clone())
            });
            let (out, t) = enhanced(&dirty, step);
            sums[k] += psnr(&out, &clean);
            ms[k] += t;
        }
        blocks += 1;
    }
    let b = blocks as f64;
    eprintln!("SIDD sRGB validation, {blocks} blocks of 256²: mean PSNR, mean model ms");
    eprintln!("| noisy | NAFNet SIDD | DRUNet (measured σ) |");
    eprintln!(
        "| {:.2} dB | {:.2} dB, {} ms | {:.2} dB, {} ms |",
        before / b,
        sums[0] / b,
        ms[0] / blocks as u64,
        sums[1] / b,
        ms[1] / blocks as u64
    );
    assert!(
        sums[0] / b > before / b + 3.0,
        "NAFNet SIDD on its own domain"
    );
}

// ── Denoise on PIXL's own RAWs (Pass 95a) ────────────────────────────────────

/// A developed 16-bit PNG as RGB values in `0..=1`.
struct Plane3 {
    w: usize,
    h: usize,
    v: Vec<f64>,
}

impl Plane3 {
    fn of(img: &Image) -> Plane3 {
        assert_eq!(img.channels, 3, "RGB");
        let v = match img.depth {
            Depth::Sixteen => img
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_ne_bytes([c[0], c[1]]) as f64 / 65535.0)
                .collect(),
            Depth::Eight => img.data.iter().map(|&b| b as f64 / 255.0).collect(),
            _ => panic!("a 8- or 16-bit picture"),
        };
        Plane3 {
            w: img.width as usize,
            h: img.height as usize,
            v,
        }
    }

    fn crop(&self, x0: usize, y0: usize, w: usize, h: usize) -> Plane3 {
        let mut v = Vec::with_capacity(w * h * 3);
        for y in y0..y0 + h {
            let at = (y * self.w + x0) * 3;
            v.extend_from_slice(&self.v[at..at + w * 3]);
        }
        Plane3 { w, h, v }
    }

    /// As a 16-bit image, no colour description: what the denoisers see.
    fn image(&self) -> Image {
        Image {
            width: self.w as u32,
            height: self.h as u32,
            channels: 3,
            depth: Depth::Sixteen,
            data: self
                .v
                .iter()
                .flat_map(|&x| ((x.clamp(0.0, 1.0) * 65535.0).round() as u16).to_ne_bytes())
                .collect(),
            meta: Default::default(),
        }
    }

    fn clone_plane(&self) -> Plane3 {
        Plane3 {
            w: self.w,
            h: self.h,
            v: self.v.clone(),
        }
    }

    /// BT.709 luminance.
    fn luma(&self) -> Vec<f64> {
        self.v
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
            .collect()
    }
}

/// `img` through one enhance step at 16 bits: the result and the model's time.
fn enhanced16(img: &Image, step: EnhanceStep) -> (Image, u64) {
    let mut req = request(png_of(img));
    req.pixel.depth = Some(Depth::Sixteen);
    req.enhance = Some(vec![step]);
    let report = convert(req).expect("the enhance step");
    let ms = match &report.enhance[0] {
        EnhanceStepReport::Model(m) | EnhanceStepReport::Upscale(m) => m.model_ms,
        EnhanceStepReport::JpegReconstruct(_) => 0,
    };
    (
        decode(report.output.as_deref().unwrap(), InputFormat::Png),
        ms,
    )
}

/// A separable blur of a `w`×`h` plane by `kernel` (odd length), edges clamped.
fn blur(p: &[f64], w: usize, h: usize, kernel: &[f64]) -> Vec<f64> {
    let r = kernel.len() / 2;
    let mut t = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            t[y * w + x] = kernel
                .iter()
                .enumerate()
                .map(|(i, k)| k * p[y * w + (x + i).saturating_sub(r).min(w - 1)])
                .sum();
        }
    }
    let mut o = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            o[y * w + x] = kernel
                .iter()
                .enumerate()
                .map(|(i, k)| k * t[(y + i).saturating_sub(r).min(h - 1) * w + x])
                .sum();
        }
    }
    o
}

fn gaussian(sigma: f64, len: usize) -> Vec<f64> {
    let r = (len / 2) as f64;
    let k: Vec<f64> = (0..len)
        .map(|i| (-((i as f64 - r).powi(2)) / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f64 = k.iter().sum();
    k.into_iter().map(|x| x / s).collect()
}

/// SSIM on luminance (Wang et al.: an 11-tap Gaussian of σ 1.5, K 0.01 and
/// 0.03, values in `0..=1`), the mean over the plane.
fn ssim(a: &[f64], b: &[f64], w: usize, h: usize) -> f64 {
    let g = gaussian(1.5, 11);
    let (c1, c2) = (0.01f64.powi(2), 0.03f64.powi(2));
    let prod = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).collect::<Vec<_>>();
    let (ma, mb) = (blur(a, w, h, &g), blur(b, w, h, &g));
    let (saa, sbb, sab) = (
        blur(&prod(a, a), w, h, &g),
        blur(&prod(b, b), w, h, &g),
        blur(&prod(a, b), w, h, &g),
    );
    (0..w * h)
        .map(|i| {
            let (va, vb, cov) = (
                saa[i] - ma[i] * ma[i],
                sbb[i] - mb[i] * mb[i],
                sab[i] - ma[i] * mb[i],
            );
            ((2.0 * ma[i] * mb[i] + c1) * (2.0 * cov + c2))
                / ((ma[i] * ma[i] + mb[i] * mb[i] + c1) * (va + vb + c2))
        })
        .sum::<f64>()
        / (w * h) as f64
}

/// RawNIND's frames carry no alignment or gain: the noisy crop's best
/// integer shift of the ground truth within ±4 px, and per channel the line
/// `a·noisy + b` that fits the truth, both on 8×8 block means (so the noise
/// averages out). Returns the truth crop at that shift and the fit.
fn matched(
    noisy: &Plane3,
    truth: &Plane3,
    (x0, y0): (usize, usize),
    n: usize,
) -> (Plane3, [(f64, f64); 3]) {
    let means = |p: &Plane3| -> Vec<[f64; 3]> {
        let mut m = Vec::new();
        for by in (0..p.h).step_by(8) {
            for bx in (0..p.w).step_by(8) {
                let mut s = [0.0; 3];
                for y in by..by + 8 {
                    for x in bx..bx + 8 {
                        let at = (y * p.w + x) * 3;
                        for (sc, v) in s.iter_mut().zip(&p.v[at..at + 3]) {
                            *sc += v / 64.0;
                        }
                    }
                }
                m.push(s);
            }
        }
        m
    };
    let mn = means(noisy);
    let mut best = (f64::INFINITY, 0usize, 0usize, [(1.0, 0.0); 3]);
    for dy in 0..=8 {
        for dx in 0..=8 {
            let t = truth.crop(x0 + dx - 4, y0 + dy - 4, n, n);
            let mt = means(&t);
            let mut fit = [(1.0, 0.0); 3];
            for c in 0..3 {
                let k = mn.len() as f64;
                let (sx, sy) = (
                    mn.iter().map(|m| m[c]).sum::<f64>(),
                    mt.iter().map(|m| m[c]).sum::<f64>(),
                );
                let sxx: f64 = mn.iter().map(|m| m[c] * m[c]).sum();
                let sxy: f64 = mn.iter().zip(&mt).map(|(a, b)| a[c] * b[c]).sum();
                let a = (k * sxy - sx * sy) / (k * sxx - sx * sx);
                let b = (sy - a * sx) / k;
                fit[c] = (a, b);
            }
            // The fit is made on the block means, the shift judged on
            // full-resolution luminance.
            let lt = t.luma();
            let fy = |i: usize| {
                let p = &noisy.v[i * 3..i * 3 + 3];
                0.2126 * (fit[0].0 * p[0] + fit[0].1)
                    + 0.7152 * (fit[1].0 * p[1] + fit[1].1)
                    + 0.0722 * (fit[2].0 * p[2] + fit[2].1)
            };
            let e: f64 = (0..n * n).map(|i| (fy(i) - lt[i]).powi(2)).sum();
            if e < best.0 {
                best = (e, dx, dy, fit);
            }
        }
    }
    let (_, dx, dy, fit) = best;
    (truth.crop(x0 + dx - 4, y0 + dy - 4, n, n), fit)
}

fn fitted(p: &Plane3, fit: &[(f64, f64); 3]) -> Plane3 {
    Plane3 {
        w: p.w,
        h: p.h,
        v: p.v
            .iter()
            .enumerate()
            .map(|(i, &x)| (fit[i % 3].0 * x + fit[i % 3].1).clamp(0.0, 1.0))
            .collect(),
    }
}

fn psnr1(a: &Plane3, b: &Plane3) -> f64 {
    let mse =
        a.v.iter()
            .zip(&b.v)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            / a.v.len() as f64;
    10.0 * (1.0 / mse).log10()
}

/// No reference (private CR2s): on luminance in 8-bit codes, 16×16
/// tiles of the input. Flat tiles are the 10 % with the least structure (a
/// 5×5 box blur's gradient), textured the 10 % with the most. Noise: the
/// median over flat tiles of 1.4826·MAD of the high-pass (the picture less
/// its 5×5 blur). Detail: over textured tiles, the output's mean 3×3-blurred
/// gradient against the input's.
struct Tiles {
    flat: Vec<usize>,
    textured: Vec<usize>,
}

fn grad(p: &[f64], w: usize, h: usize, x: usize, y: usize) -> f64 {
    let at = |x: usize, y: usize| p[y.min(h - 1) * w + x.min(w - 1)];
    (at(x + 1, y) - at(x, y)).abs() + (at(x, y + 1) - at(x, y)).abs()
}

fn tiles(y: &[f64], w: usize, h: usize) -> Tiles {
    let b = blur(y, w, h, &[0.2; 5]);
    let mut score: Vec<(f64, usize)> = (0..(h / 16) * (w / 16))
        .map(|t| {
            let (tx, ty) = ((t % (w / 16)) * 16, (t / (w / 16)) * 16);
            let mut g = 0.0;
            for yy in ty..ty + 16 {
                for xx in tx..tx + 16 {
                    g += grad(&b, w, h, xx, yy);
                }
            }
            (g, t)
        })
        .collect();
    score.sort_by(|a, b| a.0.total_cmp(&b.0));
    let k = (score.len() / 10).max(1);
    Tiles {
        flat: score[..k].iter().map(|s| s.1).collect(),
        textured: score[score.len() - k..].iter().map(|s| s.1).collect(),
    }
}

fn tile_noise(y: &[f64], w: usize, h: usize, t: &Tiles) -> f64 {
    let b = blur(y, w, h, &[0.2; 5]);
    let mut per: Vec<f64> = t
        .flat
        .iter()
        .map(|&t| {
            let (tx, ty) = ((t % (w / 16)) * 16, (t / (w / 16)) * 16);
            let mut d: Vec<f64> = (ty..ty + 16)
                .flat_map(|yy| (tx..tx + 16).map(move |xx| (yy, xx)))
                .map(|(yy, xx)| (y[yy * w + xx] - b[yy * w + xx]) * 255.0)
                .collect();
            d.sort_by(f64::total_cmp);
            let med = d[d.len() / 2];
            let mut a: Vec<f64> = d.iter().map(|x| (x - med).abs()).collect();
            a.sort_by(f64::total_cmp);
            1.4826 * a[a.len() / 2]
        })
        .collect();
    per.sort_by(f64::total_cmp);
    per[per.len() / 2]
}

fn tile_detail(y: &[f64], w: usize, h: usize, t: &Tiles) -> f64 {
    let b = blur(y, w, h, &[1.0 / 3.0; 3]);
    t.textured
        .iter()
        .map(|&t| {
            let (tx, ty) = ((t % (w / 16)) * 16, (t / (w / 16)) * 16);
            (ty..ty + 16)
                .flat_map(|yy| (tx..tx + 16).map(move |xx| (xx, yy)))
                .map(|(xx, yy)| grad(&b, w, h, xx, yy))
                .sum::<f64>()
        })
        .sum::<f64>()
}

/// Side by side, 8-bit, for review by eye.
fn strip(parts: &[&Plane3]) -> Vec<u8> {
    let (w, h) = (parts[0].w, parts[0].h);
    let mut data = Vec::with_capacity(w * parts.len() * h * 3);
    for y in 0..h {
        for p in parts {
            data.extend(
                p.v[y * w * 3..(y + 1) * w * 3]
                    .iter()
                    .map(|&x| (x.clamp(0.0, 1.0) * 255.0).round() as u8),
            );
        }
    }
    png_of(&Image {
        width: (w * parts.len()) as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    })
}

/// NAFNet SIDD against DRUNet (measured σ) on PIXL's own RAWs,
/// before NAFNet SIDD ships (2026-10-06: SIDD is its training
/// domain). Each RAW developed once (RawMode::Develop to a 16-bit PNG, by
/// the CLI) into `PIXL_PASS95_DEVELOPED`; four 512² crops of each, at 16
/// bits through each model.
/// - RawNIND's Bayer ISO ladders (`<scene>__ISO<n>.png` beside
///   `<scene>__GT.png`, its low-ISO frame): PSNR and luminance SSIM against
///   the ground truth after `matched` (shift within ±4 px, a per-channel
///   line on block means; applied alike to the noisy crop and every output).
/// - Private ISO 3200/6400 CR2s (`owner__<name>.png`), no reference:
///   flat-tile noise and textured-tile detail (`Tiles`).
///
/// With `PIXL_EYE_REVIEW` set, side-by-side strips (input, NAFNet SIDD,
/// DRUNet; RawNIND's with the truth last) are written there.
///
/// SCUNet was a third column until it was retired (2026-10-07, too
/// slow to ship; kept as a distillation teacher):
/// RawNIND Bayer PSNR / SSIM 36.02 / 0.920, 34.46 / 0.889, 34.32 / 0.896 and
/// 32.48 / 0.876 at ISO 1600, 3200, 6400 and 12800, against NAFNet SIDD's
/// 35.50 / 0.924, 33.53 / 0.893, 32.53 / 0.891 and 30.44 / 0.871, at 11.7×
/// its time (5,640 against 481 ms a 512² crop).
#[test]
#[ignore = "a measurement, by hand: the RAWs are outside the repository"]
fn the_denoisers_on_our_raws() {
    let dir = PathBuf::from(
        std::env::var("PIXL_PASS95_DEVELOPED").expect("PIXL_PASS95_DEVELOPED: the developed PNGs"),
    );
    let review = std::env::var("PIXL_EYE_REVIEW").ok().map(PathBuf::from);
    let models: [(&str, Value); 2] = [
        ("nafnet-sidd-w32", Value::Null),
        (
            "drunet-color",
            json!({ "MeasuredNoise": { "gain": 1.0 / 0.75 } }),
        ),
    ];
    let step = |k: usize| {
        let (id, noise) = &models[k];
        EnhanceStep::Model(if noise.is_null() {
            reference(id, 0.0)
        } else {
            reference_with(id, noise.clone())
        })
    };
    let n = 512;
    let spots = [(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)];
    let at = |p: &Plane3, (fx, fy): (f64, f64)| {
        (
            ((p.w as f64 * fx) as usize)
                .saturating_sub(n / 2)
                .clamp(8, p.w - n - 8),
            ((p.h as f64 * fy) as usize)
                .saturating_sub(n / 2)
                .clamp(8, p.h - n - 8),
        )
    };
    let load = |name: &str| {
        Plane3::of(&decode(
            &std::fs::read(dir.join(name)).unwrap(),
            InputFormat::Png,
        ))
    };
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|f| f.ends_with(".png"))
        .collect();
    names.sort();

    // RawNIND.
    eprintln!("| scene | ISO | noisy dB / SSIM | NAFNet SIDD | DRUNet (measured σ) |");
    // [ISO bucket][model + 1] → (PSNR sum, SSIM sum, count); bucket by ISO.
    let mut by_iso: std::collections::BTreeMap<u32, [(f64, f64, usize); 3]> = Default::default();
    let mut ms = [0u64; 2];
    let mut crops = 0u64;
    for gt in names.iter().filter(|f| f.ends_with("__GT.png")) {
        let scene = gt.trim_end_matches("__GT.png");
        let truth = load(gt);
        for noisy_name in names
            .iter()
            .filter(|f| f.starts_with(&format!("{scene}__ISO")))
        {
            let iso: u32 = noisy_name[scene.len() + 5..]
                .trim_end_matches(".png")
                .trim_end_matches(|c: char| !c.is_ascii_digit())
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .parse()
                .unwrap();
            let noisy = load(noisy_name);
            assert_eq!(
                (noisy.w, noisy.h),
                (truth.w, truth.h),
                "{noisy_name}: the truth's size"
            );
            let row = by_iso.entry(iso).or_default();
            let mut line = [(0f64, 0f64); 3];
            for (s, spot) in spots.iter().enumerate() {
                let (x0, y0) = at(&noisy, *spot);
                let input = noisy.crop(x0, y0, n, n);
                let (t, fit) = matched(&input, &truth, (x0, y0), n);
                let lt = t.luma();
                let mut outs = vec![fitted(&input, &fit)];
                for (k, m) in ms.iter_mut().enumerate() {
                    let (out, time) = enhanced16(&input.image(), step(k));
                    *m += time;
                    outs.push(fitted(&Plane3::of(&out), &fit));
                }
                crops += 1;
                for (k, o) in outs.iter().enumerate() {
                    let (p, q) = (psnr1(o, &t), ssim(&o.luma(), &lt, n, n));
                    row[k].0 += p;
                    row[k].1 += q;
                    row[k].2 += 1;
                    line[k].0 += p / 4.0;
                    line[k].1 += q / 4.0;
                }
                if let (Some(r), 0) = (&review, s) {
                    let parts: Vec<&Plane3> = outs.iter().chain([&t]).collect();
                    std::fs::write(
                        r.join(format!("{}.png", noisy_name.trim_end_matches(".png"))),
                        strip(&parts),
                    )
                    .unwrap();
                }
            }
            eprintln!(
                "| {scene} | {iso} | {:.2} / {:.4} | {:.2} / {:.4} | {:.2} / {:.4} |",
                line[0].0, line[0].1, line[1].0, line[1].1, line[2].0, line[2].1
            );
        }
    }
    eprintln!("\nRawNIND Bayer, the mean over scenes and crops: PSNR dB / luminance SSIM");
    eprintln!("| ISO | crops | noisy | NAFNet SIDD | DRUNet (measured σ) |");
    for (iso, row) in &by_iso {
        let c = row[0].2 as f64;
        eprintln!(
            "| {iso} | {} | {:.2} / {:.4} | {:.2} / {:.4} | {:.2} / {:.4} |",
            row[0].2,
            row[0].0 / c,
            row[0].1 / c,
            row[1].0 / c,
            row[1].1 / c,
            row[2].0 / c,
            row[2].1 / c
        );
    }

    // Private CR2s.
    eprintln!(
        "\nPrivate CR2s, no reference: flat-tile noise σ (8-bit codes) / textured-tile detail kept (output against input)"
    );
    eprintln!("| photograph | crop | input σ | NAFNet SIDD | DRUNet (measured σ) |");
    for name in names.iter().filter(|f| f.starts_with("owner__")) {
        let frame = load(name);
        for (s, spot) in spots.iter().enumerate() {
            let (x0, y0) = at(&frame, *spot);
            let input = frame.crop(x0, y0, n, n);
            let yi = input.luma();
            let t = tiles(&yi, n, n);
            let (si, di) = (tile_noise(&yi, n, n, &t), tile_detail(&yi, n, n, &t));
            let mut outs = vec![input.clone_plane()];
            let mut cells = Vec::new();
            for (k, m) in ms.iter_mut().enumerate() {
                let (out, time) = enhanced16(&input.image(), step(k));
                *m += time;
                let o = Plane3::of(&out);
                let yo = o.luma();
                cells.push(format!(
                    "{:.2} / {:.2}",
                    tile_noise(&yo, n, n, &t),
                    tile_detail(&yo, n, n, &t) / di
                ));
                outs.push(o);
            }
            crops += 1;
            eprintln!(
                "| {} | {s} | {si:.2} | {} |",
                name.trim_start_matches("owner__").trim_end_matches(".png"),
                cells.join(" | ")
            );
            if let Some(r) = &review {
                let parts: Vec<&Plane3> = outs.iter().collect();
                std::fs::write(
                    r.join(format!("{}__{s}.png", name.trim_end_matches(".png"))),
                    strip(&parts),
                )
                .unwrap();
            }
        }
    }
    eprintln!(
        "\nmodel ms per 512² crop (mean): NAFNet SIDD {}, DRUNet {}",
        ms[0] / crops,
        ms[1] / crops
    );
    assert!(!by_iso.is_empty(), "RawNIND's developed frames are there");
}

// ── Upscale: SPAN against Real-ESRGAN ────────────────────────────────────────

/// An 8-bit RGB image's BT.709 luminance on its codes, `0..=1`, for `ssim`.
fn luma8(img: &Image) -> Vec<f64> {
    img.data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| (0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64) / 255.0)
        .collect()
}

/// 8-bit RGB images of one size, side by side with a 4 px white gap.
fn side_by_side(parts: &[&Image]) -> Image {
    let (w, h, gap) = (parts[0].width as usize, parts[0].height as usize, 4);
    let total = parts.len() * w + (parts.len() - 1) * gap;
    let mut data = vec![255u8; total * h * 3];
    for (k, p) in parts.iter().enumerate() {
        assert_eq!((p.width as usize, p.height as usize, p.channels), (w, h, 3));
        for y in 0..h {
            let to = (y * total + k * (w + gap)) * 3;
            data[to..to + w * 3].copy_from_slice(&p.data[y * w * 3..(y + 1) * w * 3]);
        }
    }
    Image {
        width: total as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    }
}

/// ×4 and ×2 from clean downscales of three windows of the test photo,
/// against the window itself: PSNR on the codes and luminance SSIM. x4v3 is
/// GAN-trained for sharpness, so PSNR understates it; SSIM and the strips
/// are the fairer comparison (2026-10-07: x4v3 stays beside
/// SPAN). A ×2 is SPAN ×4 then Lanczos3 ↓2 in one convert (one rounding).
/// With `PIXL_EYE_REVIEW` set, two strips per window there:
/// `x4_<window>.png`, truth | Lanczos3 | SPAN | general-x4v3, all ×4 from
/// the quarter; `x2_<window>.png`, truth | Lanczos3 | SPAN ×4 then ↓2, ×2
/// from the half.
///
/// Real-ESRGAN x2plus was the third ×2 column until it was retired
/// (2026-10-07):
/// PSNR detailed / median / sky 21.79 / 29.81 / 40.67 dB, SSIM 0.7988 /
/// 0.8146 / 0.9941, 464–502 ms, against SPAN then ↓2's 31.36 / 37.59 /
/// 57.14 dB and 0.9590 / 0.9562 / 0.9983 in 21–26 ms.
#[test]
fn span_against_real_esrgan_on_clean_downscales() {
    let src = photo();
    let review = std::env::var("PIXL_EYE_REVIEW").ok().map(PathBuf::from);
    eprintln!(
        "| window | ×4 PSNR: Lanczos3 / SPAN / general-x4v3 | ×4 SSIM: Lanczos3 / SPAN / general-x4v3 | ×2 PSNR: Lanczos3 / SPAN↓2 | ×2 SSIM: Lanczos3 / SPAN↓2 | ms ×4: SPAN / x4v3 |"
    );
    for (name, at) in WINDOWS {
        let truth = window(&src, at, 512, 384);
        let quarter = resized(&truth, 128, 96);
        let half = resized(&truth, 256, 192);
        let up = |img: &Image, id: &str| enhanced(img, EnhanceStep::Upscale(reference(id, 0.0)));
        let (span, t_span) = up(&quarter, "span-x4-ch48");
        let (x4v3, t_x4) = up(&quarter, "realesr-general-x4v3");
        let (l4, l2) = (resized(&quarter, 512, 384), resized(&half, 512, 384));
        // SPAN ×4 from the half, brought down ×2 with Lanczos3 in the same
        // convert: ×2 overall.
        let span_down = {
            let report = convert(ConvertRequest {
                enhance: Some(vec![EnhanceStep::Upscale(reference("span-x4-ch48", 0.0))]),
                resize: Resize::Exact {
                    width: 512,
                    height: 384,
                },
                ..request(png_of(&half))
            })
            .expect("SPAN ×4 then Lanczos3 ↓2");
            decode(report.output.as_deref().unwrap(), InputFormat::Png)
        };
        let (p_span, p_x4v3, p_l4) = (psnr(&span, &truth), psnr(&x4v3, &truth), psnr(&l4, &truth));
        let (p_l2, p_sd) = (psnr(&l2, &truth), psnr(&span_down, &truth));
        let lt = luma8(&truth);
        let s = |img: &Image| ssim(&luma8(img), &lt, 512, 384);
        let (s_span, s_x4v3, s_l4) = (s(&span), s(&x4v3), s(&l4));
        let (s_l2, s_sd) = (s(&l2), s(&span_down));
        eprintln!(
            "| {name} | {p_l4:.2} / {p_span:.2} / {p_x4v3:.2} dB | {s_l4:.4} / {s_span:.4} / {s_x4v3:.4} | {p_l2:.2} / {p_sd:.2} dB | {s_l2:.4} / {s_sd:.4} | {t_span} / {t_x4} |"
        );
        if let Some(r) = &review {
            std::fs::create_dir_all(r).unwrap();
            let strip = side_by_side(&[&truth, &l4, &span, &x4v3]);
            std::fs::write(r.join(format!("x4_{name}.png")), png_of(&strip)).unwrap();
            let strip = side_by_side(&[&truth, &l2, &span_down]);
            std::fs::write(r.join(format!("x2_{name}.png")), png_of(&strip)).unwrap();
        }
        assert!(
            p_span > p_l4,
            "{name}: SPAN {p_span} against Lanczos3 {p_l4}"
        );
        assert!(
            p_sd > p_l2,
            "{name}: SPAN then ↓2 {p_sd} against Lanczos3 {p_l2}"
        );
    }
    eprintln!(
        "files: SPAN {:.1} MB, general-x4v3 {:.1} MB",
        megabytes("span-x4-ch48"),
        megabytes("realesr-general-x4v3")
    );
}

// ── The pasted disc ───────────────────────────────────────────────────────────

/// A 768×512 window of the photograph and the same with a red disc pasted
/// in (as `tests/ai_remove.rs`), and the disc.
fn photo_with_disc() -> (Image, Image, (f64, f64, f64)) {
    let clean = window(&photo(), (1400, 2600), 768, 512);
    let disc = (380.0, 330.0, 40.0);
    let mut dirty = clean.clone();
    for y in 0..512usize {
        for x in 0..768usize {
            if (x as f64 + 0.5 - disc.0).hypot(y as f64 + 0.5 - disc.1) < disc.2 {
                dirty.data[(y * 768 + x) * 3..(y * 768 + x) * 3 + 3]
                    .copy_from_slice(&[234, 16, 12]);
            }
        }
    }
    (clean, dirty, disc)
}

// MI-GAN against LaMa ran here until LaMa was retired (2026-10-04):
// mean error in the hole 0.046 against 0.047, the whole convert 0.4 s
// against 5.0 s, 28 against 208 MB. MI-GAN ships; tests/ai_remove.rs runs it.

// ── Subject mask: BiRefNet lite against U²-Netp ──────────────────────────────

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
        upsample: PlaneUpsample::Guided {
            radius: 0.02,
            epsilon: 1e-3,
        },
        refine: None,
        png: PlanePng {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        threads: 8,
        limits: None,
        sessions: Vec::new(),
        bounds_at: None,
        plane_longest: None,
        cancel: None,
    }
}

/// A 16-bit plane PNG's values in 0..=1.
fn values(png: &[u8]) -> (u32, u32, Vec<f64>) {
    let img = decode_png(png).unwrap();
    let v = img
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes([c[0], c[1]]) as f64 / 65535.0)
        .collect();
    (img.width, img.height, v)
}

#[test]
fn birefnet_against_u2netp_on_a_pasted_object() {
    let (_, dirty, disc) = photo_with_disc();
    let png = png_of(&dirty);
    let truth: Vec<bool> = (0..512 * 768)
        .map(|i| {
            let (x, y) = ((i % 768) as f64 + 0.5, (i / 768) as f64 + 0.5);
            (x - disc.0).hypot(y - disc.1) < disc.2
        })
        .collect();
    eprintln!(
        "| model | IoU | coverage (truth {:.4}) | model ms | file MB |",
        truth.iter().filter(|&&t| t).count() as f64 / truth.len() as f64
    );
    let mut ious = Vec::new();
    for id in ["birefnet-lite", "u2netp"] {
        let report = segment(segment_request(png.clone(), reference(id, 0.0))).expect("segment");
        let p = &report.planes[0];
        let (w, h, v) = values(&p.png);
        assert_eq!((w, h), (768, 512));
        let (mut both, mut either) = (0usize, 0usize);
        for (&s, &t) in v.iter().zip(&truth) {
            let s = s >= 0.5;
            both += usize::from(s && t);
            either += usize::from(s || t);
        }
        let iou = both as f64 / either as f64;
        eprintln!(
            "| {id} | {iou:.4} | {:.4} | {} | {:.1} |",
            p.coverage,
            report.model_ms,
            megabytes(id)
        );
        ious.push(iou);
    }
    assert!(ious[0] > 0.9, "BiRefNet lite IoU {}", ious[0]);
}

// ── Subject mask on real mattes: withoutbg100 (Pass 93) ──────────────────────

/// withoutbg100's photograph names the CSV gives a subject of fine
/// structure: hair, fur, feathers, dandelion seed heads.
fn fine_structure(dir: &std::path::Path) -> std::collections::HashSet<String> {
    let csv =
        std::fs::read_to_string(dir.join("unsplash-photos.csv")).expect("unsplash-photos.csv");
    let words = [
        "hair",
        "fur",
        "feather",
        "dandelion",
        "dog",
        "cat",
        "beard",
        "puppy",
        "kitten",
    ];
    csv.lines()
        .skip(1)
        .filter_map(|line| {
            let (name, credit) = line.split_once(',')?;
            let slug = credit
                .split("unsplash.com/photos/")
                .nth(1)?
                .split('?')
                .next()?;
            let stem = name.trim_end_matches(".png").to_string();
            words.iter().any(|w| slug.contains(w)).then_some(stem)
        })
        .collect()
}

/// BiRefNet lite and U²-Netp on withoutbg100 (withoutbg.com's 100 Unsplash
/// photographs with hand-made mattes, CC BY-SA 4.0:
/// "Test hair first"). Per photograph: IoU of the plane and the matte, both
/// at 0.5, and the mean |plane − matte| in the matte's edge band (0.02 <
/// matte < 0.98, grown by 3 px), where hair is; reported for all 100 and
/// for the fine-structure ones. BiRefNet is retired unless it is clearly
/// better there. The set stays outside the repository:
///
/// ```sh
/// PIXL_WITHOUTBG100=/path/to/withoutbg100 cargo test --profile ci --features enhance \
///     --test ai_pending -- --ignored withoutbg100 --nocapture
/// ```
#[test]
#[ignore = "a measurement, by hand: withoutbg100 is not in the repository"]
fn birefnet_against_u2netp_on_withoutbg100() {
    let dir = PathBuf::from(
        std::env::var("PIXL_WITHOUTBG100")
            .expect("PIXL_WITHOUTBG100: withoutbg100's directory (img/, alpha/)"),
    );
    let fine = fine_structure(&dir);
    let mut names: Vec<String> = std::fs::read_dir(dir.join("img"))
        .expect("img/")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".jpg"))
        .collect();
    names.sort();
    assert_eq!(names.len(), 100, "withoutbg100 holds 100 photographs");
    let ids = ["birefnet-lite", "u2netp"];
    // [model][all, fine] → (IoU sum, band error sum, count, ms sum)
    let mut sums = [[(0f64, 0f64, 0usize, 0u64); 2]; 2];
    eprintln!("| photograph | fine | BiRefNet IoU | U²-Netp IoU | BiRefNet band | U²-Netp band |");
    for name in &names {
        let stem = name.trim_end_matches(".jpg");
        let jpeg = std::fs::read(dir.join("img").join(name)).unwrap();
        let matte = decode(
            &std::fs::read(dir.join("alpha").join(format!("{stem}.png"))).unwrap(),
            InputFormat::Png,
        );
        // 98 mattes are grey; two (christian-papaux-iXzb7r4B1nI,
        // natasha-kasim-8fcJ6jNer6c) are grey with an opaque alpha.
        let n = matte.channels as usize;
        assert!(n == 1 || n == 2, "{stem}: a grey matte, {n} channels");
        assert!(
            n == 1 || matte.data.as_chunks::<2>().0.iter().all(|p| p[1] == 255),
            "{stem}: the matte's alpha is not opaque"
        );
        let (w, h) = (matte.width as usize, matte.height as usize);
        let truth: Vec<f64> = matte
            .data
            .chunks_exact(n)
            .map(|p| p[0] as f64 / 255.0)
            .collect();
        // The edge band: soft matte pixels, grown by 3 px.
        let soft: Vec<bool> = truth.iter().map(|&t| t > 0.02 && t < 0.98).collect();
        let mut band = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                if soft[y * w + x] {
                    for yy in y.saturating_sub(3)..(y + 4).min(h) {
                        for xx in x.saturating_sub(3)..(x + 4).min(w) {
                            band[yy * w + xx] = true;
                        }
                    }
                }
            }
        }
        let is_fine = fine.contains(stem);
        let mut row = [(0f64, f64::NAN); 2];
        for (m, id) in ids.iter().enumerate() {
            let mut req = segment_request(jpeg.clone(), reference(id, 0.0));
            req.input = InputFormat::Jpeg;
            let report = segment(req).expect("segment");
            let (pw, ph, v) = values(&report.planes[0].png);
            assert_eq!(
                (pw as usize, ph as usize),
                (w, h),
                "{stem}: the plane is the frame's size"
            );
            let (mut both, mut either, mut err, mut n) = (0usize, 0usize, 0f64, 0usize);
            for i in 0..w * h {
                let (s, t) = (v[i] >= 0.5, truth[i] >= 0.5);
                both += usize::from(s && t);
                either += usize::from(s || t);
                if band[i] {
                    err += (v[i] - truth[i]).abs();
                    n += 1;
                }
            }
            let iou = if either == 0 {
                1.0
            } else {
                both as f64 / either as f64
            };
            let band_err = if n == 0 { f64::NAN } else { err / n as f64 };
            row[m] = (iou, band_err);
            for k in [0, 1] {
                if k == 1 && !is_fine {
                    continue;
                }
                let s = &mut sums[m][k];
                s.0 += iou;
                if n > 0 {
                    s.1 += band_err;
                }
                s.2 += 1;
                s.3 += report.model_ms;
            }
        }
        eprintln!(
            "| {stem} | {} | {:.4} | {:.4} | {:.4} | {:.4} |",
            if is_fine { "yes" } else { "" },
            row[0].0,
            row[1].0,
            row[0].1,
            row[1].1
        );
    }
    eprintln!(
        "\n| model | set | photographs | mean IoU | mean band error | model ms (mean) | file MB |"
    );
    for (m, id) in ids.iter().enumerate() {
        for (k, set) in ["all", "fine structure"].iter().enumerate() {
            let s = sums[m][k];
            let c = s.2.max(1) as f64;
            eprintln!(
                "| {id} | {set} | {} | {:.4} | {:.4} | {:.0} | {:.1} |",
                s.2,
                s.0 / c,
                s.1 / c,
                s.3 as f64 / c,
                megabytes(id)
            );
        }
    }
    assert!(
        sums[0][0].2 == 100 && sums[0][1].2 > 0,
        "every photograph measured, some of fine structure"
    );
}

// ── Depth: Depth Anything V2 Small ───────────────────────────────────────────

#[test]
fn depth_anything_puts_the_road_nearer_than_the_sky() {
    // The road photograph's left half, reduced: road at the bottom, trees
    // and sky at the top.
    let half = resized(&window(&photo(), (0, 0), 3000, 4000), 768, 1024);
    let report = segment(segment_request(
        png_of(&half),
        reference("depth-anything-v2-small", 0.0),
    ))
    .expect("segment");
    let p = &report.planes[0];
    let (w, h, v) = values(&p.png);
    let band = |y0: u32, y1: u32| {
        let rows = &v[(y0 * w) as usize..(y1 * w) as usize];
        rows.iter().sum::<f64>() / rows.len() as f64
    };
    let (top, bottom) = (band(0, h / 8), band(h * 7 / 8, h));
    eprintln!(
        "Depth Anything V2 S: near = 1; top band {top:.3}, bottom band {bottom:.3}; model {} ms; {:.1} MB",
        report.model_ms,
        megabytes("depth-anything-v2-small")
    );
    assert!(
        bottom > top + 0.2,
        "the road ({bottom}) must be nearer than the sky ({top})"
    );
}

// ── The guided upsample on small objects (Pass 95a step 5) ───────────────────

const BILINEAR_PLANE: PlaneUpsample = PlaneUpsample::Resample {
    kernel: Resampler::Bilinear,
};
/// The guided filter at the value hosts send (Pass 93's tests and refs).
const GUIDED_PLANE: PlaneUpsample = PlaneUpsample::Guided {
    radius: 0.02,
    epsilon: 1e-3,
};

/// SAM 2.1 Tiny, the roster's ref: its encoder and decoder.
fn sam_tiny() -> (PromptEncoder, PromptDecoder) {
    let r: Value = reference("sam2-1-hiera-tiny", 0.0);
    (
        serde_json::from_value(r["encoder"].clone()).unwrap(),
        serde_json::from_value(r["decoder"].clone()).unwrap(),
    )
}

/// SAM 2.1 Tiny's embedding of `png`, keeping the luminance a guided
/// upsample needs.
fn sam_embed(png: Vec<u8>, input: InputFormat) -> std::sync::Arc<PromptEmbedding> {
    prompt_embedding(PromptEmbeddingRequest {
        source: Source::Bytes(png),
        input,
        raw: None,
        gain_map: None,
        orientation: Orientation::Normal,
        lens: None,
        encoder: sam_tiny().0,
        guide: true,
        threads: 8,
        limits: None,
        sessions: Vec::new(),
        cancel: None,
    })
    .expect("SAM 2.1 Tiny's embedding")
}

/// SAM 2.1 Tiny's best candidate for a box (frame pixels `x0, y0, x1, y1`
/// of a `w`×`h` frame), as plane values `0..=1`.
fn sam_box(
    e: &std::sync::Arc<PromptEmbedding>,
    (x0, y0, x1, y1): (f64, f64, f64, f64),
    (w, h): (usize, usize),
    upsample: PlaneUpsample,
) -> Vec<f64> {
    let report = segment_prompt(PromptSegmentRequest {
        embedding: Some(e.clone()),
        decoder: sam_tiny().1,
        prompt: Prompt {
            rect: Some(CropRect {
                x: (x0 / w as f64) as f32,
                y: (y0 / h as f64) as f32,
                width: ((x1 - x0) / w as f64) as f32,
                height: ((y1 - y0) / h as f64) as f32,
            }),
            points: vec![],
            mask_input: None,
        },
        candidates: Candidates::HighestPredictedIou,
        activation: Activation::Sigmoid,
        upsample,
        bounds_at: None,
        png: PlanePng {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        threads: 8,
        sessions: Vec::new(),
        plane_longest: None,
        cancel: None,
    })
    .expect("SAM 2.1 Tiny's answer");
    let (pw, ph, v) = values(&report.planes[0].png);
    assert_eq!((pw as usize, ph as usize), (w, h));
    v
}

/// IoU at 0.5 of `plane` against a `0..=1` truth (at 0.5), and the mean
/// |plane − truth| over `band`.
fn iou_and_band(plane: &[f64], truth: &[f64], band: &[bool]) -> (f64, f64) {
    let (mut both, mut either, mut err, mut n) = (0usize, 0usize, 0f64, 0usize);
    for i in 0..truth.len() {
        let (s, t) = (plane[i] >= 0.5, truth[i] >= 0.5);
        both += usize::from(s && t);
        either += usize::from(s || t);
        if band[i] {
            err += (plane[i] - truth[i]).abs();
            n += 1;
        }
    }
    (both as f64 / either.max(1) as f64, err / n.max(1) as f64)
}

/// The pixels within `grow` px of a change in a binary `truth` (at 0.5), or
/// of a soft value (0.02 < t < 0.98).
fn edge_band(truth: &[f64], w: usize, h: usize, grow: usize) -> Vec<bool> {
    let at = |x: usize, y: usize| truth[y * w + x] >= 0.5;
    let mut seed = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let t = truth[y * w + x];
            seed[y * w + x] = (t > 0.02 && t < 0.98)
                || (x + 1 < w && at(x + 1, y) != at(x, y))
                || (y + 1 < h && at(x, y + 1) != at(x, y));
        }
    }
    let mut band = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if seed[y * w + x] {
                for yy in y.saturating_sub(grow)..(y + grow + 1).min(h) {
                    for xx in x.saturating_sub(grow)..(x + grow + 1).min(w) {
                        band[yy * w + xx] = true;
                    }
                }
            }
        }
    }
    band
}

/// An RGB crop of plane values (grey), `size` square around `(cx, cy)`,
/// enlarged ×3 by repetition.
fn plane_crop(v: &[f64], w: usize, (cx, cy): (usize, usize), size: usize) -> Image {
    let (x0, y0) = (cx - size / 2, cy - size / 2);
    let k = 3;
    let mut data = Vec::with_capacity(size * size * k * k * 3);
    for y in 0..size * k {
        for x in 0..size * k {
            let g = (v[(y0 + y / k) * w + x0 + x / k] * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
            data.extend_from_slice(&[g, g, g]);
        }
    }
    Image {
        width: (size * k) as u32,
        height: (size * k) as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    }
}

/// The frame's own crop, enlarged ×3 the same way.
fn image_crop(img: &Image, (cx, cy): (usize, usize), size: usize) -> Image {
    let w = img.width as usize;
    let (x0, y0) = (cx - size / 2, cy - size / 2);
    let k = 3;
    let mut data = Vec::with_capacity(size * size * k * k * 3);
    for y in 0..size * k {
        for x in 0..size * k {
            let at = ((y0 + y / k) * w + x0 + x / k) * 3;
            data.extend_from_slice(&img.data[at..at + 3]);
        }
    }
    Image {
        width: (size * k) as u32,
        height: (size * k) as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    }
}

/// Pass 93 found the guided upsample losing to bilinear on a small pasted
/// disc (IoU 0.185 against 0.303, SAM 3's logits): the luminance guide
/// carries no edge the object makes in colour alone. This measures where
/// that holds, as a report, so a host can be told when to send which (the
/// engine has no default).
///
/// (a) Discs pasted into a 768×512 window of the test photo, radius 6, 12,
/// 24, 48 and 96 px, in two colours: the red disc (a large luma step), and
/// one isoluminant with its surroundings (their mean colour moved along
/// (1, −0.4, 1) in codes, which BT.709 weights to 0: a hue change only, the
/// guide's worst case). SAM 2.1 Tiny with a box 10 % larger than the disc,
/// and U²-Netp on the same frame. U²-Netp may not find a small disc at all:
/// a disc it misses with both upsamples (IoU < 0.3) is reported as not
/// found, not charged to either. (b) withoutbg100's 25 photographs whose
/// subject covers least of the frame: U²-Netp, and SAM 2.1 Tiny with the
/// matte's bounding box. Each case: bilinear against guided (0.02, 1e-3),
/// IoU at 0.5 and the mean error in the 3 px edge band.
///
/// Model-grid pixels: SAM 2.1 stretches the frame to 1024², U²-Netp to 320²,
/// so an object of `d` frame pixels on a frame whose longer side is `L` is
/// `d · grid / L` grid pixels, and `d · 2560 / L` pixels of Playroom's
/// 2560 px proxy (one grid pixel is 2.5 proxy pixels for SAM, 8 for
/// U²-Netp). With `PIXL_EYE_REVIEW`, strips of the three smallest discs:
/// frame | truth | SAM bilinear | SAM guided, ×3.
///
/// `PIXL_GUIDED_RADIUS` replaces the guided radius 0.02 (Playroom sends
/// about 0.004).
///
/// ```sh
/// PIXL_WITHOUTBG100=/path/to/withoutbg100 cargo test --profile ci --features enhance \
///     --test ai_pending -- --ignored guided_against_bilinear --nocapture
/// ```
#[test]
#[ignore = "a measurement, by hand: withoutbg100 is not in the repository"]
fn guided_against_bilinear_on_small_objects() {
    let review = std::env::var("PIXL_EYE_REVIEW").ok().map(PathBuf::from);
    let clean = window(&photo(), (1400, 2600), 768, 512);
    let (w, h) = (768usize, 512usize);
    let centre = (380.0f64, 300.0f64);
    // The guided radius: 0.02 (the recorded run), or `PIXL_GUIDED_RADIUS`
    // (Playroom sends about 0.004).
    let guided = match std::env::var("PIXL_GUIDED_RADIUS") {
        Ok(r) => PlaneUpsample::Guided {
            radius: r.parse().expect("PIXL_GUIDED_RADIUS: a fraction"),
            epsilon: 1e-3,
        },
        Err(_) => GUIDED_PLANE,
    };
    eprintln!("guided: {guided:?}");
    let ups = [("bilinear", BILINEAR_PLANE), ("guided", guided)];
    let luma = |p: &[f64]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    eprintln!(
        "| disc | r px | d grid SAM / U²-Netp | d proxy px | ΔL ring | SAM IoU bil / gui | SAM band bil / gui | U²-Netp IoU bil / gui | U²-Netp band bil / gui |"
    );
    for colour in ["red", "isoluminant"] {
        for r in [6.0f64, 12.0, 24.0, 48.0, 96.0] {
            let inside = |x: usize, y: usize| {
                (x as f64 + 0.5 - centre.0).hypot(y as f64 + 0.5 - centre.1) < r
            };
            // The surroundings: a ring from r to 2r.
            let (mut sum, mut n) = ([0f64; 3], 0f64);
            for y in 0..h {
                for x in 0..w {
                    let d = (x as f64 + 0.5 - centre.0).hypot(y as f64 + 0.5 - centre.1);
                    if d >= r && d < 2.0 * r {
                        let at = (y * w + x) * 3;
                        for (acc, &v) in sum.iter_mut().zip(&clean.data[at..at + 3]) {
                            *acc += v as f64;
                        }
                        n += 1.0;
                    }
                }
            }
            let mean = [sum[0] / n, sum[1] / n, sum[2] / n];
            let fill: [u8; 3] = if colour == "red" {
                [234, 16, 12]
            } else {
                let k = 80.0;
                let shifted = [mean[0] + k, mean[1] - 0.4 * k, mean[2] + k];
                shifted.map(|v| v.round().clamp(0.0, 255.0) as u8)
            };
            let fill_f = fill.map(|v| v as f64);
            let delta_l = luma(&fill_f) - luma(&mean);
            let mut dirty = clean.clone();
            let mut truth = vec![0f64; w * h];
            for y in 0..h {
                for x in 0..w {
                    if inside(x, y) {
                        dirty.data[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&fill);
                        truth[y * w + x] = 1.0;
                    }
                }
            }
            let band = edge_band(&truth, w, h, 3);
            let png = png_of(&dirty);
            let e = sam_embed(png.clone(), InputFormat::Png);
            let m = 1.1 * r;
            let bx = (centre.0 - m, centre.1 - m, centre.0 + m, centre.1 + m);
            let mut sam = [(0f64, 0f64); 2];
            let mut u2 = [(0f64, 0f64); 2];
            let mut planes = Vec::new();
            for (k, (_, up)) in ups.iter().enumerate() {
                let v = sam_box(&e, bx, (w, h), *up);
                sam[k] = iou_and_band(&v, &truth, &band);
                planes.push(v);
                let mut req = segment_request(png.clone(), reference("u2netp", 0.0));
                req.upsample = *up;
                let report = segment(req).expect("U²-Netp");
                let (_, _, v) = values(&report.planes[0].png);
                u2[k] = iou_and_band(&v, &truth, &band);
            }
            let found = u2[0].0 >= 0.3 || u2[1].0 >= 0.3;
            let u2_iou = if found {
                format!("{:.3} / {:.3}", u2[0].0, u2[1].0)
            } else {
                format!("not found ({:.3} / {:.3})", u2[0].0, u2[1].0)
            };
            let d = 2.0 * r;
            eprintln!(
                "| {colour} | {r} | {:.1} / {:.1} | {:.0} | {delta_l:+.1} | {:.3} / {:.3} | {:.3} / {:.3} | {u2_iou} | {:.3} / {:.3} |",
                d * 1024.0 / w as f64,
                d * 320.0 / w as f64,
                d * 2560.0 / w as f64,
                sam[0].0,
                sam[1].0,
                sam[0].1,
                sam[1].1,
                u2[0].1,
                u2[1].1,
            );
            if let (Some(dir), true) = (&review, r <= 24.0) {
                std::fs::create_dir_all(dir).unwrap();
                let c = (centre.0 as usize, centre.1 as usize);
                let size = 64usize.max((4.0 * r) as usize);
                let strip = side_by_side(&[
                    &image_crop(&dirty, c, size),
                    &plane_crop(&truth, w, c, size),
                    &plane_crop(&planes[0], w, c, size),
                    &plane_crop(&planes[1], w, c, size),
                ]);
                std::fs::write(dir.join(format!("disc_{colour}_r{r}.png")), png_of(&strip))
                    .unwrap();
            }
        }
    }

    // (b) withoutbg100's smallest subjects.
    let dir = PathBuf::from(
        std::env::var("PIXL_WITHOUTBG100")
            .expect("PIXL_WITHOUTBG100: withoutbg100's directory (img/, alpha/)"),
    );
    let mut rows = Vec::new();
    for entry in std::fs::read_dir(dir.join("img")).expect("img/") {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        let Some(stem) = name.strip_suffix(".jpg") else {
            continue;
        };
        let matte = decode(
            &std::fs::read(dir.join("alpha").join(format!("{stem}.png"))).unwrap(),
            InputFormat::Png,
        );
        let ch = matte.channels as usize;
        let truth: Vec<f64> = matte
            .data
            .chunks_exact(ch)
            .map(|p| p[0] as f64 / 255.0)
            .collect();
        let cover = truth.iter().filter(|&&t| t >= 0.5).count() as f64 / truth.len() as f64;
        rows.push((
            cover,
            stem.to_string(),
            matte.width as usize,
            matte.height as usize,
            truth,
        ));
    }
    assert_eq!(rows.len(), 100, "withoutbg100 holds 100 photographs");
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    // [model][upsample] → (IoU sum, band sum)
    let mut sums = [[(0f64, 0f64); 2]; 2];
    let mut guided_worse = [0usize; 2];
    eprintln!(
        "\n| photograph | cover | box grid SAM / U²-Netp (shorter side) | SAM IoU bil / gui | SAM band bil / gui | U²-Netp IoU bil / gui | U²-Netp band bil / gui |"
    );
    for (cover, stem, w, h, truth) in rows.iter().take(25) {
        let (w, h) = (*w, *h);
        let jpeg = std::fs::read(dir.join("img").join(format!("{stem}.jpg"))).unwrap();
        let band = edge_band(truth, w, h, 3);
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
        for y in 0..h {
            for x in 0..w {
                if truth[y * w + x] >= 0.5 {
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
                }
            }
        }
        let e = sam_embed(jpeg.clone(), InputFormat::Jpeg);
        let mut sam = [(0f64, 0f64); 2];
        let mut u2 = [(0f64, 0f64); 2];
        for (k, (_, up)) in ups.iter().enumerate() {
            let v = sam_box(
                &e,
                (x0 as f64, y0 as f64, x1 as f64, y1 as f64),
                (w, h),
                *up,
            );
            sam[k] = iou_and_band(&v, truth, &band);
            let mut req = segment_request(jpeg.clone(), reference("u2netp", 0.0));
            req.input = InputFormat::Jpeg;
            req.upsample = *up;
            let (_, _, v) = values(&segment(req).expect("U²-Netp").planes[0].png);
            u2[k] = iou_and_band(&v, truth, &band);
        }
        for ((sum, worse), pair) in sums.iter_mut().zip(guided_worse.iter_mut()).zip([sam, u2]) {
            for (s, p) in sum.iter_mut().zip(pair) {
                s.0 += p.0;
                s.1 += p.1;
            }
            *worse += usize::from(pair[1].0 < pair[0].0);
        }
        let short = ((x1 - x0).min(y1 - y0)) as f64;
        let long = w.max(h) as f64;
        eprintln!(
            "| {stem} | {cover:.4} | {:.0} / {:.0} | {:.3} / {:.3} | {:.3} / {:.3} | {:.3} / {:.3} | {:.3} / {:.3} |",
            short * 1024.0 / long,
            short * 320.0 / long,
            sam[0].0,
            sam[1].0,
            sam[0].1,
            sam[1].1,
            u2[0].0,
            u2[1].0,
            u2[0].1,
            u2[1].1
        );
    }
    eprintln!("\n| model | mean IoU bil / gui | mean band bil / gui | guided lower IoU on |");
    for (m, name) in ["SAM 2.1 Tiny", "U²-Netp"].iter().enumerate() {
        eprintln!(
            "| {name} | {:.4} / {:.4} | {:.4} / {:.4} | {} of 25 |",
            sums[m][0].0 / 25.0,
            sums[m][1].0 / 25.0,
            sums[m][0].1 / 25.0,
            sums[m][1].1 / 25.0,
            guided_worse[m]
        );
    }
}
