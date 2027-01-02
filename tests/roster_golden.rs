//! The shipped roster's models, pinned by their bytes (Pass 137): each model
//! of `tests/models/roster.json`'s `models` that states a `model_space`,
//! and the two learned demosaics through a Scene develop, runs through the
//! public API on a fixed input at fixed threads, and the SHA-256 of what it
//! answers is compared with the value recorded here before Pass 137 touched
//! the model paths. A model's bytes that move fail the test by its id.
//!
//! The values are from one Linux machine (x86-64, i7-14700F, ONNX Runtime
//! 1.28.2's CPU provider, session threads 4): ONNX Runtime picks its kernels
//! by the CPU it runs on, so another machine may answer other bytes. The test
//! is ignored for that reason and run by hand there:
//!
//! ```sh
//! cargo test --profile ci --features enhance --test roster_golden -- --ignored --nocapture
//! ```
//!
//! PIXL's own v1 models (0.20.0) were recorded when they joined the roster,
//! at dev bef05a8 (`pixl-enhance-v1` once per level).
//!
//! Not covered: `pmrid` and `face-mesh-v2` state no `model_space`; the
//! `on_demand` and `retired` lists are fetched and tested by nothing.

#![cfg(feature = "enhance")]

use pixl_engine::graph::Placement;
use pixl_engine::graph::Value as GraphValue;
use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::framing::Framing as FramingNode;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::prompt_segment::PromptSegment;
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use serde_json::{Value, json};
use sha2::Digest;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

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

fn written_bytes(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => std::fs::read(path).unwrap(),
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
        GraphValue::Measurement(m) => {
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

/// Each model's SHA-256, recorded at dev 4702ebb (before Pass 137).
const GOLDEN: &[(&str, &str)] = &[
    (
        "realesr-general-x4v3",
        "093051cbafce6f67c696daac0a034ab708965a630ec2fc143360106f37174319",
    ),
    (
        "realesr-general-wdn-x4v3",
        "4b58ef12a9a43be29cf3f40c875e23b3d678e823d474ec58df06ac3d654f3347",
    ),
    (
        "span-x4-ch48",
        "911cf7de744dc347ae7aa9cec2b106e0a3be7afd676b8bf8b5d9d487e85be00b",
    ),
    (
        "drunet-color",
        "1ccb9fdc0dbb732b3fa46caeb4e319b25414d07b9ac06fefb9ead71b636bf2c6",
    ),
    (
        "nafnet-sidd-w32",
        "18d64e18493dac52e74e661fa2f37fdf73037bc9dbbcf1d9280e26e12ce41035",
    ),
    (
        "fbcnn-color-blind",
        "dec6cbdbc4eb1bd433f97fc61fdb05ed9ed8b9eca39490ab3a09916cb72dfc5b",
    ),
    (
        "nafnet-gopro-w32",
        "f1742dcd36baac6d3a7b622505cdffed955d50f1d9b918b9b24f5c421921d3cc",
    ),
    (
        "u2netp",
        "4e48b02e254b0c12baef6a21189dd5b3877f95e38121bc9da3c62ec87c7be23d",
    ),
    (
        "depth-anything-v2-small",
        "bd9e13d7899fb7dea42bd220fd3c789eb5d2633b4cd0224270c79952c810b0cd",
    ),
    (
        "sam2-1-hiera-tiny",
        "48298954bde547c08a7673d5b85ac0d05914e813db233be4a608a5f5a0a09548",
    ),
    (
        "sam2-1-hiera-base-plus",
        "577f587b16f14907e77bd895de9a5c3c5421f120552e55b769ea443b17de90a0",
    ),
    (
        "migan-512",
        "341ae78b74c21701ece67f84b2cdaeb6453ee7d61487610d9be1cea142767747",
    ),
    (
        "demosaicnet-bayer",
        "6eb08b39ff63363b6e510e688deede9e6ac5bd7aa0cf90d49495831019f9f65b",
    ),
    (
        "demosaicnet-xtrans",
        "f862d0349bfcdf12ea1a0802de26cd3a85b22255f0033afdc09a591cd443427d",
    ),
    (
        "dinov2-s-ade",
        "141920b2587f6fc3fdb275d489ee81cce68dadb6db4a19deac49e5f2887475c3",
    ),
    (
        "selfie-multiclass",
        "e1bf05d5514df4eca728436918625701b8f531b155e62db81a5efc9795bc5da3",
    ),
    (
        "yunet-2023mar",
        "4a2ee1b4e64d16cc4f2ba7723f5a452188ac543e29db78b085ef10590e61fc6f",
    ),
    (
        "pixl-demosaic-v1-bayer",
        "2cb849734c75bdc4d6fb27899906ee10dd17fee473acb9229bd93258204ed3bd",
    ),
    (
        "pixl-demosaic-v1-xtrans",
        "28de5fdaac0de5fbe6bae7106382a0f58c057444486d19b6b5666799a194aa74",
    ),
    (
        "pixl-enhance-v1 level 0",
        "72e32709a4afaece1c9f1a61934b11ef2b43c67981e3f62ca3cb552751738f4b",
    ),
    (
        "pixl-enhance-v1 level 1",
        "3b10b538efb16641d4d4af6b192b11215b40d6dee8af4281dd157499f070c59c",
    ),
    (
        "pixl-enhance-v1 level 2",
        "a077356ae664c0419b95ffb924766abe7fa2f6627319b6903ace19d4bdc73fb6",
    ),
];

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn existing(path: PathBuf, fetch: &str) -> String {
    assert!(path.exists(), "missing {}: {fetch}", path.display());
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

/// `{"$file"}` and `{"$host"}` holes filled.
fn fill(value: &Value, host: &Value) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$file") => json!(existing(
            repo("tests/models").join(map["$file"].as_str().unwrap()),
            "run tests/models/fetch.sh"
        )),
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

/// What the host fills in: the CPU, four session threads, deterministic.
fn host() -> Value {
    json!({
        "runtime_library": runtime_library(),
        "provider": "Cpu",
        "session": { "threads": 4, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] },
        "noise": { "Stated": { "value": 0.03 } },
        "quality": { "Stated": { "value": 0.8 } },
    })
}

const THREADS: u32 = 4;

/// The portrait every image model is shown: 512 × 640, 8-bit sRGB.
fn portrait() -> Vec<u8> {
    std::fs::read(existing(
        repo("tests/images/faces/cristoforetti.png"),
        "a committed fixture",
    ))
    .unwrap()
}

fn convert_request(source: Source, input: InputFormat) -> ConvertRequest {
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
        threads: THREADS,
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

/// A 160 × 128 cut of the portrait (the face), as a PNG: the small frame
/// the upscalers and the restoring models run on.
fn small() -> Vec<u8> {
    written_bytes(
        convert(ConvertRequest {
            region: Some(Region {
                x: 176,
                y: 200,
                width: 160,
                height: 128,
                margin: 0,
            }),
            ..convert_request(Source::Bytes(portrait()), InputFormat::Png)
        })
        .expect("the cut"),
    )
}

/// What a convert wrote.
fn written(request: ConvertRequest, id: &str) -> Vec<u8> {
    written_bytes(convert(request).unwrap_or_else(|e| panic!("{id}: {e:?}")))
}

/// Several byte strings as one, each behind its length.
fn joined(parts: &[&[u8]]) -> Vec<u8> {
    let mut all = Vec::new();
    for p in parts {
        all.extend_from_slice(&(p.len() as u64).to_le_bytes());
        all.extend_from_slice(p);
    }
    all
}

fn scene_region(file: &str, dm: DemosaicModel) -> ConvertRequest {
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
        raw: Some(RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Clip,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: SceneDemosaic::Model(dm),
        }),
        region: Some(Region {
            x: 1200,
            y: 804,
            width: 300,
            height: 200,
            margin: 0,
        }),
        ..convert_request(
            Source::Path(existing(
                repo("tests/images").join(file),
                "a committed fixture",
            )),
            InputFormat::Raw,
        )
    }
}

/// The bytes model `id` answers, by its kind; `None` for a kind that states
/// no `model_space`.
fn answer(id: &str, kind: &str, filled: Value) -> Option<Vec<u8>> {
    let png = PlanePng {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    };
    Some(match kind {
        "upscaler" => {
            let up: UpscalerRef = serde_json::from_value(filled).unwrap();
            written(
                ConvertRequest {
                    enhance: Some(vec![EnhanceStep::Upscale(up)]),
                    ..convert_request(Source::Bytes(small()), InputFormat::Png)
                },
                id,
            )
        }
        "enhancer" => {
            let e: EnhancerRef = serde_json::from_value(filled).unwrap();
            written(
                ConvertRequest {
                    enhance: Some(vec![EnhanceStep::Model(e)]),
                    ..convert_request(Source::Bytes(small()), InputFormat::Png)
                },
                id,
            )
        }
        "inpainter" => {
            let model: InpainterRef = serde_json::from_value(filled).unwrap();
            written(
                ConvertRequest {
                    retouch: Some(Retouch {
                        space: GradeSpace::LinearWorking,
                        steps: vec![RetouchStep::Remove(AiRemove {
                            shape: SpotShape::Circle {
                                centre: Point { x: 0.5, y: 0.5 },
                                radius: 0.05,
                            },
                            feather: Feather::NONE,
                            refine: None,
                            opacity: 1.0,
                            context: 1.0,
                            model,
                        })],
                    }),
                    ..convert_request(Source::Bytes(portrait()), InputFormat::Png)
                },
                id,
            )
        }
        "segmenter" => {
            let s: ClassSegmenter = serde_json::from_value(filled).unwrap();
            let report = segment(SegmentRequest {
                source: Source::Bytes(portrait()),
                input: InputFormat::Png,
                raw: None,
                gain_map: None,
                orientation: Orientation::Normal,
                lens: None,
                region: None,
                segmenter: Segmenter::Classes(s),
                upsample: PlaneUpsample::Guided {
                    radius: 0.02,
                    epsilon: 1e-3,
                },
                refine: None,
                png,
                threads: THREADS,
                limits: None,
                sessions: Vec::new(),
                bounds_at: None,
                plane_longest: None,
                cancel: None,
            })
            .unwrap_or_else(|e| panic!("{id}: {e:?}"));
            assert!(!report.planes.is_empty(), "{id}: no plane");
            let planes: Vec<&[u8]> = report.planes.iter().map(|p| p.png.as_slice()).collect();
            joined(&planes)
        }
        "face_detector" => {
            let detector: FaceDetector = serde_json::from_value(filled).unwrap();
            let report = faces(FaceRequest {
                source: Source::Bytes(portrait()),
                input: InputFormat::Png,
                raw: None,
                gain_map: None,
                orientation: Orientation::Normal,
                lens: None,
                region: None,
                detector,
                landmarks: None,
                threads: THREADS,
                limits: None,
                sessions: Vec::new(),
                cancel: None,
            })
            .unwrap_or_else(|e| panic!("{id}: {e:?}"));
            assert!(!report.faces.is_empty(), "{id}: no face");
            // Every number of every face, by its bits.
            let mut bytes = Vec::new();
            for f in &report.faces {
                for v in f
                    .bounds
                    .iter()
                    .chain([&f.score])
                    .chain(f.keypoints.iter().flatten())
                {
                    bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                }
            }
            bytes
        }
        "prompt_segmenter" => {
            let encoder: PromptEncoder = serde_json::from_value(filled["encoder"].clone()).unwrap();
            let decoder: PromptDecoder = serde_json::from_value(filled["decoder"].clone()).unwrap();
            let embedding = prompt_embedding(PromptEmbeddingRequest {
                source: Source::Bytes(portrait()),
                input: InputFormat::Png,
                raw: None,
                gain_map: None,
                orientation: Orientation::Normal,
                lens: None,
                encoder,
                guide: true,
                threads: THREADS,
                limits: None,
                sessions: Vec::new(),
                cancel: None,
            })
            .unwrap_or_else(|e| panic!("{id}: {e:?}"));
            let embedded = embedding.to_bytes();
            let report = segment_prompt(PromptSegmentRequest {
                embedding: Some(embedding),
                decoder,
                prompt: Prompt {
                    rect: Some(CropRect {
                        x: 0.25,
                        y: 0.25,
                        width: 0.5,
                        height: 0.5,
                    }),
                    points: vec![],
                    mask_input: None,
                },
                candidates: Candidates::HighestPredictedIou,
                activation: Activation::Sigmoid,
                upsample: PlaneUpsample::Resample {
                    kernel: Resampler::Bilinear,
                },
                bounds_at: Some(0.5),
                png,
                threads: THREADS,
                sessions: Vec::new(),
                plane_longest: None,
                cancel: None,
            })
            .unwrap_or_else(|e| panic!("{id}: {e:?}"));
            assert!(!report.planes.is_empty(), "{id}: no plane");
            let mut parts: Vec<&[u8]> = vec![&embedded];
            parts.extend(report.planes.iter().map(|p| p.png.as_slice()));
            joined(&parts)
        }
        "demosaicker" => {
            let dm: DemosaicModel = serde_json::from_value(filled).unwrap();
            let file = match dm.cfa {
                RawCfa::Bayer => "raw_test.CR2",
                RawCfa::XTrans => "xtrans_test.RAF",
            };
            written(scene_region(file, dm), id)
        }
        // No `model_space`: a RAW denoiser reads packed planes, the
        // landmarker the detector's crops.
        "raw_denoiser" | "face_landmarker" => return None,
        other => panic!("{id}: unknown kind {other}"),
    })
}

#[test]
#[ignore = "bytes recorded on the Linux dev box (x86-64, ONNX Runtime 1.28.2's CPU kernels): run with --ignored there"]
fn the_roster_models_bytes_are_what_they_were() {
    let roster: Value =
        serde_json::from_str(&std::fs::read_to_string(repo("tests/models/roster.json")).unwrap())
            .unwrap();
    let host = host();
    let mut seen = Vec::new();
    let mut moved = Vec::new();
    // A model with `levels` runs once per level, each recorded as
    // "<id> level <n>".
    let runs = roster["models"].as_array().unwrap().iter().flat_map(|m| {
        let id = m["id"].as_str().unwrap().to_string();
        match m["levels"].as_array() {
            None => vec![(id, m, host.clone())],
            Some(levels) => levels
                .iter()
                .map(|l| {
                    let mut h = host.clone();
                    h["conditioning"] = l["conditioning"].clone();
                    h["tiling"] = l["tiling"].clone();
                    (format!("{id} level {}", l["level"]), m, h)
                })
                .collect(),
        }
    });
    for (id, m, host) in runs {
        let id = id.as_str();
        let kind = m["kind"].as_str().unwrap();
        let started = std::time::Instant::now();
        let Some(bytes) = answer(id, kind, fill(&m["ref"], &host)) else {
            continue;
        };
        let sha: String = sha2::Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        eprintln!(
            "    (\"{id}\", \"{sha}\"), // {} bytes, {} ms",
            bytes.len(),
            started.elapsed().as_millis()
        );
        match GOLDEN.iter().find(|(g, _)| *g == id) {
            Some((_, want)) if *want == sha => {}
            Some((_, want)) => moved.push(format!("{id}: {sha}, recorded {want}")),
            None => moved.push(format!("{id}: {sha}, nothing recorded")),
        }
        seen.push(id.to_string());
    }
    for (id, _) in GOLDEN {
        assert!(
            seen.iter().any(|s| s == id),
            "{id} is recorded and no longer in the roster"
        );
    }
    assert!(
        moved.is_empty(),
        "bytes that are not what they were:\n{}",
        moved.join("\n")
    );
}
