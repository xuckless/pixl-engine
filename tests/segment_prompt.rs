//! Prompted segmentation: `prompt_embedding` once per frame, `segment_prompt`
//! once per box or click.
//!
//! The synthetic pair (`tests/models/synthetic/sam_*`) has answers known
//! exactly: the encoder keeps average pools of a 64×64 grid, and the decoder
//! answers the box rasterised on a 16×16 grid, the previous answer it was
//! handed, and a count of the clicks — so geometry, labels, the mask input,
//! the candidates and the embedding's bytes are checked to the bit. SAM 2.1
//! Hiera-Tiny then runs on a photograph with an object pasted in, whose mask
//! is known exactly.
//!
//! Needs the `enhance` feature and `sh tests/models/fetch.sh`; a missing
//! asset fails the test, it never skips.

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::onnx_mut;

use pixl_engine::graph::Placement;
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
use sha2::Digest;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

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
        Value::Measurement(m) => {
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
    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        Ok(Value::Measurement(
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
        Value::Measurement(m) => {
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

fn encode_png_image(img: &Image, compression: PngCompression, filter: PngFilter) -> Vec<u8> {
    let color_type = match img.channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        n => panic!("png channels {n}"),
    };
    let mut info = png::Info::default();
    info.width = img.width;
    info.height = img.height;
    info.color_type = color_type;
    info.bit_depth = match img.depth {
        Depth::Eight => png::BitDepth::Eight,
        Depth::Sixteen => png::BitDepth::Sixteen,
        Depth::F32 => panic!("f32 png"),
    };
    let mut out = Vec::new();
    let mut encoder = png::Encoder::with_info(&mut out, info).unwrap();
    encoder.set_compression(match compression {
        PngCompression::Fast => png::Compression::Fast,
        PngCompression::Balanced => png::Compression::Balanced,
        PngCompression::Best => png::Compression::High,
    });
    encoder.set_filter(match filter {
        PngFilter::NoFilter => png::Filter::NoFilter,
        PngFilter::Sub => png::Filter::Sub,
        PngFilter::Up => png::Filter::Up,
        PngFilter::Average => png::Filter::Avg,
        PngFilter::Paeth => png::Filter::Paeth,
        PngFilter::Adaptive => png::Filter::Adaptive,
    });
    let mut writer = encoder.write_header().unwrap();
    if img.depth == Depth::Sixteen && cfg!(target_endian = "little") {
        let mut be = img.data.clone();
        for pair in be.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        writer.write_image_data(&be).unwrap();
    } else {
        writer.write_image_data(&img.data).unwrap();
    }
    writer.finish().unwrap();
    out
}

fn decode_png(png_bytes: &[u8]) -> Image {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buf).unwrap();
    buf.truncate(frame.buffer_size());
    let info = reader.info();
    let channels = match frame.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => panic!("expanded PNG has no palette"),
    };
    let depth = match frame.bit_depth {
        png::BitDepth::Eight => Depth::Eight,
        png::BitDepth::Sixteen => Depth::Sixteen,
        other => panic!("png bit depth {other:?}"),
    };
    let mut data = buf;
    if depth == Depth::Sixteen && cfg!(target_endian = "little") {
        for pair in data.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    Image {
        width: info.width,
        height: info.height,
        channels,
        depth,
        data,
        meta: Meta::default(),
    }
}

/// A `w × h` 8-bit RGB PNG of `f(x, y)`.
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
    encode_png_image(&img, PngCompression::Fast, PngFilter::NoFilter)
}

/// A 16-bit greyscale plane's values, `0..=1`.
fn values(png: &[u8]) -> (u32, u32, Vec<f64>) {
    let img = decode_png(png);
    assert_eq!((img.channels, img.depth), (1, Depth::Sixteen));
    let v = img
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes([c[0], c[1]]) as f64 / 65535.0)
        .collect();
    (img.width, img.height, v)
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

fn file_identity(sha256: &str) -> ModelIdentity {
    ModelIdentity::File {
        sha256: sha256.into(),
    }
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

fn sha256_of(path: &str) -> String {
    let bytes = std::fs::read(path).unwrap();
    sha2::Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn encoder() -> PromptEncoder {
    PromptEncoder {
        model: model(synthetic("sam_encoder_pool")),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("image"),
        scale: InputScale::Unit,
        size: SegmentSize::Fixed {
            width: 64,
            height: 64,
        },
        fit: SegmentFit::Stretch,
        resampler: Resampler::Bilinear,
        embedding: vec![
            "high_res_feats_0".into(),
            "high_res_feats_1".into(),
            "image_embed".into(),
        ],
    }
}

#[test]
fn an_encoder_answering_nan_is_refused_at_the_run_that_produced_it() {
    // The embedding's byte format refuses non-finite tensors, so storing
    // one (and feeding it to the decoder) must fail at embed time naming
    // the tensor — not produce an embedding that cannot round-trip.
    let mut req = embed_request(png_of(64, 48, |x, y| [(x * 3) as u8, (y * 5) as u8, 128]));
    req.encoder.model = model(synthetic("nan1_nchw_f32"));
    req.encoder.embedding = vec!["image_embed".into()];
    match prompt_embedding(req) {
        Err(PixlError::Model { stage, detail }) => {
            assert_eq!(stage, "run");
            assert!(detail.contains("image_embed"), "{detail}");
        }
        other => panic!("expected a Model refusal, got {other:?}"),
    }
}

fn embed_request(png: Vec<u8>) -> PromptEmbeddingRequest {
    PromptEmbeddingRequest {
        source: Source::Bytes(png),
        input: InputFormat::Png,
        raw: None,
        gain_map: None,
        orientation: Orientation::Normal,
        lens: None,
        encoder: encoder(),
        guide: false,
        threads: 4,
        limits: None,
        sessions: Vec::new(),
        cancel: None,
    }
}

fn decoder(name: &str) -> PromptDecoder {
    PromptDecoder {
        model: model(synthetic(name)),
        encoder: file_identity(&sha256_of(&synthetic("sam_encoder_pool"))),
        point_coords: "point_coords".into(),
        point_labels: "point_labels".into(),
        mask_input: "mask_input".into(),
        has_mask_input: "has_mask_input".into(),
        masks: "masks".into(),
        iou_predictions: "iou_predictions".into(),
    }
}

const NEAREST: PlaneUpsample = PlaneUpsample::Resample {
    kernel: Resampler::Nearest,
};

fn rect(x: f32, y: f32, width: f32, height: f32) -> Option<CropRect> {
    Some(CropRect {
        x,
        y,
        width,
        height,
    })
}

fn click(x: f32, y: f32, label: PointLabel) -> PromptPoint {
    PromptPoint {
        at: Point { x, y },
        label,
    }
}

fn prompt_request(embedding: &Arc<PromptEmbedding>, prompt: Prompt) -> PromptSegmentRequest {
    PromptSegmentRequest {
        embedding: Some(embedding.clone()),
        decoder: decoder("sam_decoder_box"),
        prompt,
        candidates: Candidates::All,
        activation: Activation::None,
        upsample: NEAREST,
        bounds_at: None,
        png: PlanePng {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        threads: 4,
        sessions: Vec::new(),
        plane_longest: None,
        cancel: None,
    }
}

fn boxed(x: f32, y: f32, w: f32, h: f32) -> Prompt {
    Prompt {
        rect: rect(x, y, w, h),
        points: vec![],
        mask_input: None,
    }
}

/// A 128 × 64 picture with something in every channel.
fn picture() -> Vec<u8> {
    png_of(128, 64, |x, y| {
        [
            ((x * 2) % 256) as u8,
            ((y * 4) % 256) as u8,
            ((x + y) % 256) as u8,
        ]
    })
}

fn embed(png: Vec<u8>) -> Arc<PromptEmbedding> {
    prompt_embedding(embed_request(png)).expect("the embedding")
}

fn field_of(r: Result<impl std::fmt::Debug, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected a refusal by field, got {other:?}"),
    }
}

#[test]
fn a_box_selects_exactly_the_cells_it_covers() {
    let e = embed(picture());
    let p = e.provenance();
    assert_eq!((p.frame_width, p.frame_height), (128, 64));
    assert_eq!((p.grid_width, p.grid_height), (64, 64));
    assert_eq!(
        p.encoder,
        file_identity(&sha256_of(&synthetic("sam_encoder_pool")))
    );
    assert_eq!(
        p.tensors
            .iter()
            .map(|t| (t.name.as_str(), t.shape.clone()))
            .collect::<Vec<_>>(),
        vec![
            ("high_res_feats_0", vec![1, 3, 32, 32]),
            ("high_res_feats_1", vec![1, 3, 16, 16]),
            ("image_embed", vec![1, 3, 8, 8]),
        ]
    );
    let report = e.report().expect("a call's own embedding reports it");
    assert!(
        matches!(&report.model, ModelRan::Onnx { file, .. } if file == "sam_encoder_pool.onnx"),
        "{:?}",
        report.model
    );
    assert_eq!(report.session_wait_ms, None);

    // x 0.25..0.5 of 128 px is grid 16..32 of 64: cells 4..7, frame columns
    // 32..64; y 0.25..0.75 is grid 16..48: cells 4..11, rows 16..48.
    let mut r = prompt_request(&e, boxed(0.25, 0.25, 0.25, 0.5));
    r.candidates = Candidates::Index(0);
    r.bounds_at = Some(0.5);
    let answer = segment_prompt(r).unwrap();
    assert_eq!(
        answer
            .fed
            .iter()
            .map(|f| (f.x, f.y, f.label))
            .collect::<Vec<_>>(),
        vec![(16.0, 16.0, 2.0), (32.0, 48.0, 3.0)]
    );
    assert_eq!(answer.planes.len(), 1);
    let plane = &answer.planes[0];
    assert_eq!(plane.candidate, 0);
    assert_eq!(plane.predicted_iou, 0.6);
    assert_eq!((plane.logits_width, plane.logits_height), (16, 16));
    assert_eq!(
        plane.bounds,
        Some(MaskBounds {
            x: 32,
            y: 16,
            width: 32,
            height: 32
        })
    );
    let (w, h, v) = values(&plane.png);
    assert_eq!((w, h), (128, 64));
    for y in 0..h {
        for x in 0..w {
            let want = if (32..64).contains(&x) && (16..48).contains(&y) {
                1.0
            } else {
                0.0
            };
            assert_eq!(v[(y * w + x) as usize], want, "{x},{y}");
        }
    }
    assert_eq!((plane.raw_min, plane.raw_max), (0.0, 1.0));
    assert_eq!(plane.coverage, 0.125);
    assert!(
        matches!(&answer.model, ModelRan::Onnx { file, .. } if file == "sam_decoder_box.onnx"),
        "{:?}",
        answer.model
    );
    assert!(!answer.mask_input);
}

#[test]
fn the_candidates_returned_are_the_ones_named() {
    let e = embed(picture());
    let base = || prompt_request(&e, boxed(0.25, 0.25, 0.25, 0.5));
    let all = segment_prompt(base()).unwrap();
    assert_eq!(
        all.planes
            .iter()
            .map(|p| (p.candidate, p.predicted_iou))
            .collect::<Vec<_>>(),
        vec![(0, 0.6), (1, 0.5), (2, 0.7)]
    );
    let mut r = base();
    r.candidates = Candidates::HighestPredictedIou;
    let best = segment_prompt(r).unwrap();
    assert_eq!(best.planes.len(), 1);
    assert_eq!(best.planes[0].candidate, 2);
    assert_eq!(best.planes[0].png, all.planes[2].png);
    let mut r = base();
    r.candidates = Candidates::Index(3);
    assert_eq!(field_of(segment_prompt(r)), "candidates");
}

#[test]
fn a_nan_iou_never_wins_and_fails_only_where_it_is_reported() {
    // Candidate 2 (the usual winner at 0.7) answers NaN here. Highest
    // skips it and takes candidate 0 (0.6); All publishes every IoU, so
    // the NaN refuses at the run instead of reaching the report.
    let e = embed(picture());
    let mut r = prompt_request(&e, boxed(0.25, 0.25, 0.25, 0.5));
    r.decoder = decoder("sam_decoder_nan_iou");
    r.candidates = Candidates::HighestPredictedIou;
    let best = segment_prompt(r).unwrap();
    assert_eq!(best.planes.len(), 1);
    assert_eq!(best.planes[0].candidate, 0);
    assert_eq!(best.planes[0].predicted_iou, 0.6);

    let mut r = prompt_request(&e, boxed(0.25, 0.25, 0.25, 0.5));
    r.decoder = decoder("sam_decoder_nan_iou");
    match segment_prompt(r) {
        Err(PixlError::Model { stage, .. }) => assert_eq!(stage, "run"),
        other => panic!("expected a Model refusal, got {other:?}"),
    }
}

#[test]
fn a_previous_answer_comes_back_through_the_mask_input() {
    let e = embed(picture());
    let first = segment_prompt(prompt_request(&e, boxed(0.25, 0.25, 0.25, 0.5))).unwrap();
    // Without a previous answer, candidate 1 is empty.
    assert_eq!(first.planes[1].coverage, 0.0);
    let mut prompt = boxed(0.5, 0.0, 0.5, 1.0);
    prompt.mask_input = Some(first.planes[0].logits.clone());
    let mut r = prompt_request(&e, prompt);
    r.candidates = Candidates::HighestPredictedIou;
    let second = segment_prompt(r).unwrap();
    assert!(second.mask_input);
    // With one, it is the highest (0.9) and is the answer handed back.
    assert_eq!(second.planes[0].candidate, 1);
    assert!((second.planes[0].predicted_iou - 0.9).abs() < 1e-6);
    assert_eq!(second.planes[0].png, first.planes[0].png);
    assert_eq!(second.planes[0].logits, first.planes[0].logits);
    // The wrong size is refused by name.
    let mut prompt = boxed(0.5, 0.0, 0.5, 1.0);
    prompt.mask_input = Some(vec![0.0; 15]);
    assert_eq!(
        field_of(segment_prompt(prompt_request(&e, prompt))),
        "prompt.mask_input"
    );
}

#[test]
fn clicks_reach_the_decoder_with_their_labels() {
    // A flat frame: every pooled embedding holds the frame's own colour, so
    // their means come to 0.2 + 0.4 + 0.6 = 1.2 in all.
    let flat = embed(png_of(48, 32, |_, _| [51, 102, 153]));
    let mut r = prompt_request(
        &flat,
        Prompt {
            rect: None,
            points: vec![
                click(0.1, 0.1, PointLabel::Foreground),
                click(0.9, 0.5, PointLabel::Foreground),
                click(0.5, 1.0, PointLabel::Background),
            ],
            mask_input: None,
        },
    );
    r.candidates = Candidates::Index(2);
    let answer = segment_prompt(r).unwrap();
    assert_eq!(
        answer.fed.iter().map(|f| f.label).collect::<Vec<_>>(),
        vec![1.0, 1.0, 0.0]
    );
    // 0.9 of a 48-pixel frame on a 64-pixel grid.
    assert!((answer.fed[1].x - 57.6).abs() < 1e-4, "{:?}", answer.fed[1]);
    let p = &answer.planes[0];
    assert!(
        (p.raw_min - 2.2).abs() < 1e-5 && (p.raw_max - 2.2).abs() < 1e-5,
        "{p:?}"
    );
    // No box: the box candidate is empty.
    let mut r = prompt_request(
        &flat,
        Prompt {
            rect: None,
            points: vec![click(0.5, 0.5, PointLabel::Foreground)],
            mask_input: None,
        },
    );
    r.candidates = Candidates::Index(0);
    assert_eq!(segment_prompt(r).unwrap().planes[0].coverage, 0.0);
}

/// A tensor as the bytes hold it: its name, shape and values.
type Tensor = (String, Vec<u32>, Vec<f32>);

/// The bytes, read as the module documents them.
fn parse_documented(bytes: &[u8]) -> (String, Vec<Tensor>) {
    struct Cursor<'a>(&'a [u8], usize);
    impl<'a> Cursor<'a> {
        fn take(&mut self, n: usize) -> &'a [u8] {
            let s = &self.0[self.1..self.1 + n];
            self.1 += n;
            s
        }
        fn u32(&mut self) -> u32 {
            let b = self.take(4);
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        }
    }
    let mut c = Cursor(bytes, 0);
    assert_eq!(c.take(8), b"PIXLEMB\0");
    assert_eq!(c.u32(), 2, "version");
    let flags = c.u32();
    assert_eq!(c.take(1), [0], "the encoder is a file");
    let sha: String = c.take(32).iter().map(|b| format!("{b:02x}")).collect();
    let (fw, fh) = (c.u32(), c.u32());
    c.take(3);
    let n = c.u32() as usize;
    c.take(n);
    let grid: Vec<u32> = (0..6).map(|_| c.u32()).collect();
    let count = c.u32();
    let mut tensors = Vec::new();
    for _ in 0..count {
        let n = c.u32() as usize;
        let name = String::from_utf8(c.take(n).to_vec()).unwrap();
        let rank = c.u32();
        let shape: Vec<u32> = (0..rank).map(|_| c.u32()).collect();
        let len: u32 = shape.iter().product();
        let data = c
            .take(len as usize * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        tensors.push((name, shape, data));
    }
    if flags & 1 == 1 {
        c.take((fw * fh) as usize * 2);
        c.take((grid[4] * grid[5]) as usize * 4);
    }
    let body = c.1;
    assert_eq!(
        c.take(32),
        sha2::Sha256::digest(&bytes[..body]).as_slice(),
        "checksum"
    );
    assert_eq!(c.1, bytes.len());
    (sha, tensors)
}

#[test]
fn an_embedding_survives_its_bytes() {
    let flat = png_of(48, 32, |_, _| [51, 102, 153]);
    for guide in [false, true] {
        let mut r = embed_request(flat.clone());
        r.guide = guide;
        let e = prompt_embedding(r).unwrap();
        let bytes = e.to_bytes();
        let (sha, tensors) = parse_documented(&bytes);
        assert_eq!(sha, sha256_of(&synthetic("sam_encoder_pool")));
        let (name, shape, data) = &tensors[2];
        assert_eq!(
            (name.as_str(), shape.clone()),
            ("image_embed", vec![1, 3, 8, 8])
        );
        for (c, want) in [0.2f32, 0.4, 0.6].iter().enumerate() {
            assert!(
                data[c * 64..(c + 1) * 64]
                    .iter()
                    .all(|v| (v - want).abs() < 1e-6),
                "channel {c}"
            );
        }
        let back = PromptEmbedding::from_bytes(bytes.clone()).unwrap();
        assert_eq!(back.provenance(), e.provenance());
        assert_eq!(back.provenance().guide, guide);
        assert_eq!(back.report(), None);
        assert_eq!(back.to_bytes(), bytes);
        let decode = |e: &Arc<PromptEmbedding>| {
            let mut r = prompt_request(e, boxed(0.1, 0.2, 0.5, 0.5));
            if guide {
                r.upsample = PlaneUpsample::Guided {
                    radius: 0.1,
                    epsilon: 1e-3,
                };
            }
            segment_prompt(r).unwrap().planes
        };
        assert_eq!(decode(&e), decode(&back));
    }
    // Not an embedding at all.
    assert_eq!(
        field_of(PromptEmbedding::from_bytes(
            b"PIXLEMB\0 but not one".to_vec()
        )),
        "bytes"
    );
}

#[test]
fn the_embedding_and_its_planes_are_the_same_at_any_thread_count() {
    let run = |threads| {
        let mut r = embed_request(picture());
        r.guide = true;
        r.threads = threads;
        let e = prompt_embedding(r).unwrap();
        let mut d = prompt_request(&e, boxed(0.2, 0.1, 0.5, 0.6));
        d.upsample = PlaneUpsample::Guided {
            radius: 0.1,
            epsilon: 1e-3,
        };
        d.threads = threads;
        (e.to_bytes(), segment_prompt(d).unwrap().planes)
    };
    assert_eq!(run(1), run(7));
}

#[test]
fn the_embedding_describes_the_oriented_frame() {
    let mut r = embed_request(picture());
    r.orientation = Orientation::Rotate90;
    let e = prompt_embedding(r).unwrap();
    let p = e.provenance();
    // The graph image is already oriented, so the embedding records unturned.
    assert_eq!(
        (p.frame_width, p.frame_height, p.orientation),
        (64, 128, Orientation::Normal)
    );
    let mut d = prompt_request(&e, boxed(0.0, 0.5, 1.0, 0.5));
    d.candidates = Candidates::Index(0);
    d.bounds_at = Some(0.5);
    let plane = &segment_prompt(d).unwrap().planes[0];
    let (w, h, _) = values(&plane.png);
    assert_eq!((w, h), (64, 128));
    assert_eq!(
        plane.bounds,
        Some(MaskBounds {
            x: 0,
            y: 64,
            width: 64,
            height: 64
        })
    );
}

#[test]
fn the_prompt_calls_run_on_sessions_exactly_as_on_fresh_loads() {
    let encoder_session = ModelSession::load(encoder().model, None).unwrap();
    let decoder_session = ModelSession::load(decoder("sam_decoder_box").model, None).unwrap();
    let fresh = embed(picture());
    let mut r = embed_request(picture());
    r.sessions = vec![encoder_session.clone()];
    let held = prompt_embedding(r).unwrap();
    assert_eq!(held.to_bytes(), fresh.to_bytes());
    let report = held.report().unwrap();
    assert_eq!(report.model_load_ms, 0);
    assert!(report.session_wait_ms.is_some());
    // The session keeps the digest after its first use.
    let mut r = embed_request(picture());
    r.sessions = vec![encoder_session];
    assert_eq!(prompt_embedding(r).unwrap().report().unwrap().hash_ms, 0);

    let a = segment_prompt(prompt_request(&fresh, boxed(0.1, 0.1, 0.3, 0.3))).unwrap();
    let mut r = prompt_request(&fresh, boxed(0.1, 0.1, 0.3, 0.3));
    r.sessions = vec![decoder_session.clone()];
    let b = segment_prompt(r).unwrap();
    assert_eq!(a.planes, b.planes);
    assert_eq!((b.model_load_ms, a.session_wait_ms), (0, None));
    assert!(b.session_wait_ms.is_some());
    // A graph's sessions are every node's: each node leaves the other's
    // alone and loads its own.
    let mut r = prompt_request(&fresh, boxed(0.1, 0.1, 0.3, 0.3));
    r.sessions = vec![ModelSession::load(encoder().model, None).unwrap()];
    assert_eq!(segment_prompt(r).unwrap().session_wait_ms, None);
    let mut r = embed_request(picture());
    r.sessions = vec![decoder_session];
    let embedding = prompt_embedding(r).unwrap();
    assert_eq!(embedding.report().unwrap().session_wait_ms, None);
}

#[test]
fn every_refusal_names_its_field() {
    let e = embed(picture());
    let ok = || prompt_request(&e, boxed(0.1, 0.1, 0.3, 0.3));
    let check = |what: &str, r: PromptSegmentRequest| {
        let field = field_of(segment_prompt(r));
        assert_eq!(field, what);
    };
    let mut r = ok();
    r.embedding = None;
    check("embedding", r);
    let mut r = ok();
    r.decoder.encoder = file_identity(&"0".repeat(64));
    check("decoder.encoder", r);
    let mut r = ok();
    r.decoder.encoder = file_identity("XYZ");
    check("decoder.encoder.sha256", r);
    let mut r = ok();
    r.decoder.mask_input = "point_labels".into();
    check("decoder.mask_input", r);
    let mut r = ok();
    r.decoder.masks = String::new();
    check("decoder.masks", r);
    let mut r = ok();
    r.prompt.rect = None;
    check("prompt", r);
    for bad in [
        rect(-0.1, 0.0, 0.5, 0.5),
        rect(0.6, 0.0, 0.5, 0.5),
        rect(0.1, 0.1, 0.0, 0.5),
        rect(0.1, f32::NAN, 0.2, 0.2),
    ] {
        let mut r = ok();
        r.prompt.rect = bad;
        check("prompt.rect", r);
    }
    let mut r = ok();
    r.prompt.points = vec![click(1.5, 0.5, PointLabel::Foreground)];
    check("prompt.points[0].at.x", r);
    let mut r = ok();
    r.prompt.points = vec![click(0.5, 0.5, PointLabel::Foreground); 65];
    check("prompt.points", r);
    let mut r = ok();
    r.prompt.mask_input = Some(vec![f32::INFINITY; 256]);
    check("prompt.mask_input", r);
    let mut r = ok();
    r.upsample = PlaneUpsample::Guided {
        radius: 0.1,
        epsilon: 1e-3,
    };
    check("upsample", r);
    let mut r = ok();
    r.upsample = PlaneUpsample::Resample {
        kernel: Resampler::Ai,
    };
    check("upsample.kernel", r);
    let mut r = ok();
    r.bounds_at = Some(2.0);
    check("bounds_at", r);
    let mut r = ok();
    r.threads = 0;
    check("threads", r);
    let mut r = ok();
    r.decoder.model = model(synthetic("sam_decoder_extra"));
    check("decoder.model", r);
    let mut r = ok();
    r.decoder.model = model(synthetic("sam_decoder_wide"));
    check("embedding", r);
    let mut r = ok();
    r.decoder.point_coords = "coords".into();
    check("decoder.point_coords", r);
    let mut r = ok();
    r.decoder.iou_predictions = "scores".into();
    check("decoder.iou_predictions", r);

    // The encoder's own.
    let refuse = |what: &str, tweak: &dyn Fn(&mut PromptEmbeddingRequest)| {
        let mut r = embed_request(picture());
        tweak(&mut r);
        assert_eq!(field_of(prompt_embedding(r)), what);
    };
    refuse("encoder.embedding", &|r| r.encoder.embedding.clear());
    refuse("encoder.embedding[1]", &|r| {
        r.encoder.embedding = vec!["image_embed".into(), "image_embed".into()]
    });
    refuse("encoder.embedding[0]", &|r| {
        r.encoder.embedding = vec!["features".into()]
    });
    refuse("encoder.resampler", &|r| {
        r.encoder.resampler = Resampler::Ai
    });
    refuse("encoder.input.name", &|r| {
        r.encoder.input.name = "pixels".into()
    });
    refuse("encoder.size", &|r| {
        r.encoder.size = SegmentSize::Fixed {
            width: 32,
            height: 32,
        }
    });
    refuse("encoder.model.model_path", &|r| {
        onnx_mut(&mut r.encoder.model).model_path = String::new()
    });
    refuse("raw", &|r| {
        r.raw = Some(RawMode::EmbeddedPreview);
    });
    refuse("threads", &|r| r.threads = 0);
}

// ── SAM 2.1 on a photograph ──────────────────────────────────────────────────

/// One size of SAM 2.1: its two graphs (`tests/models/fetch.sh`) and the
/// encoder's SHA-256, which an embedding records and the decoder names.
struct Sam {
    name: &'static str,
    encoder: &'static str,
    decoder: &'static str,
    encoder_sha256: &'static str,
}

const SAM_TINY: Sam = Sam {
    name: "Hiera-Tiny",
    encoder: "sam2.1_hiera_tiny.encoder.onnx",
    decoder: "sam2.1_hiera_tiny.decoder.onnx",
    encoder_sha256: "667384d1e686de6828b841ac8a24db0fafa2b3452494225f82eeedac56141230",
};

/// Its weights stored as float16 and computed in float32
/// (`tests/models/export/fp16_storage.py`), as it ships.
const SAM_BASE_PLUS: Sam = Sam {
    name: "Hiera-Base+",
    encoder: "sam2.1_hiera_base_plus.encoder.fp16s.onnx",
    decoder: "sam2.1_hiera_base_plus.decoder.onnx",
    encoder_sha256: "0883b98aee673694bc16c69f104cd37a87af6a2ee8961d74afde5dde063647f5",
};

/// Every size the roster carries, smallest first. Hiera-Small was retired:
/// no faster than Tiny, a lower IoU, and it ranked
/// a small part first on the sky box below.
const SAM_SIZES: [&Sam; 2] = [&SAM_TINY, &SAM_BASE_PLUS];

fn sam_encoder() -> PromptEncoder {
    sam_encoder_of(&SAM_TINY)
}

fn sam_decoder() -> PromptDecoder {
    sam_decoder_of(&SAM_TINY)
}

fn sam_encoder_of(sam: &Sam) -> PromptEncoder {
    let imagenet = |r, g, b| Rgb { r, g, b };
    PromptEncoder {
        model: model(asset(sam.encoder)),
        model_space: ModelSpace::Srgb,
        input: TensorSpec {
            name: "image".into(),
            layout: TensorLayout::Nchw,
            order: ChannelOrder::Rgb,
            element: TensorElement::F32,
            mean: imagenet(0.485, 0.456, 0.406),
            std: imagenet(0.229, 0.224, 0.225),
        },
        scale: InputScale::Unit,
        size: SegmentSize::Fixed {
            width: 1024,
            height: 1024,
        },
        fit: SegmentFit::Stretch,
        resampler: Resampler::Bilinear,
        embedding: vec![
            "high_res_feats_0".into(),
            "high_res_feats_1".into(),
            "image_embed".into(),
        ],
    }
}

fn sam_decoder_of(sam: &Sam) -> PromptDecoder {
    PromptDecoder {
        model: model(asset(sam.decoder)),
        encoder: file_identity(sam.encoder_sha256),
        ..decoder("sam_decoder_box")
    }
}

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

/// The road photograph at 640 × 427, sRGB, 8-bit RGB.
fn road() -> Image {
    let png = written_bytes(
        convert(ConvertRequest {
            source: Source::Path(fixture("jpeg_test.jpeg")),
            sink: Sink::Bytes,
            input: InputFormat::Jpeg,
            resize: Resize::Exact {
                width: 640,
                height: 427,
            },
            resampler: Resampler::Lanczos3,
            pixel: PixelSpec {
                depth: Some(Depth::Eight),
                channels: Some(3),
            },
            encode: png_encode(),
            metadata: MetadataPolicy::strip_all(),
            colour: ColourPolicy::ConvertTo {
                to: ColourSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: true,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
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
        })
        .unwrap(),
    );
    decode_png(&png)
}

/// The road with a shaded orange ball pasted in (as `tests/segment.rs` makes
/// it), and the ball's exact mask.
fn ball_on_the_road() -> (Vec<u8>, Vec<bool>, u32, u32) {
    let bg = road();
    let (w, h) = (bg.width, bg.height);
    let (cx, cy, r) = (400.0, 250.0, 110.0);
    let png = png_of(w, h, |x, y| {
        let at = ((y * w + x) * 3) as usize;
        let (dx, dy) = ((x as f64 + 0.5 - cx) / r, (y as f64 + 0.5 - cy) / r);
        let d2 = dx * dx + dy * dy;
        if d2 < 1.0 {
            let nz = (1.0 - d2).sqrt();
            let lambert = (-0.45 * dx - 0.55 * dy + 0.70 * nz).max(0.0);
            let shade = 0.25 + 0.75 * lambert;
            let spec = lambert.powi(24) * 0.6;
            [
                ((0.95 * shade + spec).min(1.0) * 255.0).round() as u8,
                ((0.42 * shade + spec).min(1.0) * 255.0).round() as u8,
                ((0.08 * shade + spec).min(1.0) * 255.0).round() as u8,
            ]
        } else {
            [bg.data[at], bg.data[at + 1], bg.data[at + 2]]
        }
    });
    let mut mask = vec![false; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
            mask[(y * w + x) as usize] = dx * dx + dy * dy < r * r;
        }
    }
    (png, mask, w, h)
}

fn iou(plane: &[f64], truth: &[bool]) -> f64 {
    let (mut both, mut either) = (0usize, 0usize);
    for (&v, &t) in plane.iter().zip(truth) {
        let s = v >= 0.5;
        both += usize::from(s && t);
        either += usize::from(s || t);
    }
    both as f64 / either as f64
}

fn sam_embedding(sam: &Sam, png: Vec<u8>, guide: bool) -> Arc<PromptEmbedding> {
    let mut r = embed_request(png);
    r.encoder = sam_encoder_of(sam);
    r.guide = guide;
    let e = prompt_embedding(r).expect("SAM 2.1's embedding");
    let report = e.report().unwrap();
    eprintln!(
        "SAM 2.1 {} encoder: decode {} ms, hash {} ms, load {} ms, run {} ms",
        sam.name, report.decode_ms, report.hash_ms, report.model_load_ms, report.model_ms
    );
    assert_eq!(e.provenance().encoder, file_identity(sam.encoder_sha256));
    e
}

fn sam_prompt(
    sam: &Sam,
    e: &Arc<PromptEmbedding>,
    prompt: Prompt,
    upsample: PlaneUpsample,
) -> PromptPlane {
    let mut r = prompt_request(e, prompt);
    r.decoder = sam_decoder_of(sam);
    r.activation = Activation::Sigmoid;
    r.candidates = Candidates::HighestPredictedIou;
    r.upsample = upsample;
    r.bounds_at = Some(0.5);
    let report = segment_prompt(r).expect("SAM 2.1's answer");
    eprintln!(
        "SAM 2.1 {} decoder: load {} ms, run {} ms, planes {} ms; candidate {} (predicted IoU {:.3})",
        sam.name,
        report.model_load_ms,
        report.model_ms,
        report.planes_ms,
        report.planes[0].candidate,
        report.planes[0].predicted_iou
    );
    report.planes.into_iter().next().unwrap()
}

#[test]
fn sam_finds_the_ball_inside_a_box_around_it() {
    let (png, truth, w, h) = ball_on_the_road();
    // The ball spans (290, 140)–(510, 360); the box leaves 4 px around it.
    let around = boxed(
        286.0 / w as f32,
        136.0 / h as f32,
        228.0 / w as f32,
        228.0 / h as f32,
    );
    for sam in SAM_SIZES {
        let e = sam_embedding(sam, png.clone(), true);
        for upsample in [
            PlaneUpsample::Resample {
                kernel: Resampler::Bilinear,
            },
            PlaneUpsample::Guided {
                radius: 0.01,
                epsilon: 1e-3,
            },
        ] {
            let plane = sam_prompt(sam, &e, around.clone(), upsample);
            let (pw, ph, v) = values(&plane.png);
            assert_eq!((pw, ph), (w, h));
            let score = iou(&v, &truth);
            eprintln!(
                "{} {upsample:?}: IoU {score:.4}, coverage {:.4} (truth {:.4}), bounds {:?}",
                sam.name,
                plane.coverage,
                truth.iter().filter(|&&t| t).count() as f64 / truth.len() as f64,
                plane.bounds
            );
            assert!(score > 0.9, "{} {upsample:?}: IoU {score}", sam.name);
            let b = plane.bounds.expect("the ball is found");
            assert!(
                b.x.abs_diff(290) <= 6
                    && b.y.abs_diff(140) <= 6
                    && (b.x + b.width).abs_diff(510) <= 6,
                "{} {b:?}",
                sam.name
            );
        }
    }
}

/// The mean of `v` over a rectangle of fractions of the frame.
fn mean_in(v: &[f64], w: u32, h: u32, (x0, y0, x1, y1): (f64, f64, f64, f64)) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for y in (y0 * h as f64) as u32..(y1 * h as f64) as u32 {
        for x in (x0 * w as f64) as u32..(x1 * w as f64) as u32 {
            sum += v[(y * w + x) as usize];
            n += 1;
        }
    }
    sum / n as f64
}

#[test]
fn sam_selects_the_sky_from_a_box_on_it() {
    let photo = road();
    let png = encode_png_image(&photo, PngCompression::Fast, PngFilter::NoFilter);
    for sam in SAM_SIZES {
        let e = sam_embedding(sam, png.clone(), false);
        let mut r = prompt_request(&e, boxed(0.3, 0.0, 0.3, 0.4));
        r.decoder = sam_decoder_of(sam);
        r.activation = Activation::Sigmoid;
        r.candidates = Candidates::All;
        let report = segment_prompt(r).expect("SAM 2.1's answer");
        // Open sky between the branches (the box itself reaches into them).
        let sky: Vec<(u32, f32, f64, f64, f64)> = report
            .planes
            .iter()
            .map(|plane| {
                let (w, h, v) = values(&plane.png);
                let sky = mean_in(&v, w, h, (0.45, 0.02, 0.52, 0.14));
                let road = mean_in(&v, w, h, (0.1, 0.8, 0.5, 0.95));
                let trees = mean_in(&v, w, h, (0.02, 0.3, 0.15, 0.6));
                eprintln!(
                    "{} candidate {} (predicted IoU {:.3}): sky {sky:.3}, road {road:.3}, trees {trees:.3}, coverage {:.3}",
                    sam.name, plane.candidate, plane.predicted_iou, plane.coverage
                );
                (plane.candidate, plane.predicted_iou, sky, road, trees)
            })
            .collect();
        let selects = |&(_, _, sky, road, trees): &(u32, f32, f64, f64, f64)| {
            sky > 0.9 && road < 0.1 && trees < 0.1
        };
        assert!(
            sky.iter().any(selects),
            "{}: no candidate selects the sky",
            sam.name
        );
        // The box takes in branches too, so it is ambiguous; Tiny and Base+
        // both rank the sky first (the retired Small put a small part first).
        let best = sky
            .iter()
            .fold(None, |b: Option<&(u32, f32, f64, f64, f64)>, c| match b {
                Some(b) if b.1 >= c.1 => Some(b),
                _ => Some(c),
            })
            .unwrap();
        assert!(
            selects(best),
            "{}: the highest predicted IoU, candidate {}",
            sam.name,
            best.0
        );
    }
}

// ── Planes at a preview's size, and cancelling ───────────────────────────────

#[test]
fn a_box_at_a_preview_size_selects_the_same_cells_smaller() {
    let e = embed(picture()); // 128 × 64
    let run = |longest| {
        let mut r = prompt_request(&e, boxed(0.25, 0.25, 0.25, 0.5));
        r.candidates = Candidates::Index(0);
        r.bounds_at = Some(0.5);
        r.plane_longest = longest;
        segment_prompt(r).unwrap()
    };
    let full = run(None);
    assert_eq!((full.plane_width, full.plane_height), (128, 64));
    assert_eq!(run(Some(128)).planes, full.planes);
    let preview = run(Some(32));
    assert_eq!((preview.frame_width, preview.frame_height), (128, 64));
    assert_eq!((preview.plane_width, preview.plane_height), (32, 16));
    let plane = &preview.planes[0];
    // Frame columns 32..64 and rows 16..48 are the preview's 8..16 and 4..12.
    let (w, h, v) = values(&plane.png);
    assert_eq!((w, h), (32, 16));
    for y in 0..h {
        for x in 0..w {
            let want = if (8..16).contains(&x) && (4..12).contains(&y) {
                1.0
            } else {
                0.0
            };
            assert_eq!(v[(y * w + x) as usize], want, "{x},{y}");
        }
    }
    assert_eq!(plane.coverage, 0.125);
    // Bounds in frame pixels, and the same logits to refine with.
    assert_eq!(plane.bounds, full.planes[0].bounds);
    assert_eq!(plane.logits, full.planes[0].logits);
}

#[test]
fn a_guided_plane_at_a_preview_size_is_the_same_at_any_thread_count() {
    let mut r = embed_request(picture());
    r.guide = true;
    let e = prompt_embedding(r).unwrap();
    let run = |longest, threads| {
        let mut d = prompt_request(&e, boxed(0.2, 0.1, 0.5, 0.6));
        d.upsample = PlaneUpsample::Guided {
            radius: 0.1,
            epsilon: 1e-3,
        };
        d.plane_longest = longest;
        d.threads = threads;
        segment_prompt(d).unwrap().planes
    };
    assert_eq!(run(Some(128), 4), run(None, 4));
    let preview = run(Some(48), 1);
    assert_eq!(preview, run(Some(48), 7));
    let (w, h, _) = values(&preview[0].png);
    assert_eq!((w, h), (48, 24));
}

#[test]
fn a_plane_larger_than_the_embeddings_frame_is_refused_before_the_decoder_loads() {
    let e = embed(picture());
    for longest in [0, 129] {
        let mut r = prompt_request(&e, boxed(0.1, 0.1, 0.5, 0.5));
        onnx_mut(&mut r.decoder.model).model_path = "/nonexistent/decoder.onnx".into();
        r.plane_longest = Some(longest);
        assert_eq!(field_of(segment_prompt(r)), "plane_longest", "{longest}");
    }
}

#[test]
fn a_cancelled_prompt_call_stops_and_an_uncancelled_one_changes_nothing() {
    let token = CancelToken::new();
    let mut r = embed_request(picture());
    r.cancel = Some(token.clone());
    let e = prompt_embedding(r.clone()).unwrap();
    assert_eq!(e.to_bytes(), embed(picture()).to_bytes());
    let mut d = prompt_request(&e, boxed(0.2, 0.1, 0.5, 0.6));
    d.cancel = Some(token.clone());
    assert_eq!(
        segment_prompt(d.clone()).unwrap().planes,
        segment_prompt(prompt_request(&e, boxed(0.2, 0.1, 0.5, 0.6)))
            .unwrap()
            .planes
    );
    token.cancel();
    assert_eq!(
        prompt_embedding(r).map(|_| ()),
        Err(PixlError::Cancelled {
            stage: "decode".into()
        })
    );
    assert_eq!(
        segment_prompt(d).map(|_| ()),
        Err(PixlError::Cancelled {
            stage: "model".into()
        })
    );
}

/// Cancel the call `at` after it starts, from another thread: what it
/// returned, and how long after the cancel actually fired it came back
/// (`None` when it came back first).
fn cancelled_after<T>(
    at: Duration,
    call: impl FnOnce(Arc<CancelToken>) -> Result<T, PixlError>,
) -> (Result<T, PixlError>, Option<Duration>) {
    let token = CancelToken::new();
    std::thread::scope(|s| {
        let t = token.clone();
        let fired = s.spawn(move || {
            std::thread::sleep(at);
            t.cancel();
            Instant::now()
        });
        let got = call(token);
        let back = Instant::now();
        let fired = fired.join().expect("the cancelling thread");
        (got, back.checked_duration_since(fired))
    })
}

/// Cancel a call that runs one model partway through the run, however busy
/// the machine is, and return how long after the cancel it stopped. The
/// cancel is aimed at the middle of the run an uncancelled call took
/// (`total`, of which `run` the model), then moved by bisection: earlier
/// when the call finished first, later when it stopped before the model.
/// The stop must come within a run's length (at least 500 ms) of the cancel.
fn stops_mid_run<T>(
    total: Duration,
    run: Duration,
    call: impl Fn(Arc<CancelToken>) -> Result<T, PixlError>,
) -> Duration {
    let bound = run.max(Duration::from_millis(500));
    let (mut early, mut late): (Duration, Option<Duration>) = (Duration::ZERO, None);
    let mut at = total.saturating_sub(run) + run / 2;
    for _ in 0..8 {
        match cancelled_after(at, &call) {
            (Err(PixlError::Cancelled { stage }), after) if stage == "model" => {
                let after = after.expect("a cancelled call comes back after its cancel");
                assert!(
                    after < bound,
                    "stopped {after:?} after the cancel; a run is {run:?}"
                );
                return after;
            }
            (Err(PixlError::Cancelled { .. }), _) => early = at,
            (Ok(_), _) => late = Some(at),
            (Err(e), _) => panic!("{e:?}"),
        }
        at = match late {
            Some(late) => (early + late) / 2,
            None => at * 3 / 2,
        };
    }
    panic!("eight cancels never landed in the model's stage ({total:?} a call, {run:?} the model)");
}

#[test]
fn sam_finds_the_ball_at_a_preview_size() {
    let (png, _, w, h) = ball_on_the_road(); // 640 × 427, the ball r 110 at (400, 250)
    let e = sam_embedding(&SAM_TINY, png, true);
    let around = boxed(
        286.0 / w as f32,
        136.0 / h as f32,
        228.0 / w as f32,
        228.0 / h as f32,
    );
    for upsample in [
        PlaneUpsample::Resample {
            kernel: Resampler::Bilinear,
        },
        PlaneUpsample::Guided {
            radius: 0.01,
            epsilon: 1e-3,
        },
    ] {
        let mut r = prompt_request(&e, around.clone());
        r.decoder = sam_decoder();
        r.activation = Activation::Sigmoid;
        r.candidates = Candidates::HighestPredictedIou;
        r.upsample = upsample;
        r.bounds_at = Some(0.5);
        r.plane_longest = Some(320);
        let report = segment_prompt(r).unwrap();
        assert_eq!((report.plane_width, report.plane_height), (320, 214));
        let plane = &report.planes[0];
        let (pw, ph, v) = values(&plane.png);
        assert_eq!((pw, ph), (320, 214));
        let truth: Vec<bool> = (0..ph)
            .flat_map(|y| {
                (0..pw).map(move |x| {
                    let fx = (x as f64 + 0.5) * w as f64 / pw as f64;
                    let fy = (y as f64 + 0.5) * h as f64 / ph as f64;
                    (fx - 400.0).powi(2) + (fy - 250.0).powi(2) < 110.0 * 110.0
                })
            })
            .collect();
        let score = iou(&v, &truth);
        eprintln!(
            "{upsample:?} at 320 × 214: IoU {score:.4}, bounds {:?}, decoder {} ms, planes {} ms",
            plane.bounds, report.model_ms, report.planes_ms
        );
        assert!(score > 0.9, "{upsample:?}: IoU {score}");
        let b = plane.bounds.expect("the ball is found");
        assert!(
            b.x.abs_diff(290) <= 8 && b.y.abs_diff(140) <= 8 && (b.x + b.width).abs_diff(510) <= 8,
            "{b:?}"
        );
    }
}

#[test]
fn a_cancel_stops_the_encoder_mid_run() {
    let (png, _, _, _) = ball_on_the_road();
    let mut r = embed_request(png);
    r.encoder = sam_encoder();
    r.sessions = vec![ModelSession::load(sam_encoder().model, None).unwrap()];
    // Twice uncancelled on the session (the first hashes the encoder): the
    // second is how long a call takes.
    prompt_embedding(r.clone()).unwrap();
    let started = Instant::now();
    let whole = prompt_embedding(r.clone()).unwrap();
    let total = started.elapsed();
    let run = Duration::from_millis(whole.report().unwrap().model_ms);
    let after = stops_mid_run(total, run, |token| {
        let mut r = r.clone();
        r.cancel = Some(token);
        prompt_embedding(r).map(|_| ())
    });
    eprintln!(
        "SAM 2.1 encoder: {} ms a call, the model {} ms; stopped {} ms after the cancel",
        total.as_millis(),
        run.as_millis(),
        after.as_millis()
    );
    // The session runs on after a stopped run, to the same bytes.
    assert_eq!(prompt_embedding(r).unwrap().to_bytes(), whole.to_bytes());
}
