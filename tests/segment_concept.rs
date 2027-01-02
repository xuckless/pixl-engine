//! `segment_concept` on SAM 3 and EfficientSAM3 EV-M, by the refs
//! `tests/models/roster.json` carries (Pass 91): a red disc pasted onto
//! the road photograph, found by name and by an exemplar box, a phrase that
//! is not there found nowhere, and the box beside SAM 2.1 Tiny's answer to
//! the same box (where the two overlap).
//!
//! Both are on-demand downloads, PIXL's exports on Hugging Face:
//! SAM 3 is 1.7 GB and EfficientSAM3 0.38 GB, so
//! `tests/models/fetch.sh` fetches them only when asked, CI never does, and
//! every test is `#[ignore]`, run by hand:
//!
//! ```sh
//! PIXL_FETCH_SAM3=1 PIXL_FETCH_EFFICIENTSAM3=1 sh tests/models/fetch.sh
//! cargo test --profile ci --features enhance --test segment_concept -- --ignored --nocapture
//! ```
//!
//! The roster names SAM 3's float16-storage encoders; the float32 pair they
//! were made from (`tests/models/export/export_sam3.py`, then
//! `fp16_storage.py`) is not hosted. The fp16 encoders gave the float32
//! masks (IoU 1.0000, scores equal to 3 places; H5–H7).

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

fn decode_to_image(input: InputFormat, bytes: &[u8]) -> Image {
    let info = probe(Source::Bytes(bytes.to_vec())).unwrap();
    let colour = if info.has_icc || info.has_cicp {
        ColourPolicy::Preserve
    } else {
        ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        }
    };
    let report = convert(ConvertRequest {
        source: Source::Bytes(bytes.to_vec()),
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
        colour,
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
    .unwrap();
    decode_png(&written_bytes(report))
}

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn asset(name: &str) -> String {
    let path = repo("tests/models").join(name);
    assert!(
        path.exists(),
        "missing {}: SAM 3 and EfficientSAM3 come from tests/models/fetch.sh with PIXL_FETCH_SAM3=1 and PIXL_FETCH_EFFICIENTSAM3=1, the tokenizer and SAM 2.1 from tests/models/fetch.sh",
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

/// The entry's ref with its holes filled for this machine, as `index.js` fills them.
fn filled(id: &str) -> Value {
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
    let host = json!({
        "runtime_library": runtime_library(),
        "provider": "Cpu",
        "session": { "threads": 8, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] },
    });
    fill(&entry(id)["ref"], &host)
}

fn part<T: serde::de::DeserializeOwned>(r: &Value, key: &str) -> T {
    serde_json::from_value(r[key].clone()).unwrap_or_else(|e| panic!("{key}: {e}"))
}

const PLANES: PlanePng = PlanePng {
    compression: PngCompression::Fast,
    filter: PngFilter::NoFilter,
};

const GUIDED: PlaneUpsample = PlaneUpsample::Guided {
    radius: 0.02,
    epsilon: 1e-3,
};

/// A 768×512 window of the road photograph with a red disc pasted in (as
/// `tests/ai_remove.rs`), as PNG, and the disc in pixels.
fn photo_with_disc() -> (Vec<u8>, (f64, f64, f64)) {
    let src = decode_to_image(
        InputFormat::Jpeg,
        &std::fs::read(repo("tests/images/jpeg_test.jpeg")).unwrap(),
    );
    let (w, h, x0, y0) = (768usize, 512usize, 1400usize, 2600usize);
    let mut data = Vec::with_capacity(w * h * 3);
    for y in y0..y0 + h {
        let row = (y * src.width as usize + x0) * 3;
        data.extend_from_slice(&src.data[row..row + w * 3]);
    }
    let disc = (380.0, 330.0, 40.0);
    for y in 0..h {
        for x in 0..w {
            if (x as f64 + 0.5 - disc.0).hypot(y as f64 + 0.5 - disc.1) < disc.2 {
                data[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[234, 16, 12]);
            }
        }
    }
    let img = Image {
        width: w as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    let png = encode_png_image(&img, PngCompression::Fast, PngFilter::NoFilter);
    (png, disc)
}

/// The disc's box in fractions of the 768×512 frame, a little wider.
fn disc_box((cx, cy, r): (f64, f64, f64)) -> CropRect {
    let r = r * 1.2;
    CropRect {
        x: ((cx - r) / 768.0) as f32,
        y: ((cy - r) / 512.0) as f32,
        width: (2.0 * r / 768.0) as f32,
        height: (2.0 * r / 512.0) as f32,
    }
}

fn mask_iou(png: &[u8], (cx, cy, r): (f64, f64, f64)) -> f64 {
    let img = decode_png(png);
    let (mut both, mut either) = (0usize, 0usize);
    for (i, c) in img.data.as_chunks::<2>().0.iter().enumerate() {
        let s = u16::from_ne_bytes([c[0], c[1]]) as f64 / 65535.0 >= 0.5;
        let (x, y) = (
            (i % img.width as usize) as f64 + 0.5,
            (i / img.width as usize) as f64 + 0.5,
        );
        let t = (x - cx).hypot(y - cy) < r;
        both += usize::from(s && t);
        either += usize::from(s || t);
    }
    both as f64 / either as f64
}

fn rect_iou(a: CropRect, b: CropRect) -> f64 {
    let ix = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
    let iy = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
    let inter = (ix.max(0.0) * iy.max(0.0)) as f64;
    inter / ((a.width * a.height + b.width * b.height) as f64 - inter)
}

/// A concept segmenter on the disc picture: its embedding once, then
/// `prompt` with `exemplars`.
struct Concept {
    reference: Value,
    embedding: Arc<PromptEmbedding>,
    embed_ms: u128,
}

impl Concept {
    fn new(id: &str, png: &[u8]) -> Concept {
        Concept::with(filled(id), png)
    }

    fn with(reference: Value, png: &[u8]) -> Concept {
        let started = std::time::Instant::now();
        let embedding = prompt_embedding(PromptEmbeddingRequest {
            source: Source::Bytes(png.to_vec()),
            input: InputFormat::Png,
            raw: None,
            gain_map: None,
            orientation: Orientation::Normal,
            lens: None,
            encoder: part(&reference, "encoder"),
            guide: true,
            threads: 8,
            limits: None,
            sessions: Vec::new(),
            cancel: None,
        })
        .expect("the embedding");
        Concept {
            reference,
            embedding,
            embed_ms: started.elapsed().as_millis(),
        }
    }

    fn run(&self, text: &str, exemplars: Vec<ConceptExemplar>) -> ConceptSegmentReport {
        self.run_with(text, exemplars, GUIDED)
    }

    fn run_with(
        &self,
        text: &str,
        exemplars: Vec<ConceptExemplar>,
        upsample: PlaneUpsample,
    ) -> ConceptSegmentReport {
        let seg = &self.reference["segment"];
        segment_concept(ConceptSegmentRequest {
            embedding: Some(self.embedding.clone()),
            text_encoder: part(&self.reference, "text_encoder"),
            decoder: part(&self.reference, "decoder"),
            prompt: ConceptPrompt {
                text: text.into(),
                exemplars,
            },
            min_score: seg["min_score"].as_f64().unwrap() as f32,
            max_instances: seg["max_instances"].as_u64().unwrap() as u32,
            activation: serde_json::from_value(seg["activation"].clone()).unwrap(),
            upsample,
            bounds_at: None,
            png: PLANES,
            threads: 8,
            plane_longest: None,
            sessions: Vec::new(),
            cancel: None,
        })
        .unwrap_or_else(|e| panic!("`{text}`: {e:?}"))
    }
}

/// The same prompt's best instance upsampled both ways (the same embedding
/// and decoder logits): the guided filter the tests use and bilinear, as
/// upstream's processor does, each mask's IoU by `iou` (Pass 93).
fn upsamples(
    c: &Concept,
    what: &str,
    text: &str,
    exemplars: Vec<ConceptExemplar>,
    iou: impl Fn(&[u8]) -> f64,
) {
    let bilinear = PlaneUpsample::Resample {
        kernel: Resampler::Bilinear,
    };
    let row: Vec<String> = [("guided", GUIDED), ("bilinear", bilinear)]
        .into_iter()
        .map(|(name, up)| {
            let r = c.run_with(text, exemplars.clone(), up);
            r.instances
                .first()
                .map(|i| format!("{name} {:.4}", iou(&i.png)))
                .unwrap_or_else(|| format!("{name}: nothing"))
        })
        .collect();
    eprintln!("{what}, upsampled: {}", row.join(", "));
}

/// By name, by an exemplar box, and a phrase that is not there. With
/// `masks_held` false the masks are reported, not held to 0.8.
fn finds_the_disc(id: &str, masks_held: bool) -> Concept {
    let (png, disc) = photo_with_disc();
    let c = Concept::new(id, &png);
    let truth = disc_box(disc);
    let named = c.run("red ball", vec![]);
    let boxed = c.run(
        "visual",
        vec![ConceptExemplar {
            rect: truth,
            positive: true,
        }],
    );
    let absent = c.run("zebra", vec![]);
    for (what, r) in [
        ("\"red ball\"", &named),
        ("an exemplar box", &boxed),
        ("\"zebra\"", &absent),
    ] {
        eprintln!(
            "{id} {what}: presence {:.3}, {} instances{}; embedding {} ms, text {} ms, decoder {} ms",
            r.presence,
            r.instances.len(),
            r.instances
                .first()
                .map(|i| format!(
                    " (best score {:.3}, box IoU {:.3}, mask IoU {:.3})",
                    i.score,
                    rect_iou(i.rect, truth),
                    mask_iou(&i.png, disc)
                ))
                .unwrap_or_default(),
            c.embed_ms,
            r.text_ms,
            r.model_ms
        );
    }
    for (what, r) in [("by name", &named), ("by an exemplar", &boxed)] {
        if !masks_held {
            continue;
        }
        let best = r
            .instances
            .first()
            .unwrap_or_else(|| panic!("{id} {what}: nothing found"));
        assert!(
            mask_iou(&best.png, disc) > 0.8,
            "{id} {what}: mask IoU {}",
            mask_iou(&best.png, disc)
        );
    }
    assert!(
        absent.instances.is_empty(),
        "{id}: \"zebra\" found {} instances",
        absent.instances.len()
    );
    c
}

#[test]
#[ignore = "EfficientSAM3 is an on-demand download (PIXL_FETCH_EFFICIENTSAM3=1 sh tests/models/fetch.sh): run by hand"]
fn efficientsam3_finds_the_disc_by_name_and_by_box_and_no_zebra() {
    finds_the_disc("efficientsam3-ev-m", true);
}

/// SAM 3 on the flat red disc: reported, not held (Pass 93). Upstream's own
/// processor (torch, `tests/models/export/sam3_upstream.py`) answers the
/// same: "red ball" at score × presence 0.197, under its own 0.5, though
/// that mask is the disc (IoU 0.993); the disc's box at 0.953 with a mask of
/// IoU 0.450. SAM 3's behaviour on a flat synthetic object, kept as a
/// small-object figure; `sam3_finds_the_road_as_upstream_does` is the bar.
#[test]
#[ignore = "SAM 3 is a 1.7 GB on-demand download (PIXL_FETCH_SAM3=1 sh tests/models/fetch.sh): run by hand"]
fn sam3_on_the_disc_reported() {
    let c = finds_the_disc("sam3", false);
    let (_, disc) = photo_with_disc();
    let rect = disc_box(disc);
    upsamples(
        &c,
        "sam3 the disc's box",
        "visual",
        vec![ConceptExemplar {
            rect,
            positive: true,
        }],
        |png| mask_iou(png, disc),
    );
}

/// The same box through SAM 2.1 Tiny (`segment_prompt`) and through each
/// concept segmenter's exemplar: where the two kinds overlap.
#[test]
#[ignore = "EfficientSAM3 is an on-demand download (PIXL_FETCH_EFFICIENTSAM3=1 sh tests/models/fetch.sh): run by hand"]
fn a_box_through_efficientsam3_and_sam2_tiny() {
    let (png, disc) = photo_with_disc();
    let truth = disc_box(disc);
    let sam2 = filled("sam2-1-hiera-tiny");
    let started = std::time::Instant::now();
    let e = prompt_embedding(PromptEmbeddingRequest {
        source: Source::Bytes(png.clone()),
        input: InputFormat::Png,
        raw: None,
        gain_map: None,
        orientation: Orientation::Normal,
        lens: None,
        encoder: part(&sam2, "encoder"),
        guide: true,
        threads: 8,
        limits: None,
        sessions: Vec::new(),
        cancel: None,
    })
    .unwrap();
    let embed_ms = started.elapsed().as_millis();
    let r = segment_prompt(PromptSegmentRequest {
        embedding: Some(e),
        decoder: part(&sam2, "decoder"),
        prompt: Prompt {
            rect: Some(truth),
            points: vec![],
            mask_input: None,
        },
        candidates: Candidates::All,
        activation: Activation::Sigmoid,
        upsample: GUIDED,
        bounds_at: None,
        png: PLANES,
        threads: 8,
        sessions: Vec::new(),
        plane_longest: None,
        cancel: None,
    })
    .unwrap();
    let best = r
        .planes
        .iter()
        .max_by(|a, b| a.predicted_iou.total_cmp(&b.predicted_iou))
        .unwrap();
    let sam2_iou = mask_iou(&best.png, disc);
    let c = Concept::new("efficientsam3-ev-m", &png);
    let boxed = c.run(
        "visual",
        vec![ConceptExemplar {
            rect: truth,
            positive: true,
        }],
    );
    let es3_iou = boxed
        .instances
        .first()
        .map(|i| mask_iou(&i.png, disc))
        .unwrap_or(0.0);
    eprintln!("| the disc's box | mask IoU | embedding ms | decode ms |");
    eprintln!("| SAM 2.1 Tiny (its top-ranked candidate) | {sam2_iou:.4} | {embed_ms} | — |");
    eprintln!(
        "| EfficientSAM3 EV-M (its best instance) | {es3_iou:.4} | {} | {} |",
        c.embed_ms, boxed.model_ms
    );
    assert!(
        sam2_iou > 0.9 && es3_iou > 0.8,
        "SAM 2.1 {sam2_iou}, EfficientSAM3 {es3_iou}"
    );
}

/// The road photograph reduced 4× as `sam3_road.png` and SAM 3's best mask
/// for "road" on it as upstream's own processor answers (torch,
/// `Sam3Processor`), `sam3_road_upstream.png`; both written by
/// `tests/models/export/sam3_upstream.py --road`. Upstream's mask as booleans
/// and its box in fractions of the frame.
fn road() -> (Vec<u8>, Vec<bool>, CropRect) {
    let png = std::fs::read(asset("sam3_road.png")).unwrap();
    let up = decode_png(&std::fs::read(asset("sam3_road_upstream.png")).unwrap());
    assert_eq!(up.channels, 1, "upstream's mask is grey");
    let (w, h) = (up.width as usize, up.height as usize);
    let mask: Vec<bool> = up.data.iter().map(|&v| v >= 128).collect();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (i, _) in mask.iter().enumerate().filter(|&(_, &m)| m) {
        let (x, y) = (i % w, i / w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
    }
    assert!(x1 > x0 && y1 > y0, "upstream found a road");
    let rect = CropRect {
        x: x0 as f32 / w as f32,
        y: y0 as f32 / h as f32,
        width: (x1 - x0) as f32 / w as f32,
        height: (y1 - y0) as f32 / h as f32,
    };
    (png, mask, rect)
}

/// A 16-bit plane at 0.5 against a mask of booleans.
fn iou_against(png: &[u8], truth: &[bool]) -> f64 {
    let img = decode_png(png);
    assert_eq!(
        img.data.len() / 2,
        truth.len(),
        "the plane is the frame's size"
    );
    let (mut both, mut either) = (0usize, 0usize);
    for (c, &t) in img.data.as_chunks::<2>().0.iter().zip(truth) {
        let s = u16::from_ne_bytes([c[0], c[1]]) >= 32768;
        both += usize::from(s && t);
        either += usize::from(s || t);
    }
    both as f64 / either.max(1) as f64
}

/// "road" by name and by upstream's box: SAM 3 through PIXL's files and
/// `segment_concept`, against upstream's own answer on the same pixels.
fn road_prompts(c: &Concept, rect: CropRect) -> Vec<(&'static str, ConceptSegmentReport)> {
    vec![
        ("\"road\"", c.run("road", vec![])),
        (
            "upstream's box",
            c.run(
                "visual",
                vec![ConceptExemplar {
                    rect,
                    positive: true,
                }],
            ),
        ),
    ]
}

/// SAM 3 on a real object (Pass 93): the disc test's flat red disc is a
/// synthetic fixture, and SAM 3's files match torch stage by stage, so the
/// bar here is upstream's own mask for "road" on the road photograph.
#[test]
#[ignore = "SAM 3 is a 1.7 GB on-demand download (PIXL_FETCH_SAM3=1 sh tests/models/fetch.sh): run by hand"]
fn sam3_finds_the_road_as_upstream_does() {
    let (png, truth, rect) = road();
    let c = Concept::new("sam3", &png);
    for (what, r) in road_prompts(&c, rect) {
        let best = r
            .instances
            .first()
            .unwrap_or_else(|| panic!("sam3 {what}: nothing found"));
        let iou = iou_against(&best.png, &truth);
        eprintln!(
            "sam3 {what}: presence {:.3}, {} instances, best score {:.3}, mask IoU against upstream {iou:.4}; \
             embedding {} ms, decoder {} ms",
            r.presence,
            r.instances.len(),
            best.score,
            c.embed_ms,
            r.model_ms
        );
        assert!(iou > 0.9, "sam3 {what}: mask IoU against upstream {iou}");
    }
    upsamples(
        &c,
        "sam3 upstream's road box",
        "visual",
        vec![ConceptExemplar {
            rect,
            positive: true,
        }],
        |png| iou_against(png, &truth),
    );
}
