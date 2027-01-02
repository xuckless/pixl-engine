//! Port A (docs/engine/model-ports.md): every feature a model can drive, on a
//! runtime the caller wrote, in every build and with nothing downloaded.
//!
//! One table holds the features. Each row has a runtime whose answer is
//! arithmetic (invert, replicate, average, fill), so what the engine must
//! make of it is known, and a rule is checked over all of them: the value,
//! the thread count, a cancel from inside the run, a request whose session
//! is missing, and an answer that is not what the runtime declared.

#[path = "common/dng.rs"]
mod dng;

use pixl_engine::graph::Value as GraphValue;
use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

// ── The client's side ────────────────────────────────────────────────────────

type Answer = Box<
    dyn Fn(&[Tensor<'_>], &CancelToken) -> Result<Vec<Tensor<'static>>, PixlError> + Send + Sync,
>;

/// A client's runtime: what it declares, and its arithmetic. It panics when
/// two runs meet inside it, which its session never allows.
struct Runtime {
    description: ModelDescription,
    answer: Answer,
    running: AtomicBool,
}

impl ModelRuntime for Runtime {
    fn describe(&self) -> &ModelDescription {
        &self.description
    }

    fn run(
        &self,
        inputs: Vec<Tensor<'_>>,
        cancel: &CancelToken,
    ) -> Result<Vec<Tensor<'static>>, PixlError> {
        assert!(!self.running.swap(true, Ordering::SeqCst), "two runs met");
        let mut fed: Vec<&str> = inputs.iter().map(|t| t.name.as_str()).collect();
        let mut declared: Vec<&str> = self
            .description
            .inputs
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        fed.sort_unstable();
        declared.sort_unstable();
        assert_eq!(fed, declared, "every declared input is fed, once");
        let answer = (self.answer)(&inputs, cancel);
        self.running.store(false, Ordering::SeqCst);
        answer
    }
}

/// A declared tensor; 0 is a free dimension.
fn info(name: &str, element: ElementType, shape: &[usize]) -> TensorInfo {
    TensorInfo {
        name: name.into(),
        element,
        shape: shape.iter().map(|&d| (d > 0).then_some(d)).collect(),
    }
}

fn f32s(name: &str, shape: &[usize]) -> TensorInfo {
    info(name, ElementType::F32, shape)
}

fn runtime(
    inputs: Vec<TensorInfo>,
    outputs: Vec<TensorInfo>,
    answer: impl Fn(&[Tensor<'_>], &CancelToken) -> Vec<Tensor<'static>> + Send + Sync + 'static,
) -> Arc<Runtime> {
    Arc::new(Runtime {
        description: ModelDescription {
            inputs,
            outputs,
            metadata: BTreeMap::new(),
        },
        answer: Box::new(move |inputs, cancel| Ok(answer(inputs, cancel))),
        running: AtomicBool::new(false),
    })
}

fn tensor(name: &str, shape: &[usize], data: Vec<f32>) -> Tensor<'static> {
    Tensor {
        name: name.into(),
        shape: shape.to_vec(),
        data: TensorData::F32(data.into()),
    }
}

/// The shape and samples of the input called `name`.
fn fed<'a>(inputs: &'a [Tensor<'_>], name: &str) -> (&'a [usize], &'a [f32]) {
    let t = inputs.iter().find(|t| t.name == name).unwrap();
    match &t.data {
        TensorData::F32(d) => (&t.shape, d),
        other => panic!("{name} is {:?}", other.element()),
    }
}

fn client(id: &str) -> ModelRef {
    ModelRef::Client {
        id: id.into(),
        version: "1".into(),
    }
}

fn session(id: &str, runtime: Arc<dyn ModelRuntime>) -> Arc<ModelSession> {
    ModelSession::client(id, "1", runtime).unwrap()
}

/// 1 − v, whatever the size.
fn invert() -> Arc<Runtime> {
    let image = |name| f32s(name, &[1, 3, 0, 0]);
    runtime(vec![image("image")], vec![image("out")], |inputs, _| {
        let (shape, v) = fed(inputs, "image");
        vec![tensor("out", shape, v.iter().map(|v| 1.0 - v).collect())]
    })
}

/// The same in half floats, each fed and answered as one.
fn invert_f16() -> Arc<Runtime> {
    let image = |name| info(name, ElementType::F16, &[1, 3, 0, 0]);
    runtime(vec![image("image")], vec![image("out")], |inputs, _| {
        let TensorData::F16(v) = &inputs[0].data else {
            panic!("{:?}", inputs[0].data.element())
        };
        let out = v.iter().map(|v| half::f16::from_f32(1.0 - v.to_f32()));
        vec![Tensor {
            name: "out".into(),
            shape: inputs[0].shape.clone(),
            data: TensorData::F16(out.collect()),
        }]
    })
}

/// Every pixel four times: ×2.
fn replicate() -> Arc<Runtime> {
    let image = |name| f32s(name, &[1, 3, 0, 0]);
    runtime(vec![image("image")], vec![image("out")], |inputs, _| {
        let (shape, v) = fed(inputs, "image");
        let (h, w) = (shape[2], shape[3]);
        let out = (0..3 * 4 * h * w).map(|i| {
            let (c, y, x) = (i / (4 * h * w), i / (2 * w) % (2 * h), i % (2 * w));
            v[(c * h + y / 2) * w + x / 2]
        });
        vec![tensor("out", &[1, 3, 2 * h, 2 * w], out.collect())]
    })
}

/// The planes as they came.
fn unchanged() -> Arc<Runtime> {
    let planes = |name| f32s(name, &[1, 4, 0, 0]);
    runtime(vec![planes("planes")], vec![planes("out")], |inputs, _| {
        let (shape, v) = fed(inputs, "planes");
        vec![tensor("out", shape, v.to_vec())]
    })
}

/// Each pixel of each colour the mean of the samples its filter gives within
/// three photosites (a photosite with no sample is 0, and the scene has none
/// that dark).
fn averaging() -> Arc<Runtime> {
    let planes = |name| f32s(name, &[1, 3, 0, 0]);
    runtime(vec![planes("mosaic")], vec![planes("rgb")], |inputs, _| {
        let (shape, v) = fed(inputs, "mosaic");
        let (h, w) = (shape[2], shape[3]);
        let mut out = Vec::with_capacity(v.len());
        for plane in v.chunks_exact(h * w) {
            for y in 0..h {
                for x in 0..w {
                    let near = (y.saturating_sub(3)..(y + 4).min(h))
                        .flat_map(|j| (x.saturating_sub(3)..(x + 4).min(w)).map(move |i| (j, i)))
                        .map(|(j, i)| plane[j * w + i])
                        .filter(|v| *v > 0.0);
                    let (sum, n) = near.fold((0.0, 0.0), |(s, n), v| (s + v, n + 1.0));
                    out.push(sum / f32::max(n, 1.0));
                }
            }
        }
        vec![tensor("rgb", shape, out)]
    })
}

const FILL: [f32; 3] = [0.25, 0.5, 0.75];

/// The hole filled with one colour.
fn filling() -> Arc<Runtime> {
    runtime(
        vec![
            f32s("image", &[1, 3, 64, 64]),
            f32s("mask", &[1, 1, 64, 64]),
        ],
        vec![f32s("out", &[1, 3, 64, 64])],
        |inputs, _| {
            let ((shape, v), (_, mask)) = (fed(inputs, "image"), fed(inputs, "mask"));
            let out = v.iter().enumerate().map(|(i, &v)| {
                if mask[i % 4096] > 0.5 {
                    FILL[i / 4096]
                } else {
                    v
                }
            });
            vec![tensor("out", shape, out.collect())]
        },
    )
}

/// The picture back as three planes.
fn echo() -> Arc<Runtime> {
    let image = |name| f32s(name, &[1, 3, 64, 64]);
    runtime(vec![image("image")], vec![image("planes")], |inputs, _| {
        let (shape, v) = fed(inputs, "image");
        vec![tensor("planes", shape, v.to_vec())]
    })
}

/// A prompt encoder: the picture's 4 × 4 means.
fn pooling() -> Arc<Runtime> {
    runtime(
        vec![f32s("image", &[1, 3, 64, 64])],
        vec![f32s("embed", &[1, 3, 16, 16])],
        |inputs, _| {
            let (_, v) = fed(inputs, "image");
            vec![tensor("embed", &[1, 3, 16, 16], pooled(v))]
        },
    )
}

fn pooled(planes: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; 3 * 256];
    for (i, v) in planes.iter().enumerate() {
        let (c, y, x) = (i / 4096, i / 64 % 64, i % 64);
        out[c * 256 + y / 4 * 16 + x / 4] += v / 16.0;
    }
    out
}

/// 1 on the 16 × 16 grid's cells whose centre is inside the corners, in
/// pixels of the 64 × 64 grid.
fn box_mask([x0, y0, x1, y1]: [f32; 4]) -> Vec<f32> {
    (0..256)
        .map(|i| ((i % 16) as f32 * 4.0 + 2.0, (i / 16) as f32 * 4.0 + 2.0))
        .map(|(x, y)| f32::from(x >= x0 && x < x1 && y >= y0 && y < y1))
        .collect()
}

/// A prompt decoder: the box it was told, sure of it at 0.9.
fn boxing() -> Arc<Runtime> {
    runtime(
        vec![
            f32s("embed", &[1, 3, 16, 16]),
            f32s("coords", &[1, 0, 2]),
            f32s("labels", &[1, 0]),
            f32s("previous", &[1, 1, 16, 16]),
            f32s("has_previous", &[1]),
        ],
        vec![f32s("masks", &[1, 0, 16, 16]), f32s("iou", &[1, 0])],
        |inputs, _| {
            let ((_, at), (_, labels)) = (fed(inputs, "coords"), fed(inputs, "labels"));
            let corner = |label| labels.iter().position(|l| *l == label).unwrap() * 2;
            let (tl, br) = (corner(2.0), corner(3.0));
            let mask = box_mask([at[tl], at[tl + 1], at[br], at[br + 1]]);
            // Out of the order they are declared in, which is allowed.
            vec![
                tensor("iou", &[1, 1], vec![0.9]),
                tensor("masks", &[1, 1, 16, 16], mask),
            ]
        },
    )
}

const CONTEXT: usize = 8;

/// A text encoder: its tokens as numbers.
fn reading() -> Arc<Runtime> {
    runtime(
        vec![info("tokens", ElementType::I64, &[1, CONTEXT])],
        vec![f32s("words", &[1, CONTEXT])],
        |inputs, _| {
            let TensorData::I64(t) = &inputs[0].data else {
                panic!("{:?}", inputs[0].data.element())
            };
            let words = t.iter().map(|&t| t as f32).collect();
            vec![tensor("words", &[1, CONTEXT], words)]
        },
    )
}

/// The one instance the concept decoder is sure of, in pixels of the grid.
const INSTANCE: [f32; 4] = [8.0, 16.0, 40.0, 48.0];

/// A concept decoder of two queries: one instance, and one it doubts.
fn naming() -> Arc<Runtime> {
    runtime(
        vec![f32s("embed", &[1, 3, 16, 16]), f32s("words", &[1, CONTEXT])],
        vec![
            f32s("logits", &[1, 2]),
            f32s("boxes", &[1, 2, 4]),
            f32s("masks", &[1, 2, 16, 16]),
            f32s("presence", &[1, 1]),
        ],
        |inputs, _| {
            // The start token is the vocabulary's 49 406.
            assert_eq!(fed(inputs, "words").1[0], 49406.0);
            let [x0, y0, x1, y1] = INSTANCE.map(|v| v / 64.0);
            let rect = [(x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0];
            let mut masks = box_mask(INSTANCE);
            masks.extend(vec![0.0; 256]);
            vec![
                tensor("logits", &[1, 2], vec![4.0, -4.0]),
                tensor("boxes", &[1, 2, 4], [rect, [0.5; 4]].concat()),
                tensor("masks", &[1, 2, 16, 16], masks),
                tensor("presence", &[1, 1], vec![4.0]),
            ]
        },
    )
}

/// A YuNet of one face: 32 pixels wide about (28, 28), its eyes level.
fn one_face() -> Arc<Runtime> {
    let heads = || {
        [8usize, 16, 32].into_iter().flat_map(|s| {
            let cells = (64 / s) * (64 / s);
            [("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10)]
                .map(|(k, each)| (format!("{k}_{s}"), [1, cells, each]))
        })
    };
    runtime(
        vec![f32s("input", &[1, 3, 64, 64])],
        heads().map(|(name, shape)| f32s(&name, &shape)).collect(),
        move |_, _| {
            heads()
                .map(|(name, shape)| {
                    let mut v = vec![0.0; shape.iter().product()];
                    let cell = 3 * 8 + 3;
                    match name.as_str() {
                        "cls_8" | "obj_8" => v[cell] = 1.0,
                        "bbox_8" => {
                            let size = 4f32.ln();
                            v[cell * 4..cell * 4 + 4].copy_from_slice(&[0.5, 0.5, size, size]);
                        }
                        "kps_8" => v[cell * 10 + 2] = 1.0,
                        _ => {}
                    }
                    tensor(&name, &shape, v)
                })
                .collect()
        },
    )
}

/// Every landmark at the crop's centre.
fn centred() -> Arc<Runtime> {
    runtime(
        vec![f32s("crop", &[1, 256, 256, 3])],
        vec![f32s("points", &[1, 1434])],
        |_, _| {
            let points = (0..478).flat_map(|_| [128.0, 128.0, 0.0]).collect();
            vec![tensor("points", &[1, 1434], points)]
        },
    )
}

/// Every blendshape a half.
fn halves() -> Arc<Runtime> {
    runtime(
        vec![f32s("points", &[1, 146, 2])],
        vec![f32s("scores", &[52])],
        |_, _| vec![tensor("scores", &[52], vec![0.5; 52])],
    )
}

// ── The requests ─────────────────────────────────────────────────────────────

/// What a rule changes of a feature's call.
#[derive(Clone)]
struct Call {
    threads: u32,
    /// The feature's own runtime; the others it needs come with the request.
    sessions: Vec<Arc<ModelSession>>,
    cancel: Option<Arc<CancelToken>>,
    region: Option<Region>,
}

/// A 64 × 64 picture, every channel its own ramp, as floats `0..=1`.
fn pixel(x: usize, y: usize) -> [f32; 3] {
    [x * 4, y * 4, (x + y) * 2].map(|v| v as f32 / 255.0)
}

/// The picture channel by channel.
fn planar() -> Vec<f32> {
    (0..3 * 4096)
        .map(|i| pixel(i % 64, i / 64 % 64)[i / 4096])
        .collect()
}

fn picture() -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, 64, 64);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = (0..4096)
        .flat_map(|i| pixel(i % 64, i / 64))
        .map(|v| (v * 255.0).round() as u8)
        .collect();
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    out
}

/// A flat grey 64 × 32 picture.
fn wide_picture() -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, 64, 32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&[128; 64 * 32 * 3]).unwrap();
    writer.finish().unwrap();
    out
}

/// A plane PIXL wrote: one channel, 16 bits.
fn plane(png: &[u8]) -> Vec<f64> {
    let mut reader = png::Decoder::new(std::io::Cursor::new(png))
        .read_info()
        .unwrap();
    let mut data = vec![0; reader.output_buffer_size().unwrap()];
    reader.next_frame(&mut data).unwrap();
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|b| f64::from(u16::from_be_bytes([b[0], b[1]])) / 65535.0)
        .collect()
}

/// The source as it is, every knob off, out as `f32` RGB.
fn request(source: Vec<u8>, input: InputFormat, call: &Call) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(source),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Bilinear,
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
        // The PNG states no colour; the sensor file's is its own.
        colour: match input {
            InputFormat::Raw => ColourPolicy::Preserve,
            _ => ColourPolicy::Assign {
                to: ColourSpaceRef::Srgb,
            },
        },
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: call.threads,
        limits: None,
        framing: None,
        region: call.region,
        inspect: None,
        overlays: None,
        enhance: None,
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: None,
        sdr: None,
        gain_map: None,
        cancel: call.cancel.clone(),
        sessions: call.sessions.clone(),
        decode_reduce: None,
    }
}

fn converted(r: ConvertRequest) -> Result<Vec<f64>, PixlError> {
    match convert(r)?.written {
        Written::Bytes(b) => Ok(b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect()),
        Written::File { path, .. } => panic!("a bytes sink wrote {path}"),
    }
}

fn enhanced(step: EnhanceStep, call: &Call) -> Result<Vec<f64>, PixlError> {
    converted(ConvertRequest {
        enhance: Some(vec![step]),
        ..request(picture(), InputFormat::Png, call)
    })
}

const TILED: ModelInput = ModelInput::Dynamic {
    tile: 32,
    overlap: 8,
    multiple: 2,
};

fn restorer(id: &str, element: TensorElement) -> EnhanceStep {
    let tensor = |name| TensorSpec {
        element,
        ..TensorSpec::nchw_rgb_unit(name)
    };
    EnhanceStep::Model(EnhancerRef {
        model: client(id),
        model_space: ModelSpace::Srgb,
        input: tensor("image"),
        output: tensor("out"),
        tiling: TILED,
        strength: 1.0,
        conditioning: Vec::new(),
    })
}

fn upscaler() -> EnhanceStep {
    EnhanceStep::Upscale(UpscalerRef {
        model: client("upscale"),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("image"),
        output: TensorSpec::nchw_rgb_unit("out"),
        scale: 2,
        tiling: TILED,
        then: None,
        alpha: AlphaUpscale::Resample(Resampler::Nearest),
    })
}

const SIDE: usize = 96;

/// A sensor's file of a gentle ramp, nowhere dark and nowhere clipped.
fn sensor(cfa: RawCfa) -> Vec<u8> {
    let (side, tile): (usize, &[u8]) = match cfa {
        RawCfa::Bayer => (2, &dng::RGGB),
        RawCfa::XTrans => (6, &dng::XTRANS),
    };
    dng::dng(side, tile, 1, SIDE, SIDE, |_, col| {
        [0.2, 0.4, 0.3].map(|c| c * (1.0 + 0.25 * col as f64 / SIDE as f64))
    })
}

fn developed(
    cfa: RawCfa,
    demosaic: SceneDemosaic,
    mosaic_denoise: Option<MosaicDenoise>,
    call: &Call,
) -> Result<Vec<f64>, PixlError> {
    converted(ConvertRequest {
        raw: Some(RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Unclipped,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise,
            demosaic,
        }),
        ..request(sensor(cfa), InputFormat::Raw, call)
    })
}

fn demosaicker(id: &str, cfa: RawCfa) -> SceneDemosaic {
    SceneDemosaic::Model(DemosaicModel {
        model: client(id),
        cfa,
        input: "mosaic".into(),
        output: "rgb".into(),
        tiling: ModelInput::Dynamic {
            tile: 48,
            overlap: 12,
            multiple: 6,
        },
        encoding: MosaicEncoding::Demosaicnet,
        noise: DemosaicNoise::None,
    })
}

fn denoiser() -> MosaicDenoise {
    MosaicDenoise {
        model: RawDenoiserRef {
            model: client("raw-denoise"),
            input: "planes".into(),
            output: "out".into(),
            tiling: TILED,
            anchor: KSigmaAnchor {
                k: 1.0,
                sigma2: 3.0,
                white: 959.0,
                scale: 256.0,
            },
        },
        noise: MosaicNoise::Stated {
            k: 1e-4,
            sigma2: 1e-6,
        },
    }
}

/// The middle quarter of the picture taken out.
fn removed(call: &Call) -> Result<Vec<f64>, PixlError> {
    let corners = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)];
    converted(ConvertRequest {
        retouch: Some(Retouch {
            space: GradeSpace::Encoded {
                space: ColourSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            steps: vec![RetouchStep::Remove(AiRemove {
                shape: SpotShape::Polygon {
                    points: corners.map(|(x, y)| Point { x, y }).to_vec(),
                },
                feather: Feather::NONE,
                refine: None,
                opacity: 1.0,
                context: 4.0,
                model: InpainterRef {
                    model: client("inpaint"),
                    model_space: ModelSpace::Srgb,
                    input: TensorSpec::nchw_rgb_unit("image"),
                    mask: MaskTensor {
                        name: "mask".into(),
                        layout: TensorLayout::Nchw,
                        element: TensorElement::F32,
                        hole: 1.0,
                        keep: 0.0,
                    },
                    output: TensorSpec::nchw_rgb_unit("out"),
                    size: GRID,
                    fit: SegmentFit::Stretch,
                    resampler: Resampler::Bilinear,
                },
            })],
        }),
        ..request(picture(), InputFormat::Png, call)
    })
}

const GRID: SegmentSize = SegmentSize::Fixed {
    width: 64,
    height: 64,
};

const NEAREST: PlaneUpsample = PlaneUpsample::Resample {
    kernel: Resampler::Nearest,
};

const PLANE_PNG: PlanePng = PlanePng {
    compression: PngCompression::Fast,
    filter: PngFilter::NoFilter,
};

/// `analysis`'s report on the picture, through a graph.
fn analysed<T: Send + Sync + 'static>(
    analysis: ImageAnalysisKind,
    call: &Call,
) -> Result<Arc<T>, PixlError> {
    analysed_on(picture(), analysis, call)
}

/// `analysed`, of the picture whose PNG this is.
fn analysed_on<T: Send + Sync + 'static>(
    png: Vec<u8>,
    analysis: ImageAnalysisKind,
    call: &Call,
) -> Result<Arc<T>, PixlError> {
    let node = |uid, kind: NodeKind, inputs| Node {
        uid: Uid(uid),
        name: String::new(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs,
    };
    let source = NodeKind::DecodeFile(DecodeFile {
        source: FileSource::Key("picture".into()),
        input: InputFormat::Png,
        colour: SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        },
        gain_map: None,
        scale: DecodeScale::Full,
    });
    let image = Input {
        port: "image".into(),
        from: Uid(1),
    };
    let report = render(RenderRequest {
        graph: Arc::new(Graph {
            nodes: vec![
                node(1, source, Vec::new()),
                node(
                    2,
                    NodeKind::ImageAnalysis(ImageAnalysis { analysis }),
                    vec![image],
                ),
            ],
            outputs: vec![Output {
                name: "report".into(),
                from: Uid(2),
            }],
        }),
        outputs: vec!["report".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: pixl_engine::graph::Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(call.threads),
        limits: None,
        cancel: call.cancel.clone(),
        cache: None,
        resources: Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files: HashMap::from([("picture".to_string(), Arc::new(png))]),
            model_sessions: call.sessions.clone(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })?;
    match &report.outputs[0].1 {
        GraphValue::Measurement(m) => Ok(Arc::clone(m).downcast::<T>().expect("its report")),
        other => panic!("not a measurement: {other:?}"),
    }
}

fn segmented(call: &Call) -> Result<Vec<f64>, PixlError> {
    let report: Arc<SegmentReport> = analysed(
        ImageAnalysisKind::Segment(SegmentFrame {
            region: None,
            segmenter: Segmenter::Classes(ClassSegmenter {
                model: client("segment"),
                model_space: ModelSpace::Srgb,
                input: TensorSpec::nchw_rgb_unit("image"),
                scale: InputScale::Unit,
                size: GRID,
                fit: SegmentFit::Stretch,
                resampler: Resampler::Bilinear,
                outputs: vec![PlaneSource {
                    tensor: "planes".into(),
                    layout: TensorLayout::Nchw,
                    activation: Activation::None,
                    quantity: PlaneQuantity::Coverage,
                    planes: vec![PlaneName {
                        indices: vec![1],
                        name: "green".into(),
                    }],
                }],
            }),
            upsample: NEAREST,
            refine: None,
            bounds_at: None,
            png: PLANE_PNG,
            plane_longest: None,
        }),
        call,
    )?;
    Ok(plane(&report.planes[0].png))
}

fn embedded(call: &Call) -> Result<Arc<PromptEmbedding>, PixlError> {
    embedded_on(picture(), SegmentFit::Stretch, call)
}

fn embedded_on(
    png: Vec<u8>,
    fit: SegmentFit,
    call: &Call,
) -> Result<Arc<PromptEmbedding>, PixlError> {
    analysed_on(
        png,
        ImageAnalysisKind::PromptEmbedding {
            encoder: PromptEncoder {
                model: client("encode"),
                model_space: ModelSpace::Srgb,
                input: TensorSpec::nchw_rgb_unit("image"),
                scale: InputScale::Unit,
                size: GRID,
                fit,
                resampler: Resampler::Bilinear,
                embedding: vec!["embed".into()],
            },
            guide: false,
        },
        call,
    )
}

/// The picture's embedding, for a decoder's row.
fn embedding() -> Arc<PromptEmbedding> {
    embedded(&Call {
        threads: 2,
        sessions: vec![session("encode", pooling())],
        cancel: None,
        region: None,
    })
    .unwrap()
}

fn encoder_identity() -> ModelIdentity {
    ModelIdentity::Client {
        id: "encode".into(),
        version: "1".into(),
    }
}

fn prompt_request(call: &Call) -> PromptSegmentRequest {
    PromptSegmentRequest {
        embedding: Some(embedding()),
        decoder: PromptDecoder {
            model: client("prompt"),
            encoder: encoder_identity(),
            point_coords: "coords".into(),
            point_labels: "labels".into(),
            mask_input: "previous".into(),
            has_mask_input: "has_previous".into(),
            masks: "masks".into(),
            iou_predictions: "iou".into(),
        },
        prompt: Prompt {
            rect: Some(CropRect {
                x: 0.25,
                y: 0.125,
                width: 0.5,
                height: 0.75,
            }),
            points: Vec::new(),
            mask_input: None,
        },
        candidates: Candidates::All,
        activation: Activation::None,
        upsample: NEAREST,
        bounds_at: None,
        png: PLANE_PNG,
        threads: call.threads,
        sessions: call.sessions.clone(),
        plane_longest: None,
        cancel: call.cancel.clone(),
    }
}

/// CLIP's merges file in shape: 48 894 pairs, none of which a prompt meets.
fn vocabulary() -> String {
    let path = std::env::temp_dir().join(format!("pixl-port-a-{}.gz", std::process::id()));
    let mut lines = String::from("#version\n");
    for i in 0..49_152 - 256 - 2 {
        lines.push_str(&format!("{i}a {i}b\n"));
    }
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz.write_all(lines.as_bytes()).unwrap();
    let bytes = gz.finish().unwrap();
    // Written beside and renamed: another test may be reading it.
    let mine = path.with_extension(format!("{:?}", std::thread::current().id()));
    std::fs::write(&mine, bytes).unwrap();
    std::fs::rename(&mine, &path).unwrap();
    path.to_string_lossy().into_owned()
}

/// The mask of the best instance, then its score and its box.
fn named(call: &Call, beside: Arc<ModelSession>) -> Result<Vec<f64>, PixlError> {
    let mut sessions = call.sessions.clone();
    sessions.push(beside);
    let report = segment_concept(ConceptSegmentRequest {
        embedding: Some(embedding()),
        text_encoder: ConceptTextEncoder {
            model: client("text"),
            tokenizer_path: vocabulary(),
            context_length: CONTEXT as u32,
            tokens: "tokens".into(),
            attention_mask: None,
            outputs: vec!["words".into()],
        },
        decoder: ConceptDecoder {
            model: client("concept"),
            encoder: encoder_identity(),
            exemplars: None,
            logits: "logits".into(),
            boxes: "boxes".into(),
            masks: "masks".into(),
            presence: "presence".into(),
        },
        prompt: ConceptPrompt {
            text: "sky".into(),
            exemplars: Vec::new(),
        },
        min_score: 0.5,
        max_instances: 4,
        activation: Activation::None,
        upsample: NEAREST,
        bounds_at: None,
        png: PLANE_PNG,
        threads: call.threads,
        plane_longest: None,
        sessions,
        cancel: call.cancel.clone(),
    })?;
    assert_eq!(report.instances.len(), 1);
    let best = &report.instances[0];
    let r = best.rect;
    let mut out = plane(&best.png);
    out.extend([best.score, r.x, r.y, r.width, r.height].map(f64::from));
    Ok(out)
}

/// The face's box and score, its first landmark, its first blendshape.
fn face(call: &Call, beside: Vec<Arc<ModelSession>>) -> Result<Vec<f64>, PixlError> {
    let mut sessions = call.sessions.clone();
    sessions.extend(beside);
    let report: Arc<FaceReport> = analysed(
        ImageAnalysisKind::Faces(FacesFrame {
            region: None,
            detector: FaceDetector {
                model: client("detect"),
                decoder: FaceDecoder::YuNet2023,
                model_space: ModelSpace::Srgb,
                grid: 64,
                resampler: Resampler::Bilinear,
                score: 0.6,
                nms_iou: 0.3,
                top_k: 10,
                max_faces: 4,
            },
            landmarks: Some(FaceLandmarker {
                model: client("landmark"),
                decoder: LandmarkDecoder::FaceMeshV2,
                crop_scale: 1.5,
                blendshapes: Some(client("blendshape")),
            }),
        }),
        &Call {
            sessions,
            ..call.clone()
        },
    )?;
    let [face] = &report.faces[..] else {
        panic!("{} faces", report.faces.len())
    };
    let mark = face.landmarks.as_ref().unwrap()[0];
    let shape = face.blendshapes.as_ref().unwrap()[0].score;
    Ok(face
        .bounds
        .into_iter()
        .chain([face.score, mark[0], mark[1], shape])
        .map(f64::from)
        .collect())
}

// ── The table ────────────────────────────────────────────────────────────────

struct Feature {
    /// The id its model goes by, too.
    name: &'static str,
    /// The field that names its model.
    field: &'static str,
    runtime: fn() -> Arc<Runtime>,
    run: fn(&Call) -> Result<Vec<f64>, PixlError>,
    /// What PIXL must make of the runtime's answer, and how closely.
    truth: fn() -> Vec<f64>,
    within: f64,
    /// The width and height a `region` is cut from, where the call takes one.
    cut: Option<(usize, usize)>,
}

fn call(f: &Feature) -> Call {
    Call {
        threads: 2,
        sessions: vec![session(f.name, (f.runtime)())],
        cancel: None,
        region: None,
    }
}

fn no_model() -> Call {
    Call {
        threads: 2,
        sessions: Vec::new(),
        cancel: None,
        region: None,
    }
}

/// The picture's pixels, each through `f(x, y, colour, value)`.
fn pixels(f: impl Fn(usize, usize, usize, f32) -> f32) -> Vec<f64> {
    let mut out = Vec::with_capacity(3 * 4096);
    for i in 0..4096 {
        for (c, v) in pixel(i % 64, i / 64).into_iter().enumerate() {
            out.push(f64::from(f(i % 64, i / 64, c, v)));
        }
    }
    out
}

fn inverted() -> Vec<f64> {
    pixels(|_, _, _, v| 1.0 - v)
}

/// A mask on the 16 × 16 grid as its plane on the 64 × 64 frame.
fn on_frame(mask: Vec<f32>) -> Vec<f64> {
    (0..4096)
        .map(|i| f64::from(mask[i / 64 / 4 * 16 + i % 64 / 4]))
        .collect()
}

const FEATURES: [Feature; 15] = [
    Feature {
        name: "restore",
        field: "enhance[0].model",
        runtime: invert,
        run: |c| enhanced(restorer("restore", TensorElement::F32), c),
        truth: inverted,
        within: 1e-3,
        cut: Some((64, 64)),
    },
    Feature {
        name: "restore-f16",
        field: "enhance[0].model",
        runtime: invert_f16,
        run: |c| enhanced(restorer("restore-f16", TensorElement::F16), c),
        truth: inverted,
        within: 2e-3,
        cut: Some((64, 64)),
    },
    Feature {
        name: "upscale",
        field: "enhance[0].model",
        runtime: replicate,
        run: |c| enhanced(upscaler(), c),
        truth: || {
            (0..128 * 128)
                .flat_map(|i| pixel(i % 128 / 2, i / 128 / 2))
                .map(f64::from)
                .collect()
        },
        within: 1e-3,
        cut: None,
    },
    Feature {
        name: "raw-denoise",
        field: "raw.mosaic_denoise.model",
        runtime: unchanged,
        run: |c| developed(RawCfa::Bayer, SceneDemosaic::Classic, Some(denoiser()), c),
        truth: || developed(RawCfa::Bayer, SceneDemosaic::Classic, None, &no_model()).unwrap(),
        within: 1e-3,
        cut: Some((SIDE, SIDE)),
    },
    Feature {
        name: "demosaic-bayer",
        field: "raw.demosaic.model",
        runtime: averaging,
        run: |c| {
            let model = demosaicker("demosaic-bayer", RawCfa::Bayer);
            developed(RawCfa::Bayer, model, None, c)
        },
        truth: || developed(RawCfa::Bayer, SceneDemosaic::Classic, None, &no_model()).unwrap(),
        within: 0.02,
        cut: Some((SIDE, SIDE)),
    },
    Feature {
        name: "demosaic-xtrans",
        field: "raw.demosaic.model",
        runtime: averaging,
        run: |c| {
            let model = demosaicker("demosaic-xtrans", RawCfa::XTrans);
            developed(RawCfa::XTrans, model, None, c)
        },
        truth: || developed(RawCfa::XTrans, SceneDemosaic::Classic, None, &no_model()).unwrap(),
        within: 0.02,
        cut: Some((SIDE, SIDE)),
    },
    Feature {
        name: "inpaint",
        field: "retouch.steps[0].model.model",
        runtime: filling,
        run: removed,
        truth: || {
            let hole = 16..48;
            pixels(|x, y, c, v| {
                if hole.contains(&x) && hole.contains(&y) {
                    FILL[c]
                } else {
                    v
                }
            })
        },
        within: 1e-3,
        cut: Some((64, 64)),
    },
    Feature {
        name: "segment",
        field: "segmenter.model",
        runtime: echo,
        run: segmented,
        truth: || planar()[4096..8192].iter().map(|v| f64::from(*v)).collect(),
        within: 1e-3,
        cut: None,
    },
    Feature {
        name: "encode",
        field: "encoder.model",
        runtime: pooling,
        run: |c| {
            let made = embedded(c)?;
            // Its one tensor is the bytes' last part but the checksum.
            let bytes = made.to_bytes();
            let end = bytes.len() - 32;
            Ok(bytes[end - 4 * 3 * 256..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                .collect())
        },
        truth: || pooled(&planar()).into_iter().map(f64::from).collect(),
        within: 1e-3,
        cut: None,
    },
    Feature {
        name: "prompt",
        field: "decoder.model",
        runtime: boxing,
        run: |c| {
            let report = segment_prompt(prompt_request(c))?;
            assert_eq!(report.planes[0].predicted_iou, 0.9);
            Ok(plane(&report.planes[0].png))
        },
        truth: || on_frame(box_mask([16.0, 8.0, 48.0, 56.0])),
        within: 1e-4,
        cut: None,
    },
    Feature {
        name: "text",
        field: "text_encoder.model",
        runtime: reading,
        run: |c| named(c, session("concept", naming())),
        truth: instance,
        within: 1e-4,
        cut: None,
    },
    Feature {
        name: "concept",
        field: "decoder.model",
        runtime: naming,
        run: |c| named(c, session("text", reading())),
        truth: instance,
        within: 1e-4,
        cut: None,
    },
    Feature {
        name: "detect",
        field: "detector.model",
        runtime: one_face,
        run: |c| {
            let beside = vec![
                session("landmark", centred()),
                session("blendshape", halves()),
            ];
            face(c, beside)
        },
        truth: found,
        within: 1e-3,
        cut: None,
    },
    Feature {
        name: "landmark",
        field: "landmarks.model",
        runtime: centred,
        run: |c| {
            let beside = vec![
                session("detect", one_face()),
                session("blendshape", halves()),
            ];
            face(c, beside)
        },
        truth: found,
        within: 1e-3,
        cut: None,
    },
    Feature {
        name: "blendshape",
        field: "landmarks.blendshapes",
        runtime: halves,
        run: |c| {
            let beside = vec![
                session("detect", one_face()),
                session("landmark", centred()),
            ];
            face(c, beside)
        },
        truth: found,
        within: 1e-3,
        cut: None,
    },
];

fn instance() -> Vec<f64> {
    let sure = 1.0 / (1.0 + (-4f64).exp());
    let [x0, y0, x1, y1] = INSTANCE.map(|v| f64::from(v) / 64.0);
    let mut out = on_frame(box_mask(INSTANCE));
    out.extend([sure * sure, x0, y0, x1 - x0, y1 - y0]);
    out
}

fn found() -> Vec<f64> {
    vec![12.0, 12.0, 32.0, 32.0, 1.0, 28.0, 28.0, 0.5]
}

/// The refusal's field, without the graph node it stands on.
fn refused<T: std::fmt::Debug>(r: Result<T, PixlError>, what: &str) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => match field.split_once("].") {
            Some((node, rest)) if node.starts_with("nodes[") => rest.to_string(),
            _ => field,
        },
        other => panic!("{what}: expected a refusal by field, got {other:?}"),
    }
}

// ── The rules ────────────────────────────────────────────────────────────────

#[test]
fn every_feature_runs_on_a_clients_runtime_and_makes_of_its_answer_what_it_should() {
    for f in FEATURES {
        let (got, truth) = ((f.run)(&call(&f)).expect(f.name), (f.truth)());
        assert_eq!(got.len(), truth.len(), "{}", f.name);
        let (at, off) = got
            .iter()
            .zip(&truth)
            .map(|(a, b)| (a - b).abs())
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!(
            off <= f.within,
            "{}: sample {at} is {}, not {} (within {})",
            f.name,
            got[at],
            truth[at],
            f.within
        );
    }
}

#[test]
fn threads_change_no_sample_and_a_region_is_the_full_render_cut() {
    for f in FEATURES {
        let run = |threads, region| {
            let call = Call {
                threads,
                region,
                ..call(&f)
            };
            (f.run)(&call).expect(f.name)
        };
        let whole = run(1, None);
        assert!(whole == run(7, None), "{}: 1 thread and 7 differ", f.name);
        let Some((w, h)) = f.cut else { continue };
        let (x, y, rw, rh) = (w / 4 + 1, h / 3, w / 3, h / 4);
        let region = Region {
            x: x as u32,
            y: y as u32,
            width: rw as u32,
            height: rh as u32,
            margin: 0,
        };
        let cut: Vec<f64> = (y..y + rh)
            .flat_map(|row| &whole[(row * w + x) * 3..(row * w + x + rw) * 3])
            .copied()
            .collect();
        assert!(
            run(3, Some(region)) == cut,
            "{}: a region is not the cut",
            f.name
        );
    }
}

#[test]
fn a_client_model_with_no_session_is_refused_by_the_field_that_names_it() {
    for f in FEATURES {
        let none = Call {
            sessions: Vec::new(),
            ..call(&f)
        };
        assert_eq!(refused((f.run)(&none), f.name), f.field, "{}", f.name);
        // Another version is another model.
        let newer = ModelSession::client(f.name, "2", (f.runtime)()).unwrap();
        let newer = Call {
            sessions: vec![newer],
            ..call(&f)
        };
        assert!(
            matches!((f.run)(&newer), Err(PixlError::InvalidRequest { .. })),
            "{}: ran on another version",
            f.name
        );
    }
}

/// A runtime that spoils the last part of another's work.
fn spoiled(
    f: &Feature,
    spoil: impl Fn(&mut Vec<Tensor<'static>>, &CancelToken) -> Result<(), PixlError>
    + Send
    + Sync
    + 'static,
) -> Vec<Arc<ModelSession>> {
    let inner = (f.runtime)();
    let runtime = Runtime {
        description: inner.description.clone(),
        answer: Box::new(move |inputs, cancel| {
            let mut answer = (inner.answer)(inputs, cancel)?;
            spoil(&mut answer, cancel)?;
            Ok(answer)
        }),
        running: AtomicBool::new(false),
    };
    vec![session(f.name, Arc::new(runtime))]
}

#[test]
fn a_cancel_during_the_run_stops_the_call_whatever_the_runtime_answers() {
    for f in FEATURES {
        for gives_up in [false, true] {
            let token = CancelToken::new();
            let cancelled = Call {
                sessions: spoiled(&f, move |_, cancel| {
                    // The token it is handed is the call's own.
                    assert!(!cancel.is_cancelled());
                    cancel.cancel();
                    if gives_up {
                        return Err(PixlError::Cancelled {
                            stage: "mine".into(),
                        });
                    }
                    Ok(())
                }),
                cancel: Some(token.clone()),
                ..call(&f)
            };
            let answered = (f.run)(&cancelled);
            assert!(
                matches!(answered, Err(PixlError::Cancelled { .. })),
                "{}: {answered:?}",
                f.name
            );
            assert!(token.is_cancelled());
        }
    }
}

#[test]
fn an_answer_that_is_not_what_the_model_declares_is_refused_by_model_and_tensor() {
    type Spoil = fn(&mut Vec<Tensor<'static>>);
    let spoils: [(&str, Spoil); 7] = [
        ("a name it does not declare", |a| a[0].name.push('?')),
        ("one tensor twice", |a| a.push(a[0].clone())),
        ("a tensor missing", |a| {
            a.remove(0);
        }),
        ("a rank it does not declare", |a| a[0].shape.push(1)),
        ("a shape its samples do not fill", |a| {
            match &mut a[0].data {
                TensorData::F32(d) => drop(d.to_mut().pop()),
                TensorData::F16(d) => drop(d.to_mut().pop()),
                other => panic!("an answer of {:?}", other.element()),
            }
        }),
        ("another element", |a| {
            a[0].data = TensorData::I32(vec![0; a[0].data.len()].into())
        }),
        ("a sample that is not a number", |a| match &mut a[0].data {
            TensorData::F32(d) => d.to_mut()[0] = f32::NAN,
            TensorData::F16(d) => d.to_mut()[0] = half::f16::INFINITY,
            other => panic!("an answer of {:?}", other.element()),
        }),
    ];
    for f in FEATURES {
        let names: Vec<String> = (f.runtime)()
            .description
            .outputs
            .iter()
            .map(|t| t.name.clone())
            .collect();
        for (what, spoil) in spoils {
            let bad = Call {
                sessions: spoiled(&f, move |answer, _| {
                    spoil(answer);
                    Ok(())
                }),
                ..call(&f)
            };
            match (f.run)(&bad) {
                Err(PixlError::Model { stage, detail }) => {
                    assert_eq!(stage, "run", "{} with {what}: {detail}", f.name);
                    assert!(
                        detail.contains(f.name) && names.iter().any(|n| detail.contains(n)),
                        "{} with {what}: {detail}",
                        f.name
                    );
                }
                other => panic!("{} with {what}: {other:?}", f.name),
            }
        }
    }
}

#[test]
fn a_runtimes_own_error_is_the_models_and_says_which() {
    let f = &FEATURES[0];
    let failing = Call {
        sessions: spoiled(f, |_, _| {
            Err(PixlError::Unsupported {
                operation: "the device".into(),
                detail: "went away".into(),
            })
        }),
        ..call(f)
    };
    match (f.run)(&failing) {
        Err(PixlError::Model { stage, detail }) => {
            assert_eq!(stage, "run");
            assert!(
                detail.contains(f.name) && detail.contains("went away"),
                "{detail}"
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn calls_on_one_session_take_turns() {
    let f = &FEATURES[0];
    let shared = call(f);
    let alone = (f.run)(&shared).unwrap();
    // The runtime itself panics if two runs meet.
    std::thread::scope(|s| {
        let calls: Vec<_> = (0..4).map(|_| s.spawn(|| (f.run)(&shared))).collect();
        for c in calls {
            assert!(c.join().unwrap().unwrap() == alone);
        }
    });
}

#[test]
fn a_session_is_made_only_of_a_description_pixl_can_hold() {
    let image = || f32s("image", &[1, 3, 0, 0]);
    let of = |inputs, outputs| runtime(inputs, outputs, |_, _| Vec::new());
    let cases = [
        ("", "1", of(vec![image()], vec![image()]), "model.id"),
        ("m", "", of(vec![image()], vec![image()]), "model.version"),
        ("m", "1", of(vec![image()], vec![]), "runtime.outputs"),
        (
            "m",
            "1",
            of(vec![f32s("", &[1])], vec![image()]),
            "runtime.inputs[0].name",
        ),
        (
            "m",
            "1",
            of(vec![image()], vec![image(), image()]),
            "runtime.outputs[1].name",
        ),
        (
            "m",
            "1",
            of(
                vec![info("t", ElementType::Other("string".into()), &[1])],
                vec![image()],
            ),
            "runtime.inputs[0].element",
        ),
    ];
    for (id, version, runtime, field) in cases {
        assert_eq!(
            refused(ModelSession::client(id, version, runtime), field),
            field
        );
    }
    // And PIXL loads no client's model.
    assert_eq!(
        refused(ModelSession::load(client("m"), None), "load"),
        "model"
    );
}

#[test]
fn a_request_stays_plain_json_and_a_session_no_model_names_is_refused() {
    let f = &FEATURES[0];
    let json = serde_json::to_value(client("restore")).unwrap();
    assert_eq!(
        json,
        serde_json::json!({ "Client": { "id": "restore", "version": "1" } })
    );
    assert_eq!(
        serde_json::from_value::<ModelRef>(json).unwrap(),
        client("restore")
    );
    let mut stray = call(f);
    stray.sessions.push(session("another", invert()));
    assert_eq!(refused((f.run)(&stray), f.name), "sessions[1]");
}

/// The report says which client's model ran.
#[test]
fn a_report_names_the_clients_model_by_id_and_version() {
    let f = &FEATURES[0];
    let report = convert(ConvertRequest {
        enhance: Some(vec![restorer(f.name, TensorElement::F32)]),
        ..request(picture(), InputFormat::Png, &call(f))
    })
    .unwrap();
    let detail = report
        .render
        .nodes
        .iter()
        .find_map(|n| n.detail.as_ref().filter(|_| n.kind == "Enhance"))
        .expect("the chain's report");
    let ran = ModelRan::Client {
        id: f.name.into(),
        version: "1".into(),
    };
    assert!(detail.contains(&format!("{ran:?}")), "{detail}");
}

/// What the model states of itself is held to the request, as an ONNX
/// graph's metadata is.
#[test]
fn a_model_that_states_another_space_is_refused_by_that_field() {
    let f = &FEATURES[0];
    let mut runtime = Arc::into_inner(invert()).unwrap();
    let space = ModelSpace::PixlRgb {
        encoding: ModelEncoding::Log {
            gain: 64.0,
            peak: 8.0,
        },
    };
    let stated = serde_json::to_string(&space).unwrap();
    runtime
        .description
        .metadata
        .insert("pixl.model_space".into(), stated);
    let pinned = Call {
        sessions: vec![session(f.name, Arc::new(runtime))],
        ..call(f)
    };
    assert_eq!(refused((f.run)(&pinned), f.name), "steps[0].model_space");
}

/// An embedding carries its client encoder through its bytes, and a decoder
/// of another version is refused.
#[test]
fn an_embedding_keeps_the_identity_of_a_clients_encoder() {
    let made = embedding();
    let back = PromptEmbedding::from_bytes(made.to_bytes()).unwrap();
    assert_eq!(back.provenance().encoder, encoder_identity());
    let prompt = FEATURES.into_iter().find(|f| f.name == "prompt").unwrap();
    let mut other = prompt_request(&call(&prompt));
    other.decoder.encoder = ModelIdentity::Client {
        id: "encode".into(),
        version: "2".into(),
    };
    assert_eq!(refused(segment_prompt(other), "encoder"), "decoder.encoder");
}

/// The memory sampler beside a case is stopped by an unwind too, so a
/// panicking runtime panics the call instead of hanging it.
/// A 64 × 32 tile answered 32 × 64 holds the right count of samples and is
/// not a picture of the tile.
#[test]
fn a_transposed_answer_is_refused_and_not_read_as_a_picture() {
    let image = |name| f32s(name, &[1, 3, 0, 0]);
    let turned = runtime(vec![image("image")], vec![image("out")], |inputs, _| {
        let (shape, v) = fed(inputs, "image");
        vec![tensor("out", &[1, 3, shape[3], shape[2]], v.to_vec())]
    });
    let mut step = restorer("restore", TensorElement::F32);
    if let EnhanceStep::Model(e) = &mut step {
        e.tiling = ModelInput::Dynamic {
            tile: 64,
            overlap: 8,
            multiple: 2,
        };
    }
    let call = Call {
        sessions: vec![session("restore", turned)],
        ..no_model()
    };
    let got = converted(ConvertRequest {
        enhance: Some(vec![step]),
        ..request(wide_picture(), InputFormat::Png, &call)
    });
    assert_eq!(refused(got, "transposed"), "steps[0]");
}

/// A text encoder with a float and a bool output, as SAM 3's community
/// exports answer a text mask: the features in `element`, the mask true where
/// a token is.
fn masking(element: ElementType) -> Arc<Runtime> {
    let half = element == ElementType::F16;
    runtime(
        vec![info("tokens", ElementType::I64, &[1, CONTEXT])],
        vec![
            info("words", element, &[1, CONTEXT]),
            info("text_mask", ElementType::Bool, &[1, CONTEXT]),
        ],
        move |inputs, _| {
            let TensorData::I64(t) = &inputs[0].data else {
                panic!("{:?}", inputs[0].data.element())
            };
            let words: Vec<f32> = t.iter().map(|&t| t as f32).collect();
            let words = if half {
                TensorData::F16(words.iter().map(|&v| half::f16::from_f32(v)).collect())
            } else {
                TensorData::F32(words.into())
            };
            let answered = |name: &str, data| Tensor {
                name: name.into(),
                shape: vec![1, CONTEXT],
                data,
            };
            vec![
                answered("words", words),
                answered(
                    "text_mask",
                    TensorData::Bool(t.iter().map(|&t| t != 0).collect()),
                ),
            ]
        },
    )
}

/// What the concept decoder must be fed beside the embedding and the text.
#[derive(Clone)]
struct Exemplars {
    layout: BoxLayout,
    /// The element of the embedding, the features and the boxes.
    float: ElementType,
    labels: ElementType,
    /// The slot mask's element, when the export has one.
    mask: Option<ElementType>,
    /// The box axis: 0 is free.
    slots: usize,
    /// What it must receive: boxes, labels, mask.
    boxes: Vec<f32>,
    given: Vec<i64>,
    padding: Vec<i64>,
}

/// An input's samples as numbers, whatever its element.
fn numbers(inputs: &[Tensor<'_>], name: &str, element: &ElementType) -> (Vec<usize>, Vec<f32>) {
    let t = inputs.iter().find(|t| t.name == name).unwrap();
    assert_eq!(&t.data.element(), element, "{name}");
    let v = match &t.data {
        TensorData::F32(d) => d.to_vec(),
        TensorData::F16(d) => d.iter().map(|v| v.to_f32()).collect(),
        TensorData::I64(d) => d.iter().map(|&v| v as f32).collect(),
        TensorData::I32(d) => d.iter().map(|&v| v as f32).collect(),
        TensorData::U8(d) => d.iter().map(|&v| f32::from(v)).collect(),
        TensorData::Bool(d) => d.iter().map(|&v| f32::from(u8::from(v))).collect(),
    };
    (t.shape.clone(), v)
}

/// A decoder of one query that asserts what it is fed. Its box is, on the
/// grid, cx 0.5 cy 0.5 w 0.5 h 0.75.
fn prompted(e: Exemplars) -> Arc<Runtime> {
    let seq = e.layout == BoxLayout::SequenceFirst;
    let slots = e.slots;
    let (boxes, labels) = if seq {
        (vec![slots, 1, 4], vec![slots, 1])
    } else {
        (vec![1, slots, 4], vec![1, slots])
    };
    let mut declared = vec![
        info("embed", e.float.clone(), &[1, 3, 16, 16]),
        info("words", e.float.clone(), &[1, CONTEXT]),
        info("text_mask", ElementType::Bool, &[1, CONTEXT]),
        info("exemplar_boxes", e.float.clone(), &boxes),
        info("exemplar_labels", e.labels.clone(), &labels),
    ];
    if let Some(m) = &e.mask {
        declared.push(info("exemplar_mask", m.clone(), &[1, slots]));
    }
    runtime(
        declared,
        vec![
            f32s("logits", &[1, 1]),
            f32s("boxes", &[1, 1, 4]),
            f32s("masks", &[1, 1, 16, 16]),
            f32s("presence", &[1, 1]),
        ],
        move |inputs, _| {
            let n = e.given.len();
            let lead = if seq { [n, 1] } else { [1, n] };
            let shaped = |last: &[usize]| [&lead[..], last].concat();
            assert_eq!(numbers(inputs, "embed", &e.float).0, [1, 3, 16, 16]);
            // The start token, 49 406, is 49 408 as a half float.
            let start = if e.float == ElementType::F16 {
                49408.0
            } else {
                49406.0
            };
            assert_eq!(numbers(inputs, "words", &e.float).1[0], start);
            assert_eq!(numbers(inputs, "text_mask", &ElementType::Bool).1[0], 1.0);
            let got = numbers(inputs, "exemplar_boxes", &e.float);
            assert_eq!(got, (shaped(&[4]), e.boxes.clone()));
            let got = numbers(inputs, "exemplar_labels", &e.labels);
            let want = e.given.iter().map(|&v| v as f32).collect();
            assert_eq!(got, (shaped(&[]), want));
            if let Some(m) = &e.mask {
                let want = e.padding.iter().map(|&v| v as f32).collect();
                assert_eq!(numbers(inputs, "exemplar_mask", m), (vec![1, n], want));
            }
            vec![
                tensor("logits", &[1, 1], vec![4.0]),
                tensor("boxes", &[1, 1, 4], vec![0.5, 0.5, 0.5, 0.75]),
                tensor("masks", &[1, 1, 16, 16], vec![1.0; 256]),
                tensor("presence", &[1, 1], vec![4.0]),
            ]
        },
    )
}

/// The embedding of the wide picture letterboxed in the middle of the 64²
/// grid: the content is rows 16 to 48.
fn letterboxed() -> Arc<PromptEmbedding> {
    let fit = SegmentFit::Letterbox {
        fill: Rgb {
            r: 0.0,
            g: 0.0,
            b: 0.0,
        },
        anchor: LetterboxAnchor::Centre,
    };
    embedded_on(
        wide_picture(),
        fit,
        &Call {
            sessions: vec![session("encode", pooling())],
            ..no_model()
        },
    )
    .unwrap()
}

#[test]
fn exemplars_reach_the_decoder_on_the_grid_in_its_own_elements() {
    let exemplar = |x, y, width, height, positive| ConceptExemplar {
        rect: CropRect {
            x,
            y,
            width,
            height,
        },
        positive,
    };
    let two = vec![
        exemplar(0.25, 0.25, 0.5, 0.5, true),
        exemplar(0.0, 0.0, 0.25, 0.5, false),
    ];
    // cx, cy, w, h on the grid: x = r.x·64 / 64, y = (16 + r.y·32) / 64.
    let real = [0.5, 0.5, 0.5, 0.25, 0.125, 0.375, 0.25, 0.25];
    let spare = [0.5, 0.5, 0.1, 0.1];
    let padded = [&real[..], &spare, &spare].concat();
    let as_half =
        |v: &[f32]| -> Vec<f32> { v.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect() };
    let cases = [
        (
            "four slots, sequence first",
            two.clone(),
            Exemplars {
                layout: BoxLayout::SequenceFirst,
                float: ElementType::F32,
                labels: ElementType::I64,
                mask: Some(ElementType::Bool),
                slots: 4,
                boxes: padded.clone(),
                given: vec![1, 0, 1, 1],
                padding: vec![0, 0, 1, 1],
            },
        ),
        (
            "four slots, batch first, half floats",
            two.clone(),
            Exemplars {
                layout: BoxLayout::BatchFirst,
                float: ElementType::F16,
                labels: ElementType::Bool,
                mask: Some(ElementType::I64),
                slots: 4,
                boxes: as_half(&padded),
                given: vec![1, 0, 1, 1],
                padding: vec![0, 0, 1, 1],
            },
        ),
        (
            "no mask, no exemplars",
            Vec::new(),
            Exemplars {
                layout: BoxLayout::BatchFirst,
                float: ElementType::F32,
                labels: ElementType::I64,
                mask: None,
                slots: 0,
                boxes: Vec::new(),
                given: Vec::new(),
                padding: Vec::new(),
            },
        ),
    ];
    let embedding = letterboxed();
    let run = |exemplars: Vec<ConceptExemplar>, e: Exemplars| {
        segment_concept(ConceptSegmentRequest {
            embedding: Some(embedding.clone()),
            text_encoder: ConceptTextEncoder {
                model: client("text"),
                tokenizer_path: vocabulary(),
                context_length: CONTEXT as u32,
                tokens: "tokens".into(),
                attention_mask: None,
                outputs: vec!["words".into(), "text_mask".into()],
            },
            decoder: ConceptDecoder {
                model: client("concept"),
                encoder: encoder_identity(),
                exemplars: Some(ExemplarInputs {
                    boxes: "exemplar_boxes".into(),
                    labels: "exemplar_labels".into(),
                    layout: e.layout,
                    mask: e.mask.as_ref().map(|_| "exemplar_mask".into()),
                }),
                logits: "logits".into(),
                boxes: "boxes".into(),
                masks: "masks".into(),
                presence: "presence".into(),
            },
            prompt: ConceptPrompt {
                text: "sky".into(),
                exemplars,
            },
            min_score: 0.5,
            max_instances: 4,
            activation: Activation::None,
            upsample: NEAREST,
            bounds_at: None,
            png: PLANE_PNG,
            threads: 2,
            plane_longest: None,
            sessions: vec![
                session("text", masking(e.float.clone())),
                session("concept", prompted(e)),
            ],
            cancel: None,
        })
    };
    for (name, exemplars, e) in cases.clone() {
        let report = run(exemplars, e).expect(name);
        // The box back off the letterbox, clipped to the frame: x = u,
        // y = (v·64 − 16) / 32.
        let r = report.instances[0].rect;
        assert_eq!(
            [r.x, r.y, r.width, r.height],
            [0.25, 0.0, 0.5, 1.0],
            "{name}"
        );
    }
    let slotted = cases[0].2.clone();
    let five = vec![two[0]; 5];
    assert_eq!(
        refused(run(five, slotted.clone()), "five"),
        "prompt.exemplars"
    );
    let free = Exemplars {
        slots: 0,
        ..slotted
    };
    assert_eq!(
        refused(run(two, free), "free axis"),
        "decoder.exemplars.mask"
    );
}

#[test]
fn a_benchmark_of_a_panicking_runtime_panics_and_returns() {
    let image = |name| f32s(name, &[1, 3, 0, 0]);
    let broken = runtime(vec![image("image")], vec![image("out")], |_, _| {
        panic!("the runtime broke")
    });
    let request = BenchmarkRequest {
        cases: vec![BenchmarkCase {
            name: "broken".into(),
            model: client("restore"),
            feed: BenchmarkFeed::Image {
                input: TensorSpec::nchw_rgb_unit("image"),
                width: 16,
                height: 8,
                conditioning: Vec::new(),
            },
        }],
        repeats: 2,
        budgets: Budgets {
            max_load_ms: 60_000,
            max_run_ms: 60_000,
            max_memory_mb: 65_536,
        },
        cancel: None,
        sessions: vec![session("restore", broken)],
    };
    let call = std::thread::spawn(move || benchmark(request));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !call.is_finished() {
        assert!(std::time::Instant::now() < deadline, "the call hangs");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(call.join().is_err());
}

#[test]
fn a_benchmark_measures_a_clients_model_and_names_no_onnx_runtime() {
    let request = |sessions| BenchmarkRequest {
        cases: vec![BenchmarkCase {
            name: "invert".into(),
            model: client("restore"),
            feed: BenchmarkFeed::Image {
                input: TensorSpec::nchw_rgb_unit("image"),
                width: 16,
                height: 8,
                conditioning: Vec::new(),
            },
        }],
        repeats: 4,
        budgets: Budgets {
            max_load_ms: 60_000,
            max_run_ms: 60_000,
            max_memory_mb: 65_536,
        },
        cancel: None,
        sessions,
    };
    let report = benchmark(request(vec![session("restore", invert())])).unwrap();
    assert_eq!(report.runtime_version, None);
    let case = &report.cases[0];
    assert_eq!((case.error.as_deref(), case.fits), (None, true));
    assert_eq!((case.load_ms, case.runs), (Some(0), 4));
    assert_eq!(case.output_shapes, [[1, 3, 8, 16]]);
    assert_eq!(case.repeatable, Some(true));
    assert_eq!(
        refused(benchmark(request(Vec::new())), "none"),
        "cases[0].model"
    );
}
