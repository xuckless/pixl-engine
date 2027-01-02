//! `segment()`: fixed-class models, their planes, and how the planes reach
//! the frame.
//!
//! The synthetic models (`tests/models/synthetic/`) have answers known
//! exactly, so the geometry — stretch, letterbox, an answer on a grid of
//! another size, orientation — is checked against the frame itself. U²-Netp
//! and U²-Net run on a photograph with an object pasted in, whose mask is
//! known exactly.
//!
//! Needs the `enhance` feature and `sh tests/models/fetch.sh`; a missing
//! asset fails the test, it never skips.

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::onnx_mut;

use pixl_engine::graph::Placement;
use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::framing::Framing as FramingNode;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::planes::mask_raster::MaskRaster;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn bare(mut e: PixlError) -> PixlError {
    match &mut e {
        PixlError::InvalidRequest { field, .. } => {
            if let Some(rest) = field.strip_prefix("nodes[")
                && let Some(end) = rest.find("].")
            {
                *field = rest[end + 2..].to_string();
            }
        }
        PixlError::Cancelled { stage } if stage.starts_with("nodes[") => {
            *stage = "decode".into();
        }
        _ => {}
    }
    e
}

fn resources(files: HashMap<String, Arc<Vec<u8>>>, sessions: Vec<Arc<ModelSession>>) -> Resources {
    Resources {
        stills: HashMap::new(),
        plugins: HashMap::new(),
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
    let uid = Uid::derive(Uid(91), path);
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
        (
            Some(RawMode::Develop {
                scaling,
                demosaic,
                white_balance,
                calibrate,
                srgb_gamma,
                crop,
                resolution,
                colour,
                dng_opcodes,
            }),
            InputFormat::Raw,
        ) => {
            let decode = add_node(
                nodes,
                "raw/decode",
                NodeKind::RawDecode(RawDecode {
                    source: file,
                    dng_opcodes: *dng_opcodes,
                    frame: RawFrame {
                        crop: *crop,
                        resolution: *resolution,
                        upright: true,
                    },
                }),
                &[],
            );
            add_node(
                nodes,
                "raw/develop",
                NodeKind::RawDevelop(RawDevelop {
                    mode: RawDevelopMode::Clamped {
                        scaling: *scaling,
                        demosaic: *demosaic,
                        white_balance: *white_balance,
                        calibrate: *calibrate,
                        srgb_gamma: *srgb_gamma,
                        colour: colour.clone(),
                    },
                    colour: SourceColour::Embedded,
                }),
                &[("mosaic", decode)],
            )
        }
        (Some(RawMode::Scene { .. }), InputFormat::Raw) => {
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
        resources: resources(files, sessions),
    })
    .map_err(bare)?;
    match &report.outputs[0].1 {
        Value::Measurement(m) => {
            m.downcast_ref::<SegmentReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not SegmentReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("the analysis output is {other:?}, not a Measurement"),
        }),
    }
}

fn mask_coverage(png_bytes: &[u8], w: u32, h: u32) -> f64 {
    let mut nodes = Vec::new();
    let frame = add_node(
        &mut nodes,
        "frame",
        NodeKind::Solid(Solid {
            rect: Rect::new(0, 0, w, h),
            rgb: [0.0; 3],
            alpha: 1.0,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        }),
        &[],
    );
    let mask = add_node(
        &mut nodes,
        "mask",
        NodeKind::MaskRaster(MaskRaster {
            raster: RasterMask {
                source: RasterRef::PngBytes(png_bytes.to_vec()),
                resampler: Resampler::Bilinear,
            },
        }),
        &[("frame", frame)],
    );
    let graph = Graph {
        nodes,
        outputs: vec![Output {
            name: "mask".into(),
            from: mask,
        }],
    };
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["mask".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources: resources(HashMap::new(), Vec::new()),
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Plane(p) => p.data.iter().map(|&v| v as f64).sum::<f64>() / p.data.len() as f64,
        other => panic!("expected a plane, got {other:?}"),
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

/// A `w × h` PNG whose three channels are `f(x, y)` in `0..=1`, at `depth`.
fn png_of(w: u32, h: u32, depth: Depth, f: impl Fn(u32, u32) -> [f64; 3]) -> Vec<u8> {
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            for v in f(x, y) {
                match depth {
                    Depth::Eight => data.push((v * 255.0).round() as u8),
                    Depth::Sixteen => {
                        data.extend_from_slice(&((v * 65535.0).round() as u16).to_ne_bytes())
                    }
                    Depth::F32 => data.extend_from_slice(&(v as f32).to_ne_bytes()),
                }
            }
        }
    }
    let img = Image {
        width: w,
        height: h,
        channels: 3,
        depth,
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

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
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
            threads: 4,
            optimisation: GraphOptimisation::All,
            deterministic: true,
            intra_op_spinning: false,
            cpu_arena: true,
            dimensions: Vec::new(),
        },
    })
}

fn rgb(r: f32, g: f32, b: f32) -> Rgb {
    Rgb { r, g, b }
}

fn identity() -> ClassSegmenter {
    ClassSegmenter {
        model: model(synthetic("identity1_nchw_f32")),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("input"),
        scale: InputScale::Unit,
        size: SegmentSize::Fixed {
            width: 64,
            height: 64,
        },
        fit: SegmentFit::Stretch,
        resampler: Resampler::Nearest,
        outputs: vec![planes(
            "output",
            Activation::None,
            &[(0, "red"), (1, "green")],
        )],
    }
}

fn planes(tensor: &str, activation: Activation, which: &[(u32, &str)]) -> PlaneSource {
    PlaneSource {
        tensor: tensor.into(),
        layout: TensorLayout::Nchw,
        activation,
        quantity: PlaneQuantity::Coverage,
        planes: which
            .iter()
            .map(|&(index, name)| PlaneName {
                indices: vec![index],
                name: name.into(),
            })
            .collect(),
    }
}

fn request(png: Vec<u8>, segmenter: ClassSegmenter, upsample: PlaneUpsample) -> SegmentRequest {
    SegmentRequest {
        source: Source::Bytes(png),
        input: InputFormat::Png,
        raw: None,
        gain_map: None,
        orientation: Orientation::Normal,
        lens: None,
        region: None,
        segmenter: Segmenter::Classes(segmenter),
        upsample,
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

const NEAREST: PlaneUpsample = PlaneUpsample::Resample {
    kernel: Resampler::Nearest,
};
const BILINEAR: PlaneUpsample = PlaneUpsample::Resample {
    kernel: Resampler::Bilinear,
};

fn plane<'a>(report: &'a SegmentReport, name: &str) -> &'a SegmentPlane {
    report
        .planes
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| {
            panic!(
                "no plane `{name}` in {:?}",
                report.planes.iter().map(|p| &p.name).collect::<Vec<_>>()
            )
        })
}

fn refusal(r: SegmentRequest) -> String {
    match segment(r) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected a refusal by field, got {other:?}"),
    }
}

#[test]
fn an_identity_model_hands_back_the_frame_it_was_shown() {
    let (w, h) = (64u32, 48u32);
    let r8 = |x: u32, y: u32| (x * 4 + y) % 256;
    let g8 = |_: u32, y: u32| (y * 5) % 256;
    let png = png_of(w, h, Depth::Eight, |x, y| {
        [r8(x, y) as f64 / 255.0, g8(x, y) as f64 / 255.0, 0.5]
    });
    let mut seg = identity();
    seg.size = SegmentSize::Fixed {
        width: w,
        height: h,
    };
    let report = segment(request(png, seg, NEAREST)).unwrap();
    assert_eq!((report.frame_width, report.frame_height), (w, h));
    assert_eq!((report.grid_width, report.grid_height), (w, h));
    assert_eq!(report.input_clipped, 0);
    assert!(!report.grey_as_rgb);
    for (name, f) in [("red", &r8 as &dyn Fn(u32, u32) -> u32), ("green", &g8)] {
        let p = plane(&report, name);
        let img = decode_png(&p.png);
        assert_eq!((img.width, img.height, img.channels), (w, h, 1));
        for y in 0..h {
            for x in 0..w {
                let at = ((y * w + x) * 2) as usize;
                let got = u16::from_ne_bytes([img.data[at], img.data[at + 1]]);
                assert_eq!(got as u32, f(x, y) * 257, "{name} at {x},{y}");
            }
        }
        assert_eq!(p.clamped, 0);
    }
    let red = plane(&report, "red");
    assert_eq!(red.raw_min, 0.0);
    assert_eq!(red.raw_max, 1.0);
}

#[test]
fn a_plane_carries_its_stated_quantity_and_the_same_bytes() {
    let (w, h) = (64u32, 48u32);
    let png = png_of(w, h, Depth::Eight, |x, y| {
        [x as f64 / w as f64, y as f64 / h as f64, 0.5]
    });
    let run = |quantity: PlaneQuantity| {
        let mut seg = identity();
        seg.outputs[0].activation = Activation::MinMax;
        seg.outputs[0].quantity = quantity;
        segment(request(png.clone(), seg, BILINEAR)).unwrap()
    };
    let coverage = run(PlaneQuantity::Coverage);
    for q in [PlaneQuantity::Depth, PlaneQuantity::Disparity] {
        let report = run(q);
        for (p, c) in report.planes.iter().zip(&coverage.planes) {
            assert_eq!(p.quantity, q);
            // The quantity is a statement: it moves no sample.
            assert_eq!(p.png, c.png, "{q:?} {}", p.name);
        }
    }
    assert!(
        coverage
            .planes
            .iter()
            .all(|p| p.quantity == PlaneQuantity::Coverage)
    );
    assert_eq!(PlaneQuantity::Coverage.depth(), None);
    assert_eq!(PlaneQuantity::Depth.depth(), Some(DepthQuantity::Depth));
    assert_eq!(
        PlaneQuantity::Disparity.depth(),
        Some(DepthQuantity::Disparity)
    );
}

/// Mean and interior-maximum absolute error of a plane against `truth`,
/// leaving out `border` pixels at every edge of the frame.
fn errors(v: &[f64], w: u32, h: u32, border: u32, truth: impl Fn(u32, u32) -> f64) -> (f64, f64) {
    let (mut sum, mut max) = (0.0, 0f64);
    for y in 0..h {
        for x in 0..w {
            let e = (v[(y * w + x) as usize] - truth(x, y)).abs();
            sum += e;
            if x >= border && y >= border && x + border < w && y + border < h {
                max = max.max(e);
            }
        }
    }
    (sum / (w * h) as f64, max)
}

#[test]
fn every_fit_maps_the_grid_back_onto_the_frame() {
    let (w, h) = (200u32, 90u32);
    let fx = |x: u32| x as f64 / (w - 1) as f64;
    let fy = |y: u32| y as f64 / (h - 1) as f64;
    let png = png_of(w, h, Depth::Sixteen, |x, y| [fx(x), fy(y), 0.5]);
    let letterbox = |anchor| SegmentFit::Letterbox {
        fill: rgb(1.0, 0.0, 1.0),
        anchor,
    };
    let fixed = SegmentSize::Fixed {
        width: 64,
        height: 64,
    };
    let cases = [
        (
            "identity, stretch",
            "identity1_nchw_f32",
            fixed,
            SegmentFit::Stretch,
        ),
        (
            "identity, centred",
            "identity1_nchw_f32",
            fixed,
            letterbox(LetterboxAnchor::Centre),
        ),
        (
            "identity, top-left",
            "identity1_nchw_f32",
            fixed,
            letterbox(LetterboxAnchor::TopLeft),
        ),
        (
            "identity, longest side",
            "identity1_nchw_f32",
            SegmentSize::LongestSide {
                longest: 64,
                multiple: 16,
            },
            letterbox(LetterboxAnchor::Centre),
        ),
        (
            "half grid, stretch",
            "pool2_nchw_f32",
            fixed,
            SegmentFit::Stretch,
        ),
        (
            "half grid, centred",
            "pool2_nchw_f32",
            fixed,
            letterbox(LetterboxAnchor::Centre),
        ),
    ];
    for (what, m, size, fit) in cases {
        let mut seg = identity();
        seg.model = model(synthetic(m));
        seg.size = size;
        seg.fit = fit;
        seg.resampler = Resampler::Bilinear;
        let report = segment(request(png.clone(), seg, BILINEAR)).unwrap();
        let (pw, ph, red) = values(&plane(&report, "red").png);
        let (_, _, green) = values(&plane(&report, "green").png);
        assert_eq!((pw, ph), (w, h));
        // The grid is 64 wide for 200 frame pixels; a half-grid answer
        // covers the frame's top and bottom rows with pixels half of which
        // are letterbox, so leave a band of two answer pixels out of the
        // maximum.
        let border = 2 * (w as f64 / report.content.width as f64 * 2.0).ceil() as u32;
        let (mr, xr) = errors(&red, w, h, border, |x, _| fx(x));
        let (mg, xg) = errors(&green, w, h, border, |_, y| fy(y));
        eprintln!(
            "{what}: content {:?} on {}×{}, red mean {mr:.5} max {xr:.5}, green mean {mg:.5} max {xg:.5}",
            report.content, report.grid_width, report.grid_height
        );
        assert!(mr < 0.01 && xr < 0.03, "{what}: red {mr} {xr}");
        assert!(mg < 0.015 && xg < 0.04, "{what}: green {mg} {xg}");
    }
}

#[test]
fn the_letterbox_never_reaches_the_frame() {
    let png = png_of(150, 60, Depth::Eight, |_, _| [0.0, 0.0, 0.0]);
    for kernel in [Resampler::Bilinear, Resampler::Lanczos3] {
        let mut seg = identity();
        seg.fit = SegmentFit::Letterbox {
            fill: rgb(1.0, 1.0, 1.0),
            anchor: LetterboxAnchor::Centre,
        };
        seg.resampler = kernel;
        let report = segment(request(
            png.clone(),
            seg,
            PlaneUpsample::Resample { kernel },
        ))
        .unwrap();
        assert_eq!(report.content.height, 26, "{:?}", report.content);
        for p in &report.planes {
            let (_, _, v) = values(&p.png);
            assert!(
                v.iter().all(|&x| x == 0.0),
                "{kernel:?}: {} took up fill",
                p.name
            );
            assert_eq!(p.coverage, 0.0);
        }
    }
}

#[test]
fn each_activation_is_the_formula_stated() {
    let (w, h) = (32u32, 16u32);
    let f = |x: u32, y: u32| {
        [
            ((x * 7 + y * 3) % 256) as f64 / 255.0,
            ((x * 11 + 5) % 256) as f64 / 255.0,
            (40 + (x + y) % 100) as f64 / 255.0,
        ]
    };
    let png = png_of(w, h, Depth::Eight, f);
    let mut seg = identity();
    seg.size = SegmentSize::Fixed {
        width: w,
        height: h,
    };
    seg.outputs = vec![
        planes("output", Activation::Sigmoid, &[(0, "sigmoid")]),
        planes("output", Activation::Softmax, &[(1, "softmax")]),
        planes("output", Activation::MinMax, &[(2, "minmax")]),
    ];
    let report = segment(request(png, seg, NEAREST)).unwrap();
    // Blue is 40 + (x + y) % 100 with x + y at most 31 + 15.
    let (lo, hi) = (40.0 / 255.0, 86.0 / 255.0);
    let mm = plane(&report, "minmax");
    assert!((mm.raw_min as f64 - lo).abs() < 1e-6 && (mm.raw_max as f64 - hi).abs() < 1e-6);
    type Formula = Box<dyn Fn([f64; 3]) -> f64>;
    let expect: [(&str, Formula); 3] = [
        ("sigmoid", Box::new(|p| 1.0 / (1.0 + (-p[0]).exp()))),
        (
            "softmax",
            Box::new(|p| p[1].exp() / (p[0].exp() + p[1].exp() + p[2].exp())),
        ),
        ("minmax", Box::new(move |p| (p[2] - lo) / (hi - lo))),
    ];
    for (name, formula) in expect {
        let (_, _, v) = values(&plane(&report, name).png);
        for y in 0..h {
            for x in 0..w {
                let want = formula(f(x, y));
                let got = v[(y * w + x) as usize];
                assert!(
                    (got - want).abs() <= 1.0 / 65535.0 + 1e-6,
                    "{name} at {x},{y}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn image_max_scaling_divides_by_the_brightest_sample() {
    let png = png_of(16, 16, Depth::Eight, |x, y| {
        [(x * 6) as f64 / 255.0, (y * 6) as f64 / 255.0, 0.1]
    });
    let mut seg = identity();
    seg.size = SegmentSize::Fixed {
        width: 16,
        height: 16,
    };
    seg.scale = InputScale::ImageMax;
    let report = segment(request(png, seg, NEAREST)).unwrap();
    let max = 90.0 / 255.0;
    assert!((report.input_divisor.unwrap() as f64 - max).abs() < 1e-6);
    let (_, _, red) = values(&plane(&report, "red").png);
    for x in 0..16u32 {
        let want = (x * 6) as f64 / 255.0 / max;
        assert!(
            (red[x as usize] - want).abs() <= 1.0 / 65535.0 + 1e-6,
            "{x}"
        );
    }
    // A black frame stays black, with no divisor.
    let black = png_of(16, 16, Depth::Eight, |_, _| [0.0; 3]);
    let mut seg = identity();
    seg.scale = InputScale::ImageMax;
    assert_eq!(
        segment(request(black, seg, NEAREST)).unwrap().input_divisor,
        None
    );
}

#[test]
fn a_half_precision_interleaved_answer_on_a_finer_grid_is_read_as_declared() {
    let (w, h) = (40u32, 30u32);
    let f = |x: u32, y: u32| [(x * 6) as f64 / 255.0, (y * 8) as f64 / 255.0, 0.25];
    let png = png_of(w, h, Depth::Eight, f);
    let half = TensorSpec {
        layout: TensorLayout::Nhwc,
        element: TensorElement::F16,
        ..TensorSpec::nchw_rgb_unit("image")
    };
    let seg = ClassSegmenter {
        model: model(synthetic("nearest2_nhwc_f16")),
        input: half,
        size: SegmentSize::Fixed {
            width: w,
            height: h,
        },
        outputs: vec![PlaneSource {
            layout: TensorLayout::Nhwc,
            ..planes("upscaled", Activation::None, &[(0, "red"), (1, "green")])
        }],
        ..identity()
    };
    let report = segment(request(png, seg, NEAREST)).unwrap();
    let (_, _, red) = values(&plane(&report, "red").png);
    let (_, _, green) = values(&plane(&report, "green").png);
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            assert!((red[i] - f(x, y)[0]).abs() < 5e-4, "red {x},{y}");
            assert!((green[i] - f(x, y)[1]).abs() < 5e-4, "green {x},{y}");
        }
    }
}

/// A 400×300 frame: an orange disc of radius 100 on green, and its mask.
fn disc() -> (Vec<u8>, impl Fn(u32, u32) -> f64) {
    let inside = |x: u32, y: u32| {
        let (dx, dy) = (x as f64 + 0.5 - 200.0, y as f64 + 0.5 - 150.0);
        (dx * dx + dy * dy).sqrt() < 100.0
    };
    let png = png_of(400, 300, Depth::Eight, move |x, y| {
        if inside(x, y) {
            [230.0 / 255.0, 120.0 / 255.0, 40.0 / 255.0]
        } else {
            [40.0 / 255.0, 90.0 / 255.0, 40.0 / 255.0]
        }
    });
    (png, move |x, y| if inside(x, y) { 1.0 } else { 0.0 })
}

fn disc_segmenter() -> ClassSegmenter {
    ClassSegmenter {
        size: SegmentSize::Fixed {
            width: 32,
            height: 24,
        },
        resampler: Resampler::Bilinear,
        outputs: vec![planes("output", Activation::MinMax, &[(0, "disc")])],
        ..identity()
    }
}

#[test]
fn guided_upsampling_puts_a_coarse_edge_on_the_frames_edge() {
    let (png, truth) = disc();
    let err = |upsample| {
        let report = segment(request(png.clone(), disc_segmenter(), upsample)).unwrap();
        let (w, h, v) = values(&plane(&report, "disc").png);
        let (mean, _) = errors(&v, w, h, 0, &truth);
        let band = v.iter().filter(|&&x| x > 0.05 && x < 0.95).count() as f64 / v.len() as f64;
        (mean, band)
    };
    let (resampled, resampled_band) = err(BILINEAR);
    let (guided, guided_band) = err(PlaneUpsample::Guided {
        radius: 0.1,
        epsilon: 1e-4,
    });
    eprintln!(
        "disc from a 32×24 grid: bilinear error {resampled:.4} (soft band {resampled_band:.3}), guided {guided:.4} (band {guided_band:.3})"
    );
    assert!(guided < resampled * 0.3, "{guided} vs {resampled}");
    assert!(
        guided_band < resampled_band * 0.2,
        "{guided_band} vs {resampled_band}"
    );
}

#[test]
fn a_refined_plane_snaps_a_coarse_edge_onto_the_frames_edge() {
    // Pass 127b: the plane refined after its upsample, guided by the frame
    // as the model was shown it; the same at any thread count, and its
    // field named when it is wrong.
    let (png, truth) = disc();
    let refined = |refine: Refine, threads: u32, plane_longest: Option<u32>| {
        segment(SegmentRequest {
            refine: Some(refine),
            threads,
            plane_longest,
            ..request(png.clone(), disc_segmenter(), BILINEAR)
        })
        .unwrap()
    };
    let bilinear = segment(request(png.clone(), disc_segmenter(), BILINEAR)).unwrap();
    let (w, h, v) = values(&plane(&bilinear, "disc").png);
    let (resampled, _) = errors(&v, w, h, 0, &truth);
    let snap = Refine::EdgeSnap(EdgeSnap { distance: 0.03 });
    let report = refined(snap, 4, None);
    let (w, h, v) = values(&plane(&report, "disc").png);
    let (snapped, _) = errors(&v, w, h, 0, &truth);
    let soft = v.iter().filter(|&&x| x > 0.0 && x < 1.0).count();
    eprintln!("disc from a 32×24 grid: bilinear error {resampled:.4}, snapped {snapped:.4}");
    assert!(snapped < resampled * 0.3, "{snapped} vs {resampled}");
    assert_eq!(soft, 0, "EdgeSnap's plane is hard");
    for r in [
        snap,
        Refine::Guided(GuidedRefine {
            radius: 0.02,
            epsilon: 1e-3,
            guide: RefineGuide::Colour,
        }),
        Refine::BilateralSolver(BilateralSolver {
            sigma_spatial: 0.02,
            sigma_luma: 0.1,
            sigma_chroma: 0.1,
            lambda: 128.0,
            iterations: 10,
        }),
        Refine::Matting(Matting {
            band: 0.02,
            epsilon: 1e-7,
            iterations: 20,
        }),
    ] {
        for longest in [None, Some(200)] {
            let one = refined(r, 1, longest);
            let four = refined(r, 4, longest);
            assert_eq!(
                plane(&one, "disc").png,
                plane(&four, "disc").png,
                "{r:?} at {longest:?}"
            );
        }
    }
    assert_eq!(
        refusal(SegmentRequest {
            refine: Some(Refine::EdgeSnap(EdgeSnap { distance: 0.0 })),
            ..request(png.clone(), disc_segmenter(), BILINEAR)
        }),
        "refine.EdgeSnap.distance"
    );
}

#[test]
fn a_plane_is_a_mask_raster_as_it_stands() {
    // An exact plane (the identity model's red channel at full size) used as
    // a mask selects exactly what the same values painted by hand do.
    let (w, h) = (120u32, 80u32);
    let r8 = |x: u32, _: u32| (x * 2) % 256;
    let png = png_of(w, h, Depth::Eight, |x, y| {
        [r8(x, y) as f64 / 255.0, 0.3, 0.6]
    });
    let mut seg = identity();
    seg.size = SegmentSize::Fixed {
        width: w,
        height: h,
    };
    let report = segment(request(png.clone(), seg, NEAREST)).unwrap();
    let from_model = plane(&report, "red").png.clone();
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&((r8(x, y) * 257) as u16).to_ne_bytes());
        }
    }
    let by_hand = encode_png_image(
        &Image {
            width: w,
            height: h,
            channels: 1,
            depth: Depth::Sixteen,
            data,
            meta: Default::default(),
        },
        PngCompression::Best,
        PngFilter::Paeth,
    );
    assert_ne!(
        from_model, by_hand,
        "different encodings of the same values"
    );
    let graded = |mask: Vec<u8>| {
        convert(ConvertRequest {
            source: Source::Bytes(png.clone()),
            sink: Sink::Bytes,
            input: InputFormat::Png,
            resize: Resize::None,
            resampler: Resampler::Lanczos3,
            pixel: PixelSpec::keep(),
            encode: Encode::Png {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
            metadata: MetadataPolicy::strip_all(),
            // `png_of` writes untagged PNGs; state their codes as sRGB, as
            // `segment`'s source chain does for the same bytes.
            colour: ColourPolicy::Assign {
                to: ColourSpaceRef::Srgb,
            },
            raw: None,
            upscaler: None,
            grade: Some(Grade {
                layers: vec![GradeLayer {
                    name: "masked".into(),
                    enabled: true,
                    opacity: 1.0,
                    mask: Some(Mask {
                        components: vec![MaskComponent {
                            shape: MaskShape::Raster(RasterMask {
                                source: RasterRef::PngBytes(mask),
                                resampler: Resampler::Nearest,
                            }),
                            mode: MaskMode::Add,
                            opacity: 1.0,
                            invert: false,
                            feather: Feather::NONE,
                            refine: None,
                            smooth: 0.0,
                            contrast: 0.0,
                            shift: 0.0,
                        }],
                        edge: None,
                        invert: false,
                        space: None,
                    }),
                    blend: Blend::NORMAL,
                    stages: vec![GradeStage {
                        space: GradeSpace::LinearWorking,
                        ops: vec![GradeOp::Primary(Primary {
                            exposure: 1.0,
                            ..Primary::IDENTITY
                        })],
                    }],
                }],
            }),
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
        .unwrap()
    };
    assert_eq!(
        written_bytes(graded(from_model)),
        written_bytes(graded(by_hand))
    );
}

#[test]
fn the_planes_describe_the_oriented_frame() {
    let (w, h) = (60u32, 40u32);
    let r8 = |x: u32| x * 4;
    let png = png_of(w, h, Depth::Eight, |x, _| [r8(x) as f64 / 255.0, 0.0, 0.0]);
    let mut seg = identity();
    seg.size = SegmentSize::Fixed {
        width: h,
        height: w,
    };
    let mut r = request(png, seg, NEAREST);
    r.orientation = Orientation::Rotate90;
    let report = segment(r).unwrap();
    assert_eq!((report.frame_width, report.frame_height), (h, w));
    let img = decode_png(&plane(&report, "red").png);
    assert_eq!((img.width, img.height), (h, w));
    // Turned a quarter clockwise, output (dx, dy) shows source (dy, h − 1 − dx).
    for dy in 0..w {
        for dx in 0..h {
            let at = ((dy * h + dx) * 2) as usize;
            let got = u16::from_ne_bytes([img.data[at], img.data[at + 1]]) as u32;
            assert_eq!(got, r8(dy) * 257, "{dx},{dy}");
        }
    }
}

/// A developed RAW is already upright: a portrait's planes describe the
/// frame `convert` writes of it, and are the planes of that written PNG.
#[test]
fn a_portrait_raws_planes_describe_the_frame_convert_writes() {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/raws/nikon_df_portrait.NEF");
    assert!(
        file.exists(),
        "missing fixture {}: run `sh tests/raws/fetch.sh`",
        file.display()
    );
    let file = file.to_string_lossy().into_owned();
    let develop = RawMode::Develop {
        scaling: true,
        demosaic: true,
        white_balance: true,
        calibrate: true,
        srgb_gamma: true,
        crop: DngCrop::Best,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
    };
    let written = written_bytes(
        convert(ConvertRequest {
            source: Source::Path(file.clone()),
            sink: Sink::Bytes,
            input: InputFormat::Raw,
            resize: Resize::None,
            resampler: Resampler::Lanczos3,
            pixel: PixelSpec::keep(),
            encode: Encode::Png {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
            metadata: MetadataPolicy::strip_all(),
            // A Develop with `srgb_gamma` states its frame as sRGB (the pattern
            // in tests/dng.rs and tests/raw_sensors.rs); Preserve would ask
            // the source for a description it does not carry.
            colour: ColourPolicy::Assign {
                to: ColourSpaceRef::Srgb,
            },
            raw: Some(develop.clone()),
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
        })
        .unwrap(),
    );
    let info = probe(Source::Bytes(written.clone())).unwrap();
    let (w, h) = (info.width, info.height);
    assert!(h > w, "upright: {w}×{h}");
    let from_raw = segment(SegmentRequest {
        source: Source::Path(file),
        input: InputFormat::Raw,
        raw: Some(develop),
        ..request(Vec::new(), identity(), BILINEAR)
    })
    .unwrap();
    let from_png = segment(request(written, identity(), BILINEAR)).unwrap();
    assert_eq!((from_raw.frame_width, from_raw.frame_height), (w, h));
    for name in ["red", "green"] {
        let img = decode_png(&plane(&from_raw, name).png);
        assert_eq!((img.width, img.height), (w, h), "{name}");
        assert_eq!(
            plane(&from_raw, name).png,
            plane(&from_png, name).png,
            "{name}"
        );
    }
}

/// With the `lens` a `convert` names, a plane describes that conversion's
/// corrected frame: the identity model hands back the corrected picture,
/// sample for sample what `convert` writes (both rounded once, at 16 bits).
#[test]
fn the_planes_describe_the_lens_corrected_frame() {
    let (w, h) = (120u32, 80u32);
    let f = |x: u32, y: u32| {
        let (x, y) = (x as f64, y as f64);
        [
            0.5 + 0.35 * (x / 7.0).sin() * (y / 11.0).cos(),
            y / 80.0,
            0.3,
        ]
    };
    let png = png_of(w, h, Depth::Sixteen, f);
    let lens = LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: 0.08 },
            geometry: LensGeometry {
                centre: Point { x: 0.5, y: 0.5 },
                unit: RadiusUnit::HalfShorterSide,
            },
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Bilinear),
        flat_field: None,
    };
    let frame = lens_frame(lens.clone(), w, h, 2, None).unwrap().frame;
    assert!(frame.width < w && frame.height < h);

    let mut seg = identity();
    seg.size = SegmentSize::Fixed {
        width: frame.width,
        height: frame.height,
    };
    let mut r = request(png.clone(), seg, NEAREST);
    r.lens = Some(lens.clone());
    let report = segment(r).unwrap();
    assert_eq!(
        (report.frame_width, report.frame_height),
        (frame.width, frame.height)
    );
    let (pw, ph, red) = values(&plane(&report, "red").png);
    assert_eq!((pw, ph), (frame.width, frame.height));

    let converted = written_bytes(
        convert(ConvertRequest {
            source: Source::Bytes(png),
            sink: Sink::Bytes,
            input: InputFormat::Png,
            resize: Resize::None,
            resampler: Resampler::Lanczos3,
            pixel: PixelSpec::keep(),
            encode: Encode::Png {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
            metadata: MetadataPolicy::strip_all(),
            // `png_of` writes untagged PNGs; state their codes as sRGB, as
            // `segment`'s source chain does for the same bytes.
            colour: ColourPolicy::Assign {
                to: ColourSpaceRef::Srgb,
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
            lens: Some(lens),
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
    let img = decode_png(&converted);
    assert_eq!((img.width, img.height), (frame.width, frame.height));
    let worst = img
        .data
        .as_chunks::<6>()
        .0
        .iter()
        .zip(&red)
        .map(|(px, &plane)| {
            let v = u16::from_ne_bytes([px[0], px[1]]) as f64 / 65535.0;
            (v - plane).abs()
        })
        .fold(0f64, f64::max);
    assert!(worst <= 2.0 / 65535.0, "worst {} codes", worst * 65535.0);
}

#[test]
fn the_planes_are_bit_identical_at_any_thread_count() {
    let (png, _) = disc();
    let run = |threads| {
        let seg = ClassSegmenter {
            scale: InputScale::ImageMax,
            resampler: Resampler::Lanczos3,
            fit: SegmentFit::Letterbox {
                fill: rgb(0.5, 0.5, 0.5),
                anchor: LetterboxAnchor::Centre,
            },
            ..disc_segmenter()
        };
        let mut r = request(
            png.clone(),
            seg,
            PlaneUpsample::Guided {
                radius: 0.1,
                epsilon: 1e-3,
            },
        );
        r.threads = threads;
        let report = segment(r).unwrap();
        (
            report.planes[0].png.clone(),
            report.planes[0].coverage,
            report.input_clipped,
        )
    };
    assert_eq!(run(1), run(7));
}

/// `bounds_at` gives the rectangle a host would find scanning the written
/// plane: every sample at or above the threshold, nothing else.
#[test]
fn a_planes_bounds_hold_what_reaches_the_threshold() {
    let (w, h) = (60u32, 40u32);
    let inside = |x: u32, y: u32| (10..30).contains(&x) && (5..20).contains(&y);
    let png = png_of(w, h, Depth::Sixteen, |x, y| {
        [if inside(x, y) { 0.8 } else { 0.1 }, 0.3, 0.0]
    });
    let mut seg = identity();
    seg.size = SegmentSize::Fixed {
        width: w,
        height: h,
    };
    let at = |t: Option<f32>| {
        let mut r = request(png.clone(), seg.clone(), NEAREST);
        r.bounds_at = t;
        segment(r).unwrap()
    };
    let report = at(Some(0.8));
    assert_eq!(
        plane(&report, "red").bounds,
        Some(MaskBounds {
            x: 10,
            y: 5,
            width: 20,
            height: 15
        })
    );
    // Green is 0.3 everywhere: the whole frame at 0.3, nothing above it.
    assert_eq!(plane(&report, "green").bounds, None, "nothing reaches 0.8");
    assert_eq!(
        plane(&at(Some(0.3)), "green").bounds,
        Some(MaskBounds {
            x: 0,
            y: 0,
            width: w,
            height: h
        })
    );
    assert_eq!(plane(&at(None), "red").bounds, None);
    for t in [0.0, -0.5, 1.5, f32::NAN] {
        let mut r = request(png.clone(), seg.clone(), NEAREST);
        r.bounds_at = Some(t);
        assert_eq!(refusal(r), "bounds_at", "{t}");
    }
}

/// The decoded samples of every plane, pinned by digest: a change to how a
/// frame is shown to a model or how its answer reaches the frame moves them.
/// The digests were taken before the frame and plane code moved into
/// `ai::frame` (Pass 4); samples, not PNG bytes, so a `png` upgrade does not
/// move them.
#[test]
fn the_plane_values_are_what_they_were() {
    let digest = |report: &SegmentReport| -> String {
        report
            .planes
            .iter()
            .map(|p| {
                let img = decode_png(&p.png);
                format!("{}:{:x}", p.name, md5::compute(&img.data))
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut got = Vec::new();

    // A letterboxed, Lanczos-resized, ImageMax-scaled, guided disc.
    let (png, _) = disc();
    let seg = ClassSegmenter {
        scale: InputScale::ImageMax,
        resampler: Resampler::Lanczos3,
        fit: SegmentFit::Letterbox {
            fill: rgb(0.5, 0.5, 0.5),
            anchor: LetterboxAnchor::Centre,
        },
        ..disc_segmenter()
    };
    let mut r = request(
        png,
        seg,
        PlaneUpsample::Guided {
            radius: 0.1,
            epsilon: 1e-3,
        },
    );
    r.threads = 7;
    got.push(digest(&segment(r).unwrap()));

    // A half-size answer, stretched, bilinear both ways.
    let (w, h) = (200u32, 90u32);
    let png = png_of(w, h, Depth::Sixteen, |x, y| {
        [x as f64 / (w - 1) as f64, y as f64 / (h - 1) as f64, 0.5]
    });
    let mut seg = identity();
    seg.model = model(synthetic("pool2_nchw_f32"));
    seg.resampler = Resampler::Bilinear;
    got.push(digest(&segment(request(png, seg, BILINEAR)).unwrap()));

    // Half precision, interleaved, on a finer grid, turned a quarter.
    let png = png_of(40, 30, Depth::Eight, |x, y| {
        [(x * 6) as f64 / 255.0, (y * 8) as f64 / 255.0, 0.25]
    });
    let seg = ClassSegmenter {
        model: model(synthetic("nearest2_nhwc_f16")),
        input: TensorSpec {
            layout: TensorLayout::Nhwc,
            element: TensorElement::F16,
            ..TensorSpec::nchw_rgb_unit("image")
        },
        size: SegmentSize::Fixed {
            width: 30,
            height: 40,
        },
        outputs: vec![PlaneSource {
            layout: TensorLayout::Nhwc,
            ..planes("upscaled", Activation::Sigmoid, &[(0, "red"), (2, "blue")])
        }],
        ..identity()
    };
    let mut r = request(png, seg, NEAREST);
    r.orientation = Orientation::Rotate90;
    got.push(digest(&segment(r).unwrap()));

    // Through a lens, into the source's own encoding.
    let png = png_of(120, 80, Depth::Sixteen, |x, y| {
        let (x, y) = (x as f64, y as f64);
        [
            0.5 + 0.35 * (x / 7.0).sin() * (y / 11.0).cos(),
            y / 80.0,
            0.3,
        ]
    });
    let mut seg = identity();
    seg.resampler = Resampler::CatmullRom;
    let mut r = request(png, seg, BILINEAR);
    r.lens = Some(LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: 0.08 },
            geometry: LensGeometry {
                centre: Point { x: 0.5, y: 0.5 },
                unit: RadiusUnit::HalfShorterSide,
            },
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Bilinear),
        flat_field: None,
    });
    got.push(digest(&segment(r).unwrap()));

    let want = [
        // Re-pinned: the guided coefficients' box sums are exact
        // fixed-point now (`detail::box_mean`, Pass 4dbb336) and the frame
        // reaches the model through the linear ingest, so the guided disc
        // moves by sub-code amounts the MD5 sees. The other three digests
        // are unchanged, and the guided semantics are pinned separately:
        // `guided_upsampling_puts_a_coarse_edge_on_the_frames_edge`, the
        // preview ratios (0.65/0.52) in
        // `a_preview_plane_is_the_frames_plane_at_the_preview_size`, and
        // bit-identity at 1 and 7 threads.
        "disc:af14fbd5f1cc3729837205c35df5b133",
        "red:e4e1a4d3c17ff18c510d40824f25c8e3 green:8056fbe6583f9065b0df58dad6f2c377",
        "red:462aa4a66310aef9fcb378c892f3a09c blue:80d0343132ee8944ab7f6e58658b8640",
        // Pass 78: the lens works in linear PixlRGB, whose moves round
        // otherwise than Rec.2020's did.
        "red:9617df8772b56b7699d32b1c0c1682d0 green:989dd1bc55bdadb88f4fab07bb6e3ae7",
    ];
    assert_eq!(got, want);
}

#[test]
fn every_refusal_names_its_field() {
    let png = png_of(40, 30, Depth::Eight, |_, _| [0.5; 3]);
    let base = || request(png.clone(), identity(), NEAREST);

    // Before anything is read.
    let mut r = base();
    r.threads = 0;
    assert_eq!(refusal(r), "threads");
    let mut r = base();
    r.raw = Some(RawMode::EmbeddedPreview);
    assert_eq!(refusal(r), "raw");
    // The model is shown display-referred pixels: a gain map's base only.
    let mut r = base();
    r.gain_map = Some(GainMapMode::Apply {
        headroom_stops: 2.0,
        signal: ColourSpaceRef::Rec2100Pq,
    });
    assert_eq!(refusal(r), "gain_map");
    // Required exactly when the file has one.
    let mut r = base();
    r.gain_map = Some(GainMapMode::Base);
    assert_eq!(refusal(r), "gain_map");
    let mut r = base();
    r.source = Source::Path(fixture("ultrahdr_test.jpg"));
    r.input = InputFormat::Jpeg;
    assert_eq!(refusal(r), "gain_map");
    let with = |f: &dyn Fn(&mut ClassSegmenter)| {
        let mut seg = identity();
        f(&mut seg);
        request(png.clone(), seg, NEAREST)
    };
    assert_eq!(refusal(with(&|s| s.outputs.clear())), "segmenter.outputs");
    assert_eq!(
        refusal(with(&|s| s.outputs.push(planes(
            "output",
            Activation::None,
            &[(2, "red")]
        )))),
        "segmenter.outputs[1].planes[0].name"
    );
    assert_eq!(
        refusal(with(&|s| s.outputs[0].planes[1].indices = vec![0])),
        "segmenter.outputs[0].planes[1].indices"
    );
    // A plane of classes: at least one, each once, summed only as shares.
    assert_eq!(
        refusal(with(&|s| s.outputs[0].planes[0].indices.clear())),
        "segmenter.outputs[0].planes[0].indices"
    );
    assert_eq!(
        refusal(with(&|s| s.outputs[0].planes[0].indices = vec![1, 1])),
        "segmenter.outputs[0].planes[0].indices"
    );
    assert_eq!(
        refusal(with(&|s| {
            s.outputs[0].activation = Activation::Sigmoid;
            s.outputs[0].planes[0].indices = vec![0, 1];
        })),
        "segmenter.outputs[0].planes[0].indices"
    );
    // A softmax shares a pixel among classes: its planes are coverage.
    assert_eq!(
        refusal(with(&|s| {
            s.outputs[0].activation = Activation::Softmax;
            s.outputs[0].quantity = PlaneQuantity::Disparity;
        })),
        "segmenter.outputs[0].activation"
    );
    assert_eq!(
        refusal(with(&|s| s.resampler = Resampler::Ai)),
        "segmenter.resampler"
    );
    assert_eq!(
        refusal(with(&|s| s.size = SegmentSize::Fixed {
            width: 4,
            height: 64
        })),
        "segmenter.size.width"
    );
    assert_eq!(
        refusal(with(&|s| s.size = SegmentSize::LongestSide {
            longest: 64,
            multiple: 0
        })),
        "segmenter.size.multiple"
    );
    assert_eq!(
        refusal(with(&|s| onnx_mut(&mut s.model).model_path.clear())),
        "segmenter.model.model_path"
    );
    let mut r = base();
    r.upsample = PlaneUpsample::Resample {
        kernel: Resampler::Ai,
    };
    assert_eq!(refusal(r), "upsample.kernel");
    let mut r = base();
    r.upsample = PlaneUpsample::Guided {
        radius: 0.0,
        epsilon: 1e-3,
    };
    assert_eq!(refusal(r), "upsample.radius");

    // Against the graph.
    assert_eq!(
        refusal(with(&|s| s.input.name = "pixels".into())),
        "segmenter.input.name"
    );
    assert_eq!(
        refusal(with(&|s| s.input.layout = TensorLayout::Nhwc)),
        "segmenter.input.layout"
    );
    assert_eq!(
        refusal(with(&|s| s.input.element = TensorElement::F16)),
        "segmenter.input.element"
    );
    assert_eq!(
        refusal(with(&|s| s.outputs[0].tensor = "mask".into())),
        "segmenter.outputs[0].tensor"
    );
    assert_eq!(
        refusal(with(&|s| s.outputs[0].planes[0].indices = vec![5])),
        "segmenter.outputs[0].planes[0].indices"
    );
    assert_eq!(
        refusal(with(&|s| {
            s.model = model(synthetic("nearest2_fixed64"));
            s.size = SegmentSize::Fixed {
                width: 32,
                height: 32,
            };
        })),
        "segmenter.size"
    );
}

#[test]
fn a_guide_too_small_for_the_grid_and_an_hdr_source_are_refused() {
    let png = png_of(40, 30, Depth::Eight, |_, _| [0.5; 3]);
    let mut seg = identity();
    seg.size = SegmentSize::Fixed {
        width: 64,
        height: 8,
    };
    let r = request(
        png,
        seg,
        PlaneUpsample::Guided {
            radius: 0.05,
            epsilon: 1e-3,
        },
    );
    assert_eq!(refusal(r), "upsample.radius");

    let mut r = request(Vec::new(), identity(), NEAREST);
    r.source = Source::Path(fixture("pq_test.heic"));
    r.input = InputFormat::Heif;
    match segment(r) {
        Err(PixlError::Unsupported { operation, .. }) => {
            assert_eq!(operation, "segment of an hdr source")
        }
        other => panic!("{other:?}"),
    }
}

// ── Real models ──────────────────────────────────────────────────────────────

/// The photograph at 640×427 with a shaded orange ball pasted in, and the
/// ball's exact mask.
fn ball_on_the_road() -> (Vec<u8>, Vec<bool>, u32, u32) {
    let small = written_bytes(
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
            encode: Encode::Png {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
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
    let bg = decode_png(&small);
    let (w, h) = (bg.width, bg.height);
    let (cx, cy, r) = (400.0, 250.0, 110.0);
    let mut mask = vec![false; (w * h) as usize];
    let png = png_of(w, h, Depth::Eight, |x, y| {
        let at = ((y * w + x) * 3) as usize;
        let (dx, dy) = ((x as f64 + 0.5 - cx) / r, (y as f64 + 0.5 - cy) / r);
        let d2 = dx * dx + dy * dy;
        if d2 < 1.0 {
            // Lambert plus a highlight, light from the upper left.
            let nz = (1.0 - d2).sqrt();
            let lambert = (-0.45 * dx - 0.55 * dy + 0.70 * nz).max(0.0);
            let shade = 0.25 + 0.75 * lambert;
            let spec = lambert.powi(24) * 0.6;
            [
                (0.95 * shade + spec).min(1.0),
                (0.42 * shade + spec).min(1.0),
                (0.08 * shade + spec).min(1.0),
            ]
        } else {
            [
                bg.data[at] as f64 / 255.0,
                bg.data[at + 1] as f64 / 255.0,
                bg.data[at + 2] as f64 / 255.0,
            ]
        }
    });
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
            mask[(y * w + x) as usize] = dx * dx + dy * dy < r * r;
        }
    }
    (png, mask, w, h)
}

/// rembg's U²-Net session, stated: 320² stretched with Lanczos, divided by
/// the image's maximum, ImageNet mean and std, the first side output
/// min-max normalised.
fn u2net(file: &str) -> ClassSegmenter {
    ClassSegmenter {
        model: model(asset(file)),
        model_space: ModelSpace::Srgb,
        input: TensorSpec {
            mean: rgb(0.485, 0.456, 0.406),
            std: rgb(0.229, 0.224, 0.225),
            ..TensorSpec::nchw_rgb_unit("input.1")
        },
        scale: InputScale::ImageMax,
        size: SegmentSize::Fixed {
            width: 320,
            height: 320,
        },
        fit: SegmentFit::Stretch,
        resampler: Resampler::Lanczos3,
        outputs: vec![planes("1959", Activation::MinMax, &[(0, "subject")])],
    }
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

#[test]
fn u2net_finds_the_ball_and_the_guide_puts_its_edge_on_the_frame() {
    let (png, truth, w, h) = ball_on_the_road();
    // U²-Net itself was retired: U²-Netp scored
    // 0.995 to its 0.997 at half the time and 1/38 the size.
    for file in ["u2netp.onnx"] {
        let mut ious = Vec::new();
        for upsample in [
            BILINEAR,
            PlaneUpsample::Guided {
                radius: 0.02,
                epsilon: 1e-3,
            },
        ] {
            let report = segment(request(png.clone(), u2net(file), upsample)).unwrap();
            let p = &report.planes[0];
            let (pw, ph, v) = values(&p.png);
            assert_eq!((pw, ph), (w, h));
            let score = iou(&v, &truth);
            eprintln!(
                "{file} {upsample:?}: IoU {score:.4}, coverage {:.4} (truth {:.4}), raw {:.4}–{:.4}, divisor {:?}, model {} ms",
                p.coverage,
                truth.iter().filter(|&&t| t).count() as f64 / truth.len() as f64,
                p.raw_min,
                p.raw_max,
                report.input_divisor,
                report.model_ms
            );
            ious.push(score);
        }
        assert!(ious[0] > 0.9, "{file} resampled: IoU {}", ious[0]);
        assert!(ious[1] > 0.9, "{file} guided: IoU {}", ious[1]);
    }
}

// ── Planes at a preview's size (`plane_longest`) ─────────────────────────────

const GUIDED: PlaneUpsample = PlaneUpsample::Guided {
    radius: 0.1,
    epsilon: 1e-3,
};

#[test]
fn a_plane_at_the_frames_longer_side_is_the_full_size_plane_byte_for_byte() {
    let (png, _) = disc(); // 400 × 300
    for upsample in [
        BILINEAR,
        GUIDED,
        PlaneUpsample::Resample {
            kernel: Resampler::Lanczos3,
        },
    ] {
        let run = |longest| {
            let mut r = request(png.clone(), disc_segmenter(), upsample);
            r.plane_longest = longest;
            r.bounds_at = Some(0.5);
            segment(r).unwrap()
        };
        let (full, same) = (run(None), run(Some(400)));
        assert_eq!((full.plane_width, full.plane_height), (400, 300));
        assert_eq!((same.plane_width, same.plane_height), (400, 300));
        assert_eq!(full.planes, same.planes, "{upsample:?}");
    }
}

/// The disc's coverage of each pixel of a `w × h` plane over the 400 × 300
/// frame, from the frame pixels' own truth (`disc`'s) averaged over the
/// block each plane pixel stands for.
fn disc_at(w: u32, h: u32) -> Vec<f64> {
    let (_, truth) = disc();
    let (sx, sy) = (400 / w, 300 / h);
    let mut out = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0;
            for fy in y * sy..(y + 1) * sy {
                for fx in x * sx..(x + 1) * sx {
                    sum += truth(fx, fy);
                }
            }
            out.push(sum / (sx * sy) as f64);
        }
    }
    out
}

#[test]
fn a_preview_plane_is_the_frames_plane_at_the_preview_size() {
    let (png, truth) = disc(); // a disc of radius 100 at (200, 150) on 400 × 300
    let at = |upsample, longest, threads| {
        let mut r = request(png.clone(), disc_segmenter(), upsample);
        r.plane_longest = longest;
        r.bounds_at = Some(0.5);
        r.threads = threads;
        segment(r).unwrap()
    };
    let mut errs = Vec::new();
    for upsample in [BILINEAR, GUIDED] {
        let full = at(upsample, None, 4);
        let (fw, fh, fv) = values(&plane(&full, "disc").png);
        let (full_err, _) = errors(&fv, fw, fh, 0, &truth);
        let preview = at(upsample, Some(100), 4);
        assert_eq!((preview.frame_width, preview.frame_height), (400, 300));
        assert_eq!((preview.plane_width, preview.plane_height), (100, 75));
        let p = plane(&preview, "disc");
        let (w, h, v) = values(&p.png);
        assert_eq!((w, h), (100, 75));
        let want = disc_at(w, h);
        let err = v.iter().zip(&want).map(|(a, b)| (a - b).abs()).sum::<f64>() / v.len() as f64;
        eprintln!(
            "{upsample:?}: preview 100×75 error {err:.4} against the disc's block coverage; full size {full_err:.4}; bounds {:?} (full {:?})",
            p.bounds,
            plane(&full, "disc").bounds
        );
        // The preview is the full plane seen at a quarter of the size: no
        // worse against the truth there than the full plane is at its own.
        assert!(err < full_err * 1.25 + 0.002, "{err} vs {full_err}");
        // Bounds stay in frame pixels, within one preview pixel (4 frame
        // pixels) of the full plane's.
        let (b, f) = (p.bounds.unwrap(), plane(&full, "disc").bounds.unwrap());
        for (got, full) in [
            (b.x, f.x),
            (b.y, f.y),
            (b.x + b.width, f.x + f.width),
            (b.y + b.height, f.y + f.height),
        ] {
            assert!(got.abs_diff(full) <= 4, "{b:?} vs {f:?}");
        }
        errs.push(err);
        // The same at any thread count.
        assert_eq!(
            at(upsample, Some(100), 1).planes,
            at(upsample, Some(100), 7).planes
        );
    }
    // Guided follows the frame's luminance at the preview's size too. The
    // block coverage it is measured against is soft already: 0.65 of the
    // bilinear error here, where the full size gives 0.52.
    assert!(
        errs[1] < errs[0] * 0.75,
        "guided {} vs bilinear {}",
        errs[1],
        errs[0]
    );

    // An odd size keeps the aspect (300 × 101 / 400 = 75.75) and a portrait
    // frame turns it; either plane is a mask raster of its frame as it
    // stands.
    let odd = at(BILINEAR, Some(101), 4);
    assert_eq!((odd.plane_width, odd.plane_height), (101, 76));
    let mut r = request(png.clone(), disc_segmenter(), BILINEAR);
    r.orientation = Orientation::Rotate90;
    r.plane_longest = Some(101);
    let turned = segment(r).unwrap();
    assert_eq!((turned.frame_width, turned.frame_height), (300, 400));
    assert_eq!((turned.plane_width, turned.plane_height), (76, 101));
    let masked = |mask: Vec<u8>| {
        convert(ConvertRequest {
            source: Source::Bytes(png.clone()),
            sink: Sink::Bytes,
            input: InputFormat::Png,
            resize: Resize::None,
            resampler: Resampler::Lanczos3,
            pixel: PixelSpec::keep(),
            encode: Encode::Png {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
            metadata: MetadataPolicy::strip_all(),
            // `png_of` writes untagged PNGs; state their codes as sRGB, as
            // `segment`'s source chain does for the same bytes.
            colour: ColourPolicy::Assign {
                to: ColourSpaceRef::Srgb,
            },
            raw: None,
            upscaler: None,
            grade: Some(Grade {
                layers: vec![GradeLayer {
                    name: "masked".into(),
                    enabled: true,
                    opacity: 1.0,
                    mask: Some(Mask {
                        components: vec![MaskComponent {
                            shape: MaskShape::Raster(RasterMask {
                                source: RasterRef::PngBytes(mask),
                                resampler: Resampler::Bilinear,
                            }),
                            mode: MaskMode::Add,
                            opacity: 1.0,
                            invert: false,
                            feather: Feather::NONE,
                            refine: None,
                            smooth: 0.0,
                            contrast: 0.0,
                            shift: 0.0,
                        }],
                        edge: None,
                        invert: false,
                        space: None,
                    }),
                    blend: Blend::NORMAL,
                    stages: vec![GradeStage {
                        space: GradeSpace::LinearWorking,
                        ops: vec![GradeOp::Primary(Primary {
                            exposure: 1.0,
                            ..Primary::IDENTITY
                        })],
                    }],
                }],
            }),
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
    };
    masked(plane(&odd, "disc").png.clone()).expect("a preview plane is a mask raster");
    let coverage = mask_coverage(&plane(&odd, "disc").png, 400, 300);
    let disc = std::f64::consts::PI * 100.0 * 100.0 / (400.0 * 300.0);
    eprintln!(
        "the 101 × 76 plane as the frame's mask: coverage {coverage:.4} (the disc {disc:.4})"
    );
    assert!((coverage - disc).abs() < 0.01, "{coverage} vs {disc}");
}

#[test]
fn a_plane_larger_than_the_frame_is_refused() {
    let (png, _) = disc();
    for longest in [0, 401, 10_000] {
        let mut r = request(png.clone(), disc_segmenter(), BILINEAR);
        r.plane_longest = Some(longest);
        assert_eq!(refusal(r), "plane_longest", "{longest}");
    }
}

// ── Cancelling ───────────────────────────────────────────────────────────────

#[test]
fn a_cancelled_segment_stops_before_reading_and_an_uncancelled_one_changes_nothing() {
    let (png, _) = disc();
    let token = CancelToken::new();
    let mut r = request(png.clone(), disc_segmenter(), GUIDED);
    r.cancel = Some(token.clone());
    let plain = segment(request(png, disc_segmenter(), GUIDED)).unwrap();
    assert_eq!(segment(r.clone()).unwrap().planes, plain.planes);
    token.cancel();
    assert_eq!(
        segment(r.clone()),
        Err(PixlError::Cancelled {
            stage: "decode".into()
        })
    );
    // Before a byte is read: a source that does not exist is not reached.
    r.source = Source::Path("/nonexistent/frame.png".into());
    assert_eq!(
        segment(r),
        Err(PixlError::Cancelled {
            stage: "decode".into()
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
fn a_cancel_stops_the_segmenter_mid_run() {
    let (png, _, _, _) = ball_on_the_road();
    let seg = u2net("u2netp.onnx");
    let mut r = request(png, seg.clone(), BILINEAR);
    r.sessions = vec![ModelSession::load(seg.model, None).unwrap()];
    // Twice uncancelled on the session: the second is how long it takes.
    segment(r.clone()).unwrap();
    let started = Instant::now();
    let whole = segment(r.clone()).unwrap();
    let total = started.elapsed();
    let run = Duration::from_millis(whole.model_ms);
    let after = stops_mid_run(total, run, |token| {
        let mut r = r.clone();
        r.cancel = Some(token);
        segment(r)
    });
    eprintln!(
        "U²-Netp: {} ms a call, the model {} ms; stopped {} ms after the cancel",
        total.as_millis(),
        run.as_millis(),
        after.as_millis()
    );
    // The session runs on after a stopped run, to the same planes.
    assert_eq!(segment(r).unwrap().planes, whole.planes);
}

// ── OBS-6: a region of the frame, shown alone ───────────────────────────────

fn region(x: u32, y: u32, width: u32, height: u32) -> Option<Region> {
    Some(Region {
        x,
        y,
        width,
        height,
        margin: 0,
    })
}

/// A 96 × 64 frame whose red channel names each pixel.
fn region_frame() -> (Vec<u8>, impl Fn(u32, u32) -> u32) {
    let r8 = |x: u32, y: u32| (x * 3 + y * 5) % 256;
    let png = png_of(96, 64, Depth::Eight, move |x, y| {
        [r8(x, y) as f64 / 255.0, (y * 4 % 256) as f64 / 255.0, 0.25]
    });
    (png, r8)
}

#[test]
fn a_region_is_shown_alone_and_its_planes_are_zero_outside_it() {
    let (png, r8) = region_frame();
    // The region at its own size on the grid: the identity's answer is the
    // region's own pixels, put back where they came from.
    let mut seg = identity();
    seg.size = SegmentSize::Fixed {
        width: 32,
        height: 24,
    };
    let report = segment(SegmentRequest {
        region: region(40, 20, 32, 24),
        ..request(png, seg, NEAREST)
    })
    .unwrap();
    assert_eq!((report.frame_width, report.frame_height), (96, 64));
    assert_eq!((report.plane_width, report.plane_height), (96, 64));
    let rect = MaskBounds {
        x: 40,
        y: 20,
        width: 32,
        height: 24,
    };
    assert_eq!(report.shown, rect);
    assert_eq!(report.shown_in_plane, rect);
    let (w, h, v) = values(&plane(&report, "red").png);
    assert_eq!((w, h), (96, 64));
    for y in 0..h {
        for x in 0..w {
            let inside = (40..72).contains(&x) && (20..44).contains(&y);
            let want = if inside { r8(x, y) as f64 / 255.0 } else { 0.0 };
            let got = v[(y * w + x) as usize];
            assert!((got - want).abs() < 1e-4, "({x}, {y}): {got} vs {want}");
        }
    }
}

#[test]
fn a_region_that_is_the_whole_frame_is_no_region_bit_for_bit() {
    let (png, _) = region_frame();
    let guided = PlaneUpsample::Guided {
        radius: 0.1,
        epsilon: 1e-4,
    };
    for (upsample, plane_longest, refine) in [
        (NEAREST, None, None),
        (BILINEAR, Some(48), None),
        (guided, None, None),
        (guided, Some(40), None),
        (
            BILINEAR,
            None,
            Some(Refine::EdgeSnap(EdgeSnap { distance: 0.03 })),
        ),
    ] {
        let run = |region| {
            segment(SegmentRequest {
                region,
                plane_longest,
                refine,
                ..request(png.clone(), disc_segmenter(), upsample)
            })
            .unwrap()
        };
        let (none, whole) = (run(None), run(region(0, 0, 96, 64)));
        assert_eq!(
            plane(&none, "disc").png,
            plane(&whole, "disc").png,
            "{upsample:?} at {plane_longest:?}"
        );
        assert_eq!(none.shown, whole.shown);
        assert_eq!(
            none.shown_in_plane,
            MaskBounds {
                x: 0,
                y: 0,
                width: none.plane_width,
                height: none.plane_height
            }
        );
    }
}

#[test]
fn a_regions_planes_are_the_same_at_any_thread_count() {
    let (png, _) = region_frame();
    for (upsample, plane_longest, refine) in [
        (BILINEAR, None, None),
        (
            PlaneUpsample::Guided {
                radius: 0.1,
                epsilon: 1e-4,
            },
            Some(50),
            None,
        ),
        (
            BILINEAR,
            Some(70),
            Some(Refine::EdgeSnap(EdgeSnap { distance: 0.03 })),
        ),
    ] {
        let run = |threads| {
            segment(SegmentRequest {
                region: region(13, 7, 41, 37),
                threads,
                plane_longest,
                refine,
                bounds_at: Some(0.5),
                ..request(png.clone(), disc_segmenter(), upsample)
            })
            .unwrap()
        };
        let (one, eight) = (run(1), run(8));
        assert_eq!(
            one.planes, eight.planes,
            "{upsample:?} at {plane_longest:?}"
        );
    }
}

#[test]
fn on_a_smaller_plane_a_region_covers_the_pixels_whose_centres_lie_inside_it() {
    let (png, _) = region_frame();
    let report = segment(SegmentRequest {
        region: region(13, 7, 41, 37),
        plane_longest: Some(48),
        ..request(png, disc_segmenter(), BILINEAR)
    })
    .unwrap();
    assert_eq!((report.plane_width, report.plane_height), (48, 32));
    // Plane column i's centre is at frame column (i + ½) · 2: inside
    // 13..54 for i = 6..=26, rows likewise 7..44 for j = 3..=21.
    let inner = report.shown_in_plane;
    assert_eq!(
        inner,
        MaskBounds {
            x: 6,
            y: 3,
            width: 21,
            height: 19
        }
    );
    let (w, h, v) = values(&plane(&report, "disc").png);
    for y in 0..h {
        for x in 0..w {
            let inside = (inner.x..inner.x + inner.width).contains(&x)
                && (inner.y..inner.y + inner.height).contains(&y);
            if !inside {
                assert_eq!(v[(y * w + x) as usize], 0.0, "({x}, {y})");
            }
        }
    }
    // Bounds stay in frame pixels, inside the region.
    let b = segment(SegmentRequest {
        region: region(13, 7, 41, 37),
        bounds_at: Some(1e-6),
        ..request(region_frame().0, disc_segmenter(), BILINEAR)
    })
    .unwrap();
    let bounds = plane(&b, "disc").bounds.expect("something is covered");
    assert!(
        bounds.x >= 13 && bounds.x + bounds.width <= 54,
        "{bounds:?}"
    );
    assert!(
        bounds.y >= 7 && bounds.y + bounds.height <= 44,
        "{bounds:?}"
    );
}

/// The disc frame's pixels from `(ox, oy)` on, `w × h` of them: the frame
/// cut before it is encoded, the way a host would crop it itself.
fn disc_cut(ox: u32, oy: u32, w: u32, h: u32) -> Vec<u8> {
    png_of(w, h, Depth::Eight, move |x, y| {
        let (dx, dy) = ((x + ox) as f64 + 0.5 - 200.0, (y + oy) as f64 + 0.5 - 150.0);
        if (dx * dx + dy * dy).sqrt() < 100.0 {
            [230.0 / 255.0, 120.0 / 255.0, 40.0 / 255.0]
        } else {
            [40.0 / 255.0, 90.0 / 255.0, 40.0 / 255.0]
        }
    })
}

/// A region is the frame cut, then segmented: the region's plane pixels
/// are, sample for sample, the planes of the same rectangle cropped
/// beforehand and segmented whole. This holds the region's own guide (its
/// luminance, not the frame's) and the region's own refine picture, at the
/// frame's size and on a smaller plane (where the guide's luminance and the
/// refine's colour are brought to the plane's size from the region alone).
/// A guide or refine read from the whole frame, or cut in the wrong place,
/// gives other samples near the disc's edge.
#[test]
fn a_regions_guide_and_refine_are_the_regions_own() {
    let (frame, _) = disc();
    assert_eq!(
        frame,
        disc_cut(0, 0, 400, 300),
        "the cut helper is the frame"
    );
    // Over the disc's lower-right edge, so the region's luminance is not the
    // frame's: a guide over the whole frame would see the other edges.
    let (rx, ry, rw, rh) = (150u32, 100u32, 200u32, 150u32);
    let cut = disc_cut(rx, ry, rw, rh);
    let guided = PlaneUpsample::Guided {
        radius: 0.1,
        epsilon: 1e-4,
    };
    let refines = [
        None,
        Some(Refine::EdgeSnap(EdgeSnap { distance: 0.03 })),
        Some(Refine::Guided(GuidedRefine {
            radius: 0.02,
            epsilon: 1e-3,
            guide: RefineGuide::Colour,
        })),
    ];
    // The frame at its size, and at half (400 × 300 → 200 × 150, the
    // region's plane pixels 100 × 75, the crop's plane the same).
    for (frame_longest, cut_longest) in [(None, None), (Some(200), Some(100))] {
        for upsample in [guided, BILINEAR] {
            for refine in refines {
                if matches!(upsample, PlaneUpsample::Resample { .. }) && refine.is_none() {
                    continue;
                }
                let regioned = segment(SegmentRequest {
                    region: region(rx, ry, rw, rh),
                    plane_longest: frame_longest,
                    refine,
                    ..request(frame.clone(), disc_segmenter(), upsample)
                })
                .unwrap();
                let cropped = segment(SegmentRequest {
                    plane_longest: cut_longest,
                    refine,
                    ..request(cut.clone(), disc_segmenter(), upsample)
                })
                .unwrap();
                let inner = regioned.shown_in_plane;
                assert_eq!(
                    (inner.width, inner.height),
                    (cropped.plane_width, cropped.plane_height),
                    "{frame_longest:?}"
                );
                let (w, _, v) = values(&plane(&regioned, "disc").png);
                let (cw, ch, c) = values(&plane(&cropped, "disc").png);
                // The region reaches the grid through the frame's kernel,
                // as FaceRequest::region does, which reads past the region's
                // edge where the crop has none, and the guided upsample
                // spreads that across its two box radii: so the two are
                // compared more than 40 frame pixels in from the region's
                // edges (the grid's bilinear support and twice the guided
                // radius, 2.4 of its cells of 6.25 frame pixels), where the
                // disc's edge still crosses. A guide or refine from the
                // wrong pixels moves samples there.
                let band = 40 * cw / rw;
                let mut soft = 0usize;
                for y in band..ch - band {
                    for x in band..cw - band {
                        let got = v[((y + inner.y) * w + x + inner.x) as usize];
                        let want = c[(y * cw + x) as usize];
                        assert!(
                            (got - want).abs() <= 1.0 / 65535.0 + 1e-9,
                            "({x}, {y}) {upsample:?} {refine:?} at {frame_longest:?}: {got} vs {want}"
                        );
                        soft += usize::from(want > 0.0 && want < 1.0);
                    }
                }
                // The comparison sees an edge, not a flat plane.
                if refine.is_none() || matches!(refine, Some(Refine::Guided(_))) {
                    assert!(soft > 0, "{upsample:?} {refine:?}: no edge in the region");
                }
            }
        }
    }
}

#[test]
fn a_region_is_refused_by_its_field() {
    let (png, _) = region_frame();
    let with = |region: Option<Region>, plane_longest: Option<u32>| SegmentRequest {
        region,
        plane_longest,
        ..request(png.clone(), disc_segmenter(), BILINEAR)
    };
    let mut margin = region(0, 0, 10, 10);
    if let Some(r) = margin.as_mut() {
        r.margin = 4;
    }
    assert_eq!(refusal(with(margin, None)), "region.margin");
    assert_eq!(refusal(with(region(0, 0, 0, 10), None)), "region");
    assert_eq!(refusal(with(region(90, 0, 7, 10), None)), "region");
    assert_eq!(refusal(with(region(0, 60, 10, 5), None)), "region");
    // A region narrower than a plane pixel holds no plane pixel's centre.
    assert_eq!(refusal(with(region(1, 1, 1, 1), Some(12))), "plane_longest");
}
