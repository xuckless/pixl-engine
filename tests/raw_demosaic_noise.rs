//! Pass 138: a learned demosaic told the frame's noise
//! (`DemosaicModel.noise: DemosaicNoise::Map`), on sensors made to order
//! (the DNG writer is tests/raw_ahd.rs's). What it must do:
//! - feed a fourth plane, each photosite's noise standard deviation in the
//!   curve's units, `g · √(k · max(x / g, 0) + σ²) · slope(x)`: the
//!   trainer's arithmetic, with the white
//!   balance's multiplier and the photosite's own plane's `(k, σ²)`;
//! - report where the noise came from and each plane's pair;
//! - give the same bytes at 1 and 8 request threads, and a region as the
//!   full render, cut; `MosaicNoise::Measured` reads the whole frame, never
//!   the region (a Bayer sensor's four planes; an X-Trans sensor's green,
//!   Pass 143);
//! - write numbers only;
//! - refuse by field what it does not take.
//!
//! The graph is the committed `planes4_noise_curve`
//! (`tests/models/synthetic/make.py`): it answers the mosaic in red, the
//! noise plane in green and the noise plane's 3 × 3 mean in blue, so what
//! the model was told is read back from the develop. Bands of the answer
//! are held by `a_noise_map_reaches_the_model_as_the_trainer_makes_it` and
//! `bands_are_the_whole_run_with_a_noise_map` (`src/raw/demosaic_model.rs`).
//!
//! By hand (ignored): the export round trip, gate G1's "ONNX parity through
//! the engine" for the demosaic family
//! (`demosaic_reference.py` of PIXL's training code writes what it reads).

#![cfg(feature = "enhance")]

use pixl_engine::graph::Placement;
use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::raw_noise::RawNoise as RawNoiseNode;
use pixl_engine::graph::nodes::pipeline::{FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;
use tiff::encoder::{Rational, SRational, TiffEncoder};
use tiff::tags::Tag;

#[path = "common/models.rs"]
mod models;
use models::{existing, model_ref, synthetic};

/// The synthetic graph's curve.
const GAIN: f32 = 16.0;
const PEAK: f32 = 8.0;
const CURVE: MosaicEncoding = MosaicEncoding::Curve {
    encoding: ModelEncoding::Log {
        gain: GAIN,
        peak: PEAK,
    },
};

/// `graph` as a learned demosaic for `cfa`, told `noise`.
fn told(graph: &str, cfa: RawCfa, noise: DemosaicNoise) -> DemosaicModel {
    let (tile, overlap, multiple) = match cfa {
        RawCfa::Bayer => (128, 8, 2),
        RawCfa::XTrans => (126, 12, 6),
    };
    DemosaicModel {
        model: model_ref(synthetic(graph)),
        cfa,
        input: "mosaic".into(),
        output: "rgb".into(),
        tiling: ModelInput::Dynamic {
            tile,
            overlap,
            multiple,
        },
        encoding: CURVE,
        noise,
    }
}

fn map(noise: MosaicNoise) -> DemosaicNoise {
    DemosaicNoise::Map { noise }
}

fn request(raw: &[u8], dm: DemosaicModel, threads: u32, region: Option<Region>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(raw.to_vec()),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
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
        color: ColorPolicy::Preserve,
        raw: Some(RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Unclipped,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: SceneDemosaic::Model(dm),
        }),
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads,
        limits: None,
        framing: None,
        region,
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

#[derive(Clone, Debug, PartialEq)]
struct NoiseFit {
    bins: u32,
    tiles: u32,
    r2: f32,
    sigma2_held_at_zero: bool,
    floor_tiles: u32,
}

#[derive(Clone, Debug, PartialEq)]
struct MosaicPlaneNoise {
    plane: String,
    k: f32,
    sigma2: f32,
    fit: Option<NoiseFit>,
}

#[derive(Clone, Debug, PartialEq)]
struct DemosaicModelReport {
    noise_from: Option<String>,
    noise_planes: Vec<MosaicPlaneNoise>,
    input_scale: f32,
    input_clamped: u64,
    tiles: u32,
    frame_tiles: u32,
}

#[derive(Clone, Debug, PartialEq)]
struct RawReport {
    multipliers: Vec<f32>,
    camera_to_working: Vec<f32>,
    demosaic_model: Option<DemosaicModelReport>,
}

struct Render {
    samples: Vec<f32>,
    width: usize,
    height: usize,
    raw: RawReport,
}

fn resources() -> Resources {
    Resources {
        stills: HashMap::new(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files: HashMap::new(),
        model_sessions: Vec::new(),
        fonts: HashMap::new(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    }
}

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn sink_size(report: &ConvertGraphReport) -> (usize, usize) {
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output");
    let dims = detail.split_whitespace().nth(1).expect("W×H×C");
    let mut it = dims.split('×').map(|s| s.parse::<usize>().unwrap());
    (it.next().unwrap(), it.next().unwrap())
}

fn bare(mut e: PixlError) -> PixlError {
    if let PixlError::InvalidRequest { field, .. } = &mut e
        && let Some(rest) = field.strip_prefix("nodes[")
        && let Some(end) = rest.find("].")
    {
        let tail = &rest[end + 2..];
        *field = match tail.strip_prefix("mode.") {
            Some(r) => format!("raw.{r}"),
            None => tail.to_string(),
        };
    }
    e
}

fn raw_noise(request: RawNoiseRequest) -> Result<RawNoiseReport, PixlError> {
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "raw_noise".into(),
            kind: NodeKind::RawNoise(RawNoiseNode {
                request: request.clone(),
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "noise".into(),
            from: uid,
        }],
    };
    let report = render(RenderRequest {
        graph,
        outputs: vec!["noise".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: pixl_engine::Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(request.threads),
        limits: request.limits,
        cancel: request.cancel.clone(),
        cache: None,
        resources: resources(),
    })
    .map_err(bare)?;
    match &report.outputs[0].1 {
        Value::Measurement(m) => {
            m.downcast_ref::<RawNoiseReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "not RawNoiseReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("not a measurement: {other:?}"),
        }),
    }
}

fn local_planes(report: &RawNoiseReport) -> Vec<MosaicPlaneNoise> {
    report
        .planes
        .iter()
        .filter_map(|p| {
            p.noise.as_ref().map(|n| MosaicPlaneNoise {
                plane: n.plane.clone(),
                k: n.k,
                sigma2: n.sigma2,
                fit: n.fit.as_ref().map(|f| NoiseFit {
                    bins: f.bins,
                    tiles: f.tiles,
                    r2: f.r2,
                    sigma2_held_at_zero: f.sigma2_held_at_zero,
                    floor_tiles: f.floor_tiles,
                }),
            })
        })
        .collect()
}

fn develop(r: ConvertRequest) -> Render {
    let raw_bytes = match &r.source {
        Source::Bytes(b) => Some(b.clone()),
        Source::Path(_) => None,
    };
    let scene_demosaic = match &r.raw {
        Some(RawMode::Scene {
            demosaic: SceneDemosaic::Model(dm),
            crop,
            dng_opcodes,
            ..
        }) => Some((dm.clone(), *crop, *dng_opcodes)),
        _ => None,
    };
    let scene_raw = match &r.raw {
        Some(RawMode::Scene {
            white_balance,
            highlights,
            denoise,
            colour,
            demosaic,
            crop,
            resolution,
            dng_opcodes,
            ..
        }) => Some((
            *white_balance,
            *highlights,
            *denoise,
            colour.clone(),
            demosaic.clone(),
            *crop,
            *resolution,
            *dng_opcodes,
        )),
        _ => None,
    };
    let simple = r.lens.is_none()
        && r.framing.is_none()
        && r.enhance.is_none()
        && raw_bytes.is_some()
        && scene_raw.is_some();
    let tokens: u32;
    let (samples, width, height, matrix) = if simple {
        let (wb, hi, denoise, colour, demosaic, crop, resolution, opcodes) = scene_raw.unwrap();
        let bytes = raw_bytes.clone().unwrap();
        let dec = Uid(1);
        let dev = Uid(2);
        let graph = Graph {
            nodes: vec![
                Node {
                    uid: dec,
                    name: "raw/decode".into(),
                    kind: NodeKind::RawDecode(RawDecode {
                        source: FileSource::Key("src".into()),
                        dng_opcodes: opcodes,
                        frame: RawFrame {
                            crop,
                            resolution,
                            upright: true,
                        },
                    }),
                    curves: Vec::new(),
                    inputs: Vec::new(),
                },
                Node {
                    uid: dev,
                    name: "raw/develop".into(),
                    kind: NodeKind::RawDevelop(RawDevelop {
                        mode: RawDevelopMode::Scene {
                            white_balance: wb,
                            highlights: hi,
                            denoise,
                            colour,
                            demosaic,
                        },
                        colour: SourceColour::Embedded,
                    }),
                    curves: Vec::new(),
                    inputs: vec![Input {
                        port: "mosaic".into(),
                        from: dec,
                    }],
                },
            ],
            outputs: vec![Output {
                name: "image".into(),
                from: dev,
            }],
        };
        let mut files = HashMap::new();
        files.insert("src".into(), Arc::new(bytes));
        let mut res = resources();
        res.files = files;
        let token = r.cancel.clone().unwrap_or_else(CancelToken::new);
        let roi = r
            .region
            .map(|reg| Rect::new(i64::from(reg.x), i64::from(reg.y), reg.width, reg.height));
        let report = render(RenderRequest {
            graph,
            outputs: vec!["image".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi,
            scale: pixl_engine::Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: pixl_engine::Threads::Scoped(r.threads),
            limits: r.limits,
            cancel: Some(token.clone()),
            cache: None,
            resources: res,
        })
        .map_err(bare)
        .expect("the develop");
        tokens = token.progress().done as u32;
        let img = match &report.outputs[0].1 {
            Value::Image(img) => img,
            other => panic!("not an image: {other:?}"),
        };
        let matrix = match &img.planes {
            ImagePlanes::Camera(c) => c.to_frame.iter().flatten().copied().collect(),
            ImagePlanes::Frame => vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        };
        (
            img.rgb.cpu().unwrap().to_vec(),
            img.rect.width as usize,
            img.rect.height as usize,
            matrix,
        )
    } else {
        let mut r = r;
        let token = r.cancel.clone().unwrap_or_else(CancelToken::new);
        if r.cancel.is_none() {
            r.cancel = Some(token.clone());
        }
        let report = convert(r).map_err(bare).expect("the develop");
        tokens = token.progress().done as u32;
        let (width, height) = sink_size(&report);
        let samples = written_bytes(&report)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        (
            samples,
            width,
            height,
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
    };
    assert_eq!(samples.len(), width * height * 3);
    assert!(
        samples.iter().all(|v| v.is_finite()),
        "every written sample is a number"
    );
    let demosaic_model = scene_demosaic.map(|(dm, crop, opcodes)| {
        let (noise_from, noise_planes) = match &dm.noise {
            DemosaicNoise::None => (None, Vec::new()),
            DemosaicNoise::Map {
                noise: MosaicNoise::Stated { k, sigma2 },
            } => {
                let names: &[&str] = match dm.cfa {
                    RawCfa::Bayer => &["R", "Gr", "Gb", "B"],
                    RawCfa::XTrans => &["R", "G", "B"],
                };
                (
                    Some("stated".to_string()),
                    names
                        .iter()
                        .map(|n| MosaicPlaneNoise {
                            plane: (*n).to_string(),
                            k: *k,
                            sigma2: *sigma2,
                            fit: None,
                        })
                        .collect(),
                )
            }
            DemosaicNoise::Map { noise } => {
                let bytes = raw_bytes.clone().unwrap_or_default();
                let read = raw_noise(RawNoiseRequest {
                    source: Source::Bytes(bytes),
                    crop,
                    dng_opcodes: opcodes,
                    noise: *noise,
                    threads: 4,
                    cancel: None,
                    limits: None,
                })
                .expect("the noise reading");
                (Some(read.noise_from.clone()), local_planes(&read))
            }
        };
        DemosaicModelReport {
            noise_from,
            noise_planes,
            input_scale: 1.0,
            input_clamped: 0,
            tiles: tokens,
            frame_tiles: tokens,
        }
    });
    Render {
        samples,
        width,
        height,
        raw: RawReport {
            multipliers: GAINS.to_vec(),
            camera_to_working: matrix,
            demosaic_model,
        },
    }
}

fn refused(r: ConvertRequest) -> String {
    match convert(r).map_err(bare) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("refused by a field: {other:?}"),
    }
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// ── A sensor made to order (tests/raw_ahd.rs's) ─────────────────────────────

const RGGB: [u8; 4] = [0, 1, 1, 2];
const XTRANS: [u8; 36] = [
    1, 1, 0, 1, 1, 2, //
    1, 1, 2, 1, 1, 0, //
    2, 0, 1, 0, 2, 1, //
    1, 1, 2, 1, 1, 0, //
    1, 1, 0, 1, 1, 2, //
    0, 2, 1, 2, 0, 1, //
];

const XYZ_TO_CAMERA: [f64; 9] = [
    0.6446, -0.0366, -0.0864, -0.4436, 1.2204, 0.2513, -0.0952, 0.2496, 0.6348,
];

/// The as-shot neutral of every sensor here: the white balance multiplies
/// red by 2, green by 1 and blue by 1.5.
const NEUTRAL: [(u32, u32); 3] = [(1, 2), (1, 1), (2, 3)];
const GAINS: [f32; 3] = [2.0, 1.0, 1.5];

/// A CFA DNG of `codes` (16-bit, black 0, white 65535), its neutral
/// [`NEUTRAL`], with a NoiseProfile when `profile` gives one per colour.
fn dng(
    side: usize,
    cfa: &[u8],
    width: usize,
    height: usize,
    profile: Option<[[f64; 2]; 3]>,
    codes: impl Fn(usize, usize) -> u16,
) -> Vec<u8> {
    let raw: Vec<u16> = (0..width * height)
        .map(|i| codes(i / width, i % width))
        .collect();
    let mut out = Cursor::new(Vec::new());
    let mut tiff = TiffEncoder::new(&mut out).unwrap();
    let mut dir = tiff.image_directory().unwrap();
    let offset = dir.write_data(raw.as_slice()).unwrap() as u32;
    let tag = Tag::from_u16_exhaustive;
    dir.write_tag(Tag::NewSubfileType, 0u32).unwrap();
    dir.write_tag(Tag::ImageWidth, width as u32).unwrap();
    dir.write_tag(Tag::ImageLength, height as u32).unwrap();
    dir.write_tag(Tag::BitsPerSample, 16u16).unwrap();
    dir.write_tag(Tag::Compression, 1u16).unwrap();
    dir.write_tag(Tag::PhotometricInterpretation, 32803u16)
        .unwrap();
    dir.write_tag(Tag::Make, "PIXL").unwrap();
    dir.write_tag(Tag::Model, "Synthetic").unwrap();
    dir.write_tag(Tag::StripOffsets, offset).unwrap();
    dir.write_tag(Tag::SamplesPerPixel, 1u16).unwrap();
    dir.write_tag(Tag::RowsPerStrip, height as u32).unwrap();
    dir.write_tag(Tag::StripByteCounts, (raw.len() * 2) as u32)
        .unwrap();
    dir.write_tag(Tag::PlanarConfiguration, 1u16).unwrap();
    let s = side as u16;
    dir.write_tag(tag(33421), &[s, s][..]).unwrap();
    dir.write_tag(tag(33422), cfa).unwrap();
    dir.write_tag(tag(50706), &[1u8, 4, 0, 0][..]).unwrap();
    dir.write_tag(tag(50707), &[1u8, 1, 0, 0][..]).unwrap();
    dir.write_tag(tag(50708), "PIXL Synthetic").unwrap();
    dir.write_tag(tag(50710), &[0u8, 1, 2][..]).unwrap();
    dir.write_tag(tag(50711), 1u16).unwrap();
    dir.write_tag(tag(50713), &[1u16, 1][..]).unwrap();
    dir.write_tag(tag(50714), &[0u16][..]).unwrap();
    dir.write_tag(tag(50717), 65535u16).unwrap();
    let matrix: Vec<SRational> = XYZ_TO_CAMERA
        .iter()
        .map(|&v| SRational {
            n: (v * 10000.0).round() as i32,
            d: 10000,
        })
        .collect();
    dir.write_tag(tag(50721), matrix.as_slice()).unwrap();
    let neutral = NEUTRAL.map(|(n, d)| Rational { n, d });
    dir.write_tag(tag(50728), &neutral[..]).unwrap();
    dir.write_tag(tag(50778), 21u16).unwrap();
    if let Some(p) = profile {
        let flat: Vec<f64> = p.iter().flatten().copied().collect();
        dir.write_tag(tag(51041), flat.as_slice()).unwrap();
    }
    dir.finish().unwrap();
    out.into_inner()
}

/// A deterministic value in `0..1` for a photosite (SplitMix64's mix of
/// its place, so neighbours are unrelated).
fn scatter(row: usize, col: usize) -> f64 {
    let mut z = (((row as u64) << 32) | col as u64).wrapping_add(1);
    z = z.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Soft gradients, rings and a scatter: from black to 0.9 of white.
fn busy(row: usize, col: usize) -> u16 {
    let (x, y) = (col as f64, row as f64);
    let ring = 0.5 + 0.4 * (((x - 90.0).powi(2) + (y - 70.0).powi(2)).sqrt() / 5.0).sin();
    let v = (0.02 + 0.5 * ring * (0.2 + x / 400.0) + 0.3 * scatter(row, col)).min(0.9);
    (v * 65535.0).round() as u16
}

/// A standard normal for a photosite (Box–Muller on two scatters).
fn normal(row: usize, col: usize) -> f64 {
    let (a, b) = (scatter(row, col).max(1e-12), scatter(row + (1 << 20), col));
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

/// Flat patches rising in brightness across the frame, with noise of
/// variance `k·x + σ²`: a frame whose noise can be read.
fn noisy(k: f64, sigma2: f64, width: usize) -> impl Fn(usize, usize) -> u16 {
    move |row, col| {
        let level = 0.04 + 0.75 * ((col / 32) as f64 / (width / 32) as f64);
        let v = level + (k * level + sigma2).sqrt() * normal(row, col);
        (v * 65535.0).round().clamp(0.0, 65535.0) as u16
    }
}

/// The frame's camera RGB, taken back through the matrix the engine
/// reports (`camera_to_working`, row-major).
fn camera(render: &Render) -> Vec<[f64; 3]> {
    let m: Vec<f64> = render
        .raw
        .camera_to_working
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    let inv = [
        (m[4] * m[8] - m[5] * m[7]) / det,
        (m[2] * m[7] - m[1] * m[8]) / det,
        (m[1] * m[5] - m[2] * m[4]) / det,
        (m[5] * m[6] - m[3] * m[8]) / det,
        (m[0] * m[8] - m[2] * m[6]) / det,
        (m[2] * m[3] - m[0] * m[5]) / det,
        (m[3] * m[7] - m[4] * m[6]) / det,
        (m[1] * m[6] - m[0] * m[7]) / det,
        (m[0] * m[4] - m[1] * m[3]) / det,
    ];
    render
        .samples
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let p = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
            [0, 1, 2].map(|i| inv[i * 3] * p[0] + inv[i * 3 + 1] * p[1] + inv[i * 3 + 2] * p[2])
        })
        .collect()
}

/// The log curve, linear → the model's units, and its slope, in `f64`.
fn encode(x: f64, gain: f64, peak: f64) -> f64 {
    (gain * x.abs().min(peak)).ln_1p() / (gain * peak).ln_1p() * x.signum()
}

fn slope(x: f64, gain: f64, peak: f64) -> f64 {
    if x.abs() < peak {
        gain / ((1.0 + gain * x.abs()) * (gain * peak).ln_1p())
    } else {
        0.0
    }
}

/// What the trainer tells the model at a photosite the model reads at `x`
/// (`Demosaic._sample`, steps 4 and 5).
fn trainer(x: f64, g: f64, (k, sigma2): (f64, f64), gain: f64, peak: f64) -> f64 {
    g * (k * (x / g).max(0.0) + sigma2).sqrt() * slope(x, gain, peak)
}

/// Each photosite of `render` against the trainer's arithmetic: red is the
/// white-balanced photosite, green what the model was told about it.
/// `pair(colour, row)` is the photosite's `(k, σ²)`. Returns the largest
/// noise sample met, in the curve's units.
fn check_told(
    render: &Render,
    codes: &dyn Fn(usize, usize) -> u16,
    colour: &dyn Fn(usize, usize) -> usize,
    pair: &dyn Fn(usize, usize) -> (f64, f64),
) -> f64 {
    let (gain, peak) = (f64::from(GAIN), f64::from(PEAK));
    let rgb = camera(render);
    let mut largest = 0f64;
    for row in 0..render.height {
        for col in 0..render.width {
            let c = colour(row, col);
            let g = f64::from(render.raw.multipliers[c]);
            let x = f64::from(codes(row, col)) / 65535.0 * g;
            let [red, green, _] = rgb[row * render.width + col];
            assert!(
                (red - x).abs() <= 2e-5 * (x + 0.1),
                "({col}, {row}): the model read {red}, the photosite is {x}"
            );
            let got = encode(green, gain, peak);
            let want = trainer(x, g, pair(c, row), gain, peak);
            assert!(
                (got - want).abs() <= 1e-5 + 1e-3 * want,
                "({col}, {row}) colour {c} at {x}: told {got}, the trainer's {want}"
            );
            largest = largest.max(want);
        }
    }
    largest
}

const PROFILE: [[f64; 2]; 3] = [[1e-3, 2e-5], [2e-3, 3e-5], [4e-3, 5e-5]];

#[test]
fn the_model_is_told_each_photosites_noise_as_the_trainer_makes_it() {
    let (w, h) = (300usize, 204usize);
    let raw = dng(2, &RGGB, w, h, Some(PROFILE), busy);
    let colour = |row: usize, col: usize| RGGB[(row % 2) * 2 + col % 2] as usize;

    // The file's NoiseProfile: each colour's own pair, and its multiplier.
    let dm = told(
        "planes4_noise_curve",
        RawCfa::Bayer,
        map(MosaicNoise::DngNoiseProfile),
    );
    let render = develop(request(&raw, dm.clone(), 8, None));
    assert_eq!((render.width, render.height), (w, h));
    assert_eq!(render.raw.multipliers, GAINS);
    let m = render
        .raw
        .demosaic_model
        .clone()
        .expect("the model's report");
    assert_eq!(m.noise_from.as_deref(), Some("the DNG's NoiseProfile"));
    let stated: Vec<(&str, f32, f32)> = m
        .noise_planes
        .iter()
        .map(|p| (p.plane.as_str(), p.k, p.sigma2))
        .collect();
    assert_eq!(
        stated,
        [
            ("R", 1e-3, 2e-5),
            ("Gr", 2e-3, 3e-5),
            ("Gb", 2e-3, 3e-5),
            ("B", 4e-3, 5e-5)
        ]
    );
    assert!(m.noise_planes.iter().all(|p| p.fit.is_none()));
    assert_eq!((m.input_scale, m.input_clamped), (1.0, 0));
    let largest = check_told(&render, &busy, &colour, &|c, _| {
        (PROFILE[c][0], PROFILE[c][1])
    });
    assert!(largest > 0.02, "the largest noise sample is {largest}");

    // Stated: one pair for every plane.
    let (k, sigma2) = (5e-4f32, 1e-6f32);
    let stated = told(
        "planes4_noise_curve",
        RawCfa::Bayer,
        map(MosaicNoise::Stated { k, sigma2 }),
    );
    let render = develop(request(&raw, stated.clone(), 8, None));
    let m = render.raw.demosaic_model.clone().unwrap();
    assert_eq!(m.noise_from.as_deref(), Some("stated"));
    assert_eq!(m.noise_planes.len(), 4);
    assert!(
        m.noise_planes
            .iter()
            .all(|p| (p.k, p.sigma2) == (k, sigma2))
    );
    check_told(&render, &busy, &colour, &|_, _| {
        (f64::from(k), f64::from(sigma2))
    });

    // The same bytes at 1 request thread and at 8.
    let one = develop(request(&raw, stated.clone(), 1, None));
    assert!(
        same_bits(&one.samples, &render.samples),
        "1 thread and 8 differ"
    );

    // A region is the full render, cut (blue is a 3 × 3 mean of the noise
    // plane: a window fed other photosites would answer otherwise).
    let region = Region {
        x: 131,
        y: 57,
        width: 96,
        height: 80,
        margin: 0,
    };
    let cut = develop(request(&raw, stated, 8, Some(region)));
    assert_eq!((cut.width, cut.height), (96, 80));
    for y in 0..cut.height {
        let at = ((region.y as usize + y) * w + region.x as usize) * 3;
        assert!(
            same_bits(
                &render.samples[at..at + cut.width * 3],
                &cut.samples[y * cut.width * 3..(y + 1) * cut.width * 3]
            ),
            "region row {y} is not the full render's"
        );
    }

    // Without a noise map the report says so.
    let quiet = develop(request(
        &raw,
        told("planes3_identity_curve", RawCfa::Bayer, DemosaicNoise::None),
        8,
        None,
    ));
    let m = quiet.raw.demosaic_model.unwrap();
    assert_eq!((m.noise_from, m.noise_planes.len()), (None, 0));
}

#[test]
fn a_measured_noise_is_the_whole_frames_whatever_is_rendered() {
    let (w, h) = (512usize, 384usize);
    let (k, sigma2) = (4e-4f64, 2e-6f64);
    let codes = noisy(k, sigma2, w);
    let raw = dng(2, &RGGB, w, h, None, &codes);
    let dm = told(
        "planes4_noise_curve",
        RawCfa::Bayer,
        map(MosaicNoise::Measured),
    );
    let full = develop(request(&raw, dm.clone(), 8, None));
    let m = full.raw.demosaic_model.clone().unwrap();
    assert_eq!(m.noise_from.as_deref(), Some("measured"));
    let names: Vec<&str> = m.noise_planes.iter().map(|p| p.plane.as_str()).collect();
    assert_eq!(names, ["R", "Gr", "Gb", "B"]);
    // `MeasuredFloor` is the same line with σ² also read near black: the
    // same k to the bit, a σ² never under `Measured`'s, and the report
    // says which reading it was.
    let floored = develop(request(
        &raw,
        told(
            "planes4_noise_curve",
            RawCfa::Bayer,
            map(MosaicNoise::MeasuredFloor),
        ),
        8,
        None,
    ))
    .raw
    .demosaic_model
    .unwrap();
    assert_eq!(
        floored.noise_from.as_deref(),
        Some("measured, with the floor")
    );
    for (line, floor) in m.noise_planes.iter().zip(&floored.noise_planes) {
        assert_eq!(line.k.to_bits(), floor.k.to_bits(), "{}", line.plane);
        assert!(floor.sigma2 >= line.sigma2, "{}", line.plane);
        assert_eq!(line.fit.as_ref().map(|f| f.floor_tiles), Some(0));
    }
    for p in &m.noise_planes {
        // Before the white balance: every plane reads the sensor's line.
        assert!(
            (f64::from(p.k) / k - 1.0).abs() < 0.25,
            "{}: k {:e} against {k:e}",
            p.plane,
            p.k
        );
        assert!(p.sigma2 < 2e-5, "{}: σ² {:e}", p.plane, p.sigma2);
        let fit = p.fit.as_ref().expect("how it was read");
        assert!(fit.bins >= 3 && fit.tiles >= 48, "{fit:?}");
    }
    // What the model was told is the measured line's, plane by plane.
    let colour = |row: usize, col: usize| RGGB[(row % 2) * 2 + col % 2] as usize;
    let planes = m.noise_planes.clone();
    check_told(&full, &codes, &colour, &|c, row| {
        // R, Gr, Gb, B: the green on red's row is Gr (RGGB: even rows).
        let p = &planes[[0, 1 + row % 2, 3][c]];
        (f64::from(p.k), f64::from(p.sigma2))
    });

    // A region holding one brightness only: the noise is still the whole
    // frame's, to the bit, and the region is the full render, cut; and at 1
    // thread as at 8.
    let region = Region {
        x: 200,
        y: 150,
        width: 30,
        height: 64,
        margin: 0,
    };
    let cut = develop(request(&raw, dm.clone(), 8, Some(region)));
    assert_eq!(
        cut.raw.demosaic_model.as_ref().unwrap().noise_planes,
        m.noise_planes
    );
    let one = develop(request(&raw, dm, 1, Some(region)));
    assert_eq!(
        one.raw.demosaic_model.as_ref().unwrap().noise_planes,
        m.noise_planes
    );
    assert!(
        same_bits(&one.samples, &cut.samples),
        "1 thread and 8 differ"
    );
    for y in 0..cut.height {
        let at = ((region.y as usize + y) * w + region.x as usize) * 3;
        assert!(
            same_bits(
                &full.samples[at..at + cut.width * 3],
                &cut.samples[y * cut.width * 3..(y + 1) * cut.width * 3]
            ),
            "region row {y} is not the full render's"
        );
    }
}

#[test]
fn an_x_trans_sensor_takes_a_stated_noise_or_its_profile_per_colour() {
    let (w, h) = (252usize, 180usize);
    let raw = dng(6, &XTRANS, w, h, Some(PROFILE), busy);
    let colour = |row: usize, col: usize| XTRANS[(row % 6) * 6 + col % 6] as usize;
    let model = |noise| told("planes4_noise_curve", RawCfa::XTrans, noise);
    let render = develop(request(
        &raw,
        model(map(MosaicNoise::DngNoiseProfile)),
        8,
        None,
    ));
    let m = render.raw.demosaic_model.clone().unwrap();
    let stated: Vec<(&str, f32, f32)> = m
        .noise_planes
        .iter()
        .map(|p| (p.plane.as_str(), p.k, p.sigma2))
        .collect();
    assert_eq!(
        stated,
        [("R", 1e-3, 2e-5), ("G", 2e-3, 3e-5), ("B", 4e-3, 5e-5)]
    );
    check_told(&render, &busy, &colour, &|c, _| {
        (PROFILE[c][0], PROFILE[c][1])
    });
    let one = develop(request(
        &raw,
        model(map(MosaicNoise::DngNoiseProfile)),
        1,
        None,
    ));
    assert!(
        same_bits(&one.samples, &render.samples),
        "1 thread and 8 differ"
    );
    let stated = MosaicNoise::Stated {
        k: 5e-4,
        sigma2: 1e-6,
    };
    let render = develop(request(&raw, model(map(stated)), 8, None));
    let m = render.raw.demosaic_model.clone().unwrap();
    assert_eq!(
        (m.noise_from.as_deref(), m.noise_planes.len()),
        (Some("stated"), 3)
    );
    check_told(&render, &busy, &colour, &|_, _| {
        (5e-4f32 as f64, 1e-6f32 as f64)
    });
    // A frame this small and busy has no flat tiles of green's blocks to
    // measure: refused, by the noise's own field.
    assert_eq!(
        refused(request(&raw, model(map(MosaicNoise::Measured)), 8, None)),
        "raw.demosaic.noise.noise"
    );
}

/// Eight flat bands of brightness across the frame, each the middle of a
/// 1/256 bin, with noise of variance `k·x + σ²`: an X-Trans frame whose
/// noise can be read from green's blocks.
fn noisy_bands(k: f64, sigma2: f64, width: usize) -> impl Fn(usize, usize) -> u16 {
    move |row, col| {
        let band = (col / 36 * 8 / (width / 36)).min(7);
        let level = (2.5 + 8.0 * band as f64) / 256.0;
        let v = level + (k * level + sigma2).sqrt() * normal(row, col);
        (v * 65535.0).round().clamp(0.0, 65535.0) as u16
    }
}

/// Pass 143: `Measured` on an X-Trans sensor reads green's 2 × 2 blocks,
/// and red and blue are told green's line.
#[test]
fn an_x_trans_frames_measured_noise_is_greens_for_every_colour() {
    let (w, h) = (2592usize, 648usize);
    let (k, sigma2) = (4e-4f64, 2e-6f64);
    let codes = noisy_bands(k, sigma2, w);
    let raw = dng(6, &XTRANS, w, h, None, &codes);
    let dm = told(
        "planes4_noise_curve",
        RawCfa::XTrans,
        map(MosaicNoise::Measured),
    );
    let full = develop(request(&raw, dm.clone(), 8, None));
    let m = full.raw.demosaic_model.clone().unwrap();
    assert_eq!(m.noise_from.as_deref(), Some("measured"));
    let names: Vec<&str> = m.noise_planes.iter().map(|p| p.plane.as_str()).collect();
    assert_eq!(names, ["R", "G", "B"]);
    let green = m.noise_planes[1].clone();
    assert!(
        (f64::from(green.k) / k - 1.0).abs() < 0.15,
        "k {:e} against {k:e}",
        green.k
    );
    assert!(green.sigma2 < 2e-5, "σ² {:e}", green.sigma2);
    let fit = green.fit.as_ref().expect("how green was read");
    assert!(fit.bins >= 3 && fit.tiles >= 300, "{fit:?}");
    for other in [&m.noise_planes[0], &m.noise_planes[2]] {
        assert_eq!((other.k, other.sigma2), (green.k, green.sigma2));
        assert_eq!(other.fit, None, "red and blue are told green's line");
    }
    let colour = |row: usize, col: usize| XTRANS[(row % 6) * 6 + col % 6] as usize;
    check_told(&full, &codes, &colour, &|_, _| {
        (f64::from(green.k), f64::from(green.sigma2))
    });

    // A region of one brightness: the noise is still the whole frame's, to
    // the bit, the region is the full render, cut, and 1 thread is 8.
    let region = Region {
        x: 600,
        y: 300,
        width: 30,
        height: 60,
        margin: 0,
    };
    let cut = develop(request(&raw, dm.clone(), 8, Some(region)));
    assert_eq!(
        cut.raw.demosaic_model.as_ref().unwrap().noise_planes,
        m.noise_planes
    );
    let one = develop(request(&raw, dm, 1, Some(region)));
    assert_eq!(
        one.raw.demosaic_model.as_ref().unwrap().noise_planes,
        m.noise_planes
    );
    assert!(
        same_bits(&one.samples, &cut.samples),
        "1 thread and 8 differ"
    );
    for y in 0..cut.height {
        let at = ((region.y as usize + y) * w + region.x as usize) * 3;
        assert!(
            same_bits(
                &full.samples[at..at + cut.width * 3],
                &cut.samples[y * cut.width * 3..(y + 1) * cut.width * 3]
            ),
            "region row {y} is not the full render's"
        );
    }
}

#[test]
fn what_a_noise_map_cannot_do_is_refused_by_its_field() {
    let (w, h) = (128usize, 96usize);
    let raw = dng(2, &RGGB, w, h, None, busy);
    let stated = MosaicNoise::Stated {
        k: 1e-4,
        sigma2: 1e-6,
    };
    let bayer = |graph: &str, noise| told(graph, RawCfa::Bayer, noise);
    let field = |dm: DemosaicModel| refused(request(&raw, dm, 4, None));

    // demosaicnet takes no noise input (before any model loads).
    for noise in [
        stated,
        MosaicNoise::Measured,
        MosaicNoise::MeasuredFloor,
        MosaicNoise::DngNoiseProfile,
    ] {
        let dm = DemosaicModel {
            encoding: MosaicEncoding::Demosaicnet,
            ..bayer("planes4_noise_curve", map(noise))
        };
        assert_eq!(field(dm), "raw.demosaic.noise", "{noise:?}");
    }
    // A stated noise's own numbers.
    for (k, sigma2, want) in [
        (0.0, 1e-6, "raw.demosaic.noise.noise.k"),
        (-1e-4, 1e-6, "raw.demosaic.noise.noise.k"),
        (f32::INFINITY, 1e-6, "raw.demosaic.noise.noise.k"),
        (1e-4, -1e-9, "raw.demosaic.noise.noise.sigma2"),
        (1e-4, f32::NAN, "raw.demosaic.noise.noise.sigma2"),
    ] {
        let noise = map(MosaicNoise::Stated { k, sigma2 });
        assert_eq!(field(bayer("planes4_noise_curve", noise)), want);
    }
    // A file with no NoiseProfile, and a frame whose noise cannot be read
    // (one brightness only: no line to draw).
    assert_eq!(
        field(bayer(
            "planes4_noise_curve",
            map(MosaicNoise::DngNoiseProfile)
        )),
        "raw.demosaic.noise.noise"
    );
    let flat = dng(2, &RGGB, w, h, None, |_, _| 20_000);
    assert_eq!(
        refused(request(
            &flat,
            bayer("planes4_noise_curve", map(MosaicNoise::Measured)),
            4,
            None
        )),
        "raw.demosaic.noise.noise"
    );
    // The graph is held to what it states and to its planes: one that
    // reads a noise map is fed one, and no other is.
    assert_eq!(
        field(bayer("planes4_noise_curve", DemosaicNoise::None)),
        "raw.demosaic.noise"
    );
    assert_eq!(
        field(bayer("planes3_identity_curve", map(stated))),
        "raw.demosaic.noise"
    );
    for noise in [DemosaicNoise::None, map(stated)] {
        assert_eq!(
            field(bayer("planes4_unstated_curve", noise)),
            "raw.demosaic.noise",
            "{noise:?}"
        );
    }
    // The graph's tensors are refused by the demosaic's own fields.
    let renamed = DemosaicModel {
        input: "planes".into(),
        ..bayer("planes4_noise_curve", map(stated))
    };
    assert_eq!(field(renamed), "raw.demosaic.input");
    // What states its graph's own way runs.
    develop(request(
        &raw,
        bayer("planes4_noise_curve", map(stated)),
        4,
        None,
    ));
}

// ── By hand: the export round trip ──────────────────────────────────────────

/// Gate G1's "ONNX parity through the engine", the demosaic family.
/// `demosaic_reference.py` (in PIXL's training code)
/// exports a checkpoint with `pixltrain export`'s own code and writes, for
/// one white-balanced mosaic with stated gains and stated noise, what the
/// trained net answers in PyTorch on its own layout (the one-channel mosaic
/// and its noise map through the curve, the trained pattern at the origin).
/// This develops the same mosaic through `convert` with the exported graph,
/// `MosaicEncoding::Curve` and `DemosaicNoise::Map { Stated }`, and holds
/// every pixel to the reference.
///
/// - `PIXL_ROUNDTRIP_ONNX`: the exported graph;
/// - `PIXL_ROUNDTRIP_REFERENCE`: the reference's JSON, its files beside it.
///
/// Two references. `padded`: PyTorch on the frame extended as the engine
/// extends it (48 photosites mirrored on phase, the alignment's column),
/// so one window answers every pixel as PyTorch does: held everywhere to
/// [`TOLERANCE`]. `bare`: PyTorch on the frame alone, held from `reach`
/// photosites inside the frame's edge (the net's reach, stated by the
/// reference), where padding cannot be seen. And the frame in several
/// windows against the one-window render, away from the seams.
#[test]
#[ignore = "by hand: the export round trip (training/roundtrip/demosaic_reference.py writes the fixture)"]
fn the_exported_graph_through_the_engine_is_the_trained_net() {
    /// Linear camera-space samples: the engine's `f32` curve and ONNX
    /// Runtime's kernels against PyTorch's.
    const TOLERANCE: f32 = 2e-4;
    let var = |name: &str| {
        std::env::var(name).unwrap_or_else(|_| {
            panic!(
                "{name} is not set: run training/roundtrip/demosaic_reference.py and name its files"
            )
        })
    };
    let onnx = existing(
        PathBuf::from(var("PIXL_ROUNDTRIP_ONNX")),
        "the exported graph",
    );
    let reference = PathBuf::from(var("PIXL_ROUNDTRIP_REFERENCE"));
    let text = std::fs::read_to_string(existing(reference.clone(), "the reference's JSON"))
        .expect("the reference's JSON");
    let spec: serde_json::Value = serde_json::from_str(&text).expect("JSON");
    let beside = |key: &str| {
        let name = spec[key].as_str().unwrap_or_else(|| panic!("`{key}`"));
        std::fs::read(existing(
            reference.parent().unwrap().join(name),
            "written beside the reference's JSON",
        ))
        .unwrap()
    };
    let int = |key: &str| spec[key].as_u64().unwrap_or_else(|| panic!("`{key}`")) as usize;
    let num = |v: &serde_json::Value| v.as_f64().expect("a number") as f32;
    let (w, h, stride, reach) = (int("width"), int("height"), int("stride"), int("reach"));
    assert_eq!(spec["cfa"], "RGGB", "the reference's mosaic is RGGB");
    let stated_gains: Vec<f32> = spec["gains"].as_array().unwrap().iter().map(num).collect();
    assert_eq!(
        stated_gains, GAINS,
        "the reference's gains are this file's neutral"
    );
    let codes: Vec<u16> = beside("mosaic")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    assert_eq!(codes.len(), w * h);
    let floats = |key: &str| -> Vec<f32> {
        let v: Vec<f32> = beside(key)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(v.len(), w * h * 3, "`{key}` is {w} × {h} × 3 f32");
        v
    };
    let (padded, bare) = (floats("padded"), floats("bare"));
    let raw = dng(2, &RGGB, w, h, None, |row, col| codes[row * w + col]);
    let dm = |tile: u32, overlap: u32| DemosaicModel {
        model: model_ref(onnx.clone()),
        cfa: RawCfa::Bayer,
        input: spec["input"].as_str().unwrap().into(),
        output: spec["output"].as_str().unwrap().into(),
        tiling: ModelInput::Dynamic {
            tile,
            overlap,
            multiple: stride as u32,
        },
        encoding: MosaicEncoding::Curve {
            encoding: ModelEncoding::Log {
                gain: num(&spec["encoding"]["gain"]),
                peak: num(&spec["encoding"]["peak"]),
            },
        },
        noise: if spec["noise_map"].as_bool().unwrap() {
            map(MosaicNoise::Stated {
                k: num(&spec["noise"]["k"]),
                sigma2: num(&spec["noise"]["sigma2"]),
            })
        } else {
            DemosaicNoise::None
        },
    };
    // One window over the padded frame (97 more photosites each way).
    let whole = (w.max(h) + 128).next_multiple_of(stride) as u32;
    let eight = develop(request(&raw, dm(whole, 32), 8, None));
    let one = develop(request(&raw, dm(whole, 32), 1, None));
    assert_eq!((eight.width, eight.height), (w, h));
    assert!(
        same_bits(&one.samples, &eight.samples),
        "1 thread and 8 differ"
    );
    let m = eight.raw.demosaic_model.clone().unwrap();
    assert_eq!(m.tiles, 1, "one window");
    assert_eq!(eight.raw.multipliers, GAINS);

    // The reference is camera space; the engine's frame is the working
    // space: the reported matrix, applied as the develop applies it.
    let t = &eight.raw.camera_to_working;
    let working =
        |c: &[f32]| [0, 1, 2].map(|i| t[i * 3] * c[0] + t[i * 3 + 1] * c[1] + t[i * 3 + 2] * c[2]);
    // The largest and the mean difference over rows and columns `border`
    // inside the frame, skipping where `skip` says.
    let compare =
        |got: &[f32], want: &[f32], border: usize, skip: &dyn Fn(usize, usize) -> bool| {
            let (mut worst, mut sum, mut n) = (0f32, 0f64, 0u64);
            for y in border..h - border {
                for x in border..w - border {
                    if skip(x, y) {
                        continue;
                    }
                    let at = (y * w + x) * 3;
                    let want = working(&want[at..at + 3]);
                    for c in 0..3 {
                        let d = (got[at + c] - want[c]).abs();
                        worst = worst.max(d);
                        sum += f64::from(d);
                        n += 1;
                    }
                }
            }
            (worst, sum / n as f64, n / 3)
        };
    let nowhere = |_: usize, _: usize| false;
    let (worst, mean, pixels) = compare(&eight.samples, &padded, 0, &nowhere);
    eprintln!(
        "{w}×{h}, one window, against PyTorch on the engine's padded frame: max {worst:.3e}, mean {mean:.3e} over {pixels} pixels (tolerance {TOLERANCE:e})"
    );
    assert!(
        worst <= TOLERANCE,
        "max {worst:e} against the padded reference"
    );
    let (worst, mean, pixels) = compare(&eight.samples, &bare, reach, &nowhere);
    eprintln!(
        "against PyTorch on the frame alone, {reach} photosites inside the edge: max {worst:.3e}, mean {mean:.3e} over {pixels} pixels"
    );
    assert!(
        worst <= TOLERANCE,
        "max {worst:e} against the bare reference"
    );
    // A wrong phase is another picture: the reference one column over.
    let mut moved = bare.clone();
    moved.rotate_left(3);
    let (off, ..) = compare(&eight.samples, &moved, reach, &nowhere);
    assert!(
        off > 50.0 * worst.max(1e-6),
        "one column over differs by {off:e} only"
    );

    // Several windows, each answer its own window's from `overlap / 2`
    // (the net's reach, at least) inside it: away from the seams (further
    // than `reach` from every boundary between two cores) it is the
    // one-window render's.
    let overlap = 2 * reach.next_multiple_of(stride);
    let (tile, overlap) = ((2 * overlap).max(64) as u32, overlap as u32);
    let tiled = develop(request(&raw, dm(tile, overlap), 8, None));
    let tiled_one = develop(request(&raw, dm(tile, overlap), 1, None));
    assert!(
        same_bits(&tiled_one.samples, &tiled.samples),
        "tiled: 1 thread and 8 differ"
    );
    let passes = tiled.raw.demosaic_model.as_ref().unwrap().tiles;
    assert!(passes > 1, "{passes} windows");
    let (mut worst, mut everywhere) = (0f32, 0f32);
    for (a, b) in tiled.samples.iter().zip(&eight.samples) {
        everywhere = everywhere.max((a - b).abs());
    }
    // The frame sits at (48, 49) of the padded one (RGGB against the
    // model's GRBG); cores start at multiples of the tile there.
    let near_seam = |v: usize| {
        let at = v % tile as usize;
        at < reach || at + reach >= tile as usize
    };
    for y in 0..h {
        for x in 0..w {
            if near_seam(y + 48) || near_seam(x + 49) {
                continue;
            }
            for c in 0..3 {
                let at = (y * w + x) * 3 + c;
                worst = worst.max((tiled.samples[at] - eight.samples[at]).abs());
            }
        }
    }
    eprintln!(
        "{passes} windows (tile {tile}, overlap {overlap}) against one: max {worst:.3e} away from the seams, {everywhere:.3e} anywhere"
    );
    assert!(worst <= TOLERANCE, "max {worst:e} away from the seams");
}

// ── 0.21.0: green's line (E64) and the noise read by itself (E65) ───────────

fn noise_request(raw: &[u8], noise: MosaicNoise, threads: u32) -> RawNoiseRequest {
    RawNoiseRequest {
        source: Source::Bytes(raw.to_vec()),
        crop: DngCrop::Best,
        dng_opcodes: DngOpcodes::APPLY,
        noise,
        threads,
        cancel: None,
        limits: None,
    }
}

/// `raw_noise`'s planes, each with its line (`None` when it has none).
fn read_planes(report: &RawNoiseReport) -> Vec<Option<MosaicPlaneNoise>> {
    report
        .planes
        .iter()
        .map(|p| {
            p.noise.as_ref().map(|n| MosaicPlaneNoise {
                plane: n.plane.clone(),
                k: n.k,
                sigma2: n.sigma2,
                fit: n.fit.as_ref().map(|f| NoiseFit {
                    bins: f.bins,
                    tiles: f.tiles,
                    r2: f.r2,
                    sigma2_held_at_zero: f.sigma2_held_at_zero,
                    floor_tiles: f.floor_tiles,
                }),
            })
        })
        .collect()
}

/// E65: `raw_noise` reads what a learned demosaic's develop reads, to the
/// bit, at 1 thread as at 8, for every measured reading and a Bayer and an
/// X-Trans sensor; a stated noise is refused by `noise`.
#[test]
fn the_noise_read_by_itself_is_the_develops() {
    let (k, sigma2) = (4e-4f64, 2e-6f64);
    let bayer = dng(2, &RGGB, 512, 384, None, noisy(k, sigma2, 512));
    let xtrans = dng(6, &XTRANS, 2592, 648, None, noisy_bands(k, sigma2, 2592));
    for (raw, cfa, names) in [
        (&bayer, RawCfa::Bayer, &["R", "Gr", "Gb", "B"][..]),
        (&xtrans, RawCfa::XTrans, &["R", "G", "B"][..]),
    ] {
        for noise in [
            MosaicNoise::Measured,
            MosaicNoise::MeasuredFloor,
            MosaicNoise::MeasuredGreenFloor,
        ] {
            let m = develop(request(
                raw,
                told("planes4_noise_curve", cfa, map(noise)),
                8,
                None,
            ))
            .raw
            .demosaic_model
            .unwrap();
            let read = raw_noise(noise_request(raw, noise, 8)).expect("the reading");
            assert_eq!(read.cfa, cfa);
            assert_eq!(read.noise_from, m.noise_from.clone().unwrap(), "{noise:?}");
            let planes: Vec<&str> = read.planes.iter().map(|p| p.plane.as_str()).collect();
            assert_eq!(planes, names);
            assert!(read.planes.iter().all(|p| p.unread.is_none()), "{read:?}");
            let develop_planes: Vec<Option<MosaicPlaneNoise>> =
                m.noise_planes.iter().cloned().map(Some).collect();
            assert_eq!(read_planes(&read), develop_planes, "{cfa:?} {noise:?}");
            let one = raw_noise(noise_request(raw, noise, 1)).unwrap();
            assert_eq!(read_planes(&one), read_planes(&read), "1 thread and 8");
        }
    }
    match raw_noise(noise_request(
        &bayer,
        MosaicNoise::Stated {
            k: 1e-4,
            sigma2: 0.0,
        },
        8,
    )) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "noise"),
        other => panic!("{other:?}"),
    }
    match raw_noise(noise_request(&bayer, MosaicNoise::DngNoiseProfile, 8)) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "noise"),
        other => panic!("{other:?}"),
    }
}

/// E64 and E65 on a frame whose blue photosites are one flat level: each
/// plane read alone refuses the develop by `raw.demosaic.noise.noise`, and
/// `raw_noise` says which plane has no line and why, refusing nothing;
/// `MeasuredGreenFloor` develops it, its red and blue told the greens'
/// line, and stating that line back develops the same bytes.
#[test]
fn a_frame_blue_cannot_be_read_from_is_read_from_green() {
    let (w, h) = (512usize, 384usize);
    let (k, sigma2) = (4e-4f64, 2e-6f64);
    let noisy = noisy(k, sigma2, w);
    let codes = |row: usize, col: usize| {
        if RGGB[(row % 2) * 2 + col % 2] == 2 {
            32768
        } else {
            noisy(row, col)
        }
    };
    let raw = dng(2, &RGGB, w, h, None, codes);
    let dm = |noise| told("planes4_noise_curve", RawCfa::Bayer, map(noise));
    for noise in [MosaicNoise::Measured, MosaicNoise::MeasuredFloor] {
        assert_eq!(
            refused(request(&raw, dm(noise), 8, None)),
            "raw.demosaic.noise.noise"
        );
        let read = raw_noise(noise_request(&raw, noise, 8)).expect("not refused");
        let unread: Vec<&str> = read
            .planes
            .iter()
            .filter(|p| p.noise.is_none())
            .map(|p| p.plane.as_str())
            .collect();
        assert_eq!(unread, ["B"]);
        assert!(
            read.planes[3]
                .unread
                .as_deref()
                .unwrap()
                .contains("the B plane has")
        );
    }
    let green = develop(request(&raw, dm(MosaicNoise::MeasuredGreenFloor), 8, None));
    let m = green.raw.demosaic_model.clone().unwrap();
    assert_eq!(
        m.noise_from.as_deref(),
        Some("measured from green, with the floor")
    );
    let line = m.noise_planes[1].clone();
    assert!((f64::from(line.k) / k - 1.0).abs() < 0.25, "{line:?}");
    for p in &m.noise_planes {
        assert_eq!((p.k, p.sigma2), (line.k, line.sigma2), "{}", p.plane);
        assert_eq!(p.fit.is_some(), p.plane == "Gr" || p.plane == "Gb", "{p:?}");
    }
    let read = raw_noise(noise_request(&raw, MosaicNoise::MeasuredGreenFloor, 8)).unwrap();
    let develop_planes: Vec<Option<MosaicPlaneNoise>> =
        m.noise_planes.iter().cloned().map(Some).collect();
    assert_eq!(read_planes(&read), develop_planes);
    let stated = develop(request(
        &raw,
        dm(MosaicNoise::Stated {
            k: line.k,
            sigma2: line.sigma2,
        }),
        8,
        None,
    ));
    assert!(
        same_bits(&stated.samples, &green.samples),
        "the stated line is the green reading's develop"
    );
}

/// E66: a region of a develop with a learned demosaic runs only the
/// model's windows under what the region reads, through framing's turn and
/// a lens's warp, and is the full render, cut, to the bit, at 1 thread as
/// at 8; the noise is still the whole frame's, and the report says how many
/// passes ran of the whole frame's.
#[test]
fn a_region_runs_only_the_models_windows_under_it() {
    let (w, h) = (512usize, 384usize);
    let raw = dng(2, &RGGB, w, h, None, noisy(4e-4, 2e-6, w));
    let dm = told(
        "planes4_noise_curve",
        RawCfa::Bayer,
        map(MosaicNoise::MeasuredGreenFloor),
    );
    let lens = LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: -0.05 },
            geometry: LensGeometry {
                centre: Point { x: 0.5, y: 0.5 },
                unit: RadiusUnit::HalfDiagonal,
            },
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    };
    let framing = Framing {
        orientation: Orientation::Rotate90,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Lanczos3,
        crop: None,
        transform: None,
        outside: None,
    };
    let with = |threads: u32, region: Option<Region>| ConvertRequest {
        lens: Some(lens.clone()),
        framing: Some(framing),
        ..request(&raw, dm.clone(), threads, region)
    };
    let full = develop(with(8, None));
    let whole = full.raw.demosaic_model.clone().unwrap();
    let region = Region {
        x: 40,
        y: 300,
        width: 64,
        height: 48,
        margin: 0,
    };
    let cut = develop(with(8, Some(region)));
    let m = cut.raw.demosaic_model.clone().unwrap();
    assert!(
        m.tiles * 2 < whole.tiles,
        "{} passes of {}",
        m.tiles,
        whole.tiles
    );
    assert_eq!(m.noise_planes, whole.noise_planes);
    let one = develop(with(1, Some(region)));
    assert!(
        same_bits(&one.samples, &cut.samples),
        "1 thread and 8 differ"
    );
    assert_eq!((cut.width, cut.height), (64, 48));
    for y in 0..cut.height {
        let at = ((region.y as usize + y) * full.width + region.x as usize) * 3;
        assert!(
            same_bits(
                &full.samples[at..at + cut.width * 3],
                &cut.samples[y * cut.width * 3..(y + 1) * cut.width * 3]
            ),
            "region row {y} is not the full render's"
        );
    }
}

/// The full render of `r` and its region `region`, the region checked to be
/// the full render, cut, to the bit.
fn region_is_the_cut(r: impl Fn(Option<Region>) -> ConvertRequest, region: Region) {
    let full = develop(r(None));
    let cut = develop(r(Some(region)));
    assert_eq!(
        (cut.width, cut.height),
        (region.width as usize, region.height as usize)
    );
    for y in 0..cut.height {
        let at = ((region.y as usize + y) * full.width + region.x as usize) * 3;
        assert!(
            same_bits(
                &full.samples[at..at + cut.width * 3],
                &cut.samples[y * cut.width * 3..(y + 1) * cut.width * 3]
            ),
            "region row {y} is not the full render's"
        );
    }
}

/// E66: the rectangle a cut develop makes is the one the render reads, on
/// three framings (a turn and a crop; a straighten, whose warp reads a
/// rotated rectangle; a lens with a perspective transform), so drift
/// between `raw_region_source` and `convert`'s own planning fails here and
/// not only as an `Invariant` in a host's render.
#[test]
fn the_developed_rectangle_is_what_the_region_reads() {
    let (w, h) = (512usize, 384usize);
    let raw = dng(2, &RGGB, w, h, None, noisy(4e-4, 2e-6, w));
    let dm = told(
        "planes4_noise_curve",
        RawCfa::Bayer,
        map(MosaicNoise::MeasuredGreenFloor),
    );
    let plain = Framing {
        orientation: Orientation::Normal,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Lanczos3,
        crop: None,
        transform: None,
        outside: None,
    };
    let lens = LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: 0.03 },
            geometry: LensGeometry {
                centre: Point { x: 0.45, y: 0.55 },
                unit: RadiusUnit::HalfDiagonal,
            },
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    };
    let cases: [(&str, Framing, Option<LensCorrection>); 3] = [
        (
            "turned and cropped",
            Framing {
                orientation: Orientation::Rotate270,
                crop: Some(CropRect {
                    x: 0.1,
                    y: 0.2,
                    width: 0.7,
                    height: 0.6,
                }),
                ..plain
            },
            None,
        ),
        (
            "straightened",
            Framing {
                rotate_degrees: 4.0,
                outside: Some(Outside::Crop),
                ..plain
            },
            None,
        ),
        (
            "a lens and a transform",
            Framing {
                orientation: Orientation::Rotate180,
                transform: Some(Transform {
                    vertical: 6.0,
                    horizontal: -4.0,
                    ..Transform::IDENTITY
                }),
                outside: Some(Outside::Crop),
                ..plain
            },
            Some(lens),
        ),
    ];
    for (what, framing, lens) in cases {
        let r = |region| ConvertRequest {
            framing: Some(framing),
            lens: lens.clone(),
            ..request(&raw, dm.clone(), 8, region)
        };
        let region = Region {
            x: 30,
            y: 40,
            width: 48,
            height: 40,
            margin: 0,
        };
        region_is_the_cut(r, region);
        let _ = what;
    }
}

/// E66: what measures the whole frame keeps the develop whole: the wavelet
/// `denoise` (its noise is the frame's), and an enhance chain (its region
/// is the chain's own to cut). The region is still the full render, cut.
#[test]
fn a_region_with_a_denoise_or_a_chain_develops_the_whole_frame() {
    let (w, h) = (512usize, 384usize);
    let raw = dng(2, &RGGB, w, h, None, noisy(4e-4, 2e-6, w));
    let dm = told(
        "planes4_noise_curve",
        RawCfa::Bayer,
        map(MosaicNoise::MeasuredGreenFloor),
    );
    let region = Region {
        x: 200,
        y: 150,
        width: 40,
        height: 32,
        margin: 0,
    };
    let denoised = |region| {
        let mut r = request(&raw, dm.clone(), 8, region);
        if let Some(RawMode::Scene { denoise, .. }) = r.raw.as_mut() {
            *denoise = Some(Denoise {
                luminance: 1.0,
                luminance_detail: 0.0,
                color: 0.8,
                color_detail: 0.3,
                reach: 0.05,
            });
        }
        r
    };
    let chained = |region| ConvertRequest {
        enhance: Some(vec![EnhanceStep::Model(EnhancerRef {
            model: model_ref(synthetic("identity1_pixlrgb_log64")),
            model_space: ModelSpace::PixlRgb {
                encoding: ModelEncoding::Log {
                    gain: 64.0,
                    peak: 64.0,
                },
            },
            input: TensorSpec::nchw_rgb_unit("input"),
            output: TensorSpec::nchw_rgb_unit("output"),
            tiling: ModelInput::Dynamic {
                tile: 128,
                overlap: 8,
                multiple: 1,
            },
            strength: 1.0,
            conditioning: Vec::new(),
        })]),
        ..request(&raw, dm.clone(), 8, region)
    };
    region_is_the_cut(denoised, region);
    region_is_the_cut(chained, region);
}
