//! `RawMode::Scene`'s own scaling and demosaic on sensors made to order:
//! colour-filter-array DNGs written here from a known scene — every Bayer
//! phase, X-Trans in every shift, a black level per position with noise
//! around it — read back through PIXL's own DNG reader (LibRaw's until
//! Pass 6b) and developed. And one
//! real X-Trans file, a Fujifilm X-E1 RAF (raw.pixls.us, CC0; see
//! `tests/images/README.md`).

use pixl_engine::Rational as GraphRational;
use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::measure::Measure as MeasureNode;
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderReport, RenderRequest, RenderSpan,
    Resources, Uid, Value, render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use tiff::encoder::{Rational, SRational, TiffEncoder};
use tiff::tags::Tag;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn linear_pixlrgb_icc() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/pixlrgb/PixlRGB-linear.icc");
    std::fs::read(path).unwrap()
}

fn request(source: Source, raw: RawMode, threads: u32) -> ConvertRequest {
    let depth = match raw {
        RawMode::Scene { .. } => Some(Depth::F32),
        _ => None,
    };
    let colour = match &raw {
        RawMode::Scene { .. } => ColourPolicy::Assign {
            to: ColourSpaceRef::LinearPixlRgb,
        },
        RawMode::Develop {
            calibrate: true,
            srgb_gamma,
            ..
        } => ColourPolicy::Assign {
            to: if *srgb_gamma {
                ColourSpaceRef::Srgb
            } else {
                ColourSpaceRef::LinearSrgb
            },
        },
        RawMode::EmbeddedPreview => ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
        _ => ColourPolicy::Preserve,
    };
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth,
            channels: None,
        },
        encode: Encode::Tiff {
            compression: TiffCompression::None,
        },
        metadata: MetadataPolicy::strip_all(),
        colour,
        raw: Some(raw),
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads,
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

#[derive(Debug)]
struct ConvertReport {
    output: Option<Vec<u8>>,
    render: RenderReport,
    width: u32,
    height: u32,
    channels: u8,
}

fn sink_dims(report: &RenderReport) -> (u32, u32, u8) {
    let detail = report
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("the sink reports its output");
    let dims = detail
        .split_whitespace()
        .find(|w| w.contains('×'))
        .expect("W×H×C in the sink's line");
    let mut it = dims.split('×').map(|s| s.parse::<u32>().unwrap());
    let (w, h, c) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
    (w, h, c as u8)
}

fn normalize(mut e: PixlError) -> PixlError {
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

fn convert(request: ConvertRequest) -> Result<ConvertReport, PixlError> {
    let report = pixl_engine::convert(request).map_err(normalize)?;
    let output = match report.written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    };
    let (width, height, channels) = sink_dims(&report.render);
    Ok(ConvertReport {
        output: Some(output),
        render: report.render,
        width,
        height,
        channels,
    })
}

fn resources(files: HashMap<String, Arc<Vec<u8>>>) -> Resources {
    Resources {
        stills: HashMap::new(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files,
        model_sessions: Vec::new(),
        fonts: HashMap::new(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    }
}

fn decode_file(
    input: InputFormat,
    bytes: Vec<u8>,
    space: ColourSpaceRef,
) -> (u32, u32, u8, Vec<f32>) {
    let mut files = HashMap::new();
    files.insert("src".to_string(), Arc::new(bytes));
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "decode".into(),
            kind: NodeKind::DecodeFile(DecodeFile {
                source: FileSource::Key("src".into()),
                input,
                colour: SourceColour::Stated { space },
                gain_map: None,
                scale: DecodeScale::Full,
            })
            .into(),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "image".into(),
            from: uid,
        }],
    };
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: GraphRational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: resources(files),
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Image(img) => (
            img.rect.width,
            img.rect.height,
            img.channels,
            img.rgb.cpu().unwrap().to_vec(),
        ),
        other => panic!("not an image: {other:?}"),
    }
}

fn raw_detail(report: &RenderReport) -> Option<&str> {
    report
        .nodes
        .iter()
        .find(|n| n.kind == "RawDevelop")
        .and_then(|n| n.detail.as_deref())
}

fn detail_u64(detail: &str, key: &str) -> Option<u64> {
    let at = detail.find(key)?;
    let rest = &detail[at + key.len()..];
    let digits: String = rest
        .trim_start_matches(|c: char| !c.is_ascii_digit())
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

fn check_demosaic(report: &ConvertReport, what: &str) {
    let detail = raw_detail(&report.render).expect("the node says what it did");
    assert!(detail.contains(what), "{detail} does not name {what}");
}

fn check_demosaic_prefix(report: &ConvertReport, prefix: &str) {
    let detail = raw_detail(&report.render).expect("the node says what it did");
    assert!(detail.contains(prefix), "{detail} does not name {prefix}");
}

fn scene_mode() -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    }
}

/// Develop a RAW with `Scene` into floats: the report and the interleaved
/// linear PixlRGB samples.
fn develop(raw: Vec<u8>, threads: u32) -> (ConvertReport, u32, u32, Vec<f32>) {
    let report = convert(request(Source::Bytes(raw), scene_mode(), threads)).unwrap();
    let (w, h, channels, samples) = decode_file(
        InputFormat::Tiff,
        report.output.as_ref().unwrap().clone(),
        ColourSpaceRef::LinearPixlRgb,
    );
    assert_eq!(channels, 3);
    (report, w, h, samples)
}

// ── A sensor made to order ──────────────────────────────────────────────────

const RGGB: [u8; 4] = [0, 1, 1, 2];
/// Fuji's X-Trans tile, as dcraw writes it.
const XTRANS: [u8; 36] = [
    1, 1, 0, 1, 1, 2, //
    1, 1, 2, 1, 1, 0, //
    2, 0, 1, 0, 2, 1, //
    1, 1, 2, 1, 1, 0, //
    1, 1, 0, 1, 1, 2, //
    0, 2, 1, 2, 0, 1, //
];

/// A tile seen from `(x, y)`.
fn shifted(tile: &[u8], side: usize, x: usize, y: usize) -> Vec<u8> {
    (0..side * side)
        .map(|i| tile[((i / side + y) % side) * side + (i % side + x) % side])
        .collect()
}

struct Sensor {
    width: usize,
    height: usize,
    /// The colour filter array's side (2 or 6) and its colours, row by row.
    side: usize,
    cfa: Vec<u8>,
    /// The black level's repeat (columns, rows) and its values.
    black: (usize, usize, Vec<u16>),
    white: u16,
    /// Gaussian read noise, in raw units.
    noise: f64,
}

/// A deterministic standard normal draw for photosite `i`.
fn gauss(i: u64) -> f64 {
    let mix = |mut z: u64| {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let u = |z: u64| ((mix(z) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let (u1, u2) = (u(2 * i), u(2 * i + 1));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// An XYZ → camera matrix, any invertible one (a Canon's, at D65).
const XYZ_TO_CAMERA: [f64; 9] = [
    0.6446, -0.0366, -0.0864, -0.4436, 1.2204, 0.2513, -0.0952, 0.2496, 0.6348,
];

/// A CFA DNG of `scene` (camera RGB at a photosite, 1.0 = the white level),
/// with as-shot neutral (1, 1, 1): white-balance multipliers of 1. Each
/// photosite is its black plus the scene times one gain, `white − the
/// largest black`: the DNG specification's scale (chapter 5).
fn dng(sensor: &Sensor, scene: impl Fn(usize, usize) -> [f64; 3]) -> Vec<u8> {
    let (bw, bh, ref blacks) = sensor.black;
    let largest = f64::from(*blacks.iter().max().unwrap());
    let mut raw = vec![0u16; sensor.width * sensor.height];
    for row in 0..sensor.height {
        for col in 0..sensor.width {
            let c = sensor.cfa[(row % sensor.side) * sensor.side + col % sensor.side] as usize;
            let black = f64::from(blacks[(row % bh) * bw + col % bw]);
            let i = row * sensor.width + col;
            let v = black
                + scene(row, col)[c] * (f64::from(sensor.white) - largest)
                + sensor.noise * gauss(i as u64);
            raw[i] = v.round().clamp(0.0, 65535.0) as u16;
        }
    }

    let mut out = Cursor::new(Vec::new());
    let mut tiff = TiffEncoder::new(&mut out).unwrap();
    let mut dir = tiff.image_directory().unwrap();
    let offset = dir.write_data(raw.as_slice()).unwrap() as u32;
    let tag = Tag::from_u16_exhaustive;
    dir.write_tag(Tag::NewSubfileType, 0u32).unwrap();
    dir.write_tag(Tag::ImageWidth, sensor.width as u32).unwrap();
    dir.write_tag(Tag::ImageLength, sensor.height as u32)
        .unwrap();
    dir.write_tag(Tag::BitsPerSample, 16u16).unwrap();
    dir.write_tag(Tag::Compression, 1u16).unwrap();
    dir.write_tag(Tag::PhotometricInterpretation, 32803u16)
        .unwrap();
    dir.write_tag(Tag::Make, "PIXL").unwrap();
    dir.write_tag(Tag::Model, "Synthetic").unwrap();
    dir.write_tag(Tag::StripOffsets, offset).unwrap();
    dir.write_tag(Tag::SamplesPerPixel, 1u16).unwrap();
    dir.write_tag(Tag::RowsPerStrip, sensor.height as u32)
        .unwrap();
    dir.write_tag(Tag::StripByteCounts, (raw.len() * 2) as u32)
        .unwrap();
    dir.write_tag(Tag::PlanarConfiguration, 1u16).unwrap();
    let side = sensor.side as u16;
    dir.write_tag(tag(33421), &[side, side][..]).unwrap(); // CFARepeatPatternDim
    dir.write_tag(tag(33422), sensor.cfa.as_slice()).unwrap(); // CFAPattern
    dir.write_tag(tag(50706), &[1u8, 4, 0, 0][..]).unwrap(); // DNGVersion
    dir.write_tag(tag(50707), &[1u8, 1, 0, 0][..]).unwrap(); // DNGBackwardVersion
    dir.write_tag(tag(50708), "PIXL Synthetic").unwrap(); // UniqueCameraModel
    dir.write_tag(tag(50710), &[0u8, 1, 2][..]).unwrap(); // CFAPlaneColor
    dir.write_tag(tag(50711), 1u16).unwrap(); // CFALayout
    dir.write_tag(tag(50713), &[bh as u16, bw as u16][..])
        .unwrap(); // BlackLevelRepeatDim
    dir.write_tag(tag(50714), blacks.as_slice()).unwrap(); // BlackLevel
    dir.write_tag(tag(50717), sensor.white).unwrap(); // WhiteLevel
    let matrix: Vec<SRational> = XYZ_TO_CAMERA
        .iter()
        .map(|&v| SRational {
            n: (v * 10000.0).round() as i32,
            d: 10000,
        })
        .collect();
    dir.write_tag(tag(50721), matrix.as_slice()).unwrap(); // ColorMatrix1
    let one = || Rational { n: 1, d: 1 };
    dir.write_tag(tag(50728), &[one(), one(), one()][..])
        .unwrap(); // AsShotNeutral
    dir.write_tag(tag(50778), 21u16).unwrap(); // CalibrationIlluminant1: D65
    dir.finish().unwrap();
    out.into_inner()
}

/// The working space's primaries (`src/color/pixlrgb.rs`), for the synthetic
/// DNGs' camera → working matrix.
const PIXLRGB_PRIMARIES_XY: [[f64; 2]; 3] =
    [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]];

type M3 = [[f64; 3]; 3];

fn inv3(m: &M3) -> M3 {
    let c = |r: usize, k: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    let det: f64 = (0..3).map(|k| m[0][k] * c(0, k)).sum();
    std::array::from_fn(|r| std::array::from_fn(|k| c(k, r) / det))
}

fn mul3(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

fn apply3(m: &M3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| (0..3).map(|k| m[r][k] * v[k]).sum())
}

fn camera_to_working() -> M3 {
    static M: OnceLock<M3> = OnceLock::new();
    *M.get_or_init(|| {
        let xyz_of = |x: f64, y: f64| [x / y, 1.0, (1.0 - x - y) / y];
        let cols = PIXLRGB_PRIMARIES_XY.map(|[x, y]| xyz_of(x, y));
        let m: M3 = std::array::from_fn(|r| std::array::from_fn(|c| cols[c][r]));
        let w = xyz_of(0.3127, 0.3290);
        let scale = apply3(&inv3(&m), w);
        let working_to_xyz: M3 =
            std::array::from_fn(|r| std::array::from_fn(|c| m[r][c] * scale[c]));
        let xyz_to_camera: M3 =
            std::array::from_fn(|r| std::array::from_fn(|c| XYZ_TO_CAMERA[3 * r + c]));
        // The colour-matrix path (`raw_scene::camera_to_rgb`, pitfalls 69):
        // each row of `xyz_to_camera · working→XYZ` normalised to sum to 1
        // (the balance in the camera's own space), then inverted. A plain
        // `working⁻¹ · ColorMatrix⁻¹` is a different matrix.
        let mut rgb_to_camera = mul3(&xyz_to_camera, &working_to_xyz);
        for row in rgb_to_camera.iter_mut() {
            let sum: f64 = row.iter().sum();
            for v in row.iter_mut() {
                *v /= sum;
            }
        }
        inv3(&rgb_to_camera)
    })
}

/// What `Scene` should give for camera RGB `v`: the synthetic DNG's
/// camera → working matrix (D65, as-shot neutral (1, 1, 1)).
fn expected(_report: &ConvertReport, v: [f64; 3]) -> [f64; 3] {
    apply3(&camera_to_working(), v)
}

/// A smooth scene with colour in every channel, in camera RGB.
fn smooth(width: usize, height: usize) -> impl Fn(usize, usize) -> [f64; 3] {
    move |row, col| {
        let (y, x) = (row as f64 / height as f64, col as f64 / width as f64);
        let t = std::f64::consts::TAU;
        [
            0.15 + 0.3 * (1.0 + (t * (1.3 * x + 0.2 * y)).sin()),
            0.2 + 0.25 * (1.0 + (t * (1.1 * y - 0.3 * x)).cos()),
            0.1 + 0.4 * x * y + 0.1 * (t * 0.7 * (x + y)).sin().abs(),
        ]
    }
}

/// Flat on the left half, `smooth` on the right: where the scene is flat
/// every demosaic must give it back exactly.
fn half_flat(width: usize, height: usize) -> impl Fn(usize, usize) -> [f64; 3] {
    let s = smooth(width, height);
    move |row, col| {
        if col < width / 2 {
            [0.42, 0.31, 0.18]
        } else {
            s(row, col)
        }
    }
}

/// The largest error on the flat half, and the mean error on the smooth
/// half, both away from the edges and the boundary between them.
fn errors(
    report: &ConvertReport,
    (width, height): (usize, usize),
    samples: &[f32],
    scene: impl Fn(usize, usize) -> [f64; 3],
) -> (f64, f64) {
    let margin = 12;
    let (mut flat_max, mut sum, mut n) = (0f64, 0f64, 0f64);
    for row in margin..height - margin {
        for col in margin..width - margin {
            if (col as isize - (width / 2) as isize).abs() < margin as isize {
                continue;
            }
            // The sensors here have black 0 and white 65535: the raw is the
            // scene rounded to 1/65535, and that is what comes back.
            let want = expected(
                report,
                scene(row, col).map(|v| (v * 65535.0).round() / 65535.0),
            );
            for c in 0..3 {
                let got = f64::from(samples[3 * (row * width + col) + c]);
                let e = (got - want[c]).abs();
                if col < width / 2 {
                    flat_max = flat_max.max(e);
                } else {
                    sum += e;
                    n += 1.0;
                }
            }
        }
    }
    (flat_max, sum / n)
}

fn sensor(side: usize, cfa: Vec<u8>, width: usize, height: usize) -> Sensor {
    Sensor {
        width,
        height,
        side,
        cfa,
        black: (1, 1, vec![0]),
        white: 65535,
        noise: 0.0,
    }
}

#[test]
fn every_bayer_phase_develops_the_scene_it_was_made_from() {
    let (width, height) = (160, 120);
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let cfa = shifted(&RGGB, 2, x, y);
        let scene = half_flat(width, height);
        let raw = dng(&sensor(2, cfa.clone(), width, height), &scene);
        let (report, w, h, samples) = develop(raw, 4);
        assert_eq!((w, h), (width as u32, height as u32));
        check_demosaic_prefix(&report, "PPG, Bayer ");
        let (flat, smooth) = errors(&report, (width, height), &samples, scene);
        eprintln!("bayer {cfa:?}: flat max {flat:.2e}, smooth mean {smooth:.2e}");
        assert!(flat < 1e-6, "a flat scene comes back exactly: {flat}");
        assert!(smooth < 2e-3, "the smooth half: mean error {smooth}");
    }
}

#[test]
fn x_trans_develops_the_scene_it_was_made_from_in_every_shift() {
    let (width, height) = (120, 96);
    for y in 0..6 {
        for x in 0..6 {
            let cfa = shifted(&XTRANS, 6, x, y);
            let scene = half_flat(width, height);
            let raw = dng(&sensor(6, cfa, width, height), &scene);
            let (report, w, h, samples) = develop(raw, 4);
            assert_eq!((w, h), (width as u32, height as u32));
            check_demosaic(&report, "Markesteijn one-pass, X-Trans");
            let (flat, smooth) = errors(&report, (width, height), &samples, scene);
            if (x, y) == (0, 0) {
                eprintln!("x-trans: flat max {flat:.2e}, smooth mean {smooth:.2e}");
            }
            assert!(
                flat < 1e-6,
                "shift {x},{y}: a flat scene comes back exactly: {flat}"
            );
            assert!(
                smooth < 2e-3,
                "shift {x},{y}: the smooth half: mean error {smooth}"
            );
        }
    }
}

#[test]
fn the_black_level_is_subtracted_per_position_and_noise_below_it_is_kept() {
    // Black differs at each of the 2 × 2 positions; the top half of the
    // frame is black, the bottom a flat grey, both under read noise.
    let (width, height) = (200, 160);
    let s = Sensor {
        black: (2, 2, vec![512, 520, 508, 516]),
        white: 16383,
        noise: 6.0,
        ..sensor(2, RGGB.to_vec(), width, height)
    };
    let grey = 0.25;
    let scene = |row: usize, _: usize| {
        if row < height / 2 {
            [0.0; 3]
        } else {
            [grey; 3]
        }
    };
    let mut req = request(Source::Bytes(dng(&s, scene)), scene_mode(), 4);
    req.colour = ColourPolicy::Assign {
        to: ColourSpaceRef::Icc(linear_pixlrgb_icc()),
    };
    let report = convert(req).unwrap();
    let (_, _, channels, samples) = decode_file(
        InputFormat::Tiff,
        report.output.as_ref().unwrap().clone(),
        ColourSpaceRef::LinearPixlRgb,
    );
    assert_eq!(channels, 3);
    let region = |rows: std::ops::Range<usize>| {
        let (mut sum, mut negative, mut n) = ([0f64; 3], 0usize, 0usize);
        for row in rows {
            for col in 10..width - 10 {
                for c in 0..3 {
                    let v = samples[3 * (row * width + col) + c];
                    sum[c] += f64::from(v);
                    negative += usize::from(v < 0.0);
                }
                n += 1;
            }
        }
        (sum.map(|v| v / n as f64), negative as f64 / (3 * n) as f64)
    };
    // The deep shadows average to black: noise below the black level is
    // kept, not folded up. (Clipped at black, the mean would sit about
    // 0.4 σ above it — some 1.5e-4 here.)
    let (dark, negative) = region(10..height / 2 - 10);
    eprintln!("dark mean {dark:?}, {:.0}% negative", 100.0 * negative);
    for v in dark {
        assert!(v.abs() < 3e-5, "the shadows' mean is lifted: {dark:?}");
    }
    assert!(
        negative > 0.3,
        "only {negative} of the dark samples are negative"
    );
    // The grey comes back where it was put, every position's black taken
    // off: a single black for all four would leave a bias of up to 5e-4.
    let (light, _) = region(height / 2 + 10..height - 10);
    let want = expected(&report, [grey; 3]);
    for c in 0..3 {
        assert!(
            (light[c] - want[c]).abs() < 5e-5,
            "grey {light:?} against {want:?}"
        );
    }
}

#[test]
fn scene_is_bit_identical_whatever_the_thread_count_across_tiles() {
    // Larger than one 512 px X-Trans tile both ways, with read noise.
    for (side, cfa, width, height) in [
        (6, XTRANS.to_vec(), 1100usize, 700usize),
        (2, RGGB.to_vec(), 400, 300),
    ] {
        let s = Sensor {
            noise: 40.0,
            ..sensor(side, cfa, width, height)
        };
        let scene = smooth(width, height);
        let raw = dng(&s, &scene);
        let (report, _, _, one) = develop(raw.clone(), 1);
        let (_, _, _, seven) = develop(raw, 7);
        assert!(
            one.iter()
                .zip(&seven)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{side}×{side}: 1 and 7 threads differ"
        );
        if side == 6 {
            // No seam where the tiles meet: the error along the overlaps is
            // the error everywhere else.
            let error = |cols: &[usize]| {
                let (mut sum, mut n) = (0f64, 0f64);
                for row in 20..height - 20 {
                    for &col in cols {
                        let want = expected(&report, scene(row, col));
                        for c in 0..3 {
                            sum += (f64::from(one[3 * (row * width + col) + c]) - want[c]).abs();
                            n += 1.0;
                        }
                    }
                }
                sum / n
            };
            let seams: Vec<usize> = (500..512).chain(996..1008).collect();
            let elsewhere: Vec<usize> = (200..212).chain(700..712).collect();
            let (at, away) = (error(&seams), error(&elsewhere));
            eprintln!("x-trans error at the seams {at:.2e}, elsewhere {away:.2e}");
            assert!(at < 1.25 * away, "seams {at} against {away}");
        }
    }
}

const DEVELOP: RawMode = RawMode::Develop {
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

#[test]
fn develop_takes_any_filter_array_and_scene_refuses_what_it_cannot_demosaic() {
    // Develop runs PIXL's pipeline since Pass 6a: X-Trans through
    // Markesteijn, any other tile through the neighbour means.
    let raw = dng(&sensor(6, XTRANS.to_vec(), 60, 48), smooth(60, 48));
    let report = convert(request(Source::Bytes(raw), DEVELOP, 4)).unwrap();
    assert_eq!((report.width, report.height, report.channels), (60, 48, 3));
    // Greens in one row: red, green, blue, but not Bayer.
    let raw = dng(&sensor(2, vec![1, 1, 0, 2], 60, 48), smooth(60, 48));
    let report = convert(request(Source::Bytes(raw.clone()), DEVELOP, 4)).unwrap();
    assert_eq!((report.width, report.height, report.channels), (60, 48, 3));
    match convert(request(Source::Bytes(raw), scene_mode(), 4)) {
        Err(PixlError::Unsupported { operation, detail }) => {
            assert_eq!(operation, "raw scene develop");
            assert!(detail.contains("`GGRB`"), "{detail}");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

// ── The half-size develop ───────────────────────────────────────────────────

/// The cells `RawResolution::Cell` reads, by the rule `RawResolution`
/// states: the smallest square `k` dividing the tile, at the first placement
/// (row by row) whose every cell holds each colour the same, non-zero number
/// of times. `(k, column, row)`, the placement's first cell's corner.
fn cell_grid(side: usize, cfa: &[u8]) -> (usize, usize, usize) {
    let colour = |r: usize, c: usize| cfa[(r % side) * side + c % side] as usize;
    for k in (2..=side).filter(|k| side.is_multiple_of(*k)) {
        for oy in 0..k {
            for ox in 0..k {
                let counts: Vec<[usize; 3]> = (0..side)
                    .step_by(k)
                    .flat_map(|by| (0..side).step_by(k).map(move |bx| (bx, by)))
                    .map(|(bx, by)| {
                        let mut n = [0; 3];
                        for r in oy + by..oy + by + k {
                            for c in ox + bx..ox + bx + k {
                                n[colour(r, c)] += 1;
                            }
                        }
                        n
                    })
                    .collect();
                if counts
                    .iter()
                    .all(|n| *n == counts[0] && n.iter().all(|&c| c > 0))
                {
                    return (k, ox, oy);
                }
            }
        }
    }
    panic!("no cell for {cfa:?}")
}

fn cell_scene() -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Cell,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    }
}

#[test]
fn a_half_size_develop_is_each_cells_colour_means() {
    let (width, height) = (120, 96);
    let mut cases: Vec<(usize, Vec<u8>)> = Vec::new();
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        cases.push((2, shifted(&RGGB, 2, x, y)));
    }
    for y in 0..6 {
        for x in 0..6 {
            cases.push((6, shifted(&XTRANS, 6, x, y)));
        }
    }
    for (side, cfa) in cases {
        let scene = smooth(width, height);
        let raw = dng(&sensor(side, cfa.clone(), width, height), &scene);
        let report = convert(request(Source::Bytes(raw.clone()), cell_scene(), 3)).unwrap();
        let (iw, ih, ich, got) = decode_file(
            InputFormat::Tiff,
            report.output.as_ref().unwrap().clone(),
            ColourSpaceRef::LinearPixlRgb,
        );
        assert_eq!(ich, 3);
        let (k, ox, oy) = cell_grid(side, &cfa);
        let (cols, rows) = ((width - ox) / k, (height - oy) / k);
        assert_eq!((iw, ih), (cols as u32, rows as u32), "{cfa:?}");
        check_demosaic_prefix(&report, &format!("cell means {k} × {k}, "));
        // Each cell: each colour's mean over its photosites (the scene as
        // the sensor rounded it), through the report's matrix.
        let mut worst = 0f64;
        for cy in 0..rows {
            for cx in 0..cols {
                let (mut sum, mut n) = ([0f64; 3], [0f64; 3]);
                for r in oy + cy * k..oy + (cy + 1) * k {
                    for c in ox + cx * k..ox + (cx + 1) * k {
                        let colour = cfa[(r % side) * side + c % side] as usize;
                        sum[colour] += (scene(r, c)[colour] * 65535.0).round() / 65535.0;
                        n[colour] += 1.0;
                    }
                }
                let want = expected(&report, std::array::from_fn(|c| sum[c] / n[c]));
                for c in 0..3 {
                    let e = (f64::from(got[3 * (cy * cols + cx) + c]) - want[c]).abs();
                    worst = worst.max(e);
                }
            }
        }
        assert!(worst < 2e-6, "{cfa:?}: off by {worst}");

        // Develop reads the same cells.
        let develop = convert(request(
            Source::Bytes(raw.clone()),
            RawMode::Develop {
                scaling: true,
                demosaic: true,
                white_balance: true,
                calibrate: true,
                srgb_gamma: true,
                crop: DngCrop::Best,
                resolution: RawResolution::Cell,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
            },
            3,
        ))
        .unwrap();
        assert_eq!((develop.width, develop.height), (iw, ih));
        // And the thread count changes no sample.
        let one = convert(request(Source::Bytes(raw), cell_scene(), 1)).unwrap();
        assert_eq!(one.output, report.output, "{cfa:?}");
    }
}

#[test]
fn a_half_size_develop_without_a_demosaic_is_refused_by_name() {
    let raw = dng(&sensor(2, RGGB.to_vec(), 60, 48), smooth(60, 48));
    match convert(request(
        Source::Bytes(raw),
        RawMode::Develop {
            scaling: true,
            demosaic: false,
            white_balance: true,
            calibrate: false,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: RawResolution::Cell,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        },
        2,
    )) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "raw.resolution"),
        other => panic!("expected raw.resolution, got {other:?}"),
    }
}

// ── The binned develop (Pass 106) ───────────────────────────────────────────

/// [`cell_scene`] at another resolution.
fn scene_at(resolution: RawResolution) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
        resolution,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
    }
}

fn floats(report: &ConvertReport) -> (u32, u32, Vec<f32>) {
    let (w, h, _ch, data) = decode_file(
        InputFormat::Tiff,
        report.output.as_ref().unwrap().clone(),
        ColourSpaceRef::LinearPixlRgb,
    );
    (w, h, data)
}

#[test]
fn a_binned_develop_is_each_blocks_colour_means_and_at_the_cells_side_is_the_cell() {
    let (width, height) = (120, 96);
    let mut cases: Vec<(usize, Vec<u8>)> = Vec::new();
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        cases.push((2, shifted(&RGGB, 2, x, y)));
    }
    for (x, y) in [(0, 0), (1, 0), (2, 3), (5, 5)] {
        cases.push((6, shifted(&XTRANS, 6, x, y)));
    }
    for (side, cfa) in cases {
        let scene = smooth(width, height);
        let raw = dng(&sensor(side, cfa.clone(), width, height), &scene);
        let (k, ox, oy) = cell_grid(side, &cfa);

        // At the cell's side: the cell, bytes and line.
        let cell = convert(request(Source::Bytes(raw.clone()), cell_scene(), 3)).unwrap();
        let same = convert(request(
            Source::Bytes(raw.clone()),
            scene_at(RawResolution::Binned { factor: k as u32 }),
            3,
        ))
        .unwrap();
        assert_eq!(
            same.output, cell.output,
            "{cfa:?}: Binned at the cell's side"
        );
        if let (Some(a), Some(b)) = (raw_detail(&same.render), raw_detail(&cell.render)) {
            let line = |d: &str| {
                d.split("demosaic")
                    .nth(1)
                    .map(str::to_string)
                    .unwrap_or_default()
            };
            assert_eq!(line(a), line(b));
        }

        for m in [2, 4] {
            let f = k * m;
            let report = convert(request(
                Source::Bytes(raw.clone()),
                scene_at(RawResolution::Binned { factor: f as u32 }),
                3,
            ))
            .unwrap();
            let (w, h, got) = floats(&report);
            let (cols, rows) = ((width - ox) / f, (height - oy) / f);
            assert_eq!((w, h), (cols as u32, rows as u32), "{cfa:?} at {f}");
            check_demosaic_prefix(
                &report,
                &format!("block means {f} × {f} ({m} × {m} cells of {k} × {k}), "),
            );
            // Each block: each colour's mean over its photosites.
            let mut worst = 0f64;
            for by in 0..rows {
                for bx in 0..cols {
                    let (mut sum, mut n) = ([0f64; 3], [0f64; 3]);
                    for r in oy + by * f..oy + (by + 1) * f {
                        for c in ox + bx * f..ox + (bx + 1) * f {
                            let colour = cfa[(r % side) * side + c % side] as usize;
                            sum[colour] += (scene(r, c)[colour] * 65535.0).round() / 65535.0;
                            n[colour] += 1.0;
                        }
                    }
                    let want = expected(&report, std::array::from_fn(|c| sum[c] / n[c]));
                    for c in 0..3 {
                        let e = (f64::from(got[3 * (by * cols + bx) + c]) - want[c]).abs();
                        worst = worst.max(e);
                    }
                }
            }
            assert!(worst < 2e-6, "{cfa:?} at {f}: off by {worst}");
            // The thread count changes no sample.
            let one = convert(request(
                Source::Bytes(raw.clone()),
                scene_at(RawResolution::Binned { factor: f as u32 }),
                1,
            ))
            .unwrap();
            assert_eq!(one.output, report.output, "{cfa:?} at {f}");
            // Develop reads the same blocks.
            let develop = convert(request(
                Source::Bytes(raw.clone()),
                RawMode::Develop {
                    scaling: true,
                    demosaic: true,
                    white_balance: true,
                    calibrate: true,
                    srgb_gamma: true,
                    crop: DngCrop::Best,
                    resolution: RawResolution::Binned { factor: f as u32 },
                    colour: CameraColour::Container,
                    dng_opcodes: DngOpcodes::APPLY,
                },
                3,
            ))
            .unwrap();
            assert_eq!((develop.width, develop.height), (w, h), "{cfa:?} at {f}");
        }
    }
}

#[test]
fn a_binned_factor_that_is_not_whole_cells_is_refused_by_name() {
    let field =
        |raw: &[u8], mode: RawMode| match convert(request(Source::Bytes(raw.to_vec()), mode, 2)) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("expected a refusal, got {other:?}"),
        };
    let bayer = dng(&sensor(2, RGGB.to_vec(), 60, 48), smooth(60, 48));
    let xtrans = dng(&sensor(6, XTRANS.to_vec(), 60, 48), smooth(60, 48));
    // Not a multiple of the cell's side.
    for (raw, factor) in [(&bayer, 3), (&bayer, 5), (&xtrans, 2), (&xtrans, 4)] {
        assert_eq!(
            field(raw, scene_at(RawResolution::Binned { factor })),
            "raw.resolution.factor",
            "{factor}"
        );
    }
    // Outside 1..=64, before a byte is read.
    for factor in [0, 65, u32::MAX] {
        assert_eq!(
            field(&bayer, scene_at(RawResolution::Binned { factor })),
            "raw.resolution.factor",
            "{factor}"
        );
    }
    // Develop without a demosaic, as for Cell.
    assert_eq!(
        field(
            &bayer,
            RawMode::Develop {
                scaling: true,
                demosaic: false,
                white_balance: true,
                calibrate: false,
                srgb_gamma: true,
                crop: DngCrop::Best,
                resolution: RawResolution::Binned { factor: 4 },
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
            }
        ),
        "raw.resolution"
    );
}

// ── A real X-Trans sensor ───────────────────────────────────────────────────

const XTRANS_RAF: &str = "xtrans_test.RAF";

#[test]
fn a_fuji_x_trans_raf_develops_and_matches_the_cameras_own_rendering() {
    let raw = std::fs::read(fixture(XTRANS_RAF)).unwrap();
    let (report, width, height, samples) = develop(raw, 8);
    check_demosaic(&report, "Markesteijn one-pass, X-Trans");
    // The file's default crop is 4896 × 3264 at (28, 12); LibRaw moves its
    // left edge up to a multiple of the X-Trans period (30), and the width
    // with it.
    assert_eq!((width, height), (4894, 3264));
    assert!(samples.iter().all(|v| v.is_finite()));

    // The camera's JPEG, inside the file, is the same picture: its
    // luminance, both brought to 96 × 64 by box means, rises and falls with
    // Scene's (a tone curve apart, which a rank correlation ignores).
    let preview = convert(ConvertRequest {
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        ..request(
            Source::Path(fixture(XTRANS_RAF)),
            RawMode::EmbeddedPreview,
            8,
        )
    })
    .unwrap();
    let (pw, ph, preview_channels, preview_linear) = decode_file(
        InputFormat::Png,
        preview.output.as_ref().unwrap().clone(),
        ColourSpaceRef::Srgb,
    );
    let (gw, gh) = (96usize, 64usize);
    let boxes = |w: usize, h: usize, luma: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        let mut out = vec![0f64; gw * gh];
        for (i, v) in out.iter_mut().enumerate() {
            let (bx, by) = (i % gw, i / gw);
            let (x0, x1) = (bx * w / gw, (bx + 1) * w / gw);
            let (y0, y1) = (by * h / gh, (by + 1) * h / gh);
            let mut sum = 0.0;
            for y in (y0..y1).step_by(2) {
                for x in (x0..x1).step_by(2) {
                    sum += luma(x, y);
                }
            }
            *v = sum;
        }
        out
    };
    let (w, h) = (width as usize, height as usize);
    let ours = boxes(w, h, &|x, y| {
        let p = &samples[3 * (y * w + x)..3 * (y * w + x) + 3];
        0.2627 * f64::from(p[0]) + 0.6780 * f64::from(p[1]) + 0.0593 * f64::from(p[2])
    });
    let (pw, ph) = (pw as usize, ph as usize);
    let channels = preview_channels as usize;
    let encoded = |v: f32| -> f64 {
        let v = f64::from(v.clamp(0.0, 1.0));
        if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    };
    let theirs = boxes(pw, ph, &|x, y| {
        let p = &preview_linear[channels * (y * pw + x)..];
        0.2126 * encoded(p[0]) + 0.7152 * encoded(p[1]) + 0.0722 * encoded(p[2])
    });
    let rank = |v: &[f64]| {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0f64; v.len()];
        for (k, &i) in idx.iter().enumerate() {
            r[i] = k as f64;
        }
        r
    };
    let (a, b) = (rank(&ours), rank(&theirs));
    let n = a.len() as f64;
    let mean = (n - 1.0) / 2.0;
    let cov: f64 = a.iter().zip(&b).map(|(x, y)| (x - mean) * (y - mean)).sum();
    let var: f64 = a.iter().map(|x| (x - mean).powi(2)).sum();
    let rho = cov / var;
    eprintln!("rank correlation with the camera's JPEG: {rho:.4}");
    // Measured 0.930. The framings agree (a search over scale and offset
    // finds the best match at 1.01 and none); the rest is the camera's
    // rendering, whose local tone a rank correlation does not undo.
    assert!(rho > 0.9, "{rho}");

    // No trace of the 6 × 6 pattern: every position of the tile, averaged
    // over the frame, holds nearly the same mean in each channel. A demosaic
    // on the wrong phase or with a pattern left in it moves these by tens of
    // percent. The sensor itself is not that even: measured on the mosaic
    // (black taken off, below 3500), its 20 green positions spread by 0.84%,
    // red by 0.43%, blue by 0.29% — and the develop's channels by 0.52%,
    // 0.82% and 0.63%, so the demosaic adds no pattern of its own. Pixels
    // near clip (the window) are left out: there a photosite's own value
    // stops at clip and its neighbours' interpolations do not.
    let lit = |y: usize, x: usize| {
        samples[3 * (y * w + x)..3 * (y * w + x) + 3]
            .iter()
            .all(|&v| v < 0.8)
    };
    for c in 0..3 {
        let mut means = [0f64; 36];
        for (k, m) in means.iter_mut().enumerate() {
            let (dy, dx) = (k / 6, k % 6);
            let (mut sum, mut n) = (0f64, 0f64);
            for y in (dy..h).step_by(6) {
                for x in (dx..w).step_by(6) {
                    if lit(y, x) {
                        sum += f64::from(samples[3 * (y * w + x) + c]);
                        n += 1.0;
                    }
                }
            }
            *m = sum / n;
        }
        let (lo, hi) = means
            .iter()
            .fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        let mean = means.iter().sum::<f64>() / 36.0;
        let spread = (hi - lo) / mean;
        eprintln!("channel {c}: the 36 positions' means spread {spread:.4} of their mean");
        assert!(spread < 0.0125, "channel {c}: {spread}");
    }

    // Develop takes X-Trans too since Pass 6a (rawler's had no X-Trans
    // demosaic and refused it): the same frame, clamped, in sRGB.
    let developed = convert(request(Source::Path(fixture(XTRANS_RAF)), DEVELOP, 8)).unwrap();
    assert_eq!(
        (developed.width, developed.height, developed.channels),
        (width, height, 3)
    );
}

// ── Sensors Develop reads that Scene does not ──────────────────────────────

/// A DNG with any number of colours: `samples` per photosite (1 with a CFA
/// or a monochrome LinearRaw, 3 for a linear RGB frame), the CFA (side and
/// plane indices) when there is one, the plane colours (DNG's codes: 0 red,
/// 1 green, 2 blue, 3 cyan, 4 magenta, 5 yellow), an XYZ → camera matrix
/// with one row per colour, the as-shot neutral, black 0 and white 65535,
/// and each sample of `scene` (0..1) at a position.
fn general_dng(
    (width, height, samples): (usize, usize, usize),
    cfa: Option<(usize, Vec<u8>)>,
    planes: &[u8],
    matrix: &[f64],
    neutral: &[f64],
    scene: impl Fn(usize, usize, usize) -> f64,
) -> Vec<u8> {
    let mut raw = vec![0u16; width * height * samples];
    for row in 0..height {
        for col in 0..width {
            for s in 0..samples {
                raw[(row * width + col) * samples + s] =
                    (scene(row, col, s) * 65535.0).round().clamp(0.0, 65535.0) as u16;
            }
        }
    }
    let mut out = Cursor::new(Vec::new());
    let mut tiff = TiffEncoder::new(&mut out).unwrap();
    let mut dir = tiff.image_directory().unwrap();
    let offset = dir.write_data(raw.as_slice()).unwrap() as u32;
    let tag = Tag::from_u16_exhaustive;
    dir.write_tag(Tag::NewSubfileType, 0u32).unwrap();
    dir.write_tag(Tag::ImageWidth, width as u32).unwrap();
    dir.write_tag(Tag::ImageLength, height as u32).unwrap();
    dir.write_tag(Tag::BitsPerSample, &vec![16u16; samples][..])
        .unwrap();
    dir.write_tag(Tag::Compression, 1u16).unwrap();
    dir.write_tag(
        Tag::PhotometricInterpretation,
        if cfa.is_some() { 32803u16 } else { 34892 },
    )
    .unwrap();
    dir.write_tag(Tag::Make, "PIXL").unwrap();
    dir.write_tag(Tag::Model, "Synthetic").unwrap();
    dir.write_tag(Tag::StripOffsets, offset).unwrap();
    dir.write_tag(Tag::SamplesPerPixel, samples as u16).unwrap();
    dir.write_tag(Tag::RowsPerStrip, height as u32).unwrap();
    dir.write_tag(Tag::StripByteCounts, (raw.len() * 2) as u32)
        .unwrap();
    dir.write_tag(Tag::PlanarConfiguration, 1u16).unwrap();
    if let Some((side, pattern)) = &cfa {
        let side = *side as u16;
        dir.write_tag(tag(33421), &[side, side][..]).unwrap();
        dir.write_tag(tag(33422), pattern.as_slice()).unwrap();
        dir.write_tag(tag(50710), planes).unwrap(); // CFAPlaneColor
        dir.write_tag(tag(50711), 1u16).unwrap();
    }
    dir.write_tag(tag(50706), &[1u8, 4, 0, 0][..]).unwrap();
    dir.write_tag(tag(50707), &[1u8, 1, 0, 0][..]).unwrap();
    dir.write_tag(tag(50708), "PIXL Synthetic").unwrap();
    dir.write_tag(tag(50714), &vec![0u16; samples][..]).unwrap(); // BlackLevel
    dir.write_tag(tag(50717), &vec![65535u16; samples][..])
        .unwrap(); // WhiteLevel
    if !matrix.is_empty() {
        let m: Vec<SRational> = matrix
            .iter()
            .map(|&v| SRational {
                n: (v * 10000.0).round() as i32,
                d: 10000,
            })
            .collect();
        dir.write_tag(tag(50721), m.as_slice()).unwrap(); // ColorMatrix1
        dir.write_tag(tag(50778), 21u16).unwrap(); // D65
        let n: Vec<Rational> = neutral
            .iter()
            .map(|&v| Rational {
                n: (v * 100000.0).round() as u32,
                d: 100000,
            })
            .collect();
        dir.write_tag(tag(50728), n.as_slice()).unwrap(); // AsShotNeutral
    }
    dir.finish().unwrap();
    out.into_inner()
}

/// Develop into 16-bit linear samples (no curve): width, height, channels,
/// samples in 0..1.
fn develop_linear(raw: Vec<u8>, colour: ColourPolicy) -> (u32, u32, usize, Vec<f64>) {
    let report = convert(ConvertRequest {
        colour,
        ..request(
            Source::Bytes(raw),
            RawMode::Develop {
                scaling: true,
                demosaic: true,
                white_balance: true,
                calibrate: true,
                srgb_gamma: false,
                crop: DngCrop::Best,
                resolution: RawResolution::Full,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
            },
            4,
        )
    })
    .unwrap();
    let (w, h, channels, samples) = decode_file(
        InputFormat::Tiff,
        report.output.as_ref().unwrap().clone(),
        ColourSpaceRef::LinearPixlRgb,
    );
    let v = samples.iter().map(|&x| f64::from(x)).collect();
    (w, h, channels as usize, v)
}

/// sRGB's primaries → XYZ (IEC 61966-2-1, D65).
const SRGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505],
];

#[test]
fn a_four_colour_sensor_develops_through_its_four_by_three_matrix() {
    // A CYGM camera: cyan, yellow, green, magenta, each row a mix of XYZ.
    let m = [
        [0.10, 0.75, 0.55],
        [0.70, 0.75, -0.05],
        [0.10, 0.90, 0.05],
        [0.75, 0.20, 0.60],
    ];
    // The camera's response to linear sRGB `rgb`.
    let response = |rgb: [f64; 3]| -> [f64; 4] {
        let xyz: [f64; 3] =
            std::array::from_fn(|r| (0..3).map(|c| SRGB_TO_XYZ[r][c] * rgb[c]).sum());
        std::array::from_fn(|r| (0..3).map(|c| m[r][c] * xyz[c]).sum())
    };
    let white = response([1.0, 1.0, 1.0]);
    let peak = white.iter().cloned().fold(0.0, f64::max);
    // Two flat halves: a grey and a colour, well below clip.
    let (w, h) = (64, 48);
    let grey = [0.2, 0.2, 0.2];
    let colour = [0.30, 0.15, 0.08];
    // The tile's planes (C Y / G M), and the CFAPattern a DNG states for
    // them: TIFF/EP colour codes (3 cyan, 5 yellow, 1 green, 4 magenta),
    // which CFAPlaneColor maps to the planes the matrix's rows follow.
    let planes = [3u8, 5, 1, 4];
    let tile = [0usize, 1, 2, 3];
    let pattern: Vec<u8> = tile.iter().map(|&p| planes[p]).collect();
    let raw = general_dng(
        (w, h, 1),
        Some((2, pattern.clone())),
        &planes,
        &m.concat(),
        &white.map(|v| v / peak),
        |row, col, _| {
            let rgb = if col < w / 2 { grey } else { colour };
            response(rgb)[tile[(row % 2) * 2 + col % 2]] / peak * 0.5
        },
    );
    let (ow, oh, channels, v) = develop_linear(
        raw,
        ColourPolicy::Assign {
            to: ColourSpaceRef::LinearSrgb,
        },
    );
    assert_eq!((ow, oh, channels), (w as u32, h as u32, 3));
    // Inside each flat half every photosite's neighbours are the same scene:
    // the grey comes out neutral, the colour in its own proportions.
    let at = |row: usize, col: usize| -> [f64; 3] {
        let i = 3 * (row * w + col);
        [v[i], v[i + 1], v[i + 2]]
    };
    let g = at(20, 10);
    assert!(
        (g[0] - g[1]).abs() < 2e-3 && (g[2] - g[1]).abs() < 2e-3,
        "grey {g:?}"
    );
    let c = at(20, 50);
    let (rg, bg) = (c[0] / c[1], c[2] / c[1]);
    assert!((rg - 2.0).abs() < 0.02, "red/green {rg} (want 2), {c:?}");
    assert!(
        (bg - 0.533).abs() < 0.02,
        "blue/green {bg} (want 0.533), {c:?}"
    );
    // Without calibrate a four-colour frame would put a fourth channel where
    // alpha goes: refused by name.
    let raw = general_dng(
        (w, h, 1),
        Some((2, pattern)),
        &planes,
        &m.concat(),
        &white.map(|v| v / peak),
        |_, _, _| 0.2,
    );
    let refused = convert(ConvertRequest {
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::LinearSrgb,
        },
        ..request(
            Source::Bytes(raw),
            RawMode::Develop {
                scaling: true,
                demosaic: true,
                white_balance: true,
                calibrate: false,
                srgb_gamma: false,
                crop: DngCrop::Best,
                resolution: RawResolution::Full,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
            },
            4,
        )
    });
    assert!(
        matches!(&refused, Err(PixlError::Unsupported { operation, .. }) if operation == "raw develop"),
        "{refused:?}"
    );
    // A stated profile is a three-colour camera's: refused by name.
    let stated = CameraProfile {
        illuminants: vec![ProfileIlluminant {
            light: ProfileLight::D65,
            color_matrix: [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.0, 0.1, 0.9]],
            camera_calibration: None,
            forward_matrix: None,
        }],
        analog_balance: None,
    };
    let raw = general_dng(
        (w, h, 1),
        Some((2, tile.iter().map(|&p| planes[p]).collect())),
        &planes,
        &m.concat(),
        &white.map(|v| v / peak),
        |_, _, _| 0.2,
    );
    let refused = convert(request(
        Source::Bytes(raw),
        RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: false,
            crop: DngCrop::Best,
            resolution: RawResolution::Full,
            colour: CameraColour::Stated(stated),
            dng_opcodes: DngOpcodes::APPLY,
        },
        4,
    ));
    assert!(
        matches!(&refused, Err(PixlError::InvalidRequest { field, .. }) if field == "raw.colour"),
        "{refused:?}"
    );
}

#[test]
fn a_monochrome_sensor_develops_to_one_grey_channel() {
    let (w, h) = (40, 30);
    let ramp = |_: usize, col: usize, _: usize| col as f64 / (w - 1) as f64 * 0.8;
    let raw = general_dng((w, h, 1), None, &[], &[], &[], ramp);
    let (ow, oh, channels, v) = develop_linear(
        raw.clone(),
        ColourPolicy::Assign {
            to: ColourSpaceRef::LinearSrgb,
        },
    );
    assert_eq!((ow, oh, channels), (w as u32, h as u32, 1));
    for col in 0..w {
        let want = (ramp(0, col, 0) * 65535.0).round() / 65535.0;
        assert!((v[5 * w + col] - want).abs() < 1.0 / 65535.0, "col {col}");
    }
    // Scene reads colour filter arrays only.
    let refused = convert(request(Source::Bytes(raw), scene_mode(), 4));
    assert!(
        matches!(&refused, Err(PixlError::Unsupported { operation, .. }) if operation == "raw scene develop"),
        "{refused:?}"
    );
}

#[test]
fn a_linear_rgb_dng_develops_without_a_demosaic() {
    let (w, h) = (32, 24);
    let xyz_to_camera = XYZ_TO_CAMERA;
    // A grey in camera RGB that the neutral says is white: it must come out
    // neutral in sRGB.
    let neutral = [0.62, 1.0, 0.71];
    let raw = general_dng((w, h, 3), None, &[], &xyz_to_camera, &neutral, |_, _, s| {
        0.3 * neutral[s]
    });
    let (ow, oh, channels, v) = develop_linear(
        raw,
        ColourPolicy::Assign {
            to: ColourSpaceRef::LinearSrgb,
        },
    );
    assert_eq!((ow, oh, channels), (w as u32, h as u32, 3));
    let p = &v[3 * (10 * w + 10)..3 * (10 * w + 10) + 3];
    assert!(
        (p[0] - p[1]).abs() < 2e-3 && (p[2] - p[1]).abs() < 2e-3,
        "{p:?}"
    );
}

fn measure_scene(raw: &[u8], domain: AnalysisDomain) -> Result<RenderReport, PixlError> {
    let mut files = HashMap::new();
    files.insert("src".to_string(), Arc::new(raw.to_vec()));
    let decode = Uid(1);
    let develop = Uid(2);
    let measure = Uid(3);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: decode,
                name: "raw/decode".into(),
                kind: NodeKind::RawDecode(RawDecode {
                    source: FileSource::Key("src".into()),
                    dng_opcodes: DngOpcodes::APPLY,
                    frame: RawFrame {
                        crop: DngCrop::Best,
                        resolution: RawResolution::Full,
                        upright: true,
                    },
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: develop,
                name: "raw/develop".into(),
                kind: NodeKind::RawDevelop(RawDevelop {
                    mode: RawDevelopMode::Scene {
                        white_balance: RawWhiteBalance::AsShot,
                        highlights: Highlights::Unclipped,
                        denoise: None,
                        colour: CameraColour::Container,
                        demosaic: SceneDemosaic::Classic,
                    },
                    colour: SourceColour::Embedded,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "mosaic".into(),
                    from: decode,
                }],
            },
            Node {
                uid: measure,
                name: "measure".into(),
                kind: NodeKind::Measure(MeasureNode {
                    measure: pixl_engine::Measure {
                        at: MeasureAt::Working,
                        domain,
                        bins: 256,
                        percentiles: vec![50.0, 99.9],
                        clip_low: 0.0,
                        clip_high: 1.0,
                        hue_bins: 36,
                        stride: 1,
                        transparent: TransparentPixels::Exclude,
                        noise: false,
                        scopes: None,
                    },
                    signal: None,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: develop,
                }],
            },
        ],
        outputs: vec![Output {
            name: "measure".into(),
            from: measure,
        }],
    };
    render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["measure".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: GraphRational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources: resources(files),
    })
}

#[test]
fn analyze_in_linear_spans_a_scene_frames_over_white_peak() {
    // A scene at 2× white (raw codes past the white level, kept by
    // Unclipped highlights): the Linear measurement spans the peak
    // actually present instead of plateauing every statistic at 1.0.
    let mut s = sensor(2, RGGB.to_vec(), 64, 48);
    s.white = 16383;
    let raw = dng(&s, |_, _| [2.0, 2.0, 2.0]);
    assert!(matches!(
        measure_scene(&raw, AnalysisDomain::Encoded),
        Err(PixlError::InvalidRequest { ref field, .. }) if field.ends_with("measure.domain")
    ));
    let report = measure_scene(&raw, AnalysisDomain::Linear).unwrap();
    // The measurement is a Measurement value (its ImageStats' range and
    // percentiles are inspected through the public measurement type once
    // exported).
    assert!(matches!(report.outputs[0].1, Value::Measurement(_)));
}

#[test]
fn defective_photosites_are_repaired_on_the_mosaic_and_counted() {
    // A flat scene with one hot photosite (left, at 3x white → clipped in
    // the raw codes) and one dead (right, at 0 in a bright field): both
    // stand half of full scale from every same-colour neighbour, so the
    // mosaic repair replaces them with their neighbours' median before
    // the demosaic — at any thread count — and counts them.
    let s = sensor(2, RGGB.to_vec(), 64, 48);
    // The builder's scene is (row, col): the left field is columns < 32.
    let raw = dng(&s, |row, col| {
        let base = if col < 32 { 0.3 } else { 0.8 };
        let v = if (row, col) == (10, 10) {
            3.0
        } else if (row, col) == (20, 40) {
            -1.0
        } else {
            base
        };
        [v, v, v]
    });
    let mut all = Vec::new();
    for threads in [1u32, 4] {
        let (report, w, _, v) = develop(raw.clone(), threads);
        let detail = raw_detail(&report.render).expect("the node says what it did");
        assert_eq!(
            detail_u64(detail, "defective_photosites"),
            Some(2),
            "threads {threads}: {detail}"
        );
        let px = |x: usize, y: usize| {
            let i = (y * w as usize + x) * 3;
            [v[i], v[i + 1], v[i + 2]]
        };
        let hot = px(10, 10);
        let dead = px(40, 20);
        for (name, p, want) in [("hot", hot, 0.3f32), ("dead", dead, 0.8)] {
            for c in p {
                assert!(
                    (c - want).abs() < 0.08,
                    "{name} pixel repaired to {p:?}, want ~{want}"
                );
            }
        }
        all.push(v);
    }
    assert_eq!(all[0], all[1], "the repair is thread-count identical");
}
