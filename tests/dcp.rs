//! DNG camera profiles (E21, 0.21.0): a `.dcp` read by
//! `read_camera_profile` and developed as `CameraColour::Dcp`, on a
//! synthetic DNG made here (no fixture).
//!
//! - A DCP with only matrices develops as `Stated` with them, to the bit.
//! - Its tables run after the matrix (an identity table not at all), on
//!   any thread count to the bit, and are reported.
//! - Its tone curve renders an SDR master; where it cannot run it is
//!   refused by field.

use pixl_engine::Rational as GraphRational;
use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Node, NodeKind, Output, Placement, RenderReport, RenderRequest, RenderSpan, Resources,
    Uid, Value, render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use tiff::encoder::{Rational, SRational, TiffEncoder};
use tiff::tags::Tag;

/// An XYZ → camera matrix (a Canon's, at D65), the synthetic DNG's own.
const XYZ_TO_CAMERA: [f64; 9] = [
    0.6446, -0.0366, -0.0864, -0.4436, 1.2204, 0.2513, -0.0952, 0.2496, 0.6348,
];
/// Another, under A, for the profile's second calibration.
const XYZ_TO_CAMERA_A: [f64; 9] = [0.7, -0.1, -0.1, -0.4, 1.25, 0.2, -0.05, 0.3, 0.5];

const RGGB: [u8; 4] = [0, 1, 1, 2];

/// A Bayer DNG of a smooth colourful scene, as-shot neutral (1, 1, 1), no
/// AnalogBalance.
fn dng(width: usize, height: usize) -> Vec<u8> {
    let mut raw = vec![0u16; width * height];
    let t = std::f64::consts::TAU;
    for row in 0..height {
        for col in 0..width {
            let (y, x) = (row as f64 / height as f64, col as f64 / width as f64);
            let scene = [
                0.1 + 0.3 * (1.0 + (t * (1.3 * x + 0.2 * y)).sin()),
                0.15 + 0.25 * (1.0 + (t * (1.1 * y - 0.3 * x)).cos()),
                0.05 + 0.5 * x * y,
            ];
            let c = RGGB[(row % 2) * 2 + col % 2] as usize;
            raw[row * width + col] = (scene[c] * 65535.0).round() as u16;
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
    dir.write_tag(tag(33421), &[2u16, 2][..]).unwrap();
    dir.write_tag(tag(33422), &RGGB[..]).unwrap();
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
    let one = || Rational { n: 1, d: 1 };
    dir.write_tag(tag(50728), &[one(), one(), one()][..])
        .unwrap();
    dir.write_tag(tag(50778), 21u16).unwrap();
    dir.finish().unwrap();
    out.into_inner()
}

fn rows(v: &[f64; 9]) -> [[f64; 3]; 3] {
    [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]]
}

fn camera() -> CameraProfile {
    CameraProfile {
        illuminants: vec![
            ProfileIlluminant {
                light: ProfileLight::A,
                color_matrix: rows(&XYZ_TO_CAMERA_A),
                camera_calibration: None,
                forward_matrix: None,
            },
            ProfileIlluminant {
                light: ProfileLight::D65,
                color_matrix: rows(&XYZ_TO_CAMERA),
                camera_calibration: None,
                forward_matrix: None,
            },
        ],
        analog_balance: None,
    }
}

fn table(entry: [f32; 3], val: u32) -> HueSatTable {
    HueSatTable {
        hue_divisions: 6,
        sat_divisions: 3,
        val_divisions: val,
        entries: vec![entry; (6 * 3 * val) as usize],
    }
}

fn profile() -> DcpProfile {
    DcpProfile {
        name: Some("Synthetic Standard".into()),
        unique_camera_model: Some("PIXL Synthetic".into()),
        calibration_signature: None,
        copyright: None,
        camera: camera(),
        hue_sat_maps: Vec::new(),
        hue_sat_map_encoding: TableEncoding::Linear,
        look_table: None,
        look_table_encoding: TableEncoding::Linear,
        tone_curve: None,
        baseline_exposure_offset: 0.0,
    }
}

fn scene(colour: CameraColour) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::Stated {
            temperature_kelvin: 4500.0,
            tint: 0.0,
        },
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: SceneDemosaic::Classic,
    }
}

fn request(raw: Vec<u8>, mode: RawMode, colour: ColourPolicy, threads: u32) -> ConvertRequest {
    let depth = match mode {
        RawMode::Scene { .. } => Some(Depth::F32),
        _ => None,
    };
    ConvertRequest {
        source: Source::Bytes(raw),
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
        // The ICC kept: a master's output is described only by its profile.
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour,
        raw: Some(mode),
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
    Ok(ConvertReport {
        output: Some(output),
        render: report.render,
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

fn decode_file(input: InputFormat, bytes: Vec<u8>) -> (u32, u32, Vec<f32>) {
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
                colour: SourceColour::Stated {
                    space: ColourSpaceRef::LinearPixlRgb,
                },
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
            img.rgb.cpu().unwrap().to_vec(),
        ),
        other => panic!("not an image: {other:?}"),
    }
}

fn decode_f32_tiff(bytes: Vec<u8>) -> (u32, u32, Vec<u8>, Vec<f32>) {
    let (w, h, f) = decode_file(InputFormat::Tiff, bytes);
    let data = f.iter().flat_map(|v| v.to_ne_bytes()).collect();
    (w, h, data, f)
}

fn raw_detail(report: &RenderReport) -> Option<&str> {
    report
        .nodes
        .iter()
        .find(|n| n.kind == "RawDevelop")
        .and_then(|n| n.detail.as_deref())
}

/// `(changed, pulled)` from the master look node's report line.
fn master_look_counts(report: &RenderReport) -> (u64, u64) {
    let detail = report
        .nodes
        .iter()
        .find(|n| n.kind == "MasterLook")
        .and_then(|n| n.detail.as_deref())
        .unwrap_or("0 pixels changed, 0 pulled back");
    let num = |at: usize| -> u64 {
        detail[..at]
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect::<String>()
            .parse()
            .unwrap_or(0)
    };
    let changed = detail.find(" pixels changed").map(num).unwrap_or(0);
    let pulled = detail.find(" pulled back").map(num).unwrap_or(0);
    (changed, pulled)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let (_, _, f) = decode_file(InputFormat::Tiff, bytes.to_vec());
    f
}

fn master(headroom: bool, look: RawLook) -> ColourPolicy {
    ColourPolicy::Master {
        headroom,
        peak: MasterPeak::Measured,
        ceiling: headroom.then_some(Ceiling::Nits(1000.0)),
        reach: MasterReach::Measured,
        look,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    }
}

/// The output's bytes and the report.
fn develop(mode: RawMode, colour: ColourPolicy, threads: u32) -> (Vec<u8>, ConvertReport) {
    let colour = match colour {
        ColourPolicy::Preserve => ColourPolicy::Assign {
            to: ColourSpaceRef::LinearPixlRgb,
        },
        other => other,
    };
    let report = convert(request(dng(96, 64), mode, colour, threads)).unwrap();
    (report.output.clone().unwrap(), report)
}

#[test]
fn a_dcp_with_only_matrices_develops_as_the_same_matrices_stated() {
    let (stated, _) = develop(
        scene(CameraColour::Stated(camera())),
        ColourPolicy::Preserve,
        3,
    );
    let (dcp, report) = develop(
        scene(CameraColour::Dcp(Box::new(profile()))),
        ColourPolicy::Preserve,
        3,
    );
    assert_eq!(floats(&stated), floats(&dcp));
    let detail = raw_detail(&report.render).expect("the node says what it did");
    assert!(!detail.contains("ProfileHueSatMap"), "{detail}");
    assert!(!detail.contains("ProfileLookTable"), "{detail}");
}

#[test]
fn an_identity_table_is_not_run() {
    let (plain, _) = develop(
        scene(CameraColour::Dcp(Box::new(profile()))),
        ColourPolicy::Preserve,
        2,
    );
    let mut p = profile();
    p.hue_sat_maps = vec![table([0.0, 1.0, 1.0], 1), table([0.0, 1.0, 1.0], 1)];
    p.look_table = Some(table([0.0, 1.0, 1.0], 2));
    p.look_table_encoding = TableEncoding::Srgb;
    let (identity, report) = develop(
        scene(CameraColour::Dcp(Box::new(p))),
        ColourPolicy::Preserve,
        2,
    );
    assert_eq!(floats(&plain), floats(&identity));
    let detail = raw_detail(&report.render).expect("the node says what it did");
    assert!(!detail.contains("ProfileHueSatMap"), "{detail}");
    assert!(!detail.contains("ProfileLookTable"), "{detail}");
}

/// The grade's input (`Inspect::GradeInput`) of an SDR master of the
/// synthetic DNG under `mode`: the developed frame as the master holds it,
/// linear PixlRGB, unclipped, after the DCP's tone curve where it has one.
fn grade_input(mode: RawMode, threads: u32) -> (Vec<f32>, ConvertReport) {
    let report = convert(ConvertRequest {
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        inspect: Some(Inspect::GradeInput),
        ..request(
            dng(96, 64),
            mode,
            master(false, RawLook::Colorimetric),
            threads,
        )
    })
    .unwrap();
    let floats = report
        .render
        .outputs
        .iter()
        .find_map(|(name, value)| match (name.as_str(), value) {
            ("inspect", Value::Image(img)) => Some(img.rgb.cpu().unwrap().to_vec()),
            _ => None,
        })
        .expect("the grade-input inspection output");
    (floats, report)
}

/// PixlRGB's primaries (the working space's), as `src/color/pixlrgb.rs` states.
const PIXLRGB_PRIMARIES_XY: [[f64; 2]; 3] =
    [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]];

/// The reference arithmetic, written out here from DNG 1.7.1 and the
/// engine's stated contract, independently of `src/raw/look.rs`.
mod reference {
    use crate::PIXLRGB_PRIMARIES_XY;
    pub type M3 = [[f64; 3]; 3];

    pub fn mul(a: &M3, b: &M3) -> M3 {
        std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
    }

    pub fn apply(m: &M3, v: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
    }

    pub fn invert(m: &M3) -> M3 {
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let c = |r: usize, k: usize| {
            let (r0, r1) = ((r + 1) % 3, (r + 2) % 3);
            let (k0, k1) = ((k + 1) % 3, (k + 2) % 3);
            m[r0][k0] * m[r1][k1] - m[r0][k1] * m[r1][k0]
        };
        std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
    }

    /// Linear RGB in primaries `p` → XYZ, D65 white at Y = 1.
    fn rgb_to_xyz(p: [[f64; 2]; 3]) -> M3 {
        let col = |xy: [f64; 2]| [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]];
        let (r, g, b) = (col(p[0]), col(p[1]), col(p[2]));
        let w = col([0.3127, 0.3290]);
        let m = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
        let s = apply(&invert(&m), w);
        std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] * s[j]))
    }

    /// Linear PixlRGB → linear ProPhoto D50 (Bradford), and back.
    pub fn to_prophoto() -> (M3, M3) {
        const PROPHOTO_TO_XYZ_D50: M3 = [
            [0.797_674_9, 0.135_191_7, 0.031_353_4],
            [0.288_040_2, 0.711_874_1, 0.000_085_7],
            [0.0, 0.0, 0.825_210_0],
        ];
        const BRADFORD_D65_TO_D50: M3 = [
            [1.047_811_2, 0.022_886_6, -0.050_127_0],
            [0.029_542_4, 0.990_484_4, -0.017_049_1],
            [-0.009_234_5, 0.015_043_6, 0.752_131_6],
        ];
        let to = mul(
            &invert(&PROPHOTO_TO_XYZ_D50),
            &mul(&BRADFORD_D65_TO_D50, &rgb_to_xyz(PIXLRGB_PRIMARIES_XY)),
        );
        (to, invert(&to))
    }

    pub fn srgb(v: f64) -> f64 {
        if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    }

    pub fn srgb_inv(e: f64) -> f64 {
        if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    }

    fn hsv(c: [f64; 3]) -> (f64, f64, f64) {
        let [r, g, b] = c;
        let max = r.max(g).max(b);
        let d = max - r.min(g).min(b);
        if max <= 0.0 || d <= 0.0 {
            return (0.0, 0.0, max);
        }
        let h = if max == r {
            ((g - b) / d).rem_euclid(6.0)
        } else if max == g {
            (b - r) / d + 2.0
        } else {
            (r - g) / d + 4.0
        };
        (h * 60.0, d / max, max)
    }

    fn rgb(h: f64, s: f64, v: f64) -> [f64; 3] {
        let h = h.rem_euclid(360.0) / 60.0;
        let i = h.floor();
        let f = h - i;
        let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
        match i as u32 {
            0 => [v, t, p],
            1 => [q, v, p],
            2 => [p, v, t],
            3 => [p, q, v],
            4 => [t, p, v],
            _ => [v, p, q],
        }
    }

    /// One ProPhoto colour through a table whose every entry is `e` (hue
    /// shift, saturation scale, value scale), DNG's way, its value axis in
    /// sRGB's encoding when `srgb_value`; a colour with a channel below 0
    /// takes the change made to its clamped part.
    pub fn flat_table(c: [f64; 3], e: [f64; 3], srgb_value: bool) -> [f64; 3] {
        let clamped = c.map(|v| v.max(0.0));
        let (h, s, v) = hsv(clamped);
        if v <= 0.0 {
            return c;
        }
        let v2 = if srgb_value {
            srgb_inv(srgb(v) * e[2])
        } else {
            v * e[2]
        };
        let looked = rgb(h + e[0], (s * e[1]).clamp(0.0, 1.0), v2);
        [0, 1, 2].map(|k| c[k] + (looked[k] - clamped[k]))
    }

    /// A piecewise-linear curve through `points`, on `0..=1`.
    fn eval(points: &[[f32; 2]], x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        for w in points.windows(2) {
            let (a, b) = (w[0].map(f64::from), w[1].map(f64::from));
            if x <= b[0] {
                return a[1] + (x - a[0]) / (b[0] - a[0]) * (b[1] - a[1]);
            }
        }
        f64::from(points[points.len() - 1][1])
    }

    /// DNG's RGB tone on the colour clamped to `0..=1`, only its change
    /// added to the colour as it was.
    pub fn tone(c: [f64; 3], points: &[[f32; 2]]) -> [f64; 3] {
        let cl = c.map(|v| v.clamp(0.0, 1.0));
        let mut idx = [0usize, 1, 2];
        idx.sort_by(|&a, &b| cl[b].total_cmp(&cl[a]));
        let (hi, mid, lo) = (cl[idx[0]], cl[idx[1]], cl[idx[2]]);
        let (h2, l2) = (eval(points, hi), eval(points, lo));
        let m2 = if hi > lo {
            l2 + (h2 - l2) * (mid - lo) / (hi - lo)
        } else {
            h2
        };
        let mut t = [0.0; 3];
        t[idx[0]] = h2;
        t[idx[1]] = m2;
        t[idx[2]] = l2;
        [0, 1, 2].map(|k| c[k] + (t[k] - cl[k]))
    }

    /// `f` on each linear PixlRGB pixel of `plain`, in ProPhoto, against
    /// `got`: the pixels further apart than float rounding, with the worst.
    pub fn misses(plain: &[f32], got: &[f32], f: &dyn Fn([f64; 3]) -> [f64; 3]) -> (usize, f64) {
        assert_eq!(plain.len(), got.len());
        let (to, from) = to_prophoto();
        let mut misses = 0;
        let mut worst = 0f64;
        for (p, g) in plain.as_chunks::<3>().0.iter().zip(got.as_chunks::<3>().0) {
            let want = apply(&from, f(apply(&to, [p[0], p[1], p[2]].map(f64::from))));
            let mut miss = false;
            for k in 0..3 {
                let d = (f64::from(g[k]) - want[k]).abs();
                worst = worst.max(d);
                if d > 2e-4 + 2e-4 * want[k].abs() {
                    miss = true;
                }
            }
            misses += usize::from(miss);
        }
        (misses, worst)
    }
}

/// Two HueSatMaps that differ (value scale 1.0 under A, 1.2 under D65),
/// developed at 4500 K: every colour takes the blend at the matrices' own
/// weights, which the report prints; the same profile with its
/// calibrations (and their maps) listed the other way round writes the same
/// bits; and any thread count does.
#[test]
fn two_hue_sat_maps_are_weighted_at_the_white_by_the_matrices_weights() {
    let (plain, _) = grade_input(scene(CameraColour::Dcp(Box::new(profile()))), 3);
    let mut p = profile();
    p.hue_sat_maps = vec![table([0.0, 1.0, 1.0], 1), table([0.0, 1.0, 1.2], 1)];
    let (got, report) = grade_input(scene(CameraColour::Dcp(Box::new(p.clone()))), 3);

    // The weights: the DNG inverse-temperature weights between A (2850 K)
    // and D65 (6500 K) at 4500 K.
    let (t_a, t_d) = (2850.0_f64, 6500.0_f64);
    let g = (1.0 / 4500.0 - 1.0 / t_d) / (1.0 / t_a - 1.0 / t_d);
    let (w_a, w_d) = (g, 1.0 - g);
    assert!(
        w_a > 0.1 && w_d > 0.1,
        "4500 K lies between the lights: {w_a} {w_d}"
    );
    let line = raw_detail(&report.render).expect("the node says what it did");
    for (w, i) in [(w_a, 0), (w_d, 1)] {
        let named = format!("{w:.3} on illuminants[{i}]");
        assert!(line.contains(&named), "{named} not in {line}");
    }

    let scale = w_a * 1.0 + w_d * 1.2;
    let (misses, worst) = reference::misses(&plain, &got, &|c| {
        reference::flat_table(c, [0.0, 1.0, scale], false)
    });
    assert_eq!(misses, 0, "worst {worst}");

    // Listed the other way round, calibrations and maps together.
    let mut q = p.clone();
    q.camera.illuminants.reverse();
    q.hue_sat_maps.reverse();
    let (swapped, _) = grade_input(scene(CameraColour::Dcp(Box::new(q))), 3);
    assert!(
        bits(&swapped) == bits(&got),
        "the order the file lists them in moved a sample"
    );

    // Any thread count, to the bit.
    let (many, _) = grade_input(scene(CameraColour::Dcp(Box::new(p))), 7);
    assert!(bits(&many) == bits(&got), "the thread count moved a sample");
}

/// A HueSatMap that turns hue and lowers saturation (linear value), then a
/// LookTable that turns hue back a little and lifts saturation and value in
/// sRGB's encoding: every colour is the two flat tables, in that order, in
/// ProPhoto; and the report names both.
#[test]
fn a_hue_sat_map_then_a_look_table_in_srgb_encoding_move_every_colour_as_dng_does() {
    let (plain, _) = grade_input(scene(CameraColour::Dcp(Box::new(profile()))), 2);
    let (hs, lt) = ([20.0f32, 0.8, 1.0], [-10.0f32, 1.1, 1.15]);
    let mut p = profile();
    p.hue_sat_maps = vec![table(hs, 1)];
    p.hue_sat_map_encoding = TableEncoding::Linear;
    p.look_table = Some(table(lt, 2));
    p.look_table_encoding = TableEncoding::Srgb;
    let (got, report) = grade_input(scene(CameraColour::Dcp(Box::new(p))), 2);
    let line = raw_detail(&report.render).expect("the node says what it did");
    assert!(
        line.contains("ProfileHueSatMap 6×3×1 (Linear) at every white"),
        "{line}"
    );
    assert!(
        line.contains("then ProfileLookTable 6×3×2 (Srgb)"),
        "{line}"
    );
    let (misses, worst) = reference::misses(&plain, &got, &|c| {
        let c = reference::flat_table(c, hs.map(f64::from), false);
        reference::flat_table(c, lt.map(f64::from), true)
    });
    assert_eq!(misses, 0, "worst {worst}");
    // It moved the picture: hue turned, not only scaled.
    assert!(bits(&plain) != bits(&got));
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The tone curve renders an SDR master: every colour of the master is
/// DNG's RGB tone on its clamped part, only the change added (the guard
/// may pull the few the curve pushed out of the visible range, and says how
/// many); any thread count writes the same bytes; a region is the full
/// render cut; and the report names it.
#[test]
fn a_tone_curve_renders_an_sdr_master() {
    let curve = vec![[0.0, 0.0], [0.25, 0.35], [1.0, 1.0]];
    let mut p = profile();
    p.tone_curve = Some(curve.clone());
    let toned = scene(CameraColour::Dcp(Box::new(p)));

    // The master, at the curve, against the reference.
    let (plain, _) = grade_input(scene(CameraColour::Dcp(Box::new(profile()))), 2);
    let (got, _) = grade_input(toned.clone(), 2);
    let (one, report) = develop(toned.clone(), master(false, RawLook::Colorimetric), 1);
    assert!(
        report.render.nodes.iter().any(|n| n.kind == "MasterLook"),
        "the DCP's tone curve is the master look"
    );
    let (changed, pulled) = master_look_counts(&report.render);
    assert!(changed > 0, "the look changed pixels");
    let (misses, worst) = reference::misses(&plain, &got, &|c| reference::tone(c, &curve));
    assert!(
        misses as u64 <= pulled,
        "{misses} pixels off the curve (worst {worst}), {pulled} guarded"
    );

    // Any thread count, to the byte.
    let (many, _) = develop(toned.clone(), master(false, RawLook::Colorimetric), 7);
    assert!(one == many, "the thread count moved a sample");

    // A region is that render cut (with the master's peak and reach stated
    // explicitly so the plan is the same for both areas).
    let stated = ColourPolicy::Master {
        headroom: false,
        peak: MasterPeak::Nits(203.0),
        ceiling: None,
        reach: MasterReach::Stated(1.0),
        look: RawLook::Colorimetric,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    };
    let (full, _) = develop(toned.clone(), stated.clone(), 3);
    let (x, y, w, h) = (21u32, 9u32, 40u32, 30u32);
    let region = convert(ConvertRequest {
        region: Some(Region {
            x,
            y,
            width: w,
            height: h,
            margin: 0,
        }),
        ..request(dng(96, 64), toned, stated, 3)
    })
    .unwrap();
    let (fw, _fh, _fd, full_f) = decode_f32_tiff(full);
    let (rw, rh, _rd, region_f) = decode_f32_tiff(region.output.as_ref().unwrap().clone());
    assert_eq!((rw, rh), (w, h));
    let px = 3usize;
    let mut cut = Vec::new();
    for row in y..y + h {
        let start = (row * fw + x) as usize * px;
        cut.extend_from_slice(&full_f[start..start + w as usize * px]);
    }
    assert!(region_f == cut, "the region is not the full render cut");
}

#[test]
fn a_dcp_is_refused_by_field_where_it_cannot_run() {
    let field = |r: Result<ConvertReport, PixlError>| match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("{other:?}"),
    };
    let mut curve = profile();
    curve.tone_curve = Some(vec![[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]]);
    let dcp = |p: &DcpProfile| CameraColour::Dcp(Box::new(p.clone()));
    // Outside a master.
    assert_eq!(
        field(convert(request(
            dng(16, 16),
            scene(dcp(&curve)),
            ColourPolicy::Preserve,
            1
        ))),
        "raw.colour.tone_curve"
    );
    // On an HDR master.
    assert_eq!(
        field(convert(request(
            dng(16, 16),
            scene(dcp(&curve)),
            master(true, RawLook::Colorimetric),
            1
        ))),
        "raw.colour.tone_curve"
    );
    // Beside PIXL's look.
    assert_eq!(
        field(convert(request(
            dng(16, 16),
            scene(dcp(&curve)),
            master(false, RawLook::Pixl { version: 2 }),
            1
        ))),
        "colour.look"
    );
    // Tables under Develop.
    let mut tables = profile();
    tables.hue_sat_maps = vec![table([1.0, 1.0, 1.0], 1)];
    let develop = RawMode::Develop {
        scaling: true,
        demosaic: true,
        white_balance: true,
        calibrate: true,
        srgb_gamma: false,
        crop: DngCrop::Best,
        resolution: RawResolution::Full,
        colour: dcp(&tables),
        dng_opcodes: DngOpcodes::APPLY,
    };
    assert_eq!(
        field(convert(request(
            dng(16, 16),
            develop,
            ColourPolicy::Preserve,
            1
        ))),
        "raw.colour"
    );
    // A malformed table, by its own field.
    let mut bad = profile();
    bad.hue_sat_maps = vec![table([0.0, 1.0, 1.0], 1)];
    bad.hue_sat_maps[0].entries.pop();
    assert_eq!(
        field(convert(request(
            dng(16, 16),
            scene(dcp(&bad)),
            ColourPolicy::Preserve,
            1
        ))),
        "raw.colour.hue_sat_maps[0]"
    );
}

/// A `.dcp` written here, read by `read_camera_profile`, develops as the
/// profile it holds.
#[test]
fn a_dcp_file_reads_into_the_profile_it_holds() {
    let file = write_dcp(&profile_with_curve());
    let read = read_camera_profile(file).unwrap();
    let want = profile_with_curve();
    assert_eq!(read.name, want.name);
    assert_eq!(read.unique_camera_model, want.unique_camera_model);
    assert_eq!(read.camera, want.camera);
    assert_eq!(read.tone_curve, want.tone_curve);
    assert_eq!(read.hue_sat_maps, want.hue_sat_maps);
    // Read back for the host to add (PIXL does not apply it).
    assert_eq!(read.baseline_exposure_offset, want.baseline_exposure_offset);
}

fn profile_with_curve() -> DcpProfile {
    let mut p = profile();
    p.hue_sat_maps = vec![table([1.5, 0.9, 1.0], 1), table([-1.5, 1.1, 1.0], 1)];
    p.tone_curve = Some(vec![[0.0, 0.0], [0.5, 0.625], [1.0, 1.0]]);
    p.baseline_exposure_offset = -0.35;
    p
}

/// A little-endian `IIRC` file of `p`'s matrices (as SRATIONAL over
/// 10 000, which the constants here are exact in), lights, HueSatMaps and
/// tone curve.
fn write_dcp(p: &DcpProfile) -> Vec<u8> {
    enum V {
        Text(String),
        Short(u16),
        Long(Vec<u32>),
        SRational(Vec<f64>),
        Float(Vec<f32>),
    }
    let light = |l: ProfileLight| match l {
        ProfileLight::A => 17u16,
        ProfileLight::D65 => 21,
        other => panic!("{other:?}"),
    };
    let mut e: Vec<(u16, V)> = vec![
        (50708, V::Text(p.unique_camera_model.clone().unwrap())),
        (50936, V::Text(p.name.clone().unwrap())),
    ];
    for (i, ill) in p.camera.illuminants.iter().enumerate() {
        e.push(([50721, 50722][i], V::SRational(ill.color_matrix.concat())));
        e.push(([50778, 50779][i], V::Short(light(ill.light))));
    }
    if let Some(t) = p.hue_sat_maps.first() {
        e.push((
            50937,
            V::Long(vec![t.hue_divisions, t.sat_divisions, t.val_divisions]),
        ));
        for (i, t) in p.hue_sat_maps.iter().enumerate() {
            e.push(([50938, 50939][i], V::Float(t.entries.concat())));
        }
    }
    if let Some(c) = &p.tone_curve {
        e.push((50940, V::Float(c.concat())));
    }
    if p.baseline_exposure_offset != 0.0 {
        e.push((51109, V::SRational(vec![p.baseline_exposure_offset])));
    }
    e.sort_by_key(|x| x.0);
    let n = e.len();
    let base = 8 + 2 + 12 * n + 4;
    let mut out = b"IIRC".to_vec();
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(n as u16).to_le_bytes());
    let mut data = Vec::new();
    for (tag, v) in &e {
        let (kind, count, bytes): (u16, u32, Vec<u8>) = match v {
            V::Text(s) => {
                let mut b = s.as_bytes().to_vec();
                b.push(0);
                (2, b.len() as u32, b)
            }
            V::Short(s) => (3, 1, s.to_le_bytes().to_vec()),
            V::Long(l) => (
                4,
                l.len() as u32,
                l.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ),
            V::SRational(r) => (
                10,
                r.len() as u32,
                r.iter()
                    .flat_map(|x| {
                        let mut b = ((x * 10_000.0).round() as i32).to_le_bytes().to_vec();
                        b.extend_from_slice(&10_000i32.to_le_bytes());
                        b
                    })
                    .collect(),
            ),
            V::Float(f) => (
                11,
                f.len() as u32,
                f.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ),
        };
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        if bytes.len() <= 4 {
            let mut b = bytes.clone();
            b.resize(4, 0);
            out.extend_from_slice(&b);
        } else {
            out.extend_from_slice(&((base + data.len()) as u32).to_le_bytes());
            data.extend_from_slice(&bytes);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&data);
    out
}
