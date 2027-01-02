//! Pass 107a: `Highlights::Diffused` on sensors made to order (the DNG
//! writer is tests/raw_sensors.rs's), and H0 on a red sofa
//! (a private CR2, gitignored; ignored).
//!
//! - Nothing within 0.90 of clip: `Unclipped`'s bytes.
//! - A blown disc 200 px across (red and green clipped, blue not) in an
//!   orange field comes back orange: its middle's chromaticity within 10% of
//!   the field's distance from neutral. `InpaintOpposed`'s is printed beside.
//! - A disc with every channel clipped comes back neutral.
//! - 1 thread = 7, bit for bit; every Bayer phase and X-Trans shift; Cell
//!   and Binned; a region is the full render, cut.
//!
//! The pixel step's own guarantees (continuous, monotone in every channel,
//! never lowers one) are `raw_scene.rs`'s unit tests.

use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Node, NodeKind, Output, Placement, RenderReport, RenderRequest, RenderSpan, Resources,
    Uid, Value, render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

#[path = "common/dng.rs"]
mod dng;
use dng::{RGGB, XTRANS, dng, shifted};

fn request(source: Source, raw: RawMode, threads: u32, region: Option<Region>) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        encode: Encode::Tiff {
            compression: TiffCompression::None,
        },
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::LinearPixlRgb,
        },
        raw: Some(raw),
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

fn scene(highlights: Highlights, resolution: RawResolution) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights,
        crop: DngCrop::Best,
        denoise: None,
        resolution,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: SceneDemosaic::Classic,
    }
}

struct ConvertReport {
    output: Option<Vec<u8>>,
    render: RenderReport,
}

fn convert(request: ConvertRequest) -> Result<ConvertReport, PixlError> {
    let report = pixl_engine::convert(request)?;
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

fn decode_f32_tiff(bytes: Vec<u8>) -> (u32, u32, Vec<f32>) {
    let mut files = HashMap::new();
    files.insert("src".to_string(), Arc::new(bytes));
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "decode".into(),
            kind: NodeKind::DecodeFile(DecodeFile {
                source: FileSource::Key("src".into()),
                input: InputFormat::Tiff,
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
        scale: Rational { num: 1, den: 1 },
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

fn raw_detail(report: &RenderReport) -> Option<&str> {
    report
        .nodes
        .iter()
        .find(|n| n.kind == "RawDevelop")
        .and_then(|n| n.detail.as_deref())
}

/// A named integer in the develop's report line, when the node states one.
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

struct Render {
    report: ConvertReport,
    width: usize,
    height: usize,
    samples: Vec<f32>,
}

fn develop(raw: &[u8], mode: RawMode, threads: u32, region: Option<Region>) -> Render {
    let report = convert(request(Source::Bytes(raw.to_vec()), mode, threads, region)).unwrap();
    let (width, height, samples) = decode_f32_tiff(report.output.as_ref().unwrap().clone());
    Render {
        report,
        width: width as usize,
        height: height as usize,
        samples,
    }
}

fn bits(r: &Render) -> Vec<u32> {
    r.samples.iter().map(|v| v.to_bits()).collect()
}

// ── A sensor made to order (tests/raw_sensors.rs's) ─────────────────────────

const SIDE: usize = 320;
const ORANGE: [f64; 3] = [0.40, 0.225, 0.075];

/// An orange field with a disc 200 px across `gain` times brighter: at 5
/// red and green clip and blue (0.375) does not; at 15 everything clips.
fn disc(gain: f64) -> impl Fn(usize, usize) -> [f64; 3] {
    move |row, col| {
        let (dx, dy) = (col as f64 - 160.0, row as f64 - 160.0);
        if dx * dx + dy * dy < 100.0 * 100.0 {
            ORANGE.map(|v| v * gain)
        } else {
            ORANGE
        }
    }
}

/// The mean chromaticity (rgb / Σ) of the pixels within `radius` of the
/// frame's centre, or of those beyond `outside` from it.
fn chroma(r: &Render, keep: impl Fn(f64) -> bool) -> [f64; 3] {
    let (cx, cy) = (r.width as f64 / 2.0, r.height as f64 / 2.0);
    let (mut sum, mut n) = ([0f64; 3], 0f64);
    for y in 0..r.height {
        for x in 0..r.width {
            let d = ((x as f64 + 0.5 - cx).powi(2) + (y as f64 + 0.5 - cy).powi(2)).sqrt();
            if keep(d) {
                let p = &r.samples[3 * (y * r.width + x)..3 * (y * r.width + x) + 3];
                let s: f64 = p.iter().map(|&v| f64::from(v)).sum();
                for c in 0..3 {
                    sum[c] += f64::from(p[c]) / s;
                }
                n += 1.0;
            }
        }
    }
    sum.map(|v| v / n)
}

/// How far the disc's middle is from the field's colour, as a share of the
/// field's distance from neutral (L1, on chromaticities).
fn colour_error(r: &Render, scale: f64) -> f64 {
    let middle = chroma(r, |d| d < 50.0 * scale);
    let field = chroma(r, |d| d > 130.0 * scale);
    let l1 = |a: [f64; 3], b: [f64; 3]| (0..3).map(|c| (a[c] - b[c]).abs()).sum::<f64>();
    l1(middle, field) / l1(field, [1.0 / 3.0; 3])
}

#[test]
fn nothing_near_clip_is_unclippeds_bytes() {
    let raw = dng(2, &RGGB, 1, 96, 64, |row, col| {
        [0.2 + 0.006 * col as f64, 0.85 - 0.004 * row as f64, 0.5]
    });
    let full = RawResolution::Full;
    let diffused = develop(&raw, scene(Highlights::Diffused, full), 4, None);
    let unclipped = develop(&raw, scene(Highlights::Unclipped, full), 4, None);
    assert_eq!(bits(&diffused), bits(&unclipped));
    let detail = raw_detail(&diffused.report.render).expect("the node says what it did");
    assert_eq!(detail_u64(detail, "highlight_changes"), Some(0));
}

#[test]
fn a_blown_disc_comes_back_the_colour_around_it_in_every_phase() {
    let raw = |tile: &[u8], side: usize| dng(side, tile, 1, SIDE, SIDE, disc(5.0));
    let mut cases: Vec<(String, Vec<u8>)> = [(0, 0), (1, 0), (0, 1), (1, 1)]
        .iter()
        .map(|&(x, y)| (format!("Bayer {x},{y}"), raw(&shifted(&RGGB, 2, x, y), 2)))
        .collect();
    cases.extend([(0, 0), (1, 2), (3, 5)].iter().map(|&(x, y)| {
        (
            format!("X-Trans {x},{y}"),
            raw(&shifted(&XTRANS, 6, x, y), 6),
        )
    }));
    for (name, raw) in &cases {
        let full = RawResolution::Full;
        let d = develop(raw, scene(Highlights::Diffused, full), 4, None);
        let o = develop(raw, scene(Highlights::InpaintOpposed, full), 4, None);
        let u = develop(raw, scene(Highlights::Unclipped, full), 4, None);
        let (ed, eo, eu) = (
            colour_error(&d, 1.0),
            colour_error(&o, 1.0),
            colour_error(&u, 1.0),
        );
        let changed = raw_detail(&d.report.render)
            .and_then(|x| detail_u64(x, "highlight_changes"))
            .map_or("?".to_string(), |n| n.to_string());
        println!(
            "{name}: the disc's middle off the field's colour by {:.1}% (Diffused), {:.1}% (InpaintOpposed), {:.1}% (Unclipped); Diffused changed {}",
            ed * 100.0,
            eo * 100.0,
            eu * 100.0,
            changed
        );
        assert!(
            ed <= 0.10,
            "{name}: Diffused's middle is {:.1}% off",
            ed * 100.0
        );
    }
}

#[test]
fn a_disc_with_every_channel_clipped_comes_back_neutral() {
    let raw = dng(2, &RGGB, 1, SIDE, SIDE, disc(15.0));
    let d = develop(
        &raw,
        scene(Highlights::Diffused, RawResolution::Full),
        4,
        None,
    );
    // The as-shot neutral is (1, 1, 1), so neutral is the working space's
    // white: equal channels.
    let middle = chroma(&d, |r| r < 50.0);
    let spread = middle.iter().cloned().fold(f64::MIN, f64::max)
        - middle.iter().cloned().fold(f64::MAX, f64::min);
    assert!(spread < 0.01, "the middle's chromaticity {middle:?}");
}

#[test]
fn diffused_is_the_same_at_any_thread_count() {
    for (side, tile) in [(2, RGGB.to_vec()), (6, XTRANS.to_vec())] {
        let raw = dng(side, &tile, 1, SIDE, SIDE, disc(5.0));
        let mode = || scene(Highlights::Diffused, RawResolution::Full);
        let one = develop(&raw, mode(), 1, None);
        let seven = develop(&raw, mode(), 7, None);
        assert_eq!(bits(&one), bits(&seven), "side {side}");
    }
}

#[test]
fn diffused_runs_at_cell_and_binned_sizes() {
    let raw = dng(2, &RGGB, 1, SIDE, SIDE, disc(5.0));
    for (resolution, scale) in [
        (RawResolution::Cell, 0.5),
        (RawResolution::Binned { factor: 4 }, 0.25),
    ] {
        let d = develop(&raw, scene(Highlights::Diffused, resolution), 4, None);
        let e = colour_error(&d, scale);
        println!(
            "{resolution:?}: {}×{}, the middle {:.1}% off",
            d.width,
            d.height,
            e * 100.0
        );
        assert!(
            e <= 0.10,
            "{resolution:?}: the middle is {:.1}% off",
            e * 100.0
        );
    }
}

#[test]
fn a_region_is_the_full_render_cut() {
    let raw = dng(2, &RGGB, 1, SIDE, SIDE, disc(5.0));
    let mode = || scene(Highlights::Diffused, RawResolution::Full);
    let full = develop(&raw, mode(), 4, None);
    let (x, y, w, h) = (90usize, 130usize, 100usize, 60usize);
    let region = develop(
        &raw,
        mode(),
        4,
        Some(Region {
            x: x as u32,
            y: y as u32,
            width: w as u32,
            height: h as u32,
            margin: 0,
        }),
    );
    assert_eq!((region.width, region.height), (w, h));
    let cut: Vec<u32> = (y..y + h)
        .flat_map(|r| full.samples[3 * (r * full.width + x)..3 * (r * full.width + x + w)].to_vec())
        .map(f32::to_bits)
        .collect();
    assert_eq!(bits(&region), cut);
}

// ── H0: the red sofa ────────────────────────────────────────────────

fn sample(rel: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(".claude/samples")
        .join(rel);
    assert!(p.exists(), "missing {}", p.display());
    p
}

/// 94b's crop (x 4600–5600, y 2300–3300).
const CROP: (usize, usize, usize, usize) = (4600, 2300, 5600, 3300);

fn sofa(highlights: Highlights, threads: u32) -> (Render, f64) {
    let path = sample("2026-10-06-red-sofa/IMG_2344.CR2");
    let mut req = request(
        Source::Path(path.to_string_lossy().into_owned()),
        scene(highlights, RawResolution::Full),
        threads,
        None,
    );
    req.colour = ColourPolicy::ConvertTo {
        to: ColourSpaceRef::LinearSrgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
        gamut: pixl_engine::ConvertGamut::Clip,
    };
    req.encode = Encode::Pixels {
        sample: PixelSample::F32,
    };
    req.pixel = PixelSpec {
        depth: Some(Depth::F32),
        channels: Some(3),
    };
    req.metadata.icc = true;
    let t = std::time::Instant::now();
    let report = convert(req).unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("the sink's report");
    let dims = detail.split_whitespace().find(|w| w.contains('×')).unwrap();
    let mut d = dims.split('×').map(|s| s.parse::<usize>().unwrap());
    let (width, height) = (d.next().unwrap(), d.next().unwrap());
    let samples = bytemuck::cast_slice::<u8, f32>(report.output.as_ref().unwrap()).to_vec();
    (
        Render {
            report,
            width,
            height,
            samples,
        },
        ms,
    )
}

/// H0 (the bar, set before data): K5 ≤ 0.05% on 94b's rule, unchanged. The
/// reference is the same pipeline: Scene `Unclipped` through the same
/// Classic demosaic (PPG on this Canon), into linear sRGB, as the Diffused
/// render; a pixel speckles when its output steps by > 0.1 in a channel to
/// its right or lower neighbour while that reference steps by < 0.03.
/// Printed from the same renders: the share Diffused touched and the time.
/// (The thread count is held by `diffused_is_the_same_at_any_thread_count`;
/// two more 24 MP develops would buy nothing.) (94b's pillow chroma isn't printed: it was OkLab on
/// Develop's knee output, below 1, and isn't comparable with Scene's linear
/// values above it.)
#[test]
#[ignore = "a private RAW, not in the repository: run by hand"]
fn h0_diffused_keeps_the_red_sofa_smooth() {
    let (input, _) = sofa(Highlights::Unclipped, 8);
    let (out, ms) = sofa(Highlights::Diffused, 8);
    let w = input.width;
    assert_eq!((out.width, out.height), (input.width, input.height));
    let px = |r: &Render, i: usize| [r.samples[3 * i], r.samples[3 * i + 1], r.samples[3 * i + 2]];
    let crop: Vec<usize> = (CROP.1..CROP.3)
        .flat_map(|y| (CROP.0..CROP.2).map(move |x| y * w + x))
        .collect();
    let speckle = crop
        .iter()
        .filter(|&&i| {
            [1usize, w].iter().any(|&d| {
                let (a, b, p, q) = (
                    px(&out, i),
                    px(&out, i + d),
                    px(&input, i),
                    px(&input, i + d),
                );
                (0..3).any(|c| (b[c] - a[c]).abs() > 0.1 && (q[c] - p[c]).abs() < 0.03)
            })
        })
        .count();
    let share = 100.0 * speckle as f64 / crop.len() as f64;
    let changed = raw_detail(&out.report.render)
        .and_then(|d| detail_u64(d, "highlight_changes"))
        .unwrap_or(0);
    println!(
        "H0: K5 speckle {share:.3}% of the crop ({speckle} px); Diffused changed {} pixels ({:.2}% of the frame); {ms:.0} ms at 24 MP, 8 threads",
        changed,
        100.0 * changed as f64 / (out.width * out.height) as f64
    );
    assert!(share <= 0.05, "K5: speckle {share:.3}% of the crop");
}
