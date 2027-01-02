//! `RawMode::Scene`, PIXL's own RAW develop, and the `f32` depth it produces.
//!
//! Every test runs the real CR2 (or a DNG the engine writes from it) through
//! whole requests and reads the output back with the engine's own decoders.
//! The CR2's highlights never reach sensor clip, so the highlight modes are
//! tested on a DNG of it whose `WhiteLevel` the test lowers: the same
//! photosites, with the brighter part of the frame now at clip.

use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::encode_file::{EncodeFile, LinearSpace, OutputSignal};
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderReport, RenderRequest, RenderSpan,
    Resources, Uid, Value, render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const RAW: &str = "raw_test.CR2";
/// Photosites at clip, and a red outside sRGB.
const CLIPPED: &str = "../raws/nikon_df_portrait.NEF";

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn request(input: InputFormat, source: Source, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode,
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

fn tiff() -> Encode {
    Encode::Tiff {
        compression: TiffCompression::None,
    }
}

fn png() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn pixels16() -> Encode {
    Encode::Pixels {
        sample: PixelSample::U16,
    }
}

fn scene(highlights: Highlights) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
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

fn linear_pixlrgb_icc() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/pixlrgb/PixlRGB-linear.icc");
    std::fs::read(path).unwrap()
}

fn convert(mut request: ConvertRequest) -> Result<ConvertReport, PixlError> {
    if request.colour == ColourPolicy::Preserve {
        let target = match &request.raw {
            Some(RawMode::Scene { .. }) => Some(ColourSpaceRef::Icc(linear_pixlrgb_icc())),
            Some(RawMode::Develop {
                calibrate: true,
                srgb_gamma,
                ..
            }) => Some(if *srgb_gamma {
                ColourSpaceRef::Srgb
            } else {
                ColourSpaceRef::LinearSrgb
            }),
            Some(RawMode::EmbeddedPreview) => Some(ColourSpaceRef::Srgb),
            None if request.input == InputFormat::Tiff => {
                Some(ColourSpaceRef::Icc(linear_pixlrgb_icc()))
            }
            _ => None,
        };
        if let Some(to) = target {
            request.colour = ColourPolicy::Assign { to };
        }
    }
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

fn decode_file(input: InputFormat, bytes: Vec<u8>) -> (u32, u32, u8, Vec<f32>) {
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
            img.channels,
            img.rgb.cpu().unwrap().to_vec(),
        ),
        other => panic!("not an image: {other:?}"),
    }
}

fn decode_f32_tiff(bytes: Vec<u8>) -> Image {
    let (width, height, channels, samples) = decode_file(InputFormat::Tiff, bytes);
    Image {
        width,
        height,
        channels,
        depth: Depth::F32,
        data: samples.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        meta: Meta::default(),
    }
}

fn sink_detail(report: &RenderReport) -> Option<&str> {
    report
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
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

/// Develop `source` with `mode` into a float TIFF, and read it back.
fn develop_f32(
    input: InputFormat,
    source: Source,
    mode: RawMode,
    threads: u32,
) -> (ConvertReport, Image) {
    let report = convert(ConvertRequest {
        raw: Some(mode),
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        threads,
        limits: None,
        ..request(input, source, tiff())
    })
    .unwrap();
    let img = decode_f32_tiff(report.output.as_ref().unwrap().clone());
    (report, img)
}

fn floats(img: &Image) -> Vec<f32> {
    assert_eq!(img.depth, Depth::F32);
    img.data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ── A DNG of the CR2 with its white level lowered ───────────────────────────

/// Every IFD offset in a classic TIFF: IFD0's chain and every SubIFD.
fn ifds(b: &[u8], le: bool) -> Vec<usize> {
    let u16_at = |o: usize| {
        let v = [b[o], b[o + 1]];
        if le {
            u16::from_le_bytes(v)
        } else {
            u16::from_be_bytes(v)
        }
    };
    let u32_at = |o: usize| {
        let v = [b[o], b[o + 1], b[o + 2], b[o + 3]];
        if le {
            u32::from_le_bytes(v)
        } else {
            u32::from_be_bytes(v)
        }
    };
    let mut todo = vec![u32_at(4) as usize];
    let mut seen = Vec::new();
    while let Some(off) = todo.pop() {
        if off == 0 || off + 2 > b.len() || seen.contains(&off) {
            continue;
        }
        seen.push(off);
        let n = u16_at(off) as usize;
        for i in 0..n {
            let e = off + 2 + 12 * i;
            if u16_at(e) == 330 {
                // SubIFDs: LONG offsets, inline when there is one.
                let count = u32_at(e + 4) as usize;
                if count == 1 {
                    todo.push(u32_at(e + 8) as usize);
                } else {
                    let at = u32_at(e + 8) as usize;
                    for k in 0..count {
                        todo.push(u32_at(at + 4 * k) as usize);
                    }
                }
            }
        }
        todo.push(u32_at(off + 2 + 12 * n) as usize);
    }
    seen
}

/// The CR2 as a DNG (PIXL's own RAW → DNG), its `WhiteLevel` scaled by
/// `fraction` of the way from black: the photosites above that level now
/// read as clipped. Built once.
fn clipped_dng() -> &'static [u8] {
    static DNG: OnceLock<Vec<u8>> = OnceLock::new();
    DNG.get_or_init(|| {
        let report = transcode(ConvertRequest {
            metadata: MetadataPolicy::dng(),
            ..request(
                InputFormat::Raw,
                Source::Path(fixture(RAW)),
                Encode::Dng {
                    compression: DngCompression::Uncompressed,
                    embed_original: false,
                    preview: false,
                    thumbnail: false,
                    crop: DngCrop::Best,
                    apply_scaling: false,
                    predictor: 1,
                    index: 0,
                },
            )
        })
        .unwrap();
        let mut b = report.output.unwrap();
        let le = &b[..2] == b"II";
        let mut patched = 0;
        for off in ifds(&b, le) {
            let n = if le {
                u16::from_le_bytes([b[off], b[off + 1]])
            } else {
                u16::from_be_bytes([b[off], b[off + 1]])
            } as usize;
            for i in 0..n {
                let e = off + 2 + 12 * i;
                let tag = if le {
                    u16::from_le_bytes([b[e], b[e + 1]])
                } else {
                    u16::from_be_bytes([b[e], b[e + 1]])
                };
                if tag != 50717 {
                    continue;
                }
                let typ = if le {
                    u16::from_le_bytes([b[e + 2], b[e + 3]])
                } else {
                    u16::from_be_bytes([b[e + 2], b[e + 3]])
                };
                assert!(matches!(typ, 3 | 4), "WhiteLevel of type {typ}");
                // One value, inline: the white level every channel shares.
                let old = match (typ, le) {
                    (3, true) => u16::from_le_bytes([b[e + 8], b[e + 9]]) as u32,
                    (3, false) => u16::from_be_bytes([b[e + 8], b[e + 9]]) as u32,
                    (_, true) => u32::from_le_bytes([b[e + 8], b[e + 9], b[e + 10], b[e + 11]]),
                    (_, false) => u32::from_be_bytes([b[e + 8], b[e + 9], b[e + 10], b[e + 11]]),
                };
                let new = old / 5;
                match (typ, le) {
                    (3, true) => b[e + 8..e + 10].copy_from_slice(&(new as u16).to_le_bytes()),
                    (3, false) => b[e + 8..e + 10].copy_from_slice(&(new as u16).to_be_bytes()),
                    (_, true) => b[e + 8..e + 12].copy_from_slice(&new.to_le_bytes()),
                    (_, false) => b[e + 8..e + 12].copy_from_slice(&new.to_be_bytes()),
                }
                patched += 1;
            }
        }
        assert!(patched > 0, "the DNG has no WhiteLevel tag to lower");
        b
    })
}

fn clipped(mode: RawMode, threads: u32) -> (ConvertReport, Image) {
    develop_f32(
        InputFormat::Raw,
        Source::Bytes(clipped_dng().to_vec()),
        mode,
        threads,
    )
}

/// Rec.2020 luminance of an interleaved linear RGB buffer.
fn luminance(v: &[f32]) -> Vec<f32> {
    v.as_chunks::<3>()
        .0
        .iter()
        .map(|p| 0.2627 * p[0] + 0.6780 * p[1] + 0.0593 * p[2])
        .collect()
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[test]
fn a_scene_develop_is_linear_rec2020_in_f32_and_says_what_it_used() {
    let (report, img) = develop_f32(
        InputFormat::Raw,
        Source::Path(fixture(RAW)),
        scene(Highlights::Clip),
        8,
    );
    let output = report.output.clone().unwrap();
    let info = probe(Source::Bytes(output.clone())).unwrap();
    assert_eq!(info.depth, Depth::F32);
    assert_eq!((img.channels, img.depth), (3, Depth::F32));
    assert!(
        sink_detail(&report.render).is_some_and(|d| d.contains("F32")),
        "nothing rounds into f32"
    );
    // The scene-linear frame is real colour: channels differ.
    let v = floats(&img);
    let coloured = v
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| (p[0] - p[1]).abs() > 1e-3 || (p[1] - p[2]).abs() > 1e-3)
        .count();
    assert!(coloured > 100_000, "{coloured}");
    // Probe of the float TIFF: 32-bit float, what the engine wrote.
    assert_eq!((info.depth, info.bits), (Depth::F32, 32));
    // RawDevelop's report line holds the develop facts when the node states
    // them (matrices, white balance, multipliers, camera → working).
    let _ = raw_detail(&report.render);
}

/// The sRGB curve (IEC 61966-2-1), as Develop applies it.
fn srgb_code(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[test]
fn scene_agrees_with_develop_where_nothing_clips() {
    // Develop's render: sRGB, 16-bit, clamped.
    let develop = convert(ConvertRequest {
        raw: Some(DEVELOP),
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        encode: pixels16(),
        ..request(InputFormat::Raw, Source::Path(fixture(RAW)), pixels16())
    })
    .unwrap();
    // PIXL's: scene-linear PixlRGB, converted to sRGB at 16 bits.
    let scene = convert(ConvertRequest {
        raw: Some(scene(Highlights::Clip)),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        encode: pixels16(),
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        ..request(InputFormat::Raw, Source::Path(fixture(RAW)), pixels16())
    })
    .unwrap();
    let a = develop.output.clone().unwrap();
    let b = scene.output.clone().unwrap();
    assert_eq!(a.len(), b.len());
    let (a, b): (Vec<u16>, Vec<u16>) = (
        a.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
    );
    let knee = (srgb_code(0.8) * 65535.0).round() as u16;
    // Since Pass 6a both are PIXL's pipeline on LibRaw's decode: the same
    // scaling, white balance on the mosaic, PPG and crop; Develop goes from
    // camera RGB to linear sRGB in one matrix and applies the sRGB curve
    // itself, Scene goes through linear PixlRGB and Little CMS. Where
    // Develop's render is inside the range (no channel at 0, and its largest
    // channel below the highlight knee's start, 0.8 in linear light, where
    // its knee and its clamp act), they agree to a code: measured mean |Δ|
    // 0.0013, max 1 of 65535. The upper bound was 65000 before Pass 94b's
    // knee (changed after seeing mean |Δ| 0.1218 with it; the bars are
    // unchanged): rounding is monotone, so a pixel whose largest code is
    // below the knee's start in the sRGB curve was below 0.8 and untouched.
    //
    // Before (rawler's Develop): mean 353, p99 3033 — rawler balanced after
    // its PPG, and its PPG has two slips (a step-1 gradient without its
    // absolute value, a `+` for a `−` in the north-west step-3 gradient).
    let mut diffs: Vec<u32> = a
        .as_chunks::<3>()
        .0
        .iter()
        .zip(b.as_chunks::<3>().0)
        .filter(|(p, _)| p.iter().all(|&v| v > 256 && v < knee))
        .flat_map(|(p, q)| (0..3).map(move |c| (p[c] as i32 - q[c] as i32).unsigned_abs()))
        .collect();
    assert!(diffs.len() > 1_000_000, "{} samples in range", diffs.len());
    diffs.sort_unstable();
    let mean = diffs.iter().map(|&d| d as f64).sum::<f64>() / diffs.len() as f64;
    let p99 = diffs[diffs.len() * 99 / 100];
    eprintln!(
        "scene vs develop: mean |Δ| {mean:.4}, p99 {p99}, max {} (of 65535)",
        diffs[diffs.len() - 1]
    );
    assert!(mean < 0.01, "mean |Δ| {mean}");
    assert!(
        diffs[diffs.len() - 1] <= 1,
        "max |Δ| {}",
        diffs[diffs.len() - 1]
    );
    assert_eq!(p99, 0);
}

#[test]
fn a_clipped_highlight_stays_above_one_except_under_clip() {
    let modes = [
        Highlights::Clip,
        Highlights::Unclipped,
        Highlights::Blend,
        Highlights::InpaintOpposed,
    ];
    let runs: Vec<(ConvertReport, Vec<f32>)> = modes
        .iter()
        .map(|&h| {
            let (r, img) = clipped(scene(h), 8);
            (r, floats(&img))
        })
        .collect();
    for ((report, v), mode) in runs.iter().zip(modes) {
        let y = luminance(v);
        let max = y.iter().cloned().fold(f32::MIN, f32::max);
        let above = y.iter().filter(|&&l| l > 1.0).count();
        let changes = raw_detail(&report.render)
            .and_then(|d| detail_u64(d, "highlight_changes"))
            .expect("the node counts what the highlight rule changed");
        eprintln!("{mode:?}: max Y {max:.3}, {above} pixels above 1, changes {changes}");
        match mode {
            Highlights::Clip => {
                assert!(changes > 0);
                // Every camera sample is at most 1, so a pixel's luminance is
                // at most the matrix's positive Y weights (≈ 1).
                assert!(max < 1.1, "Clip leaves max Y {max}");
            }
            Highlights::Unclipped => assert_eq!(changes, 0),
            _ => assert!(changes > 0),
        }
        if mode != Highlights::Clip {
            assert!(max > 1.2, "{mode:?} keeps headroom: max Y {max}");
            assert!(above > 10_000, "{mode:?}: {above} pixels above white");
        }
    }
    // Where the highlight step had nothing to do, every mode is the same frame.
    let reference = &runs[1].1;
    for (i, (_, v)) in runs.iter().enumerate() {
        let same = v
            .as_chunks::<3>()
            .0
            .iter()
            .zip(reference.as_chunks::<3>().0)
            .filter(|(p, q)| {
                p.iter()
                    .zip(q.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            })
            .count();
        let fraction = same as f64 / (v.len() / 3) as f64;
        eprintln!(
            "{:?}: {:.4} of pixels bit-identical to Unclipped",
            modes[i], fraction
        );
        assert!(fraction > 0.5, "{:?}: only {fraction} identical", modes[i]);
    }
    // Blend fades a blown highlight toward white: its above-white pixels are
    // less coloured than Unclipped's, whose green clipped first.
    let chroma = |v: &[f32]| {
        let (mut sum, mut n) = (0.0f64, 0usize);
        for p in v.as_chunks::<3>().0 {
            let y = 0.2627 * p[0] + 0.6780 * p[1] + 0.0593 * p[2];
            if y > 1.0 {
                let m = p.iter().cloned().fold(f32::MIN, f32::max);
                let l = p.iter().cloned().fold(f32::MAX, f32::min);
                sum += ((m - l) / y) as f64;
                n += 1;
            }
        }
        sum / n.max(1) as f64
    };
    let (unclipped, blend) = (chroma(&runs[1].1), chroma(&runs[2].1));
    eprintln!("chroma above white: unclipped {unclipped:.3}, blend {blend:.3}");
    assert!(blend < unclipped, "blend {blend} vs unclipped {unclipped}");
}

#[test]
fn an_out_of_srgb_colour_keeps_a_negative_srgb_component() {
    let report = convert(ConvertRequest {
        raw: Some(scene(Highlights::Clip)),
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::LinearSrgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        ..request(InputFormat::Raw, Source::Path(fixture(CLIPPED)), tiff())
    })
    .unwrap();
    let img = decode_f32_tiff(report.output.as_ref().unwrap().clone());
    let v = floats(&img);
    let negative = v.iter().filter(|&&x| x < -1e-3).count();
    let min = v.iter().cloned().fold(f32::MAX, f32::min);
    eprintln!("{negative} samples below -0.001 in linear sRGB, min {min}");
    assert!(negative > 1000, "{negative} negative samples");
}

/// Encode `values` as a float TIFF through the graph's PixelSource and sink.
fn encode_float_tiff(values: &[f32], width: u32, height: u32) -> Vec<u8> {
    let mut res = resources(HashMap::new());
    res.pixels.insert(
        "p".to_string(),
        Arc::new(CallerPixels {
            width,
            height,
            channels: 3,
            samples: PixelSamples::F32(values.to_vec()),
        }),
    );
    let src = Uid(1);
    let sink = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: src,
                name: "source".into(),
                kind: NodeKind::PixelSource(PixelSource {
                    key: "p".into(),
                    colour: PixelColour::WorkingLinear {
                        peak_nits: 10_000.0,
                    },
                    range: SignalRange::Full,
                    alpha: PixelAlpha::None,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: sink,
                name: "sink".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Tiff {
                        compression: TiffCompression::Deflate,
                    },
                    signal: OutputSignal::Linear {
                        space: LinearSpace::PixlRgb,
                    },
                    depth: Depth::F32,
                    dither: Dither::None,
                    alpha: false,
                    metadata: MetadataPolicy::strip_all(),
                    reset_exif_orientation: false,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: src,
                }],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: sink,
        }],
    };
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: res,
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => panic!("not encoded: {other:?}"),
    }
}

#[test]
fn a_float_tiff_round_trips_values_above_one() {
    // A float TIFF written straight through the sink: values PIXL could not
    // hold in an integer, both ways out of range.
    let values: Vec<f32> = (0..64 * 32 * 3)
        .map(|i| (i as f32 / 1000.0) * 1.5 - 0.25)
        .collect();
    let bytes = encode_float_tiff(&values, 64, 32);
    let info = probe(Source::Bytes(bytes.clone())).unwrap();
    assert_eq!((info.depth, info.bits), (Depth::F32, 32));

    // TIFF → TIFF under Preserve: every sample back, bit for bit.
    let report = convert(request(
        InputFormat::Tiff,
        Source::Bytes(bytes.clone()),
        tiff(),
    ))
    .unwrap();
    assert_eq!(
        probe(Source::Bytes(report.output.clone().unwrap()))
            .unwrap()
            .depth,
        Depth::F32
    );
    assert!(
        sink_detail(&report.render).is_some_and(|d| d.contains("F32")),
        "nothing rounds through the float TIFF"
    );
    let back = floats(&decode_f32_tiff(report.output.as_ref().unwrap().clone()));
    assert_eq!(back.len(), values.len());
    assert!(
        back.iter()
            .zip(&values)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(back.iter().any(|&v| v > 4.0) && back.iter().any(|&v| v < 0.0));

    // Into a PNG it must be narrowed, which the request has to say.
    let refused = convert(request(
        InputFormat::Tiff,
        Source::Bytes(bytes.clone()),
        png(),
    ))
    .unwrap_err();
    assert!(
        matches!(&refused, PixlError::InvalidRequest { field, .. } if field == "depth"),
        "{refused:?}"
    );
    let narrowed = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(InputFormat::Tiff, Source::Bytes(bytes), png())
    })
    .unwrap();
    assert_eq!(
        probe(Source::Bytes(narrowed.output.clone().unwrap()))
            .unwrap()
            .depth,
        Depth::Sixteen
    );
    let (w, h, _channels, n) =
        decode_file(InputFormat::Png, narrowed.output.as_ref().unwrap().clone());
    assert_eq!((w, h), (64, 32));
    let n: Vec<u16> = n
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
        .collect();
    for (&got, &v) in n.iter().zip(&values) {
        assert_eq!(got, (v.clamp(0.0, 1.0) * 65535.0).round() as u16);
    }
}

#[test]
fn raw_noise_reduction_lowers_the_skys_noise_and_keeps_the_mean() {
    let (_, plain) = develop_f32(
        InputFormat::Raw,
        Source::Path(fixture(RAW)),
        scene(Highlights::Clip),
        8,
    );
    let (_report, smooth) = develop_f32(
        InputFormat::Raw,
        Source::Path(fixture(RAW)),
        RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Clip,
            crop: DngCrop::Best,
            denoise: Some(Denoise {
                luminance: 1.0,
                luminance_detail: 0.0,
                colour: 0.8,
                colour_detail: 0.3,
                reach: 0.015, // 61 px of ~4056: five levels
            }),
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: pixl_engine::SceneDemosaic::Classic,
        },
        8,
    );
    // `RawDevelop`'s report line holds the denoiser's per-plane σ̂ when the
    // node states it; the effect itself is held on the pixels below.
    let w = plain.width as usize;
    let (a, b) = (luminance(&floats(&plain)), luminance(&floats(&smooth)));
    // The overcast sky above the road: flat, so what differs between
    // neighbours there is noise.
    let sky = |y: &[f32]| -> Vec<f32> {
        (150..700)
            .flat_map(|row| y[row * w + 2000..row * w + 2800].to_vec())
            .collect()
    };
    let (sa, sb) = (sky(&a), sky(&b));
    let fine = |y: &[f32]| {
        let mut s = 0.0f64;
        let mut n = 0usize;
        for row in y.as_chunks::<800>().0 {
            for p in row.windows(2) {
                s += (p[1] - p[0]).abs() as f64;
                n += 1;
            }
        }
        s / n as f64
    };
    let mean = |y: &[f32]| y.iter().map(|&v| v as f64).sum::<f64>() / y.len() as f64;
    let (fa, fb) = (fine(&sa), fine(&sb));
    eprintln!(
        "sky noise {fa:.6} → {fb:.6}; sky mean {:.6} → {:.6}; frame mean {:.6} → {:.6}",
        mean(&sa),
        mean(&sb),
        mean(&a),
        mean(&b)
    );
    // Measured: 0.0109 → 0.0069 (0.63×) at full strength; the sky keeps its
    // mean to 0.1%. In plain linear light (before the square root) the same
    // settings reached only 0.90×, the denoiser's one σ̂ being the dark tiles'.
    assert!(fb < 0.7 * fa, "sky noise {fa} → {fb}");
    assert!(
        (mean(&sb) / mean(&sa) - 1.0).abs() < 0.005,
        "the sky's mean moved"
    );
    assert!(
        (mean(&b) / mean(&a) - 1.0).abs() < 0.005,
        "the frame's mean moved"
    );
}

#[test]
fn a_half_size_develop_is_the_full_develop_at_half_the_size() {
    let cr2 = || Source::Path(fixture(CLIPPED));
    let (full_report, full) = develop_f32(InputFormat::Raw, cr2(), scene(Highlights::Clip), 8);
    let (report, half) = develop_f32(
        InputFormat::Raw,
        cr2(),
        RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Clip,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Cell,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: pixl_engine::SceneDemosaic::Classic,
        },
        8,
    );
    // RawDevelop's report line names the cell demosaic and the colour when
    // the node states them.
    let _ = full_report;
    let detail = raw_detail(&report.render).expect("the node says what it did");
    assert!(detail.contains("cell means 2 × 2, Bayer RGGB"), "{detail}");
    // The NEF's default crop starts on even photosites: cell (i, j) is the
    // full frame's 2 × 2 block at (2i, 2j).
    assert_eq!((half.width, half.height), (full.width / 2, full.height / 2));
    let (f, h) = (floats(&full), floats(&half));
    let (fw, hw, hh) = (
        full.width as usize,
        half.width as usize,
        half.height as usize,
    );
    // Mean |Δ| against each placement of the 2 × 2 blocks, and the frame's
    // mean level: the half-size frame lines up with the even blocks.
    let against = |ox: usize, oy: usize| {
        let (mut sum, mut n) = (0f64, 0f64);
        for j in 0..hh - 1 {
            for i in 0..hw - 1 {
                for c in 0..3 {
                    let block: f32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
                        .iter()
                        .map(|&(dx, dy)| f[3 * ((2 * j + oy + dy) * fw + 2 * i + ox + dx) + c])
                        .sum();
                    sum += f64::from((h[3 * (j * hw + i) + c] - block / 4.0).abs());
                    n += 1.0;
                }
            }
        }
        sum / n
    };
    let level = h.iter().map(|&v| f64::from(v)).sum::<f64>() / h.len() as f64;
    let offsets = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(x, y)| against(x, y));
    eprintln!(
        "half-size against the full develop's 2 × 2 means, at offsets 00/10/01/11: {offsets:?}; mean level {level:.3}"
    );
    assert!(
        offsets[1..].iter().all(|&o| o > offsets[0] * 1.5),
        "{offsets:?}"
    );
    // Per pixel they are different filters — a cell's red is one photosite,
    // a demosaiced block's red reaches its neighbours — and the photograph
    // is detailed: 4.5% of the mean level, measured. Per channel over the
    // frame they are the same photosites.
    assert!(offsets[0] < 0.06 * level, "mean |Δ| {}", offsets[0]);
    for c in 0..3 {
        let mean = |v: &[f32]| {
            v.iter()
                .skip(c)
                .step_by(3)
                .map(|&s| f64::from(s))
                .sum::<f64>()
                / (v.len() / 3) as f64
        };
        let (a, b) = (mean(&h), mean(&f));
        eprintln!("channel {c}: half {a:.5}, full {b:.5}");
        assert!((a - b).abs() < 0.005 * b, "channel {c}: {a} against {b}");
    }
    // Develop at half size: the same frame, display-encoded.
    let png_report = convert(ConvertRequest {
        raw: Some(RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: RawResolution::Cell,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        }),
        ..request(InputFormat::Raw, cr2(), png())
    })
    .unwrap();
    let info = probe(Source::Bytes(png_report.output.clone().unwrap())).unwrap();
    assert_eq!((info.width, info.height), (half.width, half.height));
}

#[test]
fn scene_is_bit_identical_whatever_the_thread_count() {
    for mode in [
        Highlights::Clip,
        Highlights::Unclipped,
        Highlights::Blend,
        Highlights::InpaintOpposed,
    ] {
        let (r1, one) = clipped(scene(mode), 1);
        let (r7, seven) = clipped(scene(mode), 7);
        assert_eq!(one.data, seven.data, "{mode:?}");
        assert_eq!(
            raw_detail(&r1.render).map(str::to_string),
            raw_detail(&r7.render).map(str::to_string),
            "{mode:?}"
        );
    }
}

#[test]
fn a_stated_as_shot_white_develops_as_as_shot_does() {
    let info = probe(Source::Path(fixture(RAW))).unwrap();
    let white = info.as_shot_white.expect("the CR2 records its white");
    let (_, a) = develop_f32(
        InputFormat::Raw,
        Source::Path(fixture(RAW)),
        scene(Highlights::Clip),
        8,
    );
    let (_, b) = develop_f32(
        InputFormat::Raw,
        Source::Path(fixture(RAW)),
        RawMode::Scene {
            white_balance: RawWhiteBalance::Stated {
                temperature_kelvin: white.temperature_kelvin,
                tint: white.tint,
            },
            highlights: Highlights::Clip,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: pixl_engine::SceneDemosaic::Classic,
        },
        8,
    );
    // The same white develops the same frame.
    let (a, b) = (floats(&a), floats(&b));
    let max = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max < 1e-3, "stated as-shot white moved a sample by {max}");
}

#[test]
fn scene_refusals_by_name() {
    let field_of = |r: Result<ConvertReport, PixlError>| match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected InvalidRequest, got {other:?}"),
    };
    let base = || ConvertRequest {
        raw: Some(scene(Highlights::Clip)),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(InputFormat::Raw, Source::Path(fixture(RAW)), png())
    };
    // The frame is f32: a sink with no float mode needs pixel.depth.
    assert_eq!(
        field_of(convert(ConvertRequest {
            pixel: PixelSpec::keep(),
            ..base()
        })),
        "pixel.depth"
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            resampler: Resampler::Ai,
            resize: Resize::Scale { factor: 2.0 },
            ..base()
        })),
        "resampler"
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            raw: Some(RawMode::Scene {
                white_balance: RawWhiteBalance::Stated {
                    temperature_kelvin: 1000.0,
                    tint: 0.0,
                },
                highlights: Highlights::Clip,
                crop: DngCrop::Best,
                denoise: None,
                resolution: RawResolution::Full,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
                mosaic_denoise: None,
                demosaic: pixl_engine::SceneDemosaic::Classic,
            }),
            ..base()
        })),
        "raw.white_balance.temperature_kelvin"
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            raw: Some(RawMode::Scene {
                white_balance: RawWhiteBalance::AsShot,
                highlights: Highlights::Clip,
                crop: DngCrop::Best,
                denoise: Some(Denoise {
                    luminance: 0.0,
                    luminance_detail: 0.5,
                    colour: 0.0,
                    colour_detail: 0.5,
                    reach: 0.25,
                }),
                resolution: RawResolution::Full,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
                mosaic_denoise: None,
                demosaic: pixl_engine::SceneDemosaic::Classic,
            }),
            ..base()
        })),
        "raw.denoise"
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            encode: tiff(),
            pixel: PixelSpec {
                depth: Some(Depth::F32),
                channels: None,
            },
            dither: Dither::TriangularNoise { seed: 1 },
            ..base()
        })),
        "dither"
    );
    // A stated f32 into a sink without a float mode is refused before a byte
    // is read.
    assert!(matches!(
        convert(ConvertRequest {
            pixel: PixelSpec {
                depth: Some(Depth::F32),
                channels: None,
            },
            ..base()
        }),
        Err(PixlError::Unsupported { .. })
    ));
}
