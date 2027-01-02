//! PIXL's own DNG reader and writer (Pass 6b), on the fetched DNGs
//! (`tests/raws/fetch.sh`), the committed CR2 and RAF, and DNGs this file
//! builds by hand:
//!
//! - the reader reads what LibRaw cannot (lossy JPEG, JPEG XL tiles) and
//!   applies a lossy DNG's value maps (its agreement with LibRaw, deflate,
//!   interleaving and BigTIFF are held in `dng::read::tests`);
//! - levels per the spec: BlackLevelDeltaH/V, the largest black;
//! - colour per the spec: CameraCalibration only with matching signatures,
//!   three illuminants;
//! - the writer: the original file embedded and recovered; previews upright
//!   under IFD0's orientation; the MakerNote as DNGPrivateData; a RAF's DNG
//!   develops as the RAF does;
//! - DNG → DNG keeps the source's colour, profile and opcode tags, and
//!   refuses a crop or scaling that would make its opcodes wrong;
//! - `Encode::LinearDng`: a rendered frame stored exactly, with its
//!   headroom in BaselineExposure;
//! - refusals by name, damaged files, threads.

use pixl_engine::Rational as GraphRational;
use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::FileSource;
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::{
    Graph, Node, NodeKind, Output, Placement, RenderReport, RenderRequest, RenderSpan, Resources,
    Uid, Value, render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

// ── fixtures and requests ────────────────────────────────────────────────────

fn raws(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/raws")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: run `sh tests/raws/fetch.sh`",
        path.display()
    );
    std::fs::read(path).unwrap()
}

fn images(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    std::fs::read(path).unwrap()
}

/// An untagged RAW developed to linear PixlRGB/sRGB/linear sRGB needs
/// the caller to state that colour; Preserve cannot read the source's
/// space from the file's own metadata.
fn auto_color(raw: Option<&RawMode>, colour: ColourPolicy) -> ColourPolicy {
    if colour != ColourPolicy::Preserve {
        return colour;
    }
    match raw {
        Some(RawMode::Scene { .. }) => ColourPolicy::Assign {
            to: ColourSpaceRef::LinearPixlRgb,
        },
        Some(RawMode::Develop {
            calibrate: true,
            srgb_gamma,
            ..
        }) => ColourPolicy::Assign {
            to: if *srgb_gamma {
                ColourSpaceRef::Srgb
            } else {
                ColourSpaceRef::LinearSrgb
            },
        },
        Some(RawMode::EmbeddedPreview) => ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
        _ => colour,
    }
}

fn request(data: Vec<u8>, raw: Option<RawMode>, encode: Encode) -> ConvertRequest {
    let depth = match &raw {
        Some(RawMode::Scene { .. }) => Some(Depth::F32),
        Some(RawMode::EmbeddedPreview) => Some(Depth::Eight),
        _ => None,
    };
    let colour = auto_color(raw.as_ref(), ColourPolicy::Preserve);
    ConvertRequest {
        source: Source::Bytes(data),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth,
            channels: None,
        },
        encode,
        metadata: if raw.is_some() {
            MetadataPolicy {
                icc: true,
                ..MetadataPolicy::strip_all()
            }
        } else {
            MetadataPolicy::dng()
        },
        colour,
        raw,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        sdr: None,
        gain_map: None,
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
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

fn dng_encode(compression: DngCompression, predictor: u8, crop: DngCrop) -> Encode {
    dng_with(compression, predictor, crop, false, false)
}

fn dng_with(
    compression: DngCompression,
    predictor: u8,
    crop: DngCrop,
    apply_scaling: bool,
    embed_original: bool,
) -> Encode {
    Encode::Dng {
        compression,
        embed_original,
        preview: false,
        thumbnail: false,
        crop,
        apply_scaling,
        predictor,
        index: 0,
    }
}

/// `data` (a RAW) as a DNG.
fn to_dng(data: Vec<u8>, encode: Encode) -> ConvertReport {
    convert(request(data, None, encode)).unwrap()
}

const SCENE: RawMode = RawMode::Scene {
    white_balance: RawWhiteBalance::AsShot,
    highlights: Highlights::Unclipped,
    crop: DngCrop::Best,
    denoise: None,
    resolution: RawResolution::Full,
    colour: CameraColour::Container,
    dng_opcodes: DngOpcodes::APPLY,
    mosaic_denoise: None,
    demosaic: pixl_engine::SceneDemosaic::Classic,
};

/// Develop, every toggle on but the curve: linear sRGB, 16-bit.
const LINEAR_DEVELOP: RawMode = RawMode::Develop {
    scaling: true,
    demosaic: true,
    white_balance: true,
    calibrate: true,
    srgb_gamma: false,
    crop: DngCrop::Best,
    resolution: RawResolution::Full,
    colour: CameraColour::Container,
    dng_opcodes: DngOpcodes::APPLY,
};

fn develop_crop(crop: DngCrop) -> RawMode {
    let mut mode = LINEAR_DEVELOP.clone();
    if let RawMode::Develop { crop: c, .. } = &mut mode {
        *c = crop;
    }
    mode
}

#[derive(Debug, Default, Clone)]
struct DngSummary {
    original_embedded: bool,
    preview: bool,
    thumbnail: bool,
    maker_note: bool,
    notes: Vec<String>,
    white_level: Vec<f32>,
    matrices: Vec<String>,
    opcode_lists: u32,
    baseline_exposure: Option<f32>,
    compression: String,
}

impl DngSummary {
    fn from_written(w: &DngWritten) -> DngSummary {
        DngSummary {
            original_embedded: w.original_embedded,
            preview: w.preview,
            thumbnail: w.thumbnail,
            maker_note: w.maker_note,
            notes: w.notes.clone(),
            white_level: w.white_level.clone(),
            matrices: w.matrices.clone(),
            opcode_lists: w.opcode_lists,
            baseline_exposure: Some(w.baseline_exposure),
            compression: w.compression.clone(),
        }
    }
}

#[derive(Debug, Default, Clone)]
struct ColorSummary {
    icc_written: bool,
    cicp_written: bool,
}

#[derive(Debug, Clone)]
struct LensInfo {
    canvas_width: u32,
    canvas_height: u32,
    frame: MaskBounds,
    lines: Vec<String>,
}

#[derive(Debug)]
struct ConvertReport {
    output: Option<Vec<u8>>,
    render: Option<RenderReport>,
    width: u32,
    height: u32,
    encode_ms: u64,
    output_bytes: u64,
    dng: Option<DngSummary>,
    colour: ColorSummary,
    dng_opcodes: Vec<DngOpcodeLine>,
    lens: Option<LensInfo>,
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
    (
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap() as u8,
    )
}

fn parse_num(detail: &str, key: &str) -> Option<i64> {
    let at = detail.find(key)?;
    let rest = detail[at + key.len()..].trim_start();
    let digits: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse().ok()
}

fn parse_lens(report: &RenderReport) -> Option<LensInfo> {
    let detail = report
        .nodes
        .iter()
        .find(|n| n.kind == "LensCorrection")
        .and_then(|n| n.detail.as_deref())?;
    let canvas_width = parse_num(detail, "canvas_width:")? as u32;
    let canvas_height = parse_num(detail, "canvas_height:")? as u32;
    let fstart = detail.find("frame: MaskBounds")?;
    let fend = detail[fstart..].find('}')? + fstart + 1;
    let fd = &detail[fstart..fend];
    let frame = MaskBounds {
        x: parse_num(fd, "x:")? as u32,
        y: parse_num(fd, "y:")? as u32,
        width: parse_num(fd, "width:")? as u32,
        height: parse_num(fd, "height:")? as u32,
    };
    let lines = detail.find("lines: [").and_then(|at| {
        let rest = detail[at + "lines: [".len()..].strip_suffix("] }")?;
        if rest.is_empty() {
            return Some(Vec::new());
        }
        Some(
            rest.split("\", ")
                .map(|s| s.trim().trim_matches('"').replace("\\\"", "\""))
                .collect(),
        )
    })?;
    Some(LensInfo {
        canvas_width,
        canvas_height,
        frame,
        lines,
    })
}

fn convert(request: ConvertRequest) -> Result<ConvertReport, PixlError> {
    if matches!(request.encode, Encode::Dng { .. }) {
        let report = pixl_engine::transcode(request).map_err(normalize)?;
        let output = report.output.clone();
        let dng = report.dng.as_ref().map(DngSummary::from_written);
        let colour = ColorSummary {
            icc_written: report.colour.icc_written,
            cicp_written: report.colour.cicp_written,
        };
        return Ok(ConvertReport {
            output_bytes: report.output_bytes,
            output,
            render: None,
            width: report.width,
            height: report.height,
            encode_ms: report.encode_ms,
            dng,
            colour,
            dng_opcodes: Vec::new(),
            lens: None,
        });
    }
    let report = pixl_engine::convert(request).map_err(normalize)?;
    let output = match report.written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    };
    let (width, height, _) = sink_dims(&report.render);
    let encode_ms = report
        .render
        .nodes
        .iter()
        .filter(|n| n.kind == "EncodeFile")
        .map(|n| n.micros / 1000)
        .sum();
    let info = probe(Source::Bytes(output.clone())).ok();
    let colour = ColorSummary {
        icc_written: info.as_ref().is_some_and(|i| i.has_icc),
        cicp_written: info.as_ref().is_some_and(|i| i.has_cicp),
    };
    let dng = info.as_ref().and_then(|info| {
        info.dng.as_ref().map(|d| DngSummary {
            baseline_exposure: d.baseline_exposure,
            ..DngSummary::default()
        })
    });
    let lens = parse_lens(&report.render);
    Ok(ConvertReport {
        output_bytes: output.len() as u64,
        output: Some(output),
        render: Some(report.render),
        width,
        height,
        encode_ms,
        dng,
        colour,
        dng_opcodes: Vec::new(),
        lens,
    })
}

fn raw_detail(report: &RenderReport) -> Option<&str> {
    report
        .nodes
        .iter()
        .find(|n| n.kind == "RawDevelop")
        .and_then(|n| n.detail.as_deref())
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

fn floats(report: &ConvertReport) -> Vec<f32> {
    report
        .output
        .as_ref()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u16s(report: &ConvertReport) -> Vec<u16> {
    report
        .output
        .as_ref()
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// A RAW developed in `mode` into raw samples (`f32` for Scene, `u16`
/// otherwise).
fn develop(data: Vec<u8>, mode: RawMode) -> ConvertReport {
    let sample = match &mode {
        RawMode::Scene { .. } => PixelSample::F32,
        _ => PixelSample::U16,
    };
    convert(request(data, Some(mode), Encode::Pixels { sample })).unwrap()
}

/// The opcode lines a DNG decode reports, straight from `RawDecode`'s
/// `Mosaic` value.
fn opcode_lines(data: &[u8], mode: &RawMode) -> Result<Vec<DngOpcodeLine>, PixlError> {
    let (crop, resolution, dng_opcodes) = match mode {
        RawMode::Develop {
            crop,
            resolution,
            dng_opcodes,
            ..
        }
        | RawMode::Scene {
            crop,
            resolution,
            dng_opcodes,
            ..
        } => (*crop, *resolution, *dng_opcodes),
        RawMode::EmbeddedPreview => (DngCrop::Best, RawResolution::Full, DngOpcodes::APPLY),
    };
    let mut files = HashMap::new();
    files.insert("src".to_string(), Arc::new(data.to_vec()));
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "raw/decode".into(),
            kind: NodeKind::RawDecode(RawDecode {
                source: FileSource::Key("src".into()),
                dng_opcodes,
                frame: RawFrame {
                    crop,
                    resolution,
                    upright: true,
                },
            })
            .into(),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "mosaic".into(),
            from: uid,
        }],
    };
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["mosaic".into()],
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
    .map_err(normalize)?;
    match &report.outputs[0].1 {
        Value::Mosaic(m) => Ok(m.opcodes.clone()),
        other => panic!("not a mosaic: {other:?}"),
    }
}

/// Encode raw RGB16 samples as an untagged PNG (for `RasterRef::PngBytes`).
fn png_rgb16(width: u32, height: u32, sample: impl Fn(u32, u32) -> [u16; 3]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Sixteen);
        let mut w = enc.write_header().unwrap();
        let mut data = Vec::with_capacity(width as usize * height as usize * 6);
        for y in 0..height {
            for x in 0..width {
                for c in sample(x, y) {
                    data.extend_from_slice(&c.to_be_bytes());
                }
            }
        }
        w.write_image_data(&data).unwrap();
    }
    out
}

// ── a DNG by hand ────────────────────────────────────────────────────────────

/// One directory of a hand-built little-endian TIFF: its entries (tag,
/// type, value bytes) and its image data, as strips (one per blob) or
/// tiles.
#[derive(Default, Clone)]
struct Dir {
    entries: Vec<(u16, u16, Vec<u8>)>,
    blobs: Vec<Vec<u8>>,
    tiles: Option<(u32, u32)>,
}

impl Dir {
    fn put(mut self, tag: u16, kind: u16, bytes: Vec<u8>) -> Dir {
        self.entries.retain(|e| e.0 != tag);
        self.entries.push((tag, kind, bytes));
        self
    }
    fn short(self, tag: u16, v: &[u16]) -> Dir {
        self.put(tag, 3, v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
    fn long(self, tag: u16, v: &[u32]) -> Dir {
        self.put(tag, 4, v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
    fn byte(self, tag: u16, v: &[u8]) -> Dir {
        self.put(tag, 1, v.to_vec())
    }
    fn undefined(self, tag: u16, v: &[u8]) -> Dir {
        self.put(tag, 7, v.to_vec())
    }
    fn ascii(self, tag: u16, s: &str) -> Dir {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        self.put(tag, 2, b)
    }
    /// SRATIONALs with a denominator of 10 000 (Adobe's matrices).
    fn srational(self, tag: u16, v: &[f64]) -> Dir {
        self.put(
            tag,
            10,
            v.iter()
                .flat_map(|x| {
                    ((x * 10000.0).round() as i32)
                        .to_le_bytes()
                        .into_iter()
                        .chain(10000i32.to_le_bytes())
                })
                .collect(),
        )
    }
    fn rational(self, tag: u16, v: &[f64]) -> Dir {
        self.put(
            tag,
            5,
            v.iter()
                .flat_map(|x| {
                    ((x * 1_000_000.0).round() as u32)
                        .to_le_bytes()
                        .into_iter()
                        .chain(1_000_000u32.to_le_bytes())
                })
                .collect(),
        )
    }
}

/// A TIFF of `dirs`: the first is IFD0, the rest its SubIFDs.
fn tiff(dirs: Vec<Dir>) -> Vec<u8> {
    let mut out = b"II\x2a\0\0\0\0\0".to_vec();
    let mut placed: Vec<Dir> = Vec::new();
    // The image data first, each directory's offsets known.
    for mut d in dirs {
        let mut offsets = Vec::new();
        let mut counts = Vec::new();
        for b in &d.blobs {
            offsets.push(out.len() as u32);
            counts.push(b.len() as u32);
            out.extend_from_slice(b);
            if out.len() % 2 == 1 {
                out.push(0);
            }
        }
        if !offsets.is_empty() {
            d = match d.tiles {
                Some((w, h)) => d
                    .long(322, &[w])
                    .long(323, &[h])
                    .long(324, &offsets)
                    .long(325, &counts),
                None => d.long(273, &offsets).long(279, &counts),
            };
        }
        placed.push(d);
    }
    let write_dir = |out: &mut Vec<u8>, d: &Dir| -> u32 {
        if out.len() % 2 == 1 {
            out.push(0);
        }
        let mut entries = d.entries.clone();
        entries.sort_by_key(|e| e.0);
        let at = out.len();
        let n = entries.len();
        let mut extra = at + 2 + 12 * n + 4;
        let mut dir = (n as u16).to_le_bytes().to_vec();
        let mut tail = Vec::new();
        let size = |k: u16| match k {
            3 | 8 => 2,
            4 | 9 | 11 => 4,
            5 | 10 | 12 => 8,
            _ => 1,
        };
        for (tag, kind, bytes) in &entries {
            dir.extend_from_slice(&tag.to_le_bytes());
            dir.extend_from_slice(&kind.to_le_bytes());
            dir.extend_from_slice(&((bytes.len() / size(*kind)) as u32).to_le_bytes());
            if bytes.len() <= 4 {
                let mut v = bytes.clone();
                v.resize(4, 0);
                dir.extend_from_slice(&v);
            } else {
                dir.extend_from_slice(&(extra as u32).to_le_bytes());
                tail.extend_from_slice(bytes);
                extra += bytes.len();
                if tail.len() % 2 == 1 {
                    tail.push(0);
                    extra += 1;
                }
            }
        }
        dir.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&dir);
        out.extend_from_slice(&tail);
        at as u32
    };
    let mut subs = Vec::new();
    for d in &placed[1..] {
        subs.push(write_dir(&mut out, d));
    }
    let mut root = placed[0].clone();
    if !subs.is_empty() {
        root = root.long(330, &subs);
    }
    let at = write_dir(&mut out, &root);
    out[4..8].copy_from_slice(&at.to_le_bytes());
    out
}

/// IFD0's DNG tags.
fn dng_root(d: Dir) -> Dir {
    d.byte(50706, &[1, 7, 0, 0])
        .byte(50707, &[1, 1, 0, 0])
        .ascii(50708, "PIXL Synthetic")
        .ascii(271, "PIXL")
        .ascii(272, "Synthetic")
        .short(274, &[1])
}

/// A raw image directory: `w × h`, `spp` samples of `bits`, photometric
/// `photometric`, compression `compression`.
fn raw_dir(w: u32, h: u32, spp: u16, bits: u16, photometric: u16, compression: u16) -> Dir {
    Dir::default()
        .long(254, &[0])
        .long(256, &[w])
        .long(257, &[h])
        .short(258, &vec![bits; spp as usize])
        .short(259, &[compression])
        .short(262, &[photometric])
        .short(277, &[spp])
        .short(284, &[1])
}

fn le16(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A smooth 16-bit test pattern.
fn pattern(w: usize, h: usize, spp: usize, max: u32) -> Vec<u16> {
    (0..w * h * spp)
        .map(|i| {
            let (p, s) = (i / spp, i % spp);
            let (x, y) = (p % w, p / w);
            ((x * 37 + y * 101 + s * 999 + (x * y) % 13) as u32 % (max + 1)) as u16
        })
        .collect()
}

const XYZ_TO_CAMERA: [f64; 9] = [
    0.6446, -0.0366, -0.0864, -0.4436, 1.2204, 0.2513, -0.0952, 0.2496, 0.6348,
];

fn close(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance)
}

// ── reading ──────────────────────────────────────────────────────────────────

#[test]
fn a_dng_reports_what_it_is_without_decoding() {
    let info = probe(Source::Bytes(raws("sigma_fp_12bit.DNG"))).unwrap();
    let dng = info.dng.expect("a DNG's record");
    assert_eq!(dng.version, "1.4.0.0");
    assert_eq!(dng.compression, "uncompressed");
    assert!(!dng.linear && !dng.floating_point);
    assert_eq!(dng.opcodes3, vec![1, 9]); // WarpRectilinear, GainMap
    assert!((dng.baseline_exposure.expect("stated") - 2.322_265_6).abs() < 1e-5);
    let info = probe(Source::Bytes(raws("iphone12pro_proraw.DNG"))).unwrap();
    let dng = info.dng.unwrap();
    assert!(dng.linear);
    assert_eq!(dng.compression, "lossless JPEG");
    assert_eq!(info.channels, 3);
    assert_eq!(
        (info.orientation, info.exif_orientation),
        (Some(1), Some(6))
    );
    assert!(
        probe(Source::Bytes(images("raw_test.CR2")))
            .unwrap()
            .dng
            .is_none()
    );
}

/// A monochrome LinearRaw DNG of `values` (16-bit, white 65535) with the
/// raw directory `extra` adds; developed linear, its samples.
fn develop_mono(values: &[u16], w: u32, h: u32, extra: impl Fn(Dir) -> Dir) -> Vec<u16> {
    u16s(&develop_mono_with(values, w, h, DngOpcodes::APPLY, extra).unwrap())
}

fn develop_mono_with(
    values: &[u16],
    w: u32,
    h: u32,
    dng_opcodes: DngOpcodes,
    extra: impl Fn(Dir) -> Dir,
) -> Result<ConvertReport, PixlError> {
    let raw = extra(raw_dir(w, h, 1, 16, 34892, 1).long(50717, &[65535]));
    let raw = Dir {
        blobs: vec![le16(values)],
        ..raw
    };
    let file = tiff(vec![dng_root(raw)]);
    let mode = RawMode::Develop {
        scaling: true,
        demosaic: false,
        white_balance: false,
        calibrate: true,
        srgb_gamma: false,
        crop: DngCrop::Best,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes,
    };
    let mut report = convert(request(
        file.clone(),
        Some(mode.clone()),
        Encode::Pixels {
            sample: PixelSample::U16,
        },
    ))?;
    report.dng_opcodes = opcode_lines(&file, &mode).unwrap_or_default();
    Ok(report)
}

#[test]
fn a_lossy_dngs_value_maps_run_under_skip_and_the_rest_of_its_opcodes_do_not() {
    // OpcodeList2: Adobe's lossy DNG's MapPolynomial, y = x/16 + 15x³/16;
    // and a GainMap (9) whose parameters do not even read: skipped under
    // `Skip`, a decode error under `Apply`.
    let (w, h) = (16u32, 4u32);
    let values: Vec<u16> = (0..w * h).map(|i| (i * 1000) as u16).collect();
    let mut list = 2u32.to_be_bytes().to_vec();
    let mut poly = Vec::new();
    for v in [0u32, 0, h, w, 0, 1, 1, 1, 3] {
        poly.extend_from_slice(&v.to_be_bytes());
    }
    for c in [0.0f64, 0.0625, 0.0, 0.9375] {
        poly.extend_from_slice(&c.to_be_bytes());
    }
    for (id, params) in [(8u32, poly), (9, vec![0u8; 8])] {
        list.extend_from_slice(&id.to_be_bytes());
        list.extend_from_slice(&0x0103_0000u32.to_be_bytes());
        list.extend_from_slice(&0u32.to_be_bytes());
        list.extend_from_slice(&(params.len() as u32).to_be_bytes());
        list.extend_from_slice(&params);
    }
    let report = develop_mono_with(&values, w, h, DngOpcodes::SKIP, |d| {
        d.undefined(51009, &list)
    })
    .unwrap();
    let lines = &report.dng_opcodes;
    assert!(
        lines[0].ran && lines[0].name == "MapPolynomial",
        "{lines:?}"
    );
    assert!(
        !lines[1].ran && lines[1].detail.contains("Skip"),
        "{lines:?}"
    );
    match develop_mono_with(&values, w, h, DngOpcodes::APPLY, |d| {
        d.undefined(51009, &list)
    }) {
        Err(PixlError::Decode { detail, .. }) => assert!(detail.contains("GainMap"), "{detail}"),
        other => panic!(
            "a GainMap that does not read: {:?}",
            other.map(|r| r.dng_opcodes)
        ),
    }
    let got = u16s(&report);
    for (v, g) in values.iter().zip(&got) {
        let x = f64::from(*v) / 65535.0;
        let want = ((0.0625 * x + 0.9375 * x * x * x) * 65535.0).round();
        assert!((f64::from(*g) - want).abs() <= 1.0, "{v}: {g} for {want}");
    }
    // A MapTable in OpcodeList1, on the values as stored: halves them.
    let table: Vec<u16> = (0..65536u32).map(|v| (v / 2) as u16).collect();
    let mut list = 1u32.to_be_bytes().to_vec();
    let mut params = Vec::new();
    for v in [0u32, 0, h, w, 0, 1, 1, 1, 65536] {
        params.extend_from_slice(&v.to_be_bytes());
    }
    for t in &table {
        params.extend_from_slice(&t.to_be_bytes());
    }
    list.extend_from_slice(&7u32.to_be_bytes());
    list.extend_from_slice(&0x0103_0000u32.to_be_bytes());
    list.extend_from_slice(&0u32.to_be_bytes());
    list.extend_from_slice(&(params.len() as u32).to_be_bytes());
    list.extend_from_slice(&params);
    let got = develop_mono(&values, w, h, |d| d.undefined(51008, &list));
    for (v, g) in values.iter().zip(&got) {
        assert!((i32::from(*g) - i32::from(v / 2)).abs() <= 1, "{v}: {g}");
    }

    // The fixture: a lossy DNG whose MapPolynomial makes it linear. Its
    // mid-grey wall lands near the camera's own rendering only with it.
    let developed = develop(raws("adobe_lossy_cfa.DNG"), LINEAR_DEVELOP);
    let v = u16s(&developed);
    let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64 / 65535.0;
    eprintln!("adobe_lossy_cfa linear mean {mean:.4}");
    assert!(mean < 0.25, "a linear frame of a dim bathroom, mean {mean}");
}

#[test]
fn black_level_deltas_by_row_and_column_are_subtracted_and_the_scale_is_the_specs() {
    let (w, h) = (12u32, 6u32);
    let values: Vec<u16> = (0..w * h).map(|i| 3000 + (i % 7) as u16 * 50).collect();
    let dh: Vec<f64> = (0..w).map(|c| f64::from(c) * 0.5).collect();
    let dv: Vec<f64> = (0..h).map(|r| f64::from(r) * 2.0).collect();
    let srat = |v: &[f64]| -> Vec<u8> {
        v.iter()
            .flat_map(|x| {
                ((x * 4.0) as i32)
                    .to_le_bytes()
                    .into_iter()
                    .chain(4i32.to_le_bytes())
            })
            .collect()
    };
    let got = develop_mono(&values, w, h, |d| {
        d.long(50714, &[100])
            .long(50717, &[4000])
            .put(50715, 10, srat(&dh))
            .put(50716, 10, srat(&dv))
    });
    // The scale is 1 / (white − the largest black anywhere).
    let largest = 100.0 + 5.5 + 10.0;
    for r in 0..h as usize {
        for c in 0..w as usize {
            let v = f64::from(values[r * w as usize + c]);
            let want = ((v - (100.0 + dh[c] + dv[r])) / (4000.0 - largest) * 65535.0).round();
            let g = f64::from(got[r * w as usize + c]);
            assert!((g - want).abs() <= 1.0, "({r}, {c}): {g} for {want}");
        }
    }
}

/// A three-sample LinearRaw DNG of grey, with `root` adding IFD0's colour.
fn linear_rgb(root: impl Fn(Dir) -> Dir) -> Vec<u8> {
    let raw = raw_dir(4, 4, 3, 16, 34892, 1)
        .long(50717, &[65535, 65535, 65535])
        .rational(50728, &[1.0, 1.0, 1.0]);
    let raw = Dir {
        blobs: vec![le16(&[20000; 48])],
        ..raw
    };
    tiff(vec![root(dng_root(raw))])
}

#[test]
fn camera_calibration_takes_part_only_when_the_signatures_match() {
    let calibrated = |cam: &str, profile: &str| {
        let file = linear_rgb(|d| {
            let mut d = d
                .srational(50721, &XYZ_TO_CAMERA)
                .short(50778, &[21])
                .srational(50723, &[2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
                .rational(50727, &[1.0, 1.0, 0.5]);
            if !cam.is_empty() {
                d = d.ascii(50931, cam);
            }
            if !profile.is_empty() {
                d = d.ascii(50932, profile);
            }
            d
        });
        let info = probe(Source::Bytes(file)).unwrap();
        let p = info.camera_profile.unwrap();
        let ill = &p.illuminants[0];
        let cm = m3(&ill.color_matrix.concat());
        let cc = ill.camera_calibration.map(|c| m3(&c.concat())).unwrap_or([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        let ab = diag(p.analog_balance.unwrap_or([1.0, 1.0, 1.0]));
        mul3(&ab, &mul3(&cc, &cm)).concat()
    };
    // AnalogBalance × CameraCalibration × ColorMatrix.
    let both: Vec<f64> = XYZ_TO_CAMERA
        .iter()
        .enumerate()
        .map(|(i, v)| {
            v * if i < 3 {
                2.0
            } else if i >= 6 {
                0.5
            } else {
                1.0
            }
        })
        .collect();
    let balance_only: Vec<f64> = XYZ_TO_CAMERA
        .iter()
        .enumerate()
        .map(|(i, v)| v * if i >= 6 { 0.5 } else { 1.0 })
        .collect();
    assert!(close(&calibrated("com.adobe", "com.adobe"), &both, 1e-12));
    assert!(
        close(&calibrated("", ""), &both, 1e-12),
        "absent counts as equal"
    );
    assert!(close(
        &calibrated("com.adobe", "other"),
        &balance_only,
        1e-12
    ));
}

/// A 16 × 16 RGGB DNG of a flat grey with the colour `root` adds.
fn rggb(root: impl Fn(Dir) -> Dir) -> Vec<u8> {
    let raw = raw_dir(16, 16, 1, 16, 32803, 1)
        .short(33421, &[2, 2])
        .byte(33422, &[0, 1, 1, 2])
        .long(50717, &[65535]);
    let raw = Dir {
        blobs: vec![le16(&vec![16000; 256])],
        ..raw
    };
    tiff(vec![root(dng_root(raw))])
}

#[test]
fn three_illuminants_weigh_the_pair_either_side_of_the_white() {
    let mut cm2 = XYZ_TO_CAMERA;
    cm2[0] += 0.1;
    let mut cm3 = XYZ_TO_CAMERA;
    cm3[4] += 0.1;
    // IlluminantData3: chromaticity type, x 0.36, y 0.36 (about 4600 K).
    let mut xy = 0u16.to_le_bytes().to_vec();
    for v in [36u32, 100, 36, 100] {
        xy.extend_from_slice(&v.to_le_bytes());
    }
    let file = rggb(|d| {
        d.byte(50706, &[1, 6, 0, 0])
            .srational(50721, &XYZ_TO_CAMERA)
            .short(50778, &[17])
            .srational(50722, &cm2)
            .short(50779, &[21])
            .srational(52531, &cm3)
            .short(52529, &[255])
            .undefined(52535, &xy)
            .rational(50728, &[0.55, 1.0, 0.75])
    });
    let info = probe(Source::Bytes(file.clone())).unwrap();
    let profile = info.camera_profile.unwrap();
    assert_eq!(profile.illuminants.len(), 3, "{profile:?}");
    assert!(matches!(profile.illuminants[0].light, ProfileLight::A));
    assert!(matches!(
        profile.illuminants[1].light,
        ProfileLight::Chromaticity { .. }
    ));
    assert!(matches!(profile.illuminants[2].light, ProfileLight::D65));
    let report = develop(file, SCENE);
    let detail = report
        .render
        .as_ref()
        .and_then(raw_detail)
        .expect("RawDevelop reports");
    // The weighed pair either side of this white (≈4848 K) is the
    // custom illuminant and D65 — A (2856 K) is not in the pair.
    assert!(detail.contains("D65"), "{detail}");
    assert!(detail.contains("weight"), "{detail}");
}

/// JPEG XL tiles this file cuts, one sample a pixel and three, padded past the
/// picture's edges, develop as the same samples stored uncompressed do.
#[test]
fn jpeg_xl_tiles_read_back_exactly() {
    let (w, h, tw, th) = (40usize, 24usize, 32usize, 16usize);
    for (spp, photometric, colour) in [
        (1usize, 32803u16, png::ColorType::Grayscale),
        (3, 34892, png::ColorType::Rgb),
    ] {
        let values = pattern(w, h, spp, 4095);
        let mut tiles = Vec::new();
        for ty in (0..h).step_by(th) {
            for tx in (0..w).step_by(tw) {
                let mut bytes = Vec::new();
                for r in 0..th {
                    for c in 0..tw {
                        let at = ((ty + r).min(h - 1) * w + (tx + c).min(w - 1)) * spp;
                        for v in &values[at..at + spp] {
                            bytes.extend_from_slice(&v.to_be_bytes());
                        }
                    }
                }
                let mut file = Vec::new();
                let mut enc = png::Encoder::new(&mut file, tw as u32, th as u32);
                enc.set_color(colour);
                enc.set_depth(png::BitDepth::Sixteen);
                let mut writer = enc.write_header().unwrap();
                writer.write_image_data(&bytes).unwrap();
                writer.finish().unwrap();
                let jxl = pixl_engine::convert(ConvertRequest {
                    input: InputFormat::Png,
                    metadata: MetadataPolicy::strip_all(),
                    colour: ColourPolicy::Assign {
                        to: ColourSpaceRef::Srgb,
                    },
                    ..request(
                        file,
                        None,
                        // libjxl's effort 1 is refused on 16-bit grey.
                        Encode::JxlLossless {
                            effort: 2,
                            threads: 1,
                        },
                    )
                })
                .unwrap();
                match jxl.written {
                    Written::Bytes(b) => tiles.push(b),
                    Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
                }
            }
        }
        let dng = |compression: u16, blobs: Vec<Vec<u8>>, tile: Option<(u32, u32)>| {
            let mut raw = raw_dir(w as u32, h as u32, spp as u16, 16, photometric, compression)
                .long(50717, &vec![4095; spp])
                .rational(50728, &[1.0, 1.0, 1.0]);
            if spp == 1 {
                raw = raw.short(33421, &[2, 2]).byte(33422, &[0, 1, 1, 2]);
            }
            let raw = Dir {
                blobs,
                tiles: tile,
                ..raw
            };
            tiff(vec![
                dng_root(raw)
                    .srational(50721, &XYZ_TO_CAMERA)
                    .short(50778, &[21]),
            ])
        };
        let file = dng(52546, tiles, Some((tw as u32, th as u32)));
        let plain = dng(1, vec![le16(&values)], None);
        assert!(
            u16s(&develop(file.clone(), LINEAR_DEVELOP)) == u16s(&develop(plain, LINEAR_DEVELOP)),
            "{spp} sample(s)"
        );
        let info = probe(Source::Bytes(file)).unwrap().dng.unwrap();
        assert_eq!(info.compression, "JPEG XL");
    }
}

#[test]
fn a_dng_of_two_raw_images_is_refused_by_name() {
    let one = || Dir {
        blobs: vec![le16(&[0; 16])],
        ..raw_dir(4, 4, 1, 16, 32803, 1)
            .short(33421, &[2, 2])
            .byte(33422, &[0, 1, 1, 2])
    };
    let file = tiff(vec![dng_root(one()), one()]);
    let err = convert(request(
        file,
        Some(LINEAR_DEVELOP),
        Encode::Pixels {
            sample: PixelSample::U16,
        },
    ))
    .unwrap_err();
    assert!(
        matches!(&err, PixlError::Unsupported { operation, .. } if operation == "raw frames"),
        "{err:?}"
    );
}

#[test]
fn damaged_dngs_are_errors_never_crashes() {
    // A small lossless-JPEG DNG PIXL wrote, and the packed Sigma file.
    let cr2 = images("raw_test.CR2");
    let small = {
        // The CR2's DNG, its raw image cut to a few tiles by a hand-built
        // file is more than this needs; the writer's own output, cut, is the
        // case that matters.
        to_dng(cr2, dng_encode(DngCompression::Lossless, 1, DngCrop::Best))
            .output
            .unwrap()
    };
    let sigma = raws("sigma_fp_12bit.DNG");
    // A header whose first directory is at offset 0 (the `raw_probe`
    // fuzzer's first find): a TIFF with no IFD0.
    let mut empty = b"MM\0*\0\0\0\0".to_vec();
    empty.resize(2778, 0);
    assert!(matches!(
        probe(Source::Bytes(empty)),
        Err(PixlError::Decode { .. }
            | PixlError::Unsupported { .. }
            | PixlError::FormatMismatch { .. })
    ));
    for file in [&small, &sigma] {
        for k in 1..12 {
            let cut = file.len() * k / 12;
            let _ = convert(request(
                file[..cut].to_vec(),
                Some(LINEAR_DEVELOP),
                Encode::Pixels {
                    sample: PixelSample::U16,
                },
            ));
            let _ = probe(Source::Bytes(file[..cut].to_vec()));
        }
    }
    let mut s = 7u64;
    for _ in 0..24 {
        let mut d = sigma.clone();
        for _ in 0..8 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let at = (s >> 33) as usize % 80_000.min(d.len());
            d[at] ^= 1 << ((s >> 20) % 8);
        }
        let _ = convert(request(
            d,
            Some(LINEAR_DEVELOP),
            Encode::Pixels {
                sample: PixelSample::U16,
            },
        ));
    }
}

// ── writing ──────────────────────────────────────────────────────────────────

#[test]
fn a_camera_raws_mosaic_comes_back_exactly_at_every_predictor() {
    let cr2 = images("raw_test.CR2");
    let mut cases: Vec<(DngCompression, u8)> =
        (1..=7).map(|p| (DngCompression::Lossless, p)).collect();
    cases.push((DngCompression::Uncompressed, 1));
    let reference = u16s(&develop(cr2.clone(), develop_crop(DngCrop::None)));
    for (compression, predictor) in cases {
        let report = to_dng(
            cr2.clone(),
            dng_encode(compression, predictor, DngCrop::None),
        );
        let written = report.dng.clone().unwrap();
        let out = report.output.clone().unwrap();
        eprintln!(
            "CR2 → DNG {compression:?} p{predictor}: {} bytes in {} ms ({})",
            out.len(),
            report.encode_ms,
            written.compression
        );
        assert_eq!((report.width, report.height), (6288, 4056));
        // The written DNG develops exactly as the camera file does.
        let back = u16s(&develop(out, develop_crop(DngCrop::None)));
        assert!(back == reference, "{compression:?} p{predictor}");
        assert_eq!(written.white_level, vec![11892.0]);
        assert_eq!(written.matrices, vec!["D65"]);
    }
    // The active area alone, and with the default crop.
    for crop in [DngCrop::ActiveArea, DngCrop::Best] {
        let out = to_dng(cr2.clone(), dng_encode(DngCompression::Lossless, 1, crop))
            .output
            .unwrap();
        let info = probe(Source::Bytes(out.clone())).unwrap();
        let geom = info.dng.as_ref().unwrap().geometry.as_ref().unwrap();
        let want = match crop {
            DngCrop::Best => geom.default_crop.unwrap_or(geom.active_area),
            _ => geom.active_area,
        };
        let back = develop(out, develop_crop(crop));
        assert_eq!((back.width, back.height), (want.width, want.height));
        let expected = u16s(&develop(cr2.clone(), develop_crop(crop)));
        assert!(u16s(&back) == expected, "{crop:?}");
    }
}

// ── JPEG XL tiles (E46) ─────────────────────────────────────────────────────

fn jxl(effort: u8, interleave: u8) -> DngCompression {
    DngCompression::JxlLossless { effort, interleave }
}

/// A `w × h` RGGB DNG of a varied 12-bit mosaic, with a colour matrix so
/// the writer takes it.
fn rggb_varied(w: usize, h: usize) -> (Vec<u8>, Vec<u16>) {
    let values = pattern(w, h, 1, 4095);
    let raw = raw_dir(w as u32, h as u32, 1, 16, 32803, 1)
        .short(33421, &[2, 2])
        .byte(33422, &[0, 1, 1, 2])
        .long(50717, &[4095])
        .rational(50728, &[1.0, 1.0, 1.0]);
    let raw = Dir {
        blobs: vec![le16(&values)],
        ..raw
    };
    let root = dng_root(raw)
        .srational(50721, &XYZ_TO_CAMERA)
        .short(50778, &[21]);
    (tiff(vec![root]), values)
}

#[test]
fn a_mosaic_written_as_jpeg_xl_tiles_reads_back_bit_for_bit() {
    // Two tiles across and down, odd both ways (uneven fields, padded
    // edge tiles).
    let (w, h) = (301usize, 259usize);
    let (file, _values) = rggb_varied(w, h);
    let reference = u16s(&develop(file.clone(), develop_crop(DngCrop::None)));
    let mut sizes = Vec::new();
    for interleave in [1u8, 2] {
        let mut outs = Vec::new();
        for threads in [1u32, 5] {
            let mut r = request(
                file.clone(),
                None,
                dng_encode(jxl(3, interleave), 1, DngCrop::None),
            );
            r.threads = threads;
            let report = convert(r).unwrap();
            let written = report.dng.clone().unwrap();
            assert_eq!(
                written.compression,
                if interleave == 2 {
                    "JPEG XL lossless, effort 3, interleaved 2 × 2"
                } else {
                    "JPEG XL lossless, effort 3, not interleaved"
                }
            );
            outs.push(report.output.unwrap());
        }
        assert!(
            outs[0] == outs[1],
            "interleave {interleave}: bytes differ by thread count"
        );
        let out = &outs[0];
        let back = u16s(&develop(out.clone(), develop_crop(DngCrop::None)));
        assert!(back == reference, "interleave {interleave}");
        // DNG 1.7, forwards and backwards: an older reader refuses it.
        assert_eq!(ifd0_value(out, 50706).unwrap(), vec![1, 7, 0, 0]);
        assert_eq!(ifd0_value(out, 50707).unwrap(), vec![1, 7, 0, 0]);
        let info = probe(Source::Bytes(out.clone())).unwrap().dng.unwrap();
        assert_eq!(info.compression, "JPEG XL");
        sizes.push(out.len());
    }
    eprintln!(
        "301 × 259 synthetic mosaic, JPEG XL: not interleaved {} bytes, 2 × 2 {} bytes",
        sizes[0], sizes[1]
    );
}

#[test]
fn jpeg_xl_tiles_refuse_what_they_cannot_hold_by_field() {
    let (file, _) = rggb_varied(16, 16);
    let field_of = |encode: Encode, data: Vec<u8>| match convert(request(data, None, encode)) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected a refusal, got {:?}", other.map(|r| r.dng)),
    };
    for (compression, field) in [
        (jxl(0, 2), "encode.compression.effort"),
        // libjxl 0.11.2's effort-1 lossless encoder corrupts memory on a
        // one-channel 16-bit tile.
        (jxl(1, 2), "encode.compression.effort"),
        (jxl(10, 2), "encode.compression.effort"),
        (jxl(3, 0), "encode.compression.interleave"),
        // A 2 × 2 array is interleaved by 2 or not at all.
        (jxl(3, 3), "encode.compression.interleave"),
        // Past 8, refused from the request before the frame is read.
        (jxl(3, 9), "encode.compression.interleave"),
    ] {
        assert_eq!(
            field_of(dng_encode(compression, 1, DngCrop::None), file.clone()),
            field,
            "{compression:?}"
        );
    }
    // A LinearRaw frame has no planes to group.
    let linear = linear_rgb(|d| d.srational(50721, &XYZ_TO_CAMERA).short(50778, &[21]));
    assert_eq!(
        field_of(dng_encode(jxl(3, 2), 1, DngCrop::None), linear.clone()),
        "encode.compression.interleave"
    );
    // … and is stored as three channels without it.
    let report = to_dng(linear.clone(), dng_encode(jxl(3, 1), 1, DngCrop::None));
    let before = u16s(&develop(linear, develop_crop(DngCrop::None)));
    let after = u16s(&develop(
        report.output.unwrap(),
        develop_crop(DngCrop::None),
    ));
    assert!(before == after);
    // A monochrome frame has no planes to group either.
    let mono = {
        let raw = raw_dir(4, 4, 1, 16, 34892, 1).long(50717, &[65535]);
        let raw = Dir {
            blobs: vec![le16(&pattern(4, 4, 1, 65535))],
            ..raw
        };
        tiff(vec![dng_root(raw)])
    };
    assert_eq!(
        field_of(dng_encode(jxl(3, 2), 1, DngCrop::None), mono),
        "encode.compression.interleave"
    );
    // A JPEG XL tile holds one or three channels: four are refused.
    let four = {
        let raw = raw_dir(4, 4, 4, 16, 34892, 1).long(50717, &[65535; 4]);
        let raw = Dir {
            blobs: vec![le16(&pattern(4, 4, 4, 65535))],
            ..raw
        };
        let mut matrix = XYZ_TO_CAMERA.to_vec();
        matrix.extend_from_slice(&XYZ_TO_CAMERA[..3]);
        tiff(vec![
            dng_root(raw).srational(50721, &matrix).short(50778, &[21]),
        ])
    };
    assert_eq!(
        field_of(dng_encode(jxl(3, 1), 1, DngCrop::None), four),
        "encode.compression"
    );
    // Floating-point samples are refused, as lossless JPEG refuses them.
    let floats = {
        let raw = raw_dir(4, 4, 3, 32, 34892, 1).short(339, &[3, 3, 3]);
        let raw = Dir {
            blobs: vec![
                (0..48)
                    .flat_map(|i| (i as f32 / 48.0).to_le_bytes())
                    .collect(),
            ],
            ..raw
        };
        tiff(vec![
            dng_root(raw)
                .srational(50721, &XYZ_TO_CAMERA)
                .short(50778, &[21]),
        ])
    };
    assert_eq!(
        field_of(dng_encode(jxl(3, 1), 1, DngCrop::None), floats),
        "encode.compression"
    );
}

#[test]
fn a_camera_raws_mosaic_comes_back_exactly_from_jpeg_xl_tiles() {
    let cr2 = images("raw_test.CR2");
    let lj92_file = to_dng(
        cr2.clone(),
        dng_encode(DngCompression::Lossless, 1, DngCrop::None),
    )
    .output
    .unwrap();
    let lj92 = lj92_file.len();
    let reference = u16s(&develop(cr2.clone(), develop_crop(DngCrop::None)));
    for interleave in [1u8, 2] {
        let report = to_dng(
            cr2.clone(),
            dng_encode(jxl(3, interleave), 1, DngCrop::None),
        );
        let written = report.dng.clone().unwrap();
        let out = report.output.unwrap();
        eprintln!(
            "CR2 → DNG JPEG XL, interleave {interleave}: {} bytes ({:.1}% of LJ92's {lj92}) in {} ms",
            out.len(),
            100.0 * out.len() as f64 / lj92 as f64,
            report.encode_ms
        );
        let back = u16s(&develop(out, develop_crop(DngCrop::None)));
        assert!(back == reference, "interleave {interleave}");
        assert_eq!(written.white_level, vec![11892.0]);
    }
    // The active area and the default crop, as with lossless JPEG.
    let out = to_dng(cr2.clone(), dng_encode(jxl(3, 2), 1, DngCrop::Best))
        .output
        .unwrap();
    let back = develop(out, develop_crop(DngCrop::Best));
    let expected = develop(cr2.clone(), develop_crop(DngCrop::Best));
    assert_eq!((back.width, back.height), (expected.width, expected.height));
    assert!(u16s(&back) == u16s(&expected));
    // X-Trans: 6 × 6 fields, or none; 2 is not its repeat.
    let raf = images("xtrans_test.RAF");
    let source = develop(raf.clone(), SCENE);
    for interleave in [1u8, 6] {
        let out = to_dng(
            raf.clone(),
            dng_encode(jxl(3, interleave), 1, DngCrop::None),
        )
        .output
        .unwrap();
        let back = develop(out, SCENE);
        assert_eq!((back.width, back.height), (source.width, source.height));
        let max = floats(&back)
            .iter()
            .zip(&floats(&source))
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max < 1e-4, "X-Trans, interleave {interleave}: max {max}");
    }
    match convert(request(raf, None, dng_encode(jxl(3, 2), 1, DngCrop::None))) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(field, "encode.compression.interleave")
        }
        other => panic!("expected a refusal, got {:?}", other.map(|r| r.dng)),
    }
}

/// Median of `runs` timings of `f`, in ms.
fn median_ms(runs: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..runs)
        .map(|_| {
            let start = std::time::Instant::now();
            f();
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[runs / 2]
}

#[test]
#[ignore = "by hand: a timing, on the committed CR2 and the RAWs in PIXL_DNG_JXL_RAWS"]
fn jpeg_xl_tiles_against_lossless_jpeg_timing() {
    let mut files = vec![("raw_test.CR2".to_string(), images("raw_test.CR2"))];
    if let Ok(list) = std::env::var("PIXL_DNG_JXL_RAWS") {
        for p in list.split(':').filter(|p| !p.is_empty()) {
            files.push((p.to_string(), std::fs::read(p).unwrap()));
        }
    }
    for (name, raw) in files {
        let mut cases: Vec<(String, DngCompression)> =
            vec![("LJ92".to_string(), DngCompression::Lossless)];
        for effort in [2u8, 3, 7] {
            for interleave in [1u8, 2] {
                cases.push((
                    format!("JXL e{effort} i{interleave}"),
                    jxl(effort, interleave),
                ));
            }
        }
        let info = probe(Source::Bytes(raw.clone())).unwrap();
        eprintln!("{name}: {} × {}", info.width, info.height);
        for (label, compression) in cases {
            if matches!(
                compression,
                DngCompression::JxlLossless { interleave: 2, .. }
            ) && !matches!(info.raw_cfa, Some(RawCfa::Bayer))
            {
                continue;
            }
            for threads in [1u32, 8] {
                let mut r = request(raw.clone(), None, dng_encode(compression, 1, DngCrop::None));
                r.threads = threads;
                let report = convert(r).unwrap();
                let out = report.output.unwrap();
                let out_info = probe(Source::Bytes(out.clone())).unwrap();
                assert_eq!((out_info.width, out_info.height), (info.width, info.height));
                let decode = median_ms(3, || {
                    let _ = develop(out.clone(), develop_crop(DngCrop::None));
                });
                eprintln!(
                    "  {label:<12} {threads} thread(s): {:>11} bytes, encode {:>6} ms, decode {decode:>8.1} ms",
                    out.len(),
                    report.encode_ms
                );
            }
        }
    }
}

#[test]
fn each_frame_of_a_dual_pixel_raw_goes_to_a_dng_of_its_own() {
    // A dual pixel CR3 holds two frames: the picture, and one half of each
    // photosite alone. Developing it would mean choosing one silently.
    let cr3 = raws("canon_r5_dualpixel.CR3");
    match convert(request(
        cr3.clone(),
        Some(SCENE),
        Encode::Pixels {
            sample: PixelSample::F32,
        },
    )) {
        Err(PixlError::Unsupported { operation, .. }) => assert_eq!(operation, "raw frames"),
        other => panic!("expected raw frames, got {other:?}"),
    }
    // `Encode::Dng::index` names one; each is a DNG of one frame, which
    // develops.
    let mut means = Vec::new();
    for index in 0..2 {
        let report = to_dng(
            cr3.clone(),
            Encode::Dng {
                compression: DngCompression::Lossless,
                embed_original: false,
                preview: false,
                thumbnail: false,
                crop: DngCrop::Best,
                apply_scaling: false,
                predictor: 1,
                index,
            },
        );
        let out = report.output.unwrap();
        let developed = develop(out, SCENE);
        let samples = floats(&developed);
        let mean = samples.iter().map(|&v| f64::from(v)).sum::<f64>() / samples.len() as f64;
        eprintln!(
            "frame {index}: developed {}×{}, mean {mean:.5}",
            developed.width, developed.height
        );
        means.push((developed.width, developed.height, mean));
    }
    // Two frames of one size, and not the same frame twice: the second
    // holds half of each photosite's light.
    assert_eq!((means[0].0, means[0].1), (means[1].0, means[1].1));
    let ratio = means[1].2 / means[0].2;
    assert!((0.4..0.6).contains(&ratio), "{means:?}");
    // A third does not exist.
    match convert(request(
        cr3,
        None,
        Encode::Dng {
            compression: DngCompression::Lossless,
            embed_original: false,
            preview: false,
            thumbnail: false,
            crop: DngCrop::Best,
            apply_scaling: false,
            predictor: 1,
            index: 2,
        },
    )) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "encode.index"),
        other => panic!("expected encode.index, got {other:?}"),
    }
}

#[test]
fn a_rafs_dng_develops_as_the_raf_does() {
    let raf = images("xtrans_test.RAF");
    let dng = to_dng(
        raf.clone(),
        dng_encode(DngCompression::Lossless, 1, DngCrop::None),
    )
    .output
    .unwrap();
    let from_raf = develop(raf, SCENE);
    let from_dng = develop(dng, SCENE);
    let (a, b) = (floats(&from_raf), floats(&from_dng));
    assert_eq!(
        (from_raf.width, from_raf.height),
        (from_dng.width, from_dng.height)
    );
    let detail = from_raf
        .render
        .as_ref()
        .and_then(raw_detail)
        .expect("RawDevelop reports");
    assert!(detail.contains("Markesteijn"), "{detail}");
    let max = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    eprintln!("RAF vs its DNG, Scene: max |Δ| {max:e}");
    assert!(max < 1e-5, "max {max}");
}

/// The value of tag `tag` in IFD0 of a little-endian TIFF, as stored.
fn ifd0_value(file: &[u8], tag: u16) -> Option<Vec<u8>> {
    let u16_at = |o: usize| u16::from_le_bytes([file[o], file[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes(file[o..o + 4].try_into().unwrap());
    let ifd = u32_at(4) as usize;
    for i in 0..u16_at(ifd) as usize {
        let e = ifd + 2 + 12 * i;
        if u16_at(e) != tag {
            continue;
        }
        let size = match u16_at(e + 2) {
            3 => 2,
            4 | 9 => 4,
            5 | 10 | 12 => 8,
            _ => 1,
        };
        let len = u32_at(e + 4) as usize * size;
        let at = if len <= 4 {
            e + 8
        } else {
            u32_at(e + 8) as usize
        };
        return Some(file[at..at + len].to_vec());
    }
    None
}

#[test]
fn the_original_file_travels_inside_and_comes_back_byte_for_byte() {
    let cr2 = images("raw_test.CR2");
    let report = convert(ConvertRequest {
        source: Source::Path(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/images/raw_test.CR2")
                .to_string_lossy()
                .into_owned(),
        ),
        ..request(
            Vec::new(),
            None,
            Encode::Dng {
                compression: DngCompression::Lossless,
                embed_original: true,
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
    assert!(report.dng.as_ref().unwrap().original_embedded);
    let out = report.output.unwrap();
    let data = ifd0_value(&out, 50828).expect("OriginalRawFileData");
    let digest = ifd0_value(&out, 50973).expect("OriginalRawFileDigest");
    assert_eq!(
        digest,
        md5::compute(&data).0.to_vec(),
        "the digest is of the tag's data"
    );
    assert_eq!(ifd0_value(&out, 50827).unwrap(), b"raw_test.CR2\0");
    // The data fork: its length, an index from the fork's start, zlib
    // blocks of 64 KiB.
    let be = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
    assert_eq!(be(0), cr2.len());
    let blocks = cr2.len().div_ceil(65536);
    let mut back = Vec::new();
    for b in 0..blocks {
        let mut z = flate2::read::ZlibDecoder::new(&data[be(4 + 4 * b)..be(8 + 4 * b)]);
        std::io::Read::read_to_end(&mut z, &mut back).unwrap();
    }
    assert!(back == cr2, "the original comes back byte for byte");
}

#[test]
fn previews_and_the_thumbnail_are_upright_under_ifd0s_orientation() {
    let nef = raws("nikon_df_portrait.NEF");
    let report = to_dng(
        nef.clone(),
        Encode::Dng {
            compression: DngCompression::Lossless,
            embed_original: false,
            preview: true,
            thumbnail: true,
            crop: DngCrop::Best,
            apply_scaling: false,
            predictor: 1,
            index: 0,
        },
    );
    let written = report.dng.unwrap();
    assert!(
        written.preview && written.thumbnail && written.maker_note,
        "{written:?}"
    );
    let dng = report.output.unwrap();
    // The camera's MakerNote, in Adobe's private form.
    let private = ifd0_value(&dng, 50740).unwrap();
    assert_eq!(&private[..10], b"Adobe\0MakN");
    assert_eq!(&private[14..16], b"MM", "a Nikon's byte order");
    let info = probe(Source::Bytes(dng.clone())).unwrap();
    assert_eq!(
        (info.orientation, info.exif_orientation),
        (Some(1), Some(6))
    );
    // Stored as the sensor lies; turned upright when read.
    let preview = convert(request(
        dng.clone(),
        Some(RawMode::EmbeddedPreview),
        Encode::Pixels {
            sample: PixelSample::U8,
        },
    ))
    .unwrap();
    assert!(
        preview.height > preview.width,
        "{}×{}",
        preview.width,
        preview.height
    );
    assert_eq!(preview.height.max(preview.width), 1024);
    let developed = develop(dng, LINEAR_DEVELOP);
    assert!(developed.height > developed.width);
    // A Canon CR3 keeps its MakerNote apart: none travels, and the report
    // says so.
    let written = to_dng(
        raws("canon_r5.CR3"),
        dng_encode(DngCompression::Lossless, 1, DngCrop::Best),
    )
    .dng
    .unwrap();
    assert!(!written.maker_note);
    assert!(
        written.notes.iter().any(|n| n.contains("MakerNote")),
        "{:?}",
        written.notes
    );
}

#[test]
fn a_dngs_own_colour_and_opcodes_travel_into_its_new_dng() {
    // The Pentax: its two matrices, analog balance and neutral, verbatim.
    let pentax = raws("pentax_kx.DNG");
    let source_info = probe(Source::Bytes(pentax.clone())).unwrap();
    let out = to_dng(
        pentax.clone(),
        dng_encode(DngCompression::Lossless, 3, DngCrop::None),
    );
    let written = out.dng.as_ref().unwrap();
    assert_eq!(written.matrices, vec!["ColorMatrix1", "ColorMatrix2"]);
    let out_info = probe(Source::Bytes(out.output.clone().unwrap())).unwrap();
    assert_eq!(out_info.camera_profile, source_info.camera_profile);
    assert_eq!(out_info.as_shot_white, source_info.as_shot_white);

    // The Sigma's OpcodeList3 (WarpRectilinear, GainMap) travels with its
    // stored image unchanged ...
    let sigma = raws("sigma_fp_12bit.DNG");
    let out = to_dng(
        sigma.clone(),
        dng_encode(DngCompression::Uncompressed, 1, DngCrop::None),
    );
    assert_eq!(out.dng.as_ref().unwrap().opcode_lists, 1);
    let info = probe(Source::Bytes(out.output.unwrap()))
        .unwrap()
        .dng
        .unwrap();
    assert_eq!(info.opcodes3, vec![1, 9]);
    // ... and is refused where its values would move.
    let refused = transcode(request(
        sigma,
        None,
        dng_with(DngCompression::Lossless, 1, DngCrop::None, true, false),
    ))
    .unwrap_err();
    assert!(
        matches!(&refused, PixlError::InvalidRequest { field, .. } if field == "encode.apply_scaling"),
        "{refused:?}"
    );
    // A crop that moves the stored image's origin under opcodes.
    let raw = raw_dir(8, 8, 1, 16, 32803, 1)
        .short(33421, &[2, 2])
        .byte(33422, &[0, 1, 1, 2])
        .long(50829, &[2, 2, 8, 8])
        .undefined(
            51022,
            &[0, 0, 0, 1, 0, 0, 0, 1, 1, 3, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        );
    let raw = Dir {
        blobs: vec![le16(&[1000; 64])],
        ..raw
    };
    let file = tiff(vec![
        dng_root(raw)
            .srational(50721, &XYZ_TO_CAMERA)
            .short(50778, &[21]),
    ]);
    let refused = transcode(request(
        file.clone(),
        None,
        dng_encode(DngCompression::Lossless, 1, DngCrop::ActiveArea),
    ))
    .unwrap_err();
    assert!(
        matches!(&refused, PixlError::InvalidRequest { field, .. } if field == "encode.crop"),
        "{refused:?}"
    );
    assert!(
        transcode(request(
            file,
            None,
            dng_encode(DngCompression::Lossless, 1, DngCrop::None)
        ))
        .is_ok()
    );
    // A DNG has no camera original to embed.
    let refused = transcode(request(
        raws("leica_m9.DNG"),
        None,
        dng_with(DngCompression::Lossless, 1, DngCrop::None, false, true),
    ))
    .unwrap_err();
    assert!(
        matches!(&refused, PixlError::InvalidRequest { field, .. } if field == "encode.embed_original"),
        "{refused:?}"
    );
}

/// CFAPlaneColor [2, 1, 0]: the source's per-plane colour tags are in that
/// order, so the new DNG keeps the order and states it (DNG 1.7.1,
/// CFAPlaneColor); a NoiseProfile standing in IFD0 travels too.
#[test]
fn a_dngs_plane_order_and_ifd0_noise_profile_travel_into_its_new_dng() {
    let raw = raw_dir(16, 16, 1, 16, 32803, 1)
        .short(33421, &[2, 2])
        .byte(33422, &[0, 1, 1, 2])
        .byte(50710, &[2, 1, 0])
        .long(50717, &[65535]);
    let raw = Dir {
        blobs: vec![le16(&pattern(16, 16, 1, 40000))],
        ..raw
    };
    let profile: Vec<u8> = [2e-4f64, 3e-6]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let root = dng_root(Dir::default().long(254, &[1]))
        .srational(50721, &XYZ_TO_CAMERA)
        .short(50778, &[21])
        .rational(50728, &[0.5, 1.0, 0.75])
        .put(51041, 12, profile.clone());
    let file = tiff(vec![root, raw]);
    let out = to_dng(
        file.clone(),
        dng_encode(DngCompression::Uncompressed, 1, DngCrop::None),
    )
    .output
    .unwrap();
    assert_eq!(ifd0_value(&out, 50710), Some(vec![2, 1, 0]));
    assert_eq!(ifd0_value(&out, 51041), Some(profile));
    let pixels = |data: Vec<u8>| u16s(&develop(data, LINEAR_DEVELOP.clone()));
    assert!(pixels(file) == pixels(out), "the colour moved");
}

#[test]
fn a_scene_develop_is_bit_identical_whatever_the_thread_count() {
    let dng = to_dng(
        images("raw_test.CR2"),
        dng_encode(DngCompression::Lossless, 1, DngCrop::None),
    )
    .output
    .unwrap();
    let one = convert(ConvertRequest {
        threads: 1,
        limits: None,
        ..request(
            dng.clone(),
            Some(SCENE),
            Encode::Pixels {
                sample: PixelSample::F32,
            },
        )
    })
    .unwrap();
    let seven = convert(ConvertRequest {
        threads: 7,
        limits: None,
        ..request(
            dng,
            Some(SCENE),
            Encode::Pixels {
                sample: PixelSample::F32,
            },
        )
    })
    .unwrap();
    assert!(one.output == seven.output);
}

// ── the linear DNG ───────────────────────────────────────────────────────────

fn linear_dng(
    data: Vec<u8>,
    mode: RawMode,
    compression: LinearDngCompression,
    colour: ColourPolicy,
) -> Result<ConvertReport, PixlError> {
    let colour = auto_color(Some(&mode), colour);
    convert(ConvertRequest {
        colour,
        metadata: MetadataPolicy {
            exif: true,
            ..MetadataPolicy::strip_all()
        },
        ..request(data, Some(mode), Encode::LinearDng { compression })
    })
}

#[test]
fn a_scene_frame_is_stored_exactly_with_its_headroom_in_the_baseline_exposure() {
    let cr2 = images("raw_test.CR2");
    let frame = floats(&develop(cr2.clone(), SCENE));
    let max = frame.iter().fold(0f32, |a, &b| a.max(b));
    let k = max.log2().ceil() as i32;
    for compression in [
        LinearDngCompression::Uncompressed,
        LinearDngCompression::Deflate,
    ] {
        let report = linear_dng(cr2.clone(), SCENE, compression, ColourPolicy::Preserve).unwrap();
        let written = report.dng.clone().unwrap();
        eprintln!(
            "Scene → LinearDng {compression:?}: {} bytes, {written:?}",
            report.output_bytes
        );
        assert_eq!(written.baseline_exposure, Some(k.max(0) as f32));
        assert!(!report.colour.icc_written && !report.colour.cicp_written);
        let file = report.output.unwrap();
        let info = probe(Source::Bytes(file)).unwrap();
        let dng = info.dng.unwrap();
        assert!(dng.linear && dng.floating_point);
        assert_eq!(dng.baseline_exposure, Some(k.max(0) as f32));
        assert!(info.lens.is_some(), "the camera's EXIF travels");
    }
}

#[test]
fn a_linear_develop_round_trips_through_a_16_bit_linear_dng() {
    let cr2 = images("raw_test.CR2");
    let frame = u16s(&develop(cr2.clone(), LINEAR_DEVELOP));
    for compression in [
        LinearDngCompression::Uncompressed,
        LinearDngCompression::Lossless { predictor: 1 },
        LinearDngCompression::Lossless { predictor: 6 },
    ] {
        let report = linear_dng(
            cr2.clone(),
            LINEAR_DEVELOP,
            compression,
            ColourPolicy::Preserve,
        )
        .unwrap();
        assert_eq!(report.dng.as_ref().unwrap().baseline_exposure, Some(0.0));
        let file = report.output.unwrap();
        // Its ColorMatrix1 is sRGB's: developed again, linear, it is the
        // same frame below Develop's highlight knee (Pass 94b). Above it the
        // second develop bends what the first already bent (1339 codes at
        // worst), so only pixels whose largest code is below the knee's
        // start are compared (changed after seeing that figure; the bar of
        // one code is unchanged). Rounding is monotone, so such a pixel was
        // below 0.8 in linear light and the knee left it alone.
        let knee = (0.8f32 * 65535.0).round() as u16;
        let again = u16s(&develop(file, LINEAR_DEVELOP));
        let below: Vec<i32> = again
            .as_chunks::<3>()
            .0
            .iter()
            .zip(frame.as_chunks::<3>().0)
            .filter(|(_, b)| b.iter().all(|&v| v < knee))
            .flat_map(|(a, b)| (0..3).map(move |c| (i32::from(a[c]) - i32::from(b[c])).abs()))
            .collect();
        assert!(
            below.len() > frame.len() / 2,
            "{} samples below the knee",
            below.len()
        );
        let worst = below.iter().copied().max().unwrap();
        assert!(worst <= 1, "{compression:?}: {worst}");
    }
}

#[test]
fn a_linear_dng_refuses_what_it_cannot_state() {
    let cr2 = images("raw_test.CR2");
    let field = |r: Result<ConvertReport, PixlError>| match r.unwrap_err() {
        PixlError::InvalidRequest { field, .. } => field,
        other => panic!("{other:?}"),
    };
    // Not linear light.
    assert_eq!(
        field(linear_dng(
            cr2.clone(),
            LINEAR_DEVELOP,
            LinearDngCompression::Uncompressed,
            ColourPolicy::ConvertTo {
                to: ColourSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
        )),
        "colour"
    );
    assert_eq!(
        field(linear_dng(
            cr2.clone(),
            RawMode::Develop {
                scaling: true,
                demosaic: true,
                white_balance: true,
                calibrate: true,
                srgb_gamma: true,
                crop: DngCrop::Best,
                resolution: RawResolution::Full,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
            },
            LinearDngCompression::Uncompressed,
            ColourPolicy::Preserve,
        )),
        "colour"
    );
    // Lossless JPEG holds integers; deflate here is for floats.
    assert_eq!(
        field(linear_dng(
            cr2.clone(),
            SCENE,
            LinearDngCompression::Lossless { predictor: 1 },
            ColourPolicy::Preserve,
        )),
        "encode.compression"
    );
    assert_eq!(
        field(linear_dng(
            cr2.clone(),
            LINEAR_DEVELOP,
            LinearDngCompression::Deflate,
            ColourPolicy::Preserve,
        )),
        "encode.compression"
    );
    assert_eq!(
        field(linear_dng(
            cr2,
            LINEAR_DEVELOP,
            LinearDngCompression::Lossless { predictor: 9 },
            ColourPolicy::Preserve,
        )),
        "encode.compression.predictor"
    );
}

#[test]
fn the_cfa_and_black_patterns_start_at_the_active_areas_corner_as_libraw_reads_them() {
    // X-Trans, as Fujifilm lays it out from the active area's corner.
    const XTRANS: [u8; 36] = [
        1, 1, 0, 1, 1, 2, //
        1, 1, 2, 1, 1, 0, //
        2, 0, 1, 0, 2, 1, //
        1, 1, 2, 1, 1, 0, //
        1, 1, 0, 1, 1, 2, //
        0, 2, 1, 2, 0, 1, //
    ];
    // Active areas whose corner is off a multiple of 6 (and of 2).
    for (top, left) in [(0u32, 0u32), (2, 4), (4, 2), (6, 8)] {
        let (w, h) = (48u32, 36u32);
        let raw = raw_dir(w, h, 1, 16, 32803, 1)
            .short(33421, &[6, 6])
            .byte(33422, &XTRANS)
            .short(50713, &[2, 2])
            .long(50714, &[100, 110, 120, 130])
            .long(50717, &[16000])
            .long(50829, &[top, left, h, w]);
        let raw = Dir {
            blobs: vec![le16(&pattern(w as usize, h as usize, 1, 9000))],
            ..raw
        };
        let file = tiff(vec![
            dng_root(raw)
                .srational(50721, &XYZ_TO_CAMERA)
                .short(50778, &[21]),
        ]);
        let info = probe(Source::Bytes(file)).unwrap();
        let geom = info.dng.unwrap().geometry.unwrap();
        assert_eq!((geom.active_area.x, geom.active_area.y), (left, top));
        assert_eq!(
            (geom.active_area.width, geom.active_area.height),
            (w - left, h - top)
        );
        assert_eq!(geom.orientation, 1);
    }
}

// ── the camera's colour (Pass 66) ────────────────────────────────────────────

/// A 16 × 16 RGGB DNG whose red, green and blue photosites hold `rgb`
/// (fractions of white, rounded to the 16-bit code), with the colour `root`
/// adds; and the camera values the develop reads.
fn rggb_of(rgb: [f64; 3], root: impl Fn(Dir) -> Dir) -> (Vec<u8>, [f64; 3]) {
    let code = rgb.map(|v| (v * 65535.0).round());
    let mosaic: Vec<u16> = (0..256)
        .map(|i| code[[[0, 1], [1, 2]][(i / 16) % 2][i % 2]] as u16)
        .collect();
    let raw = raw_dir(16, 16, 1, 16, 32803, 1)
        .short(33421, &[2, 2])
        .byte(33422, &[0, 1, 1, 2])
        .long(50717, &[65535]);
    let raw = Dir {
        blobs: vec![le16(&mosaic)],
        ..raw
    };
    (tiff(vec![root(dng_root(raw))]), code.map(|c| c / 65535.0))
}

/// A Canon's ColorMatrix1 (A), beside `XYZ_TO_CAMERA` (D65).
const CM_A: [f64; 9] = [
    0.5309, -0.0229, -0.0336, -0.6241, 1.3265, 0.3337, -0.0817, 0.1215, 0.6664,
];
const FM_A: [f64; 9] = [
    0.7868, 0.0092, 0.1683, 0.2291, 0.8615, -0.0906, 0.0027, -0.4752, 1.2976,
];
const FM_D65: [f64; 9] = [
    0.7643, 0.1424, 0.0576, 0.2850, 0.9020, -0.1870, 0.0145, -0.1890, 1.0000,
];
const CC_A: [f64; 9] = [1.02, 0.01, 0.0, 0.0, 1.0, 0.0, 0.0, 0.02, 0.97];
const CC_D65: [f64; 9] = [0.99, 0.0, 0.0, 0.01, 1.0, 0.0, 0.0, 0.0, 1.03];
const ANALOG_BALANCE: [f64; 3] = [1.0, 1.0, 0.95];
const NEUTRAL: [f64; 3] = [0.55, 1.0, 0.75];

/// IFD0 with two calibrations (A, D65), each with its camera calibration
/// and, with `forward`, its forward matrix; an analog balance and NEUTRAL.
fn profiled(d: Dir, forward: [bool; 2]) -> Dir {
    let mut d = d
        .srational(50721, &CM_A)
        .short(50778, &[17])
        .srational(50722, &XYZ_TO_CAMERA)
        .short(50779, &[21])
        .srational(50723, &CC_A)
        .srational(50724, &CC_D65)
        .rational(50727, &ANALOG_BALANCE)
        .rational(50728, &NEUTRAL);
    if forward[0] {
        d = d.srational(50964, &FM_A);
    }
    if forward[1] {
        d = d.srational(50965, &FM_D65);
    }
    d
}

type M3 = [[f64; 3]; 3];

fn m3(v: &[f64]) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| v[3 * r + c]))
}

fn mul3(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

fn apply(a: &M3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| (0..3).map(|k| a[r][k] * v[k]).sum())
}

fn inv3(m: &M3) -> M3 {
    let c = |r: usize, k: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    let det: f64 = (0..3).map(|k| m[0][k] * c(0, k)).sum();
    std::array::from_fn(|r| std::array::from_fn(|k| c(k, r) / det))
}

fn diag(v: [f64; 3]) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| if r == c { v[r] } else { 0.0 }))
}

fn xyz_of(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Linear PixlRGB (the working space a Scene frame is in) → XYZ, from its
/// primaries and D65.
/// PixlRGB's primaries (the working space's).
const PIXLRGB_PRIMARIES_XY: [[f64; 2]; 3] =
    [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]];

fn working_to_xyz() -> M3 {
    let p = PIXLRGB_PRIMARIES_XY.map(|[x, y]| xyz_of(x, y));
    let m: M3 = std::array::from_fn(|r| std::array::from_fn(|c| p[c][r]));
    let s = apply(&inv3(&m), xyz_of(0.3127, 0.3290));
    mul3(&m, &diag(s))
}

/// The synthetic DNGs' camera → working matrix (D65, as-shot neutral 1):
/// the colour-matrix path (`raw_scene::camera_to_rgb`, pitfalls 69) — each
/// row of `ColorMatrix · working→XYZ` normalised to sum to 1, then inverted,
/// not a plain inverse.
fn synthetic_camera_to_working() -> M3 {
    let mut rgb_to_camera = mul3(&m3(&XYZ_TO_CAMERA), &working_to_xyz());
    for row in rgb_to_camera.iter_mut() {
        let sum: f64 = row.iter().sum();
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
    inv3(&rgb_to_camera)
}

/// Bradford's adaptation from white `from` to white `to`.
fn bradford(from: [f64; 3], to: [f64; 3]) -> M3 {
    let b = m3(&[
        0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296,
    ]);
    let (s, d) = (apply(&b, from), apply(&b, to));
    mul3(
        &inv3(&b),
        &mul3(&diag([d[0] / s[0], d[1] / s[1], d[2] / s[2]]), &b),
    )
}

/// DNG 1.7.1 chapter 6, the forward-matrix case, written out on its own:
/// camera → XYZ D50 = FM · D · (AB · CC)⁻¹, with FM and CC weighted `g` on
/// the A calibration, each FM row scaled so that (1, 1, 1) is D50, and
/// D = diag(1 / ReferenceNeutral), ReferenceNeutral = (AB · CC)⁻¹ · n;
/// then Bradford to D65 and into the working space. For the camera's own
/// values.
fn specification(g: f64, n: [f64; 3]) -> M3 {
    let d50 = xyz_of(0.3457, 0.3585);
    let norm = |fm: &[f64]| -> M3 {
        let m = m3(fm);
        std::array::from_fn(|r| {
            let sum: f64 = m[r].iter().sum();
            m[r].map(|v| v * d50[r] / sum)
        })
    };
    let blend = |a: &M3, b: &M3| -> M3 {
        std::array::from_fn(|r| std::array::from_fn(|c| g * a[r][c] + (1.0 - g) * b[r][c]))
    };
    let fm = blend(&norm(&FM_A), &norm(&FM_D65));
    let cc = blend(&m3(&CC_A), &m3(&CC_D65));
    let abcc = mul3(&diag(ANALOG_BALANCE), &cc);
    let reference = apply(&inv3(&abcc), n);
    let d = diag(reference.map(|v| 1.0 / v));
    let to_d50 = mul3(&fm, &mul3(&d, &inv3(&abcc)));
    let working = working_to_xyz();
    let d65 = apply(&working, [1.0; 3]);
    mul3(&inv3(&working), &mul3(&bradford(d50, d65), &to_d50))
}

fn scene_f32(data: Vec<u8>, colour: CameraColour, threads: u32) -> ConvertReport {
    convert(ConvertRequest {
        threads,
        ..request(
            data,
            Some(coloured(&SCENE, colour)),
            Encode::Pixels {
                sample: PixelSample::F32,
            },
        )
    })
    .unwrap()
}

#[test]
fn forward_matrices_take_the_camera_through_d50_as_the_specification_says() {
    let (file, u) = rggb_of([0.30, 0.45, 0.35], |d| profiled(d, [true, true]));
    let report = scene_f32(file.clone(), CameraColour::Container, 4);
    // The weight the develop took, from its report line: the temperature it
    // settled on for this neutral, weighted in inverse temperature — not
    // 4500 K assumed, which this neutral does not settle at.
    let detail = report
        .render
        .as_ref()
        .and_then(raw_detail)
        .expect("the develop reports its matrices");
    assert!(detail.contains("ForwardMatrix"), "{detail}");
    let at = detail.find("weight ").expect(detail) + "weight ".len();
    let digits: String = detail[at..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let g: f64 = digits.parse().expect(detail);
    // The specification reads the camera's own values; the develop reads
    // them balanced (× max(n)/n), so a balanced neutral is 1: the same
    // matrix scaled by max(n), which is 1 here.
    let want = apply(&specification(g, NEUTRAL), u);
    let colour = &floats(&report)[3 * (8 * 16 + 8)..][..3];
    let px = colour;
    for c in 0..3 {
        assert!(
            (f64::from(px[c]) - want[c]).abs() < 1e-5,
            "{px:?} against the specification's {want:?}"
        );
    }
    // A grey under the as-shot light (the neutral's own proportions) is
    // white in the working space, at its own level: exactly in the specification,
    // and to the 16-bit codes the grey was stored in (half a code, through
    // the multipliers and the matrix, is under 3e-5) in the develop.
    let white = apply(&specification(g, NEUTRAL), NEUTRAL.map(|v| 0.4 * v));
    assert!(white.iter().all(|v| (v - 0.4).abs() < 1e-12), "{white:?}");
    let (grey, _) = rggb_of(NEUTRAL.map(|v| 0.4 * v), |d| profiled(d, [true, true]));
    let grey = scene_f32(grey, CameraColour::Container, 4);
    let px = &floats(&grey)[3 * (8 * 16 + 8)..][..3];
    assert!(px.iter().all(|v| (v - 0.4).abs() < 3e-5), "{px:?}");
    // The colour-matrix path on the same file gives the grey the same
    // white and the colour other numbers.
    let (colour_matrix, _) = rggb_of([0.30, 0.45, 0.35], |d| profiled(d, [false, false]));
    let cm = scene_f32(colour_matrix, CameraColour::Container, 4);
    let detail = cm
        .render
        .as_ref()
        .and_then(raw_detail)
        .expect("RawDevelop reports");
    assert!(detail.contains("ColorMatrix"), "{detail}");
    let other = &floats(&cm)[3 * (8 * 16 + 8)..][..3];
    eprintln!("the colour: forward {colour:?}, colour matrix {other:?}");
    assert!(
        other
            .iter()
            .zip(&want)
            .any(|(a, b)| (f64::from(*a) - b).abs() > 1e-3)
    );
    // Any thread count.
    let one = scene_f32(file.clone(), CameraColour::Container, 1);
    let seven = scene_f32(file, CameraColour::Container, 7);
    assert!(one.output == seven.output && one.output == report.output);
}

#[test]
fn forward_matrices_take_part_only_when_every_calibration_has_one() {
    let (file, _) = rggb_of([0.30, 0.45, 0.35], |d| profiled(d, [true, false]));
    let info = probe(Source::Bytes(file.clone())).unwrap();
    assert!(info.dng.unwrap().has_forward_matrix, "the tag is there");
    let profile = info.camera_profile.unwrap();
    assert!(
        profile
            .illuminants
            .iter()
            .all(|i| i.forward_matrix.is_none())
    );
    let report = scene_f32(file, CameraColour::Container, 4);
    let detail = report
        .render
        .as_ref()
        .and_then(raw_detail)
        .expect("RawDevelop reports");
    assert!(detail.contains("ColorMatrix"), "{detail}");
    assert!(!detail.contains("ForwardMatrix"), "{detail}");
}

/// `mode` with its colour from `colour`.
fn coloured(mode: &RawMode, colour: CameraColour) -> RawMode {
    let mut mode = mode.clone();
    if let RawMode::Develop { colour: c, .. } | RawMode::Scene { colour: c, .. } = &mut mode {
        *c = colour;
    }
    mode
}

/// `mode` at one pixel per cell of the filter array.
fn per_cell(mode: &RawMode) -> RawMode {
    let mut mode = mode.clone();
    if let RawMode::Develop { resolution, .. } | RawMode::Scene { resolution, .. } = &mut mode {
        *resolution = RawResolution::Cell;
    }
    mode
}

fn stated_back_develops_as_the_file_does(name: &str, data: &[u8]) -> bool {
    let Some(profile) = probe(Source::Bytes(data.to_vec())).unwrap().camera_profile else {
        eprintln!("{name}: no camera profile");
        return false;
    };
    for mode in [per_cell(&LINEAR_DEVELOP), per_cell(&SCENE)] {
        let sample = match mode {
            RawMode::Scene { .. } => PixelSample::F32,
            _ => PixelSample::U16,
        };
        let run = |colour| {
            convert(request(
                data.to_vec(),
                Some(coloured(&mode, colour)),
                Encode::Pixels { sample },
            ))
        };
        let own = run(CameraColour::Container);
        let stated = run(CameraColour::Stated(profile.clone()));
        match (&own, &stated) {
            (Ok(a), Ok(b)) => {
                assert!(a.output == b.output, "{name} {mode:?}: the bytes differ");
            }
            (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string(), "{name}"),
            _ => panic!("{name} {mode:?}: {own:?} against {stated:?}"),
        }
    }
    eprintln!(
        "{name}: {} calibration(s), forward matrices {}, stated back byte for byte",
        profile.illuminants.len(),
        profile
            .illuminants
            .iter()
            .all(|i| i.forward_matrix.is_some())
    );
    true
}

#[test]
fn a_files_own_profile_stated_back_develops_as_the_file_does() {
    let (synthetic, _) = rggb_of([0.30, 0.45, 0.35], |d| profiled(d, [true, true]));
    assert!(stated_back_develops_as_the_file_does(
        "synthetic",
        &synthetic
    ));
    let mut profiled_files = 0;
    for name in [
        "adobe_lossy_cfa.DNG",
        "adobe_lossy_rgb.DNG",
        "canon_350d_portrait.CR2",
        "canon_r5.CR3",
        "canon_r6m2.CR3",
        "fujifilm_gfx100s.RAF",
        "iphone12pro_proraw.DNG",
        "leica_m9.DNG",
        "leica_monochrom.DNG",
        "nikon_df_portrait.NEF",
        "olympus_e410.ORF",
        "panasonic_lx7.RW2",
        "pentax_kx.DNG",
        "sigma_fp_12bit.DNG",
        "sony_a7m4.ARW",
        "sony_a7r4.ARW",
    ] {
        profiled_files += usize::from(stated_back_develops_as_the_file_does(name, &raws(name)));
    }
    for name in ["raw_test.CR2", "xtrans_test.RAF"] {
        profiled_files += usize::from(stated_back_develops_as_the_file_does(name, &images(name)));
    }
    // Every colour fixture but the Monochrom's has one.
    assert_eq!(profiled_files, 17);
}

#[test]
fn a_dngs_own_forward_matrices_are_read_and_applied() {
    let data = raws("adobe_lossy_rgb.DNG");
    let info = probe(Source::Bytes(data.clone())).unwrap();
    assert!(info.dng.unwrap().has_forward_matrix);
    let profile = info.camera_profile.unwrap();
    assert!(
        profile
            .illuminants
            .iter()
            .all(|i| i.forward_matrix.is_some())
    );
    let develop = |colour| {
        u16s(
            &convert(request(
                data.clone(),
                Some(coloured(&LINEAR_DEVELOP, colour)),
                Encode::Pixels {
                    sample: PixelSample::U16,
                },
            ))
            .unwrap(),
        )
    };
    let forward = develop(CameraColour::Container);
    let without = develop(CameraColour::Stated(CameraProfile {
        illuminants: profile
            .illuminants
            .iter()
            .map(|i| ProfileIlluminant {
                forward_matrix: None,
                ..i.clone()
            })
            .collect(),
        ..profile.clone()
    }));
    let moved: Vec<f64> = forward
        .iter()
        .zip(&without)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .collect();
    let mean = moved.iter().sum::<f64>() / moved.len() as f64;
    let max = moved.iter().cloned().fold(0.0, f64::max);
    eprintln!(
        "adobe_lossy_rgb: the forward matrices against the colour matrices, mean {mean:.1}, max {max} of 65535"
    );
    assert!(mean > 1.0, "the forward matrices took part");
}

#[test]
fn a_stated_profile_is_checked_before_a_byte_is_read() {
    let bad = CameraProfile {
        illuminants: vec![ProfileIlluminant {
            light: ProfileLight::D65,
            color_matrix: [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]],
            camera_calibration: None,
            forward_matrix: None,
        }],
        analog_balance: None,
    };
    let refused = convert(request(
        Vec::new(),
        Some(coloured(&SCENE, CameraColour::Stated(bad))),
        Encode::Pixels {
            sample: PixelSample::F32,
        },
    ));
    assert!(
        matches!(&refused, Err(PixlError::InvalidRequest { field, .. }) if field == "raw.colour.illuminants[0].color_matrix"),
        "{refused:?}"
    );
}

// ── the opcode lists on the mosaic (Pass 60) ─────────────────────────────────

/// One opcode as stored: ID, version 1.3, `flags`, parameters.
fn opcode(id: u32, flags: u32, params: &[u8]) -> Vec<u8> {
    let mut v = id.to_be_bytes().to_vec();
    v.extend_from_slice(&0x0103_0000u32.to_be_bytes());
    v.extend_from_slice(&flags.to_be_bytes());
    v.extend_from_slice(&(params.len() as u32).to_be_bytes());
    v.extend_from_slice(params);
    v
}

fn opcode_list(ops: &[Vec<u8>]) -> Vec<u8> {
    let mut v = (ops.len() as u32).to_be_bytes().to_vec();
    ops.iter().for_each(|o| v.extend_from_slice(o));
    v
}

fn be32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}

fn mosaic_of(
    data: Vec<u8>,
    scaling: bool,
    dng_opcodes: DngOpcodes,
) -> Result<ConvertReport, PixlError> {
    let mode = RawMode::Develop {
        scaling,
        demosaic: false,
        white_balance: false,
        calibrate: false,
        srgb_gamma: false,
        crop: DngCrop::None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes,
    };
    let mut report = convert(ConvertRequest {
        // A name for the grey mosaic; Assign moves no sample.
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::GenericGray22,
        },
        ..request(
            data.clone(),
            Some(mode.clone()),
            Encode::Pixels {
                sample: PixelSample::U16,
            },
        )
    })?;
    report.dng_opcodes = opcode_lines(&data, &mode).unwrap_or_default();
    Ok(report)
}

#[test]
fn each_list_runs_where_the_specification_places_it() {
    // A 16 × 12 RGGB DNG whose LinearizationTable doubles the stored
    // values, black 1000 and white 15000 after it. OpcodeList1 trims the
    // image to rows 2..10 and columns 4..14, then adds a delta per row of
    // the trimmed image to the stored values (before the table doubles
    // them); OpcodeList2 scales each column of the linear values.
    let (w, h) = (16u32, 12u32);
    let values: Vec<u16> = (0..w * h)
        .map(|i| 3000 + ((i * 37) % 3000) as u16)
        .collect();
    let deltas: Vec<f32> = (0..8).map(|r| r as f32 * 40.0 - 120.0).collect();
    let scales: Vec<f32> = (0..10).map(|c| 0.8 + 0.06 * c as f32).collect();
    let mut delta = be32s(&[0, 0, 8, 10, 0, 1, 1, 1, 8]);
    deltas.iter().for_each(|d| delta.extend(d.to_be_bytes()));
    let mut scale = be32s(&[0, 0, 8, 10, 0, 1, 1, 1, 10]);
    scales.iter().for_each(|s| scale.extend(s.to_be_bytes()));
    let list1 = opcode_list(&[opcode(6, 0, &be32s(&[2, 4, 10, 14])), opcode(10, 0, &delta)]);
    let list2 = opcode_list(&[opcode(13, 0, &scale)]);
    let table: Vec<u16> = (0..8192u16).map(|v| 2 * v).collect();
    let raw = raw_dir(w, h, 1, 16, 32803, 1)
        .short(33421, &[2, 2])
        .byte(33422, &[0, 1, 1, 2])
        .short(50712, &table)
        .long(50714, &[1000])
        .long(50717, &[15000])
        .undefined(51008, &list1)
        .undefined(51009, &list2);
    let raw = Dir {
        blobs: vec![le16(&values)],
        ..raw
    };
    let file = tiff(vec![dng_root(raw)]);
    let report = mosaic_of(file.clone(), true, DngOpcodes::APPLY).unwrap();
    assert_eq!((report.width, report.height), (10, 8), "the trimmed image");
    let lines = &report.dng_opcodes;
    assert_eq!(lines.len(), 3);
    assert!(lines.iter().all(|l| l.ran), "{lines:?}");
    assert_eq!(lines[0].detail, "trimmed to 10×8 at (4, 2)");
    assert_eq!(lines[1].area, Some([0, 0, 8, 10]));
    let got = u16s(&report);
    for r in 0..8usize {
        for c in 0..10usize {
            let v = f64::from(values[(r + 2) * w as usize + c + 4]);
            let linear = 2.0 * (v + f64::from(deltas[r]));
            let x = (linear - 1000.0) / 14000.0 * f64::from(scales[c]);
            let want = (x.clamp(0.0, 1.0) * 65535.0).round();
            let g = f64::from(got[r * 10 + c]);
            assert!((g - want).abs() <= 1.0, "({r}, {c}): {g} for {want}");
        }
    }
    // Skip runs neither (no value maps here): the stored image, scaled.
    let skipped = mosaic_of(file, true, DngOpcodes::SKIP).unwrap();
    assert_eq!((skipped.width, skipped.height), (16, 12));
    assert!(skipped.dng_opcodes.iter().all(|l| !l.ran));
}

#[test]
fn an_opcode_pixl_does_not_run_is_refused_by_its_list_unless_skipped() {
    let mut warp = be32s(&[1]);
    for v in [1.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5] {
        warp.extend(v.to_be_bytes());
    }
    let with_list = |flags: u32| {
        let raw = raw_dir(16, 16, 1, 16, 32803, 1)
            .short(33421, &[2, 2])
            .byte(33422, &[0, 1, 1, 2])
            .long(50717, &[65535])
            .undefined(51009, &opcode_list(&[opcode(1, flags, &warp)]));
        let raw = Dir {
            blobs: vec![le16(&vec![16000; 256])],
            ..raw
        };
        tiff(vec![dng_root(raw)])
    };
    match mosaic_of(with_list(0), true, DngOpcodes::APPLY) {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert_eq!(field, "raw.dng_opcodes.list2");
            assert!(detail.contains("WarpRectilinear"), "{detail}");
        }
        other => panic!("{:?}", other.map(|r| r.dng_opcodes)),
    }
    let only_list1 = DngOpcodes {
        list1: OpcodeUse::Apply,
        list2: OpcodeUse::Skip,
    };
    let report = mosaic_of(with_list(0), true, only_list1).unwrap();
    assert_eq!(
        report.dng_opcodes[0].detail,
        "skipped: raw.dng_opcodes.list2 is Skip"
    );
    // Marked optional, it is skipped and said so under Apply too.
    let report = mosaic_of(with_list(1), true, DngOpcodes::APPLY).unwrap();
    let line = &report.dng_opcodes[0];
    assert!(!line.ran && line.optional, "{line:?}");
    assert!(
        line.detail.contains("PIXL does not run WarpRectilinear"),
        "{line:?}"
    );
}

/// The mean of channel `channel` of a `w`-wide frame of `spp` samples over
/// a `n × n` block at `(x, y)`.
fn block_mean(
    v: &[u16],
    w: usize,
    spp: usize,
    channel: usize,
    (x, y): (usize, usize),
    n: usize,
) -> f64 {
    let mut sum = 0.0;
    for r in y..y + n {
        for c in x..x + n {
            sum += f64::from(v[(r * w + c) * spp + channel]);
        }
    }
    sum / (n * n) as f64
}

#[test]
fn a_pixels_lens_shading_gain_maps_take_its_dark_corners_out() {
    // The Pixel 6 Pro's OpcodeList2: four GainMaps, one per photosite of
    // the 2 × 2 tile, 1.0–4.7 from the centre to the corners. The sky's
    // top corners against its top centre (linear green): 0.36 as stored,
    // 0.71–0.73 with the maps; the camera's own JPEG preview, which Google
    // rendered with its shading corrected, reads 0.78–0.80.
    let pixel = raws("google_pixel6pro.dng");
    let ratios = |opcodes: DngOpcodes| {
        let mode = match LINEAR_DEVELOP {
            RawMode::Develop {
                scaling,
                demosaic,
                white_balance,
                calibrate,
                srgb_gamma,
                crop,
                resolution,
                colour,
                ..
            } => RawMode::Develop {
                scaling,
                demosaic,
                white_balance,
                calibrate,
                srgb_gamma,
                crop,
                resolution,
                colour,
                dng_opcodes: opcodes,
            },
            _ => unreachable!(),
        };
        let mut report = convert(request(
            pixel.clone(),
            Some(mode.clone()),
            Encode::Pixels {
                sample: PixelSample::U16,
            },
        ))
        .unwrap();
        report.dng_opcodes = opcode_lines(&pixel, &mode).unwrap_or_default();
        let (w, h) = (report.width as usize, report.height as usize);
        assert_eq!((w, h), (4064, 3056));
        let v = u16s(&report);
        let centre = block_mean(&v, w, 3, 1, (w / 2 - 100, 0), 200);
        let left = block_mean(&v, w, 3, 1, (0, 0), 200) / centre;
        let right = block_mean(&v, w, 3, 1, (w - 200, 0), 200) / centre;
        (left, right, report.dng_opcodes)
    };
    let (left, right, lines) = ratios(DngOpcodes::APPLY);
    eprintln!("applied: corners {left:.3} {right:.3}");
    assert!(left > 0.65 && right > 0.65, "{left} {right}");
    assert_eq!(lines.len(), 4);
    assert!(
        lines
            .iter()
            .all(|l| l.ran && l.name == "GainMap" && l.list == 2),
        "{lines:?}"
    );
    assert_eq!(lines[0].area, Some([1, 0, 3072, 4080]));
    let (left, right, lines) = ratios(DngOpcodes::SKIP);
    eprintln!("skipped: corners {left:.3} {right:.3}");
    assert!(left < 0.45 && right < 0.45, "{left} {right}");
    assert_eq!(lines.len(), 4);
    assert!(lines.iter().all(|l| !l.ran));

    // Scene through the maps: one thread is seven.
    let scene = |threads: u32| {
        convert(ConvertRequest {
            threads,
            ..request(
                pixel.clone(),
                Some(SCENE),
                Encode::Pixels {
                    sample: PixelSample::F32,
                },
            )
        })
        .unwrap()
        .output
    };
    assert!(scene(1) == scene(7), "the thread count changed a sample");
}

#[test]
fn a_chdk_dngs_dead_photosites_are_patched_from_their_neighbours() {
    // CHDK marks the camera's bad photosites 0 and states
    // FixBadPixelsConstant (optional) in OpcodeList1.
    let chdk = raws("canon_sx130_chdk.DNG");
    let zeros = |r: &ConvertReport| u16s(r).iter().filter(|&&v| v == 0).count();
    let stored = mosaic_of(chdk.clone(), false, DngOpcodes::SKIP).unwrap();
    let patched = mosaic_of(chdk, false, DngOpcodes::APPLY).unwrap();
    let line = &patched.dng_opcodes[0];
    assert!(
        line.ran && line.optional && line.name == "FixBadPixelsConstant",
        "{line:?}"
    );
    eprintln!("{}", line.detail);
    assert_eq!(zeros(&stored), 9591);
    assert_eq!(zeros(&patched), 0);
    assert_eq!(line.detail, "9591 photosites at 0 patched");
    // Only the bad photosites moved.
    let (a, b) = (u16s(&stored), u16s(&patched));
    let moved = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(moved, 9591);
}

#[test]
fn the_writer_still_carries_the_opcode_lists_as_stored() {
    let pixel = raws("google_pixel6pro.dng");
    let out = to_dng(
        pixel.clone(),
        dng_encode(DngCompression::Lossless, 1, DngCrop::None),
    );
    assert_eq!(out.dng.as_ref().unwrap().opcode_lists, 2);
    let written = out.output.unwrap();
    for tag in [51009u16, 51022] {
        let list = ifd0_value(&written, tag).expect("the list");
        let found = pixel.windows(list.len()).any(|w| w == list.as_slice());
        assert!(found, "tag {tag}: the source's bytes, verbatim");
    }
}

#[test]
fn probe_reads_opcodelist3s_parameters() {
    let info = probe(Source::Bytes(raws("google_pixel6pro.dng"))).unwrap();
    let dng = info.dng.unwrap();
    assert_eq!(dng.opcodes2, vec![9, 9, 9, 9]);
    assert_eq!(dng.opcode_list3.len(), 1);
    let warp = &dng.opcode_list3[0];
    assert_eq!(
        (warp.name.as_str(), warp.optional),
        ("WarpRectilinear", true)
    );
    match &warp.params {
        Some(DngOpcodeParams::WarpRectilinear { planes, centre }) => {
            assert_eq!(planes.len(), 1);
            assert!(centre.iter().all(|c| (0.0..=1.0).contains(c)), "{centre:?}");
        }
        other => panic!("{other:?}"),
    }
    let sigma = probe(Source::Bytes(raws("sigma_fp_12bit.DNG")))
        .unwrap()
        .dng
        .unwrap();
    match (&sigma.opcode_list3[0].params, &sigma.opcode_list3[1].params) {
        (
            Some(DngOpcodeParams::WarpRectilinear { planes, .. }),
            Some(DngOpcodeParams::GainMap(g)),
        ) => {
            assert_eq!(planes.len(), 3);
            assert_eq!((g.points_v, g.points_h, g.map_planes), (32, 32, 3));
            assert_eq!(g.gains.len(), 32 * 32 * 3);
        }
        other => panic!("{other:?}"),
    }
}

// ── OpcodeList3 as a LensCorrection (Pass 61) ────────────────────────────────

fn be64s(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}

/// One opcode as stored, with its DNG `version` stated.
fn opcode_at(id: u32, version: [u8; 4], flags: u32, params: &[u8]) -> Vec<u8> {
    let mut v = opcode(id, flags, params);
    v[4..8].copy_from_slice(&version);
    v
}

/// WarpRectilinear's parameters: a coefficient set per plane, the centre.
fn warp_rectilinear(planes: &[[f64; 6]], centre: [f64; 2]) -> Vec<u8> {
    let mut p = be32s(&[planes.len() as u32]);
    planes.iter().for_each(|k| p.extend(be64s(k)));
    p.extend(be64s(&centre));
    p
}

fn warp_fisheye(planes: &[[f64; 4]], centre: [f64; 2]) -> Vec<u8> {
    let mut p = be32s(&[planes.len() as u32]);
    planes.iter().for_each(|k| p.extend(be64s(k)));
    p.extend(be64s(&centre));
    p
}

fn vignette_radial(k: [f64; 5], centre: [f64; 2]) -> Vec<u8> {
    let mut p = be64s(&k);
    p.extend(be64s(&centre));
    p
}

/// WarpRectilinear2's parameters: per plane the 15 radial terms, the two
/// tangential ones and the valid radii; the centre; reciprocalRadial.
fn warp_rectilinear2(
    planes: &[([f64; 15], [f64; 2], f64, f64)],
    centre: [f64; 2],
    reciprocal: bool,
) -> Vec<u8> {
    let mut p = be32s(&[planes.len() as u32]);
    for (radial, tangential, min, max) in planes {
        p.extend(be64s(radial));
        p.extend(be64s(tangential));
        p.extend(be64s(&[*min, *max]));
    }
    p.extend(be64s(&centre));
    p.extend(be32s(&[u32::from(reciprocal)]));
    p
}

/// XYZ → linear sRGB (D65), so a camera of these primaries develops with a
/// camera → frame matrix of nearly the identity.
const XYZ_TO_SRGB: [f64; 9] = [
    3.2406, -1.5372, -0.4986, -0.9689, 1.8758, 0.0415, 0.0557, -0.2040, 1.0570,
];

/// The stored image, its ActiveArea (OpcodeList3's image) and the default
/// crop, in stored photosites: `(x, y, width, height)`.
const STORED: (usize, usize) = (64, 48);
const ACTIVE: (usize, usize, usize, usize) = (4, 2, 56, 44);
const DEFAULT_CROP: (usize, usize, usize, usize) = (7, 4, 50, 38);

/// A `STORED` DNG with `ACTIVE` and `DEFAULT_CROP`, every photosite (every
/// sample) holding `value` of its stored index `(x, y)`, IFD0's
/// `orientation`, colour `matrix`, and the opcode lists `lists` (List1,
/// List2, List3). `cfa`: an RGGB mosaic instead of three-sample LinearRaw.
fn list3_dng(
    value: &dyn Fn(f64, f64) -> f64,
    orientation: u16,
    matrix: &[f64; 9],
    lists: [&[Vec<u8>]; 3],
    cfa: bool,
) -> Vec<u8> {
    let (w, h) = STORED;
    let spp = if cfa { 1 } else { 3 };
    let mut samples = Vec::with_capacity(w * h * spp);
    for y in 0..h {
        for x in 0..w {
            let v = (value(x as f64, y as f64) * 65535.0).round() as u16;
            samples.extend(std::iter::repeat_n(v, spp));
        }
    }
    let mut raw = if cfa {
        raw_dir(w as u32, h as u32, 1, 16, 32803, 1)
            .short(33421, &[2, 2])
            .byte(33422, &[0, 1, 1, 2])
            .long(50717, &[65535])
    } else {
        raw_dir(w as u32, h as u32, 3, 16, 34892, 1).long(50717, &[65535, 65535, 65535])
    };
    let (ax, ay, aw, ah) = ACTIVE;
    let (cx, cy, cw, ch) = DEFAULT_CROP;
    raw = raw
        .long(
            50829,
            &[ay as u32, ax as u32, (ay + ah) as u32, (ax + aw) as u32],
        )
        .rational(50719, &[(cx - ax) as f64, (cy - ay) as f64])
        .rational(50720, &[cw as f64, ch as f64]);
    for (tag, list) in [51008u16, 51009, 51022].into_iter().zip(lists) {
        if !list.is_empty() {
            raw = raw.undefined(tag, &opcode_list(list));
        }
    }
    let raw = Dir {
        blobs: vec![le16(&samples)],
        ..raw
    };
    tiff(vec![
        dng_root(raw)
            .short(274, &[orientation])
            .srational(50721, matrix)
            .short(50778, &[21])
            .rational(50728, &[1.0, 1.0, 1.0]),
    ])
}

/// The stored coordinate as a value, and back: `0.1 + 0.6 (c + ½) / len`.
/// The ramp stays below 0.7 so no pixel reaches Develop's highlight knee
/// (0.8, Pass 94b), which bends values and so positions above it; it ran to
/// 0.9 before 94b (changed after seeing the ActiveArea frame miss by 0.13 px;
/// the 0.05 px bar is unchanged).
fn encode_at(c: f64, len: usize) -> f64 {
    0.1 + 0.6 * (c + 0.5) / len as f64
}

fn decode_at(v: f64, len: usize) -> f64 {
    (v - 0.1) / 0.6 * len as f64 - 0.5
}

/// DNG 1.7.1's WarpRectilinear for one coefficient set, as the spec writes
/// it: where the warped image's pixel `(x, y)` (stored indices) comes from,
/// OpcodeList3's image being `ACTIVE`.
fn spec_warp(k: [f64; 6], c: [f64; 2], (x, y): (f64, f64)) -> (f64, f64) {
    let (ix, iy, iw, ih) = ACTIVE;
    let (x, y) = (x - ix as f64, y - iy as f64);
    let (x1, y1) = (iw as f64 - 1.0, ih as f64 - 1.0);
    let (cx, cy) = (c[0] * x1, c[1] * y1);
    let m = cx.max(x1 - cx).hypot(cy.max(y1 - cy));
    let (dx, dy) = ((x - cx) / m, (y - cy) / m);
    let r2 = dx * dx + dy * dy;
    let f = k[0] + r2 * (k[1] + r2 * (k[2] + r2 * k[3]));
    let xt = k[4] * (2.0 * dx * dy) + k[5] * (r2 + 2.0 * dx * dx);
    let yt = k[5] * (2.0 * dx * dy) + k[4] * (r2 + 2.0 * dy * dy);
    (
        ix as f64 + cx + m * (f * dx + xt),
        iy as f64 + cy + m * (f * dy + yt),
    )
}

/// FixVignetteRadial's gain at stored index `(x, y)`, as the spec writes it.
fn spec_gain(k: [f64; 5], c: [f64; 2], (x, y): (f64, f64)) -> f64 {
    let (ix, iy, iw, ih) = ACTIVE;
    let (x, y) = (x - ix as f64, y - iy as f64);
    let (x1, y1) = (iw as f64 - 1.0, ih as f64 - 1.0);
    let (cx, cy) = (c[0] * x1, c[1] * y1);
    let m = cx.max(x1 - cx).hypot(cy.max(y1 - cy));
    let r2 = ((x - cx).powi(2) + (y - cy).powi(2)) / (m * m);
    1.0 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * (k[3] + r2 * k[4]))))
}

/// The unturned frame pixel an EXIF `orientation` puts at `(i, j)` of a
/// `w × h` (unturned) frame, as the develop turns it.
fn unturned(orientation: u16, (i, j): (usize, usize), (w, h): (usize, usize)) -> (usize, usize) {
    match orientation {
        1 => (i, j),
        2 => (w - 1 - i, j),
        3 => (w - 1 - i, h - 1 - j),
        4 => (i, h - 1 - j),
        5 => (j, i),
        6 => (j, h - 1 - i),
        7 => (w - 1 - j, h - 1 - i),
        _ => (w - 1 - j, i),
    }
}

fn linear_develop(crop: DngCrop, resolution: RawResolution) -> RawMode {
    RawMode::Develop {
        scaling: true,
        demosaic: true,
        white_balance: true,
        calibrate: true,
        srgb_gamma: false,
        crop,
        resolution,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
    }
}

/// A develop with `lens`, as 16-bit samples.
fn develop_through(file: Vec<u8>, mode: RawMode, lens: Option<LensCorrection>) -> ConvertReport {
    convert(ConvertRequest {
        lens,
        ..request(
            file,
            Some(mode),
            Encode::Pixels {
                sample: PixelSample::U16,
            },
        )
    })
    .unwrap()
}

/// The suggestion for `file`, with `outside` and the kernel named.
fn suggested(file: &[u8], mode: &RawMode) -> DngLensSuggestion {
    let info = probe(Source::Bytes(file.to_vec())).unwrap();
    dng_lens_correction(info, mode.clone()).unwrap()
}

/// How far each plane's sample point is from the spec's: the frame
/// developed `mode` from two files whose planes hold their stored x and y,
/// `list3` translated, the frame's every pixel whose spec point lies well
/// inside it compared. `origin`, `k` and `size`: the unturned frame on the
/// stored image (corner, photosites a pixel, pixels). Returns the worst
/// distance per plane in stored photosites and the pixels compared.
#[allow(clippy::too_many_arguments)]
fn placed(
    list3: &[Vec<u8>],
    orientation: u16,
    cfa: bool,
    mode: RawMode,
    (origin, k, size): ((usize, usize), usize, (usize, usize)),
    planes: &[[f64; 6]],
    centre: [f64; 2],
    channels: &[usize],
) -> ([f64; 3], usize) {
    let render = |value: &dyn Fn(f64, f64) -> f64| {
        let file = list3_dng(value, orientation, &XYZ_TO_SRGB, [&[], &[], list3], cfa);
        let mut lens = suggested(&file, &mode).lens.expect("a correction");
        lens.vignetting = None;
        lens.outside = Some(Outside::Crop);
        lens.resampler = Some(Resampler::Bilinear);
        develop_through(file, mode.clone(), Some(lens))
    };
    let (sw, sh) = STORED;
    let xs = render(&|x, _| encode_at(x, sw));
    let ys = render(&|_, y| encode_at(y, sh));
    let turned = matches!(orientation, 5..=8);
    let (fw, fh) = if turned { (size.1, size.0) } else { size };
    let lens = xs.lens.as_ref().unwrap();
    assert_eq!(
        (lens.canvas_width as usize, lens.canvas_height as usize),
        (fw, fh)
    );
    let frame = lens.frame;
    let (xv, yv) = (u16s(&xs), u16s(&ys));
    let mut worst = [0f64; 3];
    let mut compared = 0;
    for j in 0..frame.height as usize {
        for i in 0..frame.width as usize {
            let canvas = (frame.x as usize + i, frame.y as usize + j);
            let (a, b) = unturned(orientation, canvas, size);
            // The pixel's centre in stored indices.
            let q = (
                origin.0 as f64 + (a as f64 + 0.5) * k as f64 - 0.5,
                origin.1 as f64 + (b as f64 + 0.5) * k as f64 - 0.5,
            );
            let at = (j * frame.width as usize + i) * 3;
            let mut inside = true;
            let mut errors = [0f64; 3];
            for &c in channels {
                let set = planes[if planes.len() == 1 { 0 } else { c }];
                let p = spec_warp(set, centre, q);
                // Well inside the frame, where no tap is clamped.
                let lo = |o: usize| o as f64 + 1.5 * k as f64;
                let hi = |o: usize, n: usize| (o + n * k) as f64 - 1.5 * k as f64;
                if p.0 < lo(origin.0)
                    || p.1 < lo(origin.1)
                    || p.0 > hi(origin.0, size.0) - 1.0
                    || p.1 > hi(origin.1, size.1) - 1.0
                {
                    inside = false;
                }
                let got = (
                    decode_at(f64::from(xv[at + c]) / 65535.0, sw),
                    decode_at(f64::from(yv[at + c]) / 65535.0, sh),
                );
                errors[c] = (got.0 - p.0).hypot(got.1 - p.1);
            }
            if inside {
                compared += 1;
                for c in 0..3 {
                    worst[c] = worst[c].max(errors[c]);
                }
            }
        }
    }
    (worst, compared)
}

const PLANES: [[f64; 6]; 3] = [
    [1.0012, -0.031, 0.006, -0.001, 0.0009, -0.0006],
    [1.0, -0.03, 0.005, -0.001, 0.0008, -0.0005],
    [0.9991, -0.029, 0.004, -0.001, 0.0007, -0.0004],
];
const WARP_CENTRE: [f64; 2] = [0.45, 0.55];

#[test]
fn opcodelist3s_warp_lands_where_the_spec_puts_it_in_any_frame() {
    let list3 = [opcode(1, 0, &warp_rectilinear(&PLANES, WARP_CENTRE))];
    let (ax, ay, aw, ah) = ACTIVE;
    let (cx, cy, cw, ch) = DEFAULT_CROP;
    for (crop, frame) in [
        (DngCrop::Best, ((cx, cy), 1, (cw, ch))),
        (DngCrop::ActiveArea, ((ax, ay), 1, (aw, ah))),
        (DngCrop::None, ((0, 0), 1, STORED)),
    ] {
        for orientation in [1u16, 6, 7, 3] {
            let mode = linear_develop(crop, RawResolution::Full);
            let (worst, compared) = placed(
                &list3,
                orientation,
                false,
                mode,
                frame,
                &PLANES,
                WARP_CENTRE,
                &[0, 1, 2],
            );
            eprintln!(
                "{crop:?}, orientation {orientation}: {compared} pixels, red {:.4} green {:.4} blue {:.4} px",
                worst[0], worst[1], worst[2]
            );
            assert!(compared > 500, "{crop:?} {orientation}: {compared}");
            assert!(
                worst.iter().all(|w| *w < 0.05),
                "{crop:?}, orientation {orientation}: {worst:?}"
            );
        }
    }
}

#[test]
fn a_half_size_develops_warp_lands_where_the_spec_puts_it() {
    // One set: a cell's green is the mean of its two greens, the cell's
    // centre exactly; its red and blue are photosites half a photosite off.
    let set = [PLANES[1]];
    let list3 = [opcode(1, 0, &warp_rectilinear(&set, WARP_CENTRE))];
    // RGGB from the stored (0, 0): cells of 2 × 2 at even photosites, the
    // first wholly inside the default crop at stored (8, 4), 24 × 19.
    for orientation in [1u16, 6] {
        let mode = linear_develop(DngCrop::Best, RawResolution::Cell);
        let (worst, compared) = placed(
            &list3,
            orientation,
            true,
            mode,
            ((8, 4), 2, (24, 19)),
            &set,
            WARP_CENTRE,
            &[1],
        );
        eprintln!(
            "cells, orientation {orientation}: {compared} pixels, green {:.4} px",
            worst[1]
        );
        assert!(compared > 150, "{compared}");
        assert!(worst[1] < 0.05, "orientation {orientation}: {worst:?}");
    }
}

#[test]
fn fixvignetteradials_gain_is_the_specs_and_its_place_in_the_list_decides_when() {
    let k = [0.25, -0.05, 0.01, 0.0, 0.0];
    let centre = [0.6, 0.4];
    let warp = opcode(1, 0, &warp_rectilinear(&[PLANES[1]], WARP_CENTRE));
    let vignette = opcode(3, 0, &vignette_radial(k, centre));
    let flat = |list3: &[Vec<u8>], orientation| {
        list3_dng(
            &|_, _| 0.5,
            orientation,
            &XYZ_TO_SRGB,
            [&[], &[], list3],
            false,
        )
    };
    let mode = linear_develop(DngCrop::Best, RawResolution::Full);
    // After the warp: Corrected; before it: Source.
    let after = suggested(&flat(&[warp.clone(), vignette.clone()], 1), &mode);
    let before = suggested(&flat(&[vignette.clone(), warp], 1), &mode);
    let at = |s: &DngLensSuggestion| s.lens.as_ref().unwrap().vignetting.as_ref().unwrap().at;
    assert_eq!(at(&after), VignettingAt::Corrected);
    assert_eq!(at(&before), VignettingAt::Source);
    let v = after.lens.as_ref().unwrap().vignetting.clone().unwrap();
    assert_eq!(v.apply, VignettingApply::Multiply);
    // On a flat frame, the gain itself: within 1e-4 of the spec's at every
    // pixel, turned or not.
    let (cx, cy, cw, ch) = DEFAULT_CROP;
    for orientation in [1u16, 8] {
        let file = flat(std::slice::from_ref(&vignette), orientation);
        let lens = suggested(&file, &mode).lens.unwrap();
        assert!(lens.distortion.is_none() && lens.outside.is_none() && lens.resampler.is_none());
        let plain = develop_through(file.clone(), mode.clone(), None);
        let gained = develop_through(file, mode.clone(), Some(lens));
        assert!(
            !gained
                .lens
                .as_ref()
                .unwrap()
                .lines
                .iter()
                .any(|l| l.contains("camera's own planes")),
            "a gain on every plane alike stays on the frame's channels"
        );
        let (p, g) = (u16s(&plain), u16s(&gained));
        let w = if orientation >= 5 { ch } else { cw };
        let mut worst = 0f64;
        for (n, (a, b)) in p
            .as_chunks::<3>()
            .0
            .iter()
            .zip(g.as_chunks::<3>().0)
            .enumerate()
        {
            let (i, j) = (n % w, n / w);
            let (u, t) = unturned(orientation, (i, j), (cw, ch));
            let want = spec_gain(k, centre, ((cx + u) as f64, (cy + t) as f64));
            for c in 0..3 {
                worst = worst.max((f64::from(b[c]) / f64::from(a[c]) - want).abs());
            }
        }
        eprintln!("orientation {orientation}: gain within {worst:.2e}");
        assert!(worst < 1e-4, "orientation {orientation}: {worst}");
    }
}

/// A RAW's channels are warped in the camera's own planes: the frame moved
/// back through the develop's own camera → frame matrix holds each plane
/// at its own point, where the frame's channels (linear PixlRGB) are
/// mixtures.
#[test]
fn per_plane_warps_place_the_cameras_own_planes_in_scene() {
    // Red and blue a few tenths of a pixel from green at the edges, and no
    // plane minified: the warp widens a minified plane's taps by its own
    // scale, and a widened bilinear no longer reads a ramp exactly.
    const CA: [[f64; 6]; 3] = [
        [0.999, -0.03, 0.005, -0.001, 0.0016, -0.0012],
        [0.993, -0.03, 0.005, -0.001, 0.0008, -0.0005],
        [0.987, -0.03, 0.005, -0.001, 0.0, 0.0002],
    ];
    let list3 = [opcode(1, 0, &warp_rectilinear(&CA, WARP_CENTRE))];
    let (sw, sh) = STORED;
    let (cx, cy, cw, ch) = DEFAULT_CROP;
    let mode = SCENE;
    let render = |value: &dyn Fn(f64, f64) -> f64| {
        let file = list3_dng(value, 1, &XYZ_TO_CAMERA, [&[], &[], &list3], true);
        let mut lens = suggested(&file, &mode).lens.expect("a correction");
        lens.outside = Some(Outside::Crop);
        lens.resampler = Some(Resampler::Bilinear);
        convert(ConvertRequest {
            lens: Some(lens),
            ..request(
                file,
                Some(mode.clone()),
                Encode::Pixels {
                    sample: PixelSample::F32,
                },
            )
        })
        .unwrap()
    };
    let xs = render(&|x, _| encode_at(x, sw));
    let ys = render(&|_, y| encode_at(y, sh));
    let lines = &xs.lens.as_ref().unwrap().lines;
    assert!(
        lines
            .iter()
            .any(|l| l.contains("camera's own planes") && l.ends_with("exactly")),
        "{lines:?}"
    );
    // The camera → frame matrix the develop applied, inverted.
    let c: Vec<f64> = synthetic_camera_to_working().concat();
    let det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6])
        + c[2] * (c[3] * c[7] - c[4] * c[6]);
    let inv = [
        (c[4] * c[8] - c[5] * c[7]) / det,
        (c[2] * c[7] - c[1] * c[8]) / det,
        (c[1] * c[5] - c[2] * c[4]) / det,
        (c[5] * c[6] - c[3] * c[8]) / det,
        (c[0] * c[8] - c[2] * c[6]) / det,
        (c[2] * c[3] - c[0] * c[5]) / det,
        (c[3] * c[7] - c[4] * c[6]) / det,
        (c[1] * c[6] - c[0] * c[7]) / det,
        (c[0] * c[4] - c[1] * c[3]) / det,
    ];
    let frame = xs.lens.as_ref().unwrap().frame;
    let (xv, yv) = (floats(&xs), floats(&ys));
    let (mut camera, mut channels) = ([0f64; 3], [0f64; 3]);
    let mut worst = (0f64, 0usize, 0usize, 0usize, (0.0, 0.0), (0.0, 0.0));
    let mut compared = 0;
    for j in 0..frame.height as usize {
        for i in 0..frame.width as usize {
            let (a, b) = (frame.x as usize + i, frame.y as usize + j);
            let q = ((cx + a) as f64, (cy + b) as f64);
            let at = (j * frame.width as usize + i) * 3;
            let points: Vec<(f64, f64)> =
                (0..3).map(|p| spec_warp(CA[p], WARP_CENTRE, q)).collect();
            // Away from the edges, where the demosaic's border and a
            // clamped tap would change a value.
            if points.iter().any(|p| {
                p.0 < (cx + 4) as f64
                    || p.1 < (cy + 4) as f64
                    || p.0 > (cx + cw - 5) as f64
                    || p.1 > (cy + ch - 5) as f64
            }) {
                continue;
            }
            compared += 1;
            let rgb = |v: &[f32]| [0, 1, 2].map(|k| f64::from(v[at + k]));
            let (fx, fy) = (rgb(&xv), rgb(&yv));
            for p in 0..3 {
                let back = |f: [f64; 3]| (0..3).map(|k| inv[p * 3 + k] * f[k]).sum::<f64>();
                let mine = (decode_at(back(fx), sw), decode_at(back(fy), sh));
                let err = (mine.0 - points[p].0).hypot(mine.1 - points[p].1);
                camera[p] = camera[p].max(err);
                if err > worst.0 {
                    worst = (err, i, j, p, mine, points[p]);
                }
                let theirs = (decode_at(fx[p], sw), decode_at(fy[p], sh));
                channels[p] =
                    channels[p].max((theirs.0 - points[p].0).hypot(theirs.1 - points[p].1));
            }
        }
    }
    eprintln!(
        "{compared} pixels: the camera's planes {camera:?} px from their points; the frame's channels {channels:?} px; worst {} at ({}, {}) plane {} mine {:?} point {:?}",
        worst.0, worst.1, worst.2, worst.3, worst.4, worst.5
    );
    assert!(compared > 500, "{compared}");
    assert!(camera.iter().all(|e| *e < 1e-3), "{camera:?}");
    // The frame's red and blue hold some of the other planes, which sit
    // elsewhere.
    assert!(channels[0] > 10.0 * camera[0] && channels[2] > 10.0 * camera[2]);
}

/// An RGB flat-field gains the planes it names: in `Camera` the frame is
/// moved back through the develop's camera → frame matrix, gained per
/// camera plane and moved again (`C · diag(1/g) · C⁻¹`); in `Frame` each
/// of the frame's own channels is divided by its gain.
#[test]
fn an_rgb_flat_field_gains_the_planes_it_names() {
    let (_, _, cw, ch) = DEFAULT_CROP;
    let gain = [0.8f64, 0.9, 0.7];
    let png = png_rgb16(cw as u32, ch as u32, |_, _| {
        gain.map(|g| (g * 65535.0).round() as u16)
    });
    let value = |x: f64, y: f64| 0.2 + 0.6 * ((x * 0.37).sin() * (y * 0.23).cos()).abs();
    let render = |planes: Option<ChannelPlanes>| {
        let file = list3_dng(&value, 1, &XYZ_TO_CAMERA, [&[], &[], &[]], true);
        convert(ConvertRequest {
            lens: planes.map(|planes| LensCorrection {
                distortion: None,
                lateral_ca: None,
                vignetting: None,
                outside: None,
                resampler: None,
                flat_field: Some(FlatField {
                    plane: RasterRef::PngBytes(png.clone()),
                    resampler: Resampler::Bilinear,
                    apply: VignettingApply::Divide,
                    full_scale: 1.0,
                    amount: 1.0,
                    planes,
                }),
            }),
            ..request(
                file,
                Some(SCENE),
                Encode::Pixels {
                    sample: PixelSample::F32,
                },
            )
        })
        .unwrap()
    };
    let plain = render(None);
    let camera = render(Some(ChannelPlanes::Camera));
    let frame = render(Some(ChannelPlanes::Frame));
    let lines = &camera.lens.as_ref().unwrap().lines;
    assert!(
        lines.iter().any(|l| l
            .starts_with("channels: gained by the flat-field in the camera's own planes")
            && l.ends_with("exactly")),
        "{lines:?}"
    );
    assert!(
        !frame
            .lens
            .as_ref()
            .unwrap()
            .lines
            .iter()
            .any(|l| l.contains("camera's own planes")),
        "{:?}",
        frame.lens
    );
    // C, camera → frame, and C · diag(1/g) · C⁻¹.
    let c: Vec<f64> = synthetic_camera_to_working().concat();
    let det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6])
        + c[2] * (c[3] * c[7] - c[4] * c[6]);
    let inv = [
        (c[4] * c[8] - c[5] * c[7]) / det,
        (c[2] * c[7] - c[1] * c[8]) / det,
        (c[1] * c[5] - c[2] * c[4]) / det,
        (c[5] * c[6] - c[3] * c[8]) / det,
        (c[0] * c[8] - c[2] * c[6]) / det,
        (c[2] * c[3] - c[0] * c[5]) / det,
        (c[3] * c[7] - c[4] * c[6]) / det,
        (c[1] * c[6] - c[0] * c[7]) / det,
        (c[0] * c[4] - c[1] * c[3]) / det,
    ];
    // The gains as the 16-bit plane holds them.
    let gain = gain.map(|g| (g * 65535.0).round() / 65535.0);
    let (p, cv, fv) = (floats(&plain), floats(&camera), floats(&frame));
    assert_eq!(p.len(), cw * ch * 3);
    let (mut in_camera, mut in_frame, mut apart) = (0f64, 0f64, 0f64);
    for ((px, cpx), fpx) in p
        .as_chunks::<3>()
        .0
        .iter()
        .zip(cv.as_chunks::<3>().0)
        .zip(fv.as_chunks::<3>().0)
    {
        let f = [0, 1, 2].map(|k| f64::from(px[k]));
        let planes =
            [0, 1, 2].map(|r| (0..3).map(|k| inv[r * 3 + k] * f[k]).sum::<f64>() / gain[r]);
        for r in 0..3 {
            let want = (0..3).map(|k| c[r * 3 + k] * planes[k]).sum::<f64>();
            in_camera = in_camera.max((f64::from(cpx[r]) - want).abs());
            in_frame = in_frame.max((f64::from(fpx[r]) - f[r] / gain[r]).abs());
            apart = apart.max((f64::from(cpx[r]) - f64::from(fpx[r])).abs());
        }
    }
    eprintln!(
        "camera planes within {in_camera:.2e}, frame within {in_frame:.2e}; the two {apart:.3} apart"
    );
    assert!(in_camera < 1e-5, "{in_camera}");
    assert!(in_frame < 1e-5, "{in_frame}");
    assert!(apart > 1e-2, "{apart}");
}

#[test]
fn develops_highlight_rule_is_counted_where_the_camera_planes_are_not_exact() {
    // Left half a red past what sRGB holds (the red photosites at clip, the
    // others low), right half a mid grey.
    let (sw, _) = STORED;
    let red_and_grey = |x: f64, y: f64| {
        if x < (sw / 2) as f64 {
            match (x as usize % 2, y as usize % 2) {
                (0, 0) => 1.0,
                (1, 1) => 0.05,
                _ => 0.15,
            }
        } else {
            0.5
        }
    };
    let ca = LensCorrection {
        distortion: None,
        lateral_ca: Some(LateralCa {
            model: LateralCaModel::Scale {
                red: 1.002,
                blue: 0.998,
            },
            geometry: LensGeometry {
                centre: Point { x: 0.5, y: 0.5 },
                unit: RadiusUnit::HalfDiagonal,
            },
            amount: 1.0,
            planes: ChannelPlanes::Camera,
        }),
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Bilinear),
        flat_field: None,
    };
    let line = |value: &dyn Fn(f64, f64) -> f64, mode: RawMode, sample| {
        let file = list3_dng(value, 1, &XYZ_TO_CAMERA, [&[], &[], &[]], true);
        let report = convert(ConvertRequest {
            lens: Some(ca.clone()),
            ..request(file, Some(mode), Encode::Pixels { sample })
        })
        .unwrap();
        let lens = report.lens.unwrap();
        lens.lines
            .into_iter()
            .find(|l| l.contains("camera's own planes"))
            .unwrap_or_else(|| panic!("no camera-planes line"))
    };
    // Develop clips the red: the line counts the pixels its rule changed.
    let develop = line(&red_and_grey, LINEAR_DEVELOP, PixelSample::U16);
    let changed: u64 = develop
        .split("; ")
        .nth(1)
        .and_then(|t| t.split(' ').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("{develop}"));
    let (_, _, cw, ch) = DEFAULT_CROP;
    eprintln!("{develop}");
    assert!(
        develop.contains("pixel(s) the develop's highlight rule changed"),
        "{develop}"
    );
    // Most of the red half, none of the grey.
    assert!(
        changed as usize > cw * ch / 4 && changed as usize <= cw * ch / 2 + 4 * ch,
        "{changed}"
    );
    // A grey alone stays in range: exact.
    let grey = line(&|_, _| 0.5, LINEAR_DEVELOP, PixelSample::U16);
    assert!(grey.ends_with("exactly"), "{grey}");
    // Scene keeps the red unclipped: exact.
    let scene = line(&red_and_grey, SCENE, PixelSample::F32);
    assert!(scene.ends_with("exactly"), "{scene}");
}

#[test]
fn opcodelist3_is_translated_opcode_by_opcode_and_refused_by_name() {
    let mode = linear_develop(DngCrop::Best, RawResolution::Full);
    let file =
        |list3: &[Vec<u8>]| list3_dng(&|_, _| 0.5, 1, &XYZ_TO_SRGB, [&[], &[], list3], false);
    let attempt = |list3: &[Vec<u8>]| {
        let info = probe(Source::Bytes(file(list3))).unwrap();
        dng_lens_correction(info, mode.clone())
    };
    let one = [PLANES[1]];
    let warp = |flags| opcode(1, flags, &warp_rectilinear(&one, WARP_CENTRE));
    let gain_map = |flags| opcode(9, flags, &[0u8; 8]);

    // One set: Rectilinear. Three equal sets: Rectilinear too.
    let s = attempt(&[warp(0)]).unwrap();
    let d = s.lens.as_ref().unwrap().distortion.clone().unwrap();
    assert!(matches!(d.model, DistortionModel::Rectilinear(_)), "{d:?}");
    assert_eq!((d.amount, d.scale), (1.0, 1.0));
    assert!(s.lines[0].ran && s.lines[0].list == 3);
    let same = attempt(&[opcode(
        1,
        0,
        &warp_rectilinear(&[PLANES[1]; 3], WARP_CENTRE),
    )])
    .unwrap();
    assert_eq!(same.lens, s.lens);
    // Three sets: one per plane.
    let planes = attempt(&[opcode(1, 0, &warp_rectilinear(&PLANES, WARP_CENTRE))]).unwrap();
    assert!(matches!(
        planes.lens.unwrap().distortion.unwrap().model,
        DistortionModel::RectilinearPlanes { .. }
    ));

    // The identity: nothing to correct.
    let identity = attempt(&[opcode(
        1,
        0,
        &warp_rectilinear(&[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], WARP_CENTRE),
    )])
    .unwrap();
    assert!(identity.lens.is_none() && !identity.lines[0].ran);

    // WarpFisheye: the DNG's own model, one set or a plane each.
    let fisheye = attempt(&[opcode(
        2,
        0,
        &warp_fisheye(&[[1.0, -0.05, 0.004, 0.0]], [0.5, 0.5]),
    )])
    .unwrap();
    match fisheye.lens.unwrap().distortion.unwrap() {
        Distortion {
            model: DistortionModel::WarpFisheye(w),
            geometry,
            ..
        } => {
            assert_eq!((w.kr0, w.kr1, w.kr2, w.kr3), (1.0, -0.05, 0.004, 0.0));
            assert!(matches!(geometry.unit, RadiusUnit::Focal { .. }));
        }
        other => panic!("{other:?}"),
    }
    let fisheyes = attempt(&[opcode(
        2,
        0,
        &warp_fisheye(
            &[
                [1.001, -0.05, 0.0, 0.0],
                [1.0, -0.05, 0.0, 0.0],
                [0.999, -0.05, 0.0, 0.0],
            ],
            [0.5, 0.5],
        ),
    )])
    .unwrap();
    assert!(matches!(
        fisheyes.lens.unwrap().distortion.unwrap().model,
        DistortionModel::WarpFisheyePlanes { .. }
    ));

    // A required opcode it cannot carry is refused, named; an optional one
    // is left out and its line says so.
    match attempt(&[warp(0), gain_map(0)]) {
        Err(PixlError::Unsupported { operation, detail }) => {
            assert_eq!(operation, "dng lens correction");
            assert!(detail.contains("GainMap"), "{detail}");
        }
        other => panic!("{other:?}"),
    }
    let optional = attempt(&[warp(0), gain_map(1)]).unwrap();
    assert!(optional.lens.is_some());
    assert!(
        !optional.lines[1].ran && optional.lines[1].detail.starts_with("left out (optional)"),
        "{:?}",
        optional.lines[1]
    );
    // A second warp: one warp per correction.
    match attempt(&[warp(0), warp(0)]) {
        Err(PixlError::Unsupported { detail, .. }) => assert!(detail.contains("#1"), "{detail}"),
        other => panic!("{other:?}"),
    }
    // An opcode of a later DNG.
    match attempt(&[opcode_at(
        1,
        [1, 8, 0, 0],
        0,
        &warp_rectilinear(&one, WARP_CENTRE),
    )]) {
        Err(PixlError::Unsupported { detail, .. }) => {
            assert!(detail.contains("1.8.0.0"), "{detail}")
        }
        other => panic!("{other:?}"),
    }

    // WarpRectilinear2: WarpRectilinear's terms carried as one; the spec's
    // skip rule; anything more refused.
    let mut radial = [0.0; 15];
    for (p, k) in [(0, 1.0), (2, -0.03), (4, 0.005), (6, -0.001)] {
        radial[p] = k;
    }
    let wr2 = |flags, radial: [f64; 15], max: f64, reciprocal| {
        opcode_at(
            14,
            [1, 6, 0, 0],
            flags,
            &warp_rectilinear2(
                &[(radial, [0.0008, -0.0005], 0.0, max)],
                WARP_CENTRE,
                reciprocal,
            ),
        )
    };
    let two = attempt(&[wr2(0, radial, 1.0, false)]).unwrap();
    assert_eq!(two.lens, s.lens, "the same warp as WarpRectilinear's");
    let skipped = attempt(&[wr2(1, radial, 1.0, false), warp(0)]).unwrap();
    assert!(skipped.lines[0].ran && !skipped.lines[1].ran);
    assert!(
        skipped.lines[1].detail.contains("skip rule"),
        "{:?}",
        skipped.lines[1]
    );
    let mut odd = radial;
    odd[3] = 0.001;
    for (list, word) in [
        (wr2(0, odd, 1.0, false), "r^3"),
        (wr2(0, radial, 0.5, false), "valid radius"),
        (wr2(0, radial, 1.0, true), "reciprocalRadial"),
    ] {
        match attempt(&[list]) {
            Err(PixlError::Unsupported { detail, .. }) => {
                assert!(detail.contains(word), "{detail}")
            }
            other => panic!("{word}: {other:?}"),
        }
    }

    // Whole requests refused by field.
    let refused = |r: Result<DngLensSuggestion, PixlError>| match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => operation,
        other => panic!("{other:?}"),
    };
    let png = probe(Source::Bytes(images("test222.png"))).unwrap();
    assert_eq!(refused(dng_lens_correction(png, mode.clone())), "source");
    let info = probe(Source::Bytes(file(&[warp(0)]))).unwrap();
    assert_eq!(
        refused(dng_lens_correction(info, RawMode::EmbeddedPreview)),
        "raw"
    );
    // A TrimBounds the develop runs cuts the frame OpcodeList3 is for.
    let trim = opcode(6, 0, &be32s(&[2, 4, 46, 60]));
    let trimmed = list3_dng(
        &|_, _| 0.5,
        1,
        &XYZ_TO_SRGB,
        [&[], &[trim], &[warp(0)]],
        false,
    );
    let info = probe(Source::Bytes(trimmed)).unwrap();
    assert_eq!(
        refused(dng_lens_correction(info.clone(), mode.clone())),
        "dng lens correction"
    );
    let skip2 = match mode.clone() {
        RawMode::Develop {
            scaling,
            demosaic,
            white_balance,
            calibrate,
            srgb_gamma,
            crop,
            resolution,
            colour,
            ..
        } => RawMode::Develop {
            scaling,
            demosaic,
            white_balance,
            calibrate,
            srgb_gamma,
            crop,
            resolution,
            colour,
            dng_opcodes: DngOpcodes {
                list1: OpcodeUse::Apply,
                list2: OpcodeUse::Skip,
            },
        },
        _ => unreachable!(),
    };
    assert!(dng_lens_correction(info, skip2).unwrap().lens.is_some());
}

/// The fetched DNGs that state OpcodeList3: the Pixel's warp translated
/// and run; the Sigma fp's two opcodes, an identity warp and a GainMap of
/// ones, reported as identities, so nothing to correct.
#[test]
fn the_fetched_dngs_opcodelist3_is_translated_and_runs() {
    let mode = linear_develop(DngCrop::Best, RawResolution::Full);
    let data = raws("google_pixel6pro.dng");
    let info = probe(Source::Bytes(data.clone())).unwrap();
    let suggestion = dng_lens_correction(info, mode.clone()).unwrap();
    assert!(suggestion.lines[0].ran && suggestion.lines[0].optional);
    let mut lens = suggestion.lens.expect("a correction");
    assert!(matches!(
        lens.distortion.as_ref().unwrap().model,
        DistortionModel::Rectilinear(_)
    ));
    lens.outside = Some(Outside::Crop);
    lens.resampler = Some(Resampler::Lanczos3);
    let report = develop_through(data, mode.clone(), Some(lens));
    for line in &report.lens.as_ref().unwrap().lines {
        eprintln!("google_pixel6pro.dng: {line}");
    }

    let sigma = probe(Source::Bytes(raws("sigma_fp_12bit.DNG"))).unwrap();
    let suggestion = dng_lens_correction(sigma, mode).unwrap();
    assert!(suggestion.lens.is_none());
    let lines: Vec<(&str, bool, &str)> = suggestion
        .lines
        .iter()
        .map(|l| (l.name.as_str(), l.ran, l.detail.as_str()))
        .collect();
    assert_eq!(
        lines,
        [
            (
                "WarpRectilinear",
                false,
                "the identity (kr0 1, every other term 0): nothing to correct"
            ),
            (
                "GainMap",
                false,
                "the identity (every gain is 1): nothing to correct"
            )
        ]
    );
}
