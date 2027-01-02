//! Pass 107b: `SceneDemosaic::Ahd` on sensors made to order (the DNG writer
//! is tests/raw_sensors.rs's). The bar (within 0.1 dB of R2's
//! `ahd_median` on Kodak) and the cost are `src/demosaic/r2.rs`'s
//! `r2_ahd_is_the_reference`, by hand; these hold its contracts:
//!
//! - a flat colour comes back as Classic gives it, in every Bayer phase, and
//!   the report names AHD;
//! - 1 thread = 7, bit for bit, on a frame of several bands;
//! - a region is the full render, cut;
//! - an X-Trans sensor, and any resolution but Full, are refused by
//!   `raw.demosaic`.
//!
//! Classic's bytes are held against dev's CLI by the slot, by hand.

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
use tiff::encoder::{Rational as TiffRational, SRational, TiffEncoder};
use tiff::tags::Tag;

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

fn scene(demosaic: SceneDemosaic, resolution: RawResolution) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Clip,
        crop: DngCrop::Best,
        denoise: None,
        resolution,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic,
    }
}

struct ConvertReport {
    output: Option<Vec<u8>>,
    render: RenderReport,
}

/// Normalize the graph's `nodes[<uid>].mode.<field>` back to the payload's
/// old `raw.<field>` name the tests assert.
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

/// Decode a TIFF of linear PixlRGB floats exactly as PIXL wrote it.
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

const RGGB: [u8; 4] = [0, 1, 1, 2];
const XTRANS: [u8; 36] = [
    1, 1, 0, 1, 1, 2, //
    1, 1, 2, 1, 1, 0, //
    2, 0, 1, 0, 2, 1, //
    1, 1, 2, 1, 1, 0, //
    1, 1, 0, 1, 1, 2, //
    0, 2, 1, 2, 0, 1, //
];

fn shifted(tile: &[u8], side: usize, x: usize, y: usize) -> Vec<u8> {
    (0..side * side)
        .map(|i| tile[((i / side + y) % side) * side + (i % side + x) % side])
        .collect()
}

const XYZ_TO_CAMERA: [f64; 9] = [
    0.6446, -0.0366, -0.0864, -0.4436, 1.2204, 0.2513, -0.0952, 0.2496, 0.6348,
];

/// A CFA DNG of `scene` (camera RGB, 1.0 = the white level; above it the
/// photosite clips), black 0, white 65535, as-shot neutral (1, 1, 1).
fn dng(
    side: usize,
    cfa: &[u8],
    width: usize,
    height: usize,
    scene: impl Fn(usize, usize) -> [f64; 3],
) -> Vec<u8> {
    let mut raw = vec![0u16; width * height];
    for row in 0..height {
        for col in 0..width {
            let c = cfa[(row % side) * side + col % side] as usize;
            raw[row * width + col] =
                (scene(row, col)[c] * 65535.0).round().clamp(0.0, 65535.0) as u16;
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
    let one = || TiffRational { n: 1, d: 1 };
    dir.write_tag(tag(50728), &[one(), one(), one()][..])
        .unwrap();
    dir.write_tag(tag(50778), 21u16).unwrap();
    dir.finish().unwrap();
    out.into_inner()
}

const W: usize = 200;
const H: usize = 600;

/// A field with detail in every direction (rings, a ramp, a deterministic
/// scatter), under clip.
fn busy(row: usize, col: usize) -> [f64; 3] {
    let (x, y) = (col as f64, row as f64);
    let r = ((x - 100.0).powi(2) + (y - 300.0).powi(2)).sqrt();
    let ring = 0.5 + 0.4 * (r / 3.0).sin();
    let mut s = (row * 7919 + col * 104_729) as u64;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    let n = (s % 1000) as f64 / 1000.0 * 0.05;
    [
        (ring * 0.6 + n).min(0.95),
        (0.2 + 0.5 * x / W as f64 + n).min(0.95),
        (0.3 + 0.4 * y / H as f64 * ring).min(0.95),
    ]
}

#[test]
fn a_flat_colour_comes_back_as_classic_gives_it_in_every_phase() {
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let tile = shifted(&RGGB, 2, x, y);
        let raw = dng(2, &tile, 64, 48, |_, _| [0.5, 0.3, 0.2]);
        let full = RawResolution::Full;
        let a = develop(&raw, scene(SceneDemosaic::Ahd, full), 4, None);
        let c = develop(&raw, scene(SceneDemosaic::Classic, full), 4, None);
        let detail = raw_detail(&a.report.render).expect("the node says what it did");
        assert!(
            detail.contains("AHD with Hirakawa & Parks's median, Bayer"),
            "{detail}"
        );
        for (i, (p, q)) in a.samples.iter().zip(&c.samples).enumerate() {
            assert!(
                (p - q).abs() < 1e-5,
                "phase {x},{y} at {i}: AHD {p}, Classic {q}"
            );
        }
    }
}

#[test]
fn ahd_is_the_same_at_any_thread_count() {
    let raw = dng(2, &shifted(&RGGB, 2, 1, 0), W, H, busy);
    let mode = || scene(SceneDemosaic::Ahd, RawResolution::Full);
    let one = develop(&raw, mode(), 1, None);
    let seven = develop(&raw, mode(), 7, None);
    assert_eq!(bits(&one), bits(&seven));
    // Not Classic's bytes: AHD ran.
    let classic = develop(
        &raw,
        scene(SceneDemosaic::Classic, RawResolution::Full),
        7,
        None,
    );
    assert_ne!(bits(&one), bits(&classic));
}

#[test]
fn a_region_is_the_full_render_cut() {
    let raw = dng(2, &RGGB, W, H, busy);
    let mode = || scene(SceneDemosaic::Ahd, RawResolution::Full);
    let full = develop(&raw, mode(), 4, None);
    // Rows across the first band's edge (256), an odd corner.
    for (x, y, w, h) in [
        (37usize, 241usize, 101usize, 33usize),
        (0, 0, W, 9),
        (5, H - 20, 60, 20),
    ] {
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
            .flat_map(|r| {
                full.samples[3 * (r * full.width + x)..3 * (r * full.width + x + w)].to_vec()
            })
            .map(f32::to_bits)
            .collect();
        assert_eq!(bits(&region), cut, "region {x},{y} {w}×{h}");
    }
}

fn refused(raw: &[u8], mode: RawMode) -> String {
    match convert(request(Source::Bytes(raw.to_vec()), mode, 4, None)) {
        Err(PixlError::InvalidRequest { field, .. }) => field.to_string(),
        other => panic!("refused by a field: {:?}", other.map(|r| r.output)),
    }
}

#[test]
fn x_trans_and_any_resolution_but_full_are_refused_by_raw_demosaic() {
    let xtrans = dng(6, &XTRANS, 96, 96, |_, _| [0.5, 0.3, 0.2]);
    assert_eq!(
        refused(&xtrans, scene(SceneDemosaic::Ahd, RawResolution::Full)),
        "raw.demosaic"
    );
    let bayer = dng(2, &RGGB, 96, 96, |_, _| [0.5, 0.3, 0.2]);
    for resolution in [RawResolution::Cell, RawResolution::Binned { factor: 4 }] {
        assert_eq!(
            refused(&bayer, scene(SceneDemosaic::Ahd, resolution)),
            "raw.demosaic"
        );
    }
}
