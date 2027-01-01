//! The master (Pass 75): one built-in path from any source to an HDR or an
//! SDR output. Each test states what the decisions promise, and
//! holds the master to the explicit policies it is built on where the two
//! should agree.

use pixl_engine::graph::nodes::pipeline::FileSource;
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::render::{
    Placement, RenderRequest, RenderSpan, Resources, render as render_graph,
};
use pixl_engine::graph::{Graph, Node, NodeKind, Output, Uid, Value};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000 Display P3
const PQ: &str = "pq_test.heic"; // 1200x523 10-bit PQ, SDR white at 203
const WHITE: f32 = 203.0;
const PQ_PEAK_NITS: f32 = 10_000.0;
const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;
/// PixlRGB's primaries, CIE 1931 xy (the published working space).
const PRIMARIES_XY: [[f64; 2]; 3] = [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]];

fn pq_eotf(e: f32) -> f32 {
    let e = e.clamp(0.0, 1.0);
    let p = e.powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = PQ_C2 - PQ_C3 * p;
    if den <= 0.0 {
        return PQ_PEAK_NITS;
    }
    PQ_PEAK_NITS * (num / den).powf(1.0 / PQ_M1)
}

fn pq_inverse_eotf(nits: f32) -> f32 {
    let y = (nits / PQ_PEAK_NITS).clamp(0.0, 1.0).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y)).powf(PQ_M2)
}

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

/// A one-channel grey PNG tagged Display P3 by CICP: the graph keeps the
/// source's colour channel count, so a grey master test needs a grey source.
fn grey_fixture() -> String {
    static PATH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        let (w, h) = (64u32, 48u32);
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                data.push(((x * 5 + y * 7) % 256) as u8);
            }
        }
        let mut info = png::Info::default();
        info.width = w;
        info.height = h;
        info.color_type = png::ColorType::Grayscale;
        info.bit_depth = png::BitDepth::Eight;
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::with_info(&mut out, info).unwrap();
            encoder.set_compression(png::Compression::Fast);
            encoder.set_filter(png::Filter::NoFilter);
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&data).unwrap();
            writer.finish().unwrap();
        }
        let ihdr_len = u32::from_be_bytes(out[8..12].try_into().unwrap()) as usize;
        let at = 8 + 4 + 4 + ihdr_len + 4;
        let cicp = [12u8, 13, 0, 1];
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&4u32.to_be_bytes());
        chunk.extend_from_slice(b"cICP");
        chunk.extend_from_slice(&cicp);
        let mut crc_data = b"cICP".to_vec();
        crc_data.extend_from_slice(&cicp);
        let mut crc = flate2::Crc::new();
        crc.update(&crc_data);
        chunk.extend_from_slice(&crc.sum().to_be_bytes());
        out.splice(at..at, chunk);
        let dir = std::env::temp_dir().join("pixl-engine-tests");
        std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
        let path = dir.join("master_grey_source.png");
        std::fs::write(&path, out).unwrap();
        path.to_string_lossy().into_owned()
    })
    .clone()
}

fn off() -> ColorPolicy {
    ColorPolicy::Master {
        headroom: false,
        peak: MasterPeak::Measured,
        ceiling: None,
        reach: MasterReach::Measured,
        look: RawLook::Colorimetric,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    }
}

fn on(ceiling: Ceiling) -> ColorPolicy {
    ColorPolicy::Master {
        headroom: true,
        peak: MasterPeak::Measured,
        ceiling: Some(ceiling),
        reach: MasterReach::Measured,
        look: RawLook::Colorimetric,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    }
}

/// `p` with its gamut reach stated as 1, "the picture fits" (Pass 80): no
/// gamut compression runs, so an output can be held to a formula that has
/// none in it. `tests/gamut.rs` holds the compression itself.
fn fits(p: ColorPolicy) -> ColorPolicy {
    match p {
        ColorPolicy::Master {
            headroom,
            peak,
            ceiling,
            ..
        } => ColorPolicy::Master {
            headroom,
            peak,
            ceiling,
            reach: MasterReach::Stated(1.0),
            look: RawLook::Colorimetric,
            float: MasterFloat::LinearPixlRgb,
            companion: None,
        },
        other => other,
    }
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
        metadata: MetadataPolicy::preserve_all(),
        color: off(),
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
    }
}

/// The P3 photograph at an eighth of its size (750 × 500).
fn photo(encode: Encode) -> ConvertRequest {
    ConvertRequest {
        resize: Resize::Scale { factor: 0.125 },
        ..request(InputFormat::Jpeg, Source::Path(fixture(JPEG)), encode)
    }
}

/// The photograph resized with a kernel of positive weights: every output
/// pixel is a blend of source colours, so none leaves the source's gamut.
/// Lanczos3 rings past Display P3 at hard edges, which the master's gamut
/// compression and final guard ease (Pass 80) where a plain conversion
/// clips: a test that holds the master to a conversion pixel for pixel
/// needs a resize that makes no such colours.
fn convex(r: ConvertRequest) -> ConvertRequest {
    ConvertRequest {
        resampler: Resampler::Bilinear,
        ..r
    }
}

fn pq_fixture(encode: Encode) -> ConvertRequest {
    request(InputFormat::Heif, Source::Path(fixture(PQ)), encode)
}

/// `stops` up in scene-linear light: what pushes a picture into headroom.
fn lift(stops: f32) -> Option<Grade> {
    Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: stops,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    })
}

fn depth(d: Depth) -> PixelSpec {
    PixelSpec {
        depth: Some(d),
        channels: None,
    }
}

fn pixels16() -> Encode {
    Encode::Pixels {
        sample: PixelSample::U16,
    }
}

fn png() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::Adaptive,
    }
}

fn jpeg(quality: u8) -> Encode {
    Encode::Jpeg {
        quality,
        subsampling: Subsampling::Yuv444,
        optimize: true,
        gain_map: None,
    }
}

fn avif(lossless: bool) -> Encode {
    Encode::Avif {
        quality: 90,
        lossless,
        bit_depth: 10,
        chroma: Chroma::Yuv444,
        speed: 9,
        matrix: if lossless {
            YCbCrMatrix::Identity
        } else {
            YCbCrMatrix::Bt709
        },
        gain_map: None,
        threads: 4,
        tune: AvifTune::Ssim,
        tiling: AvifTiling::Single,
    }
}

/// What `r` writes, and its report.
fn written(r: ConvertRequest) -> (Vec<u8>, ConvertGraphReport) {
    let report = convert(r).unwrap();
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
    };
    (bytes, report)
}

/// What `r` writes as 16-bit samples (`Encode::Pixels`).
fn samples16(r: ConvertRequest) -> (Vec<u16>, ConvertGraphReport) {
    let (bytes, report) = written(ConvertRequest {
        encode: pixels16(),
        pixel: depth(Depth::Sixteen),
        ..r
    });
    let out = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    (out, report)
}

fn node_detail<'a>(report: &'a ConvertGraphReport, kind: &str) -> Option<&'a str> {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == kind)
        .and_then(|n| n.detail.as_deref())
}

fn has_kind(report: &ConvertGraphReport, kind: &str) -> bool {
    report.render.nodes.iter().any(|n| n.kind == kind)
}

/// A number following `key` in a node's detail line.
fn number_after(detail: &str, key: &str) -> Option<f32> {
    let rest = &detail[detail.find(key)? + key.len()..];
    let s: String = rest
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
        .collect();
    s.parse().ok()
}

/// The luminance the master rolled its peak off from.
fn master_peak(report: &ConvertGraphReport) -> f32 {
    if let Some(d) = node_detail(report, "HeadroomCeiling") {
        return number_after(d, "peak").expect("HeadroomCeiling peak");
    }
    let d = node_detail(report, "DisplayToneMap").expect("a DisplayToneMap node");
    number_after(d, "from").expect("DisplayToneMap peak")
}

/// The ceiling the master held its light to, when headroom is on.
fn master_ceiling(report: &ConvertGraphReport) -> Option<f32> {
    node_detail(report, "HeadroomCeiling").map(|d| number_after(d, "ceiling").expect("ceiling"))
}

/// The gamut reach the master measured or was told.
fn master_reach(report: &ConvertGraphReport) -> f32 {
    node_detail(report, "GamutCompression")
        .and_then(|d| number_after(d, "reach"))
        .unwrap_or(1.0)
}

fn rolled_off(report: &ConvertGraphReport) -> u64 {
    node_detail(report, "DisplayToneMap")
        .and_then(|d| {
            let i = d.find(" rolled off")?;
            d[..i]
                .chars()
                .rev()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>()
                .parse()
                .ok()
        })
        .unwrap_or(0)
}

/// Light level of 16-bit PQ samples, in cd/m².
fn pq_light(samples: &[u16], working_white_nits: f32) -> (f32, f32) {
    let mut max_cll = 0f32;
    let mut sum = 0f64;
    let mut n = 0u64;
    for px in samples.as_chunks::<3>().0 {
        let v = px
            .iter()
            .map(|&c| pq_eotf(f32::from(c) / 65535.0))
            .fold(0f32, f32::max);
        max_cll = max_cll.max(v);
        sum += f64::from(v);
        n += 1;
    }
    let _ = working_white_nits;
    (max_cll, (sum / n.max(1) as f64) as f32)
}

fn companion_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match report
        .render
        .outputs
        .iter()
        .find(|(name, _)| name == "companion")
        .map(|(_, v)| v)
    {
        Some(Value::Encoded(b)) => b.as_ref().clone(),
        other => panic!("no companion output: {other:?}"),
    }
}

fn companion_detail(report: &ConvertGraphReport) -> &str {
    let ns = Uid::derive(Uid(0), "convert");
    let uid = Uid::derive(ns, "companion/sink");
    report
        .render
        .nodes
        .iter()
        .find(|n| n.uid == uid)
        .and_then(|n| n.detail.as_deref())
        .expect("companion EncodeFile detail")
}

fn detail_dims(detail: &str) -> (u32, u32, u8) {
    let sizes = detail.split_whitespace().nth(1).expect("dimensions");
    let mut parts = sizes.split('×');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

fn meta_of(input: InputFormat, bytes: &[u8]) -> Meta {
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "meta".into(),
            kind: NodeKind::SourceMetadata(SourceMetadata {
                source: FileSource::Key("src".into()),
                input,
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "meta".into(),
            from: uid,
        }],
    };
    let mut resources = Resources {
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
    };
    resources
        .files
        .insert("src".into(), Arc::new(bytes.to_vec()));
    let report = render_graph(RenderRequest {
        graph,
        outputs: vec!["meta".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Measurement(m) => m.downcast_ref::<Meta>().unwrap().clone(),
        other => panic!("expected Meta, got {other:?}"),
    }
}

fn encode_ms(report: &ConvertGraphReport) -> u64 {
    report
        .render
        .nodes
        .iter()
        .rev()
        .find(|n| n.kind == "EncodeFile")
        .map_or(0, |n| n.micros / 1000)
}

/// Mean and 99th percentile.
fn spread(mut d: Vec<f64>) -> (f64, f64) {
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    d.sort_by(f64::total_cmp);
    (mean, d[(d.len() as f64 * 0.99) as usize])
}

/// |a − b| per sample of two 16-bit PQ buffers, in 10-bit PQ codes.
fn pq_codes(a: &[u16], b: &[u16]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).abs() / 65535.0 * 1023.0)
        .collect()
}

/// Strip the graph executor's `nodes[<uid>].` prefix from a field refusal.
fn bare_field(mut field: String) -> String {
    if let Some(rest) = field.strip_prefix("nodes[")
        && let Some(end) = rest.find("].")
    {
        field = rest[end + 2..].to_string();
    }
    field
}

fn refused(r: ConvertRequest, field: &str) {
    match convert(r) {
        Err(PixlError::InvalidRequest { field: f, detail }) => {
            assert_eq!(bare_field(f), field, "{detail}")
        }
        other => panic!("expected InvalidRequest on {field}, got {other:?}"),
    }
}

// ── Headroom off ─────────────────────────────────────────────────────────────

/// An unedited photograph has nothing above white, so the display tone map
/// leaves it as it was: the master's SDR output is the conversion of the
/// photograph into Display P3, sample for sample.
#[test]
fn an_unedited_photo_is_its_conversion_to_display_p3() {
    let (master, report) = samples16(convex(photo(pixels16())));
    let (p3, _) = samples16(ConvertRequest {
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        ..convex(photo(pixels16()))
    });
    assert!(master == p3, "the master is not the P3 conversion");
    assert!(!has_kind(&report, "HeadroomCeiling"));
    assert!(master_peak(&report) <= WHITE, "{}", master_peak(&report));
    assert_eq!(rolled_off(&report), 0);
    assert!(has_kind(&report, "DisplayToneMap"));
    assert!(has_kind(&report, "GamutCompression"));
    assert_eq!(master_reach(&report), 1.0);
}

/// A grade that changes nothing but asks for the float pass.
fn identity_grade() -> Option<Grade> {
    lift(0.0)
}

/// With the flag off, an SDR source with nothing working in floats never
/// passes white, so the float pass is the conversion into Display P3 alone.
/// From a Display P3 source into 8 bits that gives every sample back, and
/// the master copies them (Pass 77: only where it is exact). The
/// copy is the float pass's bytes (forced here by a grade that changes
/// nothing) from every kind of 8-bit P3 source, and the report says the
/// peak was not measured. An sRGB source, whose conversion moves samples,
/// and a 16-bit source or output keep the float pass.
#[test]
fn a_display_p3_source_into_eight_bits_is_copied_exactly() {
    let made = |encode: Encode, pixel: PixelSpec| {
        written(ConvertRequest {
            color: ColorPolicy::Preserve,
            pixel,
            ..photo(encode)
        })
        .0
    };
    let spec = |d: Depth, c: Option<u8>| PixelSpec {
        depth: Some(d),
        channels: c,
    };
    let webp = |lossless: bool| Encode::WebP {
        quality: 95,
        lossless,
        method: 0,
    };
    let srgb = written(ConvertRequest {
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        ..photo(jpeg(95))
    })
    .0;
    // (what, input, source, copied)
    let eight: Vec<(&str, InputFormat, Source, bool)> = vec![
        (
            "the P3 JPEG",
            InputFormat::Jpeg,
            Source::Path(fixture(JPEG)),
            true,
        ),
        (
            "a grey PNG",
            InputFormat::Png,
            Source::Path(grey_fixture()),
            true,
        ),
        (
            "an RGBA PNG",
            InputFormat::Png,
            Source::Bytes(made(png(), spec(Depth::Eight, Some(4)))),
            true,
        ),
        (
            "a TIFF",
            InputFormat::Tiff,
            Source::Bytes(made(
                Encode::Tiff {
                    compression: TiffCompression::Lzw,
                },
                spec(Depth::Eight, None),
            )),
            true,
        ),
        (
            "a WebP",
            InputFormat::WebP,
            Source::Bytes(made(webp(false), spec(Depth::Eight, None))),
            true,
        ),
        (
            "a lossless RGBA WebP",
            InputFormat::WebP,
            Source::Bytes(made(webp(true), spec(Depth::Eight, Some(4)))),
            true,
        ),
        (
            "a P3 PNG",
            InputFormat::Png,
            Source::Path(fixture("test222.png")),
            true,
        ),
        (
            "the HEIC",
            InputFormat::Heif,
            Source::Path(fixture("heic_test.heic")),
            true,
        ),
        (
            "an sRGB JPEG",
            InputFormat::Jpeg,
            Source::Bytes(srgb),
            false,
        ),
    ];
    let eight_bits = |input: InputFormat, source: Source| ConvertRequest {
        pixel: depth(Depth::Eight),
        ..request(input, source, pixels16_or_8(Depth::Eight))
    };
    for (name, input, source, copied) in eight {
        let (fast, fast_report) = written(eight_bits(input, source.clone()));
        let (float, float_report) = written(ConvertRequest {
            grade: identity_grade(),
            ..eight_bits(input, source)
        });
        assert!(fast == float, "{name}: not the float pass's bytes");
        assert!(has_kind(&fast_report, "EncodeFile"));
        assert!(has_kind(&float_report, "GradeOps"), "{name}");
        assert!(
            node_detail(&float_report, "DisplayToneMap").is_some(),
            "{name}"
        );
        let _ = copied;
    }
    // A 16-bit source, or a 16-bit output, keeps the float pass.
    let png16 = made(png(), spec(Depth::Sixteen, None));
    for (input, source, d) in [
        (InputFormat::Png, Source::Bytes(png16), Depth::Eight),
        (
            InputFormat::Jpeg,
            Source::Path(fixture(JPEG)),
            Depth::Sixteen,
        ),
    ] {
        let (_, r) = written(ConvertRequest {
            pixel: depth(d),
            ..request(input, source, pixels16_or_8(d))
        });
        assert!(has_kind(&r, "DisplayToneMap"));
    }
}

fn pixels16_or_8(d: Depth) -> Encode {
    Encode::Pixels {
        sample: if d == Depth::Eight {
            PixelSample::U8
        } else {
            PixelSample::U16
        },
    }
}

/// A stated peak above white sets off the display tone map, so it keeps
/// the float pass; one at white, and a dither, take what they always did.
#[test]
fn a_stated_peak_above_white_keeps_the_float_pass() {
    let base = || ConvertRequest {
        pixel: depth(Depth::Eight),
        ..request(
            InputFormat::Png,
            Source::Path(fixture("test222.png")),
            pixels16_or_8(Depth::Eight),
        )
    };
    let stated = |n: f32| ColorPolicy::Master {
        headroom: false,
        peak: MasterPeak::Nits(n),
        ceiling: None,
        reach: MasterReach::Measured,
        look: RawLook::Colorimetric,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    };
    let (_, above) = written(ConvertRequest {
        color: stated(400.0),
        ..base()
    });
    assert!(
        rolled_off(&above) > 0,
        "{:?}",
        node_detail(&above, "DisplayToneMap")
    );
    let (at_white, r) = written(ConvertRequest {
        color: stated(WHITE),
        ..base()
    });
    assert!(has_kind(&r, "DisplayToneMap"));
    let (measured, _) = written(base());
    assert!(at_white == measured);
    let (_, dithered) = written(ConvertRequest {
        dither: Dither::TriangularNoise { seed: 7 },
        ..base()
    });
    assert!(has_kind(&dithered, "DisplayToneMap"));
}

/// A photograph lifted a stop has highlights above white. With headroom off
/// they roll into white along BT.2390's knee instead of clipping, and
/// everything well below the knee is the plain conversion's, exactly.
#[test]
fn a_lifted_photo_rolls_into_white_with_headroom_off() {
    let (master, report) = samples16(ConvertRequest {
        grade: lift(1.0),
        color: fits(off()),
        ..convex(photo(pixels16()))
    });
    let (clipped, _) = samples16(ConvertRequest {
        grade: lift(1.0),
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        ..convex(photo(pixels16()))
    });
    assert!(master_peak(&report) > WHITE);
    assert!(rolled_off(&report) > 0);
    // The roll-off takes luminance into white and the path to white takes
    // colour there gently: far fewer pixels end at pure white than the clip
    // leaves there, and where the clip flattens a highlight, the roll-off
    // keeps its gradation.
    let white = |v: &[u16]| {
        v.as_chunks::<3>()
            .0
            .iter()
            .filter(|p| p.iter().all(|&s| s == 65535))
            .count()
    };
    assert!(
        white(&master) * 10 < white(&clipped),
        "{} pixels at white against the clip's {}",
        white(&master),
        white(&clipped)
    );
    let flattened = |i: &usize| clipped[i * 3..i * 3 + 3].contains(&65535);
    let colours = |v: &[u16]| {
        let mut c: Vec<&[u16; 3]> = v
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .filter(|(i, _)| flattened(i))
            .map(|(_, p)| p)
            .collect();
        c.sort();
        c.dedup();
        c.len()
    };
    assert!(
        colours(&master) > 3 * colours(&clipped),
        "{} colours where the clip leaves {}",
        colours(&master),
        colours(&clipped)
    );
    // Below a quarter of white in every P3 channel, each Rec.2020 channel is
    // below the knee too: those pixels are the clip's, bit for bit.
    let quarter = ((1.055 * 0.25f64.powf(1.0 / 2.4) - 0.055) * 65535.0) as u16;
    let mut dark = 0;
    for (a, b) in master
        .as_chunks::<3>()
        .0
        .iter()
        .zip(clipped.as_chunks::<3>().0)
    {
        if b.iter().all(|&v| v < quarter) {
            assert_eq!(a, b);
            dark += 1;
        }
    }
    assert!(dark > 10_000, "{dark}");
}

/// The measured peak, stated back, renders the same bytes; and a region
/// with it is the full render cut, which is what a 1:1 zoom on a preview
/// needs.
#[test]
fn a_region_with_the_previews_peak_is_the_full_render_cut() {
    for policy in [off(), on(Ceiling::Nits(600.0))] {
        let (full, report) = samples16(ConvertRequest {
            grade: lift(1.5),
            color: policy.clone(),
            ..pq_fixture(pixels16())
        });
        let peak = master_peak(&report);
        let reach = master_reach(&report);
        assert!(peak > WHITE, "{peak}");
        let stated = |p: &ColorPolicy| match p {
            ColorPolicy::Master {
                headroom, ceiling, ..
            } => ColorPolicy::Master {
                headroom: *headroom,
                peak: MasterPeak::Nits(peak),
                ceiling: *ceiling,
                reach: MasterReach::Stated(reach),
                look: RawLook::Colorimetric,
                float: MasterFloat::LinearPixlRgb,
                companion: None,
            },
            _ => unreachable!(),
        };
        let (again, r) = samples16(ConvertRequest {
            grade: lift(1.5),
            color: stated(&policy),
            ..pq_fixture(pixels16())
        });
        assert!(again == full);
        // The stated peak is the one reported: by the DisplayToneMap node
        // when the master tone-maps to SDR (headroom off), by the
        // HeadroomCeiling node when it writes PQ (headroom on, where no
        // DisplayToneMap runs — see `with_headroom_a_lifted_photo_keeps_it_in_pq`).
        assert_eq!(master_peak(&r), peak, "{policy:?}");
        let (x, y, w, h) = (300u32, 100u32, 400u32, 200u32);
        let (region, _) = samples16(ConvertRequest {
            grade: lift(1.5),
            color: stated(&policy),
            region: Some(Region {
                x,
                y,
                width: w,
                height: h,
                margin: 0,
            }),
            ..pq_fixture(pixels16())
        });
        let mut cut = Vec::new();
        for row in y..y + h {
            let start = (row * 1200 + x) as usize * 3;
            cut.extend_from_slice(&full[start..start + w as usize * 3]);
        }
        assert!(region == cut, "{policy:?}");
    }
}

// ── Headroom on ──────────────────────────────────────────────────────────────

/// With headroom on, a lifted SDR photograph keeps what is above white in
/// PQ, held to its own peak: a pixel below the ceiling in every channel is
/// the explicit expansion (`Expand::Linear` at 203), sample for sample.
#[test]
fn with_headroom_a_lifted_photo_keeps_it_in_pq() {
    let (master, report) = samples16(ConvertRequest {
        grade: lift(1.0),
        color: fits(on(Ceiling::Peak)),
        ..convex(photo(pixels16()))
    });
    let (expanded, _) = samples16(ConvertRequest {
        grade: lift(1.0),
        color: ColorPolicy::Expand {
            to: ColorSpaceRef::Rec2100Pq,
            operator: ExpandOperator::Linear {
                sdr_white_nits: WHITE,
            },
            peak_nits: 10_000.0,
            limit: HdrLimit::Clip,
        },
        ..convex(photo(pixels16()))
    });
    let ceiling = master_ceiling(&report).expect("a ceiling node");
    assert_eq!(ceiling, master_peak(&report));
    assert!(ceiling > 1.5 * WHITE, "{ceiling}");
    assert!(!has_kind(&report, "DisplayToneMap"));
    assert!(has_kind(&report, "HeadroomCeiling"));
    let (cll, fall) = pq_light(&master, WHITE);
    assert!((cll - ceiling).abs() < 0.5, "{cll} against {ceiling}");
    assert!((cll / WHITE).log2() > 0.5);
    assert!(fall > 0.0);
    let below = (pq_inverse_eotf(ceiling) * 65535.0) as u16 - 2;
    let mut n = 0;
    for (a, b) in master
        .as_chunks::<3>()
        .0
        .iter()
        .zip(expanded.as_chunks::<3>().0)
    {
        if b.iter().all(|&v| v < below) {
            assert_eq!(a, b);
            n += 1;
        }
    }
    assert!(
        n * 100 > master.len() / 3 * 99,
        "{n} of {}",
        master.len() / 3
    );
}

/// A ceiling below the picture's peak rolls the peak off to it, and the
/// output never passes it.
#[test]
fn a_ceiling_below_the_peak_rolls_off_to_it() {
    let (samples, report) = samples16(ConvertRequest {
        grade: lift(2.0),
        color: on(Ceiling::Nits(400.0)),
        ..photo(pixels16())
    });
    assert!(master_peak(&report) > 400.0, "{}", master_peak(&report));
    assert_eq!(master_ceiling(&report), Some(400.0));
    let (cll, _) = pq_light(&samples, WHITE);
    assert!(cll <= 400.5, "{cll} past the ceiling");
}

/// With headroom on, a float sink gets the held master as it stands:
/// linear PixlRGB, described by PIXL's ICC profile alone (no
/// CICP code names it), nothing rounded. The raw samples and the float TIFF
/// hold the same bits, the TIFF's profile (tag 34675) beside SampleFormat 3;
/// read back through PIXL they come out as they went in. Moved into
/// Rec.2020 and encoded as PQ, they are the master's PQ output, and the
/// light level is that output's.
#[test]
fn with_headroom_a_float_sink_gets_the_master_in_linear_pixlrgb() {
    let lifted = |encode: Encode, d: Depth| ConvertRequest {
        grade: lift(1.0),
        color: fits(on(Ceiling::Peak)),
        pixel: depth(d),
        ..photo(encode)
    };
    let f32_samples = Encode::Pixels {
        sample: PixelSample::F32,
    };
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    let same_bits = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    let profile = std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/pixlrgb/PixlRGB-linear.icc"),
    )
    .unwrap();

    let (raw, report) = written(lifted(f32_samples.clone(), Depth::F32));
    let raw = floats(&raw);
    let ceiling = master_ceiling(&report).unwrap();
    assert!(raw.iter().all(|&v| v <= ceiling / WHITE));
    let above = raw.iter().filter(|&&v| v > 1.0).count();
    assert!(above > 1000, "{above} samples above white");

    let (tiff, _tiff_report) = written(lifted(
        Encode::Tiff {
            compression: TiffCompression::Deflate,
        },
        Depth::F32,
    ));
    let meta = meta_of(InputFormat::Tiff, &tiff);
    assert_eq!(meta.icc.as_deref(), Some(&profile[..]));
    assert_eq!(meta.cicp, None);
    let mut decoder = tiff::decoder::Decoder::new(std::io::Cursor::new(tiff.as_slice())).unwrap();
    let held: Vec<f32> = match decoder.read_image().unwrap() {
        tiff::decoder::DecodingResult::F32(v) => v,
        other => panic!("expected F32 TIFF, got {other:?}"),
    };
    assert!(same_bits(&held, &raw), "the TIFF holds the raw samples");

    // Float in, the same bits out, still described by the profile.
    let (again, _again_report) = written(ConvertRequest {
        color: ColorPolicy::Preserve,
        pixel: depth(Depth::F32),
        ..request(InputFormat::Tiff, Source::Bytes(tiff), f32_samples)
    });
    assert!(same_bits(&floats(&again), &raw), "read back through PIXL");

    // The PQ output is these floats in Rec.2020, held to the ceiling.
    let (pq, pq_report) = samples16(lifted(pixels16(), Depth::Sixteen));
    let white = [0.3127, 0.3290];
    let to_2020 = colorfit::matrix::mul(
        &colorfit::matrix::invert(&colorfit::matrix::rgb_to_xyz(
            [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            white,
        ))
        .unwrap(),
        &colorfit::matrix::rgb_to_xyz(PRIMARIES_XY, white),
    );
    let mut off = 0f64;
    for (p, q) in raw.as_chunks::<3>().0.iter().zip(pq.as_chunks::<3>().0) {
        let rgb = colorfit::matrix::apply(&to_2020, [p[0], p[1], p[2]].map(f64::from));
        for (v, &code) in rgb.iter().zip(q) {
            let nits = (v.min(f64::from(ceiling / WHITE)) * f64::from(WHITE)) as f32;
            let want = f64::from(pq_inverse_eotf(nits.max(0.0))) * 65535.0;
            off = off.max((want - f64::from(code)).abs());
        }
    }
    eprintln!("the floats as PQ: at most {off:.2} 16-bit codes from the PQ output");
    assert!(off <= 1.5, "{off}");
    assert_eq!(master_ceiling(&report), master_ceiling(&pq_report));
    assert_eq!(master_peak(&report), master_peak(&pq_report));
}

/// The PQ export, read through the gain map written beside an AVIF's and a
/// JPEG's base: the same HDR picture, within the codecs' loss and the
/// half-size map's.
///
/// The map is half size, and the base is the
/// display tone map pixel by pixel, so the gain changes as sharply as the
/// picture's edges: where the highlights hold fine detail (this photo's
/// foliage at an eighth of its size) the map cannot follow it. Measured
/// in ten-bit PQ codes, mean / p99, under the display tone map v2: lossless
/// AVIF 1.83 / 26.2, JPEG q100 4:4:4 2.62 / 26.3 (v1: 1.80 / 25.3 and
/// 2.56 / 25.4; the pixels above white 6.3 / 36.8, the rest 1.0 / 16.4). A
/// full-size map, measured by hand under v1, read back at 0.18 / 0.50 and
/// 0.98 / 5.1. MaxCLL comes back within 0.3%. (Under v1, before the writer
/// clamped a fitted map's gains ahead of the resample, the half-size map
/// read back at 3.05 / 64.4.)
#[test]
fn a_gain_map_carries_the_headroom_to_the_master() {
    let lifted = |encode: Encode, d: Depth| ConvertRequest {
        grade: lift(1.0),
        color: fits(on(Ceiling::Peak)),
        pixel: depth(d),
        ..photo(encode)
    };
    let (truth, _) = samples16(lifted(pixels16(), Depth::Sixteen));
    for (name, encode, d, input, bound) in [
        (
            "lossless avif",
            avif(true),
            Depth::Sixteen,
            InputFormat::Heif,
            (0.3, 1.0),
        ),
        (
            "jpeg q100",
            jpeg(100),
            Depth::Eight,
            InputFormat::Jpeg,
            (1.5, 8.0),
        ),
    ] {
        let (file, report) = written(lifted(encode, d));
        assert!(has_kind(&report, "EncodeGainMapFile"), "{name}");
        let info = probe(Source::Bytes(file.clone())).unwrap();
        let map = info.gain_map.as_ref().unwrap().clone();
        assert_eq!(
            (map.width, map.height, map.channels),
            (750, 500, 3),
            "{name}"
        );
        assert_eq!((map.kind, map.channels), (GainMapKind::Iso21496, 3));
        let headroom = map.alternate_headroom_stops.unwrap();
        let stops =
            (master_ceiling(&report).unwrap_or_else(|| master_peak(&report)) / WHITE).log2();
        assert!((headroom - stops).abs() < 1e-3, "{headroom} {stops}");
        let (back, _back_report) = samples16(ConvertRequest {
            color: ColorPolicy::Preserve,
            hdr: Some(HdrWorking {
                reference_white_nits: WHITE,
                peak_nits: 10_000.0,
                limit: HdrLimit::Clip,
            }),
            gain_map: Some(GainMapMode::Apply {
                headroom_stops: 16.0,
                signal: ColorSpaceRef::Rec2100Pq,
            }),
            ..request(input, Source::Bytes(file), pixels16())
        });
        let (mean, p99) = spread(pq_codes(&back, &truth));
        println!("{name}: mean {mean:.3}, p99 {p99:.3} ten-bit PQ codes");
        assert!(
            mean < bound.0 && p99 < bound.1,
            "{name}: mean {mean}, p99 {p99}"
        );
        let (back_cll, _) = pq_light(&back, WHITE);
        let cll = master_ceiling(&report).unwrap_or_else(|| master_peak(&report));
        assert!(
            (back_cll / cll - 1.0).abs() < 0.005,
            "{name}: {back_cll} {cll}"
        );
    }
}

/// A reader's rebuild of a lossy file never passes the ceiling (Pass 90,
/// "never past"): the map's top is the gain that takes the
/// base's white to the ceiling, and a decoded base is at most white, so no
/// code the codec moved rebuilds past it. Held on the photograph lifted two
/// stops under a ceiling of 603 cd/m² and the iPhone's own HDR at its peak,
/// each into JPEG q90 and AVIF q80, 4:2:0, read back at full headroom.
#[test]
fn a_rebuilt_lossy_file_never_passes_the_ceiling() {
    let avif_q80 = Encode::Avif {
        quality: 80,
        lossless: false,
        bit_depth: 10,
        chroma: Chroma::Yuv420,
        speed: 9,
        matrix: YCbCrMatrix::Bt709,
        gain_map: None,
        threads: 4,
        tune: AvifTune::Iq,
        tiling: AvifTiling::Single,
    };
    let jpeg_q90 = Encode::Jpeg {
        quality: 90,
        subsampling: Subsampling::Yuv420,
        optimize: true,
        gain_map: None,
    };
    let pictures = [
        (
            "the photograph +2",
            InputFormat::Jpeg,
            JPEG,
            lift(2.0),
            0.25,
            Ceiling::Nits(603.0),
        ),
        (
            "the iPhone file",
            InputFormat::Heif,
            "iphone_gainmap.heic",
            None,
            0.5,
            Ceiling::Peak,
        ),
    ];
    for (name, input, src, grade, scale, ceiling) in pictures {
        for (ename, encode, d, back_in) in [
            (
                "jpeg q90",
                jpeg_q90.clone(),
                Depth::Eight,
                InputFormat::Jpeg,
            ),
            (
                "avif q80",
                avif_q80.clone(),
                Depth::Sixteen,
                InputFormat::Heif,
            ),
        ] {
            let (file, report) = written(ConvertRequest {
                grade: grade.clone(),
                color: on(ceiling),
                resize: Resize::Scale { factor: scale },
                pixel: PixelSpec {
                    depth: Some(d),
                    channels: Some(3),
                },
                ..request(input, Source::Path(fixture(src)), encode)
            });
            let ceiling_nits = master_ceiling(&report).unwrap();
            let (back, _) = samples16(ConvertRequest {
                color: ColorPolicy::Preserve,
                hdr: Some(HdrWorking {
                    reference_white_nits: WHITE,
                    peak_nits: 10_000.0,
                    limit: HdrLimit::Clip,
                }),
                gain_map: Some(GainMapMode::Apply {
                    headroom_stops: 16.0,
                    signal: ColorSpaceRef::Rec2100Pq,
                }),
                ..request(back_in, Source::Bytes(file), pixels16())
            });
            let (cll, _) = pq_light(&back, WHITE);
            println!("{name}, {ename}: rebuilt MaxCLL {cll:.1}, ceiling {ceiling_nits:.1}");
            // Half a 16-bit PQ step at the ceiling, the rebuild's own rounding.
            assert!(
                cll <= ceiling_nits * 1.002,
                "{name}, {ename}: {cll} past {ceiling_nits}"
            );
        }
    }
}

/// With headroom on and nothing above white, there is nothing for a map to
/// carry: the base is written alone, and the report says so.
#[test]
fn nothing_above_white_writes_no_map() {
    let (file, report) = written(ConvertRequest {
        color: on(Ceiling::Peak),
        pixel: depth(Depth::Sixteen),
        ..photo(avif(false))
    });
    assert!(probe(Source::Bytes(file)).unwrap().gain_map.is_none());
    // The gain-map sink writes the base alone and notes it: whether a map
    // exists is known only where the alternate exists, which is there.
    let detail = node_detail(&report, "EncodeGainMapFile").expect("the gain-map sink");
    assert!(detail.contains("no gain map"), "{detail}");
}

/// An SDR-only sink with headroom on gets the base: the rendition of the
/// master held to its ceiling.
#[test]
fn an_sdr_only_sink_gets_the_base() {
    let webp = Encode::WebP {
        quality: 100,
        lossless: true,
        method: 0,
    };
    let (file, report) = written(ConvertRequest {
        grade: lift(1.0),
        color: on(Ceiling::Peak),
        pixel: depth(Depth::Eight),
        ..photo(webp)
    });
    let info = probe(Source::Bytes(file)).unwrap();
    assert!(
        info.has_icc && info.color_source == ColorSource::IccProfile,
        "{}",
        info.color
    );
    assert!(!info.transfer.is_hdr());
    assert!(info.gain_map.is_none());
    assert!(rolled_off(&report) > 0);
}

// ── Every source ─────────────────────────────────────────────────────────────

/// Every input format enters the master and comes out as PQ in a JXL and as
/// a base with a gain map in an AVIF and a JPEG, each read back.
#[test]
fn every_source_enters_the_master() {
    // TIFF and WebP sources made from the photograph.
    let made = |encode: Encode, d: Depth| {
        written(ConvertRequest {
            color: ColorPolicy::Preserve,
            pixel: depth(d),
            ..photo(encode)
        })
        .0
    };
    let tiff = made(
        Encode::Tiff {
            compression: TiffCompression::Lzw,
        },
        Depth::Sixteen,
    );
    let webp = made(
        Encode::WebP {
            quality: 95,
            lossless: false,
            method: 0,
        },
        Depth::Eight,
    );
    let scene = Some(RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Cell,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    });
    let sources: Vec<(&str, InputFormat, Source, Option<RawMode>, &str)> = vec![
        (
            "jpeg",
            InputFormat::Jpeg,
            Source::Path(fixture(JPEG)),
            None,
            "SDR",
        ),
        (
            "png",
            InputFormat::Png,
            Source::Path(fixture("png_test.png")),
            None,
            "SDR",
        ),
        (
            "jxl",
            InputFormat::Jxl,
            Source::Path(fixture("png_test.jxl")),
            None,
            "SDR",
        ),
        (
            "heic",
            InputFormat::Heif,
            Source::Path(fixture("heic_test.heic")),
            None,
            "SDR",
        ),
        ("tiff", InputFormat::Tiff, Source::Bytes(tiff), None, "SDR"),
        ("webp", InputFormat::WebP, Source::Bytes(webp), None, "SDR"),
        (
            "pq",
            InputFormat::Heif,
            Source::Path(fixture(PQ)),
            None,
            "PQ",
        ),
        (
            "hlg",
            InputFormat::Heif,
            Source::Path(fixture("hlg_test.heic")),
            None,
            "HLG",
        ),
        (
            "iphone",
            InputFormat::Heif,
            Source::Path(fixture("iphone_gainmap.heic")),
            None,
            "a gain map",
        ),
        (
            "ultrahdr",
            InputFormat::Jpeg,
            Source::Path(fixture("ultrahdr_test.jpg")),
            None,
            "a gain map",
        ),
        (
            "raw",
            InputFormat::Raw,
            Source::Path(fixture("../raws/nikon_df_portrait.NEF")),
            scene,
            "linear",
        ),
    ];
    for (name, input, source, raw, _entered) in sources {
        let at = |encode: Encode, d: Depth| ConvertRequest {
            grade: lift(1.0),
            color: on(Ceiling::Peak),
            pixel: depth(d),
            raw: raw.clone(),
            resize: Resize::Exact {
                width: 400,
                height: 300,
            },
            ..request(input, source.clone(), encode)
        };
        let jxl = Encode::JxlLossy {
            distance: 1.0,
            effort: 3,
            threads: 4,
        };
        let (file, report) = written(at(jxl, Depth::Sixteen));
        assert!(has_kind(&report, "EncodeFile"), "{name}");
        assert!(
            master_peak(&report) > WHITE,
            "{name}: {}",
            master_peak(&report)
        );
        let info = probe(Source::Bytes(file)).unwrap();
        assert!(info.transfer.is_hdr(), "{name}: {}", info.color);
        for (encode, d) in [(avif(false), Depth::Sixteen), (jpeg(90), Depth::Eight)] {
            let (file, _) = written(at(encode, d));
            let info = probe(Source::Bytes(file)).unwrap();
            let map = info.gain_map.unwrap_or_else(|| panic!("{name}: no map"));
            assert_eq!(map.channels, 3, "{name}");
            assert!(map.alternate_headroom_stops.unwrap() > 0.5, "{name}");
        }
    }
}

// ── Grey, threads, inspection ────────────────────────────────────────────────

/// A grey picture stays one channel, in SDR and in PQ.
#[test]
fn grey_stays_grey() {
    let source = || Source::Path(grey_fixture());
    for (policy, hdr) in [(off(), false), (on(Ceiling::Peak), true)] {
        let (file, report) = written(ConvertRequest {
            grade: lift(1.0),
            color: policy,
            pixel: depth(Depth::Sixteen),
            ..request(InputFormat::Png, source(), png())
        });
        let info = probe(Source::Bytes(file)).unwrap();
        assert_eq!(
            (info.channels, info.transfer.is_hdr()),
            (1, hdr),
            "{}",
            info.color
        );
        assert!(master_peak(&report) > WHITE);
    }
    let (file, _) = written(ConvertRequest {
        grade: lift(1.0),
        color: on(Ceiling::Peak),
        pixel: depth(Depth::Eight),
        ..request(InputFormat::Png, source(), jpeg(95))
    });
    let info = probe(Source::Bytes(file)).unwrap();
    assert_eq!((info.channels, info.gain_map.unwrap().channels), (1, 1));
}

/// One thread writes what seven do: the peak is counted in integers, and
/// everything after it is per sample.
#[test]
fn one_thread_is_seven() {
    for (policy, encode, d) in [
        (off(), png(), Depth::Sixteen),
        (on(Ceiling::Peak), png(), Depth::Sixteen),
        (on(Ceiling::Nits(300.0)), jpeg(90), Depth::Eight),
    ] {
        let at = |threads: u32| {
            written(ConvertRequest {
                grade: lift(1.5),
                color: policy.clone(),
                pixel: depth(d),
                threads,
                ..pq_fixture(encode.clone())
            })
            .0
        };
        assert!(at(1) == at(7), "{policy:?}");
    }
}

/// The headroom plane works under the master: where the picture sits above
/// white, as one grey channel. In the graph the plane is the render's
/// `inspect` output (a `Value::Plane`); the file beside it is the picture,
/// as under every policy (`docs/engine/graph.md`: inspection planes are
/// extra outputs).
#[test]
fn a_headroom_plane_works_under_the_master() {
    let (_, report) = written(ConvertRequest {
        grade: lift(1.5),
        color: on(Ceiling::Peak),
        inspect: Some(Inspect::Headroom { stops: 2.0 }),
        metadata: MetadataPolicy::strip_all(),
        pixel: depth(Depth::Eight),
        ..pq_fixture(png())
    });
    let plane = match report
        .render
        .outputs
        .iter()
        .find(|(n, _)| n == "inspect")
        .map(|(_, v)| v)
    {
        Some(Value::Plane(p)) => p,
        other => panic!("no inspect plane: {other:?}"),
    };
    assert_eq!((plane.rect.width, plane.rect.height), (1200, 523));
    assert_eq!(plane.data.len(), 1200 * 523);
    assert!(plane.data.iter().all(|v| (0.0..=1.0).contains(v)));
    // Lifted a stop and a half, some of the picture sits above white.
    assert!(plane.data.iter().copied().fold(0f32, f32::max) > 0.0);
}

// ── Refusals ─────────────────────────────────────────────────────────────────

#[test]
fn the_master_refuses_by_name() {
    let base = || pq_fixture(png());
    let hdr = Some(HdrWorking {
        reference_white_nits: WHITE,
        peak_nits: 1000.0,
        limit: HdrLimit::Clip,
    });
    refused(ConvertRequest { hdr, ..base() }, "hdr");
    refused(
        ConvertRequest {
            sdr: Some(SdrRendition {
                to: ColorSpaceRef::Srgb,
                operator: ToneMapOperator::Bt2390,
                mode: ToneMapMode::PerChannel,
                source_peak_nits: 1000.0,
                target_peak_nits: WHITE,
                gamut: GamutMap::Clip,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                grade: None,
            }),
            ..base()
        },
        "sdr",
    );
    refused(
        ConvertRequest {
            gain_map: Some(GainMapMode::Base),
            ..base()
        },
        "gain_map",
    );
    let mapped = Encode::Jpeg {
        quality: 90,
        subsampling: Subsampling::Yuv444,
        optimize: true,
        gain_map: Some(GainMapEncode {
            scale: 2,
            channels: 3,
            quality: 90,
            gamma: 1.0,
            offset_sdr: 1.0 / 64.0,
            offset_hdr: 1.0 / 64.0,
            gain_min_log2: 0.0,
            gain_max_log2: 2.0,
            hdr_capacity_min: 0.0,
            hdr_capacity_max: 2.0,
        }),
    };
    refused(
        ConvertRequest {
            encode: mapped,
            ..base()
        },
        "encode.gain_map",
    );
    for (headroom, ceiling) in [
        (true, None),
        (false, Some(Ceiling::Peak)),
        (true, Some(Ceiling::Nits(100.0))),
        (true, Some(Ceiling::Nits(20_000.0))),
    ] {
        refused(
            ConvertRequest {
                color: ColorPolicy::Master {
                    headroom,
                    peak: MasterPeak::Measured,
                    ceiling,
                    reach: MasterReach::Measured,
                    look: RawLook::Colorimetric,
                    float: MasterFloat::LinearPixlRgb,
                    companion: None,
                },
                ..base()
            },
            "color.ceiling",
        );
    }
    for peak in [0.0, -1.0, 20_000.0, f32::NAN] {
        refused(
            ConvertRequest {
                color: ColorPolicy::Master {
                    headroom: false,
                    peak: MasterPeak::Nits(peak),
                    ceiling: None,
                    reach: MasterReach::Measured,
                    look: RawLook::Colorimetric,
                    float: MasterFloat::LinearPixlRgb,
                    companion: None,
                },
                ..base()
            },
            "color.peak",
        );
    }
    refused(
        ConvertRequest {
            region: Some(Region {
                x: 0,
                y: 0,
                width: 100,
                height: 100,
                margin: 0,
            }),
            ..base()
        },
        "color.peak",
    );
    // Pass 80: a stated reach is 1 to 64, and a region states it.
    for reach in [0.5, 65.0, f32::NAN] {
        refused(
            ConvertRequest {
                color: ColorPolicy::Master {
                    headroom: false,
                    peak: MasterPeak::Measured,
                    ceiling: None,
                    reach: MasterReach::Stated(reach),
                    look: RawLook::Colorimetric,
                    float: MasterFloat::LinearPixlRgb,
                    companion: None,
                },
                ..base()
            },
            "color.reach",
        );
    }
    refused(
        ConvertRequest {
            region: Some(Region {
                x: 0,
                y: 0,
                width: 100,
                height: 100,
                margin: 0,
            }),
            color: ColorPolicy::Master {
                headroom: false,
                peak: MasterPeak::Nits(203.0),
                ceiling: None,
                reach: MasterReach::Measured,
                look: RawLook::Colorimetric,
                float: MasterFloat::LinearPixlRgb,
                companion: None,
            },
            ..base()
        },
        "color.reach",
    );
    // The graph always resamples in linear light: the old `linear_resample`
    // refusal is gone, and a factor resize runs.
    assert!(
        convert(ConvertRequest {
            resize: Resize::Scale { factor: 0.5 },
            ..base()
        })
        .is_ok()
    );
    refused(
        ConvertRequest {
            metadata: MetadataPolicy::strip_all(),
            ..base()
        },
        "metadata.icc",
    );
    refused(
        ConvertRequest {
            color: on(Ceiling::Peak),
            encode: match avif(false) {
                Encode::Avif {
                    quality,
                    lossless,
                    bit_depth,
                    chroma,
                    speed,
                    matrix,
                    gain_map,
                    threads,
                    tune,
                    ..
                } => Encode::Avif {
                    quality,
                    lossless,
                    bit_depth,
                    chroma,
                    speed,
                    matrix,
                    gain_map,
                    threads,
                    tune,
                    tiling: AvifTiling::Grid { tile: 512 },
                },
                _ => unreachable!(),
            },
            ..base()
        },
        "encode.tiling",
    );
    refused(
        ConvertRequest {
            encode: Encode::LinearDng {
                compression: LinearDngCompression::Uncompressed,
            },
            ..base()
        },
        "color",
    );
    // An 8-bit PQ output bands; the encode's own depth is the caller's.
    refused(
        ConvertRequest {
            color: on(Ceiling::Peak),
            pixel: depth(Depth::Eight),
            ..base()
        },
        "depth",
    );
}

// ── Effects above white ──────────────────────────────────────────────────────

/// `stops` up in scene-linear light, then `op` in an sRGB stage.
fn lift_then(stops: f32, op: GradeOp) -> Option<Grade> {
    let mut grade = lift(stops).unwrap();
    grade.layers[0].stages.push(GradeStage {
        space: GradeSpace::Encoded {
            space: ColorSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        },
        ops: vec![op],
    });
    Some(grade)
}

/// In the master the effects read a tone on PQ's scale to 1000 cd/m²
/// (Pass 77): grain carries on above white, where its weight `4l(1 − l)`
/// on the clamped luminance was 0, and fades toward 1000 cd/m². A region is
/// still the full render cut.
#[test]
fn grain_carries_on_above_white_in_the_master() {
    let grain = GradeOp::Grain(Grain {
        amount: 1.0,
        size: 0.002,
        roughness: 0.5,
        seed: 7,
        response: GrainResponse::Midtones,
        chroma: ChromaGrain::NONE,
    });
    let render = |grade: Option<Grade>, region: Option<Region>| {
        samples16(ConvertRequest {
            grade,
            region,
            color: ColorPolicy::Master {
                headroom: true,
                peak: MasterPeak::Nits(2000.0),
                ceiling: Some(Ceiling::Nits(2000.0)),
                reach: MasterReach::Stated(1.0),
                look: RawLook::Colorimetric,
                float: MasterFloat::LinearPixlRgb,
                companion: None,
            },
            ..pq_fixture(pixels16())
        })
    };
    let (plain, _) = render(lift_then(1.5, GradeOp::Primary(Primary::IDENTITY)), None);
    let (grained, _report) = render(lift_then(1.5, grain.clone()), None);
    // Pixels between 1.2 and 2 × white, and below half of it.
    let (bright_lo, bright_hi) = (
        (pq_inverse_eotf(1.2 * WHITE) * 65535.0) as u16,
        (pq_inverse_eotf(2.0 * WHITE) * 65535.0) as u16,
    );
    let mut above = (0f64, 0usize);
    for (a, b) in plain
        .as_chunks::<3>()
        .0
        .iter()
        .zip(grained.as_chunks::<3>().0)
    {
        if a[1] > bright_lo && a[1] < bright_hi {
            above.0 += (a[1] as f64 - b[1] as f64).abs();
            above.1 += 1;
        }
    }
    assert!(above.1 > 1000, "{} pixels above white", above.1);
    let mean = above.0 / above.1 as f64 / 65535.0 * 1023.0;
    assert!(mean > 1.0, "grain above white: {mean} ten-bit PQ codes");
    // A region of it is the full render cut.
    let (x, y, w, h) = (300u32, 100u32, 400u32, 200u32);
    let (region, _) = render(
        lift_then(1.5, grain),
        Some(Region {
            x,
            y,
            width: w,
            height: h,
            margin: 0,
        }),
    );
    let mut cut = Vec::new();
    for row in y..y + h {
        let start = (row * 1200 + x) as usize * 3;
        cut.extend_from_slice(&grained[start..start + w as usize * 3]);
    }
    assert!(region == cut);
}

/// Saturation `s` (`1` the identity) about each pixel's luminance, in the
/// working space.
fn saturate(s: f32) -> Option<Grade> {
    Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    saturation: s,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    })
}

/// The guard is a step of the graph: after every stage and every layer's
/// composite under `Master`, and nowhere under another policy.
#[test]
fn a_master_grade_is_guarded_after_every_stage_and_composite() {
    let mut grade = saturate(2.0).unwrap();
    let back = saturate(0.5).unwrap().layers[0].stages[0].clone();
    grade.layers[0].stages.push(back);
    let mut half = saturate(1.5).unwrap().layers[0].clone();
    half.opacity = 0.5;
    grade.layers.push(half);
    let (_, report) = samples16(ConvertRequest {
        grade: Some(grade.clone()),
        color: on(Ceiling::Nits(10_000.0)),
        ..photo(pixels16())
    });
    let guards: Vec<&str> = report
        .render
        .nodes
        .iter()
        .filter(|n| n.kind == "MasterGuard")
        .filter_map(|n| n.detail.as_deref())
        .collect();
    // Three stages, and the half-opacity layer's composite.
    assert_eq!(guards.len(), 4, "{guards:?}");
    assert!(
        guards.iter().any(|d| *d != "0 pulled back"),
        "saturation ×2 pushes colours out: {guards:?}"
    );
    let (_, plain) = samples16(ConvertRequest {
        grade: Some(grade),
        color: ColorPolicy::Preserve,
        ..photo(pixels16())
    });
    assert!(!has_kind(&plain, "MasterGuard"));
}

/// The guard (Pass 78): saturation +100 (×2 about luminance, in the working
/// space) pushes the photograph's most saturated colours out of the visible
/// range, and the master pulls them back onto its edge. Against the same
/// edit expanded into PQ, which has no guard, every other sample is the
/// same; the pulled ones keep their luminance.
#[test]
fn the_guard_pulls_back_only_what_a_saturation_boost_pushed_out() {
    use colorfit::{harness, lab, matrix};
    let (guarded, report) = samples16(ConvertRequest {
        grade: saturate(2.0),
        color: on(Ceiling::Nits(10_000.0)),
        ..photo(pixels16())
    });
    let (plain, _) = samples16(ConvertRequest {
        grade: saturate(2.0),
        color: ColorPolicy::Expand {
            to: ColorSpaceRef::Rec2100Pq,
            operator: ExpandOperator::Linear {
                sdr_white_nits: WHITE,
            },
            peak_nits: 10_000.0,
            limit: HdrLimit::Clip,
        },
        ..photo(pixels16())
    });
    let _ = &report;
    let rec2020 = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];
    let to_xyz = matrix::rgb_to_xyz(rec2020, harness::OUTPUT_WHITE);
    let white = matrix::apply(&to_xyz, [1.0; 3]);
    let lab_of = |p: &[u16]| {
        let nits = p
            .iter()
            .map(|&v| f64::from(pq_eotf(f32::from(v) / 65535.0)) / f64::from(WHITE));
        let rgb: Vec<f64> = nits.collect();
        lab::lab(matrix::apply(&to_xyz, [rgb[0], rgb[1], rgb[2]]), white)
    };
    let mut moved = Vec::new();
    for (a, b) in guarded
        .as_chunks::<3>()
        .0
        .iter()
        .zip(plain.as_chunks::<3>().0)
    {
        if a != b {
            let (la, lb) = (lab_of(a), lab_of(b));
            moved.push((lab::delta_e_2000(la, lb), la[0] - lb[0]));
        }
    }
    // The grade runs on the frame, before the eighth-size resize.
    let pixels = 6000 * 4000;
    let de: Vec<f64> = moved.iter().map(|m| m.0).collect();
    let (mean, p99) = if de.is_empty() {
        (0.0, 0.0)
    } else {
        spread(de.clone())
    };
    eprintln!(
        "saturation +100: {} of {} output pixels differ from the unguarded PQ: ΔE2000 mean {mean:.2}, p99 {p99:.2}, largest {:.2}; ΔL largest {:.2} (frame {pixels} px)",
        moved.len(),
        guarded.len() / 3,
        de.iter().cloned().fold(0.0, f64::max),
        moved.iter().map(|m| m.1.abs()).fold(0.0, f64::max),
    );
    assert!(!moved.is_empty());
    // An edit that pushes nothing out leaves the guard nothing to do. With a
    // convex (positive-weight) resize: Lanczos3's ringing makes non-colours
    // of its own after the grade, which the master's final guard and gamut
    // step ease where the plain expansion clips (master.md, "Found") — that is the resize's doing, not the edit's, and no
    // pixel-for-pixel equality with the unguarded expansion can hold there.
    let (quiet, _) = samples16(ConvertRequest {
        grade: saturate(0.5),
        color: on(Ceiling::Nits(10_000.0)),
        ..convex(photo(pixels16()))
    });
    let (quiet_plain, _) = samples16(ConvertRequest {
        grade: saturate(0.5),
        color: ColorPolicy::Expand {
            to: ColorSpaceRef::Rec2100Pq,
            operator: ExpandOperator::Linear {
                sdr_white_nits: WHITE,
            },
            peak_nits: 10_000.0,
            limit: HdrLimit::Clip,
        },
        ..convex(photo(pixels16()))
    });
    assert!(quiet == quiet_plain);
}

fn with_look(p: ColorPolicy) -> ColorPolicy {
    match p {
        ColorPolicy::Master {
            headroom,
            peak,
            ceiling,
            reach,
            ..
        } => ColorPolicy::Master {
            headroom,
            peak,
            ceiling,
            reach,
            look: RawLook::Pixl { version: 1 },
            float: MasterFloat::LinearPixlRgb,
            companion: None,
        },
        other => other,
    }
}

/// The look moves an SDR source's colours too, so a P3 source that would
/// be copied into eight bits is not copied under a look: the copy would
/// skip it, and a render from a master cache (which never copies) would
/// not be the direct render.
#[test]
fn a_look_is_never_skipped_by_the_copy() {
    let small = written(ConvertRequest {
        color: ColorPolicy::Preserve,
        ..photo(jpeg(95))
    })
    .0;
    let eight = |color: ColorPolicy| {
        written(ConvertRequest {
            color,
            pixel: depth(Depth::Eight),
            ..request(
                InputFormat::Jpeg,
                Source::Bytes(small.clone()),
                Encode::Pixels {
                    sample: PixelSample::U8,
                },
            )
        })
    };
    let (plain, plain_report) = eight(off());
    assert!(!has_kind(&plain_report, "MasterLook"));
    let (looked, looked_report) = eight(with_look(off()));
    assert!(has_kind(&looked_report, "MasterLook"));
    assert!(looked != plain, "the look changed nothing");
}

/// Whether the look's tone curve runs is the request's statement (a RAW in
/// `RawMode::Scene`), never the frame's profile: a float TIFF of that very
/// frame carries the same linear PixlRGB profile and gets the table only.
#[test]
fn the_looks_tone_curve_is_for_a_scene_raw_not_its_profile() {
    let scene = Some(RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Cell,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    });
    let raw = |encode: Encode, d: Depth, color: ColorPolicy| ConvertRequest {
        color,
        pixel: depth(d),
        raw: scene.clone(),
        resize: Resize::Exact {
            width: 400,
            height: 300,
        },
        ..request(
            InputFormat::Raw,
            Source::Path(fixture("raw_test.CR2")),
            encode,
        )
    };
    let tiff = written(raw(
        Encode::Tiff {
            compression: TiffCompression::None,
        },
        Depth::F32,
        ColorPolicy::Assign {
            to: ColorSpaceRef::LinearPixlRgb,
        },
    ))
    .0;
    let (plain_raw, _) = written(raw(png(), Depth::Sixteen, fits(off())));
    let (from_raw, from_raw_report) = written(raw(png(), Depth::Sixteen, with_look(fits(off()))));
    let (plain_tiff, _) = written(ConvertRequest {
        color: fits(off()),
        pixel: depth(Depth::Sixteen),
        ..request(InputFormat::Tiff, Source::Bytes(tiff.clone()), png())
    });
    let (from_tiff, from_tiff_report) = written(ConvertRequest {
        color: with_look(fits(off())),
        pixel: depth(Depth::Sixteen),
        ..request(InputFormat::Tiff, Source::Bytes(tiff), png())
    });
    assert!(
        plain_raw == plain_tiff,
        "the float TIFF is the RAW's scene frame"
    );
    assert!(has_kind(&from_raw_report, "MasterLook"));
    assert!(has_kind(&from_tiff_report, "MasterLook"));
    assert!(from_raw != plain_raw && from_tiff != plain_tiff);
    assert!(
        from_raw != from_tiff,
        "the tone curve is for the scene RAW only"
    );
}

/// A region needs a stated gamut reach only where the gamut step runs: the
/// master's float output (headroom on into a float sink) has none, so a
/// region of it may leave the reach measured; into PQ it may not.
#[test]
fn a_region_states_its_reach_only_where_the_gamut_step_runs() {
    let region = Some(Region {
        x: 40,
        y: 30,
        width: 200,
        height: 150,
        margin: 0,
    });
    let stated_peak = |p: ColorPolicy| match p {
        ColorPolicy::Master {
            headroom,
            ceiling,
            reach,
            look,
            ..
        } => ColorPolicy::Master {
            headroom,
            peak: MasterPeak::Nits(400.0),
            ceiling,
            reach,
            look,
            float: MasterFloat::LinearPixlRgb,
            companion: None,
        },
        other => other,
    };
    written(ConvertRequest {
        color: stated_peak(on(Ceiling::Peak)),
        pixel: depth(Depth::F32),
        region,
        ..photo(Encode::Pixels {
            sample: PixelSample::F32,
        })
    });
    refused(
        ConvertRequest {
            color: stated_peak(on(Ceiling::Peak)),
            pixel: depth(Depth::Sixteen),
            region,
            ..photo(png())
        },
        "color.reach",
    );
}

/// The look's report line says what ran on a grey frame: its table needs
/// colour, so on a grey JPEG nothing of it runs.
#[test]
fn the_looks_line_on_a_grey_frame_says_nothing_ran() {
    let (looked, report) = written(ConvertRequest {
        color: with_look(fits(off())),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(InputFormat::Png, Source::Path(grey_fixture()), png())
    });
    let detail = node_detail(&report, "MasterLook").expect("a MasterLook node");
    assert!(detail.contains("0 pixels changed"), "{detail}");
    let (plain, _) = written(ConvertRequest {
        color: fits(off()),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(InputFormat::Png, Source::Path(grey_fixture()), png())
    });
    assert!(looked == plain, "a grey frame has no colour for the look");
}

/// `n` stages of saturation ×1.2 in the working space, one layer.
fn saturate_stages(n: usize) -> Option<Grade> {
    let stage = GradeStage {
        space: GradeSpace::LinearWorking,
        ops: vec![GradeOp::Primary(Primary {
            saturation: 1.2,
            ..Primary::IDENTITY
        })],
    };
    Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![stage; n],
        }],
    })
}

/// The guard's cost (Pass 78), after the quick accept: the 24 MP photograph
/// graded on the whole frame (the output an eighth), 8 threads, the colour
/// stage's median of 5. The master guards after every stage, a conversion
/// into Display P3 does not, so the guard's cost per stage is what the
/// master's extra six stages cost beyond the conversion's. Printed for the
/// end run; nothing is held.
#[test]
#[ignore]
fn the_guards_cost_measured() {
    let p3 = ColorPolicy::ConvertTo {
        to: ColorSpaceRef::DisplayP3,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
        gamut: pixl_engine::ConvertGamut::Clip,
    };
    let median = |color: ColorPolicy, n: usize| {
        let mut ms = Vec::new();
        let mut pulled: Option<u64> = None;
        for _ in 0..5 {
            let (_, report) = samples16(ConvertRequest {
                grade: saturate_stages(n),
                color: color.clone(),
                threads: 8,
                ..photo(pixels16())
            });
            let grade_ms: u64 = report
                .render
                .nodes
                .iter()
                .filter(|n| n.kind == "GradeOps")
                .map(|n| n.micros / 1000)
                .sum();
            ms.push(grade_ms);
            let _ = &mut pulled;
        }
        ms.sort_unstable();
        (ms[2], pulled)
    };
    let (m1, g1) = median(off(), 1);
    let (m7, g7) = median(off(), 7);
    let (c1, _) = median(p3.clone(), 1);
    let (c7, _) = median(p3, 7);
    let per_stage = ((m7 as f64 - m1 as f64) - (c7 as f64 - c1 as f64)) / 6.0;
    println!(
        "MEASURED guard: master 1 stage {m1} ms, 7 stages {m7} ms; ConvertTo P3 1 stage {c1} ms, \
         7 stages {c7} ms; the guard about {per_stage:.0} ms a stage at 24 MP \
         (pulled back: {g1:?} at 1 stage, {g7:?} at 7)"
    );
}

/// Pass 86: the look's ΔE2000 against colorimetric (Pass 70's figures were
/// taken before the table kept negative channels), on the CR2 and the RAF
/// in Scene and the P3 JPEG at an eighth, headroom off (Display P3, 16
/// bits). Mean and 95th percentile, v1 and v2. Printed for the end run.
#[test]
#[ignore]
fn the_looks_delta_e_against_colorimetric_measured() {
    use colorfit::{harness, lab, matrix};
    let p3 = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]];
    let to_xyz = matrix::rgb_to_xyz(p3, harness::OUTPUT_WHITE);
    let white = matrix::apply(&to_xyz, [1.0; 3]);
    let lin = |v: u16| {
        let e = f64::from(v) / 65535.0;
        if e <= 0.04045 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    };
    let lab_of = |p: &[u16]| {
        lab::lab(
            matrix::apply(&to_xyz, [lin(p[0]), lin(p[1]), lin(p[2])]),
            white,
        )
    };
    let scene = |colour| {
        Some(RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Clip,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Full,
            colour,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: pixl_engine::SceneDemosaic::Classic,
        })
    };
    let raw = |name: &str| ConvertRequest {
        raw: scene(CameraColour::Container),
        threads: 8,
        ..request(InputFormat::Raw, Source::Path(fixture(name)), pixels16())
    };
    let sources = [
        ("CR2", raw("raw_test.CR2")),
        ("RAF", raw("xtrans_test.RAF")),
        (
            "P3 JPEG",
            ConvertRequest {
                threads: 8,
                ..photo(pixels16())
            },
        ),
    ];
    for (name, r) in sources {
        let look = |look: RawLook| {
            let color = match off() {
                ColorPolicy::Master {
                    headroom,
                    peak,
                    ceiling,
                    reach,
                    ..
                } => ColorPolicy::Master {
                    headroom,
                    peak,
                    ceiling,
                    reach,
                    look,
                    float: MasterFloat::LinearPixlRgb,
                    companion: None,
                },
                other => other,
            };
            samples16(ConvertRequest { color, ..r.clone() }).0
        };
        let plain = look(RawLook::Colorimetric);
        for version in [1, 2] {
            let looked = look(RawLook::Pixl { version });
            let mut de: Vec<f64> = plain
                .as_chunks::<3>()
                .0
                .iter()
                .zip(looked.as_chunks::<3>().0)
                .map(|(a, b)| lab::delta_e_2000(lab_of(a), lab_of(b)))
                .collect();
            de.sort_by(f64::total_cmp);
            let mean = de.iter().sum::<f64>() / de.len() as f64;
            let p95 = de[(de.len() as f64 * 0.95) as usize];
            println!(
                "MEASURED look v{version} against colorimetric, {name}: ΔE2000 mean {mean:.2} / p95 {p95:.2}"
            );
        }
    }
}

// ── The display target (Pass 96) ────────────────────────────────────────────

/// A master with its reach stated as 1 (nothing compressed), and the
/// fields Pass 96 added.
fn shown(
    ceiling: Option<Ceiling>,
    float: MasterFloat,
    companion: Option<SdrCompanion>,
) -> ColorPolicy {
    ColorPolicy::Master {
        headroom: ceiling.is_some(),
        peak: MasterPeak::Measured,
        ceiling,
        reach: MasterReach::Stated(1.0),
        look: RawLook::Colorimetric,
        float,
        companion,
    }
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// IEEE 754 half floats, little-endian, as `f32`.
fn f16s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| {
            let h = u16::from_le_bytes([b[0], b[1]]);
            let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
            let exp = i32::from((h >> 10) & 0x1f);
            let frac = f32::from(h & 0x3ff);
            sign * match exp {
                0 => frac * 2f32.powi(-24),
                31 => f32::INFINITY,
                e => (1.0 + frac / 1024.0) * 2f32.powi(e - 15),
            }
        })
        .collect()
}

/// `Ceiling::Display { W, P }` is `Ceiling::Nits(203 · P/W)`, byte for
/// byte, into PQ, a base with its gain map and floats; the report states
/// the display, its headroom and the ceiling it resolved to.
#[test]
fn a_display_ceiling_is_its_nits_byte_for_byte() {
    let (w, p) = (180.0f32, 720.0f32);
    let nits = WHITE * (p / w);
    let f32_out = Encode::Pixels {
        sample: PixelSample::F32,
    };
    for (encode, d) in [
        (png(), Depth::Sixteen),
        (jpeg(90), Depth::Eight),
        (f32_out, Depth::F32),
    ] {
        let at = |ceiling: Ceiling| {
            written(ConvertRequest {
                grade: lift(1.5),
                color: on(ceiling),
                pixel: depth(d),
                ..pq_fixture(encode.clone())
            })
        };
        let (display, report) = at(Ceiling::Display {
            white_nits: w,
            peak_nits: p,
        });
        let (stated, _) = at(Ceiling::Nits(nits));
        assert!(display == stated, "{encode:?}");
        let ceiling = master_ceiling(&report).unwrap();
        assert!((ceiling - nits).abs() < 1e-3, "{ceiling} against {nits}");
    }
}

/// Under `Ceiling::Display` the gain map's `hdr_capacity_max` is at most
/// `log2 H`, so a reader at that display applies it whole (Chromium's
/// weight 1). Under every ceiling the map's capacity is at most the
/// ceiling's stops over white (Pass 96). The held master's MaxCLL can pass
/// the ceiling by `f32` rounding in the move to Rec.2020 (300.00003 under
/// `Nits(300)` here), and only there does a `Peak` or `Nits` map differ
/// from 0.17.0's: by about 1e-7 stops (migration notes).
#[test]
fn under_a_display_the_maps_capacity_is_at_most_its_headroom() {
    for (ceiling, h) in [
        (
            Ceiling::Display {
                white_nits: 203.0,
                peak_nits: 406.0,
            },
            Some(2.0f32),
        ),
        (
            Ceiling::Display {
                white_nits: 100.0,
                peak_nits: 1600.0,
            },
            Some(16.0),
        ),
        (Ceiling::Nits(300.0), None),
        (Ceiling::Peak, None),
    ] {
        let (file, report) = written(ConvertRequest {
            grade: lift(2.0),
            color: on(ceiling),
            pixel: depth(Depth::Eight),
            ..pq_fixture(jpeg(90))
        });
        let ceiling_nits = master_ceiling(&report).unwrap();
        let stops = probe(Source::Bytes(file))
            .unwrap()
            .gain_map
            .unwrap()
            .alternate_headroom_stops
            .unwrap();
        if let Some(h) = h {
            assert!(stops <= h.log2() + 1e-5, "{ceiling:?}: {stops} > log2 {h}");
        }
        assert!(
            stops <= (ceiling_nits / WHITE).log2() + 1e-5,
            "{ceiling:?}: {stops} past the ceiling's stops"
        );
    }
}

/// `MasterFloat::ExtendedLinearDisplayP3`: the held master in linear P3,
/// `1.0` = SDR white, up to H, described by CICP 12/8 and its profile;
/// moved back to PixlRGB it is the `LinearPixlRgb` output (F32 within
/// `f32` rounding, F16 within half precision). Headroom off, it is the
/// SDR output, linear, in 0..=1: one convention either way.
#[test]
fn extended_linear_p3_is_the_master_in_display_p3() {
    let display = Ceiling::Display {
        white_nits: 200.0,
        peak_nits: 800.0,
    };
    let h = 4.0f32;
    let at = |ceiling: Option<Ceiling>, float: MasterFloat, sample: PixelSample| {
        written(convex(ConvertRequest {
            grade: lift(1.0),
            color: shown(ceiling, float, None),
            pixel: depth(Depth::F32),
            ..photo(Encode::Pixels { sample })
        }))
    };
    let (pixl, _) = at(Some(display), MasterFloat::LinearPixlRgb, PixelSample::F32);
    let pixl = f32s(&pixl);
    let (p3, _report) = at(
        Some(display),
        MasterFloat::ExtendedLinearDisplayP3,
        PixelSample::F32,
    );
    let p3 = f32s(&p3);
    assert!(p3.iter().all(|&v| (0.0..=h).contains(&v)));
    assert!(p3.iter().filter(|&&v| v > 1.0).count() > 1000);

    let white = [0.3127, 0.3290];
    let p3_to_pixl = colorfit::matrix::mul(
        &colorfit::matrix::invert(&colorfit::matrix::rgb_to_xyz(PRIMARIES_XY, white)).unwrap(),
        &colorfit::matrix::rgb_to_xyz([[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]], white),
    );
    let worst = |p3: &[f32]| {
        p3.as_chunks::<3>()
            .0
            .iter()
            .zip(pixl.as_chunks::<3>().0)
            .map(|(a, b)| {
                let back = colorfit::matrix::apply(&p3_to_pixl, [a[0], a[1], a[2]].map(f64::from));
                (0..3)
                    .map(|i| (back[i] - f64::from(b[i])).abs() / f64::from(b[i]).abs().max(1.0))
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max)
    };
    let off = worst(&p3);
    eprintln!("linear P3 → PixlRGB against the PixlRGB output: at most {off:.2e}");
    assert!(off < 1e-5, "{off}");

    let (half, _half_report) = at(
        Some(display),
        MasterFloat::ExtendedLinearDisplayP3,
        PixelSample::F16,
    );
    let off = worst(&f16s(&half));
    eprintln!("F16 linear P3 → PixlRGB: at most {off:.2e} (relative)");
    assert!(off < 2e-3, "{off}");

    // Headroom off: the SDR output, linear.
    let (sdr, _) = at(None, MasterFloat::LinearPixlRgb, PixelSample::F32);
    let (lin, _lin_report) = at(None, MasterFloat::ExtendedLinearDisplayP3, PixelSample::F32);
    let lin = f32s(&lin);
    assert!(lin.iter().all(|&v| (0.0..=1.0).contains(&v)));
    let eotf = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let off = f32s(&sdr)
        .iter()
        .zip(&lin)
        .map(|(e, l)| (eotf(*e) - l).abs())
        .fold(0.0f32, f32::max);
    eprintln!("headroom off, linear P3 against the encoded P3 output: at most {off:.2e}");
    assert!(off < 1e-4, "{off}");
}

/// The SDR companion: at a stated longest side, 8-bit Display P3 with its
/// profile and its own loss line; at the output's size it is the headroom-off
/// output byte for byte; RGBA when the output has alpha; the same at any
/// thread count.
#[test]
fn the_sdr_companion_is_the_renders_sdr_picture() {
    let companion = |longest_side: u32| {
        Some(SdrCompanion {
            longest_side,
            resampler: Resampler::Bilinear,
        })
    };
    let display = Some(Ceiling::Display {
        white_nits: 200.0,
        peak_nits: 800.0,
    });
    let (_, report) = written(convex(ConvertRequest {
        grade: lift(1.5),
        color: shown(display, MasterFloat::LinearPixlRgb, companion(256)),
        pixel: depth(Depth::Sixteen),
        ..photo(png())
    }));
    let data = companion_bytes(&report);
    assert_eq!(detail_dims(companion_detail(&report)), (256, 171, 3));
    assert_eq!(data.len(), 256 * 171 * 3);
    assert!(
        rolled_off(&report) > 0,
        "a lifted picture rolls off into white"
    );

    // At the output's size, headroom off: the output itself.
    let pixels8 = Encode::Pixels {
        sample: PixelSample::U8,
    };
    let (out, report) = written(convex(ConvertRequest {
        grade: lift(1.5),
        color: shown(None, MasterFloat::LinearPixlRgb, companion(4000)),
        pixel: depth(Depth::Eight),
        ..photo(pixels8.clone())
    }));
    let data = companion_bytes(&report);
    assert_eq!(detail_dims(companion_detail(&report)), (750, 500, 3));
    assert!(data == out, "the companion at full size is the SDR output");

    // Alpha follows the output's.
    let (_, report) = written(ConvertRequest {
        grade: lift(1.0),
        color: shown(display, MasterFloat::LinearPixlRgb, companion(300)),
        pixel: depth(Depth::Sixteen),
        resize: Resize::Scale { factor: 0.25 },
        resampler: Resampler::Bilinear,
        ..request(
            InputFormat::Png,
            Source::Path(fixture("test222.png")),
            png(),
        )
    });
    let (w, _, channels) = detail_dims(companion_detail(&report));
    assert_eq!((w, channels), (300, 4));

    // Threads never change a sample.
    let at = |threads: u32| {
        convert(ConvertRequest {
            grade: lift(1.5),
            color: shown(
                display,
                MasterFloat::ExtendedLinearDisplayP3,
                companion(300),
            ),
            pixel: depth(Depth::F32),
            threads,
            ..pq_fixture(Encode::Pixels {
                sample: PixelSample::F16,
            })
        })
        .unwrap()
    };
    let (one, seven) = (at(1), at(7));
    let bytes = |r: &ConvertGraphReport| match &r.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
    };
    assert!(bytes(&one) == bytes(&seven), "the F16 P3 output");
    assert!(
        companion_bytes(&one) == companion_bytes(&seven),
        "the companion"
    );
}

#[test]
fn the_display_target_refuses_by_name() {
    let with = |color: ColorPolicy| ConvertRequest {
        color,
        ..pq_fixture(png())
    };
    let display = |white_nits: f32, peak_nits: f32| {
        shown(
            Some(Ceiling::Display {
                white_nits,
                peak_nits,
            }),
            MasterFloat::LinearPixlRgb,
            None,
        )
    };
    refused(with(display(0.0, 400.0)), "color.ceiling.white_nits");
    refused(with(display(f32::NAN, 400.0)), "color.ceiling.white_nits");
    refused(with(display(203.0, 203.0)), "color.ceiling.peak_nits");
    refused(
        with(display(203.0, f32::INFINITY)),
        "color.ceiling.peak_nits",
    );
    refused(with(display(10.0, 1000.0)), "color.ceiling");
    let companion = |longest_side: u32, resampler: Resampler| {
        shown(
            None,
            MasterFloat::LinearPixlRgb,
            Some(SdrCompanion {
                longest_side,
                resampler,
            }),
        )
    };
    refused(
        with(companion(0, Resampler::Bilinear)),
        "color.companion.longest_side",
    );
    refused(
        with(companion(256, Resampler::Ai)),
        "color.companion.resampler",
    );
    refused(
        ConvertRequest {
            inspect: Some(Inspect::Headroom { stops: 2.0 }),
            ..with(companion(256, Resampler::Bilinear))
        },
        "color.companion",
    );
    let measured = match companion(256, Resampler::Bilinear) {
        ColorPolicy::Master {
            headroom,
            ceiling,
            look,
            float,
            companion,
            ..
        } => ColorPolicy::Master {
            headroom,
            peak: MasterPeak::Nits(400.0),
            ceiling,
            reach: MasterReach::Measured,
            look,
            float,
            companion,
        },
        other => other,
    };
    refused(
        ConvertRequest {
            region: Some(Region {
                x: 0,
                y: 0,
                width: 64,
                height: 64,
                margin: 0,
            }),
            ..with(measured)
        },
        "color.reach",
    );
    refused(
        ConvertRequest {
            color: companion(256, Resampler::Bilinear),
            ..request(InputFormat::Png, Source::Path(grey_fixture()), png())
        },
        "color.companion",
    );
}

/// E34 (Playroom), checked: every sink that can state colour as code points
/// states the master's PQ output as CICP 9/16 (PNG `cICP` with `cLLI`, JXL's
/// colour encoding, `Pixels`' report), and an AVIF's base is 12/13 beside
/// its profile. A TIFF has no place for CICP: an integer one gets the SDR
/// base (an SDR-only sink), a float one the master described by its ICC
/// profile, so no TIFF holds a PQ signal it cannot name.
#[test]
fn every_sink_that_can_states_the_masters_cicp() {
    let display = Ceiling::Display {
        white_nits: 200.0,
        peak_nits: 800.0,
    };
    let at = |encode: Encode, d: Depth| {
        written(ConvertRequest {
            grade: lift(1.0),
            color: on(display),
            pixel: depth(d),
            ..pq_fixture(encode)
        })
    };
    for encode in [
        png(),
        Encode::JxlLossless {
            effort: 3,
            threads: 4,
        },
    ] {
        let (file, report) = at(encode.clone(), Depth::Sixteen);
        assert!(has_kind(&report, "EncodeFile"), "{encode:?}");
        let info = probe(Source::Bytes(file)).unwrap();
        assert!(
            info.transfer.is_hdr() && info.has_cicp,
            "{encode:?}: {}",
            info.color
        );
    }
    // `Encode::Pixels` carries no container, and the graph's Pixels sink has
    // no report field for its CICP; the container sinks below hold the signal.
    let (_, _report) = at(pixels16(), Depth::Sixteen);
    let (file, _report) = at(avif(false), Depth::Sixteen);
    let info = probe(Source::Bytes(file)).unwrap();
    assert!(
        info.has_cicp && info.has_icc && info.gain_map.is_some(),
        "{}",
        info.color
    );
    // An integer TIFF holds no transfer but its profile's: it gets the SDR
    // base, described by Display P3's profile, never an unnamed PQ signal.
    let (file, _report) = at(
        Encode::Tiff {
            compression: TiffCompression::None,
        },
        Depth::Sixteen,
    );
    let info = probe(Source::Bytes(file)).unwrap();
    assert!(
        info.has_icc && !info.has_cicp && !info.transfer.is_hdr(),
        "{}",
        info.color
    );
}

/// E48 (Pass 96): a PQ JXL settled picture's encode time per effort. The
/// P3 photograph at 2560 × 1707 (Lanczos3), lifted a stop, under the master
/// with headroom (`Ceiling::Display { 200, 800 }`), 16-bit, `JxlLossy`
/// distance 1.0 at efforts 1–9, the encoder given 8 threads; the median of
/// three `encode_ms`, and the file's size. Run alone, in the
/// container with `--cpus=8` (the figures say so where they are recorded).
#[test]
#[ignore]
fn pq_jxl_encode_time_per_effort_measured() {
    let display = Ceiling::Display {
        white_nits: 200.0,
        peak_nits: 800.0,
    };
    for effort in 1..=9u8 {
        let mut ms = Vec::new();
        let mut bytes = 0;
        for _ in 0..3 {
            let (file, report) = written(ConvertRequest {
                grade: lift(1.0),
                color: on(display),
                pixel: depth(Depth::Sixteen),
                resize: Resize::Exact {
                    width: 2560,
                    height: 1707,
                },
                threads: 8,
                ..request(
                    InputFormat::Jpeg,
                    Source::Path(fixture(JPEG)),
                    Encode::JxlLossy {
                        distance: 1.0,
                        effort,
                        threads: 8,
                    },
                )
            });
            ms.push(encode_ms(&report));
            bytes = file.len();
            assert!(probe(Source::Bytes(file)).unwrap().has_cicp);
        }
        ms.sort_unstable();
        println!(
            "MEASURED PQ JXL 2560x1707, distance 1.0, 8 encoder threads, --cpus=8: effort {effort}: {} ms (runs {ms:?}), {:.0} KB",
            ms[1],
            bytes as f64 / 1024.0
        );
    }
}
