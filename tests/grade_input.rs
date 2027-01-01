//! `Inspect::GradeInput` (Pass 116b): the grade's input as F32 or F16
//! samples, the frame a host uploads as a `GpuFrame`. Held on a handful of
//! fixtures to the same request's F32 render into linear PixlRGB with no
//! grade: the working space is linear PixlRGB, so that egress moves no
//! sample past float rounding, and the two must agree (alpha bit for bit).

use pixl_engine::graph::Value;
use pixl_engine::*;
use std::path::PathBuf;
use std::sync::OnceLock;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    if name == "sfsfs.png" {
        static TAGGED: OnceLock<String> = OnceLock::new();
        return TAGGED
            .get_or_init(|| {
                let mut bytes = std::fs::read(&path).unwrap();
                let tail = bytes.split_off(8 + 25);
                bytes.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
                bytes.extend_from_slice(&tail);
                let dir = std::env::temp_dir().join("pixl-engine-tests");
                std::fs::create_dir_all(&dir).unwrap();
                let out = dir.join(format!(
                    "grade_input_sfsfs_srgb_{}.png",
                    env!("CARGO_CRATE_NAME")
                ));
                std::fs::write(&out, bytes).unwrap();
                out.to_string_lossy().into_owned()
            })
            .clone();
    }
    path.to_string_lossy().into_owned()
}

fn request(name: &str, input: InputFormat, sample: PixelSample) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(fixture(name)),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        encode: Encode::Pixels { sample },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::LinearPixlRgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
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
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn written(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

/// `(width, height, channels)` from the sink's report line.
fn sink_shape(report: &ConvertGraphReport) -> (u32, u32, u8) {
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output");
    let mut it = detail
        .split_whitespace()
        .nth(1)
        .expect("W×H×C")
        .split('×')
        .map(|s| s.parse::<u32>().unwrap());
    (
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap() as u8,
    )
}

#[test]
fn the_grade_input_is_the_working_buffer() {
    for (name, input) in [
        ("png_test.png", InputFormat::Png),
        ("sfsfs.png", InputFormat::Png),
        ("noisy_dark.png", InputFormat::Png),
        ("test222.png", InputFormat::Png),
        ("heic_test.heic", InputFormat::Heif),
    ] {
        let reference = convert(request(name, input, PixelSample::F32)).expect("the linear render");
        let mut asked = request(name, input, PixelSample::F32);
        asked.inspect = Some(Inspect::GradeInput);
        let frame = convert(asked).expect("the grade's input");

        let r = sink_shape(&reference);
        let f = sink_shape(&frame);
        assert_eq!((f.0, f.1, f.2), (r.0, r.1, r.2), "{name}");
        assert!(
            frame
                .render
                .outputs
                .iter()
                .any(|(n, v)| n == "inspect" && matches!(v, Value::Image(_))),
            "{name}: the render exposes the grade's input"
        );

        let (rv, fv) = (floats(&written(&reference)), floats(&written(&frame)));
        let ch = f.2 as usize;
        let mut worst = 0f32;
        for (i, (a, b)) in fv.iter().zip(&rv).enumerate() {
            if ch == 4 && i % 4 == 3 {
                assert_eq!(a.to_bits(), b.to_bits(), "{name}: alpha at sample {i}");
            } else {
                worst = worst.max((a - b).abs() / b.abs().max(1.0));
            }
        }
        println!("{name}: {}x{}x{ch}, worst {worst:e}", f.0, f.1);
        assert!(worst <= 1e-6, "{name}: {worst:e} from the linear render");
    }
}

#[test]
fn the_grade_input_in_half_floats_is_the_f32_rounded_once() {
    let mut full = request("png_test.png", InputFormat::Png, PixelSample::F32);
    full.inspect = Some(Inspect::GradeInput);
    let mut halves = full.clone();
    halves.encode = Encode::Pixels {
        sample: PixelSample::F16,
    };
    let full_report = convert(full).unwrap();
    let full = floats(&written(&full_report));
    let halves = written(&convert(halves).unwrap());
    let halves: Vec<f32> = halves
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect();
    assert_eq!(full.len(), halves.len());
    for (a, b) in full.iter().zip(&halves) {
        assert_eq!(half::f16::from_f32(*a).to_f32().to_bits(), b.to_bits());
    }
}

// ── 0.21.0: `pixel.channels` honoured (E61) ──────────────────────────────────

fn frame_of(mut req: ConvertRequest, channels: Option<u8>) -> ConvertGraphReport {
    req.inspect = Some(Inspect::GradeInput);
    req.pixel.channels = channels;
    convert(req).expect("the grade's input")
}

/// The colour samples of an F32 frame with `ch` channels (alpha dropped).
fn colour(report: &ConvertGraphReport) -> (Vec<f32>, Vec<f32>) {
    let ch = sink_shape(report).2 as usize;
    let v = floats(&written(report));
    let mut c = Vec::new();
    let mut a = Vec::new();
    for px in v.chunks_exact(ch) {
        c.extend_from_slice(&px[..3]);
        if ch == 4 {
            a.push(px[3]);
        }
    }
    (c, a)
}

/// `Some(4)` lays an opaque alpha (exactly 1.0) on an RGB source and
/// `Some(3)` drops an RGBA source's, each leaving the colour bit for bit
/// what `None` gives.
#[test]
fn grade_input_adds_or_drops_the_alpha_as_asked() {
    let rgb = request("noisy_dark.png", InputFormat::Png, PixelSample::F32);
    let kept = frame_of(rgb.clone(), None);
    assert_eq!(sink_shape(&kept).2, 3);
    let with_alpha = frame_of(rgb, Some(4));
    assert_eq!(sink_shape(&with_alpha).2, 4);
    let (c0, _) = colour(&kept);
    let (c4, a4) = colour(&with_alpha);
    assert!(a4.iter().all(|a| a.to_bits() == 1f32.to_bits()), "opaque");
    assert!(c0.iter().zip(&c4).all(|(a, b)| a.to_bits() == b.to_bits()));

    let rgba = request("test222.png", InputFormat::Png, PixelSample::F32);
    let kept = frame_of(rgba.clone(), None);
    assert_eq!(sink_shape(&kept).2, 4);
    let dropped = frame_of(rgba, Some(3));
    assert_eq!(sink_shape(&dropped).2, 3);
    let (c4, _) = colour(&kept);
    let (c3, _) = colour(&dropped);
    assert!(c4.iter().zip(&c3).all(|(a, b)| a.to_bits() == b.to_bits()));
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut c = Vec::with_capacity(12 + data.len());
    c.extend_from_slice(&(data.len() as u32).to_be_bytes());
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    c.extend_from_slice(&crc.sum().to_be_bytes());
    c
}

/// An 8-bit grey PNG tagged sRGB (cICP 1/13/0/1).
fn grey_png(w: u32, h: u32, data: &[u8]) -> Vec<u8> {
    let mut info = png::Info::default();
    info.width = w;
    info.height = h;
    info.color_type = png::ColorType::Grayscale;
    info.bit_depth = png::BitDepth::Eight;
    let mut out = Vec::new();
    let encoder = png::Encoder::with_info(&mut out, info).unwrap();
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(data).unwrap();
    writer.finish().unwrap();
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

/// A grey source keeps its one channel with `None`, and `Some(3)` expands
/// it into three equal ones: the frame is the linear render of the same grey
/// expanded, and each sample is its code through IEC 61966-2-1's curve.
#[test]
fn grade_input_expands_a_grey_source() {
    let (w, h) = (40u32, 24u32);
    let data: Vec<u8> = (0..w * h).map(|i| (i * 7 % 256) as u8).collect();
    let bytes = grey_png(w, h, &data);
    let path = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&path).unwrap();
    let path = path.join("grade_input_grey.png");
    std::fs::write(&path, bytes).unwrap();
    let grey = ConvertRequest {
        source: Source::Path(path.to_string_lossy().into_owned()),
        ..request("png_test.png", InputFormat::Png, PixelSample::F32)
    };

    let none = convert(ConvertRequest {
        inspect: Some(Inspect::GradeInput),
        ..grey.clone()
    })
    .expect("a grey frame with channels None keeps its channel");
    assert_eq!(sink_shape(&none).2, 1);
    let linear: Vec<f32> = data
        .iter()
        .map(|&code| {
            let v = f64::from(code) / 255.0;
            if v <= 0.04045 {
                (v / 12.92) as f32
            } else {
                ((v + 0.055) / 1.055).powf(2.4) as f32
            }
        })
        .collect();
    let kept = floats(&written(&none));
    assert_eq!(kept.len(), linear.len());
    for (i, (got, want)) in kept.iter().zip(&linear).enumerate() {
        assert!((got - want).abs() < 3e-5, "pixel {i}: {got} for {want}");
    }
    let reference_none = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        ..grey.clone()
    })
    .expect("the linear render, grey");
    assert_eq!(written(&none), written(&reference_none));
    let frame = frame_of(grey.clone(), Some(3));
    let reference = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: Some(3),
        },
        ..grey
    })
    .expect("the linear render, expanded");
    assert_eq!(sink_shape(&frame).2, 3);
    let (f, _) = colour(&frame);
    let (r, _) = colour(&reference);
    assert_eq!(f.len(), (w * h * 3) as usize);
    let worst = f
        .iter()
        .zip(&r)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0f32, f32::max);
    assert!(worst <= 1e-6, "{worst:e} from the linear render");
    for (i, (got, want)) in f.as_chunks::<3>().0.iter().zip(&linear).enumerate() {
        assert!(
            got.iter().all(|g| (g - want).abs() < 3e-5),
            "pixel {i}: {got:?} for {want}"
        );
    }
}
