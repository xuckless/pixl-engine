//! The placed and tonal effects — vignette, grain, colour grading and the
//! channel mixer — against a real photograph in `tests/images/`, and every
//! new operation end to end through `convert` in both kinds of stage.
//!
//! Most assertions call the executors directly on `f32` crops of the decoded
//! fixture, so what is measured is the operation. The `convert` runs write a
//! crop of the photograph as a PNG into the scratch directory; `tests/images/`
//! holds source images only. A missing fixture fails the test — it never
//! silently skips.

use pixl_engine::graph::lower::convert::ConvertGraphReport;
use pixl_engine::graph::nodes::grade_ops::GradeOps;
use pixl_engine::graph::nodes::pipeline::encode_file::{
    EncodeFile, OutputSignal, SdrSignal, SdrSpace,
};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::render::{Placement, RenderRequest, RenderSpan, Resources, render};
use pixl_engine::graph::{Graph, Input, Node, NodeKind, Output, Uid, Value};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000, bare trees under a bright sky, behind a meadow
const BT709: [f32; 3] = [0.2126, 0.7152, 0.0722];

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the effects tests run against real images, not synthetic ones",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

fn decode_png_bytes(bytes: &[u8]) -> Image {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().unwrap();
    let size = reader.output_buffer_size().unwrap();
    let mut buf = vec![0u8; size];
    let frame = reader.next_frame(&mut buf).unwrap();
    buf.truncate(frame.buffer_size());
    let channels = frame.color_type.samples() as u8;
    let depth = match frame.bit_depth {
        png::BitDepth::Sixteen => Depth::Sixteen,
        _ => Depth::Eight,
    };
    if depth == Depth::Sixteen {
        for pair in buf.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    Image {
        width: frame.width,
        height: frame.height,
        channels,
        depth,
        data: buf,
        meta: Meta::default(),
    }
}

fn decode_jpeg_bytes(bytes: &[u8]) -> Image {
    let decoded = turbojpeg::decompress(bytes, turbojpeg::PixelFormat::RGB)
        .unwrap_or_else(|e| panic!("cannot decode jpeg: {e}"));
    let row = decoded.width * 3;
    let mut data = Vec::with_capacity(row * decoded.height);
    for y in 0..decoded.height {
        let start = y * decoded.pitch;
        data.extend_from_slice(&decoded.pixels[start..start + row]);
    }
    Image {
        width: decoded.width as u32,
        height: decoded.height as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    }
}

fn decode_file(path: &str, input: InputFormat) -> Image {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    match input {
        InputFormat::Png => decode_png_bytes(&bytes),
        InputFormat::Jpeg => decode_jpeg_bytes(&bytes),
        other => panic!("test helper cannot decode {other:?}"),
    }
}

fn has_kind(report: &ConvertGraphReport, kind: &str) -> bool {
    report.render.nodes.iter().any(|n| n.kind == kind)
}

fn sink_detail(report: &ConvertGraphReport) -> &str {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .unwrap_or_else(|| panic!("no EncodeFile detail"))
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

fn encode_png(img: &Image) -> Vec<u8> {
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
    let encoder = png::Encoder::with_info(&mut out, info).unwrap();
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&img.data).unwrap();
    writer.finish().unwrap();
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

fn empty_resources() -> Resources {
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

/// Run one grade stage over caller-supplied encoded f32 samples, returning the
/// encoded f32 samples (the old executor tests' shape).
fn render_encoded_f32(
    src: &[f32],
    w: u32,
    h: u32,
    ch: u8,
    space: GradeSpace,
    ops: Vec<GradeOp>,
    threads: u32,
) -> Vec<f32> {
    let (src_uid, grade_uid, sink_uid) = (Uid(1), Uid(2), Uid(3));
    let graph = Graph {
        nodes: vec![
            Node {
                uid: src_uid,
                name: "pixels".into(),
                kind: NodeKind::PixelSource(PixelSource {
                    key: "pixels".into(),
                    colour: PixelColour::Space {
                        space: ColorSpaceRef::Srgb,
                    },
                    range: SignalRange::Full,
                    alpha: PixelAlpha::None,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: grade_uid,
                name: "grade".into(),
                kind: NodeKind::GradeOps(GradeOps { space, ops }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: src_uid,
                }],
            },
            Node {
                uid: sink_uid,
                name: "sink".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Pixels {
                        sample: PixelSample::F32,
                    },
                    signal: OutputSignal::Sdr(SdrSignal {
                        space: SdrSpace::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    }),
                    depth: Depth::F32,
                    dither: Dither::None,
                    alpha: false,
                    metadata: MetadataPolicy::strip_all(),
                    reset_exif_orientation: false,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: grade_uid,
                }],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: sink_uid,
        }],
    };
    let mut res = empty_resources();
    res.pixels.insert(
        "pixels".into(),
        Arc::new(CallerPixels {
            width: w,
            height: h,
            channels: ch,
            samples: PixelSamples::F32(src.to_vec()),
        }),
    );
    let report = render(RenderRequest {
        graph,
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: res,
    })
    .unwrap();
    let bytes = match report.outputs.into_iter().next().unwrap().1 {
        Value::Encoded(b) => b.as_ref().clone(),
        _ => panic!("not encoded"),
    };
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn srgb_space() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColorSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn grey_space() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColorSpaceRef::GenericGray22,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn photo() -> &'static Image {
    static PHOTO: OnceLock<Image> = OnceLock::new();
    PHOTO.get_or_init(|| {
        let img = decode_file(&fixture(JPEG), InputFormat::Jpeg);
        assert_eq!((img.channels, img.depth), (3, Depth::Eight));
        img
    })
}

/// A `w × h` crop at `(x0, y0)`, as 8-bit samples.
fn crop_u8(x0: u32, y0: u32, w: u32, h: u32) -> Vec<u8> {
    let img = photo();
    assert!(x0 + w <= img.width && y0 + h <= img.height);
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in y0..y0 + h {
        let start = ((y * img.width + x0) * 3) as usize;
        out.extend_from_slice(&img.data[start..start + (w * 3) as usize]);
    }
    out
}

fn crop(x0: u32, y0: u32, w: u32, h: u32) -> Vec<f32> {
    crop_u8(x0, y0, w, h)
        .iter()
        .map(|&v| v as f32 / 255.0)
        .collect()
}

/// Trees against an overcast sky: every tone from the
/// shadows in the foliage (a few thousand pixels below 0.14) to the sky
/// (above 0.87).
fn scene() -> Vec<f32> {
    crop(1200, 400, 1024, 768)
}

/// The same scene written as an 8-bit PNG with no colour description (so
/// assumed sRGB), for the `convert` runs.
fn scene_png() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let img = Image {
            width: 1200,
            height: 800,
            channels: 3,
            depth: Depth::Eight,
            data: crop_u8(3600, 500, 1200, 800),
            meta: Meta::default(),
        };
        let path = scratch("effects_scene.png");
        std::fs::write(&path, encode_png(&img)).expect("write the scene crop");
        path
    })
}

fn grey_scene_png() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let rgb = crop_u8(3600, 500, 1200, 800);
        let data: Vec<u8> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32).round() as u8
            })
            .collect();
        let img = Image {
            width: 1200,
            height: 800,
            channels: 1,
            depth: Depth::Eight,
            data,
            meta: Meta::default(),
        };
        let path = scratch("effects_grey_scene.png");
        std::fs::write(&path, encode_png(&img)).expect("write grey scene");
        path
    })
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn request(source: &str, sink: &str) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Path(sink.to_string()),
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
        metadata: MetadataPolicy::preserve_all(),
        color: ColorPolicy::Preserve,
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

fn srgb_stage(ops: Vec<GradeOp>) -> GradeStage {
    GradeStage {
        space: GradeSpace::Encoded {
            space: ColorSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        },
        ops,
    }
}

fn linear_stage(ops: Vec<GradeOp>) -> GradeStage {
    GradeStage {
        space: GradeSpace::LinearWorking,
        ops,
    }
}

fn graded(stages: Vec<GradeStage>) -> Option<Grade> {
    Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages,
        }],
    })
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn luma(px: &[f32]) -> f32 {
    BT709[0] * px[0] + BT709[1] * px[1] + BT709[2] * px[2]
}

fn vignette_op() -> Vignette {
    Vignette {
        amount: -1.0,
        midpoint: 0.5,
        roundness: 0.0,
        feather: 0.4,
        style: VignetteStyle::Exposure { highlights: 0.0 },
        centre: Point { x: 0.5, y: 0.5 },
        half_size: Point { x: 0.5, y: 0.5 },
        rotation_degrees: 0.0,
    }
}

fn grain_op(seed: u64) -> Grain {
    Grain {
        amount: 0.5,
        size: 0.004,
        roughness: 0.3,
        seed,
        response: GrainResponse::Midtones,
        chroma: ChromaGrain::NONE,
    }
}

fn quiet() -> ColorGrade {
    ColorGrade {
        shadows: Wheel::IDENTITY,
        midtones: Wheel::IDENTITY,
        highlights: Wheel::IDENTITY,
        global: Wheel::IDENTITY,
        blending: 0.5,
        balance: 0.0,
        smoothing: None,
    }
}

fn tint(hue: f32) -> Wheel {
    Wheel {
        hue,
        saturation: 1.0,
        luminance: 0.0,
    }
}

// ── Vignette ─────────────────────────────────────────────────────────────────

fn patch_mean(buf: &[f32], w: usize, x0: usize, y0: usize, size: usize) -> f64 {
    let mut s = 0f64;
    for y in y0..y0 + size {
        for x in x0..x0 + size {
            s += luma(&buf[(y * w + x) * 3..][..3]) as f64;
        }
    }
    s / (size * size) as f64
}

#[test]
fn a_vignette_darkens_the_corners_of_the_photograph_and_leaves_its_centre_alone() {
    let src = scene();
    let (w, h) = (1024usize, 768usize);
    let base = render_encoded_f32(
        &src,
        w as u32,
        h as u32,
        3,
        srgb_space(),
        vec![GradeOp::Primary(Primary::IDENTITY)],
        4,
    );
    let out = render_encoded_f32(
        &src,
        w as u32,
        h as u32,
        3,
        srgb_space(),
        vec![GradeOp::Vignette(vignette_op())],
        4,
    );
    for (x0, y0) in [(0, 0), (w - 32, 0), (0, h - 32), (w - 32, h - 32)] {
        let ratio = patch_mean(&out, w, x0, y0, 32) / patch_mean(&base, w, x0, y0, 32);
        assert!(ratio < 0.4, "corner {x0},{y0} kept {ratio:.3} of its light");
    }
    // Inside the midpoint nothing is touched, bit for bit.
    let centre = |buf: &[f32]| {
        let mut v = Vec::new();
        for y in h / 2 - 50..h / 2 + 50 {
            v.extend_from_slice(&buf[(y * w + w / 2 - 50) * 3..(y * w + w / 2 + 50) * 3]);
        }
        bits(&v)
    };
    assert_eq!(centre(&out), centre(&base));
    // A positive amount lightens the same corners.
    let light = render_encoded_f32(
        &src,
        w as u32,
        h as u32,
        3,
        srgb_space(),
        vec![GradeOp::Vignette(Vignette {
            amount: 0.5,
            ..vignette_op()
        })],
        4,
    );
    assert!(patch_mean(&light, w, 0, 0, 32) > 1.5 * patch_mean(&base, w, 0, 0, 32));
}

#[test]
fn highlight_priority_spares_the_bright_sky_more_than_the_dark_trees() {
    // The top of the frame: bright overcast sky beside dark foliage.
    let (w, h) = (1024usize, 512usize);
    let src = crop(700, 300, w as u32, h as u32);
    let base = render_encoded_f32(
        &src,
        w as u32,
        h as u32,
        3,
        srgb_space(),
        vec![GradeOp::Primary(Primary::IDENTITY)],
        4,
    );
    let run = |highlights: f32| {
        render_encoded_f32(
            &src,
            w as u32,
            h as u32,
            3,
            srgb_space(),
            vec![GradeOp::Vignette(Vignette {
                style: VignetteStyle::Exposure { highlights },
                midpoint: 0.0,
                feather: 0.0,
                ..vignette_op()
            })],
            4,
        )
    };
    let (plain, spared) = (run(0.0), run(1.0));
    // With midpoint 0 and feather 0 every pixel gets the full −2 stops unless
    // it is spared; a pixel's spared fraction is read off its multiplier.
    let (mut bright, mut dark) = ((0f64, 0usize), (0f64, 0usize));
    for ((p, s), q) in plain
        .as_chunks::<3>()
        .0
        .iter()
        .zip(spared.as_chunks::<3>().0)
        .zip(base.as_chunks::<3>().0)
    {
        let l = luma(q);
        if q[1] < 0.02 {
            continue;
        }
        assert!((p[1] / q[1] - 0.25).abs() < 1e-5);
        let kept = (s[1] / q[1]) as f64;
        if l > 0.9 {
            bright = (bright.0 + kept, bright.1 + 1);
        } else if l < 0.5 {
            // Below the protection's smoothstep: not spared at all.
            dark = (dark.0 + kept, dark.1 + 1);
        }
    }
    assert!(
        bright.1 > 1000 && dark.1 > 1000,
        "the crop has sky and trees"
    );
    let (bright, dark) = (bright.0 / bright.1 as f64, dark.0 / dark.1 as f64);
    assert!(bright > 0.8, "the sky kept {bright:.3} of its light");
    assert!((dark - 0.25).abs() < 1e-4, "the trees kept {dark:.3}");
}

/// The multiplier a vignette applies at frame pixel `(x, y)` of a flat grey
/// frame.
fn multiplier(v: &Vignette, w: u32, h: u32, x: usize, y: usize) -> f32 {
    let flat = vec![0.5f32; (w * h * 3) as usize];
    let base = render_encoded_f32(
        &flat,
        w,
        h,
        3,
        srgb_space(),
        vec![GradeOp::Primary(Primary::IDENTITY)],
        2,
    );
    let out = render_encoded_f32(&flat, w, h, 3, srgb_space(), vec![GradeOp::Vignette(*v)], 2);
    out[(y * w as usize + x) * 3] / base[(y * w as usize + x) * 3]
}

#[test]
fn a_vignette_follows_a_moved_centre_and_a_turned_rectangle() {
    let (w, h) = (600u32, 400u32);
    // Centred on the left third: the left third is untouched, the right edge
    // is dark.
    let moved = Vignette {
        centre: Point { x: 0.3, y: 0.5 },
        half_size: Point { x: 0.3, y: 0.5 },
        ..vignette_op()
    };
    assert_eq!(multiplier(&moved, w, h, 180, 200), 1.0);
    assert!(multiplier(&moved, w, h, 599, 200) < 0.3);

    // A long, thin rectangle turned 30° clockwise: a point on its long axis,
    // well inside the midpoint, is untouched; the same distance along the
    // axis mirrored about the horizontal, and the same point with the
    // rectangle unturned, are outside it and darkened.
    let thin = Vignette {
        centre: Point { x: 0.5, y: 0.5 },
        half_size: Point { x: 0.4, y: 0.08 },
        roundness: -1.0,
        rotation_degrees: 30.0,
        ..vignette_op()
    };
    let (sin, cos) = 30f32.to_radians().sin_cos();
    let (d, cx, cy) = (100.0f32, 300.0f32, 200.0f32);
    // Clockwise on screen with y down: the long axis points to (cos, sin).
    let (ax, ay) = ((cx + d * cos) as usize, (cy + d * sin) as usize);
    let (bx, by) = ((cx + d * cos) as usize, (cy - d * sin) as usize);
    assert_eq!(multiplier(&thin, w, h, ax, ay), 1.0);
    assert!(multiplier(&thin, w, h, bx, by) < 0.3);
    let unturned = Vignette {
        rotation_degrees: 0.0,
        ..thin
    };
    assert!(multiplier(&unturned, w, h, ax, ay) < 0.3);
}

// ── Grain ────────────────────────────────────────────────────────────────────

#[test]
fn grain_is_reproducible_for_a_seed_and_different_for_another() {
    let src = scene();
    let (w, h) = (1024usize, 768usize);
    let base = render_encoded_f32(
        &src,
        w as u32,
        h as u32,
        3,
        srgb_space(),
        vec![GradeOp::Primary(Primary::IDENTITY)],
        4,
    );
    let run = |seed: u64| {
        render_encoded_f32(
            &src,
            w as u32,
            h as u32,
            3,
            srgb_space(),
            vec![GradeOp::Grain(grain_op(seed))],
            4,
        )
    };
    let a = run(11);
    let b = run(11);
    let c = run(12);
    assert_eq!(bits(&a), bits(&b), "the same seed must give the same grain");
    let differ = a
        .as_chunks::<3>()
        .0
        .iter()
        .zip(c.as_chunks::<3>().0)
        .filter(|(p, q)| p[1] != q[1])
        .count();
    assert!(
        differ as f64 > 0.9 * (a.len() / 3) as f64,
        "another seed changed only {differ} pixels"
    );
    // No colour: every channel moves by the same amount.
    for (p, q) in a.as_chunks::<3>().0.iter().zip(base.as_chunks::<3>().0) {
        let d = p[0] - q[0];
        assert!((p[1] - q[1] - d).abs() < 1e-6 && (p[2] - q[2] - d).abs() < 1e-6);
    }
    // Zero-mean: the picture's brightness stays where it was.
    let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
    assert!(
        (mean(&a) - mean(&base)).abs() < 1e-3,
        "{} → {}",
        mean(&base),
        mean(&a)
    );
}

#[test]
fn grain_on_mid_grey_has_the_stated_strength() {
    let (w, h) = (800u32, 600u32);
    let flat = vec![0.5f32; (w * h * 3) as usize];
    let g = Grain {
        amount: 1.0,
        size: 0.005,
        roughness: 0.0,
        seed: 1,
        response: GrainResponse::Midtones,
        chroma: ChromaGrain::NONE,
    };
    let out = render_encoded_f32(&flat, w, h, 3, srgb_space(), vec![GradeOp::Grain(g)], 4);
    let d: Vec<f64> = out
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| p[0] as f64 - 0.5)
        .collect();
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    let sd = (d.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d.len() as f64).sqrt();
    // 0.1 × 0.4524 at full weight.
    assert!((sd - 0.04524).abs() < 0.004, "σ {sd}");
    assert!(mean.abs() < 0.002, "mean {mean}");
}

// ── Colour grade ─────────────────────────────────────────────────────────────

/// The pixels of `src` whose luminance is in `lo..hi`, with how `out` moved
/// each of them.
fn moves(src: &[f32], out: &[f32], lo: f32, hi: f32) -> Vec<([f32; 3], f32)> {
    src.as_chunks::<3>()
        .0
        .iter()
        .zip(out.as_chunks::<3>().0)
        .filter(|(p, _)| (lo..hi).contains(&luma(*p)))
        .map(|(p, q)| ([q[0] - p[0], q[1] - p[1], q[2] - p[2]], luma(q) - luma(p)))
        .collect()
}

fn graded_scene(c: &ColorGrade) -> (Vec<f32>, Vec<f32>) {
    let src = scene();
    let (w, h) = (1024u32, 768u32);
    let base = render_encoded_f32(
        &src,
        w,
        h,
        3,
        srgb_space(),
        vec![GradeOp::Primary(Primary::IDENTITY)],
        4,
    );
    let out = render_encoded_f32(
        &src,
        w,
        h,
        3,
        srgb_space(),
        vec![GradeOp::ColorGrade(*c)],
        4,
    );
    (base, out)
}

#[test]
fn a_shadow_tint_moves_dark_pixels_toward_its_hue_and_leaves_bright_ones_and_luminance_alone() {
    // Blue: in the shadows blue rises against red, and luminance stays put.
    let (src, out) = graded_scene(&ColorGrade {
        shadows: tint(240.0),
        ..quiet()
    });
    // Below 1/3 − 0.19 the shadow weight is exactly 1.
    let dark = moves(&src, &out, 0.0, 0.14);
    assert!(dark.len() > 1000, "the scene has shadows");
    for (d, dl) in &dark {
        assert!(d[2] - d[0] > 0.15, "a shadow was not tinted blue: {d:?}");
        assert!(dl.abs() < 2e-6, "a tint moved luminance by {dl}");
    }
    // Past the shadow range's crossover (1/3 + 0.19) nothing moves at all.
    let bright = moves(&src, &out, 0.53, 1.01);
    assert!(bright.len() > 1000);
    assert!(bright.iter().all(|(d, _)| *d == [0.0; 3]));
}

#[test]
fn a_highlight_tint_moves_bright_pixels_and_leaves_dark_ones_alone() {
    // Warm highlights: red rises against blue in the sky.
    let (src, out) = graded_scene(&ColorGrade {
        highlights: tint(40.0),
        ..quiet()
    });
    let bright = moves(&src, &out, 0.87, 1.01);
    assert!(bright.len() > 1000, "the scene has sky");
    for (d, dl) in &bright {
        assert!(d[0] - d[2] > 0.15, "a highlight was not warmed: {d:?}");
        assert!(dl.abs() < 2e-5, "a highlight tint moved luminance by {dl}");
    }
    let dark = moves(&src, &out, 0.0, 0.47);
    assert!(dark.iter().all(|(d, _)| *d == [0.0; 3]));
}

#[test]
fn the_global_wheel_moves_every_pixel_by_the_same_amount() {
    let (src, out) = graded_scene(&ColorGrade {
        global: Wheel {
            hue: 120.0,
            saturation: 0.5,
            luminance: 0.2,
        },
        ..quiet()
    });
    let all = moves(&src, &out, -1.0, 2.0);
    let (first, _) = all[0];
    for (d, dl) in &all {
        for c in 0..3 {
            assert!((d[c] - first[c]).abs() < 1e-6);
        }
        // Only the lift moves luminance: 0.2 × 0.2.
        assert!((dl - 0.04).abs() < 2e-5, "{dl}");
    }
    assert!(
        first[1] > first[0] && first[1] > first[2],
        "green: {first:?}"
    );
}

#[test]
fn balance_and_blending_move_and_widen_the_shadow_range() {
    let shadows = |balance: f32, blending: f32| ColorGrade {
        shadows: tint(240.0),
        balance,
        blending,
        ..quiet()
    };
    let strength = |moved: &[([f32; 3], f32)]| {
        moved.iter().map(|(d, _)| (d[2] - d[0]) as f64).sum::<f64>() / moved.len() as f64
    };
    // Lower midtones: negative balance gives the shadows more of the range,
    // so they are tinted harder than with a positive balance.
    let (src, toward_shadows) = graded_scene(&shadows(-1.0, 0.5));
    let (_, toward_highlights) = graded_scene(&shadows(1.0, 0.5));
    let a = strength(&moves(&src, &toward_shadows, 0.3, 0.4));
    let b = strength(&moves(&src, &toward_highlights, 0.3, 0.4));
    assert!(a > 0.1 && b < 0.3 * a, "balance −1 {a:.4}, +1 {b:.4}");

    // At 0.45–0.5 a hard split leaves the shadow tint out; full blending
    // reaches it.
    let (_, hard) = graded_scene(&shadows(0.0, 0.0));
    let (_, soft) = graded_scene(&shadows(0.0, 1.0));
    let hard = strength(&moves(&src, &hard, 0.45, 0.5));
    let soft = strength(&moves(&src, &soft, 0.45, 0.5));
    assert_eq!(hard, 0.0);
    assert!(
        soft > 0.02,
        "full blending should reach the midtones: {soft:.4}"
    );
}

// ── Channel mixer ────────────────────────────────────────────────────────────

fn max_abs_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn a_channel_mixer_that_swaps_red_and_blue_swaps_them() {
    let src = scene_png();
    let out = scratch("mixer_swap.png");
    let swap = ChannelMixer {
        red: Rgb {
            r: 0.0,
            g: 0.0,
            b: 1.0,
        },
        green: Rgb {
            r: 0.0,
            g: 1.0,
            b: 0.0,
        },
        blue: Rgb {
            r: 1.0,
            g: 0.0,
            b: 0.0,
        },
    };
    convert(ConvertRequest {
        grade: graded(vec![srgb_stage(vec![GradeOp::ChannelMixer(swap)])]),
        ..request(src, &out)
    })
    .unwrap();
    let a = decode_file(src, InputFormat::Png);
    let b = decode_file(&out, InputFormat::Png);
    let swapped: Vec<u8> = a
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[2], p[1], p[0]])
        .collect();
    assert!(
        max_abs_diff(&swapped, &b.data) <= 1,
        "red and blue should have swapped, max diff {}",
        max_abs_diff(&swapped, &b.data)
    );
}

// ── End to end ───────────────────────────────────────────────────────────────

fn every_new_op() -> Vec<GradeOp> {
    vec![
        GradeOp::Sharpen(Sharpen {
            amount: 0.8,
            radius: 1.0,
            detail: 0.3,
            masking: 0.2,
        }),
        GradeOp::LocalContrast(LocalContrast {
            amount: 0.3,
            radius: 0.02,
            midtones: 0.5,
        }),
        GradeOp::Dehaze(Dehaze {
            amount: 0.3,
            radius: 0.01,
            smoothing: None,
        }),
        GradeOp::Vignette(Vignette {
            amount: -0.4,
            ..vignette_op()
        }),
        GradeOp::Grain(grain_op(99)),
        GradeOp::ColorGrade(ColorGrade {
            shadows: Wheel {
                hue: 200.0,
                saturation: 0.2,
                luminance: 0.0,
            },
            highlights: Wheel {
                hue: 45.0,
                saturation: 0.15,
                luminance: 0.0,
            },
            ..quiet()
        }),
        GradeOp::ChannelMixer(ChannelMixer {
            red: Rgb {
                r: 0.95,
                g: 0.05,
                b: 0.0,
            },
            ..ChannelMixer::IDENTITY
        }),
    ]
}

#[test]
fn every_new_operation_runs_end_to_end_in_a_linear_and_an_encoded_stage() {
    let src = scene_png();
    let out = scratch("every_new_op.png");
    let report = convert(ConvertRequest {
        grade: graded(vec![
            linear_stage(every_new_op()),
            srgb_stage(every_new_op()),
        ]),
        threads: 8,
        limits: None,
        ..request(src, &out)
    })
    .unwrap();
    assert_eq!(
        report
            .render
            .nodes
            .iter()
            .filter(|n| n.kind == "GradeOps")
            .count(),
        2
    );
    assert_eq!(
        sink_detail(&report).split(',').next().unwrap(),
        "png 1200×800×3 Eight"
    );
    let img = decode_file(&out, InputFormat::Png);
    assert_eq!((img.width, img.height, img.channels), (1200, 800, 3));
    let before = decode_file(src, InputFormat::Png);
    assert!(
        max_abs_diff(&img.data, &before.data) > 20,
        "the look did something"
    );
}

#[test]
fn the_luminance_operations_run_on_one_channel_and_the_chroma_ones_are_refused_by_name() {
    // The scene's luminance as a single-channel buffer.
    let rgb = scene();
    let (w, h) = (1024u32, 768u32);
    let grey: Vec<f32> = rgb.as_chunks::<3>().0.iter().map(|p| luma(p)).collect();
    let base = render_encoded_f32(
        &grey,
        w,
        h,
        1,
        grey_space(),
        vec![GradeOp::Primary(Primary::IDENTITY)],
        4,
    );
    let out = render_encoded_f32(
        &grey,
        w,
        h,
        1,
        grey_space(),
        vec![
            GradeOp::Sharpen(Sharpen {
                amount: 1.0,
                radius: 1.0,
                detail: 0.5,
                masking: 0.2,
            }),
            GradeOp::LocalContrast(LocalContrast {
                amount: 0.4,
                radius: 0.02,
                midtones: 0.5,
            }),
            GradeOp::Vignette(vignette_op()),
            GradeOp::Grain(grain_op(1)),
            GradeOp::ColorGrade(ColorGrade {
                shadows: Wheel {
                    hue: 0.0,
                    saturation: 0.0,
                    luminance: 0.2,
                },
                ..quiet()
            }),
        ],
        4,
    );
    let moved = out.iter().zip(&base).filter(|(a, b)| a != b).count();
    assert!(moved > grey.len() / 2, "only {moved} samples moved");

    // Dehaze needs colour, and so does a tint: refused by the field that
    // asks for them, before a pixel is read.
    let grey_request = |op: GradeOp| ConvertRequest {
        grade: graded(vec![linear_stage(vec![op])]),
        ..request(grey_scene_png(), &scratch("never_written.png"))
    };
    let field = |r: Result<ConvertGraphReport, PixlError>| match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected a refusal by field, got {other:?}"),
    };
    let f = field(convert(grey_request(GradeOp::Dehaze(Dehaze {
        amount: 0.5,
        radius: 0.01,
        smoothing: None,
    }))));
    assert!(f.ends_with(".ops[0]") && f.contains("nodes["), "{f}");
    let f = field(convert(grey_request(GradeOp::ColorGrade(ColorGrade {
        highlights: tint(30.0),
        ..quiet()
    }))));
    assert!(
        f.ends_with(".ops[0].highlights.saturation") && f.contains("nodes["),
        "{f}"
    );
}

#[test]
fn a_masked_vignette_crops_to_its_mask_and_lands_where_the_full_frame_one_does() {
    let src = scene_png();
    let whole = scratch("vignette_whole.png");
    let masked = scratch("vignette_masked.png");
    let op = GradeOp::Vignette(Vignette {
        amount: -0.8,
        midpoint: 0.2,
        ..vignette_op()
    });
    convert(ConvertRequest {
        grade: graded(vec![srgb_stage(vec![op.clone()])]),
        ..request(src, &whole)
    })
    .unwrap();
    // A pixel-aligned rectangle over the top-left quarter: covered exactly 1
    // inside and 0 outside, so no lerp rounds anything.
    let rect = Polygon {
        contours: vec![Contour {
            points: vec![
                Point { x: 0.0, y: 0.0 },
                Point { x: 0.5, y: 0.0 },
                Point { x: 0.5, y: 0.5 },
                Point { x: 0.0, y: 0.5 },
            ],
        }],
        fill_rule: FillRule::NonZero,
    };
    let report = convert(ConvertRequest {
        grade: graded(vec![srgb_stage(vec![GradeOp::Masked {
            mask: Mask {
                components: vec![MaskComponent {
                    shape: MaskShape::Polygon(rect),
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
            },
            opacity: 1.0,
            ops: vec![op],
        }])]),
        ..request(src, &masked)
    })
    .unwrap();
    assert!(has_kind(&report, "GradeOps"));
    let a = decode_file(&whole, InputFormat::Png);
    let b = decode_file(&masked, InputFormat::Png);
    for y in 0..400usize {
        let row = y * 1200 * 3;
        assert_eq!(
            a.data[row..row + 600 * 3],
            b.data[row..row + 600 * 3],
            "row {y} inside the mask"
        );
    }
}
