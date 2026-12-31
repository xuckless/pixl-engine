//! `ImageAnalysis { Upright }` on pictures of a facade taken through known
//! camera angles: each mode must find the angles that took them.
//!
//! The facade is a grid of dark lines on a light wall; the picture of it is
//! built through `Transform`'s own documented formula, written out here a
//! second time, so the suggestion is checked against the geometry that made
//! the picture.

use pixl_engine::graph::Placement;
use pixl_engine::graph::lower::convert::ConvertGraphReport;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::sync::Arc;

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

/// `Transform`'s picture → canvas map, as its documentation states it.
fn forward(t: &Transform, w: u32, h: u32, (x, y): (f64, f64)) -> (f64, f64) {
    let (w, h) = (w as f64, h as f64);
    let (cx, cy) = (w / 2.0, h / 2.0);
    let f = t.focal as f64 * w.hypot(h);
    let (a, b, g) = (
        (t.vertical as f64).to_radians(),
        (t.horizontal as f64).to_radians(),
        (t.rotate as f64).to_radians(),
    );
    let d = [x - cx, y - cy, f];
    let d = [
        d[0] * b.cos() + d[2] * b.sin(),
        d[1],
        -d[0] * b.sin() + d[2] * b.cos(),
    ];
    let d = [
        d[0],
        d[1] * a.cos() - d[2] * a.sin(),
        d[1] * a.sin() + d[2] * a.cos(),
    ];
    let d = [
        d[0] * g.cos() - d[1] * g.sin(),
        d[0] * g.sin() + d[1] * g.cos(),
        d[2],
    ];
    (cx + f * d[0] / d[2], cy + f * d[1] / d[2])
}

/// A wall with dark lines every 90 px across and 70 px down, 1 px soft.
fn facade(x: f64, y: f64, verticals: bool, horizontals: bool) -> f64 {
    let near = |c: f64, period: f64| {
        let m = (c / period).round() * period;
        (c - m).abs()
    };
    let line = |d: f64| (-(d * d) / 2.0).exp();
    let mut v = 0f64;
    if verticals {
        v = v.max(line(near(x - 40.0, 90.0)));
    }
    if horizontals {
        v = v.max(line(near(y - 30.0, 70.0)));
    }
    0.85 - 0.7 * v
}

/// The facade photographed through `t`, as an 8-bit PNG (untagged: read as
/// sRGB here, as the old analysis assumed).
fn photograph(t: &Transform, w: u32, h: u32, verticals: bool, horizontals: bool) -> Vec<u8> {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = forward(t, w, h, (x as f64 + 0.5, y as f64 + 0.5));
            let v = (facade(sx, sy, verticals, horizontals) * 255.0).round() as u8;
            data.extend_from_slice(&[v, v, v]);
        }
    }
    let img = Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    };
    encode_png(&img)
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

/// Strip the graph executor's `nodes[<uid>].` prefix from a field refusal.
fn bare_error(e: PixlError) -> PixlError {
    match e {
        PixlError::InvalidRequest { field, detail } => {
            let field = field
                .strip_prefix("nodes[")
                .and_then(|rest| rest.find("].").map(|i| rest[i + 2..].to_string()))
                .unwrap_or(field);
            PixlError::InvalidRequest { field, detail }
        }
        other => other,
    }
}

fn suggest(
    source: Source,
    input: InputFormat,
    mode: UprightMode,
    focal: f32,
    threads: u32,
    limits: Option<Limits>,
) -> Result<UprightReport, PixlError> {
    let info = probe(source.clone())?;
    let mut resources = empty_resources();
    let file = match source {
        Source::Path(p) => FileSource::Path(p),
        Source::Bytes(bytes) => {
            resources.files.insert("src".into(), Arc::new(bytes));
            FileSource::Key("src".into())
        }
    };
    // Untagged PNG/JPEG read as sRGB, as the old analysis assumed.
    let colour = if info.has_icc || info.has_cicp {
        SourceColour::Embedded
    } else {
        SourceColour::Stated {
            space: ColorSpaceRef::Srgb,
        }
    };
    let decode = Uid(1);
    let analysis = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: decode,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: file,
                    input,
                    colour,
                    gain_map: None,
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: analysis,
                name: "upright".into(),
                kind: NodeKind::ImageAnalysis(ImageAnalysis {
                    analysis: ImageAnalysisKind::Upright { mode, focal },
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: decode,
                }],
            },
        ],
        outputs: vec![Output {
            name: "analysis".into(),
            from: analysis,
        }],
    };
    let report = render(RenderRequest {
        graph,
        outputs: vec!["analysis".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits,
        cancel: None,
        cache: None,
        resources,
    })
    .map_err(bare_error)?;
    match &report.outputs[0].1 {
        Value::Measurement(m) => {
            m.downcast_ref::<UprightReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not an UprightReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("expected a measurement, got {other:?}"),
        }),
    }
}

fn suggest_png(
    png: Vec<u8>,
    mode: UprightMode,
    focal: f32,
    threads: u32,
) -> Result<UprightReport, PixlError> {
    suggest(
        Source::Bytes(png),
        InputFormat::Png,
        mode,
        focal,
        threads,
        None,
    )
}

fn close(got: &Transform, want: &Transform, tolerance: f32) {
    for (a, b, name) in [
        (got.vertical, want.vertical, "vertical"),
        (got.horizontal, want.horizontal, "horizontal"),
        (got.rotate, want.rotate, "rotate"),
    ] {
        assert!(
            (a - b).abs() < tolerance,
            "{name}: suggested {a:.3}°, the camera was {b:.3}° ({got:?})"
        );
    }
}

#[test]
fn full_finds_a_camera_turned_about_all_three_axes() {
    let (w, h) = (1200u32, 800u32);
    let camera = Transform {
        vertical: 9.0,
        horizontal: -5.0,
        rotate: 1.5,
        focal: 0.9,
        ..Transform::IDENTITY
    };
    let report = suggest_png(
        photograph(&camera, w, h, true, true),
        UprightMode::Full,
        0.9,
        4,
    )
    .unwrap();
    eprintln!("full: {:?}", report.transform);
    close(&report.transform, &camera, 0.3);
    assert_eq!(report.transform.focal, 0.9);
    assert_eq!((report.frame_width, report.frame_height), (w, h));
    assert!(report.vertical.len() >= 5 && report.horizontal.len() >= 5);
    assert!(report.segments_found as usize >= report.vertical.len() + report.horizontal.len());
}

#[test]
fn vertical_finds_pitch_and_roll_and_leaves_yaw_alone() {
    let (w, h) = (1200u32, 800u32);
    let camera = Transform {
        vertical: 12.0,
        rotate: -2.0,
        focal: 1.1,
        ..Transform::IDENTITY
    };
    let report = suggest_png(
        photograph(&camera, w, h, true, true),
        UprightMode::Vertical,
        1.1,
        4,
    )
    .unwrap();
    eprintln!("vertical: {:?}", report.transform);
    close(&report.transform, &camera, 0.3);
    assert_eq!(report.transform.horizontal, 0.0);
    assert!(report.horizontal.is_empty());
}

#[test]
fn level_finds_the_roll() {
    let (w, h) = (1000u32, 700u32);
    let camera = Transform {
        rotate: 3.0,
        ..Transform::IDENTITY
    };
    let report = suggest_png(
        photograph(&camera, w, h, true, true),
        UprightMode::Level,
        1.0,
        4,
    )
    .unwrap();
    eprintln!("level: {:?}", report.transform);
    close(&report.transform, &camera, 0.1);
}

#[test]
fn a_mode_the_lines_cannot_support_is_refused_not_answered_with_less() {
    // Only verticals: Full has no horizontal vanishing point.
    let png = photograph(
        &Transform {
            vertical: 8.0,
            ..Transform::IDENTITY
        },
        900,
        600,
        true,
        false,
    );
    match suggest_png(png.clone(), UprightMode::Full, 1.0, 4) {
        Err(PixlError::Unsupported { operation, detail }) => {
            assert_eq!(operation, "upright");
            assert!(detail.contains("horizontal"), "{detail}");
        }
        other => panic!("{other:?}"),
    }
    // Vertical is fine on the same picture.
    suggest_png(png.clone(), UprightMode::Vertical, 1.0, 4).unwrap();
    // Numbers out of range, by name.
    match suggest_png(png.clone(), UprightMode::Vertical, 0.0, 4) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "focal"),
        other => panic!("{other:?}"),
    }
    match suggest(
        Source::Bytes(png),
        InputFormat::Png,
        UprightMode::Level,
        1.0,
        0,
        None,
    ) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "threads"),
        other => panic!("{other:?}"),
    }
}

/// Read at another lens's focal length, the two vanishing points of a facade
/// turned about two axes are no longer square to each other: `Full` says so
/// and does not straighten it into nonsense.
#[test]
fn full_refuses_line_families_that_are_not_square() {
    let camera = Transform {
        vertical: 20.0,
        horizontal: 20.0,
        focal: 0.8,
        ..Transform::IDENTITY
    };
    let png = photograph(&camera, 1200, 800, true, true);
    suggest_png(png.clone(), UprightMode::Full, 0.8, 4).unwrap();
    match suggest_png(png, UprightMode::Full, 2.4, 4) {
        Err(PixlError::Unsupported { operation, detail }) => {
            assert_eq!(operation, "upright");
            assert!(detail.contains("not square"), "{detail}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_suggestion_is_the_same_at_any_thread_count() {
    let camera = Transform {
        vertical: 6.0,
        horizontal: 4.0,
        rotate: -1.0,
        ..Transform::IDENTITY
    };
    let png = photograph(&camera, 900, 600, true, true);
    let one = suggest_png(png.clone(), UprightMode::Full, 1.0, 1).unwrap();
    let many = suggest_png(png, UprightMode::Full, 1.0, 7).unwrap();
    assert_eq!(one.transform, many.transform);
    assert_eq!(one.vertical, many.vertical);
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
    if img.depth == Depth::Sixteen {
        let mut be = img.data.clone();
        for pair in be.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        writer.write_image_data(&be).unwrap();
    } else {
        writer.write_image_data(&img.data).unwrap();
    }
    writer.finish().unwrap();
    // Tag it sRGB with cICP so the conversion path needs no colour guess.
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

fn decode_png(bytes: &[u8]) -> Image {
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

fn convert(req: ConvertRequest) -> Result<ConvertGraphReport, PixlError> {
    pixl_engine::convert(req)
}

#[test]
fn the_suggestion_straightens_the_picture_it_came_from() {
    // Suggest, then correct with the suggestion: the facade's verticals come
    // out vertical. Measured on the output: the dark line nearest the centre
    // is found in the top and bottom thirds, at the same column.
    let (w, h) = (1200u32, 800u32);
    let camera = Transform {
        vertical: 10.0,
        rotate: 1.0,
        focal: 0.9,
        ..Transform::IDENTITY
    };
    let png = photograph(&camera, w, h, true, false);
    let suggested = suggest_png(png.clone(), UprightMode::Vertical, 0.9, 4)
        .unwrap()
        .transform;
    let out = scratch("upright_straightened.png");
    let r = convert(ConvertRequest {
        source: Source::Bytes(png),
        sink: Sink::Path(out.clone()),
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::strip_all(),
        color: ColorPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 4,
        limits: None,
        framing: Some(Framing {
            orientation: Orientation::Normal,
            rotate_degrees: 0.0,
            rotate_resampler: Resampler::Lanczos3,
            crop: None,
            transform: Some(suggested),
            outside: Some(Outside::Crop),
        }),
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
    })
    .unwrap();
    let img = decode_png(&std::fs::read(&out).unwrap());
    let (ow, oh) = (img.width as usize, img.height as usize);
    // The darkest column (sub-pixel, by a parabola) near the middle of a row.
    let dark_column = |y: usize| -> f64 {
        let v = |x: usize| img.data[(y * ow + x) * 3] as f64;
        let (lo, hi) = (ow / 2 - 50, ow / 2 + 50);
        let x = (lo..hi).min_by(|&a, &b| v(a).total_cmp(&v(b))).unwrap();
        let (a, b, c) = (v(x - 1), v(x), v(x + 1));
        x as f64 + 0.5 * (a - c) / (a - 2.0 * b + c)
    };
    let top = dark_column(oh / 6);
    let bottom = dark_column(oh * 5 / 6);
    eprintln!(
        "a vertical line leans {:.3} px over {} rows",
        top - bottom,
        oh * 2 / 3
    );
    assert!((top - bottom).abs() < 1.0, "top {top}, bottom {bottom}");
    // The framing node warped the picture (the old report's `warps: 1`).
    let framed = r
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "Framing")
        .expect("the framing node ran");
    let detail = framed.detail.as_deref().unwrap_or("");
    assert!(detail.contains("transform: Some"), "{detail}");
}
