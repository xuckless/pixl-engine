//! End-to-end colour grading against the real images in `tests/images/`.
//!
//! Every test runs a whole request through the engine and re-reads the output
//! with the engine's own decoders. LUT fixtures are written into the scratch
//! directory; `tests/images/` holds source images only. A missing fixture fails
//! the test — it never silently skips.

use pixl_engine::graph::Value;
use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use std::path::PathBuf;
use std::sync::OnceLock;

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000, EXIF + Display P3 ICC + XMP
const PNG_RGB: &str = "sfsfs.png"; // 3084x1344 RGBA 8-bit (opaque), assumed sRGB
const PNG_16BIT: &str = "png_test.png"; // 3000x2000 RGB 16-bit
const PQ: &str = "pq_test.heic"; // 1200x523 10-bit BT.2020 PQ, SDR white at 203 cd/m²
const HDR_WHITE: f32 = 203.0;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the grading tests run against real images, not synthetic ones",
        path.display()
    );
    if name == "sfsfs.png" {
        static TAGGED: OnceLock<String> = OnceLock::new();
        return TAGGED
            .get_or_init(|| {
                let mut bytes = std::fs::read(&path).unwrap();
                let tail = bytes.split_off(8 + 25);
                bytes.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
                bytes.extend_from_slice(&tail);
                let out = scratch(&format!("sfsfs_srgb_{}.png", env!("CARGO_CRATE_NAME")));
                std::fs::write(&out, bytes).unwrap();
                out
            })
            .clone();
    }
    path.to_string_lossy().into_owned()
}

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

/// A request with no work in it beyond decode + encode; tests override fields.
fn request(input: InputFormat, source: &str, sink: &str, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Path(sink.to_string()),
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode,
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

fn decoded(path: &str, input: InputFormat) -> Image {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    match input {
        InputFormat::Png => decode_png_bytes(&bytes),
        InputFormat::Jpeg => decode_jpeg_bytes(&bytes),
        other => panic!("test helper cannot decode {other:?}"),
    }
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

/// Encode an image as PNG, tagged sRGB with cICP (or untagged if meta says so).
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
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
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

fn inspect_plane(report: &ConvertGraphReport) -> &pixl_engine::graph::PlaneValue {
    match report
        .render
        .outputs
        .iter()
        .find(|(n, _)| n == "inspect")
        .map(|(_, v)| v)
    {
        Some(Value::Plane(p)) => p,
        other => panic!("no inspect plane: {other:?}"),
    }
}

/// A tiny local LUT builder: the engine's `color::lut` module is private.
struct Lut {
    size: usize,
    table: Vec<f32>,
}

fn identity_3d(size: usize) -> Lut {
    let mut table = Vec::with_capacity(size * size * size * 3);
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                let d = (size - 1).max(1) as f32;
                table.extend_from_slice(&[r as f32 / d, g as f32 / d, b as f32 / d]);
            }
        }
    }
    Lut { size, table }
}

fn to_cube_text(lut: &Lut) -> String {
    let mut text = format!("LUT_3D_SIZE {}\n", lut.size);
    for entry in lut.table.as_chunks::<3>().0 {
        text.push_str(&format!("{} {} {}\n", entry[0], entry[1], entry[2]));
    }
    text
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

fn one(stage: GradeStage) -> Option<Grade> {
    layers(vec![stage])
}

/// One plain layer over the whole frame: what every test that is about an
/// operation rather than about layers wants.
fn layers(stages: Vec<GradeStage>) -> Option<Grade> {
    Some(Grade {
        layers: vec![layer(stages)],
    })
}

fn layer(stages: Vec<GradeStage>) -> GradeLayer {
    GradeLayer {
        name: String::new(),
        enabled: true,
        opacity: 1.0,
        mask: None,
        blend: Blend::NORMAL,
        stages,
    }
}

fn primary(f: impl FnOnce(&mut Primary)) -> Primary {
    let mut p = Primary::IDENTITY;
    f(&mut p);
    p
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).abs())
        .sum::<f64>()
        / a.len() as f64
}

fn max_abs_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

/// A 16-bit RGB gradient written as a PNG by the engine's own encoder.
fn write_gradient_png(name: &str, width: u32, height: u32, top: u16) -> String {
    let mut data = Vec::with_capacity(width as usize * height as usize * 6);
    for _y in 0..height {
        for x in 0..width {
            let v = (x as u64 * top as u64 / (width as u64 - 1)) as u16;
            for _ in 0..3 {
                data.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let img = Image {
        width,
        height,
        channels: 3,
        depth: Depth::Sixteen,
        data,
        meta: Meta::default(),
    };
    let path = scratch(name);
    std::fs::write(&path, encode_png(&img)).unwrap();
    path
}

// ── LUTs ──────────────────────────────────────────────────────────────────────

#[test]
fn a_lut_that_swaps_red_and_blue_actually_swaps_them_in_the_output() {
    let mut swap = identity_3d(2);
    for entry in swap.table.as_chunks_mut::<3>().0 {
        entry.swap(0, 2);
    }
    let cube = scratch("swap_rb.cube");
    std::fs::write(&cube, to_cube_text(&swap)).unwrap();

    let src = fixture(PNG_RGB);
    let out = scratch("graded_swap.png");
    let report = convert(ConvertRequest {
        grade: one(srgb_stage(vec![GradeOp::Lut {
            lut: LutRef::Path(cube),
            amount: 1.0,
            out_of_domain: OutOfDomain::Clamp,
        }])),
        ..request(InputFormat::Png, &src, &out, png_encode())
    })
    .unwrap();
    assert!(has_kind(&report, "GradeOps"));
    assert!(
        sink_detail(&report).starts_with("png 3084×1344×4 Eight"),
        "{}",
        sink_detail(&report)
    );

    let a = decoded(&src, InputFormat::Png);
    let b = decoded(&out, InputFormat::Png);
    let ch = a.channels as usize;
    let swapped: Vec<u8> = a
        .data
        .chunks_exact(ch)
        .flat_map(|p| {
            let mut q = p.to_vec();
            q.swap(0, 2);
            q
        })
        .collect();
    assert!(
        max_abs_diff(&swapped, &b.data) <= 2,
        "red and blue should have swapped, max diff {}",
        max_abs_diff(&swapped, &b.data)
    );
}

#[test]
fn an_identity_lut_leaves_a_conversion_where_it_found_it() {
    let src = fixture(PNG_RGB);
    let plain = scratch("graded_identity_plain.png");
    let with = scratch("graded_identity_lut.png");
    convert(request(InputFormat::Png, &src, &plain, png_encode())).unwrap();
    convert(ConvertRequest {
        grade: one(srgb_stage(vec![GradeOp::Lut {
            lut: LutRef::Cube(to_cube_text(&identity_3d(17))),
            amount: 1.0,
            out_of_domain: OutOfDomain::Clamp,
        }])),
        ..request(InputFormat::Png, &src, &with, png_encode())
    })
    .unwrap();
    let a = decoded(&plain, InputFormat::Png);
    let b = decoded(&with, InputFormat::Png);
    assert!(
        max_abs_diff(&a.data, &b.data) <= 1,
        "an identity LUT through the float round trip moved a sample by more than one code value"
    );
    assert!(mean_abs_diff(&a.data, &b.data) < 0.05);
}

#[test]
fn a_three_dimensional_lut_on_grey_pixels_is_refused_by_name() {
    let src = write_grey_ramp_png("grey_lut_ramp.png");
    let out = scratch("graded_grey_lut.png");
    let err = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: None,
            channels: Some(1),
        },
        color: ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
        grade: one(linear_stage(vec![GradeOp::Lut {
            lut: LutRef::Cube(to_cube_text(&identity_3d(2))),
            amount: 1.0,
            out_of_domain: OutOfDomain::Clamp,
        }])),
        ..request(InputFormat::Png, &src, &out, png_encode())
    })
    .unwrap_err();
    match err {
        PixlError::Unsupported { detail, .. } => assert!(detail.contains("3D LUT"), "{detail}"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

/// An 8-bit one-channel ramp with no colour description, written directly
/// as an untagged PNG: what a scanner or a greyscale export produces.
fn write_grey_ramp_png(name: &str) -> String {
    let (width, height) = (256u32, 4u32);
    let data: Vec<u8> = (0..height).flat_map(|_| 0..=255u8).collect();
    let mut info = png::Info::default();
    info.width = width;
    info.height = height;
    info.color_type = png::ColorType::Grayscale;
    info.bit_depth = png::BitDepth::Eight;
    let mut out = Vec::new();
    let encoder = png::Encoder::with_info(&mut out, info).unwrap();
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    let path = scratch(name);
    std::fs::write(&path, out).unwrap();
    path
}

fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f64) -> f64 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[test]
fn an_untagged_grey_image_is_graded_through_the_srgb_curve() {
    // An untagged PNG is assumed sRGB; its grey pixels enter linear light
    // through the sRGB curve on one channel. This used to fail building the
    // transform, because an RGB profile was handed a grey buffer.
    let src = write_grey_ramp_png("grey_ramp.png");
    let out = scratch("graded_grey_ramp.png");
    let report = convert(ConvertRequest {
        color: ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
        grade: one(linear_stage(vec![GradeOp::Primary(primary(|p| {
            p.exposure = 1.0
        }))])),
        ..request(InputFormat::Png, &src, &out, png_encode())
    })
    .unwrap();
    assert!(has_kind(&report, "GradeOps"));

    let graded = decoded(&out, InputFormat::Png);
    assert_eq!(graded.channels, 1, "grey stays grey");
    for (i, &got) in graded.data.iter().enumerate() {
        let v = (i % 256) as f64 / 255.0;
        let want = (linear_to_srgb((2.0 * srgb_to_linear(v)).min(1.0)) * 255.0).round();
        assert!(
            (got as f64 - want).abs() <= 1.0,
            "code {}: +1 stop gave {got}, expected {want}",
            i % 256
        );
    }
}

#[test]
fn an_rgb_image_reduced_to_grey_is_refused_by_field_in_the_graph() {
    // The graph keeps the source's colour channel count (no image-level
    // colour-to-grey conversion node): `pixel.channels: Some(1)` on an RGB
    // source is refused by field.
    let src = fixture(PNG_RGB);
    let out = scratch("grey_never.png");
    let err = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: None,
            channels: Some(1),
        },
        grade: one(linear_stage(vec![GradeOp::Primary(primary(|p| {
            p.exposure = 0.5
        }))])),
        ..request(InputFormat::Png, &src, &out, png_encode())
    })
    .unwrap_err();
    match err {
        PixlError::InvalidRequest { field, detail } => {
            assert_eq!(field, "pixel.channels");
            assert!(detail.contains("colour channels"), "{detail}");
        }
        other => panic!("expected pixel.channels refusal, got {other:?}"),
    }
}

#[test]
fn an_unreadable_lut_file_fails_before_any_pixel_is_touched() {
    let src = fixture(PNG_RGB);
    let out = scratch("graded_missing_lut.png");
    let err = convert(ConvertRequest {
        grade: one(srgb_stage(vec![GradeOp::Lut {
            lut: LutRef::Path("/nonexistent/look.cube".into()),
            amount: 1.0,
            out_of_domain: OutOfDomain::Clamp,
        }])),
        ..request(InputFormat::Png, &src, &out, png_encode())
    })
    .unwrap_err();
    assert!(
        matches!(err, PixlError::Io { ref path, .. } if path.contains("look.cube")),
        "{err:?}"
    );
}

#[test]
fn every_grade_knob_is_checked_before_any_lut_is_read() {
    // A bad amount, a missing LUT and a missing source: the knob wins, because
    // validate() runs before a single byte is read.
    let err = convert(ConvertRequest {
        grade: one(srgb_stage(vec![GradeOp::Lut {
            lut: LutRef::Path("/nonexistent/look.cube".into()),
            amount: 1.5,
            out_of_domain: OutOfDomain::Clamp,
        }])),
        ..request(
            InputFormat::Png,
            "/nonexistent/source.png",
            &scratch("never.png"),
            png_encode(),
        )
    })
    .unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "grade.layers[0].stages[0].ops[0].amount"),
        "{err:?}"
    );
}

// ── Spaces and composition ────────────────────────────────────────────────────

#[test]
fn grading_in_srgb_and_grading_in_linear_light_give_different_results() {
    let src = fixture(PNG_RGB);
    let contrast = primary(|p| {
        p.contrast = 1.4;
        p.contrast_pivot = 0.18;
    });
    let lin = scratch("graded_contrast_linear.png");
    let enc = scratch("graded_contrast_srgb.png");
    convert(ConvertRequest {
        grade: one(linear_stage(vec![GradeOp::Primary(contrast)])),
        ..request(InputFormat::Png, &src, &lin, png_encode())
    })
    .unwrap();
    convert(ConvertRequest {
        grade: one(srgb_stage(vec![GradeOp::Primary(contrast)])),
        ..request(InputFormat::Png, &src, &enc, png_encode())
    })
    .unwrap();
    let a = decoded(&lin, InputFormat::Png);
    let b = decoded(&enc, InputFormat::Png);
    assert!(
        mean_abs_diff(&a.data, &b.data) > 1.0,
        "the same contrast in two spaces must not agree: mean diff {}",
        mean_abs_diff(&a.data, &b.data)
    );
}

#[test]
fn a_grade_and_a_colour_conversion_compose_in_the_documented_order() {
    // source → linear → grade → target, in one request, must equal converting
    // to the target first and grading that in a second request (to within the
    // second request's own rounding). An sRGB source into the wider Display P3
    // so that nothing clips at the gamut boundary — a P3 source into sRGB would
    // clip *after* the grade in one pass and *before* it in two, which is the
    // documented order doing exactly what it says, not a disagreement. No
    // resample for the same reason: Lanczos overshoot past white clips before
    // the grade in two passes and after it in one.
    let src = fixture(PNG_RGB);
    let one_pass = scratch("compose_one_pass.png");
    let step1 = scratch("compose_step1.png");
    let step2 = scratch("compose_step2.png");
    let exposure = primary(|p| p.exposure = -0.7);
    let to_p3 = ColorPolicy::ConvertTo {
        to: ColorSpaceRef::DisplayP3,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: true,
        gamut: pixl_engine::ConvertGamut::Clip,
    };
    let report = convert(ConvertRequest {
        color: to_p3.clone(),
        grade: one(linear_stage(vec![GradeOp::Primary(exposure)])),
        ..request(InputFormat::Png, &src, &one_pass, png_encode())
    })
    .unwrap();
    assert!(has_kind(&report, "GradeOps"));
    assert!(has_kind(&report, "EncodeFile"));
    let info = probe(Source::Path(one_pass.clone())).unwrap();
    assert!(info.has_icc || info.has_cicp, "{}", info.color);

    convert(ConvertRequest {
        color: to_p3,
        ..request(InputFormat::Png, &src, &step1, png_encode())
    })
    .unwrap();
    convert(ConvertRequest {
        grade: one(linear_stage(vec![GradeOp::Primary(exposure)])),
        ..request(InputFormat::Png, &step1, &step2, png_encode())
    })
    .unwrap();
    let a = decoded(&one_pass, InputFormat::Png);
    let b = decoded(&step2, InputFormat::Png);
    assert!(
        max_abs_diff(&a.data, &b.data) <= 3,
        "composition differs by {} code values",
        max_abs_diff(&a.data, &b.data)
    );
    assert!(mean_abs_diff(&a.data, &b.data) < 0.5);
}

#[test]
fn a_graded_preserve_still_reports_the_source_space_but_says_the_pixels_moved() {
    let src = fixture(JPEG);
    let out = scratch("graded_preserve.png");
    let report = convert(ConvertRequest {
        resize: Resize::Exact {
            width: 600,
            height: 400,
        },
        grade: one(linear_stage(vec![GradeOp::Primary(primary(|p| {
            p.exposure = 0.5
        }))])),
        ..request(InputFormat::Jpeg, &src, &out, png_encode())
    })
    .unwrap();
    let source_info = probe(Source::Path(src.clone())).unwrap();
    assert_eq!(source_info.color_source, ColorSource::IccProfile);
    let info = probe(Source::Path(out.clone())).unwrap();
    assert!(info.has_icc, "the source's own profile is carried");
    assert!(has_kind(&report, "GradeOps"));
    assert!(!has_kind(&report, "ConvertTo"));
}

#[test]
fn a_qualifier_keyed_to_sky_blue_leaves_skin_alone() {
    // At full resolution and without a resample: the grade runs before the
    // resampler, so a downscale would blend keyed neighbours into every pixel.
    let src = fixture(JPEG);
    let plain = scratch("qualifier_plain.png");
    let keyed = scratch("qualifier_blue.png");
    convert(request(InputFormat::Jpeg, &src, &plain, png_encode())).unwrap();
    let key = HslKey {
        hue: Some(KeyBand {
            centre: 220.0,
            width: 60.0,
            softness: 20.0,
        }),
        saturation: Some(KeyBand {
            centre: 0.6,
            width: 0.8,
            softness: 0.2,
        }),
        luma: None,
        blur_radius: 0,
        invert: false,
    };
    let report = convert(ConvertRequest {
        grade: one(linear_stage(vec![GradeOp::Qualifier {
            key,
            correction: primary(|p| p.saturation = 0.0),
            smoothing: None,
        }])),
        inspect: Some(Inspect::QualifierKey {
            layer: 0,
            qualifier: 0,
        }),
        metadata: MetadataPolicy::strip_all(),
        ..request(InputFormat::Jpeg, &src, &keyed, png_encode())
    })
    .unwrap();
    let plane = inspect_plane(&report);
    let coverage =
        plane.data.iter().filter(|&&v| v > 0.001).count() as f32 / plane.data.len() as f32;
    assert!(
        coverage > 0.0 && coverage < 1.0,
        "a key that found nothing or everything: {coverage}"
    );

    let a = decoded(&plain, InputFormat::Png);
    let b = decoded(&keyed, InputFormat::Png);
    // Orange-ish pixels (hue 15°–45° in the encoded values, clearly saturated)
    // are nowhere near the key and must be untouched.
    let mut checked = 0;
    for (pa, pb) in a
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .zip(b.data.as_chunks::<3>().0)
    {
        let (r, g, bl) = (pa[0] as f32, pa[1] as f32, pa[2] as f32);
        let max = r.max(g).max(bl);
        let min = r.min(g).min(bl);
        if max < 40.0 || (max - min) / max < 0.3 {
            continue;
        }
        let hue = if max == r {
            60.0 * ((g - bl) / (max - min)).rem_euclid(6.0)
        } else {
            999.0
        };
        if (15.0..=45.0).contains(&hue) {
            checked += 1;
            assert!(
                max_abs_diff(pa, pb) <= 2,
                "an orange pixel {pa:?} became {pb:?} under a blue key"
            );
        }
    }
    assert!(
        checked > 100,
        "the fixture should have skin-coloured pixels to check ({checked})"
    );
    assert!(
        mean_abs_diff(&a.data, &b.data) > 0.0,
        "the key must have moved something"
    );
}

// ── HDR ───────────────────────────────────────────────────────────────────────

fn tone_map() -> ColorPolicy {
    ColorPolicy::ToneMap {
        to: ColorSpaceRef::Srgb,
        operator: ToneMapOperator::Clip,
        mode: ToneMapMode::PerChannel,
        source_peak: Peak::Nits(HDR_WHITE),
        target_peak_nits: HDR_WHITE,
        gamut: GamutMap::Clip,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

#[test]
fn a_grade_after_tone_mapping_is_the_one_hdr_combination_that_is_allowed() {
    let src = fixture(PQ);
    let plain = scratch("tonemapped_plain.png");
    let graded = scratch("tonemapped_graded.png");
    let eight = PixelSpec {
        depth: Some(Depth::Eight),
        channels: None,
    };
    convert(ConvertRequest {
        color: tone_map(),
        pixel: eight,
        ..request(InputFormat::Heif, &src, &plain, png_encode())
    })
    .unwrap();
    let report = convert(ConvertRequest {
        color: tone_map(),
        pixel: eight,
        grade: one(linear_stage(vec![GradeOp::Primary(primary(|p| {
            p.exposure = -1.0
        }))])),
        ..request(InputFormat::Heif, &src, &graded, png_encode())
    })
    .unwrap();
    assert!(has_kind(&report, "ToneMap") && has_kind(&report, "GradeOps"));
    let a = decoded(&plain, InputFormat::Png);
    let b = decoded(&graded, InputFormat::Png);
    let mean_a: f64 = a.data.iter().map(|&v| v as f64).sum::<f64>() / a.data.len() as f64;
    let mean_b: f64 = b.data.iter().map(|&v| v as f64).sum::<f64>() / b.data.len() as f64;
    assert!(
        mean_b < mean_a * 0.85,
        "one stop down should darken: {mean_a} → {mean_b}"
    );
}

#[test]
fn grading_a_pq_source_under_preserve_names_the_field_it_needs() {
    // A grade on a PQ source that stays PQ needs the working space's white
    // and peak; without them the refusal names `hdr` and the way out.
    let src = fixture(PQ);
    let out = scratch("graded_pq_preserve.png");
    let err = convert(ConvertRequest {
        grade: one(linear_stage(vec![GradeOp::Primary(Primary::IDENTITY)])),
        ..request(InputFormat::Heif, &src, &out, png_encode())
    })
    .unwrap_err();
    match err {
        PixlError::InvalidRequest { field, detail } => {
            assert_eq!(field, "hdr");
            assert!(detail.contains("PQ"), "{detail}");
            assert!(detail.contains("hdr"), "{detail}");
        }
        other => panic!("expected InvalidRequest, got {other:?}"),
    }
}

// ── Refusals ──────────────────────────────────────────────────────────────────

#[test]
fn every_bitstream_copy_refuses_a_grade_by_name() {
    let grade = one(linear_stage(vec![GradeOp::Primary(Primary::IDENTITY)]));
    let cases = [
        (
            InputFormat::Jpeg,
            fixture(JPEG),
            Encode::JxlJpegRepack {
                effort: 5,
                threads: 2,
            },
        ),
        (InputFormat::Jxl, fixture(JPEG), Encode::JpegFromJxl),
        (
            InputFormat::Raw,
            fixture("raw_test.CR2"),
            Encode::Dng {
                compression: DngCompression::Lossless,
                embed_original: false,
                preview: false,
                thumbnail: false,
                crop: DngCrop::Best,
                apply_scaling: false,
                predictor: 1,
                index: 0,
            },
        ),
    ];
    for (input, src, encode) in cases {
        let name = format!("{encode:?}");
        let err = transcode(ConvertRequest {
            grade: grade.clone(),
            metadata: if matches!(encode, Encode::Dng { .. }) {
                MetadataPolicy::dng()
            } else {
                MetadataPolicy::preserve_all()
            },
            ..request(input, &src, &scratch("never.out"), encode)
        })
        .unwrap_err();
        match err {
            PixlError::Unsupported { detail, .. } => {
                assert!(detail.contains("grade"), "{name}: {detail}")
            }
            other => panic!("{name}: expected Unsupported, got {other:?}"),
        }
    }
}

#[test]
fn a_grade_with_the_ai_resampler_is_refused_by_name() {
    let err = convert(ConvertRequest {
        resampler: Resampler::Ai,
        resize: Resize::Scale { factor: 2.0 },
        // A complete reference, so an `enhance` build reaches the pairing
        // rather than the missing model. Nothing is loaded before the refusal.
        upscaler: Some(UpscalerRef {
            model: ModelRef::Onnx(OnnxModel {
                model_path: "/nonexistent/model.onnx".into(),
                runtime_library: "/nonexistent/libonnxruntime.so".into(),
                provider: ExecutionProvider::Cpu,
                session: SessionSpec {
                    threads: 1,
                    optimisation: GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: false,
                    cpu_arena: true,
                    dimensions: Vec::new(),
                },
            }),
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit("input"),
            output: TensorSpec::nchw_rgb_unit("output"),
            scale: 2,
            tiling: ModelInput::Dynamic {
                tile: 64,
                overlap: 8,
                multiple: 2,
            },
            then: None,
            alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
        }),
        grade: one(linear_stage(vec![GradeOp::Primary(Primary::IDENTITY)])),
        ..request(
            InputFormat::Png,
            &fixture(PNG_RGB),
            &scratch("never.png"),
            png_encode(),
        )
    })
    .unwrap_err();
    // The pairing itself is refused, whether or not this build runs a model.
    assert!(
        matches!(err, PixlError::Unsupported { ref operation, .. } if operation.contains("grade")),
        "{err:?}"
    );
}

// ── Loss ──────────────────────────────────────────────────────────────────────

#[test]
fn a_grade_never_disturbs_the_preserve_fast_path() {
    let src = fixture(PNG_RGB);
    let out = scratch("preserve_fast_path.png");
    let report = convert(request(InputFormat::Png, &src, &out, png_encode())).unwrap();
    assert!(!has_kind(&report, "GradeOps"));
    assert_eq!(
        report
            .render
            .nodes
            .iter()
            .map(|n| n.kind)
            .collect::<Vec<_>>(),
        vec!["DecodeFile", "SourceMetadata", "EncodeFile"]
    );
    let a = decoded(&src, InputFormat::Png);
    let b = decoded(&out, InputFormat::Png);
    assert_eq!(a.data, b.data, "Preserve must be byte-identical");
}

#[test]
fn the_loss_report_says_what_each_path_actually_cost() {
    let src16 = fixture(PNG_16BIT);
    let src8 = fixture(PNG_RGB);
    let small = Resize::Exact {
        width: 300,
        height: 200,
    };

    // 16 → 8 in linear light: one float pass, one rounding, narrowed.
    let r = convert(ConvertRequest {
        resize: small,
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        ..request(
            InputFormat::Png,
            &src16,
            &scratch("loss_a.png"),
            png_encode(),
        )
    })
    .unwrap();
    assert!(
        sink_detail(&r).starts_with("png 300×200×3 Eight"),
        "{}",
        sink_detail(&r)
    );
    assert!(has_kind(&r, "DecodeFile") && has_kind(&r, "Resample") && has_kind(&r, "EncodeFile"));
    let info = probe(Source::Path(scratch("loss_a.png"))).unwrap();
    assert_eq!(
        (info.depth, info.channels, info.width, info.height),
        (Depth::Eight, 3, 300, 200)
    );

    // Resize then a colour transform: the graph has both nodes, one sink.
    let r = convert(ConvertRequest {
        resize: small,
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: true,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        ..request(
            InputFormat::Png,
            &src8,
            &scratch("loss_b.png"),
            png_encode(),
        )
    })
    .unwrap();
    assert!(has_kind(&r, "Resample") && has_kind(&r, "EncodeFile"));
    assert_eq!(
        probe(Source::Path(scratch("loss_b.png"))).unwrap().depth,
        Depth::Eight
    );

    // A lossy, subsampled encoder says so; the RGBA source drops its alpha
    // for JPEG (three channels in the sink).
    let r = convert(ConvertRequest {
        resize: small,
        pixel: PixelSpec {
            depth: None,
            channels: Some(3),
        },
        ..request(
            InputFormat::Png,
            &src8,
            &scratch("loss_c.jpg"),
            Encode::Jpeg {
                quality: 80,
                subsampling: Subsampling::Quarter,
                optimize: true,
                gain_map: None,
            },
        )
    })
    .unwrap();
    assert!(
        sink_detail(&r).starts_with("jpeg 300×200×3 Eight"),
        "{}",
        sink_detail(&r)
    );
    assert_eq!(
        probe(Source::Path(scratch("loss_c.jpg"))).unwrap().input,
        InputFormat::Jpeg
    );

    // A bitstream copy is exact and says so.
    let r = transcode(request(
        InputFormat::Jpeg,
        &fixture(JPEG),
        &scratch("loss_d.jxl"),
        Encode::JxlJpegRepack {
            effort: 5,
            threads: 4,
        },
    ))
    .unwrap();
    assert_eq!(
        r.loss,
        LossReport {
            source_bits: 8,
            output_bits: 8,
            quantisations: 0,
            dither: Dither::None,
            single_float_pass: false,
            resampled: false,
            warps: 0,
            channels_changed: false,
            depth_narrowed: false,
            colour_transformed: false,
            graded: false,
            lossy_encoder: false,
            chroma_subsampled: false,
            synthesised: false,
        }
    );

    // RGB -> grey is not a graph channel step; it is refused by field.
    let err = convert(ConvertRequest {
        resize: small,
        pixel: PixelSpec {
            depth: None,
            channels: Some(1),
        },
        ..request(
            InputFormat::Png,
            &src8,
            &scratch("loss_e.png"),
            png_encode(),
        )
    })
    .unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "pixel.channels"),
        "{err:?}"
    );
}
#[test]
fn a_sixteen_bit_source_graded_down_to_eight_bits_is_quantised_exactly_once() {
    let src = write_gradient_png("gradient16.png", 256, 256, 65535);
    let gamma = Curves {
        master: Some(Curve {
            points: vec![
                CurvePoint { x: 0.0, y: 0.0 },
                CurvePoint { x: 0.25, y: 0.4 },
                CurvePoint { x: 1.0, y: 1.0 },
            ],
        }),
        red: None,
        green: None,
        blue: None,
        luma_vs_saturation: None,
        hue_vs_saturation: None,
        hue_vs_hue: None,
        hue_vs_luma: None,
        saturation_vs_saturation: None,
        refine_saturation: None,
    };
    let grade = one(srgb_stage(vec![GradeOp::Curves(gamma.clone())]));

    // One request: grade and narrow together.
    let one_pass = scratch("quant_one_pass.png");
    let report = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        grade: grade.clone(),
        ..request(InputFormat::Png, &src, &one_pass, png_encode())
    })
    .unwrap();
    assert_eq!(
        sink_detail(&report).split(',').next().unwrap(),
        "png 256×256×3 Eight"
    );
    assert!(has_kind(&report, "GradeOps") && has_kind(&report, "EncodeFile"));

    // Two requests: grade to 16 bits, then narrow to 8 — the pixels round twice.
    let mid = scratch("quant_mid16.png");
    let two_pass = scratch("quant_two_pass.png");
    convert(ConvertRequest {
        grade,
        ..request(InputFormat::Png, &src, &mid, png_encode())
    })
    .unwrap();
    let second = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        ..request(InputFormat::Png, &mid, &two_pass, png_encode())
    })
    .unwrap();
    assert_eq!(
        sink_detail(&second).split(',').next().unwrap(),
        "png 256×256×3 Eight",
        "the narrowing itself is one rounding at the sink"
    );
    assert_eq!(
        probe(Source::Path(mid.clone())).unwrap().depth,
        Depth::Sixteen
    );

    // The reference, in f64, from the same curve on the same input. The sRGB
    // stage's own round trip is the identity to well below one 16-bit step.
    let reference: Vec<f64> = {
        let points = gamma.master.as_ref().unwrap();
        let eval = |x: f64| -> f64 {
            // Fritsch–Carlson on three points reduces to the engine's exact
            // construction; re-derive it here independently in f64.
            let xs: Vec<f64> = points.points.iter().map(|p| p.x as f64).collect();
            let ys: Vec<f64> = points.points.iter().map(|p| p.y as f64).collect();
            let d: Vec<f64> = (0..2)
                .map(|k| (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k]))
                .collect();
            let mut m = [
                d[0],
                if d[0] * d[1] <= 0.0 {
                    0.0
                } else {
                    (d[0] + d[1]) / 2.0
                },
                d[1],
            ];
            for k in 0..2 {
                let a = m[k] / d[k];
                let b = m[k + 1] / d[k];
                let r = a * a + b * b;
                if r > 9.0 {
                    let t = 3.0 / r.sqrt();
                    m[k] = t * a * d[k];
                    m[k + 1] = t * b * d[k];
                }
            }
            let k = if x < xs[1] { 0 } else { 1 };
            let h = xs[k + 1] - xs[k];
            let t = (x - xs[k]) / h;
            let (t2, t3) = (t * t, t * t * t);
            (2.0 * t3 - 3.0 * t2 + 1.0) * ys[k]
                + (t3 - 2.0 * t2 + t) * h * m[k]
                + (-2.0 * t3 + 3.0 * t2) * ys[k + 1]
                + (t3 - t2) * h * m[k + 1]
        };
        (0..256u32)
            .map(|x| eval(x as f64 * 65535.0 / 255.0 / 65535.0) * 255.0)
            .collect()
    };
    let a = decoded(&one_pass, InputFormat::Png);
    let b = decoded(&two_pass, InputFormat::Png);
    let error = |img: &Image| -> (f64, usize) {
        let mut sum = 0.0;
        let mut misrounded = 0;
        for (i, px) in img.data.as_chunks::<3>().0.iter().enumerate() {
            let x = i % 256;
            let want = reference[x];
            let got = px[0] as f64;
            sum += (got - want).abs();
            if (got - want).abs() > 0.5 + 1e-3 {
                misrounded += 1;
            }
        }
        (sum / (img.data.len() / 3) as f64, misrounded)
    };
    let (mae_one, mis_one) = error(&a);
    let (mae_two, mis_two) = error(&b);
    eprintln!(
        "one pass: MAE {mae_one:.5}, {mis_one} misrounded; two passes: MAE {mae_two:.5}, {mis_two} misrounded"
    );
    assert!(
        mae_one <= mae_two + 1e-9,
        "one rounding must not be worse than two: {mae_one} vs {mae_two}"
    );
    assert!(mis_one <= mis_two);
    assert!(
        mae_one < 0.6,
        "the single rounding is within its own half step on average"
    );
}

#[test]
fn dithering_removes_the_banding_a_flat_gradient_would_otherwise_show() {
    // A 16-bit ramp that spans only four 8-bit code values across 512 pixels:
    // undithered, every row is four runs of 128 identical values.
    let src = write_gradient_png("shallow16.png", 512, 8, 4 * 257);
    let identity = one(linear_stage(vec![GradeOp::Primary(Primary::IDENTITY)]));
    let eight = PixelSpec {
        depth: Some(Depth::Eight),
        channels: None,
    };
    let longest_run = |img: &Image| -> usize {
        let w = img.width as usize;
        let mut longest = 0;
        for row in img.data.chunks_exact(w * 3) {
            let mut run = 1;
            for x in 1..w {
                if row[x * 3] == row[(x - 1) * 3] {
                    run += 1;
                    longest = longest.max(run);
                } else {
                    run = 1;
                }
            }
        }
        longest
    };

    let plain = scratch("banding_plain.png");
    let r = convert(ConvertRequest {
        pixel: eight,
        grade: identity.clone(),
        ..request(InputFormat::Png, &src, &plain, png_encode())
    })
    .unwrap();
    assert!(has_kind(&r, "EncodeFile"));
    let banded = longest_run(&decoded(&plain, InputFormat::Png));
    assert!(
        banded >= 120,
        "the undithered ramp should band in runs of ~128: {banded}"
    );

    let dithered = scratch("banding_dithered.png");
    let r = convert(ConvertRequest {
        pixel: eight,
        grade: identity,
        dither: Dither::TriangularNoise { seed: 0x5EED },
        ..request(InputFormat::Png, &src, &dithered, png_encode())
    })
    .unwrap();
    assert_eq!(
        sink_detail(&r).split(',').next().unwrap(),
        "png 512×8×3 Eight"
    );
    let img = decoded(&dithered, InputFormat::Png);
    let smooth = longest_run(&img);
    assert!(
        smooth * 4 <= banded,
        "dither must collapse the longest run at least 4×: {banded} → {smooth}"
    );
    // …and it is reproducible.
    let again = scratch("banding_dithered_again.png");
    convert(ConvertRequest {
        pixel: eight,
        grade: one(linear_stage(vec![GradeOp::Primary(Primary::IDENTITY)])),
        dither: Dither::TriangularNoise { seed: 0x5EED },
        ..request(InputFormat::Png, &src, &again, png_encode())
    })
    .unwrap();
    assert_eq!(img.data, decoded(&again, InputFormat::Png).data);
}

#[test]
fn dither_without_a_float_path_is_refused_rather_than_ignored() {
    let src = fixture(PNG_16BIT);
    let err = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        dither: Dither::TriangularNoise { seed: 3 },
        ..request(InputFormat::Png, &src, &scratch("never.png"), png_encode())
    })
    .unwrap_err();
    match err {
        PixlError::InvalidRequest { field, detail } => {
            assert_eq!(field, "dither");
            assert!(detail.contains("Dither::None"), "{detail}");
        }
        other => panic!("expected InvalidRequest dither, got {other:?}"),
    }
}

// ── The consumer op set, end to end ───────────────────────────────────────────

#[test]
fn a_full_consumer_look_runs_every_operation_and_reports_each_line() {
    let src = fixture(JPEG);
    let out = scratch("consumer_look.jpg");
    let mut bands = HslBands {
        red: BandAdjust::IDENTITY,
        orange: BandAdjust::IDENTITY,
        yellow: BandAdjust::IDENTITY,
        green: BandAdjust::IDENTITY,
        aqua: BandAdjust::IDENTITY,
        blue: BandAdjust::IDENTITY,
        purple: BandAdjust::IDENTITY,
        magenta: BandAdjust::IDENTITY,
        smoothing: None,
    };
    bands.blue.saturation = 0.3;
    bands.blue.luminance = -0.1;
    bands.orange.hue = -5.0;
    let grade = layers(vec![
        linear_stage(vec![
            GradeOp::WhiteBalance(WhiteBalance {
                temperature_kelvin: 5600.0,
                tint: 0.003,
            }),
            GradeOp::Primary(primary(|p| p.exposure = 0.2)),
        ]),
        srgb_stage(vec![
            GradeOp::Tone(Tone {
                highlights: -0.4,
                shadows: 0.3,
                whites: 0.1,
                blacks: -0.1,
                smoothing: None,
                base: None,
            }),
            GradeOp::Curves(Curves {
                master: Some(Curve {
                    points: vec![
                        CurvePoint { x: 0.0, y: 0.02 },
                        CurvePoint { x: 0.3, y: 0.25 },
                        CurvePoint { x: 0.7, y: 0.75 },
                        CurvePoint { x: 1.0, y: 0.98 },
                    ],
                }),
                red: None,
                green: None,
                blue: None,
                luma_vs_saturation: Some(Curve {
                    points: vec![
                        CurvePoint { x: 0.0, y: 0.8 },
                        CurvePoint { x: 0.5, y: 1.1 },
                        CurvePoint { x: 1.0, y: 0.9 },
                    ],
                }),
                hue_vs_saturation: None,
                hue_vs_hue: None,
                hue_vs_luma: None,
                saturation_vs_saturation: None,
                refine_saturation: None,
            }),
            GradeOp::HslBands(bands),
            GradeOp::Vibrance(Vibrance {
                amount: 0.4,
                skin_protection: 0.8,
                smoothing: None,
            }),
            GradeOp::Cdl(Cdl {
                slope: Rgb {
                    r: 1.02,
                    g: 1.0,
                    b: 0.98,
                },
                offset: Rgb::ZERO,
                power: Rgb::ONE,
                saturation: 1.05,
            }),
            GradeOp::Lut {
                lut: LutRef::Cube(to_cube_text(&identity_3d(9))),
                amount: 0.5,
                out_of_domain: OutOfDomain::Clamp,
            },
        ]),
    ]);
    let report = convert(ConvertRequest {
        resize: Resize::Exact {
            width: 900,
            height: 600,
        },
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::Srgb,
            intent: RenderingIntent::Perceptual,
            black_point_compensation: true,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        grade,
        dither: Dither::TriangularNoise { seed: 1 },
        ..request(
            InputFormat::Jpeg,
            &src,
            &out,
            Encode::Jpeg {
                quality: 92,
                subsampling: Subsampling::Quarter,
                optimize: true,
                gain_map: None,
            },
        )
    })
    .unwrap();
    // Two stages lower to two GradeOps nodes on one plain layer.
    assert_eq!(
        report
            .render
            .nodes
            .iter()
            .filter(|n| n.kind == "GradeOps")
            .count(),
        2
    );
    assert!(!has_kind(&report, "LayerMix"));
    assert_eq!(
        sink_detail(&report).split(',').next().unwrap(),
        "jpeg 900×600×3 Eight"
    );
    let info = probe(Source::Path(out.clone())).unwrap();
    assert_eq!((info.width, info.height, info.channels), (900, 600, 3));
    let img = decoded(&out, InputFormat::Jpeg);
    assert_eq!((img.width, img.height, img.channels), (900, 600, 3));
}

#[test]
fn a_white_balance_warms_a_neutral_grey_when_told_the_light_was_blue() {
    let src = write_gradient_png("grey16.png", 64, 8, 40000);
    let out = scratch("warmed.png");
    convert(ConvertRequest {
        grade: one(linear_stage(vec![GradeOp::WhiteBalance(WhiteBalance {
            temperature_kelvin: 9000.0,
            tint: 0.0,
        })])),
        ..request(InputFormat::Png, &src, &out, png_encode())
    })
    .unwrap();
    let img = decoded(&out, InputFormat::Png);
    let px = img.as_u16();
    // The rightmost pixel of the top row: a bright grey, now warm.
    let i = 63 * 3;
    assert!(
        px[i] > px[i + 2] + 500,
        "red {} should exceed blue {}",
        px[i],
        px[i + 2]
    );
}

#[test]
fn a_preset_loaded_from_json_grades_exactly_like_the_struct_it_came_from() {
    let src = fixture(PNG_RGB);
    let grade = Grade {
        layers: vec![layer(vec![srgb_stage(vec![GradeOp::Primary(primary(
            |p| {
                p.contrast = 1.2;
                p.contrast_pivot = 0.435;
                p.saturation = 1.15;
            },
        ))])])],
    };
    let text = serde_json::to_string(&grade).unwrap();
    let from_json = serde_json::from_str::<Grade>(&text).unwrap();
    let a = scratch("preset_struct.png");
    let b = scratch("preset_json.png");
    convert(ConvertRequest {
        grade: Some(grade),
        ..request(InputFormat::Png, &src, &a, png_encode())
    })
    .unwrap();
    convert(ConvertRequest {
        grade: Some(from_json),
        ..request(InputFormat::Png, &src, &b, png_encode())
    })
    .unwrap();
    assert_eq!(
        decoded(&a, InputFormat::Png).data,
        decoded(&b, InputFormat::Png).data
    );
}

// ── Noise reduction ──────────────────────────────────────────────────────────

/// A `crop_w × crop_h` window from the centre of the photograph fixture,
/// written as an 8-bit RGB PNG twice: clean, and with deterministic Gaussian
/// noise of `sigma` code values added. Returns both paths and the clean crop.
/// A crop of a real photograph, because a graphic with large pure-black and
/// pure-white areas clips the added noise one-sided, and that bias is not
/// noise.
fn write_clean_and_noisy_png(
    name: &str,
    origin: (u32, u32),
    crop_w: u32,
    crop_h: u32,
    sigma: f32,
) -> (String, String, Image) {
    let src = decoded(&fixture(JPEG), InputFormat::Jpeg);
    assert_eq!((src.depth, src.channels), (Depth::Eight, 3));
    let (x0, y0) = origin;
    assert!(x0 + crop_w <= src.width && y0 + crop_h <= src.height);
    let mut clean = Vec::with_capacity(crop_w as usize * crop_h as usize * 3);
    for y in y0..y0 + crop_h {
        let row = (y * src.width + x0) as usize * 3;
        clean.extend_from_slice(&src.data[row..row + crop_w as usize * 3]);
    }
    // Box–Muller over an LCG: the same noise every run.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    };
    let noisy: Vec<u8> = clean
        .iter()
        .map(|&v| {
            let g = (-2.0 * uniform().max(1e-7).ln()).sqrt()
                * (2.0 * std::f32::consts::PI * uniform()).cos();
            (v as f32 + sigma * g).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    let image = |data: Vec<u8>| Image {
        width: crop_w,
        height: crop_h,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    };
    let write = |suffix: &str, img: &Image| {
        let path = scratch(&format!("{name}_{suffix}.png"));
        std::fs::write(&path, encode_png(img)).unwrap();
        path
    };
    let clean = image(clean);
    let noisy_path = write("noisy", &image(noisy));
    let clean_path = write("clean", &clean);
    (clean_path, noisy_path, clean)
}

/// Run the denoise op on a PNG and return the output path and graph report.
fn denoise_png(source: &str, out_name: &str, op: Denoise) -> (String, ConvertGraphReport) {
    let out = scratch(out_name);
    let report = convert(ConvertRequest {
        grade: one(srgb_stage(vec![GradeOp::Denoise(op)])),
        ..request(InputFormat::Png, source, &out, png_encode())
    })
    .unwrap();
    (out, report)
}

/// Mean absolute difference of BT.709 luma between two 8-bit RGB buffers.
fn mean_abs_luma_diff(a: &[u8], b: &[u8]) -> f64 {
    let luma = |px: &[u8]| 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
    a.as_chunks::<3>()
        .0
        .iter()
        .zip(b.as_chunks::<3>().0)
        .map(|(x, y)| (luma(x) - luma(y)).abs())
        .sum::<f64>()
        / (a.len() / 3) as f64
}

#[test]
fn noise_reduction_removes_most_of_the_noise_it_measures_and_reports_the_level() {
    // A sky-dominated window of the photograph: mostly flat, with a pole,
    // wires and branches so there is structure to keep. Foliage at full
    // resolution has texture at the amplitude of the noise, which no
    // magnitude threshold can separate; that is the detail slider's job, not
    // this test's.
    let sigma = 8.0f32;
    let (clean_path, noisy_path, clean) =
        write_clean_and_noisy_png("nr", (2100, 0), 1600, 640, sigma);
    let noisy_img = decoded(&noisy_path, InputFormat::Png);
    let before = mean_abs_diff(&noisy_img.data, &clean.data);
    assert!(before > 5.0, "the noise was not added: {before}");

    let op = Denoise {
        luminance: 1.0,
        luminance_detail: 0.5,
        color: 1.0,
        color_detail: 0.5,
        reach: 0.05, // 50 px of 1000: five levels
    };
    let (_, clean_report) = denoise_png(&clean_path, "nr_clean_out.png", op);
    let (out, report) = denoise_png(&noisy_path, "nr_noisy_out.png", op);
    assert!(has_kind(&clean_report, "GradeOps") && has_kind(&report, "GradeOps"));

    let denoised = decoded(&out, InputFormat::Png);
    let after = mean_abs_diff(&denoised.data, &clean.data);
    assert!(
        after < before * 0.5,
        "noise reduction left {after:.2} of {before:.2} code values"
    );
    assert_eq!(
        sink_detail(&report).split(',').next().unwrap(),
        "png 1600×640×3 Eight"
    );

    // The luminance half on its own: independent per-channel noise is as
    // much chroma as luminance, so the per-channel error barely moves (the
    // residual chroma noise is as large as the noise was), but the
    // luminance error is what it removes, and that must drop.
    let (out, _) = denoise_png(
        &noisy_path,
        "nr_luma_only.png",
        Denoise {
            luminance: 1.0,
            luminance_detail: 0.5,
            color: 0.0,
            color_detail: 0.5,
            reach: 0.05,
        },
    );
    let luma_only = decoded(&out, InputFormat::Png);
    let luma_before = mean_abs_luma_diff(&noisy_img.data, &clean.data);
    let luma_after = mean_abs_luma_diff(&luma_only.data, &clean.data);
    assert!(
        luma_after < luma_before * 0.6,
        "luminance noise reduction left {luma_after:.2} of {luma_before:.2}"
    );
    // And it left every pixel's chroma differences where they were — except
    // where a channel sits at 0 or 255 and the shared luminance delta had
    // nowhere to go, which is the 8-bit encoding clipping, not the op.
    let unclipped = |px: &[u8]| px.iter().all(|&c| c > 0 && c < 255);
    for (p, q) in luma_only
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .zip(noisy_img.data.as_chunks::<3>().0)
        .filter(|(p, q)| unclipped(*p) && unclipped(*q))
    {
        let (dp, dq) = (p[0] as i32 - p[2] as i32, q[0] as i32 - q[2] as i32);
        assert!((dp - dq).abs() <= 2, "chroma moved: {p:?} vs {q:?}");
    }
}

#[test]
fn noise_reduction_with_both_halves_off_is_refused_before_any_pixel_is_read() {
    let out = scratch("denoise_noop.png");
    let err = convert(ConvertRequest {
        grade: one(srgb_stage(vec![GradeOp::Denoise(Denoise {
            luminance: 0.0,
            luminance_detail: 0.5,
            color: 0.0,
            color_detail: 0.5,
            reach: 0.25,
        })])),
        ..request(
            InputFormat::Png,
            "/nonexistent/never-read.png",
            &out,
            png_encode(),
        )
    })
    .unwrap_err();
    match err {
        PixlError::InvalidRequest { field, .. } => {
            assert_eq!(field, "grade.layers[0].stages[0].ops[0]")
        }
        other => panic!("expected InvalidRequest, got {other:?}"),
    }
}

// ── Threads ──────────────────────────────────────────────────────────────────

/// Every operation the executor runs, two masks, a keyed group, a spatial
/// group, and blends other than `Normal` in both kinds of space.
fn every_operation() -> Grade {
    let mut look = identity_3d(17);
    for (i, v) in look.table.iter_mut().enumerate() {
        // A warm, slightly crushed look: enough to move every sample.
        *v = match i % 3 {
            0 => v.powf(0.9),
            1 => *v * 0.97,
            _ => v.powf(1.15) * 0.92,
        };
    }
    let rect = |x0: f32, y0: f32, x1: f32, y1: f32| Polygon {
        contours: vec![Contour {
            points: vec![
                Point { x: x0, y: y0 },
                Point { x: x1, y: y0 },
                Point { x: x1, y: y1 },
                Point { x: x0, y: y1 },
            ],
        }],
        fill_rule: FillRule::NonZero,
    };
    let feathered = |shape: MaskShape| MaskComponent {
        shape,
        mode: MaskMode::Add,
        opacity: 1.0,
        invert: false,
        feather: Feather {
            radius: 0.02,
            edge: FeatherEdge::Extend,
        },
        refine: None,
        smooth: 0.0,
        contrast: 0.0,
        shift: 0.0,
    };
    let band = |centre: f32, width: f32, softness: f32| KeyBand {
        centre,
        width,
        softness,
    };
    let curve = |points: &[(f32, f32)]| Curve {
        points: points.iter().map(|&(x, y)| CurvePoint { x, y }).collect(),
    };
    let base = GradeLayer {
        name: "base".into(),
        enabled: true,
        opacity: 1.0,
        mask: None,
        blend: Blend::NORMAL,
        stages: vec![
            linear_stage(vec![
                GradeOp::WhiteBalance(WhiteBalance {
                    temperature_kelvin: 6100.0,
                    tint: 0.004,
                }),
                GradeOp::Primary(primary(|p| {
                    p.exposure = 0.2;
                    p.lift = Rgb {
                        r: 0.01,
                        g: 0.0,
                        b: -0.01,
                    };
                    p.hue_shift = 4.0;
                })),
                GradeOp::Denoise(Denoise {
                    luminance: 0.5,
                    luminance_detail: 0.4,
                    color: 0.7,
                    color_detail: 0.5,
                    reach: 0.045, // 60 px of 1344: five levels
                }),
            ]),
            srgb_stage(vec![
                GradeOp::Tone(Tone {
                    highlights: -0.35,
                    shadows: 0.25,
                    whites: 0.05,
                    blacks: -0.1,
                    smoothing: None,
                    base: None,
                }),
                GradeOp::Curves(Curves {
                    master: Some(curve(&[(0.0, 0.02), (0.5, 0.55), (1.0, 0.98)])),
                    red: Some(curve(&[(0.0, 0.0), (0.6, 0.63), (1.0, 1.0)])),
                    green: None,
                    blue: None,
                    luma_vs_saturation: Some(curve(&[(0.0, 1.0), (1.0, 0.8)])),
                    hue_vs_saturation: Some(curve(&[(0.0, 1.1), (0.6, 1.3), (1.0, 1.1)])),
                    hue_vs_hue: Some(curve(&[(0.0, 0.0), (0.5, 5.0), (1.0, 0.0)])),
                    hue_vs_luma: None,
                    saturation_vs_saturation: None,
                    refine_saturation: None,
                }),
                GradeOp::HslBands(HslBands {
                    blue: BandAdjust {
                        hue: -8.0,
                        saturation: 0.3,
                        luminance: -0.1,
                    },
                    orange: BandAdjust {
                        hue: 3.0,
                        saturation: -0.1,
                        luminance: 0.05,
                    },
                    red: BandAdjust::IDENTITY,
                    yellow: BandAdjust::IDENTITY,
                    green: BandAdjust::IDENTITY,
                    aqua: BandAdjust::IDENTITY,
                    purple: BandAdjust::IDENTITY,
                    magenta: BandAdjust::IDENTITY,
                    smoothing: None,
                }),
                GradeOp::Vibrance(Vibrance {
                    amount: 0.4,
                    skin_protection: 0.8,
                    smoothing: None,
                }),
                GradeOp::Cdl(Cdl {
                    slope: Rgb {
                        r: 1.05,
                        g: 1.0,
                        b: 0.95,
                    },
                    offset: Rgb {
                        r: 0.0,
                        g: 0.01,
                        b: -0.02,
                    },
                    power: Rgb {
                        r: 1.0,
                        g: 1.1,
                        b: 0.95,
                    },
                    saturation: 1.1,
                }),
                GradeOp::Qualifier {
                    key: HslKey {
                        hue: Some(band(215.0, 50.0, 25.0)),
                        saturation: Some(band(0.5, 0.8, 0.2)),
                        luma: None,
                        blur_radius: 3,
                        invert: false,
                    },
                    correction: primary(|p| p.saturation = 1.3),
                    smoothing: None,
                },
                GradeOp::Lut {
                    lut: LutRef::Cube(to_cube_text(&look)),
                    amount: 0.7,
                    out_of_domain: OutOfDomain::Clamp,
                },
                GradeOp::ChannelMixer(ChannelMixer {
                    red: Rgb {
                        r: 0.95,
                        g: 0.05,
                        b: 0.0,
                    },
                    ..ChannelMixer::IDENTITY
                }),
                // A keyed, pointwise group: cropped to its mask.
                GradeOp::Masked {
                    mask: Mask {
                        components: vec![feathered(MaskShape::Range(HslKey {
                            hue: None,
                            saturation: None,
                            luma: Some(band(0.8, 0.3, 0.1)),
                            blur_radius: 0,
                            invert: false,
                        }))],
                        edge: None,
                        invert: false,
                        space: Some(GradeSpace::Encoded {
                            space: ColorSpaceRef::Srgb,
                            intent: RenderingIntent::RelativeColorimetric,
                            black_point_compensation: false,
                        }),
                    },
                    opacity: 0.8,
                    ops: vec![GradeOp::Primary(primary(|p| p.exposure = -0.3))],
                },
                // A spatial group: run over the whole frame.
                GradeOp::Masked {
                    mask: Mask {
                        components: vec![feathered(MaskShape::Polygon(rect(0.1, 0.2, 0.6, 0.9)))],
                        edge: None,
                        invert: false,
                        space: None,
                    },
                    opacity: 1.0,
                    ops: vec![GradeOp::Denoise(Denoise {
                        luminance: 1.0,
                        luminance_detail: 0.2,
                        color: 0.0,
                        color_detail: 0.5,
                        reach: 0.045,
                    })],
                },
            ]),
        ],
    };
    let multiply = GradeLayer {
        name: "multiply".into(),
        enabled: true,
        opacity: 0.7,
        mask: Some(Mask {
            components: vec![feathered(MaskShape::Polygon(rect(0.3, 0.0, 1.0, 0.7)))],
            edge: None,
            invert: false,
            space: None,
        }),
        blend: Blend {
            mode: BlendMode::Multiply,
            space: GradeSpace::Encoded {
                space: ColorSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
        },
        stages: vec![srgb_stage(vec![GradeOp::Primary(primary(|p| {
            p.gain = Rgb {
                r: 0.9,
                g: 0.8,
                b: 0.85,
            }
        }))])],
    };
    let add = GradeLayer {
        name: "add".into(),
        enabled: true,
        opacity: 0.3,
        mask: None,
        blend: Blend {
            mode: BlendMode::Add,
            space: GradeSpace::LinearWorking,
        },
        stages: vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
            p.exposure = -2.0
        }))])],
    };
    Grade {
        layers: vec![base, multiply, add],
    }
}

#[test]
fn a_grade_is_byte_identical_whatever_the_thread_count() {
    let source = fixture(PNG_RGB);
    let run = |threads: u32, depth: Depth, dither: Dither, color: ColorPolicy| {
        let report = convert(ConvertRequest {
            sink: Sink::Bytes,
            pixel: PixelSpec {
                depth: Some(depth),
                channels: None,
            },
            color,
            grade: Some(every_operation()),
            dither,
            threads,
            limits: None,
            ..request(InputFormat::Png, &source, "", png_encode())
        })
        .unwrap_or_else(|e| panic!("{threads} threads: {e}"));
        // The pixels, not the file: a converted output embeds a profile
        // Little CMS stamps with the time it was built.
        let facts: Vec<(
            String,
            Option<pixl_engine::graph::Rect>,
            bool,
            Option<String>,
        )> = report
            .render
            .nodes
            .iter()
            .map(|n| (n.kind.to_string(), n.rect, n.exact, n.detail.clone()))
            .collect();
        let pixels = decode_png_bytes(&written_bytes(&report)).data;
        (pixels, facts)
    };
    for (depth, dither, color) in [
        (
            Depth::Eight,
            Dither::None,
            ColorPolicy::ConvertTo {
                to: ColorSpaceRef::DisplayP3,
                intent: RenderingIntent::Perceptual,
                black_point_compensation: true,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
        ),
        (
            Depth::Sixteen,
            Dither::TriangularNoise { seed: 11 },
            ColorPolicy::Preserve,
        ),
    ] {
        let (one, one_report) = run(1, depth, dither, color.clone());
        let (seven, seven_report) = run(7, depth, dither, color.clone());
        assert!(
            one == seven,
            "{depth:?} output differs between 1 and 7 threads"
        );
        // Every node's report facts too — planned rects, exactness and detail.
        assert_eq!(one_report, seven_report);
        assert!(one_report.iter().any(|(k, ..)| k == "GradeOps"));
        assert!(one_report.iter().any(|(k, ..)| k == "LayerMix"));
    }
}

/// A 16-bit RGBA PNG whose alpha varies, so premultiplication and the alpha
/// helpers do real work.
fn write_rgba_with_alpha(name: &str, width: u32, height: u32) -> String {
    let mut data = Vec::with_capacity(width as usize * height as usize * 8);
    for y in 0..height {
        for x in 0..width {
            let r = (x * 65535 / width.max(1)) as u16;
            let g = (y * 65535 / height.max(1)) as u16;
            let b = ((x * 7 + y * 13) % 997 * 65) as u16;
            let a = (((x / 9 + y / 7) % 5) * 16383) as u16;
            for v in [r, g, b, a] {
                data.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let img = Image {
        width,
        height,
        channels: 4,
        depth: Depth::Sixteen,
        data,
        meta: Meta::default(),
    };
    let path = scratch(name);
    std::fs::write(&path, encode_png(&img)).unwrap();
    path
}

#[test]
fn a_linear_resample_with_alpha_is_byte_identical_whatever_the_thread_count() {
    let source = write_rgba_with_alpha("threads_rgba.png", 701, 409);
    let lift = Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: 0.3,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    };
    let cases: Vec<(&str, Resize, Resampler, Option<Framing>)> = vec![
        (
            "down",
            Resize::Scale { factor: 0.37 },
            Resampler::Lanczos3,
            None,
        ),
        (
            "up",
            Resize::Scale { factor: 1.6 },
            Resampler::CatmullRom,
            None,
        ),
        (
            "width only",
            Resize::Exact {
                width: 300,
                height: 409,
            },
            Resampler::Bilinear,
            None,
        ),
        (
            "rotated, then down",
            Resize::Exact {
                width: 281,
                height: 164,
            },
            Resampler::Lanczos3,
            Some(Framing {
                orientation: Orientation::Normal,
                rotate_degrees: 3.0,
                rotate_resampler: Resampler::Bilinear,
                transform: None,
                outside: Some(Outside::Refuse),
                crop: Some(CropRect {
                    x: 0.1,
                    y: 0.1,
                    width: 0.8,
                    height: 0.8,
                }),
            }),
        ),
    ];
    for (what, resize, resampler, framing) in cases {
        let run = |threads: u32| {
            let report = convert(ConvertRequest {
                sink: Sink::Bytes,
                metadata: MetadataPolicy::strip_all(),
                resize,
                resampler,
                grade: Some(lift.clone()),
                framing,
                threads,
                limits: None,
                ..request(InputFormat::Png, &source, "", png_encode())
            })
            .unwrap_or_else(|e| panic!("{what} at {threads} threads: {e}"));
            written_bytes(&report)
        };
        let one = run(1);
        assert!(
            one == run(7),
            "{what}: the output depends on the thread count"
        );
        assert!(
            one == run(3),
            "{what}: the output depends on the thread count"
        );
    }
}

// ── A LUT outside its domain ─────────────────────────────────────────────────

/// A PQ master lifted a stop, then a `0..=1` look applied in an sRGB stage of
/// the HDR pipeline, where everything above white is headroom: `Clamp` gives
/// it the table's white and flattens it, `ScaleHeadroom` keeps it.
#[test]
fn scale_headroom_keeps_an_hdr_masters_highlights_through_a_lut() {
    // A gentle look: every channel through x^0.9, as a 17-point cube.
    let size = 17;
    let mut text = format!("LUT_3D_SIZE {size}\n");
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                let f = |i: usize| (i as f32 / (size - 1) as f32).powf(0.9);
                text.push_str(&format!("{} {} {}\n", f(r), f(g), f(b)));
            }
        }
    }
    let render = |name: &str, lut: Option<OutOfDomain>| {
        let mut stages = vec![linear_stage(vec![GradeOp::Primary(Primary {
            exposure: 1.0,
            ..Primary::IDENTITY
        })])];
        if let Some(out_of_domain) = lut {
            stages.push(srgb_stage(vec![GradeOp::Lut {
                lut: LutRef::Cube(text.clone()),
                amount: 1.0,
                out_of_domain,
            }]));
        }
        let out = scratch(name);
        convert(ConvertRequest {
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: Some(3),
            },
            grade: layers(stages),
            hdr: Some(HdrWorking {
                reference_white_nits: HDR_WHITE,
                peak_nits: 1000.0,
                limit: HdrLimit::Clip,
            }),
            ..request(InputFormat::Heif, &fixture(PQ), &out, png_encode())
        })
        .unwrap_or_else(|e| panic!("{name}: {e:?}"))
    };
    let max_cll = |r: &ConvertGraphReport| {
        probe(Source::Bytes(written_bytes(r)))
            .unwrap()
            .peak_nits
            .expect("the sink states MaxCLL")
    };

    let lifted = render("lut_hdr_none.png", None);
    let clamp = render("lut_hdr_clamp.png", Some(OutOfDomain::Clamp));
    let scaled = render("lut_hdr_scaled.png", Some(OutOfDomain::ScaleHeadroom));
    let extended = render("lut_hdr_extended.png", Some(OutOfDomain::ExtendSlope));

    // The lift puts the master's white a stop up, into the headroom.
    assert!(
        (max_cll(&lifted) - 2.0 * HDR_WHITE).abs() < 3.0,
        "{}",
        max_cll(&lifted)
    );
    // Clamped, nothing passes the table's white.
    assert!(
        max_cll(&clamp) <= HDR_WHITE + 1.0,
        "clamp: {}",
        max_cll(&clamp)
    );
    // Scaled, the headroom survives: x^0.9 at the scaled pixel, times the
    // scale, keeps the brightest pixel within a few percent of the lift.
    let kept = max_cll(&scaled) / max_cll(&lifted);
    assert!(
        kept > 0.95 && kept < 1.05,
        "scale headroom kept {kept:.3} of it"
    );
    // Extended, it runs on along the cube's last slope: above white too.
    assert!(
        max_cll(&extended) > 1.5 * HDR_WHITE,
        "extend: {}",
        max_cll(&extended)
    );
    for r in [&clamp, &scaled, &extended] {
        assert!(has_kind(r, "GradeOps"));
    }
}

#[test]
fn scale_headroom_on_a_table_whose_domain_stops_below_zero_is_refused_by_name() {
    let src = fixture(PNG_RGB);
    let err = convert(ConvertRequest {
        grade: one(srgb_stage(vec![GradeOp::Lut {
            lut: LutRef::Cube(
                "LUT_1D_SIZE 2\nDOMAIN_MIN -2 -2 -2\nDOMAIN_MAX -1 -1 -1\n0 0 0\n1 1 1\n".into(),
            ),
            amount: 1.0,
            out_of_domain: OutOfDomain::ScaleHeadroom,
        }])),
        ..request(
            InputFormat::Png,
            &src,
            &scratch("lut_never.png"),
            png_encode(),
        )
    })
    .unwrap_err();
    match err {
        PixlError::InvalidRequest { field, .. } => {
            assert!(
                field.starts_with("nodes[") && field.ends_with("].ops[0].out_of_domain"),
                "{field}"
            )
        }
        other => panic!("expected a named refusal, got {other:?}"),
    }
}
