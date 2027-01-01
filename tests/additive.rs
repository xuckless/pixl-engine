//! Additive colour: `GradeOp::AddColour` puts light of a named colour into the
//! picture, and `GradeOp::Fill` hands a layer's blend (or a masked group) a
//! constant colour.
//!
//! The numbers are checked in linear light through the sRGB curve written
//! out here, on 16-bit outputs, so a sample is a value to a few parts in
//! 65 535.

use pixl_engine::graph::Value;
use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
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
                let out = scratch(&format!("sfsfs_srgb_{}.png", env!("CARGO_CRATE_NAME")));
                std::fs::write(&out, bytes).unwrap();
                out
            })
            .clone();
    }
    path.to_string_lossy().into_owned()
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

fn request(source: &str, sink: &str) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Path(sink.to_string()),
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        encode: png_encode(),
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Preserve,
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

fn decoded(path: &str) -> Image {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    decode_png_bytes(&bytes)
}

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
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

fn samples(img: &Image) -> Vec<f64> {
    assert_eq!(img.depth, Depth::Sixteen);
    img.data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes([b[0], b[1]]) as f64 / 65535.0)
        .collect()
}

fn image16(w: u32, h: u32, ch: u8, f: impl Fn(f64, f64) -> [f64; 3]) -> Image {
    let mut data = Vec::with_capacity((w * h * ch as u32 * 2) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = f(x as f64 + 0.5, y as f64 + 0.5);
            for s in &v[..ch as usize] {
                let q = (s.clamp(0.0, 1.0) * 65535.0).round() as u16;
                data.extend_from_slice(&q.to_ne_bytes());
            }
        }
    }
    Image {
        width: w,
        height: h,
        channels: ch,
        depth: Depth::Sixteen,
        data,
        meta: Meta::default(),
    }
}

fn write_png(name: &str, img: &Image) -> String {
    let path = scratch(name);
    std::fs::write(&path, encode_png(img)).unwrap();
    path
}

/// The sRGB curve, both ways.
fn linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn encoded(v: f64) -> f64 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn rgb(r: f32, g: f32, b: f32) -> Rgb {
    Rgb { r, g, b }
}

fn add(colour: Rgb, space: ColourSpaceRef, amount: f32) -> GradeOp {
    GradeOp::AddColour(AddColour {
        colour,
        space,
        amount,
    })
}

fn layer(space: GradeSpace, mask: Option<Mask>, blend: Blend, ops: Vec<GradeOp>) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: "layer".into(),
            enabled: true,
            opacity: 1.0,
            mask,
            blend,
            stages: vec![GradeStage { space, ops }],
        }],
    }
}

fn rectangle_mask(x0: f32, y0: f32, x1: f32, y1: f32, feather: f32) -> Mask {
    Mask {
        components: vec![MaskComponent {
            shape: MaskShape::Polygon(Polygon {
                contours: vec![Contour {
                    points: vec![
                        Point { x: x0, y: y0 },
                        Point { x: x1, y: y0 },
                        Point { x: x1, y: y1 },
                        Point { x: x0, y: y1 },
                    ],
                }],
                fill_rule: FillRule::NonZero,
            }),
            mode: MaskMode::Add,
            opacity: 1.0,
            invert: false,
            feather: Feather {
                radius: feather,
                edge: FeatherEdge::Zero,
            },
            refine: None,
            smooth: 0.0,
            contrast: 0.0,
            shift: 0.0,
        }],
        edge: None,
        invert: false,
        space: None,
    }
}

// ── AddColour ─────────────────────────────────────────────────────────────────

#[test]
fn on_black_in_linear_light_the_output_is_the_colour_times_the_amount() {
    let black = write_png("additive_black.png", &image16(64, 48, 3, |_, _| [0.0; 3]));
    let out = scratch("additive_black_out.png");
    let r = convert(ConvertRequest {
        grade: Some(layer(
            GradeSpace::LinearWorking,
            None,
            Blend::NORMAL,
            vec![add(rgb(1.0, 0.5, 0.25), ColourSpaceRef::LinearSrgb, 0.3)],
        )),
        ..request(&black, &out)
    })
    .unwrap();
    let want = [encoded(0.3), encoded(0.15), encoded(0.075)];
    for px in samples(&decoded(&out)).as_chunks::<3>().0 {
        for (v, w) in px.iter().zip(want) {
            assert!((v - w).abs() < 2.0 / 65535.0, "{px:?} for {want:?}");
        }
    }
    // The output's linear light is the colour times the amount; its luminance
    // is the stated amount times the colour's luminance.
    let px = samples(&decoded(&out));
    let y = 0.2126 * linear(px[0]) + 0.7152 * linear(px[1]) + 0.0722 * linear(px[2]);
    let want_y = 0.3 * (0.2126 * 1.0 + 0.7152 * 0.5 + 0.0722 * 0.25);
    assert!((y - want_y).abs() < 1e-4, "{y} vs {want_y}");
    assert!(r.render.nodes.iter().any(|n| n.kind == "EncodeFile"));
}

#[test]
fn under_a_mask_it_adds_inside_scales_across_the_feather_and_leaves_outside_alone() {
    let src = fixture("sfsfs.png");
    let mask = rectangle_mask(0.3, 0.3, 0.6, 0.7, 0.02);
    let colour = rgb(0.2, 0.1, 0.0);
    let run = |amount: f32, name: &str| {
        let out = scratch(name);
        convert(ConvertRequest {
            grade: Some(layer(
                GradeSpace::LinearWorking,
                Some(mask.clone()),
                Blend::NORMAL,
                vec![add(colour, ColourSpaceRef::LinearSrgb, amount)],
            )),
            ..request(&src, &out)
        })
        .unwrap();
        decoded(&out)
    };
    let (none, some) = (
        run(0.0, "additive_mask_0.png"),
        run(1.0, "additive_mask_1.png"),
    );
    // The mask's own plane, to scale by.
    let plane_out = scratch("additive_mask_plane.png");
    let plane_report = convert(ConvertRequest {
        grade: Some(layer(
            GradeSpace::LinearWorking,
            Some(mask.clone()),
            Blend::NORMAL,
            vec![add(colour, ColourSpaceRef::LinearSrgb, 1.0)],
        )),
        inspect: Some(Inspect::LayerMask { layer: 0 }),
        ..request(&src, &plane_out)
    })
    .unwrap();
    let plane = inspect_plane(&plane_report).data.clone();
    let (a, b) = (samples(&none), samples(&some));
    let ch = none.channels as usize;
    let fw = none.width as usize;
    // The rectangle in pixels, and the feather's reach beyond it: three box
    // passes of round(0.02 × 1344) = 27 px.
    let (x0, x1, y0, y1) = (925usize, 1850usize, 403usize, 941usize);
    let reach = 3 * 27 + 2;
    let (mut inside, mut feather, mut outside) = (0, 0, 0);
    for (p, &w) in plane.iter().enumerate() {
        let w = f64::from(w);
        let at = p * ch;
        let (x, y) = (p % fw, p / fw);
        let beyond = x + reach < x0 || x > x1 + reach || y + reach < y0 || y > y1 + reach;
        if beyond {
            // Bit-identical where the mask cannot reach.
            assert_eq!(
                none.data[at * 2..(at + ch) * 2],
                some.data[at * 2..(at + ch) * 2],
                "pixel ({x}, {y})"
            );
            outside += 1;
            continue;
        }
        if w == 0.0 {
            continue;
        }
        // Where nothing clips, the linear difference is w × amount × c.
        let after: Vec<f64> = (0..3).map(|c| linear(b[at + c])).collect();
        if after.iter().any(|&v| v > 0.98) {
            continue;
        }
        for (c, want) in [0.2f64, 0.1, 0.0].iter().enumerate() {
            let diff = after[c] - linear(a[at + c]);
            assert!(
                (diff - w * want).abs() < 2e-3,
                "pixel {p}, channel {c}: {diff} for {}",
                w * want
            );
        }
        if w > 0.999 {
            inside += 1;
        } else {
            feather += 1;
        }
    }
    eprintln!("inside {inside}, feather {feather}, outside {outside}");
    assert!(inside > 10_000 && feather > 10_000 && outside > 1_000_000);
}

#[test]
fn the_same_colour_stated_in_srgb_and_in_display_p3_lands_on_the_same_pixels() {
    // The P3 numbers of an sRGB colour, as the engine converts a pixel —
    // into f32, so no 16-bit rounding stands between them.
    let dot = write_png(
        "additive_dot.png",
        &image16(1, 1, 3, |_, _| [0.8, 0.4, 0.2]),
    );
    let r = convert(ConvertRequest {
        sink: Sink::Bytes,
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        metadata: MetadataPolicy {
            exif: false,
            icc: true,
            xmp: false,
            iptc: false,
        },
        ..request(&dot, "")
    })
    .unwrap();
    let p3: Vec<f64> = written_bytes(&r)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
        .collect();
    let grey = write_png(
        "additive_grey.png",
        &image16(64, 48, 3, |x, _| [0.2 + 0.5 * x / 64.0; 3]),
    );
    let run = |colour: Rgb, space: ColourSpaceRef, name: &str| {
        let out = scratch(name);
        convert(ConvertRequest {
            grade: Some(layer(
                GradeSpace::LinearWorking,
                None,
                Blend::NORMAL,
                vec![add(colour, space, 0.5)],
            )),
            ..request(&grey, &out)
        })
        .unwrap();
        samples(&decoded(&out))
    };
    let a = run(
        rgb(0.8, 0.4, 0.2),
        ColourSpaceRef::Srgb,
        "additive_srgb.png",
    );
    let b = run(
        rgb(p3[0] as f32, p3[1] as f32, p3[2] as f32),
        ColourSpaceRef::DisplayP3,
        "additive_p3.png",
    );
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f64, f64::max);
    assert!(worst <= 3.0 / 65535.0, "worst {} codes", worst * 65535.0);
}

#[test]
fn a_grey_source_takes_a_neutral_colour_and_refuses_a_coloured_one() {
    let grey = write_png("additive_grey1.png", &image16(32, 32, 1, |_, _| [0.3; 3]));
    let out = scratch("additive_grey1_out.png");
    convert(ConvertRequest {
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
        grade: Some(layer(
            GradeSpace::LinearWorking,
            None,
            Blend::NORMAL,
            vec![add(rgb(0.1, 0.1, 0.1), ColourSpaceRef::LinearSrgb, 1.0)],
        )),
        ..request(&grey, &out)
    })
    .unwrap();
    let v = samples(&decoded(&out))[0];
    assert!((linear(v) - (linear(0.3) + 0.1)).abs() < 1e-4, "{v}");
    match convert(ConvertRequest {
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
        grade: Some(layer(
            GradeSpace::LinearWorking,
            None,
            Blend::NORMAL,
            vec![add(rgb(0.1, 0.0, 0.0), ColourSpaceRef::LinearSrgb, 1.0)],
        )),
        ..request(&grey, &out)
    }) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert!(
                field.starts_with("nodes[") && field.ends_with("].ops[0].colour"),
                "{field}"
            )
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn light_is_never_negative_and_threads_change_nothing() {
    let src = fixture("sfsfs.png");
    let out = scratch("additive_refused.png");
    match convert(ConvertRequest {
        grade: Some(layer(
            srgb(),
            None,
            Blend::NORMAL,
            vec![add(rgb(0.1, -0.1, 0.0), ColourSpaceRef::Srgb, 1.0)],
        )),
        ..request(&src, &out)
    }) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(field, "grade.layers[0].stages[0].ops[0].colour.g")
        }
        other => panic!("{other:?}"),
    }
    match convert(ConvertRequest {
        grade: Some(layer(
            srgb(),
            None,
            Blend::NORMAL,
            vec![add(rgb(0.1, 0.1, 0.0), ColourSpaceRef::Srgb, -1.0)],
        )),
        ..request(&src, &out)
    }) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(field, "grade.layers[0].stages[0].ops[0].amount")
        }
        other => panic!("{other:?}"),
    }
    // A PQ colour needs an HDR pipeline to say what its signal means.
    match convert(ConvertRequest {
        grade: Some(layer(
            srgb(),
            None,
            Blend::NORMAL,
            vec![add(rgb(0.5, 0.5, 0.5), ColourSpaceRef::Rec2100Pq, 1.0)],
        )),
        ..request(&src, &out)
    }) {
        Err(PixlError::Unsupported { operation, .. }) => {
            assert_eq!(operation, "colour in an hdr space")
        }
        other => panic!("{other:?}"),
    }
    let (one, many) = (scratch("additive_t1.png"), scratch("additive_t7.png"));
    for (threads, out) in [(1, &one), (7, &many)] {
        convert(ConvertRequest {
            grade: Some(layer(
                GradeSpace::LinearWorking,
                Some(rectangle_mask(0.2, 0.2, 0.7, 0.8, 0.05)),
                Blend::NORMAL,
                vec![add(rgb(0.1, 0.2, 0.3), ColourSpaceRef::Srgb, 0.7)],
            )),
            threads,
            limits: None,
            ..request(&src, out)
        })
        .unwrap();
    }
    assert_eq!(std::fs::read(&one).unwrap(), std::fs::read(&many).unwrap());
}

// ── Neutralising a cast by adding its complement (§17 step 7) ────────────────

const SKIN: [f64; 3] = [0.85, 0.55, 0.45];
const SLATE: [f64; 3] = [0.3, 0.4, 0.6];

/// Over-red skin on the left, a blue slate on the right.
fn skin_and_slate(name: &str) -> String {
    write_png(
        &format!("{name}_src.png"),
        &image16(96, 64, 3, |x, _| if x < 48.0 { SKIN } else { SLATE }),
    )
}

/// A key on the skin's red hues.
fn red_key(space: GradeSpace) -> Mask {
    Mask {
        components: vec![MaskComponent {
            shape: MaskShape::Range(HslKey {
                hue: Some(KeyBand {
                    centre: 15.0,
                    width: 30.0,
                    softness: 10.0,
                }),
                saturation: None,
                luma: None,
                blur_radius: 0,
                invert: false,
            }),
            mode: MaskMode::Add,
            opacity: 1.0,
            invert: false,
            feather: Feather {
                radius: 0.0,
                edge: FeatherEdge::Zero,
            },
            refine: None,
            smooth: 0.0,
            contrast: 0.0,
            shift: 0.0,
        }],
        edge: None,
        invert: false,
        space: Some(space),
    }
}

fn neutralise(
    stage: GradeSpace,
    complement: Rgb,
    space: ColourSpaceRef,
    name: &str,
) -> (Image, Image) {
    let src = skin_and_slate(name);
    let run = |amount: f32, name: &str| {
        let out = scratch(name);
        convert(ConvertRequest {
            grade: Some(layer(
                stage.clone(),
                Some(red_key(srgb())),
                Blend::NORMAL,
                vec![add(complement, space.clone(), amount)],
            )),
            ..request(&src, &out)
        })
        .unwrap();
        decoded(&out)
    };
    let before = run(0.0, &format!("{name}_0.png"));
    let after = run(1.0, &format!("{name}_1.png"));
    (before, after)
}

#[test]
fn a_complement_in_the_stages_own_space_makes_the_skin_neutral() {
    // Encoded sRGB stage, complement worked out on sRGB code values.
    let c = rgb(0.0, (SKIN[0] - SKIN[1]) as f32, (SKIN[0] - SKIN[2]) as f32);
    let (before, after) = neutralise(srgb(), c, ColourSpaceRef::Srgb, "additive_encoded");
    let v = samples(&after);
    let skin = &v[(10 * 96 + 10) * 3..][..3];
    assert!(
        (skin[0] - skin[1]).abs() < 3.0 / 65535.0 && (skin[0] - skin[2]).abs() < 3.0 / 65535.0,
        "{skin:?}"
    );
    assert!(
        (skin[0] - SKIN[0]).abs() < 3.0 / 65535.0,
        "red is where it was: {skin:?}"
    );
    // The slate is outside the key: bit-identical.
    let at = ((10 * 96 + 80) * 3 * 2) as usize;
    assert_eq!(before.data[at..at + 6], after.data[at..at + 6]);
}

#[test]
fn in_linear_light_the_complement_is_stated_in_linear_srgb_and_adds_its_luminance() {
    let lin = SKIN.map(linear);
    let c = rgb(0.0, (lin[0] - lin[1]) as f32, (lin[0] - lin[2]) as f32);
    let (before, after) = neutralise(
        GradeSpace::LinearWorking,
        c,
        ColourSpaceRef::LinearSrgb,
        "additive_linear",
    );
    let (a, b) = (samples(&before), samples(&after));
    let at = (10 * 96 + 10) * 3;
    let skin = &b[at..at + 3];
    assert!(
        (skin[0] - skin[1]).abs() < 3.0 / 65535.0 && (skin[0] - skin[2]).abs() < 3.0 / 65535.0,
        "{skin:?}"
    );
    // The luminance rose by the complement's luminance.
    let y = |p: &[f64]| 0.2126 * linear(p[0]) + 0.7152 * linear(p[1]) + 0.0722 * linear(p[2]);
    let rise = y(skin) - y(&a[at..at + 3]);
    let want = 0.7152 * (lin[0] - lin[1]) + 0.0722 * (lin[0] - lin[2]);
    assert!((rise - want).abs() < 3e-4, "{rise} vs {want}");
    let slate = ((10 * 96 + 80) * 3 * 2) as usize;
    assert_eq!(before.data[slate..slate + 6], after.data[slate..slate + 6]);
}

#[test]
fn a_complement_taken_on_code_values_does_not_neutralise_in_linear_light() {
    // The documented pitfall: the curve is not additive.
    let c = rgb(0.0, (SKIN[0] - SKIN[1]) as f32, (SKIN[0] - SKIN[2]) as f32);
    let (_, after) = neutralise(
        GradeSpace::LinearWorking,
        c,
        ColourSpaceRef::LinearSrgb,
        "additive_pitfall",
    );
    let v = samples(&after);
    let skin = &v[(10 * 96 + 10) * 3..][..3];
    assert!(
        (skin[0] - skin[1]).abs() > 0.02 || (skin[0] - skin[2]).abs() > 0.02,
        "{skin:?} came out neutral"
    );
}

// ── Fill ─────────────────────────────────────────────────────────────────────

#[test]
fn a_fill_under_multiply_is_a_filter() {
    let src = fixture("sfsfs.png");
    let (plain, filtered) = (
        scratch("additive_fill_0.png"),
        scratch("additive_fill_1.png"),
    );
    convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        grade: Some(layer(
            srgb(),
            None,
            Blend::NORMAL,
            vec![add(Rgb::ZERO, ColourSpaceRef::Srgb, 1.0)],
        )),
        ..request(&src, &plain)
    })
    .unwrap();
    let filter = rgb(0.9, 0.6, 0.3);
    convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        grade: Some(layer(
            srgb(),
            None,
            Blend {
                mode: BlendMode::Multiply,
                space: srgb(),
            },
            vec![GradeOp::Fill(Fill {
                colour: filter,
                space: ColourSpaceRef::Srgb,
            })],
        )),
        ..request(&src, &filtered)
    })
    .unwrap();
    let (plain, filtered) = (decoded(&plain), decoded(&filtered));
    let (a, b) = (samples(&plain), samples(&filtered));
    let ch = plain.channels as usize;
    let f = [0.9, 0.6, 0.3];
    let mut worst = 0f64;
    for (pa, pb) in a.chunks_exact(ch).zip(b.chunks_exact(ch)) {
        for c in 0..3 {
            worst = worst.max((pb[c] - pa[c] * f[c]).abs());
        }
    }
    assert!(worst < 8.0 / 65535.0, "worst {} codes", worst * 65535.0);
}

#[test]
fn a_fill_in_a_masked_group_paints_through_the_mask() {
    let src = fixture("sfsfs.png");
    let (plain, painted) = (
        scratch("additive_paint_0.png"),
        scratch("additive_paint_1.png"),
    );
    let paint = |ops: Vec<GradeOp>, out: &str| {
        convert(ConvertRequest {
            grade: Some(layer(
                srgb(),
                None,
                Blend::NORMAL,
                vec![GradeOp::Masked {
                    mask: rectangle_mask(0.25, 0.25, 0.5, 0.5, 0.0),
                    opacity: 1.0,
                    ops,
                }],
            )),
            ..request(&src, out)
        })
        .unwrap()
    };
    paint(vec![add(Rgb::ZERO, ColourSpaceRef::Srgb, 1.0)], &plain);
    paint(
        vec![GradeOp::Fill(Fill {
            colour: rgb(0.2, 0.7, 0.4),
            space: ColourSpaceRef::Srgb,
        })],
        &painted,
    );
    let (plain, painted) = (decoded(&plain), decoded(&painted));
    let v = samples(&painted);
    let (w, h, ch) = (
        plain.width as usize,
        plain.height as usize,
        plain.channels as usize,
    );
    let inside = (w * 3 / 8, h * 3 / 8);
    let p = &v[(inside.1 * w + inside.0) * ch..][..3];
    for (got, want) in p.iter().zip([0.2, 0.7, 0.4]) {
        assert!((got - want).abs() < 2.0 / 65535.0, "{p:?}");
    }
    let outside = ((h * 3 / 4) * w + w * 3 / 4) * ch * 2;
    assert_eq!(
        plain.data[outside..outside + ch * 2],
        painted.data[outside..outside + ch * 2]
    );
}
