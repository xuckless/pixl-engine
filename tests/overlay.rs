//! Overlays end to end: a picture composited onto the output where the
//! request places it, and nowhere else, in the right light, over or under
//! the output's own alpha, the same at any thread count, and refused by name
//! where it cannot be honoured.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use std::io::{Cursor, Write};
use std::path::PathBuf;

const PQ: &str = "pq_test.heic"; // 1200x523 10-bit BT.2020 PQ, SDR white at 203 cd/m²
const PNG_RGB: &str = "sfsfs.png"; // 3084x1344 RGBA 8-bit (opaque), assumed sRGB

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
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

/// An 8-bit PNG written from samples, `channels` per pixel.
fn encode_png_bytes(img: &Image) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, img.width, img.height);
        enc.set_color(match img.channels {
            1 => png::ColorType::Grayscale,
            2 => png::ColorType::GrayscaleAlpha,
            3 => png::ColorType::Rgb,
            4 => png::ColorType::Rgba,
            n => panic!("unsupported PNG channels {n}"),
        });
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&img.data).unwrap();
    }
    out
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

/// A grey profile with the sRGB curve, for a one-channel synthetic PNG.
fn grey_srgb_icc() -> Vec<u8> {
    let d65 = lcms2::CIExyY {
        x: 0.3127,
        y: 0.3290,
        Y: 1.0,
    };
    let curve = lcms2::ToneCurve::new_parametric(
        4,
        &[2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045],
    )
    .unwrap();
    lcms2::Profile::new_gray(&d65, &curve)
        .unwrap()
        .icc()
        .unwrap()
}

fn write_png(name: &str, width: u32, height: u32, channels: u8, data: Vec<u8>) -> String {
    let img = Image {
        width,
        height,
        channels,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    };
    let mut bytes = encode_png_bytes(&img);
    if channels <= 2 {
        let icc = grey_srgb_icc();
        let mut iccp = b"grey\0\0".to_vec();
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&icc).unwrap();
        iccp.extend_from_slice(&z.finish().unwrap());
        let tail = bytes.split_off(8 + 25);
        bytes.extend_from_slice(&png_chunk(b"iCCP", &iccp));
        bytes.extend_from_slice(&tail);
    }
    let path = scratch(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// A 200×120 RGB backdrop: a gradient with some texture, so a moved pixel
/// shows.
fn backdrop(name: &str) -> String {
    let (w, h) = (200u32, 120u32);
    let data = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [
                    (x * 255 / w) as u8,
                    (y * 255 / h) as u8,
                    ((x * 7 + y * 13) % 256) as u8,
                ]
            })
        })
        .collect();
    write_png(name, w, h, 3, data)
}

fn solid(name: &str, w: u32, h: u32, px: &[u8]) -> String {
    let data = (0..w * h).flat_map(|_| px.to_vec()).collect();
    write_png(name, w, h, px.len() as u8, data)
}

fn request(source: &str) -> ConvertRequest {
    // Untagged synthetic files use the old formats' sRGB fallback.
    let mut colour = ColourPolicy::Preserve;
    if let Ok(info) = probe(Source::Path(source.to_string()))
        && !info.has_icc
        && !info.has_cicp
        && info.transfer == SignalTransfer::Sdr
    {
        colour = ColourPolicy::Assign {
            to: if info.channels <= 2 {
                ColourSpaceRef::GenericGray22
            } else {
                ColourSpaceRef::Srgb
            },
        };
    }
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
        metadata: MetadataPolicy::strip_all(),
        colour,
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

fn overlay(path: &str, x: f32, y: f32, width: f32, opacity: f32) -> Overlay {
    Overlay {
        source: RasterRef::Png(path.to_string()),
        rect: OverlayRect { x, y, width },
        opacity,
        blend: Blend::NORMAL,
        resampler: Resampler::Lanczos3,
    }
}

/// A grade that changes nothing, so the reference run takes the same float
/// pass an overlay does.
fn identity_grade() -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary::IDENTITY)],
            }],
        }],
    }
}

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn decode_png_bytes(bytes: &[u8]) -> Image {
    let mut dec = png::Decoder::new(Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info().unwrap();
    let size = reader.output_buffer_size().unwrap();
    let mut buf = vec![0u8; size];
    let frame = reader.next_frame(&mut buf).unwrap();
    buf.truncate(frame.buffer_size());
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
        channels: frame.color_type.samples() as u8,
        depth,
        data: buf,
        meta: Meta::default(),
    }
}

fn decoded(report: &ConvertGraphReport) -> Image {
    decode_png_bytes(&written_bytes(report))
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

/// The PQ EOTF (ST 2084): signal in 0..=1 to display light in cd/m².
fn pq_eotf(e: f32) -> f32 {
    const M1: f32 = 2610.0 / 16384.0;
    const M2: f32 = 2523.0 / 32.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 128.0;
    const C3: f32 = 2392.0 / 128.0;
    let p = e.clamp(0.0, 1.0).powf(1.0 / M2);
    let n = (p - C1).max(0.0);
    10_000.0 * (n / (C2 - C3 * p)).powf(1.0 / M1)
}

#[test]
fn an_opaque_overlay_lands_in_its_rect_and_nothing_else_moves() {
    let base = backdrop("overlay_backdrop.png");
    let red = solid("overlay_red.png", 20, 10, &[255, 0, 0]);
    let with = convert(ConvertRequest {
        overlays: Some(vec![overlay(&red, 0.25, 0.5, 0.1, 1.0)]),
        ..request(&base)
    })
    .unwrap();
    let without = convert(ConvertRequest {
        grade: Some(identity_grade()),
        ..request(&base)
    })
    .unwrap();
    assert_eq!(
        with.render
            .nodes
            .iter()
            .filter(|n| n.kind == "EncodeFile")
            .count(),
        1,
        "one float pass"
    );
    assert!(with.render.nodes.iter().any(|n| n.kind == "Place"));
    assert!(with.render.nodes.iter().any(|n| n.kind == "Still"));
    assert!(with.render.nodes.iter().any(|n| n.kind == "Composite"));
    // 200×120 output at x 0.25, y 0.5, width 0.1: (50, 60), 20×10.
    let placed = (50u32, 60u32, 20u32, 10u32);
    let (a, b) = (decoded(&with), decoded(&without));
    for y in 0..120u32 {
        for x in 0..200u32 {
            let i = ((y * 200 + x) * 3) as usize;
            let inside = (placed.0..placed.0 + placed.2).contains(&x)
                && (placed.1..placed.1 + placed.3).contains(&y);
            if inside {
                let px = &a.data[i..i + 3];
                assert!(
                    px[0] >= 254 && px[1] <= 1 && px[2] <= 1,
                    "({x},{y}) is {px:?}, not the overlay's red"
                );
            } else {
                assert_eq!(&a.data[i..i + 3], &b.data[i..i + 3], "({x},{y}) moved");
            }
        }
    }
}

#[test]
fn coverage_mixes_in_linear_light() {
    let base = solid("overlay_grey.png", 40, 30, &[64, 64, 64]);
    // White at alpha 128, and opaque white at opacity 0.5: both are a mix
    // toward white by about a half, in linear light.
    let half_alpha = solid("overlay_white_half.png", 10, 10, &[255, 255, 255, 128]);
    let white = solid("overlay_white.png", 10, 10, &[255, 255, 255]);
    for (source, opacity, coverage) in [(&half_alpha, 1.0f32, 128.0 / 255.0), (&white, 0.5, 0.5)] {
        let out = convert(ConvertRequest {
            overlays: Some(vec![overlay(source, 0.25, 0.0, 0.5, opacity)]),
            ..request(&base)
        })
        .unwrap();
        let img = decoded(&out);
        let backdrop = srgb_to_linear(64.0 / 255.0);
        let want = 255.0 * linear_to_srgb(backdrop + coverage * (1.0 - backdrop));
        // An interior pixel of the placed 20×20 square at (10, 0).
        let i = (5 * 40 + 20) * 3;
        let got = img.data[i] as f64;
        assert!(
            (got - want).abs() <= 1.0,
            "coverage {coverage}: {got}, want {want:.1} (a mix in encoded values would be {:.1})",
            64.0 + coverage * (255.0 - 64.0)
        );
        // Outside the square, nothing.
        assert_eq!(img.data[(25 * 40 + 2) * 3], 64);
    }
}

#[test]
fn a_grey_picture_on_a_colour_output_is_neutral() {
    let base = backdrop("overlay_backdrop_grey_pic.png");
    let grey = solid("overlay_grey_pic.png", 8, 8, &[128]);
    let out = convert(ConvertRequest {
        overlays: Some(vec![overlay(&grey, 0.0, 0.0, 0.2, 1.0)]),
        ..request(&base)
    })
    .unwrap();
    let img = decoded(&out);
    let px = &img.data[(10 * 200 + 10) * 3..(10 * 200 + 10) * 3 + 3];
    assert!(
        px.iter().all(|&v| v.abs_diff(128) <= 1),
        "a grey 128 came out {px:?}"
    );
}

#[test]
fn over_a_transparent_output_the_overlay_is_source_over() {
    // An RGBA backdrop: opaque on the left half, fully transparent on the
    // right, half transparent at the bottom.
    let (w, h) = (40u32, 20u32);
    let data = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                let a = if y >= 10 {
                    128
                } else if x < 20 {
                    255
                } else {
                    0
                };
                [30u8, 60, 90, a]
            })
        })
        .collect();
    let base = write_png("overlay_rgba_backdrop.png", w, h, 4, data);
    let red = solid("overlay_red_rgba.png", 10, 5, &[255, 0, 0, 128]);
    let out = convert(ConvertRequest {
        overlays: Some(vec![overlay(&red, 0.0, 0.0, 1.0, 1.0)]),
        ..request(&base)
    })
    .unwrap();
    let img = decoded(&out);
    assert_eq!(img.channels, 4);
    let at = |x: u32, y: u32| {
        let i = ((y * w + x) * 4) as usize;
        [
            img.data[i],
            img.data[i + 1],
            img.data[i + 2],
            img.data[i + 3],
        ]
    };
    let s = 128.0 / 255.0;
    // Over transparency: the overlay's own colour, at its own alpha.
    let clear = at(30, 5);
    assert!(
        clear[0] >= 254 && clear[1] <= 1 && clear[2] <= 1,
        "{clear:?}"
    );
    assert!(clear[3].abs_diff(128) <= 1, "{clear:?}");
    // Over opaque: opaque, a mix toward red.
    let opaque = at(5, 5);
    assert_eq!(opaque[3], 255, "{opaque:?}");
    assert!(opaque[0] > 150 && opaque[1] < 60, "{opaque:?}");
    // Half over half: αo = αs + αb(1 − αs) ≈ 0.75.
    let both = at(5, 15);
    let want = 255.0 * (s + s * (1.0 - s));
    assert!(
        (both[3] as f64 - want).abs() <= 1.0,
        "{both:?}, want α {want:.1}"
    );
}

#[test]
fn an_overlay_goes_on_the_output_after_the_resize() {
    let base = backdrop("overlay_backdrop_resized.png");
    let red = solid("overlay_red_resized.png", 20, 10, &[255, 0, 0]);
    let out = convert(ConvertRequest {
        resize: Resize::Scale { factor: 2.0 },
        overlays: Some(vec![overlay(&red, 0.5, 0.5, 0.1, 1.0)]),
        ..request(&base)
    })
    .unwrap();
    // 10% of the 400 px output, not of the 200 px source: 40×20 at 200,120.
    let img = decoded(&out);
    assert_eq!((img.width, img.height), (400, 240));
    let i = (130 * 400 + 220) * 3;
    assert!(
        img.data[i] >= 254 && img.data[i + 1] <= 1,
        "sharp, not resampled"
    );
    // Just outside the placed rectangle the backdrop is unchanged.
    let edge = (130 * 400 + 195) * 3;
    assert!(img.data[edge + 1] > 1 || img.data[edge] < 254);
}

#[test]
fn a_white_overlay_on_an_hdr_source_sits_at_the_reference_white() {
    let white = solid("overlay_white_hdr.png", 16, 16, &[255, 255, 255]);
    let out = convert(ConvertRequest {
        input: InputFormat::Heif,
        hdr: Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        }),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        overlays: Some(vec![overlay(&white, 0.1, 0.1, 0.05, 1.0)]),
        ..request(&fixture(PQ))
    })
    .unwrap();
    let img = decoded(&out);
    // 1200×523 PQ: x 0.1→120, y 0.1→52, width 0.05→60, height 60.
    let (x, y) = (120 + 60 / 2, 52 + 60 / 2);
    let i = ((y * img.width + x) * 3 * 2) as usize;
    let code = u16::from_ne_bytes([img.data[i], img.data[i + 1]]);
    let nits = pq_eotf(code as f32 / 65535.0);
    assert!((nits - 203.0).abs() < 1.0, "white landed at {nits} cd/m²");
}

/// A PQ picture is refused on an HDR output too, where no sink would.
#[test]
fn a_pq_overlay_is_refused_on_an_hdr_output() {
    let red = solid("overlay_red_for_pq.png", 4, 4, &[255, 0, 0]);
    let mut png = std::fs::read(&red).unwrap();
    // cICP (BT.2020, PQ, RGB, full) before the first IDAT.
    let at = png.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
    png.splice(at..at, png_chunk(b"cICP", &[9, 16, 0, 1]));
    let pq = scratch("overlay_pq_tagged.png");
    std::fs::write(&pq, png).unwrap();
    let refused = convert(ConvertRequest {
        input: InputFormat::Heif,
        hdr: Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        }),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        overlays: Some(vec![overlay(&pq, 0.1, 0.1, 0.05, 1.0)]),
        ..request(&fixture(PQ))
    });
    match refused {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "overlays[0].source"),
        other => panic!("a PQ overlay was not refused: {other:?}"),
    }
}

/// A 1×600000 picture at the output's width is a rectangle past `u32`: a
/// refusal by `rect`, not an overflow.
#[test]
fn a_needle_overlay_is_refused_by_its_rect() {
    let needle = solid("overlay_needle.png", 1, 600_000, &[255, 0, 0]);
    let base = backdrop("overlay_needle_base.png");
    let refused = convert(ConvertRequest {
        resize: Resize::Exact {
            width: 8000,
            height: 8,
        },
        overlays: Some(vec![overlay(&needle, 0.0, 0.5, 1.0, 1.0)]),
        ..request(&base)
    });
    match refused {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "overlays[0].rect"),
        other => panic!("a needle overlay was not refused: {other:?}"),
    }
}

#[test]
fn an_overlay_is_byte_identical_whatever_the_thread_count() {
    let logo = {
        let (w, h) = (97u32, 41u32);
        let data = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    [(x * 2) as u8, (y * 5) as u8, 200, ((x + y) % 4 * 80) as u8]
                })
            })
            .collect();
        write_png("overlay_logo.png", w, h, 4, data)
    };
    let run = |threads: u32| {
        written_bytes(
            &convert(ConvertRequest {
                resize: Resize::Scale { factor: 0.5 },
                threads,
                limits: None,
                overlays: Some(vec![
                    overlay(&logo, 0.6, 0.7, 0.3, 0.8),
                    Overlay {
                        blend: Blend {
                            mode: BlendMode::Screen,
                            space: GradeSpace::Encoded {
                                space: ColourSpaceRef::Srgb,
                                intent: RenderingIntent::RelativeColorimetric,
                                black_point_compensation: false,
                            },
                        },
                        ..overlay(&logo, 0.05, 0.1, 0.4, 1.0)
                    },
                ]),
                ..request(&fixture(PNG_RGB))
            })
            .unwrap(),
        )
    };
    let one = run(1);
    assert!(one == run(7), "the output depends on the thread count");
}

#[test]
fn every_overlay_refusal_is_by_name() {
    let base = backdrop("overlay_backdrop_refusals.png");
    let red = solid("overlay_red_refusals.png", 20, 10, &[255, 0, 0]);
    let grey_base = solid("overlay_grey_base.png", 40, 30, &[90]);
    let field = |req: ConvertRequest| match convert(req) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => operation,
        Err(PixlError::Io { .. }) => "io".to_string(),
        Err(other) => panic!("{other:?}"),
        Ok(_) => "accepted".to_string(),
    };
    let with = |o: Vec<Overlay>| ConvertRequest {
        overlays: Some(o),
        ..request(&base)
    };
    assert_eq!(field(with(vec![])), "overlays");
    assert_eq!(
        field(with(vec![overlay(&red, 0.2, 0.2, 0.1, 1.5)])),
        "overlays[0].opacity"
    );
    assert_eq!(
        field(with(vec![overlay(&red, 0.2, 0.2, 0.0, 1.0)])),
        "overlays[0].rect"
    );
    assert_eq!(
        field(with(vec![
            overlay(&red, 0.1, 0.1, 0.1, 1.0),
            overlay(&red, 0.95, 0.2, 0.2, 1.0)
        ])),
        "overlays[1].rect",
        "past the output's edge"
    );
    assert_eq!(
        field(with(vec![Overlay {
            resampler: Resampler::Ai,
            ..overlay(&red, 0.2, 0.2, 0.1, 1.0)
        }])),
        "overlays[0].resampler"
    );
    assert_eq!(
        field(with(vec![Overlay {
            blend: Blend {
                mode: BlendMode::Overlay,
                space: GradeSpace::LinearWorking,
            },
            ..overlay(&red, 0.2, 0.2, 0.1, 1.0)
        }])),
        "blend mode in a scene-linear space"
    );
    assert_eq!(
        field(with(vec![overlay(
            "/nonexistent/logo.png",
            0.2,
            0.2,
            0.1,
            1.0
        )])),
        "io"
    );
    // Graph-era resampling is always in linear light before overlays.
    assert!(
        convert(ConvertRequest {
            resize: Resize::Scale { factor: 0.5 },
            ..with(vec![overlay(&red, 0.2, 0.2, 0.1, 1.0)])
        })
        .is_ok()
    );
    assert_eq!(
        field(ConvertRequest {
            region: Some(Region {
                x: 0,
                y: 0,
                width: 50,
                height: 50,
                margin: 0,
            }),
            ..with(vec![overlay(&red, 0.2, 0.2, 0.1, 1.0)])
        }),
        "overlays"
    );
    match convert(ConvertRequest {
        overlays: Some(vec![overlay(&red, 0.2, 0.2, 0.1, 1.0)]),
        ..request(&grey_base)
    }) {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert!(
                field.starts_with("nodes[") && field.ends_with(".inputs"),
                "{field}"
            );
            assert!(detail.contains("channel counts"), "{detail}");
        }
        other => panic!("a colour overlay on grey was not refused: {other:?}"),
    }
    // A PQ picture.
    let pq_logo = scratch("overlay_pq_logo.png");
    let retagged = convert(ConvertRequest {
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::Rec2100Pq,
        },
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        // The cICP chunk is what says PQ.
        metadata: MetadataPolicy::preserve_all(),
        ..request(&red)
    })
    .unwrap();
    std::fs::write(&pq_logo, written_bytes(&retagged)).unwrap();
    match convert(with(vec![overlay(&pq_logo, 0.2, 0.2, 0.1, 1.0)])) {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert_eq!(field, "overlays[0].source");
            assert!(detail.contains("a PQ or HLG picture"), "{detail}");
        }
        other => panic!("a PQ overlay was not refused: {other:?}"),
    }
}
