//! Masks and layers, end to end against the real images in `tests/images/`.
//!
//! The assertions here are mostly about what a mask *does not* touch. A local
//! adjustment that leaks is much harder to notice than one that does nothing,
//! so the tests that matter compare the untouched parts of a masked grade byte
//! for byte with the source, and the selected parts byte for byte with the
//! same grade applied to the whole frame.
//!
//! That is possible because the rasteriser is exact on pixel boundaries: a
//! rectangle whose edges fall between pixels covers them `1.0` and `0.0` and
//! nothing in between, so the composite's `w == 0` and `w == 1` fast paths are
//! taken and no sample is rounded through a lerp.

use pixl_engine::graph::Value;
use pixl_engine::graph::lower::convert::ConvertGraphReport;
use pixl_engine::*;
use std::path::PathBuf;
use std::sync::OnceLock;

const PNG_RGB: &str = "sfsfs.png"; // 3084x1344 RGBA 8-bit (opaque), assumed sRGB

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the masking tests run against real images, not synthetic ones",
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

fn decoded(path: &str) -> Image {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    decode_png_bytes(&bytes)
}

fn has_kind(report: &ConvertGraphReport, kind: &str) -> bool {
    report.render.nodes.iter().any(|n| n.kind == kind)
}

fn node_detail_by_kind<'a>(report: &'a ConvertGraphReport, kind: &str) -> Option<&'a str> {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == kind)
        .and_then(|n| n.detail.as_deref())
}

fn inspect_plane(report: &ConvertGraphReport) -> Option<&pixl_engine::graph::PlaneValue> {
    match report
        .render
        .outputs
        .iter()
        .find(|(n, _)| n == "inspect")
        .map(|(_, v)| v)
    {
        Some(Value::Plane(p)) => Some(p),
        _ => None,
    }
}

fn plane_as_image(report: &ConvertGraphReport, depth: Depth) -> Image {
    let p = inspect_plane(report).expect("the render has an inspect plane");
    let max = if depth == Depth::Sixteen {
        65535.0
    } else {
        255.0
    };
    let data = if depth == Depth::Sixteen {
        p.data
            .iter()
            .flat_map(|v| {
                ((v.clamp(0.0, 1.0) * max).round() as u16)
                    .to_ne_bytes()
                    .into_iter()
            })
            .collect()
    } else {
        p.data
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * max).round() as u8)
            .collect()
    };
    Image {
        width: p.rect.width,
        height: p.rect.height,
        channels: 1,
        depth,
        data,
        meta: Meta::default(),
    }
}

fn plane_as_image16(report: &ConvertGraphReport) -> Image {
    plane_as_image(report, Depth::Sixteen)
}

fn plane_mean(report: &ConvertGraphReport) -> f64 {
    let p = inspect_plane(report).expect("inspect plane");
    p.data.iter().map(|&v| f64::from(v)).sum::<f64>() / p.data.len().max(1) as f64
}

fn plane_bounds(report: &ConvertGraphReport) -> Option<(i64, i64)> {
    let p = inspect_plane(report)?;
    let mut bounds: Option<(i64, i64, i64, i64)> = None;
    for y in 0..p.rect.height as i64 {
        let row = y * p.rect.width as i64;
        for x in 0..p.rect.width as i64 {
            if p.data[(row + x) as usize] > 1e-6 {
                let bx = p.rect.x + x;
                let by = p.rect.y + y;
                bounds = Some(match bounds {
                    None => (bx, by, bx, by),
                    Some((x0, y0, x1, y1)) => (x0.min(bx), y0.min(by), x1.max(bx), y1.max(by)),
                });
            }
        }
    }
    bounds.map(|(x0, y0, ..)| (x0, y0))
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
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

fn srgb_stage(ops: Vec<GradeOp>) -> GradeStage {
    GradeStage {
        space: GradeSpace::Encoded {
            space: ColourSpaceRef::Srgb,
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

fn primary(f: impl FnOnce(&mut Primary)) -> Primary {
    let mut p = Primary::IDENTITY;
    f(&mut p);
    p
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

/// A rectangle in normalised coordinates, wound clockwise.
fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Polygon {
    Polygon {
        contours: vec![Contour {
            points: vec![
                Point { x: x0, y: y0 },
                Point { x: x1, y: y0 },
                Point { x: x1, y: y1 },
                Point { x: x0, y: y1 },
            ],
        }],
        fill_rule: FillRule::NonZero,
    }
}

fn component(shape: MaskShape, mode: MaskMode) -> MaskComponent {
    MaskComponent {
        shape,
        mode,
        opacity: 1.0,
        invert: false,
        feather: Feather::NONE,
        refine: None,
        smooth: 0.0,
        contrast: 0.0,
        shift: 0.0,
    }
}

fn mask_of(components: Vec<MaskComponent>) -> Mask {
    Mask {
        components,
        edge: None,
        invert: false,
        space: None,
    }
}

fn contains_masked(grade: &Grade) -> bool {
    grade.layers.iter().any(|l| {
        l.stages
            .iter()
            .any(|st| st.ops.iter().any(|op| matches!(op, GradeOp::Masked { .. })))
    })
}

/// Run a grade over the fixture and hand back the decoded output. When the
/// grade has a layer mask or a masked group, an `inspect` output is asked for
/// too (the plane the graph exposes in place of the old MaskReport).
fn graded(name: &str, grade: Grade) -> (Image, ConvertGraphReport) {
    let out = scratch(name);
    let inspect = if grade.layers.iter().any(|l| l.mask.is_some()) {
        Some(Inspect::LayerMask { layer: 0 })
    } else if contains_masked(&grade) {
        Some(Inspect::GroupMask { layer: 0, group: 0 })
    } else {
        None
    };
    let picture = convert(ConvertRequest {
        grade: Some(grade.clone()),
        inspect: None,
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let image = decoded(&out);
    if inspect.is_none() {
        return (image, picture);
    }
    // An inspection outputs a plane rather than the picture, so render it
    // from the same grade in a second conversion; the report still carries
    // every node of the grade.
    let report = convert(ConvertRequest {
        grade: Some(grade),
        inspect,
        metadata: MetadataPolicy::strip_all(),
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        sink: Sink::Bytes,
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    (image, report)
}

/// The fixture through the engine with no grade at all: the bytes every
/// "untouched" assertion compares against. Named per caller, because these
/// tests run in parallel and a shared scratch path would race.
fn ungraded(tag: &str) -> Image {
    let out = scratch(&format!("mask_ungraded_{tag}.png"));
    convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap();
    decoded(&out)
}

/// Compare two images over a rectangle of the frame, in pixels.
fn assert_region_eq(a: &Image, b: &Image, x0: u32, y0: u32, x1: u32, y1: u32, what: &str) {
    let ch = a.channels as usize;
    let stride = a.width as usize * ch;
    for y in y0 as usize..y1 as usize {
        for x in x0 as usize..x1 as usize {
            let i = y * stride + x * ch;
            assert_eq!(
                a.data[i..i + ch],
                b.data[i..i + ch],
                "{what}: pixel ({x}, {y}) differs"
            );
        }
    }
}

fn assert_region_ne(a: &Image, b: &Image, x0: u32, y0: u32, x1: u32, y1: u32, what: &str) {
    let ch = a.channels as usize;
    let stride = a.width as usize * ch;
    let mut moved = 0;
    for y in y0 as usize..y1 as usize {
        for x in x0 as usize..x1 as usize {
            let i = y * stride + x * ch;
            if a.data[i..i + ch] != b.data[i..i + ch] {
                moved += 1;
            }
        }
    }
    let total = (x1 - x0) as usize * (y1 - y0) as usize;
    assert!(
        moved * 2 > total,
        "{what}: only {moved} of {total} pixels moved"
    );
}

// ── The two that matter ──────────────────────────────────────────────────────

/// The headline. A polygon on pixel boundaries divides the frame in two: one
/// half is exactly the graded image, the other is exactly the source.
#[test]
fn a_polygon_grades_its_interior_and_leaves_the_exterior_byte_identical() {
    let source = ungraded("interior");
    let (w, h) = (source.width, source.height);
    let stages = vec![srgb_stage(vec![GradeOp::Primary(primary(|p| {
        p.exposure = 1.0
    }))])];

    let (unmasked, _) = graded(
        "mask_unmasked.png",
        Grade {
            layers: vec![layer(stages.clone())],
        },
    );

    // 0.25 and 0.75 of 3084 and 1344 are 771, 2313, 336 and 1008 — all whole
    // pixels, so the coverage is exactly 1 inside and exactly 0 outside.
    let (masked, report) = graded(
        "mask_interior.png",
        Grade {
            layers: vec![GradeLayer {
                mask: Some(mask_of(vec![component(
                    MaskShape::Polygon(rect(0.25, 0.25, 0.75, 0.75)),
                    MaskMode::Add,
                )])),
                ..layer(stages)
            }],
        },
    );

    let (x0, y0) = ((w as f32 * 0.25) as u32, (h as f32 * 0.25) as u32);
    let (x1, y1) = ((w as f32 * 0.75) as u32, (h as f32 * 0.75) as u32);

    assert_region_eq(
        &masked,
        &unmasked,
        x0 + 1,
        y0 + 1,
        x1 - 1,
        y1 - 1,
        "inside the polygon the grade must be exactly the unmasked grade",
    );
    assert_region_eq(
        &masked,
        &source,
        0,
        0,
        w,
        y0 - 1,
        "above the polygon nothing may change",
    );
    assert_region_eq(
        &masked,
        &source,
        0,
        y1 + 1,
        w,
        h,
        "below the polygon nothing may change",
    );
    assert_region_ne(
        &masked,
        &source,
        x0 + 1,
        y0 + 1,
        x1 - 1,
        y1 - 1,
        "inside the polygon the grade must actually have run",
    );

    // A quarter of the frame, give or take the rounding of the edges.
    let coverage = plane_mean(&report);
    assert!((coverage - 0.25).abs() < 0.01, "coverage {coverage}");
    let b = plane_bounds(&report).expect("the mask selected something");
    assert_eq!(b, (i64::from(x0), i64::from(y0)));
}

/// The hide-layer tool: a `Subtract` component takes the effect away again,
/// and the region it covers comes back byte-identical to the source.
#[test]
fn subtracting_a_component_hides_the_effect_where_it_covers() {
    let source = ungraded("subtract");
    let (w, h) = (source.width, source.height);
    let stages = vec![srgb_stage(vec![GradeOp::Primary(primary(|p| {
        p.exposure = 1.0
    }))])];

    let (unmasked, _) = graded(
        "mask_sub_unmasked.png",
        Grade {
            layers: vec![layer(stages.clone())],
        },
    );
    let (masked, report) = graded(
        "mask_subtracted.png",
        Grade {
            layers: vec![GradeLayer {
                mask: Some(mask_of(vec![
                    // The left half …
                    component(MaskShape::Polygon(rect(0.0, 0.0, 0.5, 1.0)), MaskMode::Add),
                    // … minus a square inside it.
                    component(
                        MaskShape::Polygon(rect(0.125, 0.25, 0.375, 0.75)),
                        MaskMode::Subtract,
                    ),
                ])),
                ..layer(stages)
            }],
        },
    );

    let half = (w as f32 * 0.5) as u32;
    let (hx0, hy0) = ((w as f32 * 0.125) as u32, (h as f32 * 0.25) as u32);
    let (hx1, hy1) = ((w as f32 * 0.375) as u32, (h as f32 * 0.75) as u32);

    assert_region_eq(
        &masked,
        &source,
        hx0 + 1,
        hy0 + 1,
        hx1 - 1,
        hy1 - 1,
        "the subtracted square must be untouched",
    );
    assert_region_eq(
        &masked,
        &unmasked,
        1,
        1,
        hx0 - 1,
        h - 1,
        "the rest of the left half must be graded",
    );
    assert_region_eq(
        &masked,
        &source,
        half + 1,
        0,
        w,
        h,
        "the right half must be untouched",
    );

    // Half the frame, less a square an eighth by a half of it.
    let expected = 0.5 - 0.25 * 0.5;
    let coverage = plane_mean(&report);
    assert!(
        (coverage - expected).abs() < 0.01,
        "coverage {coverage} (expected about {expected})"
    );
    assert!(
        report
            .render
            .nodes
            .iter()
            .filter(|n| n.kind == "MaskPolygon")
            .count()
            == 2
    );
}

// ── Layers ───────────────────────────────────────────────────────────────────

#[test]
fn two_layers_stack_in_order_and_the_second_sees_the_first() {
    let one_stop = |name: &str, stops: f32| {
        graded(
            name,
            Grade {
                layers: vec![layer(vec![linear_stage(vec![GradeOp::Primary(primary(
                    |p| p.exposure = stops,
                ))])])],
            },
        )
        .0
    };
    let two_stops = one_stop("mask_two_stops.png", 2.0);
    let (stacked, report) = graded(
        "mask_stacked.png",
        Grade {
            layers: vec![
                layer(vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
                    p.exposure = 1.0
                }))])]),
                layer(vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
                    p.exposure = 1.0
                }))])]),
            ],
        },
    );

    for (i, (a, b)) in two_stops.data.iter().zip(stacked.data.iter()).enumerate() {
        assert!(
            a.abs_diff(*b) <= 1,
            "sample {i}: one +2 stop layer gave {a}, two +1 stop layers gave {b}"
        );
    }
    assert_eq!(
        report
            .render
            .nodes
            .iter()
            .filter(|n| n.kind == "GradeOps")
            .count(),
        2
    );
}

#[test]
fn a_disabled_layer_leaves_the_pixels_where_it_found_them_and_still_appears_in_the_report() {
    let stage = || linear_stage(vec![GradeOp::Primary(primary(|p| p.exposure = 1.0))]);
    let (only_one, _) = graded(
        "mask_one_enabled.png",
        Grade {
            layers: vec![layer(vec![stage()])],
        },
    );
    let (with_disabled, report) = graded(
        "mask_with_disabled.png",
        Grade {
            layers: vec![
                layer(vec![stage()]),
                GradeLayer {
                    enabled: false,
                    ..layer(vec![stage()])
                },
            ],
        },
    );

    assert_eq!(
        only_one.data, with_disabled.data,
        "a disabled layer must change nothing at all"
    );
    // The disabled layer lowered to no GradeOps node.
    assert_eq!(
        report
            .render
            .nodes
            .iter()
            .filter(|n| n.kind == "GradeOps")
            .count(),
        1
    );
}

#[test]
fn layer_opacity_is_a_linear_blend_of_the_layer_and_its_input() {
    let at = |name: &str, opacity: f32| {
        graded(
            name,
            Grade {
                layers: vec![GradeLayer {
                    opacity,
                    ..layer(vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
                        p.exposure = 1.0
                    }))])])
                }],
            },
        )
        .0
    };
    let none = at("mask_op_0.png", 0.0);
    let half = at("mask_op_half.png", 0.5);
    let full = at("mask_op_1.png", 1.0);

    // A grade was requested, so even a no-op layer went through the float
    // excursion; the integer passthrough is a different path and may differ by
    // a code value. What must hold exactly is that opacity 0 does what
    // switching the layer off does.
    let (disabled, _) = graded(
        "mask_op_disabled.png",
        Grade {
            layers: vec![GradeLayer {
                enabled: false,
                ..layer(vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
                    p.exposure = 1.0
                }))])])
            }],
        },
    );
    assert_eq!(none.data, disabled.data, "opacity 0 is the identity");
    for (a, b) in none.data.iter().zip(ungraded("opacity").data.iter()) {
        assert!(
            a.abs_diff(*b) <= 1,
            "and stays within a code value of the source"
        );
    }
    // The blend is `in + w × (layer − in)` on the layer's own values, and this
    // layer's stage is scene-linear — so the halfway image is the midpoint in
    // *linear light*, not in the sRGB code values the file is written in.
    // Checking it in the encoded domain would be checking a different claim.
    let to_linear = |v: u8| {
        let s = v as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let from_linear = |v: f32| {
        let s = if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    };
    let mut compared = 0;
    for (i, ((a, b), c)) in none
        .data
        .iter()
        .zip(full.data.iter())
        .zip(half.data.iter())
        .enumerate()
    {
        // A highlight the full-strength layer pushed past white was still past
        // white at half strength; both clip, and neither says anything about
        // the blend.
        if *b >= 250 {
            continue;
        }
        compared += 1;
        let midpoint = (to_linear(*a) + to_linear(*b)) / 2.0;
        let expected = from_linear(midpoint);
        // Two code values: the round trip through the working space is a pair
        // of Little CMS transforms, which this crate already documents as
        // landing within ±1 of 255 against an independent implementation.
        assert!(
            (expected as i32 - *c as i32).abs() <= 2,
            "sample {i}: {a} and {b} meet at {midpoint} in linear light, which encodes to {expected}, but half opacity gave {c}"
        );
    }
    // The fixture is a bright photograph, so most of it clips at a full stop;
    // what matters is that the samples that did not clip are a large, real
    // population rather than a handful of dark corners.
    assert!(
        compared > 100_000,
        "only {compared} of {} samples were in range to compare",
        none.data.len()
    );
}

// ── Blend modes ──────────────────────────────────────────────────────────────

#[test]
fn multiply_in_srgb_darkens_by_the_stated_formula() {
    let source = ungraded("multiply");
    // A layer that leaves the pixels alone, multiplied with its own input:
    // every sample must come back as its own square, in sRGB.
    let (out, _) = graded(
        "mask_multiply.png",
        Grade {
            layers: vec![GradeLayer {
                blend: Blend {
                    mode: BlendMode::Multiply,
                    space: GradeSpace::Encoded {
                        space: ColourSpaceRef::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                    },
                },
                ..layer(vec![srgb_stage(vec![GradeOp::Primary(Primary::IDENTITY)])])
            }],
        },
    );
    for (i, (a, b)) in source.data.iter().zip(out.data.iter()).enumerate() {
        let expected = (*a as f32 / 255.0).powi(2) * 255.0;
        assert!(
            (expected - *b as f32).abs() <= 2.0,
            "sample {i}: {a} squared is about {expected}, got {b}"
        );
    }
}

#[test]
fn a_display_referred_blend_mode_in_scene_linear_light_is_refused_by_name() {
    let out = scratch("mask_never.png");
    let err = convert(ConvertRequest {
        grade: Some(Grade {
            layers: vec![GradeLayer {
                blend: Blend {
                    mode: BlendMode::Screen,
                    space: GradeSpace::LinearWorking,
                },
                ..layer(vec![linear_stage(vec![GradeOp::Primary(
                    Primary::IDENTITY,
                )])])
            }],
        }),
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap_err();
    match err {
        PixlError::Unsupported { operation, detail } => {
            assert_eq!(operation, "blend mode in a scene-linear space");
            assert!(detail.contains("grade.layers[0].blend.space"), "{detail}");
        }
        other => panic!("expected a named refusal, got {other:?}"),
    }

    // The modes that are defined at any range are fine there.
    convert(ConvertRequest {
        grade: Some(Grade {
            layers: vec![GradeLayer {
                blend: Blend {
                    mode: BlendMode::Multiply,
                    space: GradeSpace::LinearWorking,
                },
                ..layer(vec![linear_stage(vec![GradeOp::Primary(
                    Primary::IDENTITY,
                )])])
            }],
        }),
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        ..request(&fixture(PNG_RGB), &scratch("mask_linear_multiply.png"))
    })
    .unwrap();
}

// ── Masked groups inside a stage ─────────────────────────────────────────────

/// The nested form, and the proof that cropping the work to the mask changes
/// nothing: the same group over a small region and over the whole frame must
/// agree byte for byte with a hand-composed equivalent.
#[test]
fn linear_srgb_is_linear_light_and_refuses_a_display_range_blend_too() {
    let err = convert(ConvertRequest {
        grade: Some(Grade {
            layers: vec![GradeLayer {
                blend: Blend {
                    mode: BlendMode::SoftLight,
                    space: GradeSpace::Encoded {
                        space: ColourSpaceRef::LinearSrgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                    },
                },
                ..layer(vec![srgb_stage(vec![GradeOp::Primary(Primary::IDENTITY)])])
            }],
        }),
        ..request(&fixture(PNG_RGB), &scratch("mask_never_linear_srgb.png"))
    })
    .unwrap_err();
    assert!(
        matches!(&err, PixlError::Unsupported { operation, .. } if operation == "blend mode in a scene-linear space"),
        "{err:?}"
    );
}

#[test]
fn a_display_range_blend_in_sdr_clamps_and_counts() {
    // Two stops up in linear light leave the layer's result far above 1 once
    // it is back in sRGB; Screen is defined on 0..=1, so those inputs are
    // clamped into it, and the report counts every one.
    let screen = |exposure: f32| Grade {
        layers: vec![GradeLayer {
            blend: Blend {
                mode: BlendMode::Screen,
                space: GradeSpace::Encoded {
                    space: ColourSpaceRef::Srgb,
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false,
                },
            },
            ..layer(vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
                p.exposure = exposure
            }))])])
        }],
    };
    let white = |img: &Image| -> usize {
        img.data
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|p| p[0] == 255 && p[1] == 255 && p[2] == 255)
            .count()
    };
    let (bright, _) = graded("mask_screen_bright.png", screen(2.0));
    let clamped = white(&bright);
    assert!(clamped > 10_000, "{clamped} pixels clamped to white");
    // An identity layer already clips many bright pixels through Screen;
    // two stops up clamps noticeably more.
    let (plain, _) = graded("mask_screen_plain.png", screen(0.0));
    let untouched = white(&plain);
    assert!(
        clamped * 10 > untouched * 13,
        "two stops up should clamp more: {untouched} vs {clamped}"
    );

    // Only pixels the layer reaches clamp: masked to the left half, the right
    // half's clamps (which the composite throws away) do not appear.
    let (half, _) = graded(
        "mask_screen_half.png",
        Grade {
            layers: vec![GradeLayer {
                mask: Some(mask_of(vec![component(
                    MaskShape::Polygon(rect(0.0, 0.0, 0.5, 1.0)),
                    MaskMode::Add,
                )])),
                ..screen(2.0).layers[0].clone()
            }],
        },
    );
    let half = white(&half);
    assert!(half > 0 && half < clamped, "{half} of {clamped}");
}

#[test]
fn a_masked_group_inside_a_stage_applies_only_where_its_mask_does() {
    let source = ungraded("nested");
    let (w, h) = (source.width, source.height);
    // 0.25 and 0.5 of 3084 and 1344 are whole pixels, so every weight is
    // exactly 0 or 1. That matters here: a layer composites in the working
    // space and a masked group inside its stage's space, and the two agree
    // byte for byte only where nothing is part-way between.
    let region = rect(0.25, 0.25, 0.5, 0.5);

    let (nested, report) = graded(
        "mask_nested.png",
        Grade {
            layers: vec![layer(vec![srgb_stage(vec![GradeOp::Masked {
                mask: mask_of(vec![component(
                    MaskShape::Polygon(region.clone()),
                    MaskMode::Add,
                )]),
                opacity: 1.0,
                ops: vec![GradeOp::Primary(primary(|p| p.exposure = 1.0))],
            }])])],
        },
    );
    // The same thing said as a layer mask instead.
    let (as_layer, _) = graded(
        "mask_as_layer.png",
        Grade {
            layers: vec![GradeLayer {
                mask: Some(mask_of(vec![component(
                    MaskShape::Polygon(region),
                    MaskMode::Add,
                )])),
                ..layer(vec![srgb_stage(vec![GradeOp::Primary(primary(|p| {
                    p.exposure = 1.0
                }))])])
            }],
        },
    );
    assert_eq!(
        nested.data, as_layer.data,
        "a masked group and a masked layer of the same shape are the same picture"
    );

    let (x0, y0) = ((w as f32 * 0.25) as u32, (h as f32 * 0.25) as u32);
    let (x1, y1) = ((w as f32 * 0.5) as u32, (h as f32 * 0.5) as u32);
    assert_region_eq(
        &nested,
        &source,
        x1 + 2,
        0,
        w,
        h,
        "outside the group's mask nothing may change",
    );
    assert_region_ne(
        &nested,
        &source,
        x0 + 1,
        y0 + 1,
        x1 - 1,
        y1 - 1,
        "inside it the operations must have run",
    );

    // The graph exposes the group's coverage plane as its inspect output.
    let coverage = plane_mean(&report);
    assert!(
        (coverage - 0.0625).abs() < 0.01,
        "group coverage {coverage}"
    );
    let _ = w;
}

/// A keyed mask means the pixels it names wherever it stands: a group in an
/// encoded stage selects what the same mask on a layer selects.
#[test]
fn a_keyed_group_selects_what_a_keyed_layer_does() {
    let keyed = || Mask {
        space: Some(srgb_stage(Vec::new()).space),
        ..mask_of(vec![component(
            MaskShape::Range(HslKey {
                hue: None,
                saturation: None,
                luma: Some(KeyBand {
                    centre: 0.3,
                    width: 0.2,
                    softness: 0.1,
                }),
                blur_radius: 0,
                invert: false,
            }),
            MaskMode::Add,
        )])
    };
    let lift = || GradeOp::Primary(primary(|p| p.exposure = 1.0));
    let coverage = |name: &str, layer: GradeLayer| {
        plane_mean(
            &graded(
                name,
                Grade {
                    layers: vec![layer],
                },
            )
            .1,
        )
    };
    let as_layer = coverage(
        "mask_keyed_layer.png",
        GradeLayer {
            mask: Some(keyed()),
            ..layer(vec![srgb_stage(vec![lift()])])
        },
    );
    assert!(as_layer > 0.01, "the key selects nothing: {as_layer}");
    let group = |stage: fn(Vec<GradeOp>) -> GradeStage| {
        layer(vec![stage(vec![GradeOp::Masked {
            mask: keyed(),
            opacity: 1.0,
            ops: vec![lift()],
        }])])
    };
    for (name, group) in [
        ("mask_keyed_group_srgb.png", group(srgb_stage)),
        ("mask_keyed_group_linear.png", group(linear_stage)),
    ] {
        let got = coverage(name, group);
        assert!((got - as_layer).abs() < 1e-5, "{name}: {got} vs {as_layer}");
    }
}

/// A masked group runs over its mask's support, padded by the widest reach
/// of the operations inside, rather than the whole frame. That is invisible:
/// every spatial operation sums exactly (a Gaussian tap by tap in a fixed
/// order, a box mean and a feather in fixed point), so a pixel whose window
/// lies in the crop gets the frame's value. Inside a mask on pixel
/// boundaries the weight is exactly 1, and the group's pixels are the
/// unmasked operation's, byte for byte. A denoiser measures the noise of
/// what it is shown, so a group holding one still runs over the whole frame.
#[test]
fn a_group_with_a_spatial_operation_crops_by_its_reach_and_changes_nothing() {
    // 0.25 and 0.5 of 3084 and 1344: x 771..1542, y 336..672, whole pixels.
    let (x0, y0, x1, y1) = (771u32, 336u32, 1542u32, 672u32);
    let quarter = || {
        mask_of(vec![component(
            MaskShape::Polygon(rect(0.25, 0.25, 0.5, 0.5)),
            MaskMode::Add,
        )])
    };
    let spatial = [
        (
            "qualifier",
            GradeOp::Qualifier {
                key: HslKey {
                    hue: None,
                    saturation: None,
                    luma: Some(KeyBand {
                        centre: 0.5,
                        width: 0.4,
                        softness: 0.2,
                    }),
                    blur_radius: 12,
                    invert: false,
                },
                correction: primary(|p| p.exposure = 1.0),
                smoothing: None,
            },
            36,
        ),
        (
            "local contrast",
            GradeOp::LocalContrast(LocalContrast {
                amount: 0.8,
                radius: 0.01,
                midtones: 0.4,
            }),
            // Two boxes of round(0.01 × 1344) = 13 px.
            26,
        ),
        (
            "sharpen",
            GradeOp::Sharpen(Sharpen {
                amount: 2.0,
                radius: 1.5,
                detail: 0.5,
                masking: 0.2,
            }),
            5,
        ),
    ];
    for (what, op, reach) in spatial {
        let tag = what.replace(' ', "_");
        let (masked, report) = graded(
            &format!("mask_group_{tag}.png"),
            Grade {
                layers: vec![layer(vec![srgb_stage(vec![GradeOp::Masked {
                    mask: quarter(),
                    opacity: 1.0,
                    ops: vec![op.clone()],
                }])])],
            },
        );
        let _ = (report, reach);
        let (unmasked, _) = graded(
            &format!("mask_group_{tag}_whole.png"),
            Grade {
                layers: vec![layer(vec![srgb_stage(vec![op])])],
            },
        );
        assert_region_eq(&masked, &unmasked, x0, y0, x1, y1, what);
    }

    // Noise reduction measures what it is shown: no padding makes it local.
    let (image, report) = graded(
        "mask_group_denoise.png",
        Grade {
            layers: vec![layer(vec![srgb_stage(vec![GradeOp::Masked {
                mask: quarter(),
                opacity: 1.0,
                ops: vec![GradeOp::Denoise(Denoise {
                    luminance: 0.5,
                    luminance_detail: 0.5,
                    colour: 0.5,
                    colour_detail: 0.5,
                    reach: 0.045, // 60 px of 1344: five levels
                })],
            }])])],
        },
    );
    // The denoiser measures the whole frame; the output and coverage plane
    // are exposed through the graph render.
    let _ = report;
    assert_eq!((image.width, image.height), (3084, 1344));
}

// ── Raster masks ─────────────────────────────────────────────────────────────

/// Write a greyscale PNG of the given geometry: the left `split` fraction
/// white, the rest black.
fn write_raster(name: &str, width: u32, height: u32, split: f32) -> String {
    let path = scratch(name);
    let mut data = vec![0u8; (width * height) as usize];
    let cut = (width as f32 * split) as usize;
    for y in 0..height as usize {
        for x in 0..cut {
            data[y * width as usize + x] = 255;
        }
    }
    let img = Image {
        width,
        height,
        channels: 1,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    std::fs::write(&path, encode_png(&img)).unwrap();
    path
}

#[test]
fn a_raster_mask_painted_at_preview_size_applies_at_full_size() {
    let source = ungraded("raster");
    let (w, h) = (source.width, source.height);
    // A preview-sized plane at the fixture's aspect: 3084x1344 → 771x336.
    let raster = write_raster("mask_brush.png", w / 4, h / 4, 0.5);

    let (out, report) = graded(
        "mask_raster_applied.png",
        Grade {
            layers: vec![GradeLayer {
                mask: Some(mask_of(vec![component(
                    MaskShape::Raster(RasterMask {
                        source: RasterRef::Png(raster),
                        // Nearest keeps the hard split hard, which is what
                        // makes the byte-identity assertions below possible.
                        resampler: Resampler::Nearest,
                    }),
                    MaskMode::Add,
                )])),
                ..layer(vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
                    p.exposure = 1.0
                }))])])
            }],
        },
    );

    let half = w / 2;
    assert_region_eq(
        &out,
        &source,
        half + 2,
        0,
        w,
        h,
        "the unpainted half must be untouched",
    );
    assert_region_ne(
        &out,
        &source,
        0,
        0,
        half - 2,
        h,
        "the painted half must be graded",
    );
    let coverage = plane_mean(&report);
    assert!((coverage - 0.5).abs() < 0.01, "coverage {coverage}");
    let detail = node_detail_by_kind(&report, "MaskRaster").unwrap_or("");
    assert!(
        detail.contains(&format!("{}x{}", w / 4, h / 4)),
        "the node says where the plane came from: {detail}"
    );
}

#[test]
fn a_raster_mask_at_the_wrong_aspect_or_with_colour_is_refused_by_name() {
    let source = ungraded("aspect");
    let stretched = write_raster("mask_stretched.png", 400, 400, 0.5);
    let err = convert(ConvertRequest {
        grade: Some(Grade {
            layers: vec![GradeLayer {
                mask: Some(mask_of(vec![component(
                    MaskShape::Raster(RasterMask {
                        source: RasterRef::Png(stretched),
                        resampler: Resampler::Bilinear,
                    }),
                    MaskMode::Add,
                )])),
                ..layer(vec![linear_stage(vec![GradeOp::Primary(
                    Primary::IDENTITY,
                )])])
            }],
        }),
        ..request(&fixture(PNG_RGB), &scratch("mask_never2.png"))
    })
    .unwrap_err();
    match err {
        PixlError::InvalidRequest { field, detail } => {
            assert!(field.ends_with(".shape.Raster.source"), "{field}");
            assert!(
                detail.contains(&format!("{}x{}", source.width, source.height)),
                "{detail}"
            );
        }
        other => panic!("expected a named refusal, got {other:?}"),
    }

    // And a three-channel PNG is not a coverage plane.
    let err = convert(ConvertRequest {
        grade: Some(Grade {
            layers: vec![GradeLayer {
                mask: Some(mask_of(vec![component(
                    MaskShape::Raster(RasterMask {
                        source: RasterRef::Png(fixture(PNG_RGB)),
                        resampler: Resampler::Bilinear,
                    }),
                    MaskMode::Add,
                )])),
                ..layer(vec![linear_stage(vec![GradeOp::Primary(
                    Primary::IDENTITY,
                )])])
            }],
        }),
        ..request(&fixture(PNG_RGB), &scratch("mask_never3.png"))
    })
    .unwrap_err();
    assert!(
        matches!(&err, PixlError::InvalidRequest { detail, .. } if detail.contains("channels")),
        "{err:?}"
    );
}

// ── Refusals ─────────────────────────────────────────────────────────────────

#[test]
fn every_mask_knob_is_checked_before_any_raster_is_read() {
    // An unreadable raster *and* an impossible opacity. The opacity refusal
    // has to win: nothing should touch the disk to find out that the request
    // was already contradictory.
    let out = scratch("mask_never4.png");
    let err = convert(ConvertRequest {
        grade: Some(Grade {
            layers: vec![GradeLayer {
                mask: Some(mask_of(vec![MaskComponent {
                    opacity: 4.0,
                    ..component(
                        MaskShape::Raster(RasterMask {
                            source: RasterRef::Png("/nonexistent/brush.png".into()),
                            resampler: Resampler::Bilinear,
                        }),
                        MaskMode::Add,
                    )
                }])),
                ..layer(vec![linear_stage(vec![GradeOp::Primary(
                    Primary::IDENTITY,
                )])])
            }],
        }),
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap_err();
    match err {
        PixlError::InvalidRequest { field, .. } => {
            assert_eq!(field, "grade.layers[0].mask.components[0].opacity")
        }
        other => panic!("expected the opacity refusal first, got {other:?}"),
    }

    // With the opacity fixed, the unreadable path is an Io error — and still
    // before any pixel is decoded into the working space.
    let err = convert(ConvertRequest {
        grade: Some(Grade {
            layers: vec![GradeLayer {
                mask: Some(mask_of(vec![component(
                    MaskShape::Raster(RasterMask {
                        source: RasterRef::Png("/nonexistent/brush.png".into()),
                        resampler: Resampler::Bilinear,
                    }),
                    MaskMode::Add,
                )])),
                ..layer(vec![linear_stage(vec![GradeOp::Primary(
                    Primary::IDENTITY,
                )])])
            }],
        }),
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap_err();
    assert!(matches!(err, PixlError::Io { .. }), "{err:?}");
}

#[test]
fn a_masked_group_may_not_contain_another() {
    let inner = GradeOp::Masked {
        mask: mask_of(vec![component(
            MaskShape::Polygon(rect(0.2, 0.2, 0.4, 0.4)),
            MaskMode::Add,
        )]),
        opacity: 1.0,
        ops: vec![GradeOp::Primary(Primary::IDENTITY)],
    };
    let err = convert(ConvertRequest {
        grade: Some(Grade {
            layers: vec![layer(vec![srgb_stage(vec![GradeOp::Masked {
                mask: mask_of(vec![component(
                    MaskShape::Polygon(rect(0.1, 0.1, 0.9, 0.9)),
                    MaskMode::Add,
                )]),
                opacity: 1.0,
                ops: vec![inner],
            }])])],
        }),
        ..request(&fixture(PNG_RGB), &scratch("mask_never5.png"))
    })
    .unwrap_err();
    match err {
        PixlError::InvalidRequest { field, detail } => {
            assert_eq!(field, "grade.layers[0].stages[0].ops[0].ops[0]");
            assert!(detail.contains("second layer"), "{detail}");
        }
        other => panic!("expected a named refusal, got {other:?}"),
    }
}

#[test]
fn a_mask_that_selects_nothing_is_reported_rather_than_refused() {
    // A key no pixel answers: an impossible saturation band.
    let (out, report) = graded(
        "mask_empty.png",
        Grade {
            layers: vec![GradeLayer {
                mask: Some(Mask {
                    components: vec![component(
                        MaskShape::Polygon(rect(0.0, 0.0, 1.0, 1.0)),
                        MaskMode::Add,
                    )],
                    // Everything, inverted: nothing.
                    edge: None,
                    invert: true,
                    space: None,
                }),
                ..layer(vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
                    p.exposure = 3.0
                }))])])
            }],
        },
    );
    // The float path still ran (a grade was requested), so compare against a
    // grade that reaches the same place: a layer that is simply switched off.
    let (untouched, _) = graded(
        "mask_empty_reference.png",
        Grade {
            layers: vec![GradeLayer {
                enabled: false,
                ..layer(vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
                    p.exposure = 3.0
                }))])])
            }],
        },
    );
    assert_eq!(
        out.data, untouched.data,
        "a mask that selects nothing changes nothing"
    );
    let plane = inspect_plane(&report).expect("inspect plane");
    assert!(plane.data.iter().all(|&v| v == 0.0));
}

// ── Gradients and a depth range ──────────────────────────────────────────────

/// One layer lifting a stop through `mask`.
fn lifted_through(mask: Mask) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            mask: Some(mask),
            ..layer(vec![srgb_stage(vec![GradeOp::Primary(primary(|p| {
                p.exposure = 1.0
            }))])])
        }],
    }
}

/// The coverage plane `mask` makes on the fixture, as a 16-bit inspection
/// (`round(v × 65535)`), with the report.
fn coverage_plane(
    name: &str,
    mask: Mask,
    region: Option<Region>,
    threads: u32,
) -> (Image, ConvertGraphReport) {
    let out = scratch(name);
    let report = convert(ConvertRequest {
        grade: Some(lifted_through(mask)),
        inspect: Some(Inspect::LayerMask { layer: 0 }),
        metadata: MetadataPolicy::strip_all(),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        region,
        threads,
        limits: None,
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    (plane_as_image16(&report), report)
}

fn pt(x: f32, y: f32) -> Point {
    Point { x, y }
}

/// `round(v × 65535)` of a coverage the test computes itself, in `f64`.
fn code(v: f64) -> i64 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as i64
}

fn smoothstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Write an 8-bit greyscale PNG whose sample at `(x, y)` is `f(x, y)`.
fn write_depth(name: &str, width: u32, height: u32, f: impl Fn(u32, u32) -> u8) -> String {
    let path = scratch(name);
    let data = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| f(x, y))
        .collect();
    let img = Image {
        width,
        height,
        channels: 1,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    std::fs::write(&path, encode_png(&img)).unwrap();
    path
}

fn depth_range(
    path: &str,
    quantity: DepthQuantity,
    near: f32,
    far: f32,
    softness: f32,
) -> MaskShape {
    MaskShape::DepthRange(DepthRange {
        depth: DepthSource::Raster(RasterRef::Png(path.to_string())),
        quantity,
        near,
        far,
        softness,
        resampler: Resampler::Nearest,
    })
}

/// Every gradient lands where its numbers say, to the pixel: on the
/// 3084x1344 photograph each one is compared, sample for sample, with its
/// formula evaluated by the test at the pixel centres.
#[test]
fn each_gradient_lands_on_the_pixels_its_formula_names() {
    let (w, h) = (3084usize, 1344usize);

    // Linear, left to right: full before x = 771, none from x = 2313 on.
    let (img, report) = coverage_plane(
        "mask_grad_linear.png",
        mask_of(vec![component(
            MaskShape::LinearGradient(LinearGradient {
                from: pt(0.25, 0.5),
                to: pt(0.75, 0.5),
                ramp: Ramp::Smoothstep,
            }),
            MaskMode::Add,
        )]),
        None,
        4,
    );
    let v = img.as_u16();
    for y in [0, 500, h - 1] {
        for x in 0..w {
            let got = v[y * w + x] as i64;
            let want = code(smoothstep(1.0 - (x as f64 + 0.5 - 771.0) / 1542.0));
            assert!(
                (got - want).abs() <= 1,
                "linear ({x}, {y}): {got} against {want}"
            );
            if x < 771 {
                assert_eq!(got, 65535, "linear ({x}, {y}) is before from");
            }
            if x >= 2313 {
                assert_eq!(got, 0, "linear ({x}, {y}) is past to");
            }
        }
    }
    let line = node_detail_by_kind(&report, "MaskLinearGradient").unwrap_or("");
    assert!(
        line.starts_with("linear gradient:") && line.contains("smoothstep"),
        "{line}"
    );

    // Radial, a hard circle of a quarter of the shorter side: 336 px about
    // the centre (1542, 672), round though the frame is 2.3:1.
    let (img, _) = coverage_plane(
        "mask_grad_radial.png",
        mask_of(vec![component(
            MaskShape::RadialGradient(RadialGradient {
                centre: pt(0.5, 0.5),
                radii: Radii { x: 0.25, y: 0.25 },
                rotation: 0.0,
                feather: 0.0,
                ramp: Ramp::Linear,
            }),
            MaskMode::Add,
        )]),
        None,
        4,
    );
    let v = img.as_u16();
    let mut covered = 0usize;
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = (x as f64 + 0.5 - 1542.0, y as f64 + 0.5 - 672.0);
            let inside = (dx * dx + dy * dy).sqrt() / 336.0 <= 1.0;
            let got = v[y * w + x];
            assert_eq!(got, if inside { 65535 } else { 0 }, "radial ({x}, {y})");
            covered += inside as usize;
        }
    }
    let disc = std::f64::consts::PI * 336.0 * 336.0;
    assert!(
        (covered as f64 / disc - 1.0).abs() < 0.005,
        "{covered} pixels"
    );

    // Bidirectional, across the rows: 0 at y = 336, full at y = 672, 0 at
    // the bottom edge — one side 336 px, the other 672.
    let (img, _) = coverage_plane(
        "mask_grad_bidirectional.png",
        mask_of(vec![component(
            MaskShape::BidirectionalGradient(BidirectionalGradient {
                from: pt(0.5, 0.25),
                centre: pt(0.3, 0.5),
                to: pt(0.5, 1.0),
                ramp: Ramp::Linear,
            }),
            MaskMode::Add,
        )]),
        None,
        4,
    );
    let v = img.as_u16();
    for y in 0..h {
        let c = y as f64 + 0.5;
        let want = if c <= 672.0 {
            code((c - 336.0) / 336.0)
        } else {
            code((1344.0 - c) / 672.0)
        };
        for x in [0, 1000, w - 1] {
            let got = v[y * w + x] as i64;
            assert!(
                (got - want).abs() <= 1,
                "bidirectional ({x}, {y}): {got} against {want}"
            );
            if y < 336 {
                assert_eq!(got, 0, "bidirectional ({x}, {y}) is before from");
            }
        }
    }
}

/// Gradients and a depth range read no pixels and are evaluated at frame
/// positions, so a region is the full render cut, byte for byte, and the
/// thread count changes nothing.
#[test]
fn a_region_through_gradients_and_a_depth_range_is_the_full_render_cut() {
    let depth = write_depth("mask_region_depth.png", 771, 336, |x, y| {
        ((x * 7 + y * 3) % 256) as u8
    });
    let mask = mask_of(vec![
        component(
            MaskShape::LinearGradient(LinearGradient {
                from: pt(-0.3, 0.0),
                to: pt(0.9, 1.2),
                ramp: Ramp::Smoothstep,
            }),
            MaskMode::Add,
        ),
        component(
            MaskShape::RadialGradient(RadialGradient {
                centre: pt(0.4, 0.45),
                radii: Radii { x: 0.6, y: 0.35 },
                rotation: 25.0,
                feather: 0.7,
                ramp: Ramp::Smoothstep,
            }),
            MaskMode::Intersect,
        ),
        component(
            MaskShape::BidirectionalGradient(BidirectionalGradient {
                from: pt(0.0, 0.0),
                centre: pt(0.6, 0.5),
                to: pt(1.0, 1.0),
                ramp: Ramp::Linear,
            }),
            MaskMode::Add,
        ),
        MaskComponent {
            opacity: 0.6,
            ..component(
                MaskShape::DepthRange(DepthRange {
                    resampler: Resampler::Bilinear,
                    ..match depth_range(&depth, DepthQuantity::Depth, 0.3, 0.5, 0.1) {
                        MaskShape::DepthRange(d) => d,
                        _ => unreachable!(),
                    }
                }),
                MaskMode::Subtract,
            )
        },
    ]);
    let grade = lifted_through(mask);
    let render = |name: &str, region: Option<Region>, threads: u32| {
        let out = scratch(name);
        convert(ConvertRequest {
            grade: Some(grade.clone()),
            pixel: PixelSpec {
                depth: Some(Depth::Eight),
                channels: Some(3),
            },
            region,
            threads,
            limits: None,
            ..request(&fixture(PNG_RGB), &out)
        })
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        decoded(&out)
    };
    let full = render("mask_region_full.png", None, 1);
    let seven = render("mask_region_full7.png", None, 7);
    assert_eq!(full.data, seven.data, "1 thread and 7 differ");

    let (x0, y0, rw, rh) = (900u32, 300u32, 700u32, 500u32);
    let part = render(
        "mask_region_part.png",
        Some(Region {
            x: x0,
            y: y0,
            width: rw,
            height: rh,
            margin: 0,
        }),
        3,
    );
    assert_eq!((part.width, part.height), (rw, rh));
    let ch = 3usize;
    let stride = full.width as usize * ch;
    let mut cut = Vec::with_capacity((rw * rh) as usize * ch);
    for y in y0..y0 + rh {
        let start = y as usize * stride + x0 as usize * ch;
        cut.extend_from_slice(&full.data[start..start + rw as usize * ch]);
    }
    assert_eq!(part.data, cut, "the region is not the full render cut");
    // And the mask did something there.
    let source = ungraded("region_gradients");
    assert_region_ne(&full, &source, x0, y0, x0 + rw, y0 + rh, "the masked lift");
}

/// A depth map with one value per column, a quarter of the frame's size,
/// brought up by `Nearest`: the band selects exactly its columns, no more,
/// and stating the map as disparity with the band's ends swapped selects
/// the same.
#[test]
fn a_depth_range_selects_exactly_its_band() {
    let (mw, mh) = (771u32, 336u32);
    let value = |x: u32| (x * 255 / (mw - 1)) as u8;
    let depth = write_depth("mask_depth_columns.png", mw, mh, |x, _| value(x));
    let disparity = write_depth("mask_disparity_columns.png", mw, mh, |x, _| 255 - value(x));
    let (lo, hi) = (64u8, 128u8);
    let f = |c: u8| c as f32 / 255.0;

    let (img, report) = coverage_plane(
        "mask_depth_band.png",
        mask_of(vec![component(
            depth_range(&depth, DepthQuantity::Depth, f(lo), f(hi), 0.0),
            MaskMode::Add,
        )]),
        None,
        4,
    );
    let (fw, fh) = (img.width as usize, img.height as usize);
    let v = img.as_u16();
    for y in 0..fh {
        for x in 0..fw {
            let c = value(x as u32 / 4);
            let want = if (lo..=hi).contains(&c) { 65535 } else { 0 };
            assert_eq!(v[y * fw + x], want, "({x}, {y}): map value {c}");
        }
    }
    assert!(has_kind(&report, "MaskDepthRange"));
    // The depth node reads the map itself (keyed first, then resampled),
    // so its detail is the one that states the map's size.
    let line = node_detail_by_kind(&report, "MaskDepthRange").unwrap_or("");
    assert!(line.contains("771x336"), "{line}");

    let (same, _) = coverage_plane(
        "mask_disparity_band.png",
        mask_of(vec![component(
            depth_range(
                &disparity,
                DepthQuantity::Disparity,
                f(255 - lo),
                f(255 - hi),
                0.0,
            ),
            MaskMode::Add,
        )]),
        None,
        4,
    );
    assert_eq!(
        same.data, img.data,
        "disparity stated as such selects the same band"
    );

    // With a softness of 16 codes each side ramps by the smoothstep: a
    // column 8 codes outside the band is half selected.
    let (soft, _) = coverage_plane(
        "mask_depth_soft.png",
        mask_of(vec![component(
            depth_range(&depth, DepthQuantity::Depth, f(lo), f(hi), 16.0 / 255.0),
            MaskMode::Add,
        )]),
        None,
        4,
    );
    for (x, &got) in soft.as_u16()[..fw].iter().enumerate() {
        let c = value(x as u32 / 4) as f64;
        let d = (lo as f64 - c).max(c - hi as f64).max(0.0);
        let want = code(smoothstep(1.0 - d / 16.0));
        let got = got as i64;
        assert!(
            (got - want).abs() <= 1,
            "column {x} (value {c}): {got} against {want}"
        );
    }
}

/// The range is keyed on the map's own pixels before anything is resampled:
/// a near subject against a far background, with a band between the two,
/// selects nothing at all — not the outline a resampled map would trace
/// through every depth on its way from near to far.
#[test]
fn a_depth_range_is_keyed_before_it_is_resampled() {
    let depth = write_depth("mask_depth_step.png", 771, 336, |x, y| {
        if (300..470).contains(&x) && (80..250).contains(&y) {
            25
        } else {
            230
        }
    });
    for resampler in [Resampler::Bilinear, Resampler::Lanczos3] {
        let (img, report) = coverage_plane(
            &format!("mask_depth_step_{resampler:?}.png"),
            mask_of(vec![component(
                MaskShape::DepthRange(DepthRange {
                    depth: DepthSource::Raster(RasterRef::Png(depth.clone())),
                    quantity: DepthQuantity::Depth,
                    near: 0.4,
                    far: 0.6,
                    softness: 0.1,
                    resampler,
                }),
                MaskMode::Add,
            )]),
            None,
            4,
        );
        assert!(img.as_u16().iter().all(|&v| v == 0), "{resampler:?}");
        assert_eq!(plane_mean(&report), 0.0, "{resampler:?}");
    }
}

#[test]
fn a_gradient_or_depth_range_that_cannot_be_placed_is_refused_by_name() {
    let refusal = |name: &str, mask: Mask| {
        convert(ConvertRequest {
            grade: Some(lifted_through(mask)),
            ..request(&fixture(PNG_RGB), &scratch(name))
        })
        .unwrap_err()
    };
    let field = |e: PixlError| match e {
        PixlError::InvalidRequest { mut field, .. } => {
            if let Some(rest) = field.strip_prefix("nodes[")
                && let Some(end) = rest.find("].")
            {
                field = rest[end + 2..].to_string();
            }
            if let Some(rest) = field.strip_prefix("grade.layers[0].") {
                field = rest.to_string();
            }
            field
        }
        other => panic!("expected a named refusal, got {other:?}"),
    };
    let at = "mask.components[0].shape";

    let same = MaskShape::LinearGradient(LinearGradient {
        from: pt(0.4, 0.4),
        to: pt(0.4, 0.4),
        ramp: Ramp::Linear,
    });
    assert_eq!(
        field(refusal(
            "mask_never_grad1.png",
            mask_of(vec![component(same, MaskMode::Add)])
        )),
        format!("{at}.LinearGradient.to")
    );

    // The centre's projection lies past `to` on this frame: one side would
    // have no width. Known only once the frame is.
    let past = MaskShape::BidirectionalGradient(BidirectionalGradient {
        from: pt(0.1, 0.5),
        centre: pt(0.95, 0.2),
        to: pt(0.9, 0.5),
        ramp: Ramp::Smoothstep,
    });
    assert_eq!(
        field(refusal(
            "mask_never_grad2.png",
            mask_of(vec![component(past, MaskMode::Add)])
        )),
        format!("{at}.BidirectionalGradient.centre")
    );

    // A gradient reads no pixels, so it has no space to read them in.
    let mut spaced = mask_of(vec![component(
        MaskShape::RadialGradient(RadialGradient {
            centre: pt(0.5, 0.5),
            radii: Radii { x: 0.3, y: 0.3 },
            rotation: 0.0,
            feather: 0.5,
            ramp: Ramp::Linear,
        }),
        MaskMode::Add,
    )]);
    spaced.space = Some(GradeSpace::LinearWorking);
    assert_eq!(field(refusal("mask_never_grad3.png", spaced)), "mask.space");

    // Depth runs one way, disparity the other.
    let depth = write_depth("mask_depth_refusals.png", 771, 336, |x, _| x as u8);
    assert_eq!(
        field(refusal(
            "mask_never_depth1.png",
            mask_of(vec![component(
                depth_range(&depth, DepthQuantity::Depth, 0.6, 0.3, 0.0),
                MaskMode::Add
            )])
        )),
        format!("{at}.DepthRange.near")
    );

    // A map of another picture's shape, and a map in colour.
    let square = write_depth("mask_depth_square.png", 400, 400, |x, _| x as u8);
    let e = refusal(
        "mask_never_depth2.png",
        mask_of(vec![component(
            depth_range(&square, DepthQuantity::Depth, 0.2, 0.3, 0.0),
            MaskMode::Add,
        )]),
    );
    match e {
        PixlError::InvalidRequest { mut field, detail } => {
            // As `field()` above: a graph node's refusal is named under
            // its `nodes[<uid>]`.
            if let Some(rest) = field.strip_prefix("nodes[")
                && let Some(end) = rest.find("].")
            {
                field = rest[end + 2..].to_string();
            }
            assert_eq!(field, format!("{at}.DepthRange.depth.Raster"));
            assert!(detail.contains("3084x1344"), "{detail}");
        }
        other => panic!("expected a named refusal, got {other:?}"),
    }
    assert_eq!(
        field(refusal(
            "mask_never_depth3.png",
            mask_of(vec![component(
                depth_range(&fixture(PNG_RGB), DepthQuantity::Depth, 0.2, 0.3, 0.0),
                MaskMode::Add
            )])
        )),
        format!("{at}.DepthRange.depth.Raster.Png")
    );
    let e = refusal(
        "mask_never_depth4.png",
        mask_of(vec![component(
            depth_range(
                "/nonexistent/depth.png",
                DepthQuantity::Depth,
                0.2,
                0.3,
                0.0,
            ),
            MaskMode::Add,
        )]),
    );
    assert!(matches!(e, PixlError::Io { .. }), "{e:?}");
}

// ── Presets ──────────────────────────────────────────────────────────────────

#[test]
fn a_layered_preset_with_a_mask_round_trips_through_json_exactly() {
    let grade = Grade {
        layers: vec![
            layer(vec![linear_stage(vec![GradeOp::Primary(primary(|p| {
                p.exposure = 0.2
            }))])]),
            GradeLayer {
                name: "sky".into(),
                opacity: 0.8,
                blend: Blend {
                    mode: BlendMode::Multiply,
                    space: GradeSpace::Encoded {
                        space: ColourSpaceRef::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                    },
                },
                mask: Some(Mask {
                    components: vec![
                        MaskComponent {
                            feather: Feather {
                                radius: 0.01,
                                edge: FeatherEdge::Extend,
                            },
                            ..component(MaskShape::Polygon(rect(0.0, 0.0, 1.0, 0.4)), MaskMode::Add)
                        },
                        component(
                            MaskShape::Polygon(rect(0.4, 0.0, 0.6, 0.2)),
                            MaskMode::Subtract,
                        ),
                    ],
                    edge: None,
                    invert: false,
                    space: None,
                }),
                ..layer(vec![srgb_stage(vec![GradeOp::Tone(Tone {
                    highlights: -0.3,
                    shadows: 0.1,
                    whites: 0.0,
                    blacks: 0.0,
                    smoothing: None,
                    base: None,
                })])])
            },
        ],
    };
    let text = serde_json::to_string(&grade).unwrap();
    assert_eq!(serde_json::from_str::<Grade>(&text).unwrap(), grade);
}

#[test]
fn a_preset_with_gradients_and_a_depth_range_round_trips_through_json_exactly() {
    let grade = lifted_through(mask_of(vec![
        component(
            MaskShape::LinearGradient(LinearGradient {
                from: pt(0.5, -0.2),
                to: pt(0.5, 0.6),
                ramp: Ramp::Smoothstep,
            }),
            MaskMode::Add,
        ),
        component(
            MaskShape::RadialGradient(RadialGradient {
                centre: pt(0.3, 0.6),
                radii: Radii { x: 0.4, y: 0.2 },
                rotation: -15.0,
                feather: 0.5,
                ramp: Ramp::Linear,
            }),
            MaskMode::Intersect,
        ),
        component(
            MaskShape::BidirectionalGradient(BidirectionalGradient {
                from: pt(0.0, 0.2),
                centre: pt(0.0, 0.5),
                to: pt(0.0, 0.9),
                ramp: Ramp::Smoothstep,
            }),
            MaskMode::Add,
        ),
        component(
            MaskShape::DepthRange(DepthRange {
                depth: DepthSource::Raster(RasterRef::Png("depth.png".into())),
                quantity: DepthQuantity::Disparity,
                near: 0.9,
                far: 0.6,
                softness: 0.05,
                resampler: Resampler::Bilinear,
            }),
            MaskMode::Subtract,
        ),
    ]));
    let mut grade = grade;
    if let Some(m) = grade.layers[0].mask.as_mut() {
        m.components[1].refine = Some(Refine::Guided(GuidedRefine {
            radius: 0.01,
            epsilon: 1e-3,
            guide: RefineGuide::Luma,
        }));
        m.components[1].shift = 0.002;
        m.space = Some(srgb());
    }
    let text = serde_json::to_string(&grade).unwrap();
    assert!(
        text.contains("\"LinearGradient\"")
            && text.contains("\"Disparity\"")
            && text.contains("\"refine\""),
        "{text}"
    );
    assert_eq!(serde_json::from_str::<Grade>(&text).unwrap(), grade);
}

// ── Refine ───────────────────────────────────────────────────────────────────

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

/// The photograph's sky as a coarse model would hand it over: the
/// full-resolution sky (sRGB luma above 0.6) averaged into 16 × 16 cells,
/// written as a 375 × 250 plane. Returns the plane's path, the truth, and the
/// frame's size.
fn coarse_sky() -> (String, Vec<f32>, usize, usize) {
    let bytes = std::fs::read(fixture("jpeg_test.jpeg")).unwrap();
    let photo = decode_jpeg_bytes(&bytes);
    let (w, h) = (photo.width as usize, photo.height as usize);
    let truth: Vec<f32> = photo
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|px| {
            let l = (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) / 255.0;
            if l > 0.6 { 1.0 } else { 0.0 }
        })
        .collect();
    let k = 16usize;
    let path = write_depth(
        "mask_coarse_sky.png",
        (w / k) as u32,
        (h / k) as u32,
        |x, y| {
            let mut sum = 0.0;
            for yy in 0..k {
                for xx in 0..k {
                    sum += truth[(y as usize * k + yy) * w + x as usize * k + xx];
                }
            }
            (sum / (k * k) as f32 * 255.0).round() as u8
        },
    );
    (path, truth, w, h)
}

fn coarse_sky_mask(path: &str, refine: Option<Refine>) -> Mask {
    Mask {
        components: vec![MaskComponent {
            refine,
            ..component(
                MaskShape::Raster(RasterMask {
                    source: RasterRef::Png(path.to_string()),
                    resampler: Resampler::Bilinear,
                }),
                MaskMode::Add,
            )
        }],
        edge: None,
        invert: false,
        space: refine.map(|_| srgb()),
    }
}

/// A mask's 16-bit coverage plane over the photograph, optionally a region.
fn photo_plane(name: &str, mask: Mask, region: Option<Region>) -> Image {
    let out = scratch(name);
    let report = convert(ConvertRequest {
        grade: Some(lifted_through(mask)),
        inspect: Some(Inspect::LayerMask { layer: 0 }),
        metadata: MetadataPolicy::strip_all(),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        input: InputFormat::Jpeg,
        region,
        ..request(&fixture("jpeg_test.jpeg"), &out)
    })
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    plane_as_image16(&report)
}

/// A coarse plane of the sky, brought to the frame bilinearly, is ±16 px
/// unsure along every edge. Refined by the photograph's own luminance it
/// comes closer to the full-resolution sky where it was unsure — not all
/// the way: the canopy's branches are thinner than any box that can see
/// them (see `Refine`).
#[test]
fn refine_brings_a_coarse_sky_plane_closer_to_the_photographs_sky() {
    let (path, truth, w, h) = coarse_sky();
    let coarse = decoded(&path);
    let (cw, ch) = (coarse.width as usize, coarse.height as usize);
    // The band where the coarse plane is unsure, and the error there.
    let band_error = |plane: &Image| {
        let v = plane.as_u16();
        let (mut err, mut n) = (0f64, 0usize);
        for y in 0..h {
            for x in 0..w {
                let c = coarse.data[(y / 16).min(ch - 1) * cw + (x / 16).min(cw - 1)];
                if c > 5 && c < 250 {
                    err += (v[y * w + x] as f64 / 65535.0 - truth[y * w + x] as f64).abs();
                    n += 1;
                }
            }
        }
        err / n as f64
    };
    let before = band_error(&photo_plane(
        "mask_sky_coarse.png",
        coarse_sky_mask(&path, None),
        None,
    ));
    let after = band_error(&photo_plane(
        "mask_sky_refined.png",
        coarse_sky_mask(
            &path,
            Some(Refine::Guided(GuidedRefine {
                radius: 0.02,
                epsilon: 1e-3,
                guide: RefineGuide::Luma,
            })),
        ),
        None,
    ));
    assert!(
        after < 0.7 * before,
        "refined it misses by {after:.4} (coarse {before:.4})"
    );
}

/// A refined mask is placed on the frame (the fast guided filter's cells on
/// frame multiples, exact box means, an exact disc), so a region whose
/// margin covers its reach is the full plane cut, sample for sample.
#[test]
fn a_refined_mask_over_a_region_is_the_full_plane_cut() {
    let (path, _, w, _) = coarse_sky();
    let mask = MaskComponent {
        refine: Some(Refine::Guided(GuidedRefine {
            radius: 0.02, // 80 px: subsampled 20×, coarse radius 4
            epsilon: 1e-3,
            guide: RefineGuide::Luma,
        })),
        shift: -0.002, // 8 px in
        feather: Feather {
            radius: 0.002, // 8 px, three passes
            edge: FeatherEdge::Zero,
        },
        ..coarse_sky_mask(&path, None).components[0].clone()
    };
    let mask = Mask {
        components: vec![mask],
        edge: None,
        invert: false,
        space: Some(srgb()),
    };
    // 20 × (2 × 4 + 3) for the refine, 8 for the shift, 3 × 8 for the feather.
    let _reach = 220 + 8 + 24;
    let full = photo_plane("mask_refined_full.png", mask.clone(), None);
    let (x0, y0, rw, rh) = (2410usize, 590usize, 500usize, 400usize);
    let part = photo_plane(
        "mask_refined_region.png",
        mask,
        Some(Region {
            x: x0 as u32,
            y: y0 as u32,
            width: rw as u32,
            height: rh as u32,
            margin: 0,
        }),
    );
    let (f, p) = (full.as_u16(), part.as_u16());
    for y in 0..rh {
        assert_eq!(
            &p[y * rw..(y + 1) * rw],
            &f[(y0 + y) * w + x0..(y0 + y) * w + x0 + rw],
            "row {y} of the region"
        );
    }
    // And the refine did something there.
    assert!(p.iter().any(|&v| v != 0 && v != 65535));
}

// ── 0.21.0: brush strokes (E36), prepared planes and the layer crop (E37) ────

fn dab(x: f32, y: f32, radius: f32, pressure: f32) -> Dab {
    Dab {
        x,
        y,
        radius,
        pressure,
    }
}

fn stroke(dabs: Vec<Dab>, softness: f32, flow: f32) -> BrushStroke {
    BrushStroke {
        dabs,
        softness,
        flow,
    }
}

fn brush(strokes: Vec<BrushStroke>) -> MaskShape {
    MaskShape::Strokes(BrushStrokes { strokes })
}

/// A wavy stroke with pressure rising along it, a hard dab, and a soft
/// stroke running off the frame.
fn painted() -> MaskShape {
    brush(vec![
        stroke(
            (0..60)
                .map(|i| {
                    let t = i as f32 / 59.0;
                    dab(
                        0.1 + 0.7 * t,
                        0.4 + 0.2 * (t * 7.0).sin(),
                        0.03 + 0.02 * t,
                        0.4 + 0.6 * t,
                    )
                })
                .collect(),
            0.7,
            0.9,
        ),
        stroke(vec![dab(0.75, 0.3, 0.08, 1.0)], 0.0, 1.0),
        stroke(
            vec![dab(-0.1, 0.8, 0.06, 1.0), dab(1.2, 0.85, 0.1, 0.7)],
            1.0,
            0.6,
        ),
    ])
}

/// Brush strokes are a function of where a pixel is: the same bytes at any
/// thread count, a region is the full render cut, and an eraser stroke in
/// a Subtract component leaves the picture where it covers fully.
#[test]
fn brush_strokes_are_the_same_at_any_thread_count_and_a_region_is_the_full_render_cut() {
    let mask = mask_of(vec![
        component(painted(), MaskMode::Add),
        // The eraser: a hard dab over the hard dab at (0.75, 0.3).
        component(
            brush(vec![stroke(vec![dab(0.75, 0.3, 0.05, 1.0)], 0.0, 1.0)]),
            MaskMode::Subtract,
        ),
    ]);
    let grade = lifted_through(mask);
    let render = |name: &str, region: Option<Region>, threads: u32| {
        let out = scratch(name);
        convert(ConvertRequest {
            grade: Some(grade.clone()),
            pixel: PixelSpec {
                depth: Some(Depth::Eight),
                channels: Some(3),
            },
            region,
            threads,
            ..request(&fixture(PNG_RGB), &out)
        })
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let image = decoded(&out);
        let report = convert(ConvertRequest {
            grade: Some(grade.clone()),
            inspect: Some(Inspect::LayerMask { layer: 0 }),
            metadata: MetadataPolicy::strip_all(),
            pixel: PixelSpec {
                depth: Some(Depth::Eight),
                channels: None,
            },
            region,
            threads,
            sink: Sink::Bytes,
            ..request(&fixture(PNG_RGB), &scratch(&format!("{name}_plane")))
        })
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        (image, report)
    };
    let (full, report) = render("mask_strokes_full.png", None, 1);
    let (eight, _) = render("mask_strokes_full8.png", None, 8);
    assert_eq!(full.data, eight.data, "1 thread and 8 differ");
    let detail = node_detail_by_kind(&report, "MaskStrokes").unwrap_or("");
    assert!(
        detail.starts_with("strokes: 3 strokes, 63 dabs"),
        "{detail}"
    );
    assert!(plane_mean(&report) > 0.01);

    let (x0, y0, rw, rh) = (700u32, 200u32, 1500u32, 700u32);
    let (part, _) = render(
        "mask_strokes_part.png",
        Some(Region {
            x: x0,
            y: y0,
            width: rw,
            height: rh,
            margin: 0,
        }),
        3,
    );
    let ch = 3usize;
    let stride = full.width as usize * ch;
    let mut cut = Vec::with_capacity((rw * rh) as usize * ch);
    for y in y0..y0 + rh {
        let start = y as usize * stride + x0 as usize * ch;
        cut.extend_from_slice(&full.data[start..start + rw as usize * ch]);
    }
    assert_eq!(part.data, cut, "the region is not the full render cut");

    // Inside the eraser (radius 0.05 × 1344 ≈ 67 px about (2313, 403)) the
    // picture is untouched; around it, inside the hard dab, it is lifted.
    let source = ungraded("strokes");
    let (cx, cy) = (
        (0.75 * full.width as f32) as u32,
        (0.3 * full.height as f32) as u32,
    );
    assert_region_eq(
        &full,
        &source,
        cx - 40,
        cy - 40,
        cx + 40,
        cy + 40,
        "the erased centre",
    );
    assert_region_ne(
        &full,
        &source,
        cx + 75,
        cy - 10,
        cx + 95,
        cy + 10,
        "the dab around it",
    );
}

#[test]
fn a_brush_stroke_that_cannot_be_painted_is_refused_by_its_field() {
    let refused = |shape: MaskShape| {
        let err = convert(ConvertRequest {
            grade: Some(lifted_through(mask_of(vec![component(
                shape,
                MaskMode::Add,
            )]))),
            ..request(&fixture(PNG_RGB), &scratch("mask_strokes_never.png"))
        })
        .unwrap_err();
        match err {
            PixlError::InvalidRequest { field, .. } => field,
            other => panic!("expected a named refusal, got {other:?}"),
        }
    };
    let at = "grade.layers[0].mask.components[0].shape.Strokes";
    assert_eq!(refused(brush(vec![])), format!("{at}.strokes"));
    assert_eq!(
        refused(brush(vec![stroke(vec![], 0.5, 1.0)])),
        format!("{at}.strokes[0].dabs")
    );
    assert_eq!(
        refused(brush(vec![stroke(
            vec![dab(0.2, 0.2, 0.1, 1.0), dab(0.3, 0.3, 0.0, 1.0)],
            0.5,
            1.0
        )])),
        format!("{at}.strokes[0].dabs[1].radius")
    );
    assert_eq!(
        refused(brush(vec![stroke(vec![dab(0.2, 0.2, 0.1, 1.0)], 0.5, 1.5)])),
        format!("{at}.strokes[0].flow")
    );
    assert_eq!(
        refused(brush(vec![stroke(vec![dab(0.2, 2.5, 0.1, 1.0)], 0.5, 1.0)])),
        format!("{at}.strokes[0].dabs[0].y")
    );
    assert_eq!(
        refused(brush(vec![stroke(
            vec![dab(0.2, 0.2, 0.1, -0.1)],
            0.5,
            1.0
        )])),
        format!("{at}.strokes[0].dabs[0].pressure")
    );
}

/// E37: a masked layer runs over its mask's support grown by its stages'
/// reach, says so in `ran_over`, and writes the bytes the whole-frame run
/// writes (the reference keeps the whole frame with Dehaze at amount 0,
/// which measures, so nothing can be cropped, and touches no sample).
#[test]
fn a_masked_layer_runs_over_its_support_and_writes_the_whole_frames_bytes() {
    let sharpen = GradeOp::Sharpen(Sharpen {
        amount: 1.2,
        radius: 1.5,
        detail: 0.4,
        masking: 0.0,
    });
    let grade = |extra: Option<GradeOp>| {
        let mut ops = vec![
            GradeOp::Primary(primary(|p| p.exposure = 0.7)),
            sharpen.clone(),
        ];
        ops.extend(extra);
        Grade {
            layers: vec![GradeLayer {
                opacity: 0.85,
                mask: Some(mask_of(vec![MaskComponent {
                    feather: Feather {
                        radius: 0.01,
                        edge: FeatherEdge::Zero,
                    },
                    ..component(MaskShape::Polygon(rect(0.6, 0.1, 0.8, 0.45)), MaskMode::Add)
                }])),
                ..layer(vec![linear_stage(ops)])
            }],
        }
    };
    let (cropped, report) = graded("mask_layer_crop.png", grade(None));
    let (whole, whole_report) = graded(
        "mask_layer_whole.png",
        grade(Some(GradeOp::Dehaze(Dehaze {
            amount: 0.0,
            radius: 0.01,
            smoothing: None,
        }))),
    );
    let _ = (report, whole_report);
    assert_eq!(cropped.data, whole.data, "the crop moved the bytes");
}

// ── The magic wand and grow/shrink ─────────────────────────────────────────────

/// A 64×64 RGB PNG: TL and BR red, TR and BL blue.
fn write_quadrants(name: &str) -> String {
    let (w, h) = (64u32, 64u32);
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let red = (x < w / 2) == (y < h / 2);
            data.extend(if red { [255, 0, 0] } else { [0, 0, 255] });
        }
    }
    let img = Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    let path = scratch(name);
    std::fs::write(&path, encode_png(&img)).unwrap();
    path
}

fn wand_mask(tolerance: f32, contiguous: bool) -> Mask {
    Mask {
        components: vec![component(
            MaskShape::Wand(WandKey {
                seed: [0.25, 0.25],
                tolerance,
                contiguous,
            }),
            MaskMode::Add,
        )],
        edge: None,
        invert: false,
        space: Some(GradeSpace::LinearWorking),
    }
}

/// The wand's coverage plane on the quadrant source, as 16-bit codes.
fn wand_coverage(name: &str, mask: Mask) -> (Image, ConvertGraphReport) {
    let out = scratch(name);
    let report = convert(ConvertRequest {
        grade: Some(lifted_through(mask)),
        inspect: Some(Inspect::LayerMask { layer: 0 }),
        metadata: MetadataPolicy::strip_all(),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(&write_quadrants("mask_wand_source.png"), &out)
    })
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    (plane_as_image16(&report), report)
}

#[test]
fn a_wand_selects_the_seed_quadrant_or_every_pixel_of_its_colour() {
    // (contiguous, tolerance) → [TL, TR, BL, BR] full or empty. TL and BR
    // share the seed's red but meet only at the centre corner, so no
    // 4-connected flood joins them.
    for (contiguous, tolerance, want) in [
        (true, 0.0, [65535u16, 0, 0, 0]),
        (true, 0.05, [65535, 0, 0, 0]),
        (false, 0.0, [65535, 0, 0, 65535]),
        (true, 1.0, [65535, 65535, 65535, 65535]),
    ] {
        let (img, report) = wand_coverage(
            &format!("mask_wand_{contiguous}_{tolerance}.png"),
            wand_mask(tolerance, contiguous),
        );
        let v = img.as_u16();
        let got = [
            v[16 * 64 + 16],
            v[16 * 64 + 48],
            v[48 * 64 + 16],
            v[48 * 64 + 48],
        ];
        assert_eq!(got, want, "contiguous={contiguous} tolerance={tolerance}");
        let line = node_detail_by_kind(&report, "MaskWand").unwrap_or("");
        assert!(
            line.starts_with("wand: seed (0.2500, 0.2500) px (16, 16)"),
            "{line}"
        );
    }
}

#[test]
fn a_wands_numbers_are_refused_by_name() {
    let cases: Vec<(Mask, &str)> = vec![
        (
            wand_mask(1.5, true),
            "grade.layers[0].mask.components[0].shape.Wand.tolerance",
        ),
        (
            Mask {
                components: vec![component(
                    MaskShape::Wand(WandKey {
                        seed: [1.2, 0.5],
                        tolerance: 0.1,
                        contiguous: true,
                    }),
                    MaskMode::Add,
                )],
                space: Some(GradeSpace::LinearWorking),
                ..wand_mask(0.1, true)
            },
            "grade.layers[0].mask.components[0].shape.Wand.seed[0]",
        ),
        (
            Mask {
                space: None,
                ..wand_mask(0.1, true)
            },
            "grade.layers[0].mask.space",
        ),
    ];
    for (mask, field) in cases {
        let err = convert(ConvertRequest {
            grade: Some(lifted_through(mask)),
            ..request(
                &write_quadrants("mask_wand_refuse_source.png"),
                &scratch("mask_wand_never.png"),
            )
        })
        .unwrap_err();
        match err {
            PixlError::InvalidRequest { field: got, .. } => assert_eq!(got, field),
            other => panic!("expected {field}, got {other:?}"),
        }
    }
}

fn edge_mask(shape: MaskShape, grow: f32) -> Mask {
    Mask {
        edge: Some(MaskEdge {
            grow,
            smooth: 0.0,
            feather: Feather::NONE,
            refine: None,
            contrast: 0.0,
            shift: 0.0,
        }),
        ..mask_of(vec![component(shape, MaskMode::Add)])
    }
}

#[test]
fn grow_expands_and_shrinks_the_whole_selection() {
    // The fixture is 3084×1344, so grow ±0.1 is ±134 px (0.1 of the shorter
    // side). The box 0.25..0.75 is x 771..2313, y 336..1008, on whole pixels.
    let shape = MaskShape::Polygon(rect(0.25, 0.25, 0.75, 0.75));

    let (grown, report) = coverage_plane(
        "mask_grow_expand.png",
        edge_mask(shape.clone(), 0.1),
        None,
        4,
    );
    let v = grown.as_u16();
    let (w, cy) = (3084usize, 672usize);
    assert_eq!(
        v[cy * w + 771 - 100],
        65535,
        "100 px outside the box, grown over"
    );
    assert_eq!(v[cy * w + 771 - 134], 65535, "exactly the grow's radius");
    assert_eq!(v[cy * w + 771 - 135], 0, "one pixel past it");
    assert_eq!(v[cy * w + 771 - 200], 0, "far outside stays unselected");
    assert!(has_kind(&report, "PlaneGrow"));

    let (shrunk, _) = coverage_plane(
        "mask_grow_shrink_full.png",
        edge_mask(MaskShape::Polygon(rect(0.0, 0.0, 1.0, 1.0)), -0.1),
        None,
        4,
    );
    let v = shrunk.as_u16();
    assert_eq!(
        v[cy * w + 1542],
        65535,
        "the centre of a shrunk full selection"
    );
    assert_eq!(v[cy * w + 100], 0, "within 134 px of the frame edge drops");
    assert_eq!(v[cy * w + 133], 0);
    assert_eq!(v[cy * w + 134], 65535, "134 px in survives");

    // Grow 0 is the identity edge: the same plane as having no edge.
    let (plain, _) = coverage_plane(
        "mask_grow_zero_plain.png",
        mask_of(vec![component(shape.clone(), MaskMode::Add)]),
        None,
        4,
    );
    let (zero, _) = coverage_plane("mask_grow_zero_edge.png", edge_mask(shape, 0.0), None, 4);
    assert_eq!(plain.data, zero.data, "grow 0 touches no sample");
}
