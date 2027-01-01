//! Framing's perspective transform, end to end: the homography it states,
//! the outside policies, the widened kernel, and what may not be combined.
//!
//! The homography is written out here a second time from `Transform`'s
//! documentation rather than borrowed from the engine: a scene whose red and
//! green *are* its coordinates is photographed through a known transform,
//! and the correction must hand every pixel its own coordinates back.

use pixl_engine::graph::Value;
use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use std::path::PathBuf;
use std::sync::OnceLock;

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

fn decoded(path: &str) -> Image {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    decode_png_bytes(&bytes)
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

fn write_png(name: &str, img: &Image) -> String {
    let path = scratch(name);
    let bytes = encode_png(img);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn written(r: &ConvertGraphReport) -> Vec<u8> {
    match &r.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn sink_dims(r: &ConvertGraphReport) -> (u32, u32) {
    let detail = r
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
        .map(|s| s.parse().unwrap());
    (it.next().unwrap(), it.next().unwrap())
}

fn framing_detail(r: &ConvertGraphReport) -> Option<&str> {
    r.render
        .nodes
        .iter()
        .find(|n| n.kind == "Framing")
        .and_then(|n| n.detail.as_deref())
}

fn debug_num(detail: &str, key: &str) -> f64 {
    let at = detail
        .find(&format!("{key}: "))
        .unwrap_or_else(|| panic!("no {key} in {detail:?}"));
    let rest = &detail[at + key.len() + 2..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e'))
        .unwrap_or(rest.len());
    rest[..end]
        .parse()
        .unwrap_or_else(|_| panic!("{key} in {detail:?}"))
}

fn field_of(r: Result<ConvertGraphReport, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { mut field, .. }) => {
            if let Some(rest) = field.strip_prefix("nodes[")
                && let Some(end) = rest.find("].")
            {
                field = rest[end + 2..].to_string();
            }
            field
        }
        Err(PixlError::Unsupported { operation, .. }) => operation,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

fn image16(w: u32, h: u32, ch: u8, f: impl Fn(f64, f64) -> [f64; 4]) -> Image {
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

fn samples(img: &Image) -> Vec<f64> {
    img.data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes([b[0], b[1]]) as f64 / 65535.0)
        .collect()
}

fn linear_srgb() -> ColourPolicy {
    ColourPolicy::Assign {
        to: ColourSpaceRef::LinearSrgb,
    }
}

fn framing(transform: Transform, outside: Outside) -> Framing {
    Framing {
        orientation: Orientation::Normal,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Lanczos3,
        crop: None,
        transform: Some(transform),
        outside: Some(outside),
    }
}

/// `Transform`'s picture → canvas map, as its documentation states it.
fn forward(t: &Transform, w: u32, h: u32, (x, y): (f64, f64)) -> Option<(f64, f64)> {
    let (w, h) = (w as f64, h as f64);
    let (cx, cy) = (w / 2.0, h / 2.0);
    let f = t.focal as f64 * w.hypot(h);
    let (a, b, g) = (
        (t.vertical as f64).to_radians(),
        (t.horizontal as f64).to_radians(),
        (t.rotate as f64).to_radians(),
    );
    let d = [x - cx, y - cy, f];
    // R_y(β), then R_x(α), then R_z(γ).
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
    if d[2] <= 0.0 {
        return None;
    }
    let (px, py) = (f * d[0] / d[2], f * d[1] / d[2]);
    let stretch = 2f64.powf(t.aspect as f64 / 2.0);
    let s = t.scale as f64;
    Some((
        cx + s * stretch * px + t.offset.x as f64 * w,
        cy + s / stretch * py + t.offset.y as f64 * h,
    ))
}

/// The picture point a canvas point shows: Newton on `forward`.
fn inverse(t: &Transform, w: u32, h: u32, q: (f64, f64)) -> (f64, f64) {
    let mut p = q;
    for _ in 0..50 {
        let f = forward(t, w, h, p).unwrap();
        let (ex, ey) = (f.0 - q.0, f.1 - q.1);
        if ex.abs() < 1e-10 && ey.abs() < 1e-10 {
            break;
        }
        let e = 1e-4;
        let fx = forward(t, w, h, (p.0 + e, p.1)).unwrap();
        let fy = forward(t, w, h, (p.0, p.1 + e)).unwrap();
        let (a, b) = ((fx.0 - f.0) / e, (fy.0 - f.0) / e);
        let (c, d) = ((fx.1 - f.1) / e, (fy.1 - f.1) / e);
        let det = a * d - b * c;
        p = (
            p.0 - (d * ex - b * ey) / det,
            p.1 - (-c * ex + a * ey) / det,
        );
    }
    p
}

fn encode_coord(c: f64, len: u32) -> f64 {
    (c / len as f64 + 0.5) / 2.0
}

fn decode_coord(v: f64, len: u32) -> f64 {
    (2.0 * v - 0.5) * len as f64
}

fn keystone() -> Transform {
    Transform {
        vertical: 10.0,
        horizontal: -6.0,
        rotate: 1.5,
        focal: 0.9,
        aspect: 0.1,
        scale: 1.05,
        offset: Point { x: 0.01, y: -0.02 },
    }
}

// ── The map ──────────────────────────────────────────────────────────────────

#[test]
fn a_keystoned_scene_is_rectified_within_a_tenth_of_a_pixel() {
    let (w, h) = (360u32, 240u32);
    let t = keystone();
    // The picture a camera turned by `t` took: its pixel p shows the scene
    // point the correction will put p at.
    let picture = image16(w, h, 3, |x, y| {
        let (sx, sy) = forward(&t, w, h, (x, y)).unwrap();
        [encode_coord(sx, w), encode_coord(sy, h), 0.5, 1.0]
    });
    let src = write_png("transform_scene.png", &picture);
    for kernel in [
        Resampler::Bilinear,
        Resampler::CatmullRom,
        Resampler::Lanczos3,
    ] {
        let out = scratch("transform_scene_out.png");
        let the_framing = Framing {
            rotate_resampler: kernel,
            ..framing(t, Outside::Crop)
        };
        let crop = framing_crop(the_framing, w, h).unwrap();
        let r = convert(ConvertRequest {
            colour: linear_srgb(),
            framing: Some(the_framing),
            ..request(&src, &out)
        })
        .unwrap();
        assert_eq!(sink_dims(&r), (crop.width, crop.height));
        assert!(
            framing_detail(&r)
                .map(|d| d.contains("transform: Some("))
                .unwrap_or(true),
            "the transform is reported"
        );
        let got = samples(&decoded(&out));
        let mut worst = 0f64;
        let mut checked = 0;
        for j in 0..crop.height {
            for i in 0..crop.width {
                let q = ((crop.x + i) as f64 + 0.5, (crop.y + j) as f64 + 0.5);
                let at = ((j * crop.width + i) * 3) as usize;
                let (x, y) = (decode_coord(got[at], w), decode_coord(got[at + 1], h));
                // Only where the picture point lies well inside the picture.
                let p = inverse(&t, w, h, q);
                let inside =
                    (4.0..w as f64 - 4.0).contains(&p.0) && (4.0..h as f64 - 4.0).contains(&p.1);
                if !inside {
                    continue;
                }
                worst = worst.max((x - q.0).hypot(y - q.1));
                checked += 1;
            }
        }
        assert!(checked > (crop.width * crop.height / 2) as usize);
        eprintln!("{kernel:?}: worst {worst:.4} px over {checked} pixels");
        assert!(worst < 0.1, "{kernel:?}: a pixel is {worst:.3} px off");
    }
}

#[test]
fn an_identity_transform_resamples_nothing() {
    let src = fixture("sfsfs.png");
    let (a, b) = (scratch("transform_id_a.png"), scratch("transform_id_b.png"));
    convert(request(&src, &a)).unwrap();
    let r = convert(ConvertRequest {
        framing: Some(framing(Transform::IDENTITY, Outside::Refuse)),
        ..request(&src, &b)
    })
    .unwrap();
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    assert!(
        !r.render.nodes.iter().any(|n| n.kind == "Framing"),
        "an identity framing is a wire"
    );
}

// ── Outside ──────────────────────────────────────────────────────────────────

#[test]
fn crop_keeps_the_largest_clean_rectangle_and_one_pixel_more_is_refused() {
    let (w, h) = (3084u32, 1344u32);
    let turned = Framing {
        rotate_degrees: 2.0,
        crop: Some(CropRect {
            x: 0.1,
            y: 0.0,
            width: 0.8,
            height: 1.0,
        }),
        ..framing(keystone(), Outside::Crop)
    };
    let rect = framing_crop(turned, w, h).unwrap();
    // Inside the stated crop, about its centre, at its aspect.
    assert!(rect.x >= 308 && rect.x + rect.width <= 2776, "{rect:?}");
    let stated_aspect = (0.8 * 3084.0) / 1344.0;
    let aspect = rect.width as f64 / rect.height as f64;
    // The rectangle's edges are whole canvas pixels, so its aspect can sit
    // a few tenths of a percent off the stated fractional crop's.
    assert!(
        (aspect - stated_aspect).abs() < 0.02,
        "{aspect} vs {stated_aspect}"
    );
    // The same rectangle under Refuse fits; a pixel more on every side does not.
    let as_crop = |r: MaskBounds| CropRect {
        x: r.x as f32 / w as f32,
        y: r.y as f32 / h as f32,
        width: r.width as f32 / w as f32,
        height: r.height as f32 / h as f32,
    };
    let refuse = |r: MaskBounds| Framing {
        crop: Some(as_crop(r)),
        outside: Some(Outside::Refuse),
        ..turned
    };
    refuse(rect).check_fits(w, h).unwrap();
    let grown = MaskBounds {
        x: rect.x - 1,
        y: rect.y.saturating_sub(1),
        width: rect.width + 2,
        height: (rect.height + 2).min(h - rect.y.saturating_sub(1)),
    };
    match refuse(grown).check_fits(w, h) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "framing.crop"),
        other => panic!("{other:?}"),
    }
    // And convert outputs exactly that rectangle.
    let out = scratch("transform_crop.png");
    let r = convert(ConvertRequest {
        framing: Some(turned),
        ..request(&fixture("sfsfs.png"), &out)
    })
    .unwrap();
    assert_eq!(framing_crop(turned, w, h).unwrap(), rect);
    assert_eq!(sink_dims(&r), (rect.width, rect.height));
    assert_eq!(decoded(&out).width, rect.width);
}

#[test]
fn transparent_keeps_the_canvas_and_clears_what_has_no_picture() {
    let out = scratch("transform_transparent.png");
    let r = convert(ConvertRequest {
        framing: Some(Framing {
            rotate_degrees: 10.0,
            ..framing(keystone(), Outside::Transparent)
        }),
        pixel: PixelSpec {
            depth: None,
            channels: Some(4),
        },
        ..request(&fixture("sfsfs.png"), &out)
    })
    .unwrap();
    assert_eq!(sink_dims(&r), (3084, 1344));
    let detail = framing_detail(&r).expect("framing reports");
    let outside_pixels = debug_num(detail, "outside_pixels") as u64;
    assert!(outside_pixels > 0);
    let img = decoded(&out);
    let alpha = |x: u32, y: u32| img.data[((y * img.width + x) * 4 + 3) as usize];
    assert_eq!(alpha(1542, 672), 255, "the centre is picture");
    let zero = (0..img.height)
        .flat_map(|y| (0..img.width).map(move |x| (x, y)))
        .filter(|&(x, y)| alpha(x, y) == 0)
        .count() as u64;
    assert!(
        zero >= outside_pixels && zero <= outside_pixels + outside_pixels / 500,
        "{zero} transparent for {outside_pixels} outside"
    );
    // Without alpha it is refused by the field that would add it.
    assert_eq!(
        field_of(convert(ConvertRequest {
            framing: Some(framing(keystone(), Outside::Transparent)),
            pixel: PixelSpec {
                depth: None,
                channels: Some(3),
            },
            ..request(&fixture("sfsfs.png"), &out)
        })),
        "pixel.channels"
    );
}

#[test]
fn a_crop_past_the_horizon_is_refused_by_name() {
    let steep = Transform {
        vertical: 70.0,
        focal: 0.1,
        ..Transform::IDENTITY
    };
    match framing(steep, Outside::Refuse).check_fits(3084, 1344) {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert_eq!(field, "framing.transform");
            assert!(detail.contains("horizon"), "{detail}");
        }
        other => panic!("{other:?}"),
    }
}

// ── The widened kernel ───────────────────────────────────────────────────────

#[test]
fn a_squeeze_averages_fine_detail_instead_of_aliasing_it() {
    // Alternate columns 0 and 1 in linear light, shrunk 2.5×: the answer is
    // their mean, 0.5, not a beat pattern.
    let (w, h) = (400u32, 200u32);
    let stripes = image16(w, h, 3, |x, _| {
        let v = (x.floor() as u32 % 2) as f64;
        [v, v, v, 1.0]
    });
    let src = write_png("transform_stripes.png", &stripes);
    let out = scratch("transform_stripes_out.png");
    let squeeze = Transform {
        scale: 0.4,
        ..Transform::IDENTITY
    };
    let the_framing = framing(squeeze, Outside::Crop);
    let crop = framing_crop(the_framing, w, h).unwrap();
    let r = convert(ConvertRequest {
        colour: linear_srgb(),
        framing: Some(the_framing),
        ..request(&src, &out)
    })
    .unwrap();
    let max_minification = debug_num(
        framing_detail(&r).expect("framing reports"),
        "max_minification",
    );
    assert!((max_minification - 2.5).abs() < 0.01, "{max_minification}");
    let got = samples(&decoded(&out));
    let (cw, ch) = (crop.width as usize, crop.height as usize);
    let mut worst = 0f64;
    for j in 3..ch - 3 {
        for i in 3..cw - 3 {
            worst = worst.max((got[(j * cw + i) * 3] - 0.5).abs());
        }
    }
    eprintln!("a 2.5× squeeze of 1-px stripes: within {worst:.4} of their mean");
    assert!(worst < 0.03, "stripes survive the squeeze: {worst}");
}

// ── Composition ──────────────────────────────────────────────────────────────

#[test]
fn an_inspection_plane_follows_the_transform() {
    let (w, h) = (3084u32, 1344u32);
    let half = Mask {
        components: vec![MaskComponent {
            shape: MaskShape::Polygon(Polygon {
                contours: vec![Contour {
                    points: vec![
                        Point { x: 0.0, y: 0.0 },
                        Point { x: 0.5, y: 0.0 },
                        Point { x: 0.5, y: 1.0 },
                        Point { x: 0.0, y: 1.0 },
                    ],
                }],
                fill_rule: FillRule::NonZero,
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
        space: None,
    };
    let grade = Grade {
        layers: vec![GradeLayer {
            name: "half".into(),
            enabled: true,
            opacity: 1.0,
            mask: Some(half),
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: 1.0,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    };
    let yaw = Transform {
        horizontal: 8.0,
        ..Transform::IDENTITY
    };
    let the_framing = framing(yaw, Outside::Crop);
    let crop = framing_crop(the_framing, w, h).unwrap();
    let r = convert(ConvertRequest {
        grade: Some(grade),
        inspect: Some(Inspect::Beside {
            mask: MaskProbe::LayerMask { layer: 0 },
            depth: Depth::F32,
        }),
        metadata: MetadataPolicy::strip_all(),
        framing: Some(the_framing),
        sink: Sink::Bytes,
        ..request(&fixture("sfsfs.png"), "")
    })
    .unwrap();
    let plane = match r
        .render
        .outputs
        .iter()
        .find(|(name, _)| name == "beside")
        .map(|(_, v)| v)
    {
        Some(Value::Image(img)) => img,
        other => panic!("no beside image: {other:?}"),
    };
    assert_eq!(plane.channels, 1);
    let pw = plane.rect.width as usize;
    let data = plane.rgb.cpu().unwrap();
    // Along the middle row the plane falls from 1 to 0 where the mask's
    // edge (x = W/2 of the picture) lands on the canvas.
    let row = (h / 2 - crop.y) as usize;
    let at = |i: usize| data[row * pw + i];
    let crossing = (0..pw - 1)
        .find(|&i| at(i) >= 0.5 && at(i + 1) < 0.5)
        .expect("an edge") as f64
        + 1.0
        + crop.x as f64;
    let want = forward(&yaw, w, h, (w as f64 / 2.0, h as f64 / 2.0))
        .unwrap()
        .0;
    assert!(
        (crossing - want).abs() < 1.5,
        "edge at {crossing}, expected {want}"
    );
}

#[test]
fn a_lens_and_a_transform_are_two_warps_and_threads_change_nothing() {
    let src = fixture("sfsfs.png");
    let lens = LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: 0.03 },
            geometry: LensGeometry {
                centre: Point { x: 0.5, y: 0.5 },
                unit: RadiusUnit::HalfShorterSide,
            },
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Bilinear),
        flat_field: None,
    };
    let (one, many) = (scratch("transform_t1.png"), scratch("transform_t7.png"));
    for (threads, out) in [(1, &one), (7, &many)] {
        let r = convert(ConvertRequest {
            lens: Some(lens.clone()),
            framing: Some(framing(keystone(), Outside::Crop)),
            threads,
            limits: None,
            ..request(&src, out)
        })
        .unwrap();
        assert!(
            r.render.nodes.iter().any(|n| n.kind == "LensCorrection")
                && r.render.nodes.iter().any(|n| n.kind == "Framing"),
            "both warps ran"
        );
    }
    assert_eq!(std::fs::read(&one).unwrap(), std::fs::read(&many).unwrap());
}

// ── Refusals ─────────────────────────────────────────────────────────────────

#[test]
fn framing_is_refused_by_name_where_it_cannot_run() {
    let src = fixture("sfsfs.png");
    let out = scratch("transform_refused.png");
    // A transform needs a policy for what it leaves empty.
    assert_eq!(
        field_of(convert(ConvertRequest {
            framing: Some(Framing {
                outside: None,
                ..framing(keystone(), Outside::Crop)
            }),
            ..request(&src, &out)
        })),
        "framing.outside"
    );
    // And a policy with nothing to apply to is refused.
    assert_eq!(
        field_of(convert(ConvertRequest {
            framing: Some(Framing {
                transform: None,
                ..framing(keystone(), Outside::Crop)
            }),
            ..request(&src, &out)
        })),
        "framing.outside"
    );
    // Out of range, by the value's own name.
    assert_eq!(
        field_of(convert(ConvertRequest {
            framing: Some(framing(
                Transform {
                    vertical: 85.0,
                    ..keystone()
                },
                Outside::Crop
            )),
            ..request(&src, &out)
        })),
        "framing.transform.vertical"
    );
    // A region is of the framed output, and must fit it.
    assert_eq!(
        field_of(convert(ConvertRequest {
            framing: Some(framing(keystone(), Outside::Crop)),
            region: Some(Region {
                x: 0,
                y: 0,
                width: 100_000,
                height: 64,
                margin: 0,
            }),
            ..request(&src, &out)
        })),
        "region"
    );
}

// ── Regions ──────────────────────────────────────────────────────────────────

/// A region of a transformed photo is a rectangle of the framed output, and
/// is the full transformed render cut, byte for byte: where the keystone's
/// warp widens its taps, at the frame's edge, and (`Transparent`) where the
/// canvas has no picture behind it.
#[test]
fn a_region_of_a_transformed_photo_is_the_full_render_cut() {
    let src = fixture("sfsfs.png");
    let render = |outside: Outside, kernel: Resampler, region: Option<Region>| {
        let report = convert(ConvertRequest {
            sink: Sink::Bytes,
            encode: Encode::Pixels {
                sample: PixelSample::U16,
            },
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: Some(if outside == Outside::Transparent {
                    4
                } else {
                    3
                }),
            },
            metadata: MetadataPolicy::preserve_all(),
            framing: Some(Framing {
                rotate_resampler: kernel,
                ..framing(keystone(), outside)
            }),
            region,
            threads: 5,
            limits: None,
            ..request(&src, "")
        })
        .unwrap_or_else(|e| panic!("{outside:?} {kernel:?}: {e:?}"));
        (written(&report), sink_dims(&report).0, sink_dims(&report).1)
    };
    for (outside, kernel) in [
        (Outside::Crop, Resampler::Lanczos3),
        (Outside::Transparent, Resampler::CatmullRom),
        (Outside::Transparent, Resampler::Nearest),
    ] {
        let (full, fw, fh) = render(outside, kernel, None);
        // A corner and the middle of whatever the framing outputs.
        for (x, y, w, h) in [(0, 0, fw / 4, fh / 4), (fw / 2, fh / 2, fw / 5, fh / 5)] {
            let r = Region {
                x,
                y,
                width: w,
                height: h,
                margin: 0,
            };
            let (part, pw, _) = render(outside, kernel, Some(r));
            assert_eq!(pw, w);
            let px = part.len() / (w * h) as usize;
            let mut cut = Vec::new();
            for row in y..y + h {
                let start = (row as usize * fw as usize + x as usize) * px;
                cut.extend_from_slice(&full[start..start + w as usize * px]);
            }
            assert!(
                part == cut,
                "{outside:?} {kernel:?}: the region at {x},{y} is not the cut"
            );
        }
    }
}
