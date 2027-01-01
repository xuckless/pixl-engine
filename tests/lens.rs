//! Lens corrections, end to end.
//!
//! The geometric tests build their pictures from the models' formulas,
//! written out here a second time rather than borrowed from the engine: a
//! scene whose red and green *are* its x and y coordinates (linear light,
//! 16 bits, so a sample is a position to a hundredth of a pixel) is
//! distorted by a known model, and the correction must hand every pixel its
//! own coordinates back.

use pixl_engine::graph::Uid;
use pixl_engine::graph::lower::convert::ConvertGraphReport;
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
    assert!(
        path.exists(),
        "missing fixture {}: these tests run against real images, not synthetic ones",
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
    out
}

fn write_png(name: &str, img: &Image) -> String {
    let path = scratch(name);
    std::fs::write(&path, encode_png(img)).unwrap();
    path
}

fn field_of<T: std::fmt::Debug>(r: Result<T, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => operation,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

/// The lens report the graph's `LensCorrection` node made, held to the pure
/// `lens_frame` plan for the same lens and canvas.
fn checked_lens(
    report: &ConvertGraphReport,
    lens: &LensCorrection,
    width: u32,
    height: u32,
    threads: u32,
) -> LensReport {
    let expected = lens_frame(lens.clone(), width, height, threads, None).unwrap();
    let node = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "LensCorrection")
        .unwrap_or_else(|| panic!("no LensCorrection node in {:?}", report.render.nodes));
    let detail = format!("{expected:?}");
    assert_eq!(
        node.detail.as_deref(),
        Some(detail.as_str()),
        "the node's report equals lens_frame's"
    );
    expected
}

/// The field a frame-dependent lens refusal names inside the graph.
fn lens_field(suffix: &str) -> String {
    let namespace = Uid::derive(Uid(0), "convert");
    let uid = Uid::derive(namespace, "lens");
    format!("nodes[{uid}].lens.{suffix}")
}

/// A 16-bit image from a function of the pixel's centre, `0..=1` per sample.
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

/// A 16-bit image's samples as `0..=1`.
fn samples(img: &Image) -> Vec<f64> {
    assert_eq!(img.depth, Depth::Sixteen);
    img.data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes([b[0], b[1]]) as f64 / 65535.0)
        .collect()
}

fn centred(unit: RadiusUnit) -> LensGeometry {
    LensGeometry {
        centre: Point { x: 0.5, y: 0.5 },
        unit,
    }
}

fn distortion(model: DistortionModel, geometry: LensGeometry) -> LensCorrection {
    LensCorrection {
        distortion: Some(Distortion {
            model,
            geometry,
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    }
}

// ── The models, written out again ────────────────────────────────────────────

/// The corrected → distorted map of a model, in canvas pixels, as the
/// sources state it.
fn forward(
    model: &DistortionModel,
    (cx, cy, r): (f64, f64, f64),
    (x, y): (f64, f64),
) -> (f64, f64) {
    let (u, v) = ((x - cx) / r, (y - cy) / r);
    let rr = (u * u + v * v).sqrt();
    let (ud, vd) = match *model {
        DistortionModel::Poly3 { k1 } => {
            let k1 = k1 as f64;
            let s = 1.0 - k1 + k1 * rr * rr;
            (u * s, v * s)
        }
        DistortionModel::Poly5 { k1, k2 } => {
            let s = 1.0 + k1 as f64 * rr * rr + k2 as f64 * rr.powi(4);
            (u * s, v * s)
        }
        DistortionModel::PtLens { a, b, c } => {
            let (a, b, c) = (a as f64, b as f64, c as f64);
            let s = a * rr.powi(3) + b * rr * rr + c * rr + 1.0 - a - b - c;
            (u * s, v * s)
        }
        DistortionModel::Rectilinear(w) => {
            let r2 = u * u + v * v;
            let f =
                w.k0 as f64 + w.k1 as f64 * r2 + w.k2 as f64 * r2 * r2 + w.k3 as f64 * r2 * r2 * r2;
            let (p1, p2) = (w.p1 as f64, w.p2 as f64);
            (
                f * u + p1 * 2.0 * u * v + p2 * (r2 + 2.0 * u * u),
                f * v + p2 * 2.0 * u * v + p1 * (r2 + 2.0 * v * v),
            )
        }
        DistortionModel::RectilinearPlanes { .. } | DistortionModel::WarpFisheyePlanes { .. } => {
            unreachable!()
        }
        DistortionModel::WarpFisheye(w) => {
            // DNG 1.7.1 WarpFisheye: θ = atan(r), r' = kr0 θ + kr1 θ³ +
            // kr2 θ⁵ + kr3 θ⁷, the point moved along its radius (f = r'/r).
            let t = rr.atan();
            let rd = w.kr0 as f64 * t
                + w.kr1 as f64 * t.powi(3)
                + w.kr2 as f64 * t.powi(5)
                + w.kr3 as f64 * t.powi(7);
            if rr == 0.0 {
                (0.0, 0.0)
            } else {
                (u * rd / rr, v * rd / rr)
            }
        }
        DistortionModel::Fisheye(fe) => {
            // θ = atan(r / f); the projection; Lensfun's polynomial on it.
            let f = fe.focal as f64;
            let t = (rr / f).atan();
            let g = match fe.projection {
                FisheyeProjection::Equidistant => t,
                FisheyeProjection::Equisolid => 2.0 * (t / 2.0).sin(),
                FisheyeProjection::Orthographic => t.sin(),
                FisheyeProjection::Stereographic => 2.0 * (t / 2.0).tan(),
                FisheyeProjection::Thoby { k1, k2 } => k1 as f64 * (k2 as f64 * t).sin(),
            };
            let rf = f * g;
            let rd = match fe.polynomial {
                None => rf,
                Some(FisheyePolynomial::Poly3 { k1 }) => {
                    let k1 = k1 as f64;
                    rf * (1.0 - k1 + k1 * rf * rf)
                }
                Some(FisheyePolynomial::Poly5 { k1, k2 }) => {
                    rf * (1.0 + k1 as f64 * rf * rf + k2 as f64 * rf.powi(4))
                }
                Some(FisheyePolynomial::PtLens { a, b, c }) => {
                    let (a, b, c) = (a as f64, b as f64, c as f64);
                    rf * (a * rf.powi(3) + b * rf * rf + c * rf + 1.0 - a - b - c)
                }
            };
            if rr == 0.0 {
                (0.0, 0.0)
            } else {
                (u * rd / rr, v * rd / rr)
            }
        }
    };
    (cx + ud * r, cy + vd * r)
}

/// The corrected point a distorted one came from: Newton on `forward`.
fn inverse(model: &DistortionModel, norm: (f64, f64, f64), p: (f64, f64)) -> (f64, f64) {
    let mut q = p;
    for _ in 0..50 {
        let f = forward(model, norm, q);
        let (ex, ey) = (f.0 - p.0, f.1 - p.1);
        if ex.abs() < 1e-10 && ey.abs() < 1e-10 {
            break;
        }
        let h = 1e-4;
        let fx = forward(model, norm, (q.0 + h, q.1));
        let fy = forward(model, norm, (q.0, q.1 + h));
        let (a, b) = ((fx.0 - f.0) / h, (fy.0 - f.0) / h);
        let (c, d) = ((fx.1 - f.1) / h, (fy.1 - f.1) / h);
        let det = a * d - b * c;
        q = (
            q.0 - (d * ex - b * ey) / det,
            q.1 - (-c * ex + a * ey) / det,
        );
    }
    q
}

/// A coordinate as a sample: `(c / len + ½) / 2`, so points half a frame
/// past either edge still fit without clamping.
fn encode_coord(c: f64, len: u32) -> f64 {
    (c / len as f64 + 0.5) / 2.0
}

fn decode_coord(v: f64, len: u32) -> f64 {
    (2.0 * v - 0.5) * len as f64
}

/// A distorted picture of the coordinate scene, and where its distortion
/// is centred and scaled.
fn distorted_scene(model: &DistortionModel, w: u32, h: u32) -> (Image, (f64, f64, f64)) {
    let norm = (w as f64 / 2.0, h as f64 / 2.0, w.min(h) as f64 / 2.0);
    let img = image16(w, h, 3, |x, y| {
        let (sx, sy) = inverse(model, norm, (x, y));
        [encode_coord(sx, w), encode_coord(sy, h), 0.5, 1.0]
    });
    (img, norm)
}

fn linear_srgb() -> ColourPolicy {
    ColourPolicy::Assign {
        to: ColourSpaceRef::LinearSrgb,
    }
}

// ── Geometry ─────────────────────────────────────────────────────────────────

#[test]
fn a_distorted_scene_comes_back_straight_for_every_model() {
    let (w, h) = (360u32, 240u32);
    let models = [
        DistortionModel::Poly3 { k1: -0.06 },
        DistortionModel::Poly5 {
            k1: 0.04,
            k2: -0.01,
        },
        DistortionModel::PtLens {
            a: 0.01,
            b: -0.03,
            c: 0.02,
        },
        DistortionModel::Rectilinear(WarpRectilinear {
            k0: 1.0,
            k1: -0.05,
            k2: 0.01,
            k3: 0.0,
            p1: 0.002,
            p2: -0.001,
        }),
    ];
    for (n, model) in models.iter().enumerate() {
        let (picture, norm) = distorted_scene(model, w, h);
        let src = write_png(&format!("lens_scene_{n}.png"), &picture);
        let out = scratch(&format!("lens_scene_{n}_out.png"));
        let lens_model = distortion(model.clone(), centred(RadiusUnit::HalfShorterSide));
        let report = convert(ConvertRequest {
            colour: linear_srgb(),
            lens: Some(lens_model.clone()),
            ..request(&src, &out)
        })
        .unwrap_or_else(|e| panic!("{model:?}: {e}"));
        let lens = checked_lens(&report, &lens_model, w, h, 4);
        let frame = lens.frame;
        assert!(
            !lens.max_displacement_px.is_empty(),
            "a warp resampled the picture"
        );
        let image = decoded(&out);
        assert_eq!((image.width, image.height), (frame.width, frame.height));
        let got = samples(&image);
        let mut worst = 0f64;
        let mut checked = 0;
        for j in 0..frame.height {
            for i in 0..frame.width {
                let q = ((frame.x + i) as f64 + 0.5, (frame.y + j) as f64 + 0.5);
                // Well inside the picture, where no tap is clamped.
                let p = forward(model, norm, q);
                if p.0 < 4.0 || p.1 < 4.0 || p.0 > w as f64 - 4.0 || p.1 > h as f64 - 4.0 {
                    continue;
                }
                let at = ((j * frame.width + i) * 3) as usize;
                let (x, y) = (decode_coord(got[at], w), decode_coord(got[at + 1], h));
                worst = worst.max((x - q.0).hypot(y - q.1));
                checked += 1;
            }
        }
        assert!(checked > (frame.width * frame.height) as usize / 2);
        eprintln!("{model:?}: worst {worst:.4} px over {checked} pixels");
        assert!(worst < 0.1, "{model:?}: a pixel is {worst:.3} px off");
    }
}

#[test]
fn identity_coefficients_leave_the_conversion_byte_for_byte_as_it_was() {
    let src = fixture("sfsfs.png");
    let identity = LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: 0.0 },
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: Some(LateralCa {
            model: LateralCaModel::Scale {
                red: 1.0,
                blue: 1.0,
            },
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
            planes: ChannelPlanes::Frame,
        }),
        vignetting: Some(Vignetting {
            k: vec![0.3, -0.1],
            apply: VignettingApply::Divide,
            at: VignettingAt::Source,
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 0.0,
        }),
        outside: Some(Outside::Refuse),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    };
    let look = Grade {
        layers: vec![GradeLayer {
            name: "look".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: 0.4,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    };
    // The integer path, and the float path a grade takes.
    for (n, grade) in [None, Some(look)].into_iter().enumerate() {
        let a = scratch(&format!("lens_id_{n}_a.png"));
        let b = scratch(&format!("lens_id_{n}_b.png"));
        convert(ConvertRequest {
            grade: grade.clone(),
            ..request(&src, &a)
        })
        .unwrap();
        let r = convert(ConvertRequest {
            grade,
            lens: Some(identity.clone()),
            ..request(&src, &b)
        })
        .unwrap();
        assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
        assert!(
            !r.render.nodes.iter().any(|n| n.kind == "LensCorrection"),
            "an identity lens is a wire, byte for byte"
        );
        let plan = lens_frame(identity.clone(), 3084, 1344, 4, None).unwrap();
        let lines = plan.lines;
        assert!(lines.iter().any(|l| l.contains("identity")), "{lines:?}");
    }
}

// ── Vignetting ───────────────────────────────────────────────────────────────

#[test]
fn divide_flattens_a_stated_falloff_and_multiply_applies_the_stated_gain() {
    let (w, h) = (300u32, 200u32);
    let k = [0.35f64, -0.08];
    let g = |x: f64, y: f64| {
        let r2 = ((x - 150.0).powi(2) + (y - 100.0).powi(2)) / (150f64.hypot(100.0)).powi(2);
        1.0 + k[0] * r2 + k[1] * r2 * r2
    };
    let vignetting = |apply| Vignetting {
        k: vec![k[0] as f32, k[1] as f32],
        apply,
        at: VignettingAt::Source,
        geometry: centred(RadiusUnit::HalfDiagonal),
        amount: 1.0,
    };
    let lens = |apply| LensCorrection {
        distortion: None,
        lateral_ca: None,
        vignetting: Some(vignetting(apply)),
        outside: None,
        resampler: None,
        flat_field: None,
    };
    // A flat 0.4 lit brighter toward the rim by g, and divided back.
    let lit = write_png(
        "lens_vig_lit.png",
        &image16(w, h, 3, |x, y| {
            let v = 0.4 * g(x, y);
            [v, v, v, 1.0]
        }),
    );
    let out = scratch("lens_vig_flat.png");
    let lens_model = lens(VignettingApply::Divide);
    let r = convert(ConvertRequest {
        colour: linear_srgb(),
        lens: Some(lens_model.clone()),
        ..request(&lit, &out)
    })
    .unwrap();
    for v in samples(&decoded(&out)) {
        assert!((v - 0.4).abs() < 2.0 / 65535.0, "{v}");
    }
    let l = checked_lens(&r, &lens_model, w, h, 4);
    assert_eq!(l.frame.width, w);
    assert!(l.gain_min.unwrap() < 1.0 && l.gain_max.unwrap() <= 1.0 + 1e-6);
    assert!(
        l.max_displacement_px.is_empty(),
        "a gain alone resamples nothing"
    );

    // The same polynomial as a gain, on a flat picture.
    let flat = write_png(
        "lens_vig_flat_in.png",
        &image16(w, h, 3, |_, _| [0.4, 0.4, 0.4, 1.0]),
    );
    let out = scratch("lens_vig_gain.png");
    convert(ConvertRequest {
        colour: linear_srgb(),
        lens: Some(lens(VignettingApply::Multiply)),
        ..request(&flat, &out)
    })
    .unwrap();
    let got = samples(&decoded(&out));
    for y in 0..h {
        for x in 0..w {
            let want = 0.4 * g(x as f64 + 0.5, y as f64 + 0.5);
            let v = got[((y * w + x) * 3) as usize];
            assert!(
                (v - want).abs() < 2.0 / 65535.0,
                "({x}, {y}): {v} for {want}"
            );
        }
    }
}

// ── Lateral CA ───────────────────────────────────────────────────────────────

#[test]
fn lateral_ca_brings_red_and_blue_back_onto_green() {
    let (w, h) = (320u32, 220u32);
    let (kr, kb) = (1.004f64, 0.996f64);
    let (cx, cy) = (160.0, 110.0);
    // A scene of soft vertical and horizontal bars; red holds it magnified
    // by kr about the centre, blue by kb, as the lens made it. Alpha steps
    // down in a band across the middle.
    let scene = |x: f64, y: f64| 0.5 + 0.4 * (x / 9.0).sin() * (y / 13.0).cos();
    let seen = |k: f64, x: f64, y: f64| scene(cx + (x - cx) / k, cy + (y - cy) / k);
    let picture = image16(w, h, 4, |x, y| {
        [
            seen(kr, x, y),
            scene(x, y),
            seen(kb, x, y),
            if (100.0..120.0).contains(&y) {
                0.25
            } else {
                1.0
            },
        ]
    });
    let src = write_png("lens_ca.png", &picture);
    let out = scratch("lens_ca_out.png");
    convert(ConvertRequest {
        colour: linear_srgb(),
        lens: Some(LensCorrection {
            distortion: None,
            lateral_ca: Some(LateralCa {
                model: LateralCaModel::Scale {
                    red: kr as f32,
                    blue: kb as f32,
                },
                geometry: centred(RadiusUnit::HalfDiagonal),
                amount: 1.0,
                planes: ChannelPlanes::Frame,
            }),
            vignetting: None,
            outside: Some(Outside::Crop),
            resampler: Some(Resampler::Lanczos3),
            flat_field: None,
        }),
        ..request(&src, &out)
    })
    .unwrap();
    let img = decoded(&out);
    let got = samples(&img);
    // Before: red and green disagree by up to ~0.4 × the scene's slope ×
    // 0.6 px at the rim. After: to the interpolation's accuracy.
    let mut worst = 0f64;
    for y in 8..img.height - 8 {
        for x in 8..img.width - 8 {
            let at = ((y * img.width + x) * 4) as usize;
            // Skip pixels where the warp mixes the alpha step: premultiplied
            // resampling legitimately blends the two coverages there.
            let alpha = got[at + 3];
            if (alpha - 0.25).abs() > 0.01 && (alpha - 1.0).abs() > 0.01 {
                continue;
            }
            let (r, g, b) = (got[at], got[at + 1], got[at + 2]);
            worst = worst.max((r - g).abs()).max((b - g).abs());
        }
    }
    eprintln!("lateral CA: red/blue within {worst:.5} of green");
    assert!(worst < 0.004, "red/blue still {worst} off green");
}

// ── Outside ──────────────────────────────────────────────────────────────────

/// A correction that reads the rim from farther out than it is (`r_d > r`
/// past `r = 1`), so the corners of the corrected frame have no picture.
fn barrel(outside: Outside) -> LensCorrection {
    LensCorrection {
        outside: Some(outside),
        ..distortion(
            DistortionModel::Poly3 { k1: 0.08 },
            centred(RadiusUnit::HalfShorterSide),
        )
    }
}

#[test]
fn transparent_keeps_the_frame_and_clears_what_has_no_picture() {
    let src = fixture("sfsfs.png");
    let out = scratch("lens_transparent.png");
    let lens_model = barrel(Outside::Transparent);
    let r = convert(ConvertRequest {
        lens: Some(lens_model.clone()),
        pixel: PixelSpec {
            depth: None,
            channels: Some(4),
        },
        ..request(&src, &out)
    })
    .unwrap();
    let l = checked_lens(&r, &lens_model, 3084, 1344, 4);
    assert!(l.outside_pixels > 0);
    let img = decoded(&out);
    assert_eq!((img.width, img.height), (3084, 1344));
    let alpha = |x: u32, y: u32| img.data[((y * img.width + x) * 4 + 3) as usize];
    assert_eq!(alpha(0, 0), 0, "the corner has no picture behind it");
    assert_eq!(alpha(1542, 672), 255, "the centre is picture");
    // Pixels outside are exactly the report's count (alpha 0).
    let zero = (0..img.height)
        .flat_map(|y| (0..img.width).map(move |x| (x, y)))
        .filter(|&(x, y)| alpha(x, y) == 0)
        .count() as u64;
    // Every outside pixel is transparent; a pixel whose centre sits within
    // a hair of the edge has coverage that rounds to 0 at 8 bits too.
    assert!(
        zero >= l.outside_pixels && zero <= l.outside_pixels + l.outside_pixels / 1000,
        "{zero} transparent for {} outside",
        l.outside_pixels
    );
}

#[test]
fn refuse_crop_and_the_pure_readout_agree() {
    let src = fixture("sfsfs.png");
    assert_eq!(
        field_of(convert(ConvertRequest {
            lens: Some(barrel(Outside::Refuse)),
            ..request(&src, &scratch("lens_refused.png"))
        })),
        lens_field("outside")
    );
    let out = scratch("lens_crop.png");
    let lens_model = barrel(Outside::Crop);
    let r = convert(ConvertRequest {
        lens: Some(lens_model.clone()),
        ..request(&src, &out)
    })
    .unwrap();
    let l = checked_lens(&r, &lens_model, 3084, 1344, 4);
    assert_eq!(l.outside_pixels, 0);
    let img = decoded(&out);
    assert_eq!((img.width, img.height), (l.frame.width, l.frame.height));
    assert!(l.frame.width < 3084 && l.frame.height < 1344);
    // The pure call a host makes while the user drags says the same.
    assert_eq!(lens_frame(lens_model, 3084, 1344, 3, None).unwrap(), l);
}

// ── Regions, threads, masks ──────────────────────────────────────────────────

#[test]
fn a_region_through_a_lens_is_the_full_render_cut() {
    let src = fixture("sfsfs.png");
    let mut lens = barrel(Outside::Transparent);
    lens.vignetting = Some(Vignetting {
        k: vec![0.3],
        apply: VignettingApply::Divide,
        at: VignettingAt::Source,
        geometry: centred(RadiusUnit::HalfDiagonal),
        amount: 1.0,
    });
    lens.lateral_ca = Some(LateralCa {
        model: LateralCaModel::Scale {
            red: 1.002,
            blue: 0.998,
        },
        geometry: centred(RadiusUnit::HalfDiagonal),
        amount: 1.0,
        planes: ChannelPlanes::Frame,
    });
    let rgba = PixelSpec {
        depth: None,
        channels: Some(4),
    };
    let full = scratch("lens_region_full.png");
    convert(ConvertRequest {
        lens: Some(lens.clone()),
        pixel: rgba,
        ..request(&src, &full)
    })
    .unwrap();
    let full = decoded(&full);
    // A corner region (transparent pixels in it) and a middle one.
    for (n, (x, y, w, h)) in [(0u32, 0u32, 180u32, 120u32), (1400, 600, 256, 160)]
        .into_iter()
        .enumerate()
    {
        let out = scratch(&format!("lens_region_{n}.png"));
        convert(ConvertRequest {
            lens: Some(lens.clone()),
            pixel: rgba,
            region: Some(Region {
                x,
                y,
                width: w,
                height: h,
                margin: 0,
            }),
            ..request(&src, &out)
        })
        .unwrap();
        let part = decoded(&out);
        assert_eq!((part.width, part.height), (w, h));
        let px = 4usize;
        for row in 0..h as usize {
            let a = &full.data[((y as usize + row) * full.width as usize + x as usize) * px..]
                [..w as usize * px];
            let b = &part.data[row * w as usize * px..][..w as usize * px];
            assert_eq!(a, b, "region {n}, row {row}");
        }
    }
}

#[test]
fn the_thread_count_changes_no_sample() {
    let src = fixture("sfsfs.png");
    let mut lens = barrel(Outside::Crop);
    lens.distortion.as_mut().unwrap().model = DistortionModel::Poly3 { k1: 0.03 };
    let one = scratch("lens_threads_1.png");
    let many = scratch("lens_threads_7.png");
    for (threads, out) in [(1, &one), (7, &many)] {
        convert(ConvertRequest {
            lens: Some(lens.clone()),
            threads,
            limits: None,
            ..request(&src, out)
        })
        .unwrap();
    }
    assert_eq!(std::fs::read(&one).unwrap(), std::fs::read(&many).unwrap());
}

#[test]
fn a_mask_selects_the_same_place_of_the_corrected_frame_at_any_size() {
    let src = fixture("sfsfs.png");
    let half = scratch("lens_mask_half.png");
    convert(ConvertRequest {
        resize: Resize::Exact {
            width: 1542,
            height: 672,
        },
        ..request(&src, &half)
    })
    .unwrap();
    // Black out a normalised rectangle, graded after the lens.
    let blackout = Grade {
        layers: vec![GradeLayer {
            name: "mask".into(),
            enabled: true,
            opacity: 1.0,
            mask: Some(Mask {
                components: vec![MaskComponent {
                    shape: MaskShape::Polygon(Polygon {
                        contours: vec![Contour {
                            points: vec![
                                Point { x: 0.30, y: 0.25 },
                                Point { x: 0.55, y: 0.25 },
                                Point { x: 0.55, y: 0.60 },
                                Point { x: 0.30, y: 0.60 },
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
            }),
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    gain: Rgb::ZERO,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    };
    let mut bounds = Vec::new();
    for (n, source) in [src.as_str(), half.as_str()].into_iter().enumerate() {
        let out = scratch(&format!("lens_mask_{n}.png"));
        let plain = scratch(&format!("lens_mask_{n}_plain.png"));
        convert(ConvertRequest {
            lens: Some(barrel(Outside::Crop)),
            grade: Some(blackout.clone()),
            ..request(source, &out)
        })
        .unwrap();
        // The same render with the mask selecting nothing: what differs is
        // what the mask selected.
        let mut nothing = blackout.clone();
        nothing.layers[0].opacity = 0.0;
        convert(ConvertRequest {
            lens: Some(barrel(Outside::Crop)),
            grade: Some(nothing),
            ..request(source, &plain)
        })
        .unwrap();
        let (img, reference) = (decoded(&out), decoded(&plain));
        let ch = img.channels as usize;
        let black: Vec<(u32, u32)> = (0..img.height)
            .flat_map(|y| (0..img.width).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let at = ((y * img.width + x) as usize) * ch;
                img.data[at..at + 3] != reference.data[at..at + 3]
            })
            .collect();
        let x0 = black.iter().map(|p| p.0).min().unwrap() as f64 / img.width as f64;
        let x1 = (black.iter().map(|p| p.0).max().unwrap() + 1) as f64 / img.width as f64;
        let y0 = black.iter().map(|p| p.1).min().unwrap() as f64 / img.height as f64;
        let y1 = (black.iter().map(|p| p.1).max().unwrap() + 1) as f64 / img.height as f64;
        bounds.push([x0, x1, y0, y1]);
    }
    for k in 0..4 {
        assert!(
            (bounds[0][k] - bounds[1][k]).abs() < 2.0 / 1542.0,
            "{:?} vs {:?}",
            bounds[0],
            bounds[1]
        );
    }
    assert!((bounds[0][0] - 0.30).abs() < 0.002);
}

// ── HDR ──────────────────────────────────────────────────────────────────────

#[test]
fn under_a_tone_map_the_gain_lands_on_light_before_the_operator() {
    // One conversion: tone map a PQ source with a vignetting correction.
    // Two conversions: the correction on the PQ master (in the working
    // space, written as 16-bit PQ), then the same tone map of that.
    let src = fixture("pq_test.heic");
    let vignetting = LensCorrection {
        distortion: None,
        lateral_ca: None,
        vignetting: Some(Vignetting {
            k: vec![-0.4],
            apply: VignettingApply::Multiply,
            at: VignettingAt::Source,
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
        }),
        outside: None,
        resampler: None,
        flat_field: None,
    };
    let tone_map = ColourPolicy::ToneMap {
        to: ColourSpaceRef::Srgb,
        operator: ToneMapOperator::Reinhard,
        mode: ToneMapMode::PerChannel,
        source_peak: Peak::Nits(1000.0),
        target_peak_nits: 203.0,
        gamut: GamutMap::Clip,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    };
    let base = ConvertRequest {
        input: InputFormat::Heif,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        metadata: MetadataPolicy::strip_all(),
        ..request(&src, "")
    };
    let one = scratch("lens_tm_one.png");
    convert(ConvertRequest {
        sink: Sink::Path(one.clone()),
        colour: tone_map.clone(),
        lens: Some(vignetting.clone()),
        ..base.clone()
    })
    .unwrap();
    let master = scratch("lens_tm_master.png");
    convert(ConvertRequest {
        sink: Sink::Path(master.clone()),
        lens: Some(vignetting),
        metadata: MetadataPolicy::preserve_all(),
        hdr: Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 10000.0,
            limit: HdrLimit::Clip,
        }),
        ..base.clone()
    })
    .unwrap();
    let two = scratch("lens_tm_two.png");
    convert(ConvertRequest {
        source: Source::Path(master),
        sink: Sink::Path(two.clone()),
        input: InputFormat::Png,
        colour: tone_map,
        ..base
    })
    .unwrap();
    let (a, b) = (samples(&decoded(&one)), samples(&decoded(&two)));
    assert_eq!(a.len(), b.len());
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f64, f64::max);
    // The PQ master is rounded to 16 bits once more on the two-call path.
    eprintln!(
        "tone map with a gain vs the tone map of the gained master: worst {:.1} codes of 65535",
        worst * 65535.0
    );
    assert!(worst < 4.0 / 65535.0 * 16.0, "worst {worst}");
}

// ── Refusals ─────────────────────────────────────────────────────────────────

#[test]
fn a_lens_is_refused_by_name_where_it_cannot_run() {
    let src = fixture("sfsfs.png");
    let out = scratch("lens_refusal.png");
    // Lateral CA on a grey output.
    let mut ca = barrel(Outside::Crop);
    ca.lateral_ca = Some(LateralCa {
        model: LateralCaModel::Scale {
            red: 1.001,
            blue: 1.0,
        },
        geometry: centred(RadiusUnit::HalfDiagonal),
        amount: 1.0,
        planes: ChannelPlanes::Frame,
    });
    assert_eq!(
        field_of(convert(ConvertRequest {
            lens: Some(ca),
            pixel: PixelSpec {
                depth: None,
                channels: Some(1),
            },
            ..request(&src, &out)
        })),
        "lens.lateral_ca"
    );
    // The camera's planes, on a PNG, which has none.
    let mut camera = barrel(Outside::Crop);
    camera.lateral_ca = Some(LateralCa {
        model: LateralCaModel::Scale {
            red: 1.001,
            blue: 1.0,
        },
        geometry: centred(RadiusUnit::HalfDiagonal),
        amount: 1.0,
        planes: ChannelPlanes::Camera,
    });
    assert_eq!(
        field_of(convert(ConvertRequest {
            lens: Some(camera.clone()),
            ..request(&src, &out)
        })),
        lens_field("lateral_ca.planes")
    );
    // And the same for `lens_frame`, which reads no picture, takes it at
    // its word.
    assert!(lens_frame(camera.clone(), 771, 336, 2, None).is_ok());
    // Its limits hold the canvas before the plan looks at a pixel.
    let cap = |max_pixels, max_side| {
        Some(Limits {
            max_pixels,
            max_side,
        })
    };
    assert!(lens_frame(camera.clone(), 771, 336, 2, cap(771 * 336, 771)).is_ok());
    for limits in [cap(771 * 336 - 1, 771), cap(771 * 336, 770)] {
        match lens_frame(camera.clone(), 771, 336, 2, limits) {
            Err(PixlError::TooLarge { field, .. }) => assert_eq!(field, "lens"),
            other => panic!("expected TooLarge, got {other:?}"),
        }
    }
    match lens_frame(camera.clone(), 771, 336, 2, cap(0, 771)) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "limits.max_pixels"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    // Transparent with no alpha to be transparent in: the graph's
    // LensCorrection refuses this at run time rather than by pixel.channels.
    let rgb = write_png(
        "lens_refusal_rgb.png",
        &image16(64, 48, 3, |_, _| [0.5, 0.5, 0.5, 1.0]),
    );
    match convert(ConvertRequest {
        colour: linear_srgb(),
        lens: Some(barrel(Outside::Transparent)),
        pixel: PixelSpec {
            depth: None,
            channels: None,
        },
        ..request(&rgb, &out)
    }) {
        Err(PixlError::Grade { stage, .. }) => assert_eq!(stage, "lens"),
        other => panic!("expected a lens refusal, got {other:?}"),
    }
    // A map that folds over.
    let mut fold = barrel(Outside::Crop);
    fold.distortion.as_mut().unwrap().model = DistortionModel::Poly5 { k1: -0.9, k2: 0.0 };
    assert_eq!(
        field_of(convert(ConvertRequest {
            lens: Some(fold),
            ..request(&src, &out)
        })),
        lens_field("distortion.model")
    );
    // The bitstream copies, and the model path.
    assert_eq!(
        field_of(transcode(ConvertRequest {
            input: InputFormat::Jpeg,
            encode: Encode::JxlJpegRepack {
                effort: 5,
                threads: 1,
            },
            lens: Some(barrel(Outside::Crop)),
            ..request(&fixture("jpeg_test.jpeg"), &scratch("lens_refusal.jxl"))
        })),
        "pixel work on a bitstream copy"
    );
    // Without the `enhance` feature the model path is not built at all, and
    // says so first.
    match convert(ConvertRequest {
        resampler: Resampler::Ai,
        resize: Resize::Scale { factor: 2.0 },
        upscaler: Some(UpscalerRef {
            model: ModelRef::Onnx(OnnxModel {
                model_path: "x2.onnx".into(),
                runtime_library: "libonnxruntime.so".into(),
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
                tile: 256,
                overlap: 16,
                multiple: 1,
            },
            then: None,
            alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
        }),
        lens: Some(barrel(Outside::Crop)),
        ..request(&src, &out)
    }) {
        Err(PixlError::NotImplemented { .. }) => {}
        Err(PixlError::Unsupported { operation, .. }) => assert!(
            operation == "lens correction with the ai resampler"
                || operation == "enhance with the ai resampler",
            "{operation}"
        ),
        other => panic!("expected a refusal by name, got {other:?}"),
    }
    // Unstated policy and kernel.
    let mut bare = barrel(Outside::Crop);
    bare.outside = None;
    assert_eq!(
        field_of(convert(ConvertRequest {
            lens: Some(bare),
            ..request(&src, &out)
        })),
        "lens.outside"
    );
}

// ── probe ────────────────────────────────────────────────────────────────────

#[test]
fn probe_reports_what_the_file_says_about_its_lens() {
    let phone = probe(Source::Path(fixture("iphone_gainmap.heic"))).unwrap();
    let lens = phone.lens.expect("an iPhone records its lens");
    assert_eq!(lens.make.as_deref(), Some("Apple"));
    assert!(
        lens.model.as_deref().is_some_and(|m| m.contains("iPhone")),
        "{lens:?}"
    );
    assert!(
        lens.focal_mm.is_some_and(|f| f > 1.0 && f < 20.0),
        "{lens:?}"
    );
    assert!(
        lens.f_number.is_some_and(|f| f > 1.0 && f < 4.0),
        "{lens:?}"
    );

    let raw = probe(Source::Path(fixture("raw_test.CR2"))).unwrap();
    let lens = raw.lens.expect("a camera records its lens");
    assert!(lens.focal_mm.is_some(), "{lens:?}");
    assert_eq!(
        lens.focal_35mm, None,
        "a RAW's 35 mm focal length is never computed"
    );

    let png = probe(Source::Path(fixture("sfsfs.png"))).unwrap();
    assert_eq!(png.lens, None);
}

// ── Fisheye ──────────────────────────────────────────────────────────────────

/// A picture made through each fisheye projection (the coordinate scene, as
/// for the polynomial models) is made rectilinear: every pixel of the
/// corrected frame shows the scene point its corrected position names —
/// with `scale` below 1, the point `C + (q − C) / scale`, so more of the
/// field is in the frame.
#[test]
fn a_fisheye_scene_comes_back_rectilinear_for_every_projection() {
    let (w, h) = (360u32, 240u32);
    let fe = |projection, polynomial| {
        DistortionModel::Fisheye(Fisheye {
            projection,
            focal: 1.5,
            polynomial,
        })
    };
    let cases = [
        (fe(FisheyeProjection::Equidistant, None), 1.0f32),
        (fe(FisheyeProjection::Equisolid, None), 1.0),
        (fe(FisheyeProjection::Orthographic, None), 1.0),
        (fe(FisheyeProjection::Stereographic, None), 1.0),
        (
            fe(
                FisheyeProjection::Thoby {
                    k1: 1.47,
                    k2: 0.713,
                },
                None,
            ),
            1.0,
        ),
        (
            fe(
                FisheyeProjection::Equisolid,
                Some(FisheyePolynomial::Poly3 { k1: 0.03 }),
            ),
            1.0,
        ),
        (fe(FisheyeProjection::Equidistant, None), 0.7),
        // DNG 1.7.1's own fisheye (Pass 61), held to the spec's formula.
        (
            DistortionModel::WarpFisheye(WarpFisheye {
                kr0: 1.0,
                kr1: -0.05,
                kr2: 0.01,
                kr3: -0.001,
            }),
            1.0,
        ),
    ];
    for (n, (model, scale)) in cases.iter().enumerate() {
        let (picture, norm) = distorted_scene(model, w, h);
        let src = write_png(&format!("lens_fisheye_{n}.png"), &picture);
        let out = scratch(&format!("lens_fisheye_{n}_out.png"));
        let mut lens = distortion(model.clone(), centred(RadiusUnit::HalfShorterSide));
        if let Some(d) = lens.distortion.as_mut() {
            d.scale = *scale;
        }
        let report = convert(ConvertRequest {
            colour: linear_srgb(),
            lens: Some(lens.clone()),
            ..request(&src, &out)
        })
        .unwrap_or_else(|e| panic!("{model:?}: {e}"));
        let lens_report = checked_lens(&report, &lens, w, h, 4);
        let frame = lens_report.frame;
        let got = samples(&decoded(&out));
        let (mut worst, mut checked) = (0f64, 0usize);
        for j in 0..frame.height {
            for i in 0..frame.width {
                let q = ((frame.x + i) as f64 + 0.5, (frame.y + j) as f64 + 0.5);
                let qz = (
                    norm.0 + (q.0 - norm.0) / *scale as f64,
                    norm.1 + (q.1 - norm.1) / *scale as f64,
                );
                let p = forward(model, norm, qz);
                if p.0 < 4.0 || p.1 < 4.0 || p.0 > w as f64 - 4.0 || p.1 > h as f64 - 4.0 {
                    continue;
                }
                let at = ((j * frame.width + i) * 3) as usize;
                let (x, y) = (decode_coord(got[at], w), decode_coord(got[at + 1], h));
                worst = worst.max((x - qz.0).hypot(y - qz.1));
                checked += 1;
            }
        }
        assert!(
            checked > (frame.width * frame.height) as usize / 3,
            "{model:?}: {checked}"
        );
        eprintln!("{model:?} scale {scale}: worst {worst:.4} px over {checked} pixels");
        // The scene's own coordinates are interpolated where the fisheye
        // squeezed them hardest (orthographic's rim), which costs a little
        // more than the polynomial models' 0.06.
        assert!(worst < 0.15, "{model:?}: a pixel is {worst:.3} px off");
    }
}

#[test]
fn a_fisheye_projection_that_folds_inside_the_frame_is_refused_by_name() {
    // Thoby's k1 sin(k2 θ) turns back where k2 θ passes 90°: with k2 = 2
    // that is θ = 45°, well inside a frame whose corners reach θ = 61°.
    let model = DistortionModel::Fisheye(Fisheye {
        projection: FisheyeProjection::Thoby { k1: 1.0, k2: 2.0 },
        focal: 1.0,
        polynomial: None,
    });
    let src = fixture("sfsfs.png");
    let err = convert(ConvertRequest {
        lens: Some(distortion(model, centred(RadiusUnit::HalfShorterSide))),
        ..request(&src, &scratch("lens_fisheye_never.png"))
    });
    assert_eq!(field_of(err), lens_field("distortion.model"));
    // And its numbers, by field.
    let bad = DistortionModel::Fisheye(Fisheye {
        projection: FisheyeProjection::Equidistant,
        focal: 0.0,
        polynomial: None,
    });
    let err = convert(ConvertRequest {
        lens: Some(distortion(bad, centred(RadiusUnit::HalfShorterSide))),
        ..request(&src, &scratch("lens_fisheye_never.png"))
    });
    assert_eq!(field_of(err), "lens.distortion.model.Fisheye.focal");
    let mut zoomed = distortion(
        DistortionModel::Poly3 { k1: -0.05 },
        centred(RadiusUnit::HalfShorterSide),
    );
    zoomed.distortion.as_mut().unwrap().scale = 0.0;
    let err = convert(ConvertRequest {
        lens: Some(zoomed),
        ..request(&src, &scratch("lens_fisheye_never.png"))
    });
    assert_eq!(field_of(err), "lens.distortion.scale");
}

// ── Flat-field ───────────────────────────────────────────────────────────────

/// A smooth falloff in `0.55..=1`, brightest a little off centre, per
/// channel a little apart.
fn falloff(x: f64, y: f64, w: f64, h: f64, c: usize) -> f64 {
    let (u, v) = ((x - 0.47 * w) / w, (y - 0.52 * h) / h);
    1.0 - (0.9 + 0.05 * c as f64) * (u * u + v * v)
}

fn flat_lens(plane: &str, apply: VignettingApply, full_scale: f32) -> LensCorrection {
    LensCorrection {
        distortion: None,
        lateral_ca: None,
        vignetting: None,
        outside: None,
        resampler: None,
        flat_field: Some(FlatField {
            plane: RasterRef::Png(plane.to_string()),
            resampler: Resampler::Bilinear,
            apply,
            full_scale,
            amount: 1.0,
            planes: ChannelPlanes::Frame,
        }),
    }
}

/// A flat shot's falloff, handed over at a quarter of the picture's size,
/// divides a picture lit by it back to flat; a gain grid above 1 (full
/// scale 4) multiplies a flat picture by exactly those gains; an RGB plane
/// gains each channel apart.
#[test]
fn a_flat_field_divides_out_a_falloff_and_applies_a_gain_grid() {
    let (w, h) = (320u32, 200u32);
    let (fw, fh) = (w as f64, h as f64);
    // The plane at a quarter size, sampled at the quarter grid's centres.
    let plane = |ch: u8, scale: f64| {
        image16(w / 4, h / 4, ch, |x, y| {
            let at = |c| falloff(x * 4.0, y * 4.0, fw, fh, c) / scale;
            [at(0), at(1), at(2), 1.0]
        })
    };
    let grey = write_png("lens_flat_grey.png", &plane(1, 1.0));
    let lit = write_png(
        "lens_flat_lit.png",
        &image16(w, h, 3, |x, y| {
            let v = 0.4 * falloff(x, y, fw, fh, 0);
            [v, v, v, 1.0]
        }),
    );
    let out = scratch("lens_flat_out.png");
    let lens_model = flat_lens(&grey, VignettingApply::Divide, 1.0);
    let r = convert(ConvertRequest {
        colour: linear_srgb(),
        lens: Some(lens_model.clone()),
        ..request(&lit, &out)
    })
    .unwrap();
    // The plane is a quarter size: bilinear between its samples follows the
    // smooth falloff closely inside, and holds its outermost samples over
    // the last two pixels of the edge, where there is nothing beyond to
    // interpolate towards.
    let errors = |got: &[f64], want: &dyn Fn(u32, u32, usize) -> f64| {
        let (mut inside, mut edge) = (0f64, 0f64);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let e = (got[((y * w + x) * 3) as usize + c] - want(x, y, c)).abs();
                    if x < 2 || y < 2 || x >= w - 2 || y >= h - 2 {
                        edge = edge.max(e);
                    } else {
                        inside = inside.max(e);
                    }
                }
            }
        }
        (inside, edge)
    };
    let got = samples(&decoded(&out));
    let (inside, edge) = errors(&got, &|_, _, _| 0.4);
    eprintln!("flat field, divided: worst {inside:.6} inside, {edge:.6} at the edge");
    assert!(inside < 2e-4 && edge < 0.015, "{inside} {edge}");
    let l = checked_lens(&r, &lens_model, w, h, 4);
    let line = l
        .lines
        .iter()
        .find(|l| l.starts_with("flat field"))
        .unwrap()
        .clone();
    assert!(line.contains("plane 80x50 (grey) → 320x200"), "{line}");
    assert!(
        l.max_displacement_px.is_empty(),
        "a gain alone resamples nothing"
    );

    // The falloff stated as gains up to 2 (full scale 4: codes at a quarter
    // of the gain), multiplied onto a flat picture.
    let gains = write_png(
        "lens_flat_gains.png",
        &image16(w / 4, h / 4, 1, |x, y| {
            let g = 2.0 * falloff(x * 4.0, y * 4.0, fw, fh, 0);
            [g / 4.0, 0.0, 0.0, 1.0]
        }),
    );
    let flat = write_png(
        "lens_flat_in.png",
        &image16(w, h, 3, |_, _| [0.3, 0.3, 0.3, 1.0]),
    );
    let out = scratch("lens_flat_gained.png");
    convert(ConvertRequest {
        colour: linear_srgb(),
        lens: Some(flat_lens(&gains, VignettingApply::Multiply, 4.0)),
        ..request(&flat, &out)
    })
    .unwrap();
    let got = samples(&decoded(&out));
    let (inside, edge) = errors(&got, &|x, y, _| {
        0.3 * 2.0 * falloff(x as f64 + 0.5, y as f64 + 0.5, fw, fh, 0)
    });
    eprintln!("flat field, gains: worst {inside:.6} inside, {edge:.6} at the edge");
    assert!(inside < 2e-4 && edge < 0.015, "gains: {inside} {edge}");

    // Per channel: an RGB falloff divides each channel's own.
    let rgb = write_png("lens_flat_rgb.png", &plane(3, 1.0));
    let lit = write_png(
        "lens_flat_lit_rgb.png",
        &image16(w, h, 3, |x, y| {
            let f = |c| 0.4 * falloff(x, y, fw, fh, c);
            [f(0), f(1), f(2), 1.0]
        }),
    );
    let out = scratch("lens_flat_rgb_out.png");
    convert(ConvertRequest {
        // The per-channel gains act on the working space's own planes.
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::LinearPixlRgb,
        },
        lens: Some(flat_lens(&rgb, VignettingApply::Divide, 1.0)),
        ..request(&lit, &out)
    })
    .unwrap();
    let got = samples(&decoded(&out));
    let (inside, edge) = errors(&got, &|_, _, _| 0.4);
    eprintln!("flat field, per channel: worst {inside:.6} inside, {edge:.6} at the edge");
    assert!(
        inside < 2e-4 && edge < 0.015,
        "per channel: {inside} {edge}"
    );
}

/// The plane is indexed by each source pixel's own place on the canvas, so a
/// region — through a warp as well — is the full render cut.
#[test]
fn a_region_through_a_flat_field_is_the_full_render_cut() {
    let src = fixture("sfsfs.png");
    let plane = write_png(
        "lens_flat_region.png",
        &image16(771, 336, 3, |x, y| {
            let f = |c| falloff(x, y, 771.0, 336.0, c);
            [f(0), f(1), f(2), 1.0]
        }),
    );
    let mut lens = barrel(Outside::Crop);
    lens.flat_field = flat_lens(&plane, VignettingApply::Divide, 1.0).flat_field;
    let render = |region: Option<Region>, name: &str| {
        let out = scratch(name);
        convert(ConvertRequest {
            lens: Some(lens.clone()),
            region,
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: Some(3),
            },
            ..request(&src, &out)
        })
        .unwrap();
        decoded(&out)
    };
    let full = render(None, "lens_flat_region_full.png");
    for (n, (x, y, w, h)) in [(0u32, 0u32, 200u32, 150u32), (1300, 500, 300, 200)]
        .into_iter()
        .enumerate()
    {
        let part = render(
            Some(Region {
                x,
                y,
                width: w,
                height: h,
                margin: 0,
            }),
            &format!("lens_flat_region_{n}.png"),
        );
        let px = 6usize;
        for row in 0..h as usize {
            let a = &full.data[((y as usize + row) * full.width as usize + x as usize) * px..]
                [..w as usize * px];
            let b = &part.data[row * w as usize * px..][..w as usize * px];
            assert_eq!(a, b, "region {n}, row {row}");
        }
    }
}

#[test]
fn a_flat_field_is_refused_by_name_where_it_cannot_apply() {
    let src = fixture("sfsfs.png");
    let out = scratch("lens_flat_never.png");
    let fit = write_png(
        "lens_flat_fit.png",
        &image16(771, 336, 1, |_, _| [0.8, 0.0, 0.0, 1.0]),
    );
    let refused = |lens: LensCorrection| {
        field_of(convert(ConvertRequest {
            lens: Some(lens),
            ..request(&src, &out)
        }))
    };
    let mut l = flat_lens(&fit, VignettingApply::Divide, 0.0);
    assert_eq!(refused(l.clone()), "lens.flat_field.full_scale");
    l = flat_lens(&fit, VignettingApply::Divide, 1.0);
    l.flat_field.as_mut().unwrap().amount = 3.0;
    assert_eq!(refused(l), "lens.flat_field.amount");
    l = flat_lens(&fit, VignettingApply::Divide, 1.0);
    l.flat_field.as_mut().unwrap().resampler = Resampler::Ai;
    assert_eq!(refused(l), "lens.flat_field.resampler");
    // Another picture's shape.
    let square = write_png(
        "lens_flat_square.png",
        &image16(100, 100, 1, |_, _| [0.8, 0.0, 0.0, 1.0]),
    );
    assert_eq!(
        refused(flat_lens(&square, VignettingApply::Divide, 1.0)),
        lens_field("flat_field.plane")
    );
    // A falloff of 0 somewhere cannot be divided out.
    let dark = write_png(
        "lens_flat_dark.png",
        &image16(771, 336, 1, |x, _| {
            [if x < 10.0 { 0.0 } else { 0.8 }, 0.0, 0.0, 1.0]
        }),
    );
    assert_eq!(
        refused(flat_lens(&dark, VignettingApply::Divide, 1.0)),
        lens_field("flat_field.plane")
    );
    // A plane with alpha is not a gain plane.
    let rgba = write_png(
        "lens_flat_rgba.png",
        &image16(771, 336, 4, |_, _| [0.8, 0.8, 0.8, 1.0]),
    );
    assert_eq!(
        refused(flat_lens(&rgba, VignettingApply::Divide, 1.0)),
        lens_field("flat_field.plane.Png")
    );
    // A PNG has no camera planes, so Camera is refused, grey plane or not,
    // identity or not.
    l = flat_lens(&fit, VignettingApply::Divide, 1.0);
    l.flat_field.as_mut().unwrap().planes = ChannelPlanes::Camera;
    assert_eq!(refused(l.clone()), lens_field("flat_field.planes"));
    l.flat_field.as_mut().unwrap().amount = 0.0;
    assert_eq!(refused(l), lens_field("flat_field.planes"));
}
