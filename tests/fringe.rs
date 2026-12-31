//! Edges and fringes: the edge mask, defringing, and measuring lateral
//! chromatic aberration.
//!
//! The pictures are synthetic where the answer must be known exactly — a
//! step of known height, a fringe of known colour, a red channel magnified
//! by a known scale — and the fixture where a real picture is the point (a
//! region of the photograph, byte for byte).

use pixl_engine::graph::Placement;
use pixl_engine::graph::lower::convert::ConvertGraphReport;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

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

/// Encode a PNG tagged sRGB with cICP, so `convert` need not guess.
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

fn samples(img: &Image) -> Vec<f64> {
    img.data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes([b[0], b[1]]) as f64 / 65535.0)
        .collect()
}

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColorSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn one_layer(mask: Option<Mask>, ops: Vec<GradeOp>) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: "layer".into(),
            enabled: true,
            opacity: 1.0,
            mask,
            blend: Blend::NORMAL,
            stages: vec![GradeStage { space: srgb(), ops }],
        }],
    }
}

fn edges_mask(key: EdgeKey) -> Mask {
    Mask {
        components: vec![MaskComponent {
            shape: MaskShape::Edges(key),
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
        space: Some(srgb()),
    }
}

fn exposure(stops: f32) -> GradeOp {
    GradeOp::Primary(Primary {
        exposure: stops,
        ..Primary::IDENTITY
    })
}

// ── The edge mask ────────────────────────────────────────────────────────────

/// A vertical step from 0.2 to 0.7 (sRGB-encoded grey) at the middle, and a
/// slow ramp in the top quarter.
fn step_picture(w: u32, h: u32) -> Image {
    image16(w, h, 3, |x, y| {
        let v = if y < h as f64 / 4.0 {
            0.3 + 0.3 * x / w as f64
        } else if x < w as f64 / 2.0 {
            0.2
        } else {
            0.7
        };
        [v, v, v]
    })
}

/// The mask's plane, output by `inspect` as a 16-bit image.
fn edge_plane_of(src: &str, name: &str, key: EdgeKey) -> Image {
    let out = scratch(name);
    let report = convert(ConvertRequest {
        grade: Some(one_layer(Some(edges_mask(key)), vec![exposure(1.0)])),
        inspect: Some(Inspect::LayerMask { layer: 0 }),
        metadata: MetadataPolicy::strip_all(),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(src, &out)
    })
    .unwrap();
    let Some(Value::Plane(p)) = report
        .render
        .outputs
        .iter()
        .find(|(n, _)| n == "inspect")
        .map(|(_, v)| v)
    else {
        panic!("no inspect plane: {:?}", report.render.outputs);
    };
    let data = p
        .data
        .iter()
        .flat_map(|v| ((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_ne_bytes())
        .collect();
    Image {
        width: p.rect.width,
        height: p.rect.height,
        channels: 1,
        depth: Depth::Sixteen,
        data,
        meta: Meta::default(),
    }
}

#[test]
fn an_edge_measures_the_step_it_is_at_any_resolution() {
    for (w, h) in [(800u32, 400u32), (400, 200)] {
        let src = write_png(&format!("fringe_step_{w}.png"), &step_picture(w, h));
        let sigma = 0.008; // 3.2 px at 400 high, 1.6 px at 200.
        // The step is 0.5, and the discrete gradient reads it at 0.9–0.98 of
        // that at these scales: a key from 0.35 to 0.40 takes it in fully...
        let plane = samples(&edge_plane_of(
            &src,
            "fringe_step_plane.png",
            EdgeKey {
                sigma,
                low: 0.35,
                high: 0.40,
            },
        ));
        let at = |x: u32, y: u32| plane[(y * w + x) as usize];
        let (mid, row) = (w / 2, h * 3 / 4);
        let peak = at(mid - 1, row).max(at(mid, row));
        assert!(peak > 0.99, "{w}: the step's centre reads {peak}");
        // ...away from it, and along the slow ramp, nothing at all.
        assert_eq!(at(mid / 2, row), 0.0);
        assert_eq!(at(mid + mid / 2, row), 0.0);
        assert!(
            (0..w).all(|x| at(x, h / 8) == 0.0),
            "the ramp is not an edge"
        );
        // A key above the step's height selects nothing.
        let above = samples(&edge_plane_of(
            &src,
            "fringe_step_above.png",
            EdgeKey {
                sigma,
                low: 0.56,
                high: 0.60,
            },
        ));
        assert!(above.iter().all(|&v| v == 0.0), "{w}");
    }
}

// ── Defringe ─────────────────────────────────────────────────────────────────

fn defringe(purple: f32, green: f32) -> GradeOp {
    GradeOp::Defringe(Defringe {
        purple: FringeBand {
            hue: KeyBand {
                centre: 290.0,
                width: 60.0,
                softness: 20.0,
            },
            amount: purple,
        },
        green: FringeBand {
            hue: KeyBand {
                centre: 115.0,
                width: 60.0,
                softness: 20.0,
            },
            amount: green,
        },
        edges: EdgeKey {
            sigma: 0.004,
            low: 0.05,
            high: 0.15,
        },
    })
}

/// A dark–bright step at x = 200 with a three-pixel purple fringe on its
/// bright side, a green fringe along a second step at y = 150, a purple
/// patch far from any edge, and grey everywhere else.
fn fringed(w: u32, h: u32) -> Image {
    image16(w, h, 3, |x, y| {
        if (40.0..70.0).contains(&x) && (220.0..260.0).contains(&y) {
            return [0.45, 0.25, 0.55]; // purple, flat, off every edge
        }
        if y < 150.0 {
            let base = if x < 200.0 { 0.1 } else { 0.9 };
            if (200.0..203.0).contains(&x) {
                return [0.75, 0.45, 0.9]; // purple fringe
            }
            [base, base, base]
        } else if y < 153.0 {
            [0.35, 0.6, 0.3] // green fringe
        } else {
            [0.5, 0.5, 0.5]
        }
    })
}

#[test]
fn defringe_takes_the_fringes_out_and_leaves_everything_else_bit_identical() {
    let (w, h) = (400u32, 300u32);
    let src = write_png("fringe_defringe_in.png", &fringed(w, h));
    let out = scratch("fringe_defringe_out.png");
    let r = convert(ConvertRequest {
        grade: Some(one_layer(None, vec![defringe(1.0, 1.0)])),
        ..request(&src, &out)
    })
    .unwrap();
    assert!(
        r.render.nodes.iter().any(|n| n.kind == "GradeOps"),
        "the defringe ran in a GradeOps node"
    );
    let plain_path = scratch("fringe_defringe_plain.png");
    convert(ConvertRequest {
        grade: Some(one_layer(None, vec![exposure(0.0)])),
        ..request(&src, &plain_path)
    })
    .unwrap();
    let (before, after, plain) = (decoded(&src), decoded(&out), decoded(&plain_path));
    let (a, b) = (samples(&before), samples(&after));
    let px = |v: &[f64], x: u32, y: u32| {
        let i = ((y * w + x) * 3) as usize;
        [v[i], v[i + 1], v[i + 2]]
    };
    let chroma = |p: [f64; 3]| {
        p.iter().cloned().fold(0f64, f64::max) - p.iter().cloned().fold(1f64, f64::min)
    };
    // The fringes' chroma is mostly gone, at the step's centre entirely.
    for (x, y) in [(200u32, 75u32), (201, 75), (100, 150), (300, 151)] {
        let (was, is) = (chroma(px(&a, x, y)), chroma(px(&b, x, y)));
        assert!(is < 0.35 * was, "({x}, {y}): chroma {was:.3} → {is:.3}");
    }
    // Every pixel away from the fringed steps is untouched — except the
    // purple patch's own rim, which is a purple edge against grey and is
    // defringed like any other (as Lightroom's is); its middle is not.
    let mut untouched = 0;
    for y in 0..h {
        for x in 0..w {
            let far_from_edges = !(180..=225).contains(&x) && !(130..=175).contains(&y);
            let patch_rim = (32..78).contains(&x)
                && (212..268).contains(&y)
                && !((48..62).contains(&x) && (228..252).contains(&y));
            if far_from_edges && !patch_rim {
                let i = ((y * w + x) * 6) as usize;
                assert_eq!(plain.data[i..i + 6], after.data[i..i + 6], "({x}, {y})");
                untouched += 1;
            }
        }
    }
    assert!(untouched > 60_000);
    let (x, y) = (55u32, 240u32);
    let i = ((y * w + x) * 6) as usize;
    assert_eq!(
        plain.data[i..i + 6],
        after.data[i..i + 6],
        "the flat purple patch is no fringe"
    );
}

#[test]
fn defringe_at_zero_is_the_identity_and_grey_is_refused() {
    let (w, h) = (400u32, 300u32);
    let src = write_png("fringe_identity_in.png", &fringed(w, h));
    let (a, b) = (
        scratch("fringe_identity_a.png"),
        scratch("fringe_identity_b.png"),
    );
    convert(ConvertRequest {
        grade: Some(one_layer(None, vec![exposure(0.0)])),
        ..request(&src, &a)
    })
    .unwrap();
    convert(ConvertRequest {
        grade: Some(one_layer(None, vec![defringe(0.0, 0.0)])),
        ..request(&src, &b)
    })
    .unwrap();
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    // On one channel (in a stage that can hold one), refused by the op.
    let mut grey = one_layer(None, vec![defringe(0.5, 0.5)]);
    grey.layers[0].stages[0].space = GradeSpace::LinearWorking;
    match convert(ConvertRequest {
        grade: Some(grey),
        pixel: PixelSpec {
            depth: None,
            channels: Some(1),
        },
        ..request(&src, &a)
    }) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(field, "grade.layers[0].stages[0].ops[0]")
        }
        other => panic!("{other:?}"),
    }
}

// ── Lateral CA ───────────────────────────────────────────────────────────────

/// A checkerboard of 36 px squares with soft (≈ 1 px) edges, sRGB-encoded.
fn checker(x: f64, y: f64) -> f64 {
    let soft = |t: f64| {
        let d = t.rem_euclid(36.0);
        let e = d.min(36.0 - d);
        (e / 1.2).min(1.0)
    };
    let cell = ((x / 36.0).floor() as i64 + (y / 36.0).floor() as i64).rem_euclid(2) as f64;
    let edge = soft(x).min(soft(y));
    let v = 0.15 + 0.7 * cell;
    0.5 + (v - 0.5) * edge
}

fn aberrated(
    name: &str,
    w: u32,
    h: u32,
    red: impl Fn(f64) -> f64,
    blue: impl Fn(f64) -> f64,
) -> String {
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    // Red at radius r in the picture shows the scene at radius r / scale.
    let seen = |x: f64, y: f64, scale: &dyn Fn(f64) -> f64| {
        let (dx, dy) = (x - cx, y - cy);
        let k = scale(dx.hypot(dy));
        checker(cx + dx / k, cy + dy / k)
    };
    let img = image16(w, h, 3, |x, y| {
        [seen(x, y, &red), checker(x, y), seen(x, y, &blue)]
    });
    write_png(name, &img)
}

fn centred_ca() -> LensGeometry {
    LensGeometry {
        centre: Point { x: 0.5, y: 0.5 },
        unit: RadiusUnit::HalfDiagonal,
    }
}

/// `ImageAnalysis { LateralCa }` on a decoded file through the graph.
fn lateral_ca_with(
    source: Source,
    input: InputFormat,
    geometry: LensGeometry,
    model: LateralCaFit,
    planes: ChannelPlanes,
    threads: u32,
    limits: Option<Limits>,
) -> Result<LateralCaReport, PixlError> {
    let info = probe(source.clone())?;
    let mut resources = empty_resources();
    let file = match source {
        Source::Path(p) => FileSource::Path(p),
        Source::Bytes(bytes) => {
            resources.files.insert("src".into(), Arc::new(bytes));
            FileSource::Key("src".into())
        }
    };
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
                name: "analysis".into(),
                kind: NodeKind::ImageAnalysis(ImageAnalysis {
                    analysis: ImageAnalysisKind::LateralCa {
                        geometry,
                        model,
                        planes,
                    },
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
            m.downcast_ref::<LateralCaReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not a LateralCaReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("expected a measurement, got {other:?}"),
        }),
    }
}

fn lateral_ca_path(
    src: &str,
    model: LateralCaFit,
    threads: u32,
) -> Result<LateralCaReport, PixlError> {
    lateral_ca_with(
        Source::Path(src.to_string()),
        InputFormat::Png,
        centred_ca(),
        model,
        ChannelPlanes::Frame,
        threads,
        None,
    )
}

#[test]
fn a_planted_scale_is_measured_back() {
    let (w, h) = (1200u32, 800u32);
    let src = aberrated("fringe_ca_scale.png", w, h, |_| 1.002, |_| 0.9985);
    let report = lateral_ca_path(&src, LateralCaFit::Scale, 4).unwrap();
    eprintln!("{report:?}");
    let LateralCaModel::Scale { red, blue } = report.lateral_ca.model else {
        panic!("{:?}", report.lateral_ca.model)
    };
    assert!((red - 1.002).abs() < 1e-4, "red {red}");
    assert!((blue - 0.9985).abs() < 1e-4, "blue {blue}");
    assert!(report.red_points > 500 && report.blue_points > 500);
    assert!(
        report.red_after_px < 0.25 * report.red_before_px,
        "{report:?}"
    );
    // The same answer on one thread and on seven.
    let again = lateral_ca_path(&src, LateralCaFit::Scale, 7).unwrap();
    assert_eq!(again.lateral_ca, report.lateral_ca);
    assert_eq!(again.red_points, report.red_points);

    // Corrected with the suggestion, red and blue sit on green.
    let out = scratch("fringe_ca_corrected.png");
    convert(ConvertRequest {
        lens: Some(LensCorrection {
            distortion: None,
            lateral_ca: Some(report.lateral_ca.clone()),
            vignetting: None,
            outside: Some(Outside::Crop),
            resampler: Some(Resampler::Lanczos3),
            flat_field: None,
        }),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(&src, &out)
    })
    .unwrap();
    let fixed = decoded(&out);
    let v = samples(&fixed);
    let misfit = |img_v: &[f64], iw: u32, ih: u32| {
        let mut worst = 0f64;
        for y in (ih / 10)..(ih * 9 / 10) {
            for x in (iw / 10)..(iw * 9 / 10) {
                let i = ((y * iw + x) * 3) as usize;
                worst = worst.max((img_v[i] - img_v[i + 1]).abs());
            }
        }
        worst
    };
    let before = misfit(&samples(&decoded(&src)), w, h);
    let after = misfit(&v, fixed.width, fixed.height);
    eprintln!("red–green misfit {before:.4} → {after:.4}");
    assert!(after < 0.3 * before, "{before} → {after}");
}

#[test]
fn a_planted_polynomial_is_measured_back() {
    let (w, h) = (1200u32, 800u32);
    let half_diagonal = (w as f64).hypot(h as f64) / 2.0;
    // Lensfun's poly3 TCA: r' = r (v + c ρ + b ρ²), ρ = r / half diagonal.
    let (v, c, b) = (1.0008, 0.0015, -0.0006);
    let red = move |r: f64| {
        let rho = r / half_diagonal;
        v + c * rho + b * rho * rho
    };
    let src = aberrated("fringe_ca_poly3.png", w, h, red, |_| 1.0);
    let report = lateral_ca_path(&src, LateralCaFit::Poly3, 4).unwrap();
    eprintln!("{report:?}");
    let LateralCaModel::Poly3 { red: got, .. } = report.lateral_ca.model else {
        panic!("{:?}", report.lateral_ca.model)
    };
    // Compare the shifts the curves predict, not the coefficients (they
    // trade off, and each point is measured to about 0.1 px).
    for rho in [0.3f64, 0.5, 0.7, 0.9] {
        let r = rho * half_diagonal;
        let want = r * (red(r) - 1.0);
        let have = r * (got.v as f64 + got.c as f64 * rho + got.b as f64 * rho * rho - 1.0);
        eprintln!("ρ {rho}: shift {have:.3} px for {want:.3}");
        assert!(
            (want - have).abs() < 0.08,
            "ρ {rho}: {have:.3} px for {want:.3}"
        );
    }
    assert!(
        report.red_after_px < 0.2 * report.red_before_px,
        "{report:?}"
    );
}

#[test]
fn lateral_ca_is_refused_by_name_where_it_cannot_be_measured() {
    // A flat picture has no edges to measure.
    let flat = write_png(
        "fringe_flat.png",
        &image16(600, 400, 3, |_, _| [0.5, 0.5, 0.5]),
    );
    match lateral_ca_path(&flat, LateralCaFit::Scale, 2) {
        Err(PixlError::Unsupported { operation, .. }) => assert_eq!(operation, "lateral ca"),
        other => panic!("{other:?}"),
    }
    // Poly3 needs one radius.
    match lateral_ca_with(
        Source::Path(flat.clone()),
        InputFormat::Png,
        LensGeometry {
            centre: Point { x: 0.5, y: 0.5 },
            unit: RadiusUnit::Focal { x: 0.8, y: 0.9 },
        },
        LateralCaFit::Poly3,
        ChannelPlanes::Frame,
        2,
        None,
    ) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "geometry.unit"),
        other => panic!("{other:?}"),
    }
    // A centre off the frame.
    match lateral_ca_with(
        Source::Path(flat),
        InputFormat::Png,
        LensGeometry {
            centre: Point { x: 1.5, y: 0.5 },
            unit: RadiusUnit::HalfDiagonal,
        },
        LateralCaFit::Scale,
        ChannelPlanes::Frame,
        2,
        None,
    ) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "geometry.centre.x"),
        other => panic!("{other:?}"),
    }
}

fn raw_develop_mode(mode: &RawMode) -> RawDevelopMode {
    match mode {
        RawMode::Develop {
            scaling,
            demosaic,
            white_balance,
            calibrate,
            srgb_gamma,
            colour,
            ..
        } => RawDevelopMode::Clamped {
            scaling: *scaling,
            demosaic: *demosaic,
            white_balance: *white_balance,
            calibrate: *calibrate,
            srgb_gamma: *srgb_gamma,
            colour: colour.clone(),
        },
        RawMode::Scene {
            white_balance,
            highlights,
            denoise,
            colour,
            demosaic,
            ..
        } => RawDevelopMode::Scene {
            white_balance: *white_balance,
            highlights: *highlights,
            denoise: *denoise,
            colour: colour.clone(),
            demosaic: demosaic.clone(),
        },
        RawMode::EmbeddedPreview => panic!("a preview is not a develop"),
    }
}

/// Build a RAW pipeline (`RawDecode` -> `RawDevelop` or
/// `RawEmbeddedPreview`) and run `LateralCa` on it.
fn raw_lateral_ca(
    path: &str,
    mode: &RawMode,
    planes: ChannelPlanes,
    threads: u32,
) -> Result<LateralCaReport, PixlError> {
    let mut nodes = Vec::new();
    let mut next = 1u128;
    let mut uid = || {
        let u = Uid(next);
        next += 1;
        u
    };
    let source = FileSource::Path(path.to_string());
    let cur = match mode {
        RawMode::EmbeddedPreview => {
            let u = uid();
            nodes.push(Node {
                uid: u,
                name: "source".into(),
                kind: NodeKind::RawEmbeddedPreview(RawEmbeddedPreview {
                    source,
                    colour: SourceColour::Stated {
                        space: ColorSpaceRef::Srgb,
                    },
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            });
            u
        }
        RawMode::Develop {
            crop,
            resolution,
            dng_opcodes,
            ..
        }
        | RawMode::Scene {
            crop,
            resolution,
            dng_opcodes,
            ..
        } => {
            let decode = uid();
            nodes.push(Node {
                uid: decode,
                name: "raw/decode".into(),
                kind: NodeKind::RawDecode(RawDecode {
                    source,
                    dng_opcodes: *dng_opcodes,
                    frame: RawFrame {
                        crop: *crop,
                        resolution: *resolution,
                        upright: true,
                    },
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            });
            let develop = uid();
            nodes.push(Node {
                uid: develop,
                name: "raw/develop".into(),
                kind: NodeKind::RawDevelop(RawDevelop {
                    mode: raw_develop_mode(mode),
                    colour: SourceColour::Embedded,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "mosaic".into(),
                    from: decode,
                }],
            });
            develop
        }
    };
    let analysis = uid();
    nodes.push(Node {
        uid: analysis,
        name: "analysis".into(),
        kind: NodeKind::ImageAnalysis(ImageAnalysis {
            analysis: ImageAnalysisKind::LateralCa {
                geometry: centred_ca(),
                model: LateralCaFit::Scale,
                planes,
            },
        }),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: cur,
        }],
    });
    let report = render(RenderRequest {
        graph: Graph {
            nodes,
            outputs: vec![Output {
                name: "analysis".into(),
                from: analysis,
            }],
        },
        outputs: vec!["analysis".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: empty_resources(),
    })
    .map_err(bare_error)?;
    match &report.outputs[0].1 {
        Value::Measurement(m) => {
            m.downcast_ref::<LateralCaReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not a LateralCaReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("expected a measurement, got {other:?}"),
        }),
    }
}

/// The graph lens correction refuses `ChannelPlanes::Camera` on a frame with
/// no camera planes (a decoded JPEG).
fn camera_lens_refusal() -> Result<(), PixlError> {
    let decode = Uid(1);
    let lens = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: decode,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Path(fixture("jpeg_test.jpeg")),
                    input: InputFormat::Jpeg,
                    colour: SourceColour::Embedded,
                    gain_map: None,
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: lens,
                name: "lens".into(),
                kind: NodeKind::LensCorrection(LensNode {
                    lens: LensCorrection {
                        distortion: None,
                        lateral_ca: Some(LateralCa {
                            model: LateralCaModel::Scale {
                                red: 1.001,
                                blue: 1.0,
                            },
                            geometry: centred_ca(),
                            amount: 1.0,
                            planes: ChannelPlanes::Camera,
                        }),
                        vignetting: None,
                        // Stated, so the planes are this lens's only fault:
                        // a correction that moves pixels names its outside
                        // and its resampler, or `lens.outside` is refused
                        // first.
                        outside: Some(Outside::Crop),
                        resampler: Some(Resampler::Bilinear),
                        flat_field: None,
                    },
                    channels: 3,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: decode,
                }],
            },
        ],
        outputs: vec![Output {
            name: "image".into(),
            from: lens,
        }],
    };
    render(RenderRequest {
        graph,
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources: empty_resources(),
    })
    .map(|_| ())
    .map_err(bare_error)
}

/// A developed RAW is measured in the planes the request names (Pass 61).
/// In `Camera` the develop's camera → frame matrix is taken back out, so
/// Develop (16-bit, the sRGB curve, its highlight rule) and Scene (linear
/// PixlRGB, unclipped) find the same shifts; `Camera` is refused where there
/// are no camera planes, and the graph's `LensCorrection` refuses
/// `ChannelPlanes::Camera` on a `Frame` image.
#[test]
fn a_raw_is_measured_in_the_cameras_planes_in_develop_and_scene_alike() {
    let path = fixture("raw_test.CR2");
    let scene_mode = RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    };
    let develop = raw_lateral_ca(
        &path,
        &RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        },
        ChannelPlanes::Camera,
        8,
    )
    .unwrap();
    assert_eq!(develop.lateral_ca.planes, ChannelPlanes::Camera);
    let scene = raw_lateral_ca(&path, &scene_mode, ChannelPlanes::Camera, 8).unwrap();
    let field = |r: Result<LateralCaReport, PixlError>| match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("{other:?}"),
    };
    // The camera planes are refused on a source with none, and the lens node
    // refuses them on a Frame image.
    assert_eq!(
        field(raw_lateral_ca(
            &path,
            &RawMode::EmbeddedPreview,
            ChannelPlanes::Camera,
            8
        )),
        "planes"
    );
    assert_eq!(
        field(lateral_ca_with(
            Source::Path(fixture("jpeg_test.jpeg")),
            InputFormat::Jpeg,
            centred_ca(),
            LateralCaFit::Scale,
            ChannelPlanes::Camera,
            8,
            None
        )),
        "planes"
    );
    match camera_lens_refusal() {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(field, "lens.lateral_ca.planes")
        }
        other => panic!("expected the lens node to refuse Camera planes, got {other:?}"),
    }
    let scale = |r: &LateralCaReport| match r.lateral_ca.model {
        LateralCaModel::Scale { red, blue } => (red, blue),
        ref other => panic!("{other:?}"),
    };
    let (d, s) = (scale(&develop), scale(&scene));
    eprintln!(
        "Develop: red {:.6} blue {:.6} ({:.3} → {:.3} px, {:.3} → {:.3} px); Scene: red {:.6} blue {:.6} ({:.3} → {:.3} px, {:.3} → {:.3} px)",
        d.0,
        d.1,
        develop.red_before_px,
        develop.red_after_px,
        develop.blue_before_px,
        develop.blue_after_px,
        s.0,
        s.1,
        scene.red_before_px,
        scene.red_after_px,
        scene.blue_before_px,
        scene.blue_after_px
    );
    assert!((d.0 - s.0).abs() < 1e-4, "red {} against {}", d.0, s.0);
    assert!((d.1 - s.1).abs() < 1e-4, "blue {} against {}", d.1, s.1);
    assert!(scene.red_after_px < scene.red_before_px);
}

// ── The two planes measured by hand (ignored) ───────────────────────────────

fn lens_detail(report: &ConvertGraphReport) -> String {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "LensCorrection")
        .and_then(|n| n.detail.as_deref())
        .unwrap_or("")
        .to_string()
}

fn scene_camera_to_working(file: &str, resolution: RawResolution) -> [[f32; 3]; 3] {
    let decode = Uid(1);
    let develop = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: decode,
                name: "raw/decode".into(),
                kind: NodeKind::RawDecode(RawDecode {
                    source: FileSource::Path(file.to_string()),
                    dng_opcodes: DngOpcodes::APPLY,
                    frame: RawFrame {
                        crop: DngCrop::Best,
                        resolution,
                        upright: true,
                    },
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: develop,
                name: "raw/develop".into(),
                kind: NodeKind::RawDevelop(RawDevelop {
                    mode: RawDevelopMode::Scene {
                        white_balance: RawWhiteBalance::AsShot,
                        highlights: Highlights::Unclipped,
                        denoise: None,
                        colour: CameraColour::Container,
                        demosaic: pixl_engine::SceneDemosaic::Classic,
                    },
                    colour: SourceColour::Embedded,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "mosaic".into(),
                    from: decode,
                }],
            },
        ],
        outputs: vec![Output {
            name: "image".into(),
            from: develop,
        }],
    };
    let report = render(RenderRequest {
        graph,
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(8),
        limits: None,
        cancel: None,
        cache: None,
        resources: empty_resources(),
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Image(img) => match img.planes {
            ImagePlanes::Camera(c) => c.to_frame,
            ImagePlanes::Frame => panic!("the Scene develop carries camera planes"),
        },
        other => panic!("expected an image, got {other:?}"),
    }
}

#[test]
#[ignore]
fn lateral_ca_in_the_cameras_planes_against_the_frames_measured() {
    let raws = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/raws");
    let files = [
        fixture("raw_test.CR2"),
        raws.join("canon_r6m2.CR3").to_string_lossy().into_owned(),
        raws.join("sony_a7m4.ARW").to_string_lossy().into_owned(),
        raws.join("panasonic_lx7.RW2")
            .to_string_lossy()
            .into_owned(),
        raws.join("nikon_df_portrait.NEF")
            .to_string_lossy()
            .into_owned(),
        raws.join("olympus_e410.ORF").to_string_lossy().into_owned(),
    ];
    let cell = std::env::var("PIXL_P61_CELL").is_ok();
    let (resolution, files) = if cell {
        (
            RawResolution::Cell,
            vec![files[0].clone(), files[3].clone(), files[4].clone()],
        )
    } else {
        (RawResolution::Full, files.to_vec())
    };
    let only = std::env::var("PIXL_P61_ONLY").ok();
    for file in files
        .iter()
        .filter(|f| only.as_ref().is_none_or(|o| f.contains(o.as_str())))
    {
        if std::panic::catch_unwind(|| lateral_ca_measured(file, resolution)).is_err() {
            eprintln!("== {file}: not measured (the panic above)");
        }
    }
}

fn lateral_ca_measured(file: &str, resolution: RawResolution) {
    let develop = RawMode::Develop {
        scaling: true,
        demosaic: true,
        white_balance: true,
        calibrate: true,
        srgb_gamma: true,
        crop: DngCrop::Best,
        resolution,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
    };
    let raw_request = |sink: &str, lens: Option<LensCorrection>| ConvertRequest {
        input: InputFormat::Raw,
        raw: Some(develop.clone()),
        lens,
        threads: 8,
        ..request(file, sink)
    };
    let scale = |r: &LateralCaReport| match r.lateral_ca.model {
        LateralCaModel::Scale { red, blue } => (red, blue),
        ref other => panic!("{other:?}"),
    };
    let ca = |(red, blue): (f32, f32), planes| LensCorrection {
        distortion: None,
        lateral_ca: Some(LateralCa {
            model: LateralCaModel::Scale { red, blue },
            geometry: centred_ca(),
            amount: 1.0,
            planes,
        }),
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    };

    // The developed frame, and the two fits.
    let plain = scratch("p61_plain.png");
    convert(raw_request(&plain, None)).unwrap();
    let fit = |planes| scale(&raw_lateral_ca(file, &develop, planes, 8).unwrap());
    let (camera_fit, frame_fit) = (fit(ChannelPlanes::Camera), fit(ChannelPlanes::Frame));
    let new = scratch("p61_new.png");
    let new_report = convert(raw_request(
        &new,
        Some(ca(camera_fit, ChannelPlanes::Camera)),
    ))
    .unwrap();
    let old = scratch("p61_old.png");
    convert(raw_request(&old, Some(ca(frame_fit, ChannelPlanes::Frame)))).unwrap();
    // The Frame fit on a Scene develop, out through sRGB at 16 bits.
    let scene_frame = scratch("p61_scene_frame.png");
    convert(ConvertRequest {
        input: InputFormat::Raw,
        raw: Some(RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Unclipped,
            crop: DngCrop::Best,
            denoise: None,
            resolution,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: pixl_engine::SceneDemosaic::Classic,
        }),
        lens: Some(ca(frame_fit, ChannelPlanes::Frame)),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        threads: 8,
        ..request(file, &scene_frame)
    })
    .unwrap();

    // camera -> linear sRGB: Scene's camera -> linear PixlRGB, then
    // PixlRGB -> sRGB; inverted.
    let camera_to_working = scene_camera_to_working(file, RawResolution::Cell);
    let c: Vec<f64> = camera_to_working
        .iter()
        .flatten()
        .map(|v| f64::from(*v))
        .collect();
    let to_srgb = [
        [2.528057, -1.579424, 0.051367],
        [-0.277673, 1.428539, -0.150866],
        [-0.017131, -0.144217, 1.161348],
    ];
    let m: [[f64; 3]; 3] = std::array::from_fn(|r| {
        std::array::from_fn(|k| (0..3).map(|j| to_srgb[r][j] * c[j * 3 + k]).sum())
    });
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let inv = [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det,
        ],
    ];
    let eotf = |v: f64| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let oetf = |v: f64| {
        if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    };

    let name = std::path::Path::new(file)
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let detail = lens_detail(&new_report);
    let changed = detail
        .lines()
        .find(|l| l.contains("camera's own planes"))
        .unwrap_or(&detail)
        .to_string();
    eprintln!("== {name}: fits: frame planes {frame_fit:?}, camera planes {camera_fit:?}");
    eprintln!("   {changed}");
    for (label, path) in [
        ("uncorrected", &plain),
        ("Develop, frame planes", &old),
        ("Develop, camera planes", &new),
        (
            "Scene, Develop's frame fit in its frame planes",
            &scene_frame,
        ),
    ] {
        let img = decoded(path);
        let (w, h) = (img.width as usize, img.height as usize);
        let v: Vec<f32> = img
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(u16::from_ne_bytes([b[0], b[1]])) / 65535.0)
            .collect();
        let y = |i: usize| 0.2126 * v[i * 3] + 0.7152 * v[i * 3 + 1] + 0.0722 * v[i * 3 + 2];
        let grad = |at: usize| (y(at + 1) - y(at - 1)).abs() + (y(at + w) - y(at - w)).abs();
        let mut sorted: Vec<f32> = (1..h - 1)
            .flat_map(|j| (1..w - 1).map(move |i| j * w + i))
            .map(grad)
            .collect();
        let k = sorted.len() * 99 / 100;
        let t = *sorted.select_nth_unstable_by(k, f32::total_cmp).1;
        drop(sorted);
        let (mut rg, mut bg, mut n) = (0f64, 0f64, 0usize);
        for j in 1..h - 1 {
            for i in 1..w - 1 {
                let at = j * w + i;
                if grad(at) >= t {
                    rg += f64::from((v[at * 3] - v[at * 3 + 1]).abs());
                    bg += f64::from((v[at * 3 + 2] - v[at * 3 + 1]).abs());
                    n += 1;
                }
            }
        }
        // Measured in the output's own (sRGB) planes.
        let srgb = lateral_ca_path(path, LateralCaFit::Scale, 8).unwrap();
        // And in the camera's: the output taken back through the camera →
        // sRGB matrix, halved so it fits, written as a PNG of its planes.
        let mut cam = Vec::with_capacity(v.len() * 2);
        for px in v.as_chunks::<3>().0 {
            let lin = [0, 1, 2].map(|k| eotf(f64::from(px[k])));
            for row in &inv {
                let c = (row[0] * lin[0] + row[1] * lin[1] + row[2] * lin[2]) * 0.5;
                let q = (oetf(c.clamp(0.0, 1.0)) * 65535.0).round() as u16;
                cam.extend_from_slice(&q.to_ne_bytes());
            }
        }
        drop(v);
        let cam_path = write_png(
            "p61_camera_planes.png",
            &Image {
                width: img.width,
                height: img.height,
                channels: 3,
                depth: Depth::Sixteen,
                data: cam,
                meta: Meta::default(),
            },
        );
        let camera = lateral_ca_path(&cam_path, LateralCaFit::Scale, 8).unwrap();
        let line = |r: &LateralCaReport| {
            let (red, blue) = scale(r);
            format!(
                "red {:.3} px ({} points, fit {red:.6}), blue {:.3} px ({} points, fit {blue:.6})",
                r.red_before_px, r.red_points, r.blue_before_px, r.blue_points
            )
        };
        eprintln!("   {label}:");
        eprintln!("     sRGB planes:   {}", line(&srgb));
        eprintln!("     camera planes: {}", line(&camera));
        eprintln!(
            "     edges (top 1% of the luma gradient, {n} pixels): mean |R − G| {:.5}, |B − G| {:.5}",
            rg / n as f64,
            bg / n as f64
        );
    }
}
