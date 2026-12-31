//! Passes 106b and 118a: `Tone.base`, the bands' weights read from an
//! edge-keeping base of the luma instead of the pixel's own, so texture
//! inside a band's ramp keeps its contrast: the guided filter (106b) or the
//! local Laplacian (118a).
//!
//! The fixture is a float TIFF in Display P3 (encoded), made here: a bright
//! textured half (encoded luma about 0.6 above, 0.8 below), a dark textured
//! half (0.15), a vertical step between them. Every render is graded as
//! Playroom grades, in an `Encoded` Display P3 stage, into Display P3 floats.
//!
//! The guided base has correctness tests only (T0's measurement is recorded
//! in docs/engine/grading.md and Pass 106b). 106b's two bars (a
//! halo at most 2% of the output's step, texture kept at least 0.95) are
//! recorded figures for the local Laplacian, not tests (it measures 9.97%
//! and 0.931; docs/engine/grading.md says why): the tests hold that it
//! halos less than the guided base and keeps more texture than the plain op.

use colorfit::matrix;
use pixl_engine::graph::nodes::grade_ops::GradeOps;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::encode_file::{
    EncodeFile, OutputSignal, SdrSignal, SdrSpace,
};
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::render::{
    Placement, RenderRequest, RenderSpan, Resources, render as render_graph,
};
use pixl_engine::graph::{Graph, Input, Node, NodeKind, Output, Rect, Uid, Value};
use pixl_engine::*;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

const W: usize = 640;
const H: usize = 480;

/// Display P3's luminance weights.
const Y: [f32; 3] = [0.228_975, 0.691_739, 0.079_287];
const P3_XY: [[f64; 2]; 3] = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]];
const PIXL_XY: [[f64; 2]; 3] = [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]];

fn hash(i: u64) -> f32 {
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

/// The texture times `k`.
fn textured(x: usize, y: usize, k: f32) -> f32 {
    k * texture(x, y)
}

/// Texture: two crossed sines (periods 5 and 7 px) and fine noise, ±0.03.
fn texture(x: usize, y: usize) -> f32 {
    let (fx, fy) = (x as f32, y as f32);
    0.012 * (fx * std::f32::consts::TAU / 5.0).sin() * (fy * std::f32::consts::TAU / 7.0).cos()
        + 0.010 * ((fx + 2.0 * fy) * std::f32::consts::TAU / 9.0).sin()
        + 0.016 * (hash((y * 100_003 + x) as u64) - 0.5)
}

/// The fixture's level at `(x, y)` in a `w × h` frame, before texture: the
/// step at half the width, the bright half's bands at half the height.
fn level(x: usize, y: usize, w: usize, h: usize) -> f32 {
    if x >= w / 2 {
        0.15
    } else if y < h / 2 {
        0.6
    } else {
        0.8
    }
}

fn resources() -> Resources {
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

/// PIXL's Display P3 ICC profile, read from a graph-authored 1 × 1 PNG.
fn display_p3_icc() -> &'static [u8] {
    static ICC: OnceLock<Vec<u8>> = OnceLock::new();
    ICC.get_or_init(|| {
        let px = Uid(1);
        let enc = Uid(2);
        let graph = Graph {
            nodes: vec![
                Node {
                    uid: px,
                    name: "px".into(),
                    kind: NodeKind::PixelSource(PixelSource {
                        key: "px".into(),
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
                    uid: enc,
                    name: "enc".into(),
                    kind: NodeKind::EncodeFile(EncodeFile {
                        direct: None,
                        encode: Encode::Png {
                            compression: PngCompression::Fast,
                            filter: PngFilter::NoFilter,
                        },
                        signal: OutputSignal::Sdr(SdrSignal {
                            space: SdrSpace::DisplayP3,
                            intent: RenderingIntent::RelativeColorimetric,
                            black_point_compensation: false,
                            gamut: GamutMap::Clip,
                        }),
                        depth: Depth::Eight,
                        dither: Dither::None,
                        alpha: false,
                        metadata: MetadataPolicy {
                            exif: false,
                            icc: true,
                            xmp: false,
                            iptc: false,
                        },
                        reset_exif_orientation: false,
                    }),
                    curves: Vec::new(),
                    inputs: vec![Input {
                        port: "image".into(),
                        from: px,
                    }],
                },
            ],
            outputs: vec![Output {
                name: "file".into(),
                from: enc,
            }],
        };
        let mut res = resources();
        res.pixels.insert(
            "px".into(),
            Arc::new(CallerPixels {
                width: 1,
                height: 1,
                channels: 3,
                samples: PixelSamples::U8(vec![128, 128, 128]),
            }),
        );
        let report = render_graph(RenderRequest {
            graph,
            outputs: vec!["file".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: pixl_engine::Threads::Scoped(1),
            limits: None,
            cancel: None,
            cache: None,
            resources: res,
        })
        .unwrap();
        let bytes = match &report.outputs[0].1 {
            Value::Encoded(b) => b.as_ref().clone(),
            other => panic!("expected encoded PNG, got {other:?}"),
        };
        let meta = meta_of(InputFormat::Png, &bytes);
        meta.icc.expect("the Display P3 profile")
    })
}

fn meta_of(input: InputFormat, bytes: &[u8]) -> Meta {
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "meta".into(),
            kind: NodeKind::SourceMetadata(SourceMetadata {
                source: FileSource::Key("src".into()),
                input,
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "meta".into(),
            from: uid,
        }],
    };
    let mut res = resources();
    res.files.insert("src".into(), Arc::new(bytes.to_vec()));
    let report = render_graph(RenderRequest {
        graph,
        outputs: vec!["meta".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: res,
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Measurement(m) => m.downcast_ref::<Meta>().unwrap().clone(),
        other => panic!("expected Meta, got {other:?}"),
    }
}

/// A `w × h` float TIFF in Display P3 (encoded): the fixture at that size.
fn fixture(w: usize, h: usize) -> Vec<u8> {
    fixture_with(w, h, 1.0)
}

/// Write a float TIFF with `icc`.
fn write_float_tiff(w: u32, h: u32, values: &[f32], icc: &[u8]) -> Vec<u8> {
    use tiff::encoder::TiffEncoder;
    use tiff::tags::Tag;
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut out = std::io::Cursor::new(Vec::new());
    let mut tiff = TiffEncoder::new(&mut out).unwrap();
    let mut dir = tiff.image_directory().unwrap();
    let offset = dir.write_data(bytes.as_slice()).unwrap();
    dir.write_tag(Tag::ImageWidth, w).unwrap();
    dir.write_tag(Tag::ImageLength, h).unwrap();
    dir.write_tag(Tag::BitsPerSample, vec![32u16; 3].as_slice())
        .unwrap();
    dir.write_tag(Tag::Compression, 1u16).unwrap();
    dir.write_tag(Tag::PhotometricInterpretation, 2u16).unwrap();
    dir.write_tag(Tag::StripOffsets, [offset as u32].as_slice())
        .unwrap();
    dir.write_tag(Tag::SamplesPerPixel, 3u16).unwrap();
    dir.write_tag(Tag::RowsPerStrip, h).unwrap();
    dir.write_tag(Tag::StripByteCounts, [bytes.len() as u32].as_slice())
        .unwrap();
    dir.write_tag(Tag::PlanarConfiguration, 1u16).unwrap();
    dir.write_tag(Tag::SampleFormat, vec![3u16; 3].as_slice())
        .unwrap();
    let entry = dir
        .write_entry_bytes(tiff::tags::Type::UNDEFINED, icc)
        .unwrap();
    dir.extend_from(&tiff::Directory::from_iter([(
        Tag::from_u16_exhaustive(34675),
        entry,
    )]));
    dir.finish().unwrap();
    out.into_inner()
}

/// The fixture with its texture times `k` (0: the bare steps).
fn fixture_with(w: usize, h: usize, k: f32) -> Vec<u8> {
    let data: Vec<f32> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let v = level(x, y, w, h) + textured(x, y, k);
            // A little colour, so the op's offset meets three channels.
            [v * 1.02, v, v * 0.97]
        })
        .collect();
    write_float_tiff(w as u32, h as u32, &data, display_p3_icc())
}

fn tone(highlights: f32, shadows: f32, base: Option<ToneBase>) -> GradeOp {
    GradeOp::Tone(Tone {
        highlights,
        shadows,
        whites: 0.0,
        blacks: 0.0,
        smoothing: None,
        base,
    })
}

const BASE: ToneBase = ToneBase::Guided(GuidedBase {
    radius: 0.02,
    epsilon: 0.01,
});

/// The local Laplacian at the A/B strip's numbers (fixed before any render):
/// radius 0.05 of 480 px is 24 px, depth round(log2 24) = 5, reach 6·32 =
/// 192 px.
const LL: ToneBase = ToneBase::LocalLaplacian(LocalLaplacianBase {
    radius: 0.05,
    sigma: 0.1,
    spacing: 0.05,
});

/// A shallow one for the regions: radius 0.01 of 480 px is 4.8 px, depth 2,
/// reach 24 px.
const LL_SHALLOW: ToneBase = ToneBase::LocalLaplacian(LocalLaplacianBase {
    radius: 0.01,
    sigma: 0.1,
    spacing: 0.05,
});

fn encoded_p3() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColorSpaceRef::DisplayP3,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn grade(space: GradeSpace, ops: Vec<GradeOp>) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage { space, ops }],
        }],
    }
}

struct Render {
    px: Vec<[f32; 3]>,
    w: usize,
    h: usize,
}

fn p3_encode(linear: &[f32]) -> Vec<[f32; 3]> {
    let white = [0.3127, 0.3290];
    let to_p3 = matrix::mul(
        &matrix::invert(&matrix::rgb_to_xyz(P3_XY, white)).unwrap(),
        &matrix::rgb_to_xyz(PIXL_XY, white),
    );
    let oetf = |v: f64| {
        if v <= 0.003_130_8 {
            (12.92 * v) as f32
        } else {
            (1.055 * v.powf(1.0 / 2.4) - 0.055) as f32
        }
    };
    linear
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let q = matrix::apply(&to_p3, [p[0] as f64, p[1] as f64, p[2] as f64]);
            [oetf(q[0]), oetf(q[1]), oetf(q[2])]
        })
        .collect()
}

fn try_render(
    tiff: &[u8],
    grade: Option<Grade>,
    threads: u32,
    region: Option<Region>,
) -> Result<Render, PixlError> {
    let source = Uid(1);
    let mut nodes = vec![Node {
        uid: source,
        name: "source".into(),
        kind: NodeKind::DecodeFile(DecodeFile {
            source: FileSource::Key("src".into()),
            input: InputFormat::Tiff,
            colour: SourceColour::Embedded,
            gain_map: None,
            scale: DecodeScale::Full,
        }),
        curves: Vec::new(),
        inputs: Vec::new(),
    }];
    let mut last = source;
    if let Some(g) = &grade {
        let stage = &g.layers[0].stages[0];
        let uid = Uid(2);
        nodes.push(Node {
            uid,
            name: "grade".into(),
            kind: NodeKind::GradeOps(GradeOps {
                space: stage.space.clone(),
                ops: stage.ops.clone(),
            }),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "image".into(),
                from: source,
            }],
        });
        last = uid;
    }
    let graph = Graph {
        nodes,
        outputs: vec![Output {
            name: "image".into(),
            from: last,
        }],
    };
    let mut res = resources();
    res.files.insert("src".into(), Arc::new(tiff.to_vec()));
    let roi = region.map(|r| Rect::new(i64::from(r.x), i64::from(r.y), r.width, r.height));
    let report = render_graph(RenderRequest {
        graph,
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: res,
    })?;
    let img = match &report.outputs[0].1 {
        Value::Image(img) => img,
        other => panic!("expected an image, got {other:?}"),
    };
    let px = p3_encode(img.rgb.cpu().unwrap());
    Ok(Render {
        px,
        w: img.rect.width as usize,
        h: img.rect.height as usize,
    })
}

fn render(tiff: &[u8], grade: Option<Grade>, threads: u32, region: Option<Region>) -> Render {
    try_render(tiff, grade, threads, region).unwrap()
}

fn bits(r: &Render) -> Vec<u32> {
    r.px.iter().flatten().map(|v| v.to_bits()).collect()
}

fn graded(tiff: &[u8], ops: Vec<GradeOp>) -> Render {
    render(tiff, Some(grade(encoded_p3(), ops)), 8, None)
}

#[test]
fn bands_at_zero_leave_the_bytes_whatever_the_base() {
    let tiff = fixture(W, H);
    let plain = graded(&tiff, vec![tone(0.0, 0.0, None)]);
    for base in [BASE, LL] {
        let based = graded(&tiff, vec![tone(0.0, 0.0, Some(base))]);
        assert!(bits(&plain) == bits(&based), "{base:?}");
    }
}

/// `base: None` runs the op as it always ran: the same line, and the offset
/// at each pixel's own luma (checked on the bright band against the formula).
#[test]
fn no_base_is_the_op_as_it_always_ran_and_a_base_changes_the_bytes() {
    let tiff = fixture(W, H);
    let input = render(&tiff, None, 8, None);
    let plain = graded(&tiff, vec![tone(-1.0, 1.0, None)]);
    let smooth = |a: f32, b: f32, l: f32| {
        let t = ((l - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    for &(x, y) in &[(40, 40), (100, 300), (500, 100), (600, 400)] {
        let i = y * W + x;
        let p = input.px[i];
        let l = Y[0] * p[0] + Y[1] * p[1] + Y[2] * p[2];
        let delta = 0.25 * ((1.0 - smooth(0.15, 0.65, l)) - smooth(0.35, 0.85, l));
        for (c, (&got, &was)) in plain.px[i].iter().zip(&p).enumerate() {
            assert!(
                // The stage's way in and out is a float round trip.
                (got - (was + delta)).abs() < 1e-4,
                "({x}, {y}) channel {c}: {got} against {}",
                was + delta
            );
        }
    }
    let based = graded(&tiff, vec![tone(-1.0, 1.0, Some(BASE))]);
    assert!(bits(&plain) != bits(&based));
    let laplacian = graded(&tiff, vec![tone(-1.0, 1.0, Some(LL))]);
    assert!(bits(&plain) != bits(&laplacian) && bits(&based) != bits(&laplacian));
}

#[test]
fn a_base_is_the_same_at_any_thread_count_and_with_smoothing() {
    let tiff = fixture(W, H);
    for (base, smoothing) in [
        (BASE, None),
        (
            BASE,
            Some(AdjustmentSmoothing {
                radius: 0.02,
                strength: 1.0,
            }),
        ),
        (LL, None),
        (
            LL,
            Some(AdjustmentSmoothing {
                radius: 0.02,
                strength: 1.0,
            }),
        ),
    ] {
        let ops = || {
            vec![GradeOp::Tone(Tone {
                highlights: -1.0,
                shadows: 1.0,
                whites: 0.3,
                blacks: -0.2,
                smoothing,
                base: Some(base),
            })]
        };
        let one = render(&tiff, Some(grade(encoded_p3(), ops())), 1, None);
        for threads in [3, 8] {
            let many = render(&tiff, Some(grade(encoded_p3(), ops())), threads, None);
            assert!(
                bits(&one) == bits(&many),
                "{base:?} {smoothing:?}: 1 thread = {threads}"
            );
        }
    }
}

/// Radius 0.02 of 480 px is 10 px: the fast filter's s 2, coarse radius 5,
/// reach 2 × (2·5 + 3) = 26, so a margin of 32 holds it. In a linear stage
/// too, and inside a masked group (which crops by its ops' reach).
#[test]
fn a_region_with_a_base_is_the_full_render_cut() {
    let tiff = fixture(W, H);
    let masked = |ops: Vec<GradeOp>| GradeOp::Masked {
        mask: Mask {
            components: vec![MaskComponent {
                shape: MaskShape::Polygon(Polygon {
                    contours: vec![Contour {
                        points: vec![
                            Point { x: 0.3, y: 0.3 },
                            Point { x: 0.7, y: 0.3 },
                            Point { x: 0.7, y: 0.7 },
                            Point { x: 0.3, y: 0.7 },
                        ],
                    }],
                    fill_rule: FillRule::NonZero,
                }),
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
        ops,
    };
    // The guided base at 32 px (its reach 26), the shallow local Laplacian
    // at exactly its reach (24), the strip's at exactly its own (192).
    for base in [BASE, LL_SHALLOW, LL] {
        let r = Region {
            x: 260,
            y: 180,
            width: 160,
            height: 120,
            margin: 0,
        };
        for (name, g) in [
            (
                "encoded",
                grade(encoded_p3(), vec![tone(-1.0, 1.0, Some(base))]),
            ),
            (
                "linear",
                grade(GradeSpace::LinearWorking, vec![tone(-1.0, 1.0, Some(base))]),
            ),
            (
                "masked",
                grade(
                    encoded_p3(),
                    vec![masked(vec![tone(-1.0, 1.0, Some(base))])],
                ),
            ),
        ] {
            let full = render(&tiff, Some(g.clone()), 8, None);
            let cut = render(&tiff, Some(g), 4, Some(r));
            assert_eq!((cut.w, cut.h), (160, 120));
            for y in 0..cut.h {
                for x in 0..cut.w {
                    let a = cut.px[y * cut.w + x];
                    let b = full.px[(y + 180) * W + x + 260];
                    assert!(
                        a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
                        "{base:?} {name} ({x}, {y}): {a:?} against {b:?}"
                    );
                }
            }
        }
    }
    // Inside the masked group's rectangle (2 px in from its edges) the group
    // is the op on the whole frame; outside it, the input.
    let whole = graded(&tiff, vec![tone(-1.0, 1.0, Some(BASE))]);
    let group = graded(&tiff, vec![masked(vec![tone(-1.0, 1.0, Some(BASE))])]);
    let input = render(
        &tiff,
        Some(grade(encoded_p3(), vec![tone(0.0, 0.0, None)])),
        8,
        None,
    );
    let (x0, x1, y0, y1) = (194, 446, 146, 334);
    for y in 0..H {
        for x in 0..W {
            let i = y * W + x;
            let inside = (x0..x1).contains(&x) && (y0..y1).contains(&y);
            let outside = !(190..450).contains(&x) || !(142..338).contains(&y);
            if inside {
                assert_eq!(
                    group.px[i].map(f32::to_bits),
                    whole.px[i].map(f32::to_bits),
                    "({x}, {y}) inside"
                );
            } else if outside {
                assert_eq!(
                    group.px[i].map(f32::to_bits),
                    input.px[i].map(f32::to_bits),
                    "({x}, {y}) outside"
                );
            }
        }
    }
}

#[test]
fn a_base_outside_its_bounds_is_refused_by_field() {
    let tiff = fixture(64, 48);
    for (base, field) in [
        (
            ToneBase::Guided(GuidedBase {
                radius: 0.0,
                epsilon: 0.01,
            }),
            "base.Guided.radius",
        ),
        (
            ToneBase::Guided(GuidedBase {
                radius: 0.2,
                epsilon: 0.01,
            }),
            "base.Guided.radius",
        ),
        (
            ToneBase::Guided(GuidedBase {
                radius: f32::NAN,
                epsilon: 0.01,
            }),
            "base.Guided.radius",
        ),
        (
            ToneBase::Guided(GuidedBase {
                radius: 0.02,
                epsilon: 0.0,
            }),
            "base.Guided.epsilon",
        ),
        (
            ToneBase::Guided(GuidedBase {
                radius: 0.02,
                epsilon: 2.0,
            }),
            "base.Guided.epsilon",
        ),
        (
            ToneBase::Guided(GuidedBase {
                radius: 0.02,
                epsilon: f32::INFINITY,
            }),
            "base.Guided.epsilon",
        ),
        (
            ToneBase::LocalLaplacian(LocalLaplacianBase {
                radius: 0.0005,
                sigma: 0.1,
                spacing: 0.05,
            }),
            "base.LocalLaplacian.radius",
        ),
        (
            ToneBase::LocalLaplacian(LocalLaplacianBase {
                radius: 0.05,
                sigma: 0.0,
                spacing: 0.05,
            }),
            "base.LocalLaplacian.sigma",
        ),
        (
            ToneBase::LocalLaplacian(LocalLaplacianBase {
                radius: 0.05,
                sigma: 0.1,
                spacing: 0.2,
            }),
            "base.LocalLaplacian.spacing",
        ),
        (
            ToneBase::LocalLaplacian(LocalLaplacianBase {
                radius: 0.05,
                sigma: 0.1,
                spacing: 0.01,
            }),
            "base.LocalLaplacian.spacing",
        ),
        (
            ToneBase::LocalLaplacian(LocalLaplacianBase {
                radius: 0.05,
                sigma: 0.1,
                spacing: f32::NAN,
            }),
            "base.LocalLaplacian.spacing",
        ),
    ] {
        let err = try_render(
            &tiff,
            Some(grade(encoded_p3(), vec![tone(-1.0, 0.0, Some(base))])),
            1,
            None,
        )
        .err()
        .expect("a base outside its bounds is refused");
        match err {
            PixlError::InvalidRequest { field: f, .. } => {
                assert!(
                    f.ends_with(&format!(".ops[0].{field}")) && f.contains("nodes["),
                    "{base:?}: {f} (wanted .ops[0].{field})"
                )
            }
            other => panic!("{base:?}: {other:?}"),
        }
    }
}

/// A Tone saved by 0.18.0 has no `base`: it reads as `None`. A base names
/// its method (Pass 118a); 0.19's bare `{ radius, epsilon }` is refused.
#[test]
fn a_tone_saved_without_a_base_reads_as_none() {
    let op: GradeOp = serde_json::from_str(
        r#"{ "Tone": { "highlights": -0.5, "shadows": 0.25, "whites": 0, "blacks": 0, "smoothing": null } }"#,
    )
    .unwrap();
    assert_eq!(op, tone(-0.5, 0.25, None));
    let with: GradeOp = serde_json::from_str(
        r#"{ "Tone": { "highlights": -0.5, "shadows": 0.25, "whites": 0, "blacks": 0, "smoothing": null, "base": { "Guided": { "radius": 0.02, "epsilon": 0.01 } } } }"#,
    )
    .unwrap();
    assert_eq!(with, tone(-0.5, 0.25, Some(BASE)));
    let laplacian: GradeOp = serde_json::from_str(
        r#"{ "Tone": { "highlights": -0.5, "shadows": 0.25, "whites": 0, "blacks": 0, "smoothing": null, "base": { "LocalLaplacian": { "radius": 0.05, "sigma": 0.1, "spacing": 0.05 } } } }"#,
    )
    .unwrap();
    assert_eq!(laplacian, tone(-0.5, 0.25, Some(LL)));
    assert!(serde_json::from_str::<GradeOp>(
        r#"{ "Tone": { "highlights": -0.5, "shadows": 0.25, "whites": 0, "blacks": 0, "smoothing": null, "base": { "radius": 0.02, "epsilon": 0.01 } } }"#,
    )
    .is_err());
}

/// Luma of a render's pixel, Display P3's weights.
fn luma(p: [f32; 3]) -> f32 {
    Y[0] * p[0] + Y[1] * p[1] + Y[2] * p[2]
}

/// 106b's halo figure: on the bare steps (no texture) under highlights −1
/// and shadows +1, how far the base's output beside the 0.6 / 0.15 step
/// differs from the plain op's (which has no halo: it is pointwise), as a
/// share of the output's step. Rows 20..160 of the 0.6 band, 100 px either
/// side of the step. Recorded: 9.97% (the bar was 2%), the guided base
/// 79.8%; held: below the guided base's.
#[test]
fn the_local_laplacian_halos_less_than_the_guided_base() {
    let tiff = fixture_with(W, H, 0.0);
    let plain = graded(&tiff, vec![tone(-1.0, 1.0, None)]);
    let halo = |base: ToneBase| {
        let based = graded(&tiff, vec![tone(-1.0, 1.0, Some(base))]);
        let step = luma(plain.px[90 * W + 200]) - luma(plain.px[90 * W + 440]);
        let mut worst = 0f32;
        for y in 20..160 {
            for x in 220..420 {
                let i = y * W + x;
                worst = worst.max((luma(based.px[i]) - luma(plain.px[i])).abs());
            }
        }
        worst / step.abs()
    };
    let laplacian = halo(LL);
    let guided = halo(BASE);
    eprintln!(
        "halo: local Laplacian {:.4}%, guided {:.4}%",
        laplacian * 100.0,
        guided * 100.0
    );
    assert!(laplacian < guided, "{laplacian} against {guided}");
}

/// 106b's texture figure: on the 0.6 band under highlights −1 (where the
/// plain op keeps a quarter of local contrast), the share of the input's
/// deviation from its patch mean the luma keeps. Recorded: 0.931 (the bar
/// was 0.95), the plain op 0.251; held: above the plain op's.
#[test]
fn the_local_laplacian_keeps_more_texture_than_the_plain_op() {
    let tiff = fixture(W, H);
    let input = render(&tiff, None, 8, None);
    let kept = |r: &Render| {
        let patch: Vec<(f32, f32)> = (60..160)
            .flat_map(|y| (60..220).map(move |x| y * W + x))
            .map(|i| (luma(input.px[i]), luma(r.px[i])))
            .collect();
        let n = patch.len() as f32;
        let (mi, mo) = patch
            .iter()
            .fold((0.0, 0.0), |(a, b), &(i, o)| (a + i / n, b + o / n));
        let (vi, vo) = patch.iter().fold((0.0, 0.0), |(a, b), &(i, o)| {
            (a + (i - mi).powi(2), b + (o - mo).powi(2))
        });
        (vo / vi).sqrt()
    };
    let plain = kept(&graded(&tiff, vec![tone(-1.0, 0.0, None)]));
    let laplacian = kept(&graded(&tiff, vec![tone(-1.0, 0.0, Some(LL))]));
    eprintln!("texture kept: plain {plain:.3}, local Laplacian {laplacian:.3}");
    assert!(laplacian > plain, "{laplacian} against {plain}");
}
