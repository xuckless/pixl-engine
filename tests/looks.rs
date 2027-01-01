//! The looks Playroom's catalog waits on (0.21.0, E41–E44), end to end
//! through `convert`: halation and bloom in a linear and an encoded stage,
//! the film grain's tone response and colour grain, subtractive density, and
//! the hue swap the engine already had. Every identity writes the bytes the
//! same stage writes without the op; every refusal names its field; the
//! thread count changes nothing. A region of the spatial looks is the full
//! render cut in `tests/region_reach.rs`; the maths is held in the units of
//! `glow.rs`, `effects.rs` and `perceptual.rs`.
//!
//! The source is drawn here: a dark ramp, a bright window, a saturated red
//! patch, a blue one and a grey one, written as an untagged 8-bit PNG (so sRGB) into the
//! scratch directory.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use std::sync::OnceLock;

const W: u32 = 320;
const H: u32 = 240;

/// Where the patches are, in pixels: `(x0, y0, x1, y1)`.
const WINDOW: (u32, u32, u32, u32) = (40, 40, 100, 100);
const RED: (u32, u32, u32, u32) = (180, 40, 260, 120);
const GREY: (u32, u32, u32, u32) = (180, 150, 260, 220);
const BLUE: (u32, u32, u32, u32) = (40, 150, 100, 220);

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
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

/// A PNG tagged sRGB with cICP, the way the engine writes one.
fn encode_png(img: &Image) -> Vec<u8> {
    let color_type = match img.channels {
        1 => png::ColorType::Grayscale,
        3 => png::ColorType::Rgb,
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

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn inside(r: (u32, u32, u32, u32), x: u32, y: u32) -> bool {
    x >= r.0 && x < r.2 && y >= r.1 && y < r.3
}

fn source() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let mut data = Vec::with_capacity((W * H * 3) as usize);
        for y in 0..H {
            for x in 0..W {
                let px: [u8; 3] = if inside(WINDOW, x, y) {
                    [255, 252, 245]
                } else if inside(RED, x, y) {
                    [205, 38, 30]
                } else if inside(GREY, x, y) {
                    [128, 128, 128]
                } else if inside(BLUE, x, y) {
                    [30, 50, 200]
                } else {
                    let v = (20 + x * 60 / W + (y % 7)) as u8;
                    [v, v.saturating_add(4), v.saturating_add(9)]
                };
                data.extend_from_slice(&px);
            }
        }
        let img = Image {
            width: W,
            height: H,
            channels: 3,
            depth: Depth::Eight,
            data,
            meta: Meta::default(),
        };
        let png = Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        };
        let bytes = {
            let _ = png;
            encode_png(&img)
        };
        let path = scratch("looks_source.png");
        std::fs::write(&path, bytes).expect("write the source");
        path
    })
}

fn grey_source() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let mut data = Vec::with_capacity((W * H) as usize);
        for y in 0..H {
            for x in 0..W {
                let v = (20 + x * 60 / W + (y % 7)) as u8;
                data.push(v);
            }
        }
        let img = Image {
            width: W,
            height: H,
            channels: 1,
            depth: Depth::Eight,
            data,
            meta: Meta::default(),
        };
        let path = scratch("looks_grey_source.png");
        std::fs::write(&path, encode_png(&img)).expect("write grey source");
        path
    })
}

fn request(grade: Option<Grade>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source().to_string()),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::U16,
        },
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade,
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

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn spaces() -> [(GradeSpace, &'static str); 2] {
    [(GradeSpace::LinearWorking, "linear"), (srgb(), "encoded")]
}

fn graded(space: GradeSpace, ops: Vec<GradeOp>) -> Option<Grade> {
    Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage { space, ops }],
        }],
    })
}

/// The output as `[u16; 3]` pixels, and the graph's render report.
fn render(req: ConvertRequest) -> (Vec<[u16; 3]>, ConvertGraphReport) {
    let report = convert(req).unwrap_or_else(|e| panic!("{e:?}"));
    let bytes = written_bytes(&report);
    let px = bytes
        .as_chunks::<6>()
        .0
        .iter()
        .map(|c| {
            [
                u16::from_ne_bytes([c[0], c[1]]),
                u16::from_ne_bytes([c[2], c[3]]),
                u16::from_ne_bytes([c[4], c[5]]),
            ]
        })
        .collect();
    (px, report)
}

fn at(px: &[[u16; 3]], x: u32, y: u32) -> [f64; 3] {
    px[(y * W + x) as usize].map(f64::from)
}

fn field_of(err: PixlError) -> String {
    match err {
        PixlError::InvalidRequest { field, .. } => field,
        PixlError::Unsupported { detail, .. } => detail,
        other => panic!("expected a refusal by field, got {other:?}"),
    }
}

fn halation(amount: f32) -> GradeOp {
    GradeOp::Halation(Halation {
        amount,
        threshold: 0.8,
        softness: 0.1,
        radius: 0.02,
        colour: Rgb {
            r: 1.0,
            g: 0.3,
            b: 0.05,
        },
        space: ColourSpaceRef::Srgb,
    })
}

fn bloom(amount: f32, source: BloomSource) -> GradeOp {
    GradeOp::Bloom(Bloom {
        amount,
        radius: 0.03,
        source,
        colour: Rgb {
            r: 1.0,
            g: 0.92,
            b: 0.8,
        },
        space: ColourSpaceRef::Srgb,
    })
}

fn highlights() -> BloomSource {
    BloomSource::Highlights {
        threshold: 0.7,
        softness: 0.2,
    }
}

fn grain(amount: f32, chroma: f32, response: GrainResponse) -> GradeOp {
    GradeOp::Grain(Grain {
        amount,
        size: 0.01,
        roughness: 0.3,
        seed: 21,
        response,
        chroma: ChromaGrain {
            amount: chroma,
            size: 2.0,
        },
    })
}

fn density(amount: f32) -> GradeOp {
    GradeOp::Density(Density {
        amount,
        bands: DensityBands::ALL,
    })
}

const STAGE_OP: &str = "grade.layers[0].stages[0].ops[0]";

// ── Tests ────────────────────────────────────────────────────────────────────

/// E41/E42: "linear or encoded": both stages run them, the
/// glow lands around the bright window (redder than it is green for
/// halation), and a pixel far from any highlight is left alone by the
/// highlights-only ops.
#[test]
fn halation_and_bloom_glow_around_the_highlights_in_either_kind_of_stage() {
    for (space, what) in spaces() {
        let (base, _) = render(request(graded(
            space.clone(),
            vec![GradeOp::Primary(Primary::IDENTITY)],
        )));
        // Just outside the window, and far from it in the dark ramp.
        let (near, far) = ((105, 70), (20, 220));

        let (halo, report) = render(request(graded(space.clone(), vec![halation(0.8)])));
        assert!(
            report.render.nodes.iter().any(|n| n.kind == "GradeOps"),
            "{what}"
        );
        let gain =
            |px: &[[u16; 3]], k: usize| at(px, near.0, near.1)[k] - at(&base, near.0, near.1)[k];
        assert!(
            gain(&halo, 0) > 0.0
                && gain(&halo, 0) > gain(&halo, 1)
                && gain(&halo, 1) >= gain(&halo, 2),
            "{what}: the halo beside the window is red-orange: {:?}",
            [gain(&halo, 0), gain(&halo, 1), gain(&halo, 2)]
        );
        assert_eq!(
            at(&halo, far.0, far.1),
            at(&base, far.0, far.1),
            "{what}: nothing glows far from a highlight"
        );

        let (glow, report) = render(request(graded(
            space.clone(),
            vec![bloom(0.6, highlights())],
        )));
        assert!(
            report.render.nodes.iter().any(|n| n.kind == "GradeOps"),
            "{what}"
        );
        assert!(
            at(&glow, near.0, near.1)[1] > at(&base, near.0, near.1)[1],
            "{what}"
        );
        assert_eq!(at(&glow, far.0, far.1), at(&base, far.0, far.1), "{what}");

        // A diffusion over everything lifts the dark beside the window and
        // softens the window's edge.
        let (mist, _) = render(request(graded(
            space.clone(),
            vec![bloom(0.6, BloomSource::All)],
        )));
        assert!(
            at(&mist, near.0, near.1)[1] > at(&base, near.0, near.1)[1],
            "{what}"
        );
        assert!(
            at(&mist, WINDOW.0, 70)[1] < at(&base, WINDOW.0, 70)[1],
            "{what}"
        );
    }
}

/// Item 15: every look at its identity writes the bytes its stage writes
/// with nothing in it, in a linear and an encoded stage.
#[test]
fn every_look_at_its_identity_writes_the_stages_own_bytes() {
    for (space, what) in spaces() {
        let (base, _) = render(request(graded(
            space.clone(),
            vec![GradeOp::Primary(Primary::IDENTITY)],
        )));
        for (name, op) in [
            ("halation", halation(0.0)),
            ("bloom all", bloom(0.0, BloomSource::All)),
            ("bloom highlights", bloom(0.0, highlights())),
            ("grain", grain(0.0, 0.0, GrainResponse::Midtones)),
            (
                "density",
                GradeOp::Density(Density {
                    amount: 0.7,
                    bands: DensityBands {
                        red: 0.0,
                        orange: 0.0,
                        yellow: 0.0,
                        green: 0.0,
                        aqua: 0.0,
                        blue: 0.0,
                        purple: 0.0,
                        magenta: 0.0,
                    },
                }),
            ),
            ("density at 0", density(0.0)),
        ] {
            let (got, _) = render(request(graded(space.clone(), vec![op])));
            assert!(got == base, "{what} {name}: the identity moved a sample");
        }
    }
}

/// E44: a saturated red darkens, the grey patch keeps its bytes, and a
/// negative amount lightens the red instead.
#[test]
fn density_darkens_the_saturated_red_and_leaves_the_grey() {
    for (space, what) in spaces() {
        let (base, _) = render(request(graded(
            space.clone(),
            vec![GradeOp::Primary(Primary::IDENTITY)],
        )));
        let (dense, report) = render(request(graded(space.clone(), vec![density(1.0)])));
        assert!(
            report.render.nodes.iter().any(|n| n.kind == "GradeOps"),
            "{what}"
        );
        let (light, _) = render(request(graded(space.clone(), vec![density(-1.0)])));
        let (rx, ry) = (220, 80);
        assert!(
            at(&dense, rx, ry)[0] < at(&base, rx, ry)[0] - 500.0,
            "{what}"
        );
        assert!(
            at(&light, rx, ry)[0] > at(&base, rx, ry)[0] + 500.0,
            "{what}"
        );
        for y in GREY.1..GREY.3 {
            for x in GREY.0..GREY.2 {
                assert_eq!(at(&dense, x, y), at(&base, x, y), "{what}: grey at {x},{y}");
            }
        }
    }
}

/// E43: the colour grain puts colour into the grey patch (the luminance
/// grain alone keeps it near neutral), and a stated response that is flat
/// grains the dark ramp the midtone response nearly spares.
#[test]
fn the_film_grain_has_colour_and_a_stated_response() {
    let space = srgb();
    let spread = |px: &[[u16; 3]], r: (u32, u32, u32, u32)| {
        let mut chroma = 0.0;
        let mut n = 0.0;
        for y in r.1..r.3 {
            for x in r.0..r.2 {
                let p = at(px, x, y);
                chroma += (p[0] - p[1]).abs() + (p[2] - p[1]).abs();
                n += 1.0;
            }
        }
        chroma / n
    };
    let (mono, _) = render(request(graded(
        space.clone(),
        vec![grain(0.8, 0.0, GrainResponse::Midtones)],
    )));
    let (colour, report) = render(request(graded(
        space.clone(),
        vec![grain(0.8, 0.8, GrainResponse::Midtones)],
    )));
    assert!(report.render.nodes.iter().any(|n| n.kind == "GradeOps"));
    assert!(
        spread(&colour, GREY) > 4.0 * spread(&mono, GREY) + 100.0,
        "{} vs {}",
        spread(&colour, GREY),
        spread(&mono, GREY)
    );

    // The dark ramp's corner: l ≈ 0.08, where 4l(1 − l) ≈ 0.3.
    let dark = (0, 140, 30, 240);
    let flat = GrainResponse::Curve(Curve {
        points: vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
    });
    let (base, _) = render(request(graded(
        space.clone(),
        vec![GradeOp::Primary(Primary::IDENTITY)],
    )));
    let moved = |px: &[[u16; 3]]| {
        let mut sum = 0.0;
        for y in dark.1..dark.3 {
            for x in dark.0..dark.2 {
                sum += (at(px, x, y)[1] - at(&base, x, y)[1]).abs();
            }
        }
        sum
    };
    // Light enough that nothing in the dark clips at 0.
    let (faded, _) = render(request(graded(
        space.clone(),
        vec![grain(0.3, 0.0, GrainResponse::Midtones)],
    )));
    let (even, _) = render(request(graded(space.clone(), vec![grain(0.3, 0.0, flat)])));
    assert!(
        moved(&even) > 2.0 * moved(&faded),
        "{} vs {}",
        moved(&even),
        moved(&faded)
    );
}

/// E43, E44: on one channel a colour grain and a density are refused by
/// field; the luminance grain runs.
#[test]
fn one_channel_refuses_the_colour_looks_by_field() {
    let grey = |ops: Vec<GradeOp>| {
        let mut req = request(graded(GradeSpace::LinearWorking, ops));
        req.source = Source::Path(grey_source().to_string());
        req.pixel.channels = None;
        req.colour = ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        };
        req
    };
    let err = convert(grey(vec![grain(0.5, 0.4, GrainResponse::Midtones)])).unwrap_err();
    let field = field_of(err);
    assert!(
        field.ends_with(&format!("{STAGE_OP}.chroma.amount"))
            || field.contains(".ops[0].chroma.amount"),
        "{field}"
    );
    let err = convert(grey(vec![density(0.5)])).unwrap_err();
    let field = field_of(err);
    assert!(
        field.ends_with(".ops[0]") && field.contains("nodes["),
        "{field}"
    );
    assert!(convert(grey(vec![grain(0.5, 0.0, GrainResponse::Midtones)])).is_ok());
}

/// Item 20: the thread count changes no sample of any look.
#[test]
fn the_looks_are_bit_identical_at_any_thread_count() {
    let ops = vec![
        halation(0.7),
        bloom(0.4, highlights()),
        bloom(0.3, BloomSource::All),
        grain(0.6, 0.5, GrainResponse::Midtones),
        density(0.8),
    ];
    for (space, what) in spaces() {
        let at_threads = |threads: u32| {
            render(ConvertRequest {
                threads,
                ..request(graded(space.clone(), ops.clone()))
            })
            .0
        };
        let one = at_threads(1);
        for threads in [3, 8] {
            assert!(at_threads(threads) == one, "{what}: threads {threads}");
        }
    }
}

/// E44's second half needs no new op: a band's hue moves ±180°, and
/// `hue_vs_hue` takes any offset, so a false-colour swap well past
/// Playroom's ±30° is already the engine's.
#[test]
fn a_hue_swap_beyond_thirty_degrees_is_already_there() {
    let space = srgb();
    let (base, _) = render(request(graded(
        space.clone(),
        vec![GradeOp::Primary(Primary::IDENTITY)],
    )));
    let (rx, ry) = (220, 80);
    assert!(at(&base, rx, ry)[0] > at(&base, rx, ry)[1]);
    // Red to green by its band.
    let swap = HslBands {
        red: BandAdjust {
            hue: 120.0,
            saturation: 0.0,
            luminance: 0.0,
        },
        orange: BandAdjust::IDENTITY,
        yellow: BandAdjust::IDENTITY,
        green: BandAdjust::IDENTITY,
        aqua: BandAdjust::IDENTITY,
        blue: BandAdjust::IDENTITY,
        purple: BandAdjust::IDENTITY,
        magenta: BandAdjust::IDENTITY,
        smoothing: None,
    };
    let (banded, _) = render(request(graded(
        space.clone(),
        vec![GradeOp::HslBands(swap)],
    )));
    assert!(
        at(&banded, rx, ry)[1] > at(&banded, rx, ry)[0],
        "{:?}",
        at(&banded, rx, ry)
    );
    // Every hue turned 150° by a flat hue-vs-hue curve.
    let turned = Curves {
        master: None,
        red: None,
        green: None,
        blue: None,
        luma_vs_saturation: None,
        hue_vs_saturation: None,
        hue_vs_hue: Some(Curve {
            points: vec![
                CurvePoint { x: 0.0, y: 150.0 },
                CurvePoint { x: 1.0, y: 150.0 },
            ],
        }),
        hue_vs_luma: None,
        saturation_vs_saturation: None,
        refine_saturation: None,
    };
    let (curved, _) = render(request(graded(
        space.clone(),
        vec![GradeOp::Curves(turned)],
    )));
    let p = at(&curved, rx, ry);
    assert!(p[1] > p[0] && p[2] > p[0], "{p:?}");

    // A false colour through a band other than red: blue (and aqua, its
    // neighbour toward it) turned 180°, so the blue patch comes out
    // yellow-orange, and the red patch is left as it was (to the HSV
    // round trip's last bits).
    let (bx, by) = (70, 185);
    assert!(at(&base, bx, by)[2] > at(&base, bx, by)[0]);
    let half_turn = BandAdjust {
        hue: 180.0,
        saturation: 0.0,
        luminance: 0.0,
    };
    let to_yellow = HslBands {
        aqua: half_turn,
        blue: half_turn,
        red: BandAdjust::IDENTITY,
        ..swap
    };
    let (yellowed, _) = render(request(graded(
        space.clone(),
        vec![GradeOp::HslBands(to_yellow)],
    )));
    let b = at(&yellowed, bx, by);
    assert!(b[0] > b[2] && b[1] > b[2], "blue turned 180°: {b:?}");
    let (r0, r1) = (at(&base, rx, ry), at(&yellowed, rx, ry));
    assert!(
        (0..3).all(|k| (r1[k] - r0[k]).abs() <= 4.0),
        "the red patch moved: {r0:?} to {r1:?}"
    );

    // The same swap in ICtCp hue: red (and orange, its neighbour toward
    // green) turned 120° by PerceptualHsl comes out green.
    let perceptual = HslBands {
        orange: swap.red,
        ..swap
    };
    let (greened, _) = render(request(graded(
        space,
        vec![GradeOp::PerceptualHsl(perceptual)],
    )));
    let g = at(&greened, rx, ry);
    assert!(g[1] > g[0], "red turned 120° in ICtCp: {g:?}");
}

/// Pass 126 with negatives in the stage: the smoothed ops write the same bytes
/// at 1, 6 and 8 threads, and a region is the full render cut.
#[test]
fn smoothed_ops_over_negatives_are_regional_and_thread_free() {
    let (w, h) = (320u32, 240u32);
    // Every hue along x over ten stops along y, each pixel's smallest
    // channel 0, then noise around it, so about half of those are negative.
    let data: Vec<f32> = (0..w * h * 3)
        .map(|i| {
            let (p, k) = (i / 3, i % 3);
            let (x, y) = (p % w, p / w);
            let th = std::f32::consts::TAU * x as f32 / w as f32;
            let c: [f32; 3] = std::array::from_fn(|j| {
                0.5 + 0.5 * (th - std::f32::consts::TAU * j as f32 / 3.0).cos()
            });
            let (mx, mn) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
            let v = (-10.0 + 10.0 * y as f32 / (h - 1) as f32).exp2();
            let mut n = i.wrapping_mul(0x85EB_CA6B);
            n ^= n >> 15;
            n = n.wrapping_mul(0xC2B2_AE35);
            n ^= n >> 13;
            let noise = -1.0 + 2.0 * (n as f32 / u32::MAX as f32);
            v * (c[k as usize] - mn) / (mx - mn) + 1e-3 * noise
        })
        .collect();
    let mut bare = std::io::Cursor::new(Vec::new());
    tiff::encoder::TiffEncoder::new(&mut bare)
        .unwrap()
        .write_image::<tiff::encoder::colortype::RGB32Float>(w, h, &data)
        .unwrap();
    let from_tiff = |bytes: Vec<u8>| ConvertRequest {
        source: Source::Bytes(bytes),
        input: InputFormat::Tiff,
        resampler: Resampler::Bilinear,
        pixel: PixelSpec::keep(),
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        ..request(None)
    };
    let tagged = written_bytes(
        &convert(ConvertRequest {
            colour: ColourPolicy::Assign {
                to: ColourSpaceRef::Rec2020,
            },
            encode: Encode::Tiff {
                compression: TiffCompression::None,
            },
            ..from_tiff(bare.into_inner())
        })
        .unwrap(),
    );

    let s = Some(AdjustmentSmoothing {
        radius: 0.02,
        strength: 1.0,
    });
    let blue = BandAdjust {
        luminance: -1.0,
        ..BandAdjust::IDENTITY
    };
    let ops = vec![
        GradeOp::Vibrance(Vibrance {
            amount: 0.15,
            skin_protection: 0.7,
            smoothing: s,
        }),
        GradeOp::Tone(Tone {
            highlights: 0.0,
            shadows: 0.26,
            whites: 0.0,
            blacks: 0.0,
            smoothing: s,
            base: None,
        }),
        GradeOp::HslBands(HslBands {
            red: BandAdjust::IDENTITY,
            orange: BandAdjust::IDENTITY,
            yellow: BandAdjust::IDENTITY,
            green: BandAdjust::IDENTITY,
            aqua: BandAdjust::IDENTITY,
            blue,
            purple: BandAdjust::IDENTITY,
            magenta: BandAdjust::IDENTITY,
            smoothing: s,
        }),
    ];
    let space = GradeSpace::Encoded {
        space: ColourSpaceRef::DisplayP3,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    };
    let graded_bytes = |threads: u32, region: Option<Region>| {
        written_bytes(
            &convert(ConvertRequest {
                colour: ColourPolicy::ConvertTo {
                    to: ColourSpaceRef::DisplayP3,
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false,
                    gamut: pixl_engine::ConvertGamut::Clip,
                },
                pixel: PixelSpec {
                    depth: Some(Depth::F32),
                    channels: None,
                },
                encode: Encode::Pixels {
                    sample: PixelSample::F32,
                },
                grade: graded(space.clone(), ops.clone()),
                threads,
                region,
                ..from_tiff(tagged.clone())
            })
            .unwrap(),
        )
    };
    let full = graded_bytes(8, None);
    let negatives = full
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) < 0.0)
        .count();
    assert!(negatives > 1000, "{negatives} negative samples out");
    assert!(graded_bytes(1, None) == full, "1 thread = 8");
    assert!(graded_bytes(6, None) == full, "6 threads = 8");
    let (x, y, rw, rh) = (100usize, 60usize, 128usize, 96usize);
    let cut = graded_bytes(
        6,
        Some(Region {
            x: x as u32,
            y: y as u32,
            width: rw as u32,
            height: rh as u32,
            margin: 0,
        }),
    );
    let pixel = 3 * 4;
    assert_eq!(cut.len(), rw * rh * pixel);
    for r in 0..rh {
        let at = ((y + r) * w as usize + x) * pixel;
        assert!(
            cut[r * rw * pixel..(r + 1) * rw * pixel] == full[at..at + rw * pixel],
            "row {r}"
        );
    }
}
