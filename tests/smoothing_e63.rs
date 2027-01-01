//! E63 and E53 (0.21.0): a smoothed op where its output nears 0, and the
//! smoothing's blotches E53 found, as engine regression tests.
//!
//! E63: a smoothed `Tone` with Shadows or Blacks moved multiplied patches of
//! dark and mid-tone pixels up to white — the gain `log2(Y_out / Y_in)` of a
//! pixel Tone had taken to 0 was about −17 stops beside neighbours at −1,
//! and the fast guided filter (not a convex mean) extrapolated its fit to
//! large positive gains around it. Fixed in `smoothing.rs` (option A): a
//! pixel near zero takes its change whole as remainder, and the filtered
//! gain is held inside the range of the gain over the filter's footprint.
//!
//! E53: Pass 126 (0.19.2) answered its negatives; the cross-layer case and
//! the near-black specks rode on E63's mechanism. The fixtures here are
//! synthetic and committed; Playroom's photos are read only by the ignored
//! by-hand test at the end, from `PIXL_E53_RAWS` (never committed).
//!
//! The measure is Playroom's (`scripts-E63/e63-measure.mts`), on the
//! output's samples (1.0 = SDR white):
//! - **white**: dark or mid in the reference (luma under 0.5 SDR, 0.2 linear
//!   HDR), at or over white on all three channels in the edit;
//! - **blue**: blue alone where the reference was not blue;
//! - **garish**: saturated magenta or green (E53's measure);
//! - **peak**: the highest sample.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use std::path::{Path, PathBuf};

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

// ── Fixtures ────────────────────────────────────────────────────────────────

/// A uniform number in `[0, 1)` from an index (splitmix64).
fn hash(i: u64) -> f32 {
    let mut z = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

/// Index-seeded noise, about N(0, 1).
fn gauss(i: u64) -> f32 {
    (0..4u64).map(|j| hash(i * 4 + j) - 0.5).sum::<f32>() * 3f32.sqrt()
}

/// An F32 TIFF of `w × h` with `f(x, y, k)`, tagged by assigning `to`.
fn float_tiff(w: u32, h: u32, to: ColourSpaceRef, f: impl Fn(u32, u32, usize) -> f32) -> Vec<u8> {
    let data: Vec<f32> = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| (0..3).map(move |k| (x, y, k))))
        .map(|(x, y, k)| f(x, y, k))
        .collect();
    let mut bare = std::io::Cursor::new(Vec::new());
    tiff::encoder::TiffEncoder::new(&mut bare)
        .unwrap()
        .write_image::<tiff::encoder::colortype::RGB32Float>(w, h, &data)
        .unwrap();
    let report = convert(ConvertRequest {
        colour: ColourPolicy::Assign { to },
        encode: Encode::Tiff {
            compression: TiffCompression::None,
        },
        pixel: PixelSpec::keep(),
        ..request(Source::Bytes(bare.into_inner()), InputFormat::Tiff, None, 4)
    })
    .unwrap();
    written_bytes(&report)
}

/// E63's synthetic: a dark, noisy ramp in encoded Display P3 — `0.005 …
/// 0.5` along x on a log scale, each channel scaled by `1 ± 0.5` and a warm
/// cast, nothing below 0 — the picture where Tone's Shadows and Blacks take
/// a band of dark pixels to 0 from a positive input.
fn dark_ramp(w: u32, h: u32) -> Vec<u8> {
    float_tiff(w, h, ColourSpaceRef::DisplayP3, |x, y, k| {
        let base = 0.005 * 100f32.powf(x as f32 / (w - 1) as f32);
        let u = 2.0 * hash(u64::from((y * w + x) * 3) + k as u64) - 1.0;
        (base * (1.0 + 0.5 * u) * [1.05, 1.0, 0.9][k]).max(0.0)
    })
}

/// E53's synthetic, a Scene proxy in miniature (linear PixlRGB, F32): dark
/// noisy hair whose noise crosses 0, skin, blocks of saturated colour
/// outside Display P3 (negatives in a P3 stage), and a sky far above 1 with
/// a specular spot at 6.
fn e53_frame(w: u32, h: u32) -> Vec<u8> {
    float_tiff(w, h, ColourSpaceRef::LinearPixlRgb, |x, y, k| {
        let i = u64::from((y * w + x) * 3) + k as u64;
        let n = gauss(i);
        let band = x * 4 / w;
        match band {
            0 => [0.004, 0.003, 0.0025][k] + 0.0015 * n,
            1 => [0.35, 0.22, 0.16][k] * (1.0 + 0.05 * n),
            2 => {
                let c = if (y / 32) % 2 == 0 {
                    [0.0, 0.25, 0.3]
                } else {
                    [0.6, 0.15, 0.0]
                };
                c[k] + 0.01 * n
            }
            _ => {
                let (dx, dy) = (x as f32 - 0.875 * w as f32, y as f32 - 0.5 * h as f32);
                if dx * dx + dy * dy < 100.0 {
                    6.0
                } else {
                    [2.5, 2.8, 3.4][k] * (1.0 + 0.03 * n)
                }
            }
        }
    })
}

// ── Rendering ───────────────────────────────────────────────────────────────

fn request(
    source: Source,
    input: InputFormat,
    grade: Option<Grade>,
    threads: u32,
) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Bilinear,
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::U8,
        },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        raw: None,
        upscaler: None,
        grade,
        dither: Dither::None,
        hdr: None,
        threads,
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

/// Playroom's Full HDR: F32 out, a master into a 200 / 1600 nit display,
/// extended linear Display P3 (1.0 = SDR white).
fn master() -> ColourPolicy {
    ColourPolicy::Master {
        headroom: true,
        peak: MasterPeak::Measured,
        ceiling: Some(Ceiling::Display {
            white_nits: 200.0,
            peak_nits: 1600.0,
        }),
        reach: MasterReach::Measured,
        look: RawLook::Colorimetric,
        float: MasterFloat::ExtendedLinearDisplayP3,
        companion: None,
    }
}

/// A render's samples, 1.0 = SDR white: `U8` over 255, or `F32` as is.
fn samples(report: &ConvertGraphReport, hdr: bool) -> Vec<[f32; 3]> {
    let out = written_bytes(report);
    if hdr {
        out.as_chunks::<12>()
            .0
            .iter()
            .map(|b| {
                std::array::from_fn(|k| f32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap()))
            })
            .collect()
    } else {
        out.as_chunks::<3>()
            .0
            .iter()
            .map(|b| std::array::from_fn(|k| f32::from(b[k]) / 255.0))
            .collect()
    }
}

/// `source` graded by `grade`, SDR (8-bit Display P3) or Full HDR.
fn render(
    source: &Source,
    input: InputFormat,
    grade: Option<Grade>,
    hdr: bool,
    threads: u32,
) -> Vec<[f32; 3]> {
    let mut r = request(source.clone(), input, grade, threads);
    if hdr {
        r.pixel.depth = Some(Depth::F32);
        r.encode = Encode::Pixels {
            sample: PixelSample::F32,
        };
        r.colour = master();
    }
    samples(&convert(r).unwrap(), hdr)
}

fn p3() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::DisplayP3,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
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

/// One encoded Display P3 stage of `ops` (Playroom's look stage).
fn p3_grade(ops: Vec<GradeOp>) -> Grade {
    Grade {
        layers: vec![layer(vec![GradeStage { space: p3(), ops }])],
    }
}

const SMOOTH: AdjustmentSmoothing = AdjustmentSmoothing {
    radius: 0.02,
    strength: 1.0,
};

fn tone(shadows: f32, blacks: f32, whites: f32, smoothing: Option<AdjustmentSmoothing>) -> GradeOp {
    GradeOp::Tone(Tone {
        highlights: 0.0,
        shadows,
        whites,
        blacks,
        smoothing,
        base: None,
    })
}

fn vibrance(amount: f32, smoothing: Option<AdjustmentSmoothing>) -> GradeOp {
    GradeOp::Vibrance(Vibrance {
        amount,
        skin_protection: 0.7,
        smoothing,
    })
}

fn dehaze(amount: f32, smoothing: Option<AdjustmentSmoothing>) -> GradeOp {
    GradeOp::Dehaze(Dehaze {
        amount,
        radius: 0.01,
        smoothing,
    })
}

fn saturation(s: f32) -> GradeOp {
    let mut p = Primary::IDENTITY;
    p.saturation = s;
    GradeOp::Primary(p)
}

fn exposure(stops: f32) -> GradeOp {
    let mut p = Primary::IDENTITY;
    p.exposure = stops;
    GradeOp::Primary(p)
}

/// HslBands with orange's hue moved `+5°` (E53's base layer).
fn orange_hue(smoothing: Option<AdjustmentSmoothing>) -> GradeOp {
    let mut orange = BandAdjust::IDENTITY;
    orange.hue = 5.0;
    let id = BandAdjust::IDENTITY;
    GradeOp::HslBands(HslBands {
        red: id,
        orange,
        yellow: id,
        green: id,
        aqua: id,
        blue: id,
        purple: id,
        magenta: id,
        smoothing,
    })
}

/// E53's cross-layer grade: the base layer's `HslBands` (orange
/// +5°) in a P3 stage; over it a layer with Exposure +2.17 (linear) and
/// then `Dehaze` 0.1 and `Tone` (Shadows 0.05, Whites 0.19) in a P3 stage.
/// The report's mask layer covers the subject; here it covers the frame.
fn cross_layer(smoothing: Option<AdjustmentSmoothing>) -> Grade {
    Grade {
        layers: vec![
            layer(vec![GradeStage {
                space: p3(),
                ops: vec![orange_hue(smoothing)],
            }]),
            layer(vec![
                GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![exposure(2.17)],
                },
                GradeStage {
                    space: p3(),
                    ops: vec![dehaze(0.1, smoothing), tone(0.05, 0.0, 0.19, smoothing)],
                },
            ]),
        ],
    }
}

// ── The measure ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Counts {
    white: usize,
    blue: usize,
    garish: usize,
    peak: f32,
}

fn garish(p: [f32; 3]) -> bool {
    let [r, g, b] = p;
    let magenta = r > 0.86 && b > 0.86 && g < 0.24;
    let green = g > 0.86 && r < 0.47 && b < 0.24;
    magenta || green
}

/// Playroom's counts of `px` against `reference` (the same frame).
fn count(reference: &[[f32; 3]], px: &[[f32; 3]], hdr: bool) -> Counts {
    let top = if hdr { 1.0 } else { 0.98 };
    let mut c = Counts::default();
    for (base, p) in reference.iter().zip(px) {
        let [r, g, b] = *p;
        c.peak = c.peak.max(r).max(g).max(b);
        let bl = 0.2126 * base[0] + 0.7152 * base[1] + 0.0722 * base[2];
        if bl < if hdr { 0.2 } else { 0.5 } && r >= top && g >= top && b >= top {
            c.white += 1;
        }
        let was_blue = base[2] > 1.5 * base[0].max(base[1]).max(0.02);
        if !was_blue && b > if hdr { 0.5 } else { 0.75 } && r < 0.25 * b && g < 0.35 * b {
            c.blue += 1;
        }
        c.garish += usize::from(garish(*p));
    }
    c
}

/// Garish pixels in `px` that are not garish in `reference`.
fn new_garish(reference: &[[f32; 3]], px: &[[f32; 3]]) -> usize {
    reference
        .iter()
        .zip(px)
        .filter(|(a, b)| !garish(**a) && garish(**b))
        .count()
}

// ── E63 ─────────────────────────────────────────────────────────────────────

/// E63's minimal grade (one encoded Display P3 stage, `Tone` alone,
/// smoothing radius 0.02 strength 1) on the dark ramp, SDR: Shadows −1 and
/// −0.1, Blacks −1 and Shadows +1 whiten nothing the unsmoothed op leaves
/// dark, and make nothing garish; 1 thread = 8.
#[test]
fn e63_a_smoothed_tone_never_whitens() {
    let (w, h) = (384u32, 256u32);
    let source = Source::Bytes(dark_ramp(w, h));
    for (shadows, blacks) in [(-1.0f32, 0.0f32), (-0.1, 0.0), (0.0, -1.0), (1.0, 0.0)] {
        let own = render(
            &source,
            InputFormat::Tiff,
            Some(p3_grade(vec![tone(shadows, blacks, 0.0, None)])),
            false,
            8,
        );
        let calm = render(
            &source,
            InputFormat::Tiff,
            Some(p3_grade(vec![tone(shadows, blacks, 0.0, Some(SMOOTH))])),
            false,
            8,
        );
        let c = count(&own, &calm, false);
        eprintln!("shadows {shadows} blacks {blacks}: smoothed against unsmoothed {c:?}");
        assert_eq!(c.white, 0, "shadows {shadows} blacks {blacks}: whitened");
        assert_eq!(
            new_garish(&own, &calm),
            0,
            "shadows {shadows} blacks {blacks}: garish"
        );
        if shadows < 0.0 || blacks < 0.0 {
            // The op only darkens: nothing far above the brightest input
            // (before E63, gains of 2^4–2^6 there).
            let plain = render(&source, InputFormat::Tiff, None, false, 8);
            let top = plain.iter().flatten().fold(0f32, |a, v| a.max(*v));
            assert!(
                c.peak <= top + 1.0 / 16.0,
                "peak {} above the input's {top}",
                c.peak
            );
        }
    }
    let grade = || Some(p3_grade(vec![tone(-1.0, 0.0, 0.0, Some(SMOOTH))]));
    let bits = |v: Vec<[f32; 3]>| v.iter().flatten().map(|f| f.to_bits()).collect::<Vec<_>>();
    assert!(
        bits(render(&source, InputFormat::Tiff, grade(), false, 1))
            == bits(render(&source, InputFormat::Tiff, grade(), false, 8)),
        "1 thread = 8"
    );
}

/// Dehaze is left on its 0.20.0 arithmetic by E63's fix (`Site::Kept`: its
/// gain `ℓ` is never filtered, only `Δc`, which `dehaze_hold` holds in each
/// sample's input range), so it gets neither the near-zero rule nor the
/// hold. On the same dark ramp, smoothed at full strength, it whitens
/// nothing and makes nothing garish that the unsmoothed op does not.
#[test]
fn e63_a_smoothed_dehaze_on_the_dark_ramp_stays_clean() {
    let (w, h) = (384u32, 256u32);
    let source = Source::Bytes(dark_ramp(w, h));
    for amount in [1.0f32, -1.0] {
        let own = render(
            &source,
            InputFormat::Tiff,
            Some(p3_grade(vec![dehaze(amount, None)])),
            false,
            8,
        );
        let calm = render(
            &source,
            InputFormat::Tiff,
            Some(p3_grade(vec![dehaze(amount, Some(SMOOTH))])),
            false,
            8,
        );
        let c = count(&own, &calm, false);
        let g = new_garish(&own, &calm);
        eprintln!("dehaze {amount}: smoothed against unsmoothed {c:?}, {g} newly garish");
        assert_eq!(c.white, 0, "dehaze {amount}: whitened");
        assert_eq!(g, 0, "dehaze {amount}: garish");
    }
}

/// E63's Full HDR form (Playroom's: a `Master` into a 200 / 1600 nit
/// display, F32 extended linear Display P3, 1.0 = SDR white), synthetic:
/// Tone's Shadows −1 and Blacks −1 smoothed on the dark ramp, and E53's
/// "Vibrance 0.15, Shadows +0.26" on E53's frame (negatives in the P3 stage,
/// samples up to 6 for headroom). Before E63 the whitened pixels went to the
/// ceiling; now none is whitened against the same grade unsmoothed.
#[test]
fn e63_full_hdr_a_smoothed_tone_never_whitens() {
    let (w, h) = (256u32, 192u32);
    let ramp = Source::Bytes(dark_ramp(w, h));
    let frame = Source::Bytes(e53_frame(w, h));
    type Ops = fn(Option<AdjustmentSmoothing>) -> Vec<GradeOp>;
    let cases: Vec<(&str, &Source, Ops)> = vec![
        ("ramp, Shadows −1", &ramp, |s| {
            vec![tone(-1.0, 0.0, 0.0, s)]
        }),
        ("ramp, Blacks −1", &ramp, |s| {
            vec![tone(0.0, -1.0, 0.0, s)]
        }),
        ("E53 frame, Vibrance 0.15, Shadows +0.26", &frame, |s| {
            vec![vibrance(0.15, s), tone(0.26, 0.0, 0.0, s)]
        }),
    ];
    for (name, source, ops) in cases {
        let own = render(
            source,
            InputFormat::Tiff,
            Some(p3_grade(ops(None))),
            true,
            8,
        );
        let calm = render(
            source,
            InputFormat::Tiff,
            Some(p3_grade(ops(Some(SMOOTH)))),
            true,
            8,
        );
        let c = count(&own, &calm, true);
        eprintln!(
            "Full HDR, {name}: smoothed against unsmoothed {c:?}, {} newly garish",
            new_garish(&own, &calm)
        );
        assert_eq!(c.white, 0, "Full HDR, {name}: whitened");
    }
}

// ── E53 ─────────────────────────────────────────────────────────────────────

/// E53's narrowed minimal repro, one encoded Display P3 stage with
/// `Vibrance` smoothed then `Tone` smoothed, on a frame with negatives in
/// the stage (noisy near-black hair, saturated colour outside P3) and
/// samples far above 1 (a sky at 2.5–3.4, a spot at 6): E53's case (Vibrance
/// 0.15, Shadows +0.26) and E63's (Vibrance 1, Saturation +100, Shadows
/// −0.5), in SDR. Nothing smoothed is garish or whitened where the same ops
/// unsmoothed are not.
#[test]
fn e53_vibrance_then_tone_smoothed_stays_clean() {
    let (w, h) = (384u32, 256u32);
    let source = Source::Bytes(e53_frame(w, h));
    type Ops = fn(Option<AdjustmentSmoothing>) -> Vec<GradeOp>;
    let cases: Vec<(&str, Ops)> = vec![
        ("Vibrance 0.15, Shadows +0.26", |s| {
            vec![vibrance(0.15, s), tone(0.26, 0.0, 0.0, s)]
        }),
        ("Vibrance 1, Saturation +100, Shadows −0.5", |s| {
            vec![vibrance(1.0, s), saturation(2.0), tone(-0.5, 0.0, 0.0, s)]
        }),
    ];
    for (name, ops) in cases {
        let own = render(
            &source,
            InputFormat::Tiff,
            Some(p3_grade(ops(None))),
            false,
            8,
        );
        let calm = render(
            &source,
            InputFormat::Tiff,
            Some(p3_grade(ops(Some(SMOOTH)))),
            false,
            8,
        );
        let c = count(&own, &calm, false);
        let g = new_garish(&own, &calm);
        eprintln!("{name}: smoothed against unsmoothed {c:?}, {g} newly garish");
        assert_eq!(c.white, 0, "{name}: whitened");
        assert_eq!(g, 0, "{name}: garish");
    }
}

/// E53's cross-layer case (its grade, the mask layer over the whole
/// frame) on the same frame, SDR: the base `HslBands` smoothed under a
/// smoothed `Dehaze` and `Tone` after Exposure +2.17 makes nothing garish
/// or whitened that the grade unsmoothed does not, and the base `HslBands`
/// alone leaves no garish speck in the near-black hair.
#[test]
fn e53_the_cross_layer_grade_stays_clean() {
    let (w, h) = (384u32, 256u32);
    let source = Source::Bytes(e53_frame(w, h));
    let own = render(
        &source,
        InputFormat::Tiff,
        Some(cross_layer(None)),
        false,
        8,
    );
    let calm = render(
        &source,
        InputFormat::Tiff,
        Some(cross_layer(Some(SMOOTH))),
        false,
        8,
    );
    let c = count(&own, &calm, false);
    let g = new_garish(&own, &calm);
    eprintln!("cross-layer: smoothed against unsmoothed {c:?}, {g} newly garish");
    assert_eq!(c.white, 0, "whitened");
    assert_eq!(g, 0, "garish");

    let own = render(
        &source,
        InputFormat::Tiff,
        Some(p3_grade(vec![orange_hue(None)])),
        false,
        8,
    );
    let calm = render(
        &source,
        InputFormat::Tiff,
        Some(p3_grade(vec![orange_hue(Some(SMOOTH))])),
        false,
        8,
    );
    let hair = |px: &[[f32; 3]]| -> usize {
        px.iter()
            .enumerate()
            .filter(|(i, p)| (*i as u32 % w) < w / 4 && garish(**p))
            .count()
    };
    assert_eq!(hair(&calm), hair(&own), "specks in the hair");
    assert_eq!(new_garish(&own, &calm), 0, "HslBands alone: garish");
}

// ── By hand: Playroom's photos ──────────────────────────────────────────────

/// The file in `dir` whose name, before its extension, is `stem`.
fn photo(dir: &Path, stem: &str) -> PathBuf {
    std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("PIXL_E53_RAWS {}: {e}", dir.display()))
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case(stem))
        })
        .unwrap_or_else(|| panic!("{stem} is not in {}", dir.display()))
}

/// A proxy of `raw` about Playroom's size (0.4 of a 6000 px Canon: 2400 px)
/// as an F32 TIFF (Scene: linear, its negatives kept) or a 16-bit TIFF
/// (Develop), in memory only.
fn proxy(raw: &Path, scene: bool) -> Vec<u8> {
    let mode = if scene {
        RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Clip,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: SceneDemosaic::Classic,
        }
    } else {
        RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        }
    };
    let report = convert(ConvertRequest {
        raw: Some(mode),
        resize: Resize::Scale { factor: 0.4 },
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(if scene { Depth::F32 } else { Depth::Sixteen }),
            channels: Some(3),
        },
        encode: Encode::Tiff {
            compression: TiffCompression::None,
        },
        colour: ColourPolicy::Preserve,
        ..request(
            Source::Path(raw.display().to_string()),
            InputFormat::Raw,
            None,
            8,
        )
    })
    .unwrap();
    written_bytes(&report)
}

/// The by-hand recipes: a name and the grade, smoothed or not.
type Recipe = (&'static str, fn(Option<AdjustmentSmoothing>) -> Grade);

fn recipes() -> Vec<Recipe> {
    vec![
        ("E63 Tone Shadows −1 (the minimal grade)", |s| {
            p3_grade(vec![tone(-1.0, 0.0, 0.0, s)])
        }),
        ("E63 Tone Shadows −0.1", |s| {
            p3_grade(vec![tone(-0.1, 0.0, 0.0, s)])
        }),
        ("E63 Tone Blacks −1", |s| {
            p3_grade(vec![tone(0.0, -1.0, 0.0, s)])
        }),
        ("E63 Tone Shadows +1", |s| {
            p3_grade(vec![tone(1.0, 0.0, 0.0, s)])
        }),
        ("E63 Shadows −0.5, Vibrance 1, Saturation +100", |s| {
            p3_grade(vec![
                tone(-0.5, 0.0, 0.0, s),
                vibrance(1.0, s),
                saturation(2.0),
            ])
        }),
        ("E53 Dehaze 1, Vibrance 1, Saturation +98 (IMG_3198)", |s| {
            p3_grade(vec![dehaze(1.0, s), vibrance(1.0, s), saturation(1.98)])
        }),
        ("E53 cross-layer, no mask (IMG_2347)", cross_layer),
        ("E53 HslBands orange +5° alone (IMG_2347)", |s| {
            p3_grade(vec![orange_hue(s)])
        }),
        (
            "E53 Exposure +4, Vibrance 0.15, Shadows +0.26 (IMG_1826)",
            |s| Grade {
                layers: vec![layer(vec![
                    GradeStage {
                        space: GradeSpace::LinearWorking,
                        ops: vec![exposure(4.0)],
                    },
                    GradeStage {
                        space: p3(),
                        ops: vec![vibrance(0.15, s), tone(0.26, 0.0, 0.0, s)],
                    },
                ])],
            },
        ),
    ]
}

/// By hand: Playroom's E53 and E63 recipes on
/// three private RAWs, read from the folder `PIXL_E53_RAWS`
/// (private photos: never committed, nothing written beside them). For
/// each photo, its Scene F32 proxy (SDR, 8-bit Display P3, and Full HDR, a
/// master into a 200 / 1600 nit display) and its Develop 16-bit proxy
/// (SDR), each recipe smoothed and unsmoothed: white / blue / garish / peak
/// against the untouched render, and the pixels newly garish against the
/// unsmoothed recipe. Prints; asserts nothing beyond the renders working.
/// The recipes are the engine's form of Playroom's edits (Playroom's
/// Standard profile and slider mapping are its own); the cross-layer mask
/// covers the frame.
///
/// ```sh
/// PIXL_E53_RAWS=<folder> cargo test --release --test smoothing_e63 \
///   -- --ignored --nocapture e53_e63_on_playrooms_photos
/// ```
#[test]
#[ignore = "by hand: reads Playroom's photos from PIXL_E53_RAWS"]
fn e53_e63_on_playrooms_photos() {
    let dir = PathBuf::from(
        std::env::var_os("PIXL_E53_RAWS")
            .expect("PIXL_E53_RAWS: the folder holding IMG_3198, IMG_2347 and IMG_1826"),
    );
    let f = |c: Counts| format!("{} / {} / {} / {:.2}", c.white, c.blue, c.garish, c.peak);
    for stem in ["IMG_3198", "IMG_2347", "IMG_1826"] {
        let raw = photo(&dir, stem);
        for scene in [true, false] {
            let kind = if scene { "Scene F32" } else { "Develop 16-bit" };
            let source = Source::Bytes(proxy(&raw, scene));
            let modes: &[bool] = if scene { &[false, true] } else { &[false] };
            for &hdr in modes {
                let mode = if hdr { "Full HDR" } else { "SDR" };
                let plain = render(&source, InputFormat::Tiff, None, hdr, 8);
                println!(
                    "\n{stem}, {kind} proxy, {mode}: white / blue / garish / peak (smoothed | unsmoothed), newly garish"
                );
                for (name, grade) in recipes() {
                    let calm = render(
                        &source,
                        InputFormat::Tiff,
                        Some(grade(Some(SMOOTH))),
                        hdr,
                        8,
                    );
                    let own = render(&source, InputFormat::Tiff, Some(grade(None)), hdr, 8);
                    println!(
                        "| {name} | {} | {} | {} |",
                        f(count(&plain, &calm, hdr)),
                        f(count(&plain, &own, hdr)),
                        new_garish(&own, &calm),
                    );
                }
            }
        }
    }
}
