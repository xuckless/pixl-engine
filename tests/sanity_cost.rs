//! Pass 98, run S1 (by hand, ignored): what the checks between stages cost
//! at 24 MP. The bar, set before data (2026-10-07): the checks' total ≤ 3%
//! of the convert's wall time on each of
//! - M1: a 24 MP CR2, Develop → a six-op grade → JPEG;
//! - M2: the same CR2, Scene → `Master` → the same grade → F16 pixels;
//! - M3: a 24 MP JPEG (`tests/images/jpeg_test.jpeg`) → the same grade →
//!   JPEG, the cheapest of the three, so the hardest for the ratio;
//!
//! at 8 threads, the median of 3.
//!
//! S1 (2026-10-07, 237c1d6, with a calibrate switch since removed) measured
//! both ways: per stage 0.41 / 0.94 / 0.52%, per op 1.54 / 1.89 / 1.78%.
//! Per op fits, so per op shipped; this test now measures what ships.

use pixl_engine::*;
use std::path::PathBuf;

fn path(rel: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    assert!(p.exists(), "missing {}", p.display());
    p.to_string_lossy().into_owned()
}

fn request(
    source: &str,
    input: InputFormat,
    raw: Option<RawMode>,
    colour: ColourPolicy,
    encode: Encode,
) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(path(source)),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        // JPEG takes 8 bits; the F16 sink keeps what the master is.
        pixel: match encode {
            Encode::Jpeg { .. } => PixelSpec {
                depth: Some(Depth::Eight),
                channels: None,
            },
            _ => PixelSpec::keep(),
        },
        encode,
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour,
        raw,
        upscaler: None,
        grade: Some(grade()),
        dither: Dither::None,
        hdr: None,
        threads: 8,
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

/// Six ops a Playroom edit uses: Tone, Curves, HSL, Vibrance, Denoise and
/// Sharpen, in the working space.
fn grade() -> Grade {
    let band = |l: f32| BandAdjust {
        hue: 0.0,
        saturation: 0.1,
        luminance: l,
    };
    Grade {
        layers: vec![GradeLayer {
            name: "base".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![
                    GradeOp::Tone(Tone {
                        highlights: -0.3,
                        shadows: 0.2,
                        whites: 0.0,
                        blacks: 0.0,
                        smoothing: None,
                        base: None,
                    }),
                    GradeOp::Curves(Curves {
                        master: Some(Curve {
                            points: vec![
                                CurvePoint { x: 0.0, y: 0.0 },
                                CurvePoint { x: 0.5, y: 0.55 },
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
                    }),
                    GradeOp::HslBands(HslBands {
                        red: band(0.0),
                        orange: band(0.1),
                        yellow: band(0.0),
                        green: band(0.0),
                        aqua: band(0.0),
                        blue: band(-0.3),
                        purple: band(0.0),
                        magenta: band(0.0),
                        smoothing: None,
                    }),
                    GradeOp::Vibrance(Vibrance {
                        amount: 0.3,
                        skin_protection: 0.5,
                        smoothing: None,
                    }),
                    GradeOp::Denoise(Denoise {
                        luminance: 0.6,
                        luminance_detail: 0.5,
                        colour: 0.6,
                        colour_detail: 0.5,
                        reach: 0.03,
                    }),
                    GradeOp::Sharpen(Sharpen {
                        amount: 0.8,
                        radius: 1.0,
                        detail: 0.25,
                        masking: 0.5,
                    }),
                ],
            }],
        }],
    }
}

fn jpeg() -> Encode {
    Encode::Jpeg {
        quality: 90,
        subsampling: Subsampling::Yuv420,
        optimize: false,
        gain_map: None,
    }
}

const DEVELOP: RawMode = RawMode::Develop {
    scaling: true,
    demosaic: true,
    white_balance: true,
    calibrate: true,
    srgb_gamma: false,
    crop: DngCrop::Best,
    resolution: RawResolution::Full,
    colour: CameraColour::Container,
    dng_opcodes: DngOpcodes::APPLY,
};

type Case = (&'static str, Box<dyn Fn() -> ConvertRequest>);

#[test]
#[ignore]
fn s1_what_the_checks_cost() {
    let sofa = ".claude/samples/2026-10-06-red-sofa/IMG_2344.CR2";
    let cases: Vec<Case> = vec![
        (
            "M1 Develop → grade → JPEG",
            Box::new(move || {
                request(
                    sofa,
                    InputFormat::Raw,
                    Some(DEVELOP),
                    ColourPolicy::Preserve,
                    jpeg(),
                )
            }),
        ),
        (
            "M2 Scene → Master → grade → F16",
            Box::new(move || {
                request(
                    sofa,
                    InputFormat::Raw,
                    Some(RawMode::Scene {
                        white_balance: RawWhiteBalance::AsShot,
                        highlights: Highlights::InpaintOpposed,
                        crop: DngCrop::Best,
                        denoise: None,
                        resolution: RawResolution::Full,
                        colour: CameraColour::Container,
                        dng_opcodes: DngOpcodes::APPLY,
                        mosaic_denoise: None,
                        demosaic: pixl_engine::SceneDemosaic::Classic,
                    }),
                    ColourPolicy::Master {
                        headroom: false,
                        peak: MasterPeak::Measured,
                        ceiling: None,
                        reach: MasterReach::Measured,
                        look: RawLook::Colorimetric,
                        float: MasterFloat::LinearPixlRgb,
                        companion: None,
                    },
                    Encode::Pixels {
                        sample: PixelSample::F16,
                    },
                )
            }),
        ),
        (
            "M3 JPEG → grade → JPEG",
            Box::new(|| {
                request(
                    "tests/images/jpeg_test.jpeg",
                    InputFormat::Jpeg,
                    None,
                    ColourPolicy::Preserve,
                    jpeg(),
                )
            }),
        ),
    ];
    for (name, make) in cases {
        {
            let mut runs = Vec::new();
            for _ in 0..3 {
                let t = std::time::Instant::now();
                let report = convert(make()).unwrap_or_else(|e| panic!("{name}: {e}"));
                let wall_us = t.elapsed().as_micros() as u64;
                let checks_us: u64 = report.render.checks.iter().map(|c| c.check_us).sum();
                runs.push((wall_us, checks_us, report.render.checks));
            }
            runs.sort_by_key(|r| r.0);
            let (wall, checks, list) = &runs[1];
            let pct = 100.0 * *checks as f64 / *wall as f64;
            println!(
                "S1 {name} per op: wall {:.0} ms; {} checks {:.1} ms = {pct:.2}% ({})",
                *wall as f64 / 1e3,
                list.len(),
                *checks as f64 / 1e3,
                if pct <= 3.0 { "ok" } else { "OVER" },
            );
            for c in list {
                println!(
                    "S1   {:<16} {:<36} {:>10} samples {:>7} µs",
                    c.stage,
                    c.op.as_deref().unwrap_or(""),
                    c.samples,
                    c.check_us
                );
            }
        }
    }
}
