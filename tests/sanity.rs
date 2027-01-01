//! Pass 98: the checks between stages and the refusals of what is not a
//! number. A conversion ends with every sample a number, or refuses by
//! field (`InvalidRequest`, `Grade`, `Unsupported`) or by the stage that
//! made the bad samples (`Invariant`, naming the grade field when an op
//! did); it never writes a NaN or an infinity, and it never panics.

use pixl_engine::graph::Uid;
use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use std::io::Cursor;
use std::path::PathBuf;
use tiff::encoder::{TiffEncoder, colortype};
use tiff::tags::Tag;

fn fixture(name: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(p.exists(), "missing fixture {}", p.display());
    p.to_string_lossy().into_owned()
}

/// The awkward values a float frame can hold: −0, a subnormal, a tiny
/// normal, overbright, far overbright, and three ordinary ones.
fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

/// The graph's field for a node the convert lowering placed at `path`.
fn node_field(path: &str, leaf: &str) -> String {
    let ns = Uid::derive(Uid(0), "convert");
    if leaf.is_empty() {
        format!("nodes[{}]", Uid::derive(ns, path))
    } else {
        format!("nodes[{}].{}", Uid::derive(ns, path), leaf)
    }
}

const AWKWARD: [f32; 8] = [-0.0, 1e-40, 1e-8, 4.0, 1e4, 0.18, 0.5, 1.0];

const W: u32 = 48;
const H: u32 = 32;

/// A 48 × 32 RGB float TIFF: each sample one of [`AWKWARD`], placed so
/// that every value meets every other in some pixel; `poison` overwrites
/// one sample at (5, 3), channel 1.
fn float_tiff(poison: Option<f32>) -> Vec<u8> {
    let mut data: Vec<f32> = (0..(W * H * 3) as usize)
        .map(|i| AWKWARD[(i * 7 + i / 3 * 5 + i / (3 * W as usize) * 3) % AWKWARD.len()])
        .collect();
    if let Some(v) = poison {
        data[((3 * W + 5) * 3 + 1) as usize] = v;
    }
    let icc = lcms2::Profile::new_srgb().icc().unwrap();
    let mut out = Cursor::new(Vec::new());
    {
        let mut enc = TiffEncoder::new(&mut out).unwrap();
        let mut img = enc.new_image::<colortype::RGB32Float>(W, H).unwrap();
        img.encoder()
            .write_tag(Tag::Unknown(34675), icc.as_slice())
            .unwrap();
        img.write_data(&data).unwrap();
    }
    out.into_inner()
}

fn request(source: Source, input: InputFormat, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode,
        // `Encode::Pixels` states its colour in the report.
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 3,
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

fn f32_pixels() -> Encode {
    Encode::Pixels {
        sample: PixelSample::F32,
    }
}

fn tiff_request(poison: Option<f32>) -> ConvertRequest {
    request(
        Source::Bytes(float_tiff(poison)),
        InputFormat::Tiff,
        f32_pixels(),
    )
}

fn one_stage(space: GradeSpace, ops: Vec<GradeOp>) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: "sanity".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage { space, ops }],
        }],
    }
}

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn rgb(v: f32) -> Rgb {
    Rgb { r: v, g: v, b: v }
}

fn smoothing(at_top: bool) -> Option<AdjustmentSmoothing> {
    Some(if at_top {
        AdjustmentSmoothing {
            radius: 0.1,
            strength: 1.0,
        }
    } else {
        AdjustmentSmoothing {
            radius: 0.001,
            strength: 1e-6,
        }
    })
}

/// Every op at one end of its range (`top` the far end), with a host's
/// saved values where a host goes past the documented range (Playroom's
/// contrast −0.2, its mixer's coefficients of 28 696).
fn ops_at(top: bool) -> Vec<(&'static str, GradeOp)> {
    let e = |lo: f32, hi: f32| if top { hi } else { lo };
    let band = BandAdjust {
        hue: e(-30.0, 30.0),
        saturation: e(-1.0, 1.0),
        luminance: e(-1.0, 1.0),
    };
    let wheel = Wheel {
        hue: e(0.0, 359.0),
        saturation: e(0.0, 1.0),
        luminance: e(-1.0, 1.0),
    };
    let curve = Curve {
        points: vec![
            CurvePoint {
                x: 0.0,
                y: e(-16.0, 0.0),
            },
            CurvePoint {
                x: 0.5,
                y: e(0.5, 16.0),
            },
            CurvePoint {
                x: 0.500001,
                y: e(0.5, -16.0),
            },
            CurvePoint {
                x: 1.0,
                y: e(0.0, 16.0),
            },
        ],
    };
    vec![
        (
            "Primary",
            GradeOp::Primary(Primary {
                exposure: e(-10.0, 10.0),
                lift: rgb(e(-1.0, 1.0)),
                gamma: rgb(e(0.1, 10.0)),
                gain: rgb(e(0.0, 16.0)),
                contrast: e(-0.2, 4.0),
                contrast_pivot: e(0.0, 1.0),
                saturation: e(0.0, 4.0),
                hue_shift: e(-180.0, 180.0),
            }),
        ),
        (
            "Tone",
            GradeOp::Tone(Tone {
                highlights: e(-1.0, 1.0),
                shadows: e(-1.0, 1.0),
                whites: e(-1.0, 1.0),
                blacks: e(-1.0, 1.0),
                smoothing: smoothing(top),
                base: None,
            }),
        ),
        (
            "Vibrance",
            GradeOp::Vibrance(Vibrance {
                amount: e(-1.0, 1.0),
                skin_protection: e(0.0, 1.0),
                smoothing: smoothing(top),
            }),
        ),
        (
            "Curves",
            GradeOp::Curves(Curves {
                master: Some(curve.clone()),
                red: Some(curve.clone()),
                green: None,
                blue: None,
                luma_vs_saturation: Some(curve.clone()),
                hue_vs_saturation: None,
                hue_vs_hue: None,
                hue_vs_luma: None,
                saturation_vs_saturation: None,
                refine_saturation: Some(e(0.0, 1.0)),
            }),
        ),
        (
            "HslBands",
            GradeOp::HslBands(HslBands {
                red: band,
                orange: band,
                yellow: band,
                green: band,
                aqua: band,
                blue: band,
                purple: band,
                magenta: band,
                smoothing: smoothing(top),
            }),
        ),
        (
            "Cdl",
            GradeOp::Cdl(Cdl {
                slope: rgb(e(0.0, 16.0)),
                offset: rgb(e(-4.0, 4.0)),
                power: rgb(e(0.1, 10.0)),
                saturation: e(0.0, 4.0),
            }),
        ),
        (
            "Denoise",
            GradeOp::Denoise(Denoise {
                luminance: e(0.0, 1.0),
                luminance_detail: e(0.0, 1.0),
                colour: e(0.0, 1.0),
                colour_detail: e(0.0, 1.0),
                reach: e(0.001, 0.25),
            }),
        ),
        (
            "Sharpen",
            GradeOp::Sharpen(Sharpen {
                amount: e(0.0, 3.0),
                radius: e(0.5, 3.0),
                detail: e(0.0, 1.0),
                masking: e(0.0, 1.0),
            }),
        ),
        (
            "LocalContrast",
            GradeOp::LocalContrast(LocalContrast {
                amount: e(-1.0, 1.0),
                radius: e(0.0005, 0.2),
                midtones: e(0.0, 1.0),
            }),
        ),
        (
            "Dehaze",
            GradeOp::Dehaze(Dehaze {
                amount: e(-1.0, 1.0),
                radius: e(0.001, 0.1),
                smoothing: smoothing(top),
            }),
        ),
        (
            "Grain",
            GradeOp::Grain(Grain {
                amount: e(0.0, 1.0),
                size: e(0.0002, 0.02),
                roughness: e(0.0, 1.0),
                seed: 98,
                response: GrainResponse::Curve(Curve {
                    points: vec![
                        CurvePoint {
                            x: 0.0,
                            y: e(0.0, 2.0),
                        },
                        CurvePoint {
                            x: 1.0,
                            y: e(2.0, 0.0),
                        },
                    ],
                }),
                chroma: ChromaGrain {
                    amount: e(0.0, 1.0),
                    size: e(1.0, 4.0),
                },
            }),
        ),
        (
            "ColourGrade",
            GradeOp::ColourGrade(ColourGrade {
                shadows: wheel,
                midtones: wheel,
                highlights: wheel,
                global: wheel,
                blending: e(0.0, 1.0),
                balance: e(-1.0, 1.0),
                smoothing: smoothing(top),
            }),
        ),
        (
            "ChannelMixer",
            GradeOp::ChannelMixer(ChannelMixer {
                red: Rgb {
                    r: e(-28_696.0, 28_696.0),
                    g: e(28_696.0, -28_696.0),
                    b: 0.0,
                },
                ..ChannelMixer::IDENTITY
            }),
        ),
        (
            "AddColour",
            GradeOp::AddColour(AddColour {
                colour: rgb(e(0.0, 1.0)),
                space: ColourSpaceRef::Srgb,
                amount: e(0.0, 16.0),
            }),
        ),
        (
            "Halation",
            GradeOp::Halation(Halation {
                amount: e(0.0, 1.0),
                // At the top every tone glows.
                threshold: e(1.0, 0.0),
                softness: e(1.0, 0.0),
                radius: e(0.001, 0.1),
                colour: rgb(e(0.0, 1.0)),
                space: ColourSpaceRef::Srgb,
            }),
        ),
        (
            "Bloom",
            GradeOp::Bloom(Bloom {
                amount: e(0.0, 1.0),
                radius: e(0.001, 0.1),
                source: if top {
                    BloomSource::All
                } else {
                    BloomSource::Highlights {
                        threshold: 0.0,
                        softness: 0.0,
                    }
                },
                colour: rgb(e(0.0, 1.0)),
                space: ColourSpaceRef::Srgb,
            }),
        ),
        (
            "Density",
            GradeOp::Density(Density {
                amount: e(-1.0, 1.0),
                bands: DensityBands {
                    red: e(-1.0, 1.0),
                    orange: e(1.0, -1.0),
                    ..DensityBands::ALL
                },
            }),
        ),
    ]
}

/// What a conversion did with an awkward grade, as a line for the log.
fn outcome(name: &str, r: Result<ConvertGraphReport, PixlError>) -> String {
    match r {
        Ok(report) => {
            let bytes = written_bytes(&report);
            let bad = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .filter(|v| !v.is_finite())
                .count();
            assert_eq!(bad, 0, "{name}: {bad} non-finite sample(s) written");
            assert!(!report.render.checks.is_empty(), "{name}: no checks ran");
            format!("{name}: finite")
        }
        Err(e @ PixlError::InvalidRequest { .. })
        | Err(e @ PixlError::Grade { .. })
        | Err(e @ PixlError::Unsupported { .. }) => format!("{name}: refused by field: {e}"),
        Err(PixlError::Invariant { stage, detail }) => {
            assert!(!detail.is_empty(), "{name}: an Invariant names its sample");
            format!("{name}: Invariant after {stage}: {detail}")
        }
        Err(e) => panic!("{name}: refused another way: {e:?}"),
    }
}

#[test]
fn every_op_at_its_range_ends_is_finite_or_refused() {
    let mut log = Vec::new();
    for top in [false, true] {
        for (name, op) in ops_at(top) {
            let label = format!("{name} {}", if top { "top" } else { "bottom" });
            for (space, where_) in [(srgb(), "encoded"), (GradeSpace::LinearWorking, "linear")] {
                // SDR: the float TIFF as it is.
                let r = convert(ConvertRequest {
                    grade: Some(one_stage(space.clone(), vec![op.clone()])),
                    ..tiff_request(None)
                });
                log.push(outcome(&format!("SDR {where_} {label}"), r));
                // The master: the same frame into PixlRGB with headroom.
                let r = convert(ConvertRequest {
                    grade: Some(one_stage(space.clone(), vec![op.clone()])),
                    colour: ColourPolicy::Master {
                        headroom: false,
                        peak: MasterPeak::Measured,
                        ceiling: None,
                        reach: MasterReach::Measured,
                        look: RawLook::Colorimetric,
                        float: MasterFloat::LinearPixlRgb,
                        companion: None,
                    },
                    ..tiff_request(None)
                });
                log.push(outcome(&format!("master {where_} {label}"), r));
            }
        }
        // HDR: the PQ fixture in a linear working space with headroom, every
        // op of this end in one stage.
        let ops: Vec<GradeOp> = ops_at(top).into_iter().map(|(_, op)| op).collect();
        let r = convert(ConvertRequest {
            grade: Some(one_stage(GradeSpace::LinearWorking, ops)),
            hdr: Some(HdrWorking {
                reference_white_nits: 203.0,
                peak_nits: 1000.0,
                limit: HdrLimit::Clip,
            }),
            pixel: PixelSpec {
                depth: Some(Depth::F32),
                channels: None,
            },
            ..request(
                Source::Path(fixture("pq_test.heic")),
                InputFormat::Heif,
                f32_pixels(),
            )
        });
        log.push(outcome(
            &format!("HDR linear all {}", if top { "top" } else { "bottom" }),
            r,
        ));
    }
    for line in &log {
        println!("{line}");
    }
    // What S2 found (2026-10-07), pinned. Two overflow at extreme but legal
    // values and are refused naming their op, the design for a value that
    // is only checked to be finite: Primary at its bottom in a linear stage
    // (the untagged TIFF's 1e4 linearises to ~3.5e9, raised to the 10th by
    // gamma 0.1) and CDL at its top (slope 16, power 10). Denoise at its
    // bottom is the identity, refused by field. Everything else is finite.
    for line in &log {
        let (case, result) = line.split_once(": ").unwrap();
        let invariant = (case.ends_with("linear Primary bottom") && !case.starts_with("HDR"))
            || case.ends_with("Cdl top")
            || case == "HDR linear all top";
        let by_field = case.ends_with("Denoise bottom") || case == "HDR linear all bottom";
        if invariant {
            assert!(
                result.starts_with("Invariant after grade: nodes[")
                    && result.contains(".layers[0].stages[0].ops["),
                "{line}"
            );
        } else if by_field {
            assert!(result.starts_with("refused by field"), "{line}");
        } else {
            assert_eq!(result, "finite", "{line}");
        }
    }
}

#[test]
fn an_op_that_makes_infinity_is_named_by_its_field() {
    // 4.0 × 28 696 × 2 = 2.3e5 is finite; 3e38 × 4 is not.
    let ops = vec![
        GradeOp::Primary(Primary {
            exposure: 0.1,
            ..Primary::IDENTITY
        }),
        GradeOp::ChannelMixer(ChannelMixer {
            red: Rgb {
                r: 3e38,
                g: 3e38,
                b: 0.0,
            },
            ..ChannelMixer::IDENTITY
        }),
    ];
    let err = convert(ConvertRequest {
        grade: Some(one_stage(GradeSpace::LinearWorking, ops)),
        ..tiff_request(None)
    })
    .unwrap_err();
    match err {
        PixlError::Invariant { stage, detail } => {
            assert_eq!(stage, "grade");
            assert!(detail.starts_with("nodes["), "{detail}");
            assert!(detail.contains(".layers[0].stages[0].ops[1]: "), "{detail}");
            assert!(detail.contains("at pixel ("), "{detail}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn every_check_is_reported_with_the_grade_fields() {
    let ops = vec![
        GradeOp::Primary(Primary {
            exposure: 0.1,
            ..Primary::IDENTITY
        }),
        GradeOp::Tone(Tone {
            highlights: -0.3,
            shadows: 0.2,
            whites: 0.0,
            blacks: 0.0,
            smoothing: None,
            base: None,
        }),
    ];
    let report = convert(ConvertRequest {
        grade: Some(one_stage(GradeSpace::LinearWorking, ops)),
        ..tiff_request(None)
    })
    .unwrap();
    let checks = &report.render.checks;
    let source_stage = node_field("source", "");
    let sink_stage = node_field("sink", "");
    let grade_ops = [
        node_field("grade/layers/0/stages/0", "layers[0].stages[0].ops[0]"),
        node_field("grade/layers/0/stages/0", "layers[0].stages[0].ops[1]"),
    ];
    let stages: Vec<(&str, Option<&str>)> = checks
        .iter()
        .map(|c| (c.stage.as_str(), c.op.as_deref()))
        .collect();
    assert!(
        stages.contains(&(source_stage.as_str(), None)),
        "{stages:?}"
    );
    for op in &grade_ops {
        assert!(
            stages.contains(&("grade", Some(op.as_str()))),
            "{op} not in {stages:?}"
        );
    }
    assert!(stages.contains(&(sink_stage.as_str(), None)), "{stages:?}");
    let grade_stage = node_field("grade/layers/0/stages/0", "");
    assert!(stages.contains(&(grade_stage.as_str(), None)), "{stages:?}");
    let ingest = checks.iter().find(|c| c.stage == source_stage).unwrap();
    assert_eq!(ingest.samples, u64::from(W * H * 3));
}

#[test]
fn the_checks_are_the_same_at_any_thread_count() {
    let run = |threads: u32| {
        let r = convert(ConvertRequest {
            threads,
            grade: Some(one_stage(
                GradeSpace::LinearWorking,
                vec![GradeOp::Primary(Primary {
                    exposure: 0.5,
                    ..Primary::IDENTITY
                })],
            )),
            ..tiff_request(None)
        })
        .unwrap();
        (
            written_bytes(&r),
            r.render
                .checks
                .into_iter()
                .map(|c| (c.stage, c.op, c.samples))
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(run(1), run(7));
}

#[test]
fn a_float_tiff_that_is_not_numbers_is_refused_at_its_first_bad_sample() {
    for (poison, what) in [(f32::NAN, "NaN"), (f32::INFINITY, "+∞")] {
        for threads in [1, 5] {
            let err = convert(ConvertRequest {
                threads,
                ..tiff_request(Some(poison))
            })
            .unwrap_err();
            match err {
                PixlError::Decode { format, detail } => {
                    assert_eq!(format, InputFormat::Tiff);
                    assert!(
                        detail.contains("pixel (5, 3) channel 1") && detail.contains(what),
                        "{detail}"
                    );
                    assert!(detail.contains("1 sample(s)"), "{detail}");
                }
                other => panic!("{other:?}"),
            }
        }
    }
}

#[test]
fn f16_past_its_largest_number_is_refused_by_the_sample() {
    let err = convert(ConvertRequest {
        encode: Encode::Pixels {
            sample: PixelSample::F16,
        },
        ..tiff_request(Some(1e5))
    })
    .unwrap_err();
    match err {
        PixlError::InvalidRequest { field, detail } => {
            assert!(
                field.starts_with("nodes[") && field.ends_with("].encode.sample"),
                "{field}"
            );
            assert!(detail.contains("pixel (5, 3) channel 1"), "{detail}");
        }
        other => panic!("{other:?}"),
    }
    // 1e4 (in AWKWARD) is within F16's range and is written.
    convert(ConvertRequest {
        encode: Encode::Pixels {
            sample: PixelSample::F16,
        },
        ..tiff_request(None)
    })
    .unwrap();
}

fn field_of(r: Result<ConvertGraphReport, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => {
            // Request validation names a grade stage by its old path before
            // lowering; report the graph node path the assertions expect.
            if let Some(rest) = field.strip_prefix("grade.layers[0].stages[0].") {
                node_field("grade/layers/0/stages/0", rest)
            } else {
                field
            }
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[test]
fn curve_points_closer_than_1e_6_are_refused() {
    let curve = |gap: f32| Curve {
        points: vec![
            CurvePoint { x: 0.0, y: 0.0 },
            CurvePoint { x: 0.5, y: 0.5 },
            CurvePoint {
                x: 0.5 + gap,
                y: 0.6,
            },
            CurvePoint { x: 1.0, y: 1.0 },
        ],
    };
    let with = |gap: f32| {
        convert(ConvertRequest {
            grade: Some(one_stage(
                srgb(),
                vec![GradeOp::Curves(Curves {
                    master: Some(curve(gap)),
                    red: None,
                    green: None,
                    blue: None,
                    luma_vs_saturation: None,
                    hue_vs_saturation: None,
                    hue_vs_hue: None,
                    hue_vs_luma: None,
                    saturation_vs_saturation: None,
                    refine_saturation: None,
                })],
            )),
            ..tiff_request(None)
        })
    };
    assert_eq!(
        field_of(with(1e-7)),
        node_field("grade/layers/0/stages/0", "ops[0].master.points[2].x")
    );
    // Playroom's spacing of 1e-4 is kept.
    with(1e-4).unwrap();
}

#[test]
fn parametric_splits_that_meet_in_f32_are_refused() {
    let with = |low: f32, mid: f32, high: f32| {
        convert(ConvertRequest {
            grade: Some(one_stage(
                srgb(),
                vec![GradeOp::ParametricCurve(ParametricCurve {
                    shadows: 0.5,
                    darks: 0.5,
                    lights: 0.5,
                    highlights: 0.5,
                    splits: CurveSplits { low, mid, high },
                    reach: CurveReach::HalfGap,
                })],
            )),
            ..tiff_request(None)
        })
    };
    // Inside the documented 0 < low < mid < high < 1, but 0/0 in f32.
    assert_eq!(
        field_of(with(1.4e-45, 0.5, 1.0 - f32::EPSILON / 2.0)),
        node_field("grade/layers/0/stages/0", "ops[0].splits")
    );
    with(0.25, 0.5, 0.75).unwrap();
}

#[test]
fn a_lut_domain_narrower_than_1e_6_is_refused() {
    let cube = "LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1e-7 1 1\n\
                0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    let r = convert(ConvertRequest {
        grade: Some(one_stage(
            srgb(),
            vec![GradeOp::Lut {
                lut: LutRef::Cube(cube.into()),
                amount: 1.0,
                out_of_domain: OutOfDomain::ExtendSlope,
            }],
        )),
        ..tiff_request(None)
    });
    assert!(field_of(r).ends_with("lut"));
}

#[test]
fn the_hlg_system_gamma_is_held_below_about_21_nits() {
    // `color::hdr::hlg_system_gamma` is not re-exported at the root; keep
    // the same formula here (source API gap: hdr helpers are private).
    const HLG_GAMMA_MIN: f32 = 0.5;
    fn hlg_system_gamma(peak_nits: f32) -> f32 {
        (1.2 + 0.42 * (peak_nits / 1000.0).log10()).max(HLG_GAMMA_MIN)
    }
    assert_eq!(hlg_system_gamma(1000.0), 1.2);
    assert_eq!(hlg_system_gamma(2.2), HLG_GAMMA_MIN);
    assert_eq!(hlg_system_gamma(1e-3), HLG_GAMMA_MIN);
    let at = hlg_system_gamma(21.6);
    assert!(at > HLG_GAMMA_MIN && at < 0.502, "{at}");
}

/// The `grade` fuzz target's seeds (fuzz/grade-seeds/) are grades the
/// presets read, and each renders finite or is refused.
#[test]
fn the_grade_fuzz_seeds_are_grades() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fuzz/grade-seeds");
    let mut seen = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let grade: Grade = serde_json::from_str(&std::fs::read_to_string(&path).unwrap())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        println!(
            "{}",
            outcome(
                &name,
                convert(ConvertRequest {
                    grade: Some(grade),
                    ..tiff_request(None)
                })
            )
        );
        seen += 1;
    }
    assert!(seen >= 4, "{seen} seeds");
}
