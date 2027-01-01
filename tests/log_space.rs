//! E73 and E74 end to end through `convert`: a grade stage in a log space
//! (`AcesCct`, `DavinciIntermediate`, `PixlLog`) with `LogWheels` in it,
//! its region and thread contracts, a grey image in a log stage, a mask,
//! a blend and a fill in a log space, the eyedropper on a log pixel,
//! smoothing in a log stage, and the refusals by field of a log space where
//! a file's space is named.
//!
//! The source is a small synthetic gradient written in the test (an 8-bit
//! PNG with no colour description, so assumed sRGB); the outputs are `f32`
//! pixels, compared bit for bit.

use pixl_engine::*;

const W: u32 = 96;
const H: u32 = 64;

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

fn encode_png(w: u32, h: u32, channels: u8, data: &[u8]) -> Vec<u8> {
    let color_type = match channels {
        1 => png::ColorType::Grayscale,
        _ => png::ColorType::Rgb,
    };
    let mut info = png::Info::default();
    info.width = w;
    info.height = h;
    info.color_type = color_type;
    info.bit_depth = png::BitDepth::Eight;
    let mut out = Vec::new();
    {
        let enc = png::Encoder::with_info(&mut out, info).unwrap();
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(data).unwrap();
        writer.finish().unwrap();
    }
    // State sRGB as cICP (primaries 1, sRGB transfer 13, RGB matrix, full range):
    // the graph refuses an untagged source.
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

/// Every tone from black to white along x, a hue turning along y.
fn source_png() -> Vec<u8> {
    let mut data = Vec::with_capacity((W * H * 3) as usize);
    for y in 0..H {
        for x in 0..W {
            let l = x as f32 / (W - 1) as f32;
            let t = y as f32 / (H - 1) as f32;
            let px = [l, l * (0.6 + 0.4 * t), l * (1.0 - 0.5 * t)];
            data.extend(px.iter().map(|v| (v * 255.0).round() as u8));
        }
    }
    encode_png(W, H, 3, &data)
}

/// The same tone ramp as one grey channel.
fn source_grey_png() -> Vec<u8> {
    let mut data = Vec::with_capacity((W * H) as usize);
    for _y in 0..H {
        for x in 0..W {
            let l = x as f32 / (W - 1) as f32;
            data.push((l * 255.0).round() as u8);
        }
    }
    encode_png(W, H, 1, &data)
}

fn request_bytes(source: Vec<u8>, grade: Option<Grade>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(source),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        encode: Encode::Pixels {
            sample: PixelSample::F32,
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

fn request(grade: Option<Grade>) -> ConvertRequest {
    request_bytes(source_png(), grade)
}

fn log_stage(space: ColourSpaceRef, ops: Vec<GradeOp>) -> Option<Grade> {
    Some(Grade {
        layers: vec![GradeLayer {
            name: "log".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::Encoded {
                    space,
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false,
                },
                ops,
            }],
        }],
    })
}

fn rgb(r: f32, g: f32, b: f32) -> Rgb {
    Rgb { r, g, b }
}

fn wheels() -> LogWheels {
    LogWheels {
        shadow: rgb(0.02, -0.005, -0.01),
        midtone: rgb(0.0, 0.006, -0.004),
        highlight: rgb(-0.01, 0.0, 0.02),
        offset: rgb(0.002, 0.0, 0.0),
        low_range: 0.333,
        high_range: 0.55,
        transition: 0.05,
        smoothing: None,
    }
}

fn floats(report: &ConvertGraphReport) -> Vec<f32> {
    let bytes = match &report.written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
    };
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

const LOGS: [ColourSpaceRef; 3] = [
    ColourSpaceRef::AcesCct,
    ColourSpaceRef::DavinciIntermediate,
    ColourSpaceRef::PixlLog,
];

#[test]
fn a_log_stage_with_log_wheels_runs_and_reports_its_space() {
    for space in LOGS {
        let report = convert(request(log_stage(
            space.clone(),
            vec![GradeOp::LogWheels(wheels())],
        )))
        .unwrap_or_else(|e| panic!("{space:?}: {e}"));
        assert!(
            report.render.nodes.iter().any(|n| n.kind == "GradeOps"),
            "{space:?}: no GradeOps node"
        );
        let plain = floats(&convert(request(None)).unwrap());
        let moved = floats(&report);
        assert_ne!(plain, moved, "{space:?}: the wheels moved nothing");
    }
}

#[test]
fn a_log_stage_is_the_same_at_any_thread_count() {
    for space in LOGS {
        let at = |threads| {
            floats(
                &convert(ConvertRequest {
                    threads,
                    ..request(log_stage(
                        space.clone(),
                        vec![
                            GradeOp::LogWheels(wheels()),
                            GradeOp::Primary(Primary {
                                contrast: 1.25,
                                contrast_pivot: 0.4135884,
                                ..Primary::IDENTITY
                            }),
                        ],
                    ))
                })
                .unwrap(),
            )
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
        };
        assert_eq!(at(1), at(7), "{space:?}");
    }
}

#[test]
fn a_region_of_a_log_stage_is_the_full_render_cut() {
    let grade = log_stage(ColourSpaceRef::AcesCct, vec![GradeOp::LogWheels(wheels())]);
    let whole = floats(&convert(request(grade.clone())).unwrap());
    let (x, y, w, h) = (17u32, 9u32, 40u32, 30u32);
    let part = floats(
        &convert(ConvertRequest {
            region: Some(Region {
                x,
                y,
                width: w,
                height: h,
                margin: 0,
            }),
            ..request(grade)
        })
        .unwrap(),
    );
    let mut cut = Vec::with_capacity((w * h * 3) as usize);
    for row in y..y + h {
        let start = ((row * W + x) * 3) as usize;
        cut.extend_from_slice(&whole[start..start + (w * 3) as usize]);
    }
    assert_eq!(
        part.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        cut.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn equal_wheels_are_an_offset_through_convert() {
    let k = rgb(0.01, -0.004, 0.006);
    let by_wheels = LogWheels {
        shadow: k,
        midtone: k,
        highlight: k,
        offset: Rgb::ZERO,
        ..wheels()
    };
    let by_offset = LogWheels {
        shadow: Rgb::ZERO,
        midtone: Rgb::ZERO,
        highlight: Rgb::ZERO,
        offset: k,
        ..wheels()
    };
    let run = |w: LogWheels| {
        floats(
            &convert(request(log_stage(
                ColourSpaceRef::DavinciIntermediate,
                vec![GradeOp::LogWheels(w)],
            )))
            .unwrap(),
        )
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>()
    };
    assert_eq!(run(by_wheels), run(by_offset));
}

#[test]
fn log_wheels_at_zero_change_nothing_but_the_round_trip() {
    // The stage still enters and leaves its space; the op touches nothing,
    // so the result is the same as the stage with an identity Primary.
    let zero = LogWheels {
        shadow: Rgb::ZERO,
        midtone: Rgb::ZERO,
        highlight: Rgb::ZERO,
        offset: Rgb::ZERO,
        ..wheels()
    };
    let a = floats(
        &convert(request(log_stage(
            ColourSpaceRef::AcesCct,
            vec![GradeOp::LogWheels(zero)],
        )))
        .unwrap(),
    );
    let b = floats(
        &convert(request(log_stage(
            ColourSpaceRef::AcesCct,
            vec![GradeOp::Primary(Primary::IDENTITY)],
        )))
        .unwrap(),
    );
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // And the round trip is within a few f32 steps of no grade at all.
    let plain = floats(&convert(request(None)).unwrap());
    for (x, y) in a.iter().zip(&plain) {
        assert!((x - y).abs() <= 4e-6 * y.abs().max(0.01), "{x} {y}");
    }
}

#[test]
fn a_log_space_is_refused_where_a_file_s_space_is_named() {
    let field = |r: Result<ConvertGraphReport, PixlError>| match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected InvalidRequest, got {:?}", other.map(|_| ())),
    };
    for space in LOGS {
        for colour in [
            ColourPolicy::Assign { to: space.clone() },
            ColourPolicy::ConvertTo {
                to: space.clone(),
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
            ColourPolicy::ToneMap {
                to: space.clone(),
                operator: ToneMapOperator::Reinhard,
                mode: ToneMapMode::PerChannel,
                source_peak: Peak::Nits(1000.0),
                target_peak_nits: 203.0,
                gamut: GamutMap::Clip,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            ColourPolicy::Expand {
                to: space.clone(),
                operator: ExpandOperator::Linear {
                    sdr_white_nits: 203.0,
                },
                peak_nits: 1000.0,
                limit: HdrLimit::Clip,
            },
        ] {
            assert_eq!(
                field(convert(ConvertRequest {
                    colour,
                    ..request(None)
                })),
                "colour.to",
                "{space:?}"
            );
        }
        assert_eq!(
            field(convert(ConvertRequest {
                sdr: Some(SdrRendition {
                    to: space.clone(),
                    operator: ToneMapOperator::Bt2390,
                    mode: ToneMapMode::PerChannel,
                    source_peak_nits: 1000.0,
                    target_peak_nits: 203.0,
                    gamut: GamutMap::Clip,
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false,
                    grade: None,
                }),
                ..request(None)
            })),
            "sdr.to",
            "{space:?}"
        );
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

fn encoded(space: ColourSpaceRef) -> GradeSpace {
    GradeSpace::Encoded {
        space,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn one_layer(stage: GradeSpace, mask: Option<Mask>, blend: Blend, ops: Vec<GradeOp>) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: "layer".into(),
            enabled: true,
            opacity: 1.0,
            mask,
            blend,
            stages: vec![GradeStage { space: stage, ops }],
        }],
    }
}

/// The request reduced to one channel (`pixel.channels: 1`). The grey
/// source is stated as sRGB: a greyscale CICP has no grey profile to carry
/// through `Preserve`'s `SdrSpace::Source` path.
fn grey_request(grade: Option<Grade>) -> ConvertRequest {
    let mut r = request_bytes(source_grey_png(), grade);
    r.pixel.channels = Some(1);
    r.colour = ColourPolicy::Assign {
        to: ColourSpaceRef::Srgb,
    };
    r
}

#[test]
fn a_grey_image_takes_a_log_stage_through_the_curve_alone() {
    let plain = floats(&convert(grey_request(None)).unwrap());
    assert_eq!(plain.len(), (W * H) as usize, "one channel out");
    let neutral = LogWheels {
        shadow: rgb(0.02, 0.02, 0.02),
        midtone: rgb(-0.01, -0.01, -0.01),
        highlight: rgb(0.015, 0.015, 0.015),
        offset: Rgb::ZERO,
        ..wheels()
    };
    for space in LOGS {
        // An identity op: the round trip through the curve alone.
        let round = floats(
            &convert(grey_request(log_stage(
                space.clone(),
                vec![GradeOp::Primary(Primary::IDENTITY)],
            )))
            .unwrap_or_else(|e| panic!("{space:?}: {e}")),
        );
        for (x, y) in round.iter().zip(&plain) {
            assert!(
                (x - y).abs() <= 4e-6 * y.abs().max(0.01),
                "{space:?}: {x} {y}"
            );
        }
        // Neutral wheels run, the same at any thread count.
        let at = |threads| {
            let report = convert(ConvertRequest {
                threads,
                ..grey_request(log_stage(space.clone(), vec![GradeOp::LogWheels(neutral)]))
            })
            .unwrap_or_else(|e| panic!("{space:?}: {e}"));
            assert!(
                report.render.nodes.iter().any(|n| n.kind == "GradeOps"),
                "{space:?}: no GradeOps node"
            );
            bits(&floats(&report))
        };
        let one = at(1);
        assert_eq!(one, at(7), "{space:?}");
        assert_ne!(one, bits(&plain), "{space:?}: the wheels moved nothing");
        // A wheel with colour has none to give one channel: refused by field.
        match convert(grey_request(log_stage(
            space.clone(),
            vec![GradeOp::LogWheels(wheels())],
        ))) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert!(
                    field.ends_with(".ops[0].shadow") && field.contains("nodes["),
                    "{space:?}: {field}"
                )
            }
            other => panic!("{space:?}: {:?}", other.map(|_| ())),
        }
        // A grey picture blends in a log space too.
        let blended = convert(grey_request(Some(one_layer(
            GradeSpace::LinearWorking,
            None,
            Blend {
                mode: BlendMode::Multiply,
                space: encoded(space.clone()),
            },
            vec![GradeOp::Primary(Primary {
                exposure: 0.5,
                ..Primary::IDENTITY
            })],
        ))));
        assert!(blended.is_ok(), "{space:?}: {blended:?}");
    }
}

/// A key on the gradient's warm hues, read in `space`.
fn warm_key(space: GradeSpace) -> Mask {
    Mask {
        components: vec![MaskComponent {
            shape: MaskShape::Range(HslKey {
                hue: Some(KeyBand {
                    centre: 20.0,
                    width: 40.0,
                    softness: 15.0,
                }),
                saturation: None,
                luma: None,
                blur_radius: 0,
                invert: false,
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
        space: Some(space),
    }
}

#[test]
fn a_mask_keys_in_a_log_space() {
    let lift = vec![GradeOp::Primary(Primary {
        exposure: 0.7,
        ..Primary::IDENTITY
    })];
    let plain = bits(&floats(&convert(request(None)).unwrap()));
    for space in LOGS {
        let at = |threads| {
            let report = convert(ConvertRequest {
                threads,
                ..request(Some(one_layer(
                    GradeSpace::LinearWorking,
                    Some(warm_key(encoded(space.clone()))),
                    Blend::NORMAL,
                    lift.clone(),
                )))
            })
            .unwrap_or_else(|e| panic!("{space:?}: {e}"));
            bits(&floats(&report))
        };
        let keyed = at(1);
        assert_eq!(keyed, at(7), "{space:?}");
        assert_ne!(keyed, plain, "{space:?}: the key selected nothing");
    }
}

#[test]
fn a_blend_runs_in_a_log_space_where_its_mode_is_defined() {
    let ops = vec![GradeOp::Primary(Primary {
        exposure: 0.5,
        ..Primary::IDENTITY
    })];
    let blend = |mode| Blend {
        mode,
        space: encoded(ColourSpaceRef::PixlLog),
    };
    let mut half = one_layer(
        GradeSpace::LinearWorking,
        None,
        blend(BlendMode::Normal),
        ops.clone(),
    );
    half.layers[0].opacity = 0.5;
    let report = convert(request(Some(half))).expect("a Normal blend in PixlLog");
    let plain = bits(&floats(&convert(request(None)).unwrap()));
    assert_ne!(bits(&floats(&report)), plain);
    // Screen's formula needs white at 1.0, which a log space has not.
    match convert(request(Some(one_layer(
        GradeSpace::LinearWorking,
        None,
        blend(BlendMode::Screen),
        ops,
    )))) {
        Err(PixlError::Unsupported { operation, .. }) => {
            assert_eq!(operation, "blend mode in a log space")
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[test]
fn a_fill_states_its_colour_in_a_log_space() {
    // 18% grey stated in each space: 0.4135884 in ACEScct, 0.336043 in
    // DaVinci Intermediate, ln(1 + 64·0.18)/ln(513) in PixlLog.
    let pixl = ((1.0f64 + 64.0 * 0.18).ln() / 513f64.ln()) as f32;
    let greys = [
        (ColourSpaceRef::AcesCct, 0.413_588_4f32),
        (ColourSpaceRef::DavinciIntermediate, 0.336_043),
        (ColourSpaceRef::PixlLog, pixl),
    ];
    let fill = |space: ColourSpaceRef, v: f32, grey: bool| {
        let grade = Some(one_layer(
            GradeSpace::LinearWorking,
            None,
            Blend::NORMAL,
            vec![GradeOp::Fill(Fill {
                colour: rgb(v, v, v),
                space,
            })],
        ));
        floats(
            &convert(if grey {
                grey_request(grade)
            } else {
                request(grade)
            })
            .unwrap(),
        )
    };
    for grey in [false, true] {
        let want = fill(ColourSpaceRef::LinearPixlRgb, 0.18, grey);
        for (space, v) in greys.clone() {
            let got = fill(space.clone(), v, grey);
            for (x, y) in got.iter().zip(&want) {
                assert!((x - y).abs() < 2e-4, "{space:?} grey {grey}: {x} {y}");
            }
        }
    }
}

#[test]
fn the_eyedropper_reads_a_pixel_stated_in_a_log_space() {
    // A warm pixel in linear PixlRGB, and the same pixel in PixlLog (no
    // matrix: the curve on each channel).
    let lin = [0.24f64, 0.18, 0.12];
    let enc = lin.map(|x| ((1.0 + 64.0 * x).ln() / 513f64.ln()) as f32);
    let want = white_balance_from_pixel(
        rgb(lin[0] as f32, lin[1] as f32, lin[2] as f32),
        GradeSpace::LinearWorking,
    )
    .unwrap();
    let got = white_balance_from_pixel(
        rgb(enc[0], enc[1], enc[2]),
        encoded(ColourSpaceRef::PixlLog),
    )
    .unwrap();
    assert!(
        (got.temperature_kelvin - want.temperature_kelvin).abs() < 2.0
            && (got.tint - want.tint).abs() < 1e-4,
        "{got:?} {want:?}"
    );
    // And a neutral stated in ACEScct asks for (about) no change at all.
    let g = 0.413_588_4;
    let neutral = white_balance_from_pixel(rgb(g, g, g), encoded(ColourSpaceRef::AcesCct)).unwrap();
    let none = white_balance_from_pixel(rgb(0.18, 0.18, 0.18), GradeSpace::LinearWorking).unwrap();
    assert!(
        (neutral.temperature_kelvin - none.temperature_kelvin).abs() < 5.0
            && (neutral.tint - none.tint).abs() < 1e-3,
        "{neutral:?} {none:?}"
    );
}

#[test]
fn log_wheels_smoothing_in_a_log_stage() {
    let with = |smoothing, threads| {
        bits(&floats(
            &convert(ConvertRequest {
                threads,
                ..request(log_stage(
                    ColourSpaceRef::AcesCct,
                    vec![GradeOp::LogWheels(LogWheels {
                        smoothing,
                        ..wheels()
                    })],
                ))
            })
            .unwrap(),
        ))
    };
    let none = with(None, 4);
    // Strength 0 is the op's own bytes.
    let zero = Some(AdjustmentSmoothing {
        radius: 0.02,
        strength: 0.0,
    });
    assert_eq!(with(zero, 4), none);
    // A strength runs, changes the result, and is the same at any thread
    // count (taken over the stage's encoded values).
    let some = Some(AdjustmentSmoothing {
        radius: 0.02,
        strength: 0.8,
    });
    let one = with(some, 1);
    assert_eq!(one, with(some, 7));
    assert_ne!(one, none, "smoothing changed nothing");
}

#[test]
fn log_wheels_are_refused_in_linear_light() {
    let r = convert(ConvertRequest {
        grade: Some(Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::LogWheels(wheels())],
                }],
            }],
        }),
        ..request(None)
    });
    match r {
        Err(PixlError::Unsupported { operation, .. }) => {
            assert_eq!(operation, "log wheels in linear light")
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}
