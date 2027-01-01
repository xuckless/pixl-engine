//! What a tone map does to the hue of bright saturated colours (Pass 77):
//! each mode of the explicit operators, and the master's display tone map,
//! measured in ICtCp (ITU-R BT.2100) against the HDR picture they started
//! from. A pixel counts when its luminance is above the display's white and
//! its colour is saturated (`1 − min/max ≥ 0.5` in linear Rec.2020).

use colorfit::matrix;
use pixl_engine::*;
use std::path::PathBuf;

const WHITE: f32 = 203.0;
const PQ_PEAK_NITS: f32 = 10_000.0;
const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;

fn pq_eotf(e: f32) -> f32 {
    let e = e.clamp(0.0, 1.0);
    let p = e.powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = PQ_C2 - PQ_C3 * p;
    if den <= 0.0 {
        return PQ_PEAK_NITS;
    }
    PQ_PEAK_NITS * (num / den).powf(1.0 / PQ_M1)
}

fn pq_inverse_eotf(nits: f32) -> f32 {
    let y = (nits / PQ_PEAK_NITS).clamp(0.0, 1.0).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y)).powf(PQ_M2)
}

/// Linear Display P3 (the sRGB/P3 primaries) → linear Rec.2020 (BT.2020's).
fn to_rec2020(v: &mut [f32]) {
    const P3: [[f64; 2]; 3] = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]];
    const REC2020: [[f64; 2]; 3] = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];
    let white = [0.3127, 0.3290];
    let from_xyz = matrix::invert(&matrix::rgb_to_xyz(REC2020, white)).unwrap();
    let into = matrix::mul(&from_xyz, &matrix::rgb_to_xyz(P3, white));
    for px in v.as_chunks_mut::<3>().0 {
        let out = matrix::apply(&into, [px[0] as f64, px[1] as f64, px[2] as f64]);
        for (c, x) in px.iter_mut().zip(out) {
            *c = x as f32;
        }
    }
}

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn request(input: InputFormat, source: Source, colour: ColourPolicy) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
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
        colour,
        raw: None,
        upscaler: None,
        grade: None,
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

fn samples(r: ConvertRequest) -> (Vec<u16>, ConvertGraphReport) {
    let report = convert(r).unwrap();
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
    };
    let out = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    (out, report)
}

/// A plain linear-working identity grade: the consumer HdrWorking needs for
/// a PQ source read under Preserve.
fn identity_grade() -> Option<Grade> {
    Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary::IDENTITY)],
            }],
        }],
    })
}

/// The luminance the master's display tone map rolled off from.
fn master_peak(report: &ConvertGraphReport) -> f32 {
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "DisplayToneMap")
        .and_then(|n| n.detail.as_deref())
        .expect("a DisplayToneMap node");
    detail
        .strip_prefix("from ")
        .expect("DisplayToneMap detail starts with from")
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

/// PQ samples → linear Rec.2020 cd/m².
fn pq_nits(s: &[u16]) -> Vec<f32> {
    s.iter().map(|&v| pq_eotf(v as f32 / 65535.0)).collect()
}

/// Display P3 samples (the sRGB curve) on a display whose white is
/// `white` → linear Rec.2020 cd/m².
fn p3_nits(s: &[u16], white: f32) -> Vec<f32> {
    let mut lin: Vec<f32> = s
        .iter()
        .map(|&v| {
            let e = v as f32 / 65535.0;
            if e <= 0.04045 {
                e / 12.92
            } else {
                ((e + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect();
    to_rec2020(&mut lin);
    lin.iter().map(|v| v * white).collect()
}

/// ICtCp (BT.2100) of linear Rec.2020 cd/m².
fn ictcp(p: &[f32]) -> [f64; 3] {
    let (r, g, b) = (p[0] as f64, p[1] as f64, p[2] as f64);
    let lms = [
        (1688.0 * r + 2146.0 * g + 262.0 * b) / 4096.0,
        (683.0 * r + 2951.0 * g + 462.0 * b) / 4096.0,
        (99.0 * r + 309.0 * g + 3688.0 * b) / 4096.0,
    ]
    .map(|v| pq_inverse_eotf(v.max(0.0) as f32) as f64);
    [
        0.5 * lms[0] + 0.5 * lms[1],
        (6610.0 * lms[0] - 13613.0 * lms[1] + 7003.0 * lms[2]) / 4096.0,
        (17933.0 * lms[0] - 17390.0 * lms[1] - 543.0 * lms[2]) / 4096.0,
    ]
}

#[derive(Debug, Clone, Copy)]
struct Hue {
    /// Saturated highlights measured.
    pixels: usize,
    /// The share of them that went to white (ICtCp chroma below 0.002).
    to_white: f64,
    /// |Δ hue angle| in degrees over the rest: median and 95th percentile.
    median: f64,
    p95: f64,
    /// ΔE ITP (BT.2124), median, over all of them.
    delta_e: f64,
    /// Chroma kept, out / in, median, over the rest.
    chroma_kept: f64,
}

fn hue_shift(source: &[f32], output: &[f32], white: f32) -> Hue {
    let mut shifts = Vec::new();
    let mut des = Vec::new();
    let mut kept = Vec::new();
    let mut whites = 0usize;
    for (s, o) in source
        .as_chunks::<3>()
        .0
        .iter()
        .zip(output.as_chunks::<3>().0)
    {
        let y = 0.2627 * s[0] + 0.6780 * s[1] + 0.0593 * s[2];
        let max = s[0].max(s[1]).max(s[2]);
        let min = s[0].min(s[1]).min(s[2]).max(0.0);
        if y <= white || max <= 0.0 || 1.0 - min / max < 0.5 {
            continue;
        }
        let (a, b) = (ictcp(s), ictcp(o));
        des.push(
            720.0
                * ((a[0] - b[0]).powi(2) + (0.5 * (a[1] - b[1])).powi(2) + (a[2] - b[2]).powi(2))
                    .sqrt(),
        );
        let (ca, cb) = (a[1].hypot(a[2]), b[1].hypot(b[2]));
        if cb < 0.002 {
            whites += 1;
            continue;
        }
        let d = (b[2].atan2(b[1]) - a[2].atan2(a[1])).to_degrees();
        shifts.push(((d + 540.0) % 360.0 - 180.0).abs());
        kept.push(cb / ca);
    }
    let median = |v: &mut Vec<f64>, q: f64| {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * q) as usize]
    };
    Hue {
        pixels: des.len(),
        to_white: whites as f64 / des.len().max(1) as f64,
        median: median(&mut shifts, 0.5),
        p95: median(&mut shifts, 0.95),
        delta_e: median(&mut des, 0.5),
        chroma_kept: median(&mut kept, 0.5),
    }
}

fn tone_map(mode: ToneMapMode, gamut: GamutMap, source_peak: f32, target: f32) -> ColourPolicy {
    ColourPolicy::ToneMap {
        to: ColourSpaceRef::DisplayP3,
        operator: ToneMapOperator::Bt2390,
        mode,
        source_peak: Peak::Nits(source_peak),
        target_peak_nits: target,
        gamut,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

const MODES: [ToneMapMode; 3] = [
    ToneMapMode::PerChannel,
    ToneMapMode::MaxRgb,
    ToneMapMode::Luminance,
];

/// Every mode of BT.2390 under both gamut steps, and the master with its
/// headroom off: the rows of the measurement, by name.
fn rows(
    base: &dyn Fn(ColourPolicy) -> ConvertRequest,
    source: &[f32],
    source_peak: f32,
    target: f32,
    master: bool,
) -> Vec<(String, Hue)> {
    let mut out = Vec::new();
    for gamut in [GamutMap::Compress, GamutMap::Clip] {
        for mode in MODES {
            let (s, _) = samples(base(tone_map(mode, gamut, source_peak, target)));
            out.push((
                format!("{mode:?}, {gamut:?}"),
                hue_shift(source, &p3_nits(&s, target), target),
            ));
        }
    }
    if master {
        let (s, report) = samples(base(ColourPolicy::Master {
            headroom: false,
            peak: MasterPeak::Measured,
            ceiling: None,
            reach: MasterReach::Measured,
            look: RawLook::Colorimetric,
            float: MasterFloat::LinearPixlRgb,
            companion: None,
        }));
        out.push((
            format!("master v2 (peak {:.0})", master_peak(&report)),
            hue_shift(source, &p3_nits(&s, WHITE), WHITE),
        ));
    }
    out
}

fn print(name: &str, rows: &[(String, Hue)]) {
    for (row, h) in rows {
        println!(
            "| {name} | {row} | {} | {:.1}% | {:.2}° | {:.2}° | {:.1} | {:.2} |",
            h.pixels,
            h.to_white * 100.0,
            h.median,
            h.p95,
            h.delta_e,
            h.chroma_kept
        );
    }
}

/// The P3 photograph lifted four stops into PQ (`Expand::Linear`, white at
/// 203), as a 16-bit PNG: a picture with bright saturated colours above
/// white.
fn lifted_pq() -> Vec<u8> {
    let mut r = request(
        InputFormat::Jpeg,
        Source::Path(fixture("jpeg_test.jpeg")),
        ColourPolicy::Expand {
            to: ColourSpaceRef::Rec2100Pq,
            operator: ExpandOperator::Linear {
                sdr_white_nits: WHITE,
            },
            peak_nits: 10_000.0,
            limit: HdrLimit::Clip,
        },
    );
    r.resize = Resize::Scale { factor: 0.25 };
    r.encode = Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::Adaptive,
    };
    r.metadata = MetadataPolicy::preserve_all();
    r.grade = Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: 4.0,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    });
    match convert(r).unwrap().written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
    }
}

/// On a lifted photograph, rolling off one summary of the pixel keeps the
/// hue of its bright saturated colours where per-channel turns it, and the
/// master's display tone map keeps it as the luminance mode with the
/// gamut step does.
#[test]
fn a_summary_mode_keeps_the_hue_that_per_channel_turns() {
    let png = lifted_pq();
    let base = |colour: ColourPolicy| {
        let mut r = request(InputFormat::Png, Source::Bytes(png.clone()), colour);
        if matches!(r.colour, ColourPolicy::Preserve) {
            r.hdr = Some(HdrWorking {
                reference_white_nits: WHITE,
                peak_nits: 10_000.0,
                limit: HdrLimit::Clip,
            });
            r.grade = identity_grade();
        }
        r
    };
    let (src, _) = samples(base(ColourPolicy::Preserve));
    let source = pq_nits(&src);
    let peak = source.iter().fold(0f32, |a, &v| a.max(v));
    let rows = rows(&base, &source, peak, WHITE, true);
    print("lifted photo", &rows);
    let get = |name: &str| rows.iter().find(|(r, _)| r.starts_with(name)).unwrap().1;
    let per = get("PerChannel, Compress");
    let lum = get("Luminance, Compress");
    let max = get("MaxRgb, Compress");
    let master = get("master");
    assert!(per.pixels > 1000, "{per:?}");
    assert!(lum.median * 2.0 < per.median, "{lum:?} against {per:?}");
    assert!(max.median * 2.0 < per.median, "{max:?} against {per:?}");
    assert!(
        master.median * 2.0 < per.median,
        "{master:?} against {per:?}"
    );
}

/// The PQ and HLG fixtures (white at 203, nothing above it) shown on a
/// 100 cd/m² display, and the iPhone corpus through its gain map at the
/// file's own headroom on a 203 cd/m² one: the table on Pass 77. By hand:
/// `cargo test --test tone_map_hue -- --ignored --nocapture`.
#[test]
#[ignore]
fn the_hue_shift_on_the_fixtures_and_the_corpus() {
    println!(
        "| picture | rendering | pixels | to white | Δh median | Δh p95 | ΔE ITP median | chroma kept |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    // HLG is display-relative: both its readings are for the BT.2100
    // nominal display, 1000 cd/m².
    for (name, hlg) in [("pq_test.heic", false), ("hlg_test.heic", true)] {
        let base = |colour: ColourPolicy| {
            let mut r = request(InputFormat::Heif, Source::Path(fixture(name)), colour);
            if matches!(r.colour, ColourPolicy::Preserve) {
                r.hdr = Some(HdrWorking {
                    reference_white_nits: WHITE,
                    peak_nits: 10_000.0,
                    limit: HdrLimit::Clip,
                });
                r.grade = identity_grade();
            }
            r
        };
        let (src, _) = samples(base(if hlg {
            ColourPolicy::ToneMap {
                to: ColourSpaceRef::Rec2100Pq,
                operator: ToneMapOperator::Clip,
                mode: ToneMapMode::PerChannel,
                source_peak: Peak::Nits(1000.0),
                target_peak_nits: 1000.0,
                gamut: GamutMap::Clip,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            }
        } else {
            ColourPolicy::Preserve
        }));
        let source = pq_nits(&src);
        let peak = if hlg {
            1000.0
        } else {
            source.iter().fold(0f32, |a, &v| a.max(v))
        };
        print(name, &rows(&base, &source, peak, 100.0, false));
    }
    let corpus = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/heic");
    let mut files: Vec<_> = std::fs::read_dir(&corpus)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "heic"))
        .collect();
    files.sort();
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let info = probe(Source::Path(path.to_string_lossy().into_owned())).unwrap();
        let Some(map) = info.gain_map else { continue };
        let stops = map.alternate_headroom_stops.unwrap_or(0.0);
        let half = |colour: ColourPolicy| {
            let mut r = request(
                InputFormat::Heif,
                Source::Path(path.to_string_lossy().into_owned()),
                colour,
            );
            r.resize = Resize::Scale { factor: 0.5 };
            r
        };
        let apply = |colour: ColourPolicy| ConvertRequest {
            gain_map: Some(GainMapMode::Apply {
                headroom_stops: stops,
                signal: ColourSpaceRef::Rec2100Pq,
            }),
            hdr: Some(HdrWorking {
                reference_white_nits: WHITE,
                peak_nits: 10_000.0,
                limit: HdrLimit::Clip,
            }),
            ..half(colour)
        };
        let (src, _) = samples(apply(ColourPolicy::Preserve));
        let source = pq_nits(&src);
        let peak = WHITE * 2f32.powf(stops);
        let mut out = rows(&apply, &source, peak, WHITE, false);
        let (s, report) = samples(half(ColourPolicy::Master {
            headroom: false,
            peak: MasterPeak::Measured,
            ceiling: None,
            reach: MasterReach::Measured,
            look: RawLook::Colorimetric,
            float: MasterFloat::LinearPixlRgb,
            companion: None,
        }));
        out.push((
            format!("master v2 (peak {:.0})", master_peak(&report)),
            hue_shift(&source, &p3_nits(&s, WHITE), WHITE),
        ));
        print(&name, &out);
    }
}
