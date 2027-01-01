//! PIXL's gamut compression (Pass 80): one step from the master into the
//! output's primaries, along ICtCp's hue line, only as far as the picture
//! reaches past them. Measured on a picture with colours past Display P3:
//! the P3 photograph with its saturation at 2.5 times in the working space,
//! written as Rec.2100 PQ and read back through the master with its
//! headroom off (into Display P3).

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use std::path::PathBuf;

const WHITE: f32 = 203.0;
const GAMUT_ZONE_WIDTH: f64 = 0.2;

const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;
const PQ_PEAK_NITS: f32 = 10_000.0;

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
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    let out = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    (out, report)
}

/// `(reach, moved pixels)` from the `GamutCompression` node's report line.
fn gamut_stats(report: &ConvertGraphReport) -> Option<(f64, u64)> {
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "GamutCompression")
        .and_then(|n| n.detail.as_deref())?;
    let rest = detail.strip_prefix("reach ")?;
    let (reach, rest) = rest.split_once(", ")?;
    let moved = rest.strip_suffix(" pixels moved")?;
    Some((reach.parse().ok()?, moved.parse().ok()?))
}

/// `guarded` pixels from the `DisplayToneMap` node's report line.
fn display_guarded(report: &ConvertGraphReport) -> u64 {
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "DisplayToneMap")
        .and_then(|n| n.detail.as_deref())
        .expect("DisplayToneMap reports its output");
    detail
        .rsplit(", ")
        .next()
        .and_then(|s| s.strip_suffix(" guarded"))
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("no guarded count in {detail:?}"))
}

/// The measured peak, rounded to the tenth the report line states, in nits.
fn display_peak(report: &ConvertGraphReport) -> f32 {
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "DisplayToneMap")
        .and_then(|n| n.detail.as_deref())
        .expect("DisplayToneMap reports its output");
    detail
        .strip_prefix("from ")
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("no peak in {detail:?}"))
}

fn gamut_knee(reach: f64) -> f64 {
    if reach <= 1.0 {
        1.0
    } else {
        1.0 - GAMUT_ZONE_WIDTH * (1.0 - (-(reach - 1.0) / GAMUT_ZONE_WIDTH).exp())
    }
}

/// The `GamutCompression` reach was measured, so it is one of the histogram's
/// upper edges `2^(i/1024)`; the edges whose 3-decimal print is the report
/// line's (there can be two near 1, where the edges are closer than 0.001).
fn exact_reaches(rounded: f64) -> Vec<f64> {
    let want = format!("{rounded:.3}");
    let mut out: Vec<f64> = (1..=(6 * 1024))
        .map(|i| 2f64.powf(i as f64 / 1024.0))
        .filter(|r| format!("{r:.3}") == want)
        .collect();
    if out.is_empty() {
        out.push(rounded);
    }
    out
}

fn master(reach: MasterReach) -> ColourPolicy {
    ColourPolicy::Master {
        headroom: false,
        peak: MasterPeak::Measured,
        ceiling: None,
        reach,
        look: RawLook::Colorimetric,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    }
}

fn saturate(factor: f32) -> Option<Grade> {
    Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    saturation: factor,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    })
}

/// The P3 photograph at a quarter, its saturation at 2.5 times in the working
/// space, as a 16-bit Rec.2100 PQ PNG (white at 203): colours past P3,
/// nearly all of them below white.
fn saturated_pq() -> Vec<u8> {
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
    r.grade = saturate(2.5);
    match convert(r).unwrap().written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

/// PQ samples → linear Rec.2020 cd/m².
fn pq_nits(s: &[u16]) -> Vec<f32> {
    s.iter().map(|&v| pq_eotf(v as f32 / 65535.0)).collect()
}

/// Display P3 samples (the sRGB curve) → linear P3, 1.0 = white.
fn p3_linear(s: &[u16]) -> Vec<f32> {
    s.iter()
        .map(|&v| {
            let e = v as f32 / 65535.0;
            if e <= 0.04045 {
                e / 12.92
            } else {
                ((e + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect()
}

/// Linear Rec.2020 → linear P3 (the inverse of `to_rec2020`'s matrix from
/// code 12).
fn rec2020_to_p3(p: &[f32]) -> [f64; 3] {
    const M: [[f64; 3]; 3] = [
        [1.343_578_2, -0.282_179_7, -0.061_398_5],
        [-0.065_297_5, 1.075_788_3, -0.010_490_8],
        [0.002_821_8, -0.019_598_5, 1.016_776_7],
    ];
    let v = [p[0], p[1], p[2]].map(f64::from);
    [0, 1, 2].map(|r| M[r][0] * v[0] + M[r][1] * v[1] + M[r][2] * v[2])
}

fn invert3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let [[a, b, c], [d, e, f], [g, h, i]] = m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    [
        [
            (e * i - f * h) / det,
            (c * h - b * i) / det,
            (b * f - c * e) / det,
        ],
        [
            (f * g - d * i) / det,
            (a * i - c * g) / det,
            (c * d - a * f) / det,
        ],
        [
            (d * h - e * g) / det,
            (b * g - a * h) / det,
            (a * e - b * d) / det,
        ],
    ]
}

/// Linear P3 (1.0 = white) → linear Rec.2020 cd/m².
fn p3_nits(lin: &[f32]) -> Vec<f32> {
    const REC2020_TO_P3: [[f64; 3]; 3] = [
        [1.343_578_2, -0.282_179_7, -0.061_398_5],
        [-0.065_297_5, 1.075_788_3, -0.010_490_8],
        [0.002_821_8, -0.019_598_5, 1.016_776_7],
    ];
    let m = invert3(REC2020_TO_P3);
    let mut out = Vec::with_capacity(lin.len());
    for p in lin.as_chunks::<3>().0 {
        let v = [p[0], p[1], p[2]].map(f64::from);
        for r in m {
            out.push((r[0] * v[0] + r[1] * v[1] + r[2] * v[2]) as f32 * WHITE);
        }
    }
    out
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

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q) as usize]
}

/// Over the source's pixels past P3 (a channel below −0.2% of white there)
/// and below white: |Δ hue| in ICtCp (median, p95) from the source, and the
/// distinct colours the output keeps among them.
fn past_p3(source: &[f32], out: &[u16]) -> (usize, f64, f64, usize) {
    let lin = p3_linear(out);
    let shown = p3_nits(&lin);
    let mut shifts = Vec::new();
    let mut colours: Vec<&[u16]> = Vec::new();
    for ((s, o), q) in source
        .as_chunks::<3>()
        .0
        .iter()
        .zip(shown.as_chunks::<3>().0)
        .zip(out.as_chunks::<3>().0)
    {
        let y = 0.2627 * s[0] + 0.6780 * s[1] + 0.0593 * s[2];
        let p3 = rec2020_to_p3(s);
        if !(0.02 * WHITE..WHITE).contains(&y) || p3.iter().all(|&c| c >= -0.002 * f64::from(WHITE))
        {
            continue;
        }
        let (a, b) = (ictcp(s), ictcp(o));
        if b[1].hypot(b[2]) < 0.002 {
            continue;
        }
        let d = (b[2].atan2(b[1]) - a[2].atan2(a[1])).to_degrees();
        shifts.push(((d + 540.0) % 360.0 - 180.0).abs());
        colours.push(q);
    }
    let n = shifts.len();
    colours.sort();
    colours.dedup();
    (
        n,
        quantile(&mut shifts.clone(), 0.5),
        quantile(&mut shifts, 0.95),
        colours.len(),
    )
}

/// A Display P3 photograph (6000 × 4000) fits: the final guard finds
/// nothing, the reach is 1, and the render is the one with no compression,
/// byte for byte. (Its master is its plain conversion where Pass 75 holds
/// that, `tests/master.rs`.)
#[test]
fn a_photo_that_fits_is_left_byte_for_byte() {
    let base = |colour| {
        request(
            InputFormat::Jpeg,
            Source::Path(fixture("jpeg_test.jpeg")),
            colour,
        )
    };
    let (m, report) = samples(base(master(MasterReach::Measured)));
    let (none, _) = samples(base(master(MasterReach::Stated(1.0))));
    assert!(m == none, "the photograph moved");
    let gamut = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "GamutCompression")
        .expect("the measured gamut step ran");
    assert!(!gamut.exact, "a measured reach reads the whole picture");
    let (reach, moved) = gamut_stats(&report).expect("gamut report");
    assert!((reach - 1.0).abs() < 1e-3, "{reach}");
    assert_eq!(moved, 0, "the gamut step moved pixels");
    assert_eq!(display_guarded(&report), 0, "the final guard found nothing");
    assert!(
        !report
            .render
            .nodes
            .iter()
            .any(|n| n.kind == "GamutCompression")
            || gamut_stats(&report).is_some(),
        "the measured step reports its reach"
    );
    let (_, stated_report) = samples(base(master(MasterReach::Stated(1.0))));
    assert!(
        !stated_report
            .render
            .nodes
            .iter()
            .any(|n| n.kind == "GamutCompression"),
        "a stated reach of 1 is a wire"
    );
}

/// Colours past P3 are eased onto it along their hue lines: the hue moves
/// less than the clip's, more of the gradations survive, the colours far
/// inside keep their bits, and the reach and knee are reported. The table
/// on Pass 80: `cargo test --test gamut -- --nocapture`.
#[test]
fn colours_past_p3_keep_their_hue_and_their_gradations() {
    let png = saturated_pq();
    let base = |colour| request(InputFormat::Png, Source::Bytes(png.clone()), colour);
    let (src, _) = samples(ConvertRequest {
        hdr: Some(HdrWorking {
            reference_white_nits: WHITE,
            peak_nits: PQ_PEAK_NITS,
            limit: HdrLimit::Clip,
        }),
        grade: saturate(1.0),
        ..base(ColourPolicy::Preserve)
    });
    let source = pq_nits(&src);
    let (clip, _) = samples(base(master(MasterReach::Stated(1.0))));
    let (soft, report) = samples(base(master(MasterReach::Measured)));
    let (reach, moved) = gamut_stats(&report).expect("gamut report");
    let knee = gamut_knee(reach);
    println!("reach {reach:.3}, knee {knee:.3}, {moved} pixels moved");
    assert!(reach > 1.05, "{reach}");
    assert!((1.0 - GAMUT_ZONE_WIDTH..1.0).contains(&knee), "{knee}");
    assert!(moved > 0);
    let (n, clip_med, clip_p95, clip_colours) = past_p3(&source, &clip);
    let (_, med, p95, colours) = past_p3(&source, &soft);
    println!("| rendering | pixels | Δh median | Δh p95 | distinct colours |");
    println!("| clip | {n} | {clip_med:.2}° | {clip_p95:.2}° | {clip_colours} |");
    println!("| PIXL v2 | {n} | {med:.2}° | {p95:.2}° | {colours} |");
    assert!(n > 1000, "{n}");
    assert!(med < clip_med, "{med} against the clip's {clip_med}");
    assert!(p95 < clip_p95, "{p95} against the clip's {clip_p95}");
    assert!(colours >= clip_colours, "{colours} against {clip_colours}");
    // A pixel whose straight line to its neutral stays inside P3 by more
    // than half the knee is far below it: its bits are the clip's.
    let (clip_lin, knee) = (p3_linear(&clip), knee);
    let mut kept = 0;
    for ((a, b), l) in soft
        .as_chunks::<3>()
        .0
        .iter()
        .zip(clip.as_chunks::<3>().0)
        .zip(clip_lin.as_chunks::<3>().0)
    {
        let y = 0.228_975 * l[0] + 0.691_739 * l[1] + 0.079_287 * l[2];
        let r = l.iter().fold(0f32, |m, &c| {
            let up = if c > y { (c - y) / (1.0 - y) } else { 0.0 };
            let down = if c < y { (y - c) / y } else { 0.0 };
            m.max(up).max(down)
        });
        if y > 0.01 && y < 0.95 && f64::from(r) < 0.4 * knee {
            assert_eq!(a, b);
            kept += 1;
        }
    }
    assert!(kept > soft.len() / 3 / 8, "{kept}");
}

/// Pass 88: a bright colour well inside P3 keeps its bits, even near white,
/// in a picture that reaches far past P3. v1 measured a pixel's reach
/// against the cube's top as well as its sides, so a bright, moderately
/// saturated colour whose hue line met the top just past it was eased
/// toward its neutral; the hold already keeps every channel within white.
#[test]
fn bright_colours_inside_the_gamut_keep_their_bits() {
    let png = saturated_pq();
    let base = |colour| request(InputFormat::Png, Source::Bytes(png.clone()), colour);
    let (clip, _) = samples(base(master(MasterReach::Stated(1.0))));
    let (soft, report) = samples(base(master(MasterReach::Measured)));
    let (reach, moved) = gamut_stats(&report).expect("gamut report");
    assert!(reach > 1.05 && moved > 0, "{reach} {moved}");
    let (clip_lin, knee) = (p3_linear(&clip), gamut_knee(reach));
    let (mut bright, mut near_top) = (0, 0);
    for ((a, b), l) in soft
        .as_chunks::<3>()
        .0
        .iter()
        .zip(clip.as_chunks::<3>().0)
        .zip(clip_lin.as_chunks::<3>().0)
    {
        let y = 0.228_975 * l[0] + 0.691_739 * l[1] + 0.079_287 * l[2];
        let down = l
            .iter()
            .fold(0f32, |m, &c| if c < y { m.max((y - c) / y) } else { m });
        let up = l.iter().fold(
            0f32,
            |m, &c| if c > y { m.max((c - y) / (1.0 - y)) } else { m },
        );
        if y > 0.5 && y < 0.98 && f64::from(down) < 0.4 * knee {
            assert_eq!(a, b, "a bright colour inside P3 moved: {l:?}");
            bright += 1;
            if f64::from(up) > knee {
                near_top += 1;
            }
        }
    }
    println!("bright inside P3: {bright}, of them near the top: {near_top}");
    assert!(bright > 1000 && near_top > 100, "{bright} {near_top}");
}

/// The same at any thread count, and a region with the preview's peak and
/// reach stated is the full render cut.
#[test]
fn the_compression_is_the_same_at_any_thread_count_and_in_a_region() {
    let png = saturated_pq();
    let base = |colour, threads| ConvertRequest {
        threads,
        ..request(InputFormat::Png, Source::Bytes(png.clone()), colour)
    };
    let (one, report) = samples(base(master(MasterReach::Measured), 1));
    let (seven, _) = samples(base(master(MasterReach::Measured), 7));
    assert!(one == seven);
    let (rounded, moved) = gamut_stats(&report).expect("gamut report");
    assert!(rounded > 1.0 && moved > 0, "{rounded} {moved}");
    // The report prints three decimals; near 1 two adjacent histogram bins
    // round to the same text, so state each and keep the one that is the
    // measured render.
    let mut best: Option<(u16, f64)> = None;
    for candidate in exact_reaches(rounded) {
        let stated = ColourPolicy::Master {
            headroom: false,
            peak: MasterPeak::Measured,
            ceiling: None,
            reach: MasterReach::Stated(candidate as f32),
            look: RawLook::Colorimetric,
            float: MasterFloat::LinearPixlRgb,
            companion: None,
        };
        let (again, _) = samples(base(stated, 8));
        let worst = again
            .iter()
            .zip(&one)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        if best.is_none_or(|(w, _)| worst < w) {
            best = Some((worst, candidate));
        }
        if worst == 0 {
            break;
        }
    }
    let (worst, reach) = best.expect("a reach candidate");
    assert!(
        worst <= 1,
        "a stated reach moved the render by {worst} code(s)"
    );
    let peak = display_peak(&report);
    let stated = ColourPolicy::Master {
        headroom: false,
        peak: MasterPeak::Nits(peak),
        ceiling: None,
        reach: MasterReach::Stated(reach as f32),
        look: RawLook::Colorimetric,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    };
    let (full, _) = samples(base(stated.clone(), 8));
    let info = probe(Source::Bytes(png.clone())).unwrap();
    let (w, h) = (info.width as usize, info.height as usize);
    let (x, y, rw, rh) = (w / 3, h / 4, w / 3, h / 2);
    let (cut, _) = samples(ConvertRequest {
        region: Some(Region {
            x: x as u32,
            y: y as u32,
            width: rw as u32,
            height: rh as u32,
            margin: 0,
        }),
        ..base(stated, 8)
    });
    for row in 0..rh {
        let full_row = &full[((y + row) * w + x) * 3..((y + row) * w + x + rw) * 3];
        assert_eq!(
            &cut[row * rw * 3..(row + 1) * rw * 3],
            full_row,
            "row {row}"
        );
    }
}
