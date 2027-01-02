//! The master (Pass 75): one built-in path from any source to an HDR or an
//! SDR output, for callers who want the engine's own answers instead of
//! every knob.
//!
//! Every source enters one master: linear light in the working space's
//! primaries, `1.0` = [`WHITE_NITS`]. Nothing clamps it between steps. At
//! the egress the picture's highlight peak is measured (or stated), and the
//! output is made from it: with `headroom` off, the display tone map rolls
//! whatever is above white into SDR; with it on, the master is held to the
//! ceiling and written as PQ, or as an SDR base and a gain map.
//!
//! **Every built-in number is in this file**, and the report states each one
//! it used. The explicit policies (`Preserve` with `hdr`, `ToneMap`,
//! `Expand`, `sdr`, `GainMapEncode`) stay as the lower layer, and the master
//! refuses them beside it.

use crate::color::{ColourSpaceRef, HdrLimit, hdr, pixlrgb};

// ── The built-in numbers ────────────────────────────────────────────────────

/// The luminance the master's `1.0` stands for: BT.2408's HDR reference
/// white, in cd/m².
pub const WHITE_NITS: f32 = 203.0;

/// The share of pixels, in thousandths, at or below the measured highlight
/// peak (99.9 %, nearest rank).
pub const PEAK_PERCENTILE: u64 = 999;

/// The same, for the measured gamut reach.
pub const REACH_PERCENTILE: u64 = 999;

/// The most the master holds, in cd/m²: PQ's top. A ceiling is at most this.
pub const MAX_NITS: f32 = hdr::PQ_PEAK_NITS;

/// What the display tone map rolls off (v2; half was chosen after
/// looking at none, half and all on the Mac, 2026-10-03): `n = Y +
/// ROLL_OFF_MIX × (max(R, G, B, Y) − Y)`, `Y` the luminance and `R, G, B`
/// the channels in the output's primaries. Every channel is then scaled by
/// `limit(n)/n`. At 0 it is v1, the luminance alone: a highlight as bright
/// as white keeps no colour. At 1 it is the largest channel, as
/// `ToneMapMode::MaxRgb`: the most colour, the darkest highlights. A grey
/// or white pixel has `n = Y` at any mix (to `f32`'s rounding), so it rolls
/// off as in v1. The ceiling (headroom on) rolls off the same mix, in
/// Rec.2020's primaries.
pub const ROLL_OFF_MIX: f32 = 0.5;

/// The top of the scale the effects read a tone on in the master (Pass 77,
/// decided): BT.2408's reference HDR display. Grain, clarity's
/// midtone weight, the colour wheels' ranges, the vignette's highlight
/// protection and the Screen, Overlay, HardLight and SoftLight blends read
/// a pixel's luminance on PQ's scale divided by PQ of this, so white sits
/// at 0.77 of it. One scale for every picture, preview and region, whatever
/// the headroom flag says.
pub const EFFECTS_PEAK_NITS: f32 = 1000.0;

/// The path to white: how gently a bright saturated
/// colour gives up its saturation as its luminance nears the target. A
/// colour's room toward the target's boundary starts to be taken back at
/// `1 − PATH_TO_WHITE × w` of it, `w` rising from 0 at the roll-off's knee
/// to 1 at the target ([`hold`]).
pub const PATH_TO_WHITE: f32 = 0.2;

/// The soft zone's width (Pass 80): how far below the target's boundary the
/// most saturated colours start to be eased, as a share of the way from
/// neutral to the boundary, once the picture reaches far outside it
/// ([`gamut_knee`]). Final: renders at 0, 10, 20 and 30% showed no visible
/// difference in colour.
pub const GAMUT_ZONE_WIDTH: f64 = 0.2;

/// The compression's curve above the knee: ACES 1.3's Reference Gamut
/// Compression's power (its "parabolic" curve, `p` = 1.2), here on ICtCp's
/// chroma along the hue line rather than per channel.
pub const GAMUT_POWER: f64 = 1.2;

/// How far past the target's cube a channel may lie and still count as in
/// it, as a share of the cube's top: 2^−17, half a 16-bit code. An sRGB or
/// P3 colour moved through the working space comes back within `f32`'s
/// rounding (about 1e-7) of its own cube, so a photograph that fits is
/// seen to fit, and the output's own clip takes what is left.
pub const FIT_TOLERANCE: f64 = 1.0 / 131_072.0;

/// The largest reach the histogram tells apart: 2^6. A colour further out
/// counts as this far, and the compression then clips what lies past it.
const REACH_TOP_STOPS: f64 = 6.0;

/// The master's primaries, CIE xy (red, green, blue), with D65 white: the
/// working space's, linear PixlRGB (Pass 78, by choice). They are
/// named once, in [`pixlrgb::PRIMARIES_XY`]; green and blue lie outside the
/// diagram, so nothing in the master may take a channel's primary for a
/// real colour.
pub(crate) const PRIMARIES_XY: [[f64; 2]; 3] = pixlrgb::PRIMARIES_XY;

/// Rec.2020's primaries: what a PQ output states (CICP 9), and so what
/// [`into_rec2020`] moves the master into; the ceiling is held, and every
/// HDR output's light level measured, in them. A float output keeps the
/// working space's (linear PixlRGB).
const REC2020_XY: [[f64; 2]; 3] = pixlrgb::REC2020_XY;

/// The master's luminance weights: the Y row of its RGB → XYZ.
pub(crate) fn luma_weights() -> [f32; 3] {
    let m = hdr::rgb_to_xyz(PRIMARIES_XY);
    [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32]
}

/// The space of every SDR output and of a gain map's base: Display P3, with
/// its ICC profile. The gamut compression brings the master's colours
/// toward it first ([`compress_gamut`]); the egress clips what remains.
pub(crate) fn sdr_space() -> ColourSpaceRef {
    ColourSpaceRef::DisplayP3
}

// ── What the master writes ─────────────────────────────────────────────────

// ── The peak ────────────────────────────────────────────────────────────────

/// The peak histogram's bins: 1/1024 stop each, from 2^−8 of white (about
/// 0.8 cd/m²; everything darker shares the first) to [`MAX_NITS`].
pub(crate) const BINS_PER_STOP: f64 = 1024.0;
pub(crate) const LOWEST_STOP: f64 = -8.0;

pub(crate) fn bin_count() -> usize {
    (((MAX_NITS / WHITE_NITS) as f64).log2() - LOWEST_STOP)
        .mul_add(BINS_PER_STOP, 0.0)
        .ceil() as usize
}

/// The bin of a luminance (1.0 = white): bin `i` holds `(2^(L + i/B),
/// 2^(L + (i + 1)/B)]`, so white is exactly an upper edge. Zero, negatives
/// and NaN go to the first bin, anything past the top to the last.
fn bin_of(y: f32, bins: usize) -> usize {
    if y.is_nan() || y <= 0.0 {
        return 0;
    }
    let i = (((y as f64).log2() - LOWEST_STOP) * BINS_PER_STOP).ceil() - 1.0;
    i.clamp(0.0, (bins - 1) as f64) as usize
}

/// The upper edge of bin `i`, relative to white.
pub(crate) fn upper_edge(i: usize) -> f32 {
    2f64.powf(LOWEST_STOP + (i + 1) as f64 / BINS_PER_STOP) as f32
}

/// The highlight peak of a master buffer (`1.0` = white, `ch` colour
/// channels), relative to white: the luminance at or below which
/// [`PEAK_PERCENTILE`] of the pixels lie (nearest rank), rounded up to its
/// bin's upper edge. Pixels whose `alpha` is 0 show nothing and are left
/// out; `None` when every pixel is. Counted per run into integer bins, so
/// the same whatever the thread count.
pub(crate) fn measure_peak(
    buf: &[f32],
    ch: usize,
    alpha: Option<&[f32]>,
    threads: usize,
) -> Option<f32> {
    let weights = luma_weights();
    let bins = bin_count();
    let pixels = buf.len() / ch.max(1);
    let runs = crate::par::map_ranges(pixels, threads, |first, count| {
        let mut h = vec![0u32; bins];
        for p in first..first + count {
            if alpha.is_some_and(|a| a[p] <= 0.0) {
                continue;
            }
            let px = &buf[p * ch..p * ch + ch];
            let y = if ch == 3 {
                weights[0] * px[0] + weights[1] * px[1] + weights[2] * px[2]
            } else {
                px[0]
            };
            h[bin_of(y, bins)] += 1;
        }
        h
    });
    let mut total = vec![0u64; bins];
    for h in runs {
        for (t, c) in total.iter_mut().zip(h) {
            *t += u64::from(c);
        }
    }
    nearest_rank(&total, PEAK_PERCENTILE).map(upper_edge)
}

/// The bin holding a histogram's `per_mille` percentile by nearest rank (the
/// smallest bin with at least that many at or below it), or `None` for an
/// empty histogram. What [`measure_peak`] and [`measure_reach`] read their
/// counts by, on the CPU or from the GPU's bins.
pub(crate) fn nearest_rank(total: &[u64], per_mille: u64) -> Option<usize> {
    let n: u64 = total.iter().sum();
    if n == 0 {
        return None;
    }
    let rank = (n * per_mille).div_ceil(1000).max(1);
    let mut seen = 0u64;
    for (i, c) in total.iter().enumerate() {
        seen += c;
        if seen >= rank {
            return Some(i);
        }
    }
    Some(total.len() - 1)
}

/// Whether a peak (1.0 = white) lies above white: past the first bin above
/// it, so a white the ingest brought in an ulp high rolls nothing off.
pub(crate) fn above_white(peak: f32) -> bool {
    peak > upper_edge(((0.0 - LOWEST_STOP) * BINS_PER_STOP) as usize)
}

// ── The limits ──────────────────────────────────────────────────────────────

/// The display tone map v0, as a limit in cd/m²: BT.2390's roll-off from
/// `peak_nits` down to white, with its own knee
/// (`hdr::largest_rolloff_knee`), per channel. `None` when the peak is not
/// above white: the picture is then left as it is, and the SDR space's own
/// clip is all that happens to it (so an unedited photograph is its plain
/// conversion, sample for sample).
pub(crate) fn display_tone_map(peak_nits: f32) -> Option<hdr::Limit> {
    above_white(peak_nits / WHITE_NITS).then(|| {
        hdr::Limit::new(
            HdrLimit::Rolloff {
                knee_nits: hdr::largest_rolloff_knee(WHITE_NITS, peak_nits),
                source_max_nits: peak_nits,
            },
            WHITE_NITS,
        )
    })
}

/// The ceiling in cd/m²: the stated one, or the picture's own peak (white
/// when the peak lies below it).
pub(crate) fn ceiling_nits(ceiling: Ceiling, peak_nits: f32) -> f32 {
    match ceiling {
        Ceiling::Peak => peak_nits.max(WHITE_NITS),
        Ceiling::Nits(n) => n,
        Ceiling::Display {
            white_nits,
            peak_nits,
        } => WHITE_NITS * (peak_nits / white_nits),
    }
}

/// The limit a ceiling holds the master to: BT.2390's roll-off from the
/// peak when the peak lies above the ceiling, a clip at it otherwise.
pub(crate) fn ceiling_limit(peak_nits: f32, ceiling_nits: f32) -> hdr::Limit {
    if above_white(peak_nits / ceiling_nits) {
        hdr::Limit::new(
            HdrLimit::Rolloff {
                knee_nits: hdr::largest_rolloff_knee(ceiling_nits, peak_nits),
                source_max_nits: peak_nits,
            },
            ceiling_nits,
        )
    } else {
        hdr::Limit::clip(ceiling_nits)
    }
}

/// A master buffer (`1.0` = white, `ch` channels) held to a limit in cd/m²,
/// in place: the display tone map v2 (to white, in the SDR space's
/// primaries) and the ceiling (in Rec.2020's, what an HDR output states).
/// Returns the samples it changed (every channel of a pixel it moved). Per
/// pixel, with `Y` the master's luminance, `o` its channels in the output's
/// primaries and `T` the limit's peak:
///
/// ```text
/// n   = Y + ROLL_OFF_MIX × (max(o, Y) − Y)   what is rolled off
/// s   = limit(n)/n                    BT.2390's roll-off, or a clip
/// Y'  = Y × s
/// v'  = v × s                         every channel alike
/// (I, Ct, Cp) = ICtCp(v')             BT.2100
/// c(k) = the colour (I, k·Ct, k·Cp), scaled to the luminance Y'
///                                     the hue's path to the neutral at Y'
/// c_b = the k where c(k)'s largest channel, in the output's primaries, is T
/// r   = 1 / c_b                       how far toward the boundary, 1 on it
/// κ   = 1 − PATH_TO_WHITE × smoothstep(knee, T, Y')
/// r'  = r                             r ≤ κ: v' itself
///     = κ + (1 − κ)(1 − e^(−(r − κ)/(1 − κ)))   above, toward 1 (κ = 1: 1)
/// v'' = c(r'/r)                       toward white, hue and luminance kept
/// ```
///
/// So nothing ends above `T` in the output's primaries, and as `Y'` nears
/// `T` the room closes and colours go to white — gently, from the knee up —
/// along ICtCp's constant-hue line rather than a straight line in light:
/// adding white to a colour turns its hue as the eye sees it (red's by 24°
/// in ICtCp on the way to white, blue's by 10°; Pass 77). The line is taken
/// at the colour's own intensity and each point of it scaled to `Y'`
/// (which moves ICtCp's hue by at most about 2°, as any change of
/// brightness does): at a constant intensity a saturated colour, brighter
/// to the eye than white at its luminance, would have no room and go to
/// white whole (twenty times the pixels on the lifted photograph). A pixel below
/// the knee with every channel within `T` keeps its bits; one with a
/// channel past `T` is brought onto the boundary instead of being clipped.
/// The ICtCp path is looked at only for a pixel whose straight-line room
/// ratio passes `κ / 2`. A channel below 0 (a colour outside the
/// primaries) is left for the output to map, and so is a pixel with no
/// luminance. Grey is its one sample through the limit.
pub(crate) fn hold(
    buf: &mut [f32],
    ch: usize,
    limit: &hdr::Limit,
    out: [[f64; 2]; 3],
    threads: usize,
) -> u64 {
    if ch != 3 {
        return crate::par::map_runs(buf, 1, threads, |_, run| {
            let mut changed = 0u64;
            for v in run.iter_mut() {
                let (o, hit) = limit.apply(*v * WHITE_NITS);
                if hit {
                    *v = o / WHITE_NITS;
                    changed += 1;
                }
            }
            changed
        })
        .into_iter()
        .sum();
    }
    let t = limit.peak() / WHITE_NITS;
    let knee = match limit.named() {
        HdrLimit::Rolloff { knee_nits, .. } => knee_nits / WHITE_NITS,
        HdrLimit::Clip => t,
    };
    let luma = luma_weights();
    let to_out = primaries_matrix(PRIMARIES_XY, out);
    let path = Ictcp::new(to_out, t);
    let to_out = to_out.map(|m| m.map(|row| row.map(|x| x as f32)));
    crate::par::map_runs(buf, 3, threads, |_, run| {
        let mut changed = 0u64;
        for px in run.as_chunks_mut::<3>().0 {
            let y = luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
            // No luminance (or not a number): nothing to scale by.
            if y.is_nan() || y <= 0.0 {
                continue;
            }
            // What is rolled off: luminance mixed with the largest channel
            // in the output's primaries (v2).
            let o0 = match &to_out {
                Some(m) => [0, 1, 2].map(|r| m[r][0] * px[0] + m[r][1] * px[1] + m[r][2] * px[2]),
                None => [px[0], px[1], px[2]],
            };
            let n = y + ROLL_OFF_MIX * (o0[0].max(o0[1]).max(o0[2]).max(y) - y);
            let (n_nits, hit) = limit.apply(n * WHITE_NITS);
            let s = if hit { n_nits / WHITE_NITS / n } else { 1.0 };
            let y1 = y * s;
            if y1 >= t {
                px.fill(t);
                changed += 3;
                continue;
            }
            let v = [px[0] * s, px[1] * s, px[2] * s];
            let o = match &to_out {
                Some(m) => [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]),
                None => v,
            };
            let room = t - y1;
            let r_line = o.iter().fold(0f32, |a, &c| a.max((c - y1) / room));
            let w = if knee < t {
                smoothstep(knee, t, y1)
            } else {
                0.0
            };
            let kappa = 1.0 - PATH_TO_WHITE * w;
            let moved = if r_line > 0.5 * kappa {
                path.hold(v, f64::from(kappa))
            } else {
                None
            };
            if let Some(held) = moved {
                // Within `T` in the output's primaries but for `f32`'s last
                // bit, which a ceiling must not pass.
                let held = match to_out {
                    None => held.map(|c| c.min(t)),
                    Some(_) => held,
                };
                px.copy_from_slice(&held);
                changed += 3;
            } else if hit {
                px.copy_from_slice(&v);
                changed += 3;
            }
        }
        changed
    })
    .into_iter()
    .sum()
}

/// ICtCp (ITU-R BT.2100) for the master's path to white, in `f64`.
struct Ictcp {
    /// The master's primaries → Rec.2020 (ICtCp's RGB), and back.
    to_2020: Option<hdr::Mat3>,
    from_2020: Option<hdr::Mat3>,
    /// The master's primaries → the output's.
    to_out: Option<hdr::Mat3>,
    /// Rec.2020 → LMS, ICtCp's L′M′S′ → ICtCp, and both inverses.
    lms: hdr::Mat3,
    lms_inv: hdr::Mat3,
    ipt: hdr::Mat3,
    ipt_inv: hdr::Mat3,
    /// The limit's peak (`1.0` = white).
    t: f64,
    /// The master's luminance weights.
    luma: [f64; 3],
}

/// BT.2100's ICtCp matrices, in units of 1/4096.
pub(crate) const ICTCP_LMS: [[f64; 3]; 3] = [
    [1688.0, 2146.0, 262.0],
    [683.0, 2951.0, 462.0],
    [99.0, 309.0, 3688.0],
];
pub(crate) const ICTCP_IPT: [[f64; 3]; 3] = [
    [2048.0, 2048.0, 0.0],
    [6610.0, -13613.0, 7003.0],
    [17933.0, -17390.0, -543.0],
];

/// The PQ inverse EOTF and EOTF in `f64` (cd/m² ↔ signal).
pub(crate) fn pq_signal(nits: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 4096.0 * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 4096.0 * 32.0;
    const C3: f64 = 2392.0 / 4096.0 * 32.0;
    let y = (nits.max(0.0) / 10_000.0).powf(M1);
    ((C1 + C2 * y) / (1.0 + C3 * y)).powf(M2)
}

pub(crate) fn pq_nits(e: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 4096.0 * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 4096.0 * 32.0;
    const C3: f64 = 2392.0 / 4096.0 * 32.0;
    let p = e.max(0.0).powf(1.0 / M2);
    10_000.0 * ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)
}

pub(crate) fn apply3(m: &hdr::Mat3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

/// Where `f` (the largest channel's excess over `T` along the path) crosses
/// 0 in `(0, reach)`, given `f(0) = f0 ≤ 0` and `f(reach) = f1 > 0`: the end
/// of the final bracket that lies within `T`, so nothing found is past it.
/// The Illinois method (regula falsi, halving the value kept at an end that
/// stays put twice) down to a bracket `reach / 2²⁴` wide, the width of the
/// bisection it replaced (Pass 77: 5.7 evaluations a pixel on the 24 MP
/// photograph lifted a stop, where the bisection took 24, and the hold went
/// from 4.6 s to 1.8 s). Stopping as well once `f` is near 0 saves a
/// sixth of the evaluations at `T / 2²⁶` and is unsafe when looser: where
/// the path runs nearly along the boundary, `T / 2²⁰` left colours six
/// 16-bit codes from it.
fn boundary(reach: f64, f0: f64, f1: f64, mut f: impl FnMut(f64) -> f64) -> f64 {
    let (mut lo, mut f_lo, mut hi, mut f_hi) = (0.0f64, f0, reach, f1);
    let width = reach / f64::from(1u32 << 24);
    let mut side = 0i8;
    for _ in 0..BOUNDARY_EVALUATIONS {
        if hi - lo <= width {
            break;
        }
        let mut k = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
        if !(k > lo && k < hi) {
            k = 0.5 * (lo + hi);
        }
        let v = f(k);
        if v <= 0.0 {
            lo = k;
            f_lo = v;
            if side < 0 {
                f_hi *= 0.5;
            }
            side = -1;
        } else {
            hi = k;
            f_hi = v;
            if side > 0 {
                f_lo *= 0.5;
            }
            side = 1;
        }
    }
    lo
}

/// The most evaluations [`boundary`] makes: a bisection to its width takes
/// 24, and the Illinois method never needs more than a few times that.
const BOUNDARY_EVALUATIONS: usize = 96;

impl Ictcp {
    fn new(to_out: Option<hdr::Mat3>, t: f32) -> Ictcp {
        let scale = |m: [[f64; 3]; 3]| m.map(|row| row.map(|x| x / 4096.0));
        let (lms, ipt) = (scale(ICTCP_LMS), scale(ICTCP_IPT));
        let to_2020 = primaries_matrix(PRIMARIES_XY, REC2020_XY);
        Ictcp {
            to_2020,
            from_2020: to_2020.map(|m| hdr::invert(&m)),
            to_out,
            lms,
            lms_inv: hdr::invert(&lms),
            ipt,
            ipt_inv: hdr::invert(&ipt),
            t: f64::from(t),
            luma: luma_weights().map(f64::from),
        }
    }

    /// The master's colour (`1.0` = white) → ICtCp.
    fn forward(&self, v: [f64; 3]) -> [f64; 3] {
        let rgb = self.to_2020.as_ref().map_or(v, |m| apply3(m, v));
        let lms = apply3(&self.lms, rgb.map(|c| c * f64::from(WHITE_NITS)));
        apply3(&self.ipt, lms.map(pq_signal))
    }

    /// ICtCp → the master's colour.
    fn back(&self, ipt: [f64; 3]) -> [f64; 3] {
        let lms = apply3(&self.ipt_inv, ipt).map(pq_nits);
        let rgb = apply3(&self.lms_inv, lms).map(|c| c / f64::from(WHITE_NITS));
        self.from_2020.as_ref().map_or(rgb, |m| apply3(m, rgb))
    }

    /// A master colour's luminance.
    fn y(&self, c: [f64; 3]) -> f64 {
        self.luma[0] * c[0] + self.luma[1] * c[1] + self.luma[2] * c[2]
    }

    /// The path from `v` to the neutral: `c(k)`, the colour of `v`'s
    /// intensity with its ICtCp chroma times `k`, scaled to `v`'s luminance
    /// (`c(1)` is `v`, `c(0)` the neutral). Past every colour (no
    /// luminance) it is infinite, so a search treats it as outside.
    fn path(&self, v: [f64; 3]) -> impl Fn(f64) -> [f64; 3] + '_ {
        let y1 = self.y(v);
        let [i, ct, cp] = self.forward(v);
        move |k: f64| {
            let c = self.back([i, k * ct, k * cp]);
            let yc = self.y(c);
            if yc > 0.0 {
                c.map(|x| x * y1 / yc)
            } else {
                [f64::INFINITY; 3]
            }
        }
    }

    /// The largest channel of a master colour in the output's primaries.
    fn top(&self, v: [f64; 3]) -> f64 {
        let o = self.to_out.as_ref().map_or(v, |m| apply3(m, v));
        o[0].max(o[1]).max(o[2])
    }

    /// How far a master colour lies outside the output's cube `[0, T]`, in
    /// the output's primaries: the largest of the excess over `T` and the
    /// depth below 0, less [`FIT_TOLERANCE`] of `T`. At most 0 inside it
    /// (within the tolerance), above 0 outside; infinite where the path has
    /// no luminance.
    fn outside(&self, v: [f64; 3]) -> f64 {
        let o = self.to_out.as_ref().map_or(v, |m| apply3(m, v));
        let (hi, lo) = (o[0].max(o[1]).max(o[2]), o[0].min(o[1]).min(o[2]));
        (hi - self.t).max(-lo) - FIT_TOLERANCE * self.t
    }

    /// How far a master colour lies below the output's cube's sides, in
    /// the output's primaries: the depth of its lowest channel below 0, less
    /// [`FIT_TOLERANCE`] of `T`. At most 0 within the primaries, above 0 for
    /// a colour outside them; infinite where the path has no luminance.
    fn below(&self, v: [f64; 3]) -> f64 {
        let o = self.to_out.as_ref().map_or(v, |m| apply3(m, v));
        -o[0].min(o[1]).min(o[2]) - FIT_TOLERANCE * self.t
    }

    /// A pixel's reach (Pass 80; v2, Pass 88): `r` = 1 / `c_b`, `c_b` the
    /// `k` where its path `c(k)` ([`Ictcp::path`]) leaves the output's
    /// primaries (a channel goes below 0); 1 on the boundary, above 1
    /// outside. The cube's top is not a side: the hold before it keeps every
    /// channel within `T`, and a bright colour well inside the gamut would
    /// otherwise count as near the boundary because its path meets the top. `None` for a pixel with no luminance or at
    /// or above `T` (its neutral is not inside), and for one whose `r` is at
    /// most `floor`, which is all a caller needs to know of it: an inside
    /// pixel is searched only from `k` = 1 to `1 / floor`.
    fn reach(&self, v: [f64; 3], floor: f64) -> Option<f64> {
        let y1 = self.y(v);
        if !(y1 > 0.0 && y1 < self.t) {
            return None;
        }
        let here = self.below(v);
        // Pass 124 (P1): an inside pixel at a floor of 1 or more has no
        // reach to find, so it returns before its path is made (a matrix,
        // three PQ signals and six powers, unread on this path). `path` has
        // no side effects: every value on every other path is as before.
        // A NaN reads as inside, as it always did.
        let outside = here > 0.0;
        if !outside && floor >= 1.0 {
            return None;
        }
        let at = self.path(v);
        let f = |k: f64| self.below(at(k));
        let c_b = if outside {
            // Outside: the neutral at `y1` (k = 0) lies inside.
            let f0 = f(0.0);
            if f0 > 0.0 {
                return None;
            }
            boundary(1.0, f0, here, f)
        } else {
            let reach = 1.0 / floor;
            let past = f(reach);
            if past <= 0.0 {
                return None;
            }
            1.0 + boundary(reach - 1.0, here, past, |k| f(1.0 + k))
        };
        let r = if c_b > 0.0 { 1.0 / c_b } else { f64::INFINITY };
        (r > floor).then_some(r)
    }

    /// The path to white for one pixel `v` at a knee `κ`: `None` when it
    /// stays as it is (its room ratio is at most `κ`), else the colour.
    fn hold(&self, v: [f32; 3], kappa: f64) -> Option<[f32; 3]> {
        let v = v.map(f64::from);
        let y1 = self.y(v);
        let at = self.path(v);
        let reach = 1.0 / kappa;
        let top = self.top(at(reach));
        if top <= self.t {
            return None;
        }
        // The boundary along the path: the neutral at `y1` (k = 0) lies
        // within it, c(reach) past it.
        let c_b = boundary(reach, y1 - self.t, top - self.t, |k| {
            self.top(at(k)) - self.t
        });
        let r = if c_b > 0.0 { 1.0 / c_b } else { f64::INFINITY };
        let r1 = if kappa < 1.0 {
            kappa + (1.0 - kappa) * (1.0 - (-(r - kappa) / (1.0 - kappa)).exp())
        } else {
            1.0
        };
        Some(at(r1 * c_b).map(|c| c as f32))
    }
}

/// The ICtCp path toward `out`'s primaries at a top `t` as the GPU reads it
/// (`master.wgsl`'s `ic_*`): [`Ictcp`]'s seven matrices by rows (to
/// Rec.2020, from it, to the output's primaries, LMS, LMS⁻¹, IPT, IPT⁻¹; an
/// identity where the CPU has none), `t`, the master's luma, and 1 when the
/// output's primaries are the master's.
pub(crate) fn ictcp_words(out: [[f64; 2]; 3], t: f32) -> Vec<f32> {
    const IDENTITY: hdr::Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let ic = Ictcp::new(primaries_matrix(PRIMARIES_XY, out), t);
    let mut w: Vec<f32> = [
        ic.to_2020.unwrap_or(IDENTITY),
        ic.from_2020.unwrap_or(IDENTITY),
        ic.to_out.unwrap_or(IDENTITY),
        ic.lms,
        ic.lms_inv,
        ic.ipt,
        ic.ipt_inv,
    ]
    .iter()
    .flatten()
    .flatten()
    .map(|&v| v as f32)
    .collect();
    w.push(t);
    w.extend(ic.luma.map(|v| v as f32));
    w.push(f32::from(u8::from(ic.to_out.is_none())));
    w
}

/// [`hold`] for the SDR output: the display tone map v2, to white in the
/// SDR space's primaries.
pub(crate) fn hold_to_white(buf: &mut [f32], ch: usize, limit: &hdr::Limit, threads: usize) -> u64 {
    let out = hdr::primaries_of_space(&sdr_space()).unwrap_or(REC2020_XY);
    hold(buf, ch, limit, out, threads)
}

/// [`hold`] for an HDR output: the ceiling, in Rec.2020's primaries.
pub(crate) fn hold_to_ceiling(
    buf: &mut [f32],
    ch: usize,
    limit: &hdr::Limit,
    threads: usize,
) -> u64 {
    hold(buf, ch, limit, REC2020_XY, threads)
}

// ── The gamut compression (Pass 80) ────────────────────────────────────────

/// Where a reach `R` puts the soft zone's knee, for a zone width `w`:
///
/// ```text
/// k(R) = 1                              R ≤ 1 (or w = 0)
///      = 1 − w (1 − e^(−(R − 1)/w))     above
/// ```
///
/// So the knee leaves 1 as fast as the reach does (`k ≈ 2 − R` just past
/// 1, the zone `[2 − R, R]` folding onto `[2 − R, 1]`) and settles at
/// `1 − w` as the reach grows: smooth in `R`, so a picture whose colours
/// reach a little further moves a little more.
pub fn gamut_knee(reach: f64, w: f64) -> f64 {
    if reach <= 1.0 || w <= 0.0 {
        1.0
    } else {
        1.0 - w * (1.0 - (-(reach - 1.0) / w).exp())
    }
}

/// The compression for one picture, from its reach `R` and the knee
/// `k = k(R)`: `r ↦ r'`, every pixel's reach mapped by
///
/// ```text
/// r' = r                                       r ≤ k   (bit for bit)
///    = min(1, k + s · x / (1 + x^p)^(1/p))      above, x = (r − k)/s
/// s  = (R − k) / (((1 − k)/(R − k))^(−p) − 1)^(1/p)
/// ```
///
/// with `p` = [`GAMUT_POWER`]: ACES RGC's curve, slope 1 at the knee and
/// `R` landing on 1, the boundary; the 0.1% of pixels past `R` are taken
/// onto the boundary. With `k` = 1 (a zone of width 0) it is the hue-kept
/// clip `r' = min(r, 1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Compression {
    pub reach: f64,
    pub knee: f64,
    pub(crate) scale: f64,
}

impl Compression {
    /// `None` when the reach is at most 1: the picture fits, nothing moves.
    pub(crate) fn new(reach: f64, width: f64) -> Option<Compression> {
        if reach.is_nan() || reach <= 1.0 {
            return None;
        }
        let knee = gamut_knee(reach, width);
        let scale = if knee < 1.0 {
            let p = GAMUT_POWER;
            (reach - knee) / (((1.0 - knee) / (reach - knee)).powf(-p) - 1.0).powf(1.0 / p)
        } else {
            0.0
        };
        Some(Compression { reach, knee, scale })
    }

    fn map(&self, r: f64) -> f64 {
        if r <= self.knee {
            return r;
        }
        if self.scale <= 0.0 {
            return r.min(1.0);
        }
        let p = GAMUT_POWER;
        let x = (r - self.knee) / self.scale;
        (self.knee + self.scale * x / (1.0 + x.powf(p)).powf(1.0 / p)).min(1.0)
    }
}

/// The reach's histogram bins: bin 0 holds every `r ≤ 1` (inside), bin `i ≥
/// 1` holds `(2^((i − 1)/B), 2^(i/B)]` with `B` = [`BINS_PER_STOP`], up to
/// 2^[`REACH_TOP_STOPS`]; anything further, the last.
pub(crate) fn reach_bins() -> usize {
    (REACH_TOP_STOPS * BINS_PER_STOP) as usize + 1
}

fn reach_bin(r: f64, bins: usize) -> usize {
    if r.is_nan() || r <= 1.0 {
        return 0;
    }
    ((r.log2() * BINS_PER_STOP).ceil().max(1.0) as usize).min(bins - 1)
}

pub(crate) fn reach_upper_edge(i: usize) -> f64 {
    2f64.powf(i as f64 / BINS_PER_STOP)
}

/// The output a gamut compression aims at: its primaries and the top `T` of
/// its cube (`1.0` = white).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GamutTarget {
    pub primaries: [[f64; 2]; 3],
    pub top: f32,
}

/// The master's colour (`ch` channels) in Rec.2020's primaries, in place:
/// what a PQ output states. Grey has none to move.
#[cfg(test)]
pub(crate) fn into_rec2020(buf: &mut [f32], ch: usize, threads: usize) {
    if ch != 3 {
        return;
    }
    if let Some(m) = primaries_matrix(PRIMARIES_XY, REC2020_XY) {
        crate::par::for_each_run(buf, 3, threads, |_, run| hdr::apply_matrix(run, &m));
    }
}

impl GamutTarget {
    /// The SDR output and a gain map's base: [`sdr_space`], to white.
    #[cfg(test)]
    pub(crate) fn sdr() -> GamutTarget {
        GamutTarget {
            primaries: hdr::primaries_of_space(&sdr_space()).unwrap_or(REC2020_XY),
            top: 1.0,
        }
    }

    /// Extended linear Display P3 (Pass 96): [`sdr_space`]'s primaries, to
    /// `top` over white (the ceiling's, or 1 with the flag off).
    pub(crate) fn display_p3(top: f32) -> GamutTarget {
        GamutTarget {
            primaries: hdr::primaries_of_space(&sdr_space()).unwrap_or(REC2020_XY),
            top,
        }
    }

    /// A PQ output: Rec.2020, to the ceiling.
    pub(crate) fn pq(ceiling_nits: f32) -> GamutTarget {
        GamutTarget {
            primaries: REC2020_XY,
            top: ceiling_nits / WHITE_NITS,
        }
    }

    fn ictcp(&self) -> Ictcp {
        Ictcp::new(primaries_matrix(PRIMARIES_XY, self.primaries), self.top)
    }
}

/// A master buffer's reach toward `target` (Pass 80): the [`REACH_PERCENTILE`]
/// of every pixel's `r` ([`Compression`]), by nearest rank over integer
/// histogram counts, rounded up to its bin's upper edge, so the same at any
/// thread count. Pixels whose alpha is 0 show nothing and are left out;
/// `None` when every pixel is, and for grey (no gamut). A pixel inside the
/// target's cube has `r ≤ 1` and is counted without a search.
pub(crate) fn measure_reach(
    buf: &[f32],
    ch: usize,
    alpha: Option<&[f32]>,
    target: GamutTarget,
    threads: usize,
) -> Option<f64> {
    if ch != 3 {
        return None;
    }
    let path = target.ictcp();
    let bins = reach_bins();
    let runs = crate::par::map_ranges(buf.len() / 3, threads, |first, count| {
        let mut h = vec![0u32; bins];
        for p in first..first + count {
            if alpha.is_some_and(|a| a[p] <= 0.0) {
                continue;
            }
            let v = [buf[3 * p], buf[3 * p + 1], buf[3 * p + 2]].map(f64::from);
            let r = path.reach(v, 1.0).unwrap_or(0.0);
            h[reach_bin(r, bins)] += 1;
        }
        h
    });
    let mut total = vec![0u64; bins];
    for h in runs {
        for (t, c) in total.iter_mut().zip(h) {
            *t += u64::from(c);
        }
    }
    nearest_rank(&total, REACH_PERCENTILE).map(reach_of_bin)
}

/// A reach histogram's bin as the reach it stands for: 1 for the inside
/// bin, else its upper edge.
pub(crate) fn reach_of_bin(i: usize) -> f64 {
    if i == 0 { 1.0 } else { reach_upper_edge(i) }
}

/// PIXL's gamut compression (Pass 80): a master buffer (`1.0` = white,
/// three channels, real colours only: after the final guard) brought into
/// `target`'s cube, in place, by `comp`. Per pixel, with `Y` its luminance
/// and `c(k)` its path to the neutral at `Y` (ICtCp's hue line at its own
/// intensity, each point scaled to `Y`, as the display tone map's path to
/// white; [`hold`]):
///
/// ```text
/// c_b = the k where c(k) leaves the primaries (a channel below 0)
/// r   = 1 / c_b                     how far toward the boundary, 1 on it
/// r'  = comp.map(r)                 the zone [k, R] → [k, 1]
/// v'  = c(r'/r)                     hue and luminance kept
/// ```
///
/// A pixel with `r ≤ k` keeps its bits, and so does every pixel when the
/// picture fits (no `comp`). A pixel with no luminance, or at or above `T`
/// (whose neutral is not inside: after the display tone map there is none),
/// is left for the output's clip. Grey has no gamut. Returns the pixels it
/// moved.
///
/// It runs after the hold ([`hold`]; the ceiling or the display tone map),
/// as a second search along the same family of lines: the hold leaves every
/// channel within `T`, so what remains outside is below 0, a colour outside
/// the output's primaries. Where both move a pixel, the hold's result sits
/// at a slightly different intensity, and its line there turns by at most
/// as much as a change of brightness turns ICtCp's hue (about 2°).
pub(crate) fn compress_gamut(
    buf: &mut [f32],
    ch: usize,
    target: GamutTarget,
    comp: &Compression,
    threads: usize,
) -> u64 {
    if ch != 3 {
        return 0;
    }
    let path = target.ictcp();
    let luma = luma_weights();
    let t = target.top;
    let to_out = primaries_matrix(PRIMARIES_XY, target.primaries)
        .map(|m| m.map(|row| row.map(|x| x as f32)));
    let knee = comp.knee;
    crate::par::map_runs(buf, 3, threads, |_, run| {
        let mut moved = 0u64;
        for px in run.as_chunks_mut::<3>().0 {
            let y = luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
            if !(y > 0.0 && y < t) {
                continue;
            }
            // The quick look: a pixel whose straight line to the neutral
            // stays well inside the cube is far below the knee.
            let o = match &to_out {
                Some(m) => [0, 1, 2].map(|r| m[r][0] * px[0] + m[r][1] * px[1] + m[r][2] * px[2]),
                None => [px[0], px[1], px[2]],
            };
            let r_line = o.iter().fold(0f32, |a, &c| {
                let down = if c < y { (y - c) / y } else { 0.0 };
                a.max(down)
            });
            if f64::from(r_line) <= 0.5 * knee {
                continue;
            }
            let v = [px[0], px[1], px[2]].map(f64::from);
            let Some(r) = path.reach(v, knee) else {
                continue;
            };
            let r1 = comp.map(r);
            let at = path.path(v);
            let mut k1 = r1 / r;
            // The path is a curve: near a corner of the cube (a yellow at
            // white) it can bulge out between the neutral and the pixel.
            // The moved colour is then the path's first exit before it.
            let past = path.outside(at(k1));
            if past > 0.0 {
                let f = |k: f64| path.outside(at(k));
                k1 = boundary(k1, f(0.0), past, f);
            }
            let c = at(k1);
            if c.iter().all(|x| x.is_finite()) {
                let c = c.map(|x| x as f32);
                if c != [px[0], px[1], px[2]] {
                    px.copy_from_slice(&c);
                    moved += 1;
                }
            }
        }
        moved
    })
    .into_iter()
    .sum()
}

/// The final guard (Pass 80): every pixel of a master buffer that is not a
/// colour, onto the visible range's edge (`pixlrgb::Guard::clip`). Grey has
/// no chromaticity, so only light below black is taken to it. Returns the
/// pixels it changed.
pub(crate) fn final_guard(buf: &mut [f32], ch: usize, threads: usize) -> u64 {
    if ch == 3 {
        return pixlrgb::Guard::new().clip(buf, threads);
    }
    crate::par::map_runs(buf, 1, threads, |_, run| {
        let mut changed = 0u64;
        for v in run.iter_mut() {
            if v.is_nan() || *v < 0.0 {
                *v = 0.0;
                changed += 1;
            }
        }
        changed
    })
    .into_iter()
    .sum()
}

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ── Into Rec.2020 ───────────────────────────────────────────────────────────

/// The matrix from linear light in primaries `from` to primaries `to`
/// (both D65), or `None` when they are the same primaries.
pub(crate) fn primaries_matrix(from: [[f64; 2]; 3], to: [[f64; 2]; 3]) -> Option<hdr::Mat3> {
    (from != to).then(|| hdr::mul(&hdr::invert(&hdr::rgb_to_xyz(to)), &hdr::rgb_to_xyz(from)))
}

/// Linear PixlRGB to linear Display P3.
pub(crate) fn to_display_p3() -> Option<[[f64; 3]; 3]> {
    let p3 = hdr::primaries_of_space(&sdr_space()).unwrap_or(REC2020_XY);
    primaries_matrix(PRIMARIES_XY, p3)
}

/// A master buffer moved into linear Display P3 (Pass 96), in place, every
/// sample then kept in `0..=top`: the gamut step brought every colour into
/// P3's cube at `top` already, and this keeps the move's `f32` rounding
/// from passing either side of it by an ulp. Grey has no primaries and is
/// only kept in range.
pub(crate) fn into_display_p3(buf: &mut [f32], ch: usize, top: f32, threads: usize) {
    let m = (ch == 3).then(to_display_p3).flatten();
    crate::par::for_each_run(buf, ch, threads, |_, run| {
        if let Some(m) = &m {
            hdr::apply_matrix(run, m);
        }
        for v in run.iter_mut() {
            *v = v.clamp(0.0, top);
        }
    });
}

// ── The request ─────────────────────────────────────────────────────────────

/// Where a master render's highlight peak comes from: the luminance below
/// which 99.9% of the picture's pixels lie ([`PEAK_PERCENTILE`]), in cd/m².
/// The display tone map rolls off from it, and so does an HDR export held
/// to a ceiling below it.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum MasterPeak {
    /// Measured on this render, where the egress encodes: after the grade,
    /// framing, the resize and the overlays. A region shows only part of
    /// the picture, so a region with `Measured` is refused by `colour.peak`.
    Measured,
    /// Stated, in cd/m² (above 0, at most 10 000): a preview's measured
    /// figure, so a region or a zoom renders as the preview did.
    Nits(f32),
}

/// The ceiling an HDR export is held to (`headroom: true`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Ceiling {
    /// The picture's own peak: nothing is rolled off, and what lies above
    /// the peak (the brightest 0.1%) is clipped to it.
    Peak,
    /// A luminance in cd/m², from white (203) to 10 000. A peak above it is
    /// rolled off to it with BT.2390's knee; below it, the ceiling clips.
    Nits(f32),
    /// A display, as the host reads it (Pass 96): its SDR white and its
    /// peak in cd/m², `peak_nits` above `white_nits`. Its headroom is
    /// `H = peak_nits / white_nits`, and the ceiling is the master's white
    /// times it, `203 · H` (at most 10 000): exactly `Nits(203 · H)`, so
    /// the picture's peak rolls onto the display's and the master's own
    /// white, and every look built on it, never depends on the display.
    /// The engine never reads a display; the host states both numbers.
    Display {
        /// The display's SDR white, in cd/m².
        white_nits: f32,
        /// The display's peak, in cd/m², above `white_nits`.
        peak_nits: f32,
    },
}

impl Ceiling {
    /// A display's headroom, `peak / white` (`Ceiling::Display` only).
    pub fn display_headroom(self) -> Option<f32> {
        match self {
            Ceiling::Display {
                white_nits,
                peak_nits,
            } => Some(peak_nits / white_nits),
            Ceiling::Peak | Ceiling::Nits(_) => None,
        }
    }
}

/// What a float sink receives from the master (Pass 96): named, never
/// defaulted. It matters only where the sink takes floats (`Depth::F32`:
/// a float TIFF, `Encode::Pixels` F16 or F32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum MasterFloat {
    /// The working space as it stands (Pass 78). With headroom on, the
    /// held master unrounded in linear PixlRGB, `1.0` = white, described by
    /// its ICC profile alone (no CICP code names it). With headroom off,
    /// the SDR rendition as floats in Display P3 with its sRGB curve, as
    /// every SDR output is: 0.17.0's bytes, kept as they were.
    LinearPixlRgb,
    /// Extended linear Display P3, `1.0` = SDR white, described by CICP
    /// 12/8 and its ICC profile: for a `float16` canvas (whose host applies
    /// the sRGB curve itself) or macOS EDR, which takes it as it is. With
    /// headroom on, the held master after the gamut step into P3 at the
    /// ceiling, so its values run from 0 to the ceiling over white (`H`
    /// under `Ceiling::Display`); with headroom off, the SDR rendition
    /// (the display tone map to white, the gamut step into P3), linear, 0
    /// to 1: one convention whichever way the flag is set.
    ExtendedLinearDisplayP3,
}

/// The SDR companion (Pass 96, Playroom's E50): a second, small output from
/// the same render, for the host's picture readers (an eyedropper, an
/// overlay, a histogram) beside an HDR or float output they cannot read.
///
/// It is the master's SDR rendition of this render, as the headroom-off
/// output and a gain map's base are: the master (held to its ceiling, with
/// headroom) resampled in linear light, alpha premultiplied, to
/// `longest_side` with `resampler` (never enlarged: a longest side at or
/// above the output's keeps the output's size); then, at that size, the
/// display tone map to white from this render's peak and PIXL's gamut step
/// into Display P3 (the request's stated reach, or one measured on the
/// companion itself); then 8-bit Display P3 with its ICC profile, rounded
/// once with the request's `dither`. Its alpha follows the output's
/// (straight, 8-bit). Because the companion is resampled before the
/// per-pixel steps, it is not the gain map's base resampled sample for
/// sample: it is that rendition made at its own size.
///
/// Refused by `colour.companion` for grey, beside `inspect` and when making
/// a master cache; by `colour.companion.longest_side` at 0; by
/// `colour.companion.resampler` for `Resampler::Ai`; and with a region and
/// `MasterReach::Measured` by `colour.reach` (a region cannot measure the
/// picture's reach).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SdrCompanion {
    /// The companion's longest side in pixels (at least 1).
    pub longest_side: u32,
    /// The kernel it is resampled with (not `Ai`).
    pub resampler: crate::request::Resampler,
}

/// Where a master render's gamut reach comes from (Pass 80): the 99.9th
/// percentile ([`REACH_PERCENTILE`]) of how far its colours lie toward or
/// past the output's boundary along their hue lines, 1 on it. The gamut
/// compression acts only when it is above 1, and eases more of the most
/// saturated colours the further it is.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum MasterReach {
    /// Measured on this render, where the egress encodes, after the display
    /// tone map or the ceiling. A region shows only part of the picture, so
    /// a region with `Measured` is refused by `colour.reach` wherever the
    /// gamut step runs (three colour channels into SDR, a base and its map,
    /// or PQ; not the float output, grey or an inspection plane).
    Measured,
    /// Stated (at least 1, at most 64): the figure a preview's report gave
    /// (`MasterReport::gamut`), so a region or a zoom renders as the
    /// preview did. It belongs to the output it was measured for: an SDR
    /// output's reach is toward Display P3, a PQ output's toward Rec.2020.
    Stated(f32),
}

// ── The report ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_is_an_upper_edge_and_counts_as_white() {
        let bins = bin_count();
        assert_eq!(upper_edge(bin_of(1.0, bins)), 1.0);
        assert!(!above_white(1.0));
        // A white an ulp high lands in the next bin, which still counts.
        let ulp_high = f32::from_bits(1.0f32.to_bits() + 1);
        assert!(!above_white(upper_edge(bin_of(ulp_high, bins))));
        assert!(above_white(1.01));
        assert!(upper_edge(bins - 1) >= MAX_NITS / WHITE_NITS);
    }

    #[test]
    fn the_peak_is_the_99_9th_percentile_by_nearest_rank() {
        // 10 000 pixels: 9 990 at white, 10 at 4 (two stops up).
        let mut buf = vec![1.0f32; 10_000];
        buf[..10].fill(4.0);
        assert_eq!(measure_peak(&buf, 1, None, 1), Some(1.0));
        // One more above white tips the rank over.
        buf[10] = 4.0;
        let p = measure_peak(&buf, 1, None, 7).unwrap();
        assert!((p / 4.0 - 1.0).abs() < 1e-3, "{p}");
        // Transparent pixels are left out; all transparent is no answer.
        let alpha: Vec<f32> = (0..10_000)
            .map(|i| if i < 11 { 0.0 } else { 1.0 })
            .collect();
        assert_eq!(measure_peak(&buf, 1, Some(&alpha), 3), Some(1.0));
        assert_eq!(measure_peak(&buf, 1, Some(&[0.0; 10_000]), 3), None);
    }

    #[test]
    fn the_peak_is_the_same_at_any_thread_count() {
        let buf: Vec<f32> = (0..3 * 40_000)
            .map(|i| ((i * 7919) % 5003) as f32 / 900.0)
            .collect();
        let one = measure_peak(&buf, 3, None, 1);
        for t in [2, 7, 28] {
            assert_eq!(measure_peak(&buf, 3, None, t), one);
        }
    }

    #[test]
    fn a_hold_leaves_what_it_does_not_touch_bit_for_bit() {
        // Nothing above white: no tone map at all.
        assert!(display_tone_map(WHITE_NITS).is_none());
        assert!(display_tone_map(WHITE_NITS * 1.0005).is_none());
        // A clip at white moves only a pixel past it: in luminance (to
        // white), or in a channel (v2: scaled by the mix of its luminance
        // and that channel, then onto the boundary, its hue kept). A
        // negative channel is a colour outside the output's primaries, and
        // is kept. The colours are stated in the output's primaries
        // (Rec.2020's here) and held from the working space's.
        let to_out = primaries_matrix(PRIMARIES_XY, REC2020_XY).unwrap();
        let from_out = primaries_matrix(REC2020_XY, PRIMARIES_XY).unwrap();
        let working = |v: &[f32]| {
            let mut v = v.to_vec();
            hdr::apply_matrix(&mut v, &from_out);
            v
        };
        let shown =
            |p: &[f32]| apply3(&to_out, [p[0], p[1], p[2]].map(f64::from)).map(|c| c as f32);
        let clip = hdr::Limit::clip(WHITE_NITS);
        let mut buf = working(&[
            0.3f32, 0.2, 0.1, // inside
            0.95, 0.9, -0.01, // inside, a channel below 0
            1.5, 1.5, 1.5, // above white
            1.4, 0.6, 0.2, // a channel past white, luminance below it
        ]);
        let before = buf.clone();
        assert_eq!(hold(&mut buf, 3, &clip, REC2020_XY, 1), 6);
        for k in 0..6 {
            assert_eq!(buf[k].to_bits(), before[k].to_bits());
        }
        assert_eq!(&buf[6..9], &[1.0, 1.0, 1.0]);
        let ictcp = Ictcp::new(None, 1.0);
        let f = |p: &[f32]| ictcp.forward([p[0], p[1], p[2]].map(f64::from));
        let hue = |p: &[f32]| {
            let [_, ct, cp] = f(p);
            cp.atan2(ct).to_degrees()
        };
        let top = |p: &[f32]| shown(p).iter().fold(0f32, |a, &c| a.max(c));
        let moved = &buf[9..12];
        assert!((top(moved) - 1.0).abs() < 1e-5, "{moved:?}");
        let luma = luma_weights();
        let y = |p: &[f32]| luma[0] * p[0] + luma[1] * p[1] + luma[2] * p[2];
        // Below white, at `Y × T/n` with `n` the mix (`T` = 1).
        let mixed = |p: &[f32]| {
            let yp = y(p);
            yp / (yp + ROLL_OFF_MIX * (top(p) - yp))
        };
        assert!(y(moved) < y(&before[9..12]));
        assert!((y(moved) - mixed(&before[9..12])).abs() < 1e-5, "{moved:?}");
        assert!((hue(moved) - hue(&before[9..12])).abs() < 1.5);
        // Above the knee: the mix rolled into white, every channel within
        // it, luminance rising, the hue kept, the saturation going. Past
        // the peak an orange stays an orange, on the boundary at `Y × T/n`
        // (v2: a saturated colour ends below white however bright), and a
        // grey goes to white.
        let tm = display_tone_map(4.0 * WHITE_NITS).unwrap();
        let orange = |l: f32| [l * 1.0, l * 0.45, l * 0.1];
        let stated: Vec<f32> = [0.05f32, 0.4, 0.8, 1.0, 2.0, 4.0, 8.0]
            .iter()
            .flat_map(|&l| orange(l))
            .chain([8.0, 8.0, 8.0])
            .collect();
        let mut buf = working(&stated);
        let before = buf.clone();
        hold(&mut buf, 3, &tm, REC2020_XY, 1);
        assert_eq!(&buf[..3], &before[..3]);
        assert!(
            buf.as_chunks::<3>().0.iter().all(|p| top(p) <= 1.0 + 1e-5),
            "{buf:?}"
        );
        assert!((top(&buf[18..21]) - 1.0).abs() < 1e-5, "{:?}", &buf[18..21]);
        assert!((y(&buf[18..21]) - mixed(&before[18..21])).abs() < 1e-5);
        assert!(
            buf[21..24].iter().all(|&c| (c - 1.0).abs() < 1e-6),
            "{:?}",
            &buf[21..24]
        );
        let ys: Vec<f32> = buf.as_chunks::<3>().0.iter().map(|p| y(p)).collect();
        assert!(ys.windows(2).all(|w| w[0] <= w[1]), "{ys:?}");
        for (a, b) in buf
            .as_chunks::<3>()
            .0
            .iter()
            .zip(before.as_chunks::<3>().0)
            .take(5)
        {
            // ICtCp's hue moves a little with intensity alone.
            assert!((hue(a) - hue(b)).abs() < 1.5, "{a:?} from {b:?}");
        }
        let chroma = |p: &[f32; 3]| {
            let [_, ct, cp] = f(p);
            ct.hypot(cp)
        };
        let c: Vec<f64> = buf.as_chunks::<3>().0.iter().take(6).map(chroma).collect();
        assert!(c[4] < c[3] && c[5] < c[4], "{c:?}");
    }

    /// The Illinois search finds the boundary a bisection finds, never
    /// past it, in a few evaluations: colours of every hue and saturation
    /// near white, held to white in Display P3. The colours there agree to
    /// 2e-7 (measured 9e-8; a 16-bit code is 1.5e-5).
    #[test]
    fn the_boundary_is_where_a_bisection_puts_it() {
        let p3 = hdr::primaries_of_space(&sdr_space()).unwrap();
        let to_p3 = primaries_matrix(PRIMARIES_XY, p3);
        let from_p3 = primaries_matrix(p3, PRIMARIES_XY);
        let ictcp = Ictcp::new(to_p3, 1.0);
        let (mut searched, mut evaluations) = (0, 0);
        for hue in 0..72 {
            for sat in 1..=8 {
                for y1 in [0.6, 0.8, 0.9, 0.97, 0.995] {
                    // A P3 colour of this hue and saturation, at `y1`.
                    let h = f64::from(hue) * 5.0;
                    let s = f64::from(sat) / 8.0;
                    let p = [0.0, 120.0, 240.0]
                        .map(|o: f64| 1.0 - s * (0.5 - 0.5 * (h - o).to_radians().cos()));
                    let v = from_p3.as_ref().map_or(p, |m| apply3(m, p));
                    let v = v.map(|c| c * y1 / ictcp.y(v));
                    let at = ictcp.path(v);
                    let f = |k: f64| ictcp.top(at(k)) - 1.0;
                    let reach = 1.25;
                    let past = f(reach);
                    if past <= 0.0 {
                        continue;
                    }
                    let mut count = 0;
                    let fast = boundary(reach, y1 - 1.0, past, |k| {
                        count += 1;
                        f(k)
                    });
                    let (mut lo, mut hi) = (0.0, reach);
                    for _ in 0..48 {
                        let mid = 0.5 * (lo + hi);
                        if f(mid) <= 0.0 {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    assert!(f(fast) <= 0.0, "past T at {fast}");
                    let (a, b) = (at(fast), at(lo));
                    let apart = (0..3).fold(0f64, |m, c| m.max((a[c] - b[c]).abs()));
                    assert!(
                        apart <= 2e-7,
                        "{a:?} against {b:?} (hue {h}, saturation {s}, y {y1})"
                    );
                    searched += 1;
                    evaluations += count;
                }
            }
        }
        assert!(searched > 1000, "{searched}");
        let mean = f64::from(evaluations) / f64::from(searched);
        // 6.1 measured; the bisection took 24.
        assert!(mean < 7.0, "{mean} evaluations a colour");
    }

    #[test]
    fn a_ceiling_rolls_off_only_a_peak_above_it() {
        let c = ceiling_nits(Ceiling::Nits(1000.0), 4000.0);
        assert!(matches!(
            ceiling_limit(4000.0, c).named(),
            HdrLimit::Rolloff { .. }
        ));
        assert_eq!(ceiling_limit(800.0, c).named(), HdrLimit::Clip);
        assert_eq!(ceiling_nits(Ceiling::Peak, 100.0), WHITE_NITS);
        assert_eq!(ceiling_nits(Ceiling::Peak, 900.0), 900.0);
    }

    #[test]
    fn into_rec2020_is_the_transfer_functions_move() {
        // From P3, through the same matrix the PQ ingest uses.
        let p3 = hdr::primaries_of_code(12).unwrap();
        let m = primaries_matrix(p3, REC2020_XY).unwrap();
        let mut a = vec![0.9f32, 0.2, 0.1, 0.1, 0.8, 0.3];
        let mut b = a.clone();
        hdr::apply_matrix(&mut a, &m);
        hdr::to_rec2020(&mut b, 12).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6, "{a:?} against {b:?}");
        }
        // And from the master, the working space's own move.
        let mut c = vec![0.9f32, 0.2, 0.1, 0.1, 0.8, 0.3];
        let mut d = c.clone();
        into_rec2020(&mut c, 3, 1);
        hdr::apply_matrix(&mut d, &pixlrgb::to_rec2020());
        assert_eq!(c, d);
        assert_eq!(hdr::primaries_of_code(9), Some(REC2020_XY));
    }

    #[test]
    fn the_primaries_are_the_working_spaces() {
        assert_eq!(PRIMARIES_XY, pixlrgb::PRIMARIES_XY);
        assert_eq!(luma_weights(), pixlrgb::luma());
        // Luminance is the same light in any primaries: Rec.2020's Y of a
        // colour moved there is the master's Y of it.
        let w2020 = hdr::luma_weights(&ColourSpaceRef::Rec2020).unwrap();
        let px = [0.9f32, 0.2, 0.1];
        let mut moved = px.to_vec();
        into_rec2020(&mut moved, 3, 1);
        let ours = luma_weights();
        let y = ours[0] * px[0] + ours[1] * px[1] + ours[2] * px[2];
        let y2020 = w2020[0] * moved[0] + w2020[1] * moved[1] + w2020[2] * moved[2];
        assert!((y - y2020).abs() < 1e-5, "{y} against {y2020}");
    }

    #[test]
    fn the_knee_slides_from_1_to_the_width() {
        let w = 0.2;
        assert_eq!(gamut_knee(1.0, w), 1.0);
        assert_eq!(gamut_knee(0.7, w), 1.0);
        assert_eq!(gamut_knee(3.0, 0.0), 1.0);
        // Just past 1 the zone folds about 1.
        let k = gamut_knee(1.001, w);
        assert!((k - 0.999).abs() < 1e-5, "{k}");
        let ks: Vec<f64> = (0..200)
            .map(|i| gamut_knee(1.0 + f64::from(i) * 0.05, w))
            .collect();
        assert!(ks.windows(2).all(|p| p[1] <= p[0]));
        assert!((ks[199] - (1.0 - w)).abs() < 1e-9);
    }

    #[test]
    fn the_zone_maps_the_reach_onto_the_boundary() {
        for (reach, w) in [
            (1.0005, 0.2),
            (1.1, 0.1),
            (1.5, 0.2),
            (3.0, 0.3),
            (40.0, 0.2),
        ] {
            let c = Compression::new(reach, w).unwrap();
            // Below the knee, bit for bit.
            for r in [0.0, 0.3, c.knee * 0.999, c.knee] {
                assert_eq!(c.map(r).to_bits(), r.to_bits());
            }
            // The reach lands on 1, and past it stays there.
            assert!(
                (c.map(reach) - 1.0).abs() < 1e-9,
                "{reach}: {}",
                c.map(reach)
            );
            assert_eq!(c.map(reach * 2.0), 1.0);
            // Slope 1 at the knee, rising, never past 1.
            let e = 1e-7;
            assert!(((c.map(c.knee + e) - c.knee) / e - 1.0).abs() < 1e-3);
            let ys: Vec<f64> = (0..=1000)
                .map(|i| c.map(c.knee + (reach - c.knee) * f64::from(i) / 1000.0))
                .collect();
            assert!(ys.windows(2).all(|p| p[1] >= p[0] && p[1] <= 1.0));
        }
        assert!(Compression::new(1.0, 0.2).is_none());
        // Width 0 is the hue-kept clip.
        let clip = Compression::new(2.0, 0.0).unwrap();
        assert_eq!((clip.knee, clip.map(0.9), clip.map(1.7)), (1.0, 0.9, 1.0));
    }

    /// P3's own colours fit (the reach is 1, nothing moves); a colour past
    /// P3 is brought into its cube with its luminance and, to ICtCp's
    /// turn with intensity, its hue kept; the reach is the same at any
    /// thread count.
    #[test]
    fn the_compression_moves_only_what_reaches_past_the_target() {
        let target = GamutTarget::sdr();
        let from_p3 = primaries_matrix(target.primaries, PRIMARIES_XY).unwrap();
        let p3 = |c: [f64; 3]| apply3(&from_p3, c).map(|x| x as f32);
        let mut inside: Vec<f32> = Vec::new();
        for i in 0..=8 {
            for j in 0..=8 {
                for k in [0, 4, 8] {
                    let c = [i, j, k].map(|x| f64::from(x) / 8.0);
                    if c.iter().any(|&x| x > 0.0) {
                        inside.extend(p3(c));
                    }
                }
            }
        }
        assert_eq!(measure_reach(&inside, 3, None, target, 1), Some(1.0));
        // A Rec.2020 green, a laser-ish cyan and a deep violet: outside P3.
        let from_2020 = primaries_matrix(REC2020_XY, PRIMARIES_XY).unwrap();
        let outside: Vec<f32> = [[0.05, 0.6, 0.05], [0.0, 0.5, 0.45], [0.12, 0.0, 0.7]]
            .iter()
            .flat_map(|&c| apply3(&from_2020, c).map(|x| x as f32))
            .collect();
        let mut buf = inside.clone();
        // Enough of them to set the reach.
        for _ in 0..(inside.len() / 3 / 100 + 1) {
            buf.extend_from_slice(&outside);
        }
        let reach = measure_reach(&buf, 3, None, target, 1).unwrap();
        assert!(reach > 1.0, "{reach}");
        for t in [2, 7] {
            assert_eq!(measure_reach(&buf, 3, None, target, t), Some(reach));
        }
        let comp = Compression::new(reach, GAMUT_ZONE_WIDTH).unwrap();
        let before = buf.clone();
        let moved = compress_gamut(&mut buf, 3, target, &comp, 3);
        assert!(moved > 0);
        let to_p3 = primaries_matrix(PRIMARIES_XY, target.primaries).unwrap();
        let ictcp = Ictcp::new(None, 1.0);
        let luma = luma_weights();
        for (a, b) in buf.as_chunks::<3>().0.iter().zip(before.as_chunks::<3>().0) {
            let o = apply3(&to_p3, [a[0], a[1], a[2]].map(f64::from));
            assert!(
                o.iter().all(|&c| (-2e-5..=1.0 + 2e-5).contains(&c)),
                "{o:?} from {b:?}"
            );
            let y = |p: &[f32]| luma[0] * p[0] + luma[1] * p[1] + luma[2] * p[2];
            assert!((y(a) - y(b)).abs() <= 1e-5 * y(b).max(1e-3), "{a:?} {b:?}");
            if a != b {
                let hue = |p: &[f32]| {
                    let [_, ct, cp] = ictcp.forward([p[0], p[1], p[2]].map(f64::from));
                    cp.atan2(ct).to_degrees()
                };
                let d = (hue(a) - hue(b) + 540.0).rem_euclid(360.0) - 180.0;
                assert!(d.abs() < 2.5, "{d}° for {b:?}");
            }
        }
        // The colours below the knee kept their bits.
        let path = target.ictcp();
        let mut below = 0;
        for (a, b) in buf.as_chunks::<3>().0.iter().zip(before.as_chunks::<3>().0) {
            if path
                .reach([b[0], b[1], b[2]].map(f64::from), comp.knee)
                .is_none()
            {
                assert_eq!(a, b);
                below += 1;
            }
        }
        assert!(below > 20, "{below}");
    }

    /// Pass 88: a bright colour well inside the gamut keeps its bits even
    /// in a picture that reaches far outside it, where v1, measuring the
    /// reach against the cube's top too, eased it toward its neutral.
    #[test]
    fn a_bright_colour_inside_the_gamut_keeps_its_bits() {
        let target = GamutTarget::sdr();
        let from_p3 = primaries_matrix(target.primaries, PRIMARIES_XY).unwrap();
        let p3 = |c: [f64; 3]| apply3(&from_p3, c).map(|x| x as f32);
        // Moderately saturated, near white: a warm highlight, a sky, a skin.
        let bright: Vec<f32> = [[0.98, 0.86, 0.70], [0.70, 0.85, 0.99], [0.97, 0.80, 0.72]]
            .iter()
            .flat_map(|&c| p3(c))
            .collect();
        let path = target.ictcp();
        let knee = gamut_knee(2.0, GAMUT_ZONE_WIDTH);
        for c in bright.as_chunks::<3>().0 {
            let v = [c[0], c[1], c[2]].map(f64::from);
            // v1's measure: the path meets the top within the zone.
            let f = |k: f64| path.outside(path.path(v)(k));
            assert!(
                f(1.0 / knee) > 0.0,
                "{c:?} should meet the top within v1's zone"
            );
            assert_eq!(path.reach(v, knee), None, "{c:?}");
        }
        let comp = Compression::new(2.0, GAMUT_ZONE_WIDTH).unwrap();
        let mut buf = bright.clone();
        assert_eq!(compress_gamut(&mut buf, 3, target, &comp, 1), 0);
        assert_eq!(buf, bright);
        // A colour past the primaries still moves, onto them.
        let from_2020 = primaries_matrix(REC2020_XY, PRIMARIES_XY).unwrap();
        let mut past: Vec<f32> = apply3(&from_2020, [0.05, 0.6, 0.05])
            .map(|x| x as f32)
            .to_vec();
        let before = past.clone();
        assert_eq!(compress_gamut(&mut past, 3, target, &comp, 1), 1);
        assert_ne!(past, before);
        assert!(path.below([past[0], past[1], past[2]].map(f64::from)) <= 1e-9);
    }

    #[test]
    fn the_final_guard_takes_only_what_is_not_a_colour() {
        let mut buf = vec![
            0.3f32,
            0.2,
            0.1, // a colour
            0.0,
            0.0,
            0.0, // black
            -0.01,
            -0.02,
            -0.01, // below black
            0.2,
            0.2,
            -0.5, // past the locus
            f32::NAN,
            0.1,
            0.1,
        ];
        let before = buf.clone();
        assert_eq!(final_guard(&mut buf, 3, 1), 3);
        assert_eq!(&buf[..6], &before[..6]);
        assert_eq!(&buf[6..9], &[0.0; 3]);
        assert!(
            pixlrgb::Guard::new().colour(&buf[9..12]),
            "{:?}",
            &buf[9..12]
        );
        assert_eq!(&buf[12..15], &[0.0; 3]);
        let mut grey = vec![0.5f32, -0.1, f32::NAN, 0.0];
        assert_eq!(final_guard(&mut grey, 1, 1), 2);
        assert_eq!(grey, vec![0.5, 0.0, 0.0, 0.0]);
    }
}
