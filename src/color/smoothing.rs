//! Adjustment smoothing (Pass 94a): an op's change, smoothed where the
//! picture is flat. The maths is on [`AdjustmentSmoothing`]; this is its
//! run.
//!
//! The op has already run (`out`), and its input was kept (`input`). The
//! field is the luminance gain in stops and each channel's remainder:
//!
//! ```text
//! ℓ    = log2(max(Y_out, FLOOR) / max(Y_in, FLOOR))
//! Δc_k = out_k − in_k · 2^ℓ
//! out'_k = in_k · 2^ℓ' + Δc'_k
//! ```
//!
//! so an unsmoothed field gives `out` back (within the rounding of
//! `exp2(log2(g))` and one subtraction, a few `f32` ulps), and a pure
//! brightness change has no remainder at all. Both are smoothed by the
//! frame-anchored fast guided filter ([`detail::fast_guided`]) guided by
//! the input's luminance in stops: the filter's sums are exact and its
//! cells sit on the frame, so a region (or a masked group's crop) padded
//! by [`reach`] gets the full render's values, and any thread count the
//! same samples.
//!
//! HslBands and PerceptualHsl ([`Parts::Decision`]) instead run on a copy
//! of the input with its chroma smoothed ([`smooth_chroma`]), and their
//! field against that copy goes onto the input unsmoothed ([`transfer`]).
//!
//! **A pixel with a negative channel** (Pass 126) has no luminance ratio to
//! speak of: with mixed signs `Y_in` can cancel to 0 or below while its
//! channels stay large, and `in_k · Y_out / Y_in` is then unbounded (it is at
//! most `1 / w_k` only when no channel is negative). So, where the input
//! has a channel below 0 — and nowhere else, so every other pixel is the
//! arithmetic above, bit for bit:
//!
//! - [`apply`] takes `ℓ = 0`: the op's whole change is remainder,
//!   `Δc = out − in`, bounded by the op itself, and the guide reads
//!   `Σ w_k·|v_k|`;
//! - [`transfer`] measures both lumas as `Σ w_k·|v_k|`, so a band's gain
//!   stays a gain and `|in_k| / Ŷ_in ≤ 1 / w_k`;
//! - [`smooth_chroma`] takes the copy's chroma about `Σ w_k·|v_k|` too.
//!
//! Negative samples pass through either way: nothing here floors one.
//!
//! **A pixel near zero** (E63, 0.21.0): where the op takes a pixel with
//! no channel below 0 to an output with one, or either luma lies below
//! the guide's floor (2^−12 of the stage's white), or the luma moved by
//! more than [`NEAR_STOPS`] stops,
//! the ratio says nothing about the op: an additive op (Tone's Shadows and
//! Blacks, a lift) that takes a dark pixel to 0 made `ℓ` about −17 stops
//! beside neighbours at −1, and the filter, which is not a convex mean,
//! extrapolated its fit to large positive `ℓ'` on the non-dark pixels
//! around it (white patches). At such a pixel [`apply`] and [`transfer`]
//! take `ℓ = 0`, the op's whole change as remainder (`Δc = out − in`),
//! exactly as at a negative input; Dehaze, whose `ℓ` is never filtered,
//! keeps its arithmetic. And the filtered `ℓ'` is **held** inside the
//! range of `ℓ` over the filter's own footprint ([`Hold`]): the smoothing
//! never gives a pixel a gain no pixel it read asked for. The footprint is
//! counted in the filter's frame-anchored cells, so the hold is the frame's
//! wherever the filter is ([`reach`]), and the same on any thread count.

use crate::color::detail;
use crate::color::grade::{
    AdjustmentSmoothing, SMOOTHING_CHROMA_EPSILON, SMOOTHING_DECISION_EPSILON,
    SMOOTHING_LUMA_EPSILON,
};
use crate::par;

/// Below this luma (the stage's values) a pixel's gain is taken against the
/// floor instead, and the pixel is counted: a dehaze or a tone over deep
/// shadow must not make an infinite gain.
pub(crate) const FLOOR: f32 = 1e-6;

/// The guide's floor: 2^−12 of the stage's white, about −12 stops. Darker
/// than that is one tone to the guide.
pub(crate) const GUIDE_FLOOR: f32 = 1.0 / 4096.0;

/// Past this many stops of luminance change, either way, a pixel's ratio is
/// taken as near zero (E63): `ℓ = 0` and the op's whole change remainder.
/// The smoothed ops move a pixel this far only where its luma is at or
/// near 0 on one side (Tone's Shadows −1 takes a luma of 0.25 to 0.016 at
/// 4 stops; a lift of +0.25 takes 0.016 to 0.27).
pub(crate) const NEAR_STOPS: f32 = 4.0;

/// The most stops a gain's log may move a pixel (Pass 98): past about 128
/// `2^ℓ` is infinite in `f32`, and `0 · ∞` NaN. A pixel held here is
/// counted with the floored ones.
pub(crate) const ELL_MAX: f32 = 64.0;

/// A field moved by more than this (in the stage's values) counts as a
/// pixel the smoothing changed, for the report.
pub(crate) const MOVED: f32 = 1.0 / 256.0;

/// The smoothing, planned against the frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plan {
    pub smoothing: AdjustmentSmoothing,
    /// The box radius in the frame's pixels.
    pub radius_px: usize,
    pub eps_luma: f32,
    pub eps_chroma: f32,
    /// `Parts::Decision`'s ε, in the stage's units².
    pub eps_decision: f32,
    /// What is smoothed: a fixed property of the op (see [`Parts`]).
    pub parts: Parts,
    /// Whether the re-applied change is held in each sample's input range
    /// by Dehaze's toe and shoulder (`detail::dehaze_hold`): Dehaze removing
    /// haze, whose own output is held so and whose smoothed `Δc` would
    /// otherwise leave it (1.1–1.6% of a sea photo out of `[0, 1]`,
    /// Pass 94d run D3).
    pub held: bool,
}

/// Which parts of an op's change are smoothed: a fixed, documented
/// property of each op, not a setting (Pass 94a run 1e).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parts {
    /// `ℓ` and `Δc`: the ops whose luminance gain is made from each pixel's
    /// own (noisy, block-quantised) colour or tone — Tone, Qualifier,
    /// ColourGrade, LogWheels, Vibrance.
    LuminanceAndChroma,
    /// The op decides on the input with its opponent chroma smoothed, and
    /// its field against that copy is applied to the input as it is:
    /// HslBands and PerceptualHsl, whose gain jumps at a hue edge a luma
    /// guide cannot see (Pass 94a run R4, G2).
    Decision,
    /// `Δc` only: Dehaze, whose luminance change is the local contrast it
    /// is asked for. Smoothing it softened small subjects' detail (edge
    /// sharpness 0.76 of unsmoothed, against 1.00 chroma only) and was not
    /// needed for its blotches (×1.11 the luminance-only result).
    Chroma,
}

/// The least ε the filter is given (Pass 98): a strength below about 2e-3
/// made ε underflow, and a flat cell 0/0. 1e-8 is far below what a step of
/// a 16-bit sample makes, so it moves no picture that ε did not break.
const EPS_MIN: f32 = 1e-8;

/// `s` against a frame whose shorter side is `shorter` pixels.
pub(crate) fn plan(s: AdjustmentSmoothing, parts: Parts, held: bool, shorter: usize) -> Plan {
    let strength2 = s.strength * s.strength;
    let (luma, chroma) = constants();
    Plan {
        smoothing: s,
        radius_px: ((s.radius as f64 * shorter as f64).round() as usize).max(1),
        eps_luma: (strength2 * luma).max(EPS_MIN),
        eps_chroma: (strength2 * chroma).max(EPS_MIN),
        eps_decision: (strength2 * SMOOTHING_DECISION_EPSILON).max(EPS_MIN),
        parts,
        held,
    }
}

/// `(ε_ℓ, ε_c)` at strength 1.
fn constants() -> (f32, f32) {
    (SMOOTHING_LUMA_EPSILON, SMOOTHING_CHROMA_EPSILON)
}

/// `Parts::Decision`: `input`'s opponent chroma (`v_k − Y`) smoothed per
/// plane by the fast guided filter guided by itself (radius and ε from
/// `plan`), its luma kept. The copy the op decides on.
///
/// At a pixel with a channel below 0, `Y` is `Σ w_k·|v_k|`, as in
/// [`transfer`] (Pass 126): a signed luma that cancels leaves one plane's
/// chroma small beside the others', and near an edge the filter shrank it,
/// moving the copy's hue (1.5° on the gradient's seam, a 1.7% gain on a
/// band's ramp). Everywhere else it is the signed luma, bit for bit.
pub(crate) fn smooth_chroma(
    input: &[f32],
    (w, h): (usize, usize),
    at: (usize, usize),
    weights: [f32; 3],
    plan: &Plan,
    threads: usize,
) -> Vec<f32> {
    let (pixels, _) = input.as_chunks::<3>();
    let mut y = vec![0f32; pixels.len()];
    par::for_each_run(&mut y, 1, threads, |first, run| {
        for (y, p) in run.iter_mut().zip(&pixels[first..]) {
            *y = if p.iter().any(|v| *v < 0.0) {
                magnitude(p, weights)
            } else {
                luma(p, weights)
            };
        }
    });
    let mut out = input.to_vec();
    let mut c = vec![0f32; pixels.len()];
    for k in 0..3 {
        // The plane guides itself: worked from the pixels where it is read,
        // so no second copy of it is held.
        let guide = |i: usize| pixels[i][k] - y[i];
        par::for_each_run(&mut c, 1, threads, |first, run| {
            for (i, c) in run.iter_mut().enumerate() {
                *c = guide(first + i);
            }
        });
        detail::fast_guided_by(
            &guide,
            &mut c,
            w,
            h,
            at,
            detail::fast_guided_geometry(plan.radius_px),
            plan.eps_decision,
            false,
            threads,
        );
        par::for_each_run(&mut out, 3, threads, |first, run| {
            let (run, _) = run.as_chunks_mut::<3>();
            for (o, (v, y)) in run.iter_mut().zip(c[first..].iter().zip(&y[first..])) {
                o[k] = y + v;
            }
        });
    }
    out
}

/// `Parts::Decision`: the op's field against `copy` (`out` is the op's
/// output on it) applied to `input`, written into `out`. A pixel the op
/// left alone is `input`, bit for bit.
pub(crate) fn transfer(
    out: &mut [f32],
    copy: &[f32],
    input: &[f32],
    (w, h): (usize, usize),
    weights: [f32; 3],
    threads: usize,
) -> Ran {
    let f = field(copy, out, 3, weights, Site::Transfer);
    reapply(out, input, 3, &f.ell, &f.rest, threads);
    let moved = out
        .as_chunks::<3>()
        .0
        .iter()
        .zip(input.as_chunks::<3>().0)
        .filter(|(o, i)| o.iter().zip(*i).any(|(a, b)| (a - b).abs() > MOVED))
        .count() as u64;
    Ran {
        floored: f.floored,
        moved,
        signed: f.signed,
        near: f.near,
        held: 0,
        pixels: (w * h) as u64,
    }
}

/// One plane of the field smoothed in place, unless `keep`.
#[expect(clippy::too_many_arguments)]
fn filter(
    guide: &[f32],
    p: &mut [f32],
    (w, h): (usize, usize),
    at: (usize, usize),
    r: usize,
    eps: f32,
    keep: bool,
    threads: usize,
) {
    if !keep {
        let geometry = detail::fast_guided_geometry(r);
        detail::fast_guided_with(guide, p, w, h, at, geometry, eps, false, threads);
    }
}

/// How far the smoothing reads from the pixel it writes, in frame pixels.
pub(crate) fn reach(plan: &Plan) -> usize {
    detail::fast_guided_reach(plan.radius_px)
}

/// What a run did, for the op's report line.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Ran {
    /// Pixels where `Y_in` or `Y_out` lay below [`FLOOR`], or whose gain
    /// was held at ±[`ELL_MAX`] stops.
    pub floored: u64,
    /// Pixels a channel of which the smoothing moved by more than 1/256.
    pub moved: u64,
    /// Pixels whose input had a channel below 0 (Pass 126): their change
    /// taken whole as remainder (`apply`), or their lumas as `Σ w·|v|`
    /// (`transfer`).
    pub signed: u64,
    /// Pixels near zero (E63): no input channel below 0 (or, in
    /// `transfer`, any), but an output channel below 0, a luma below the
    /// guide's floor or a change past [`NEAR_STOPS`]; their change taken
    /// whole as remainder.
    pub near: u64,
    /// Pixels whose filtered `ℓ'` the hold moved into the range of `ℓ`
    /// over the filter's footprint (E63).
    pub held: u64,
    pub pixels: u64,
}

/// The stage's luma of one pixel (`ch` 1: the sample).
fn luma(px: &[f32], weights: [f32; 3]) -> f32 {
    if px.len() == 1 {
        px[0]
    } else {
        weights[0] * px[0] + weights[1] * px[1] + weights[2] * px[2]
    }
}

/// `Σ w_k·|v_k|`: the stage's luma of a pixel's magnitudes, the same
/// value as [`luma`], bit for bit, when no channel is negative.
fn magnitude(px: &[f32], weights: [f32; 3]) -> f32 {
    if px.len() == 1 {
        px[0].abs()
    } else {
        weights[0] * px[0].abs() + weights[1] * px[1].abs() + weights[2] * px[2].abs()
    }
}

/// Who reads the field: what a pixel with a negative channel, or near
/// zero, takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Site {
    /// [`apply`] with `ℓ` filtered (`Parts::LuminanceAndChroma`): at a
    /// negative input or near zero, no gain, the whole change as remainder.
    Apply,
    /// [`apply`] with `ℓ` kept as it is (`Parts::Chroma`, Dehaze): no gain
    /// at a negative input; near zero its arithmetic, since an `ℓ` that is
    /// never filtered spreads nothing.
    Kept,
    /// [`transfer`]: both lumas as `Σ w·|v|` at a negative input; near zero
    /// no gain, the whole change (against the copy) as remainder.
    Transfer,
}

/// Whether a pixel's ratio is near zero (E63), from its two lumas (both
/// non-negative sums, or magnitudes) and its output. An output channel
/// below 0 counts only where no input channel was (`signed` false): a
/// signed input's magnitudes keep their ratio in [`transfer`] (Pass 126).
fn near_zero(yi: f32, yo: f32, po: &[f32], signed: bool) -> bool {
    (!signed && po.iter().any(|v| *v < 0.0))
        || !(yi >= GUIDE_FLOOR && yo >= GUIDE_FLOOR)
        || (yo / yi).log2().abs() > NEAR_STOPS
}

/// The field of `input → out`, each plane `w × h`.
struct Field {
    /// The guide, the input's luminance in stops.
    luminance: Vec<f32>,
    ell: Vec<f32>,
    rest: Vec<Vec<f32>>,
    /// Pixels at the floor.
    floored: u64,
    /// Pixels whose input had a channel below 0.
    signed: u64,
    /// Pixels near zero (E63).
    near: u64,
}

fn field(input: &[f32], out: &[f32], ch: usize, weights: [f32; 3], site: Site) -> Field {
    let n = input.len() / ch;
    let planes = || -> Vec<Vec<f32>> { (0..ch).map(|_| Vec::with_capacity(n)).collect() };
    let mut f = Field {
        luminance: Vec::with_capacity(n),
        ell: Vec::with_capacity(n),
        rest: planes(),
        floored: 0,
        signed: 0,
        near: 0,
    };
    for (pi, po) in input.chunks_exact(ch).zip(out.chunks_exact(ch)) {
        let negative = pi.iter().any(|v| *v < 0.0);
        f.signed += u64::from(negative);
        let (yi, yo) = match (negative, site) {
            (false, _) => (luma(pi, weights), luma(po, weights)),
            (true, Site::Transfer) => (magnitude(pi, weights), magnitude(po, weights)),
            (true, Site::Apply | Site::Kept) => {
                f.luminance
                    .push(magnitude(pi, weights).max(GUIDE_FLOOR).log2());
                f.ell.push(0.0);
                for k in 0..ch {
                    f.rest[k].push(po[k] - pi[k]);
                }
                continue;
            }
        };
        if site != Site::Kept && near_zero(yi, yo, po, negative) {
            f.near += 1;
            f.luminance.push(yi.max(GUIDE_FLOOR).log2());
            f.ell.push(0.0);
            for k in 0..ch {
                f.rest[k].push(po[k] - pi[k]);
            }
            continue;
        }
        if !(yi >= FLOOR && yo >= FLOOR) {
            f.floored += 1;
        }
        let l = (yo.max(FLOOR) / yi.max(FLOOR)).log2();
        let l = if l.abs() > ELL_MAX {
            f.floored += u64::from(yi >= FLOOR && yo >= FLOOR);
            l.clamp(-ELL_MAX, ELL_MAX)
        } else {
            l
        };
        let g = l.exp2();
        let shown = yi.max(GUIDE_FLOOR);
        f.luminance.push(shown.log2());
        f.ell.push(l);
        for k in 0..ch {
            f.rest[k].push(po[k] - pi[k] * g);
        }
    }
    f
}

/// `out'_k = in_k · 2^ℓ + Δc_k`, into `out`, counting the pixels it moved
/// by more than [`MOVED`].
fn reapply(
    out: &mut [f32],
    input: &[f32],
    ch: usize,
    ell: &[f32],
    rest: &[Vec<f32>],
    threads: usize,
) -> u64 {
    par::map_runs(out, ch, threads, |first, run| {
        let mut moved = 0u64;
        for (i, px) in run.chunks_exact_mut(ch).enumerate() {
            let p = first + i;
            // The filtered ℓ′ is held as ℓ is: the filter is not a convex
            // mean, so it can step past what it was given.
            let g = ell[p].clamp(-ELL_MAX, ELL_MAX).exp2();
            let mut m = false;
            for k in 0..ch {
                let v = input[p * ch + k] * g + rest[k][p];
                m |= (v - px[k]).abs() > MOVED;
                px[k] = v;
            }
            moved += u64::from(m);
        }
        moved
    })
    .into_iter()
    .sum()
}

/// Smooth the change `input → out` in place (`out` is a `w × h` window of
/// the frame whose top-left pixel is frame pixel `at`, `ch` 1 or 3).
#[expect(clippy::too_many_arguments)]
pub(crate) fn apply(
    out: &mut [f32],
    input: &[f32],
    ch: usize,
    (w, h): (usize, usize),
    at: (usize, usize),
    weights: [f32; 3],
    plan: &Plan,
    threads: usize,
) -> Ran {
    let keep_luma = plan.parts == Parts::Chroma;
    let site = if keep_luma { Site::Kept } else { Site::Apply };
    let mut f = field(input, out, ch, weights, site);
    let r = plan.radius_px;
    let eps = (plan.eps_luma, plan.eps_chroma);
    // The range of ℓ over each pixel's footprint, read before the filter
    // overwrites it (E63).
    let hold = (!keep_luma).then(|| Hold::of(&f.ell, (w, h), at, r, threads));
    filter(
        &f.luminance,
        &mut f.ell,
        (w, h),
        at,
        r,
        eps.0,
        keep_luma,
        threads,
    );
    let held = hold.map_or(0, |hold| hold.clamp(&mut f.ell, threads));
    for plane in f.rest.iter_mut() {
        filter(&f.luminance, plane, (w, h), at, r, eps.1, false, threads);
    }
    let moved = reapply(out, input, ch, &f.ell, &f.rest, threads);
    if plan.held {
        par::for_each_run(out, ch, threads, |first, run| {
            for (k, v) in run.iter_mut().enumerate() {
                *v = detail::dehaze_hold(*v, input[first * ch + k]);
            }
        });
    }
    Ran {
        floored: f.floored,
        moved,
        signed: f.signed,
        near: f.near,
        held,
        pixels: (w * h) as u64,
    }
}

/// The hold on the filtered `ℓ'` (E63): each pixel's `ℓ'` is kept inside
/// the least and greatest `ℓ` over the footprint of the fast guided filter
/// that made it. With `s`, `r_s` from [`detail::fast_guided_geometry`], a
/// pixel in frame cell `(i, j)` (cells of `s × s` frame pixels, as the filter
/// lays them) interpolates cells `i − 1 … i + 1`, each the box mean of box
/// means `r_s` cells about it, so it reads cells `i ± (2 r_s + 1)`: that
/// square of cells is the footprint, each cell's range taken over the pixels
/// of it the buffer holds. Min and max are exact in any order, and the
/// square lies within [`reach`] of the pixel, so a window holding that much
/// of the frame around a pixel holds it at the frame's range, on any thread
/// count.
struct Hold {
    /// Each cell's `(least, greatest)` `ℓ` over its footprint, `lw` a row.
    range: Vec<(f32, f32)>,
    s: usize,
    /// The first cell the buffer touches, in frame cells.
    first: (usize, usize),
    lw: usize,
    w: usize,
    at: (usize, usize),
}

impl Hold {
    fn of(
        ell: &[f32],
        (w, h): (usize, usize),
        at: (usize, usize),
        r: usize,
        threads: usize,
    ) -> Hold {
        let (s, coarse) = detail::fast_guided_geometry(r);
        let (fx, fy) = at;
        let (cx0, cy0) = (fx / s, fy / s);
        let (lw, lh) = if w == 0 || h == 0 {
            (0, 0)
        } else {
            ((fx + w).div_ceil(s) - cx0, (fy + h).div_ceil(s) - cy0)
        };
        // Each cell's range over the buffer pixels it holds.
        let mut cells = vec![(f32::INFINITY, f32::NEG_INFINITY); lw * lh];
        par::for_each_run_min(
            &mut cells,
            lw.max(1),
            par::min_rows(lw),
            &crate::par::Threads::Scoped(threads as u32),
            |j0, rows| {
                for (jj, row) in rows.chunks_exact_mut(lw.max(1)).enumerate() {
                    let cj = cy0 + j0 + jj;
                    let (y0, y1) = ((cj * s).max(fy) - fy, ((cj + 1) * s).min(fy + h) - fy);
                    for y in y0..y1 {
                        for (x, &v) in ell[y * w..(y + 1) * w].iter().enumerate() {
                            let c = &mut row[(fx + x) / s - cx0];
                            c.0 = c.0.min(v);
                            c.1 = c.1.max(v);
                        }
                    }
                }
            },
        );
        // The footprint's range: a square of cells, rows then columns.
        let reach = 2 * coarse + 1;
        let span = |i: usize, n: usize| i.saturating_sub(reach)..(i + reach + 1).min(n);
        let fold = |a: (f32, f32), b: &(f32, f32)| (a.0.min(b.0), a.1.max(b.1));
        let none = (f32::INFINITY, f32::NEG_INFINITY);
        let mut rows = vec![none; lw * lh];
        par::for_each_run_min(
            &mut rows,
            lw.max(1),
            par::min_rows(lw),
            &crate::par::Threads::Scoped(threads as u32),
            |j0, out| {
                for (jj, line) in out.chunks_exact_mut(lw.max(1)).enumerate() {
                    let src = &cells[(j0 + jj) * lw..(j0 + jj + 1) * lw];
                    for (i, o) in line.iter_mut().enumerate() {
                        *o = src[span(i, lw)].iter().fold(none, fold);
                    }
                }
            },
        );
        let mut range = vec![none; lw * lh];
        par::for_each_run_min(
            &mut range,
            lw.max(1),
            par::min_rows(lw),
            &crate::par::Threads::Scoped(threads as u32),
            |j0, out| {
                for (jj, line) in out.chunks_exact_mut(lw.max(1)).enumerate() {
                    let j = j0 + jj;
                    for (i, o) in line.iter_mut().enumerate() {
                        *o = span(j, lh).map(|jj| &rows[jj * lw + i]).fold(none, fold);
                    }
                }
            },
        );
        Hold {
            range,
            s,
            first: (cx0, cy0),
            lw,
            w,
            at,
        }
    }

    /// `ell` (the filtered `ℓ'`) held in place; the count of pixels moved.
    fn clamp(&self, ell: &mut [f32], threads: usize) -> u64 {
        let Hold {
            range,
            s,
            first: (cx0, cy0),
            lw,
            w,
            at: (fx, fy),
        } = self;
        if *w == 0 {
            return 0;
        }
        par::map_runs_min(
            ell,
            *w,
            par::min_rows(*w),
            &crate::par::Threads::Scoped(threads as u32),
            |y0, rows| {
                let mut moved = 0u64;
                for (yy, row) in rows.chunks_exact_mut(*w).enumerate() {
                    let line = &range[((fy + y0 + yy) / s - cy0) * lw..][..*lw];
                    for (x, v) in row.iter_mut().enumerate() {
                        let (lo, hi) = line[(fx + x) / s - cx0];
                        // `max` then `min`, never `clamp`: no range is empty
                        // (every cell holds a pixel), and nothing here panics.
                        let held = v.max(lo).min(hi);
                        moved += u64::from(held.to_bits() != v.to_bits());
                        *v = held;
                    }
                }
                moved
            },
        )
        .into_iter()
        .sum()
    }
}

/// The smoothing's part of the op's report line.
pub(crate) fn describe(plan: &Plan, ran: &Ran) -> String {
    let share = |n: u64| 100.0 * n as f64 / ran.pixels.max(1) as f64;
    let (sub, coarse) = detail::fast_guided_geometry(plan.radius_px);
    let parts = match plan.parts {
        Parts::LuminanceAndChroma => "luminance and chroma",
        Parts::Chroma => "chroma only (the op's luminance change is its local contrast)",
        Parts::Decision => {
            return format!(
                "smoothed by deciding on chroma smoothed: radius {} ({} px; subsampled {sub}×, coarse radius {coarse}), strength {:.2}, ε {:.2e} (the stage's units²); the op changed {:.1}% of pixels, {} at the floor{}{}",
                plan.smoothing.radius,
                plan.radius_px,
                plan.smoothing.strength,
                plan.eps_decision,
                share(ran.moved),
                ran.floored,
                signed(ran, "measured by their magnitudes"),
                near(ran),
            );
        }
    };
    let held = if plan.held {
        ", held in the input's range"
    } else {
        ""
    };
    format!(
        "smoothed {parts}{held}: radius {} ({} px; subsampled {sub}×, coarse radius {coarse}), strength {:.2}, ε luminance {:.2e} and chroma {:.2e} stops², moved {:.1}% of pixels, {} at the floor{}{}",
        plan.smoothing.radius,
        plan.radius_px,
        plan.smoothing.strength,
        plan.eps_luma,
        plan.eps_chroma,
        share(ran.moved),
        ran.floored,
        signed(ran, "their change taken whole as remainder"),
        near(ran),
    )
}

/// The report's clauses for the pixels near zero and those whose gain the
/// hold moved (E63); nothing when there were none.
fn near(ran: &Ran) -> String {
    let mut s = String::new();
    if ran.near > 0 {
        s += &format!(
            ", {} near zero (their change taken whole as remainder)",
            ran.near
        );
    }
    if ran.held > 0 {
        s += &format!(
            ", {} with the smoothed gain held in its footprint's range",
            ran.held
        );
    }
    s
}

/// The report's clause for the pixels with a negative channel; nothing
/// when there were none, so a frame without one reads as it always did.
fn signed(ran: &Ran, how: &str) -> String {
    if ran.signed == 0 {
        String::new()
    } else {
        format!(", {} with a negative channel ({how})", ran.signed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A few ulps of the larger magnitude.
    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 4.0 * f32::EPSILON * a.abs().max(b.abs()).max(1.0)
    }

    /// The field, unsmoothed, gives the op's output back: colour and grey,
    /// pixels at the floor included (a black input, a black output).
    #[test]
    fn an_unsmoothed_field_is_the_ops_output() {
        let weights = [0.2290, 0.6917, 0.0793];
        let input = [
            0.20, 0.40, 0.60, 0.0, 0.0, 0.0, 0.9, 0.1, 0.05, 0.5, 0.5, 0.5, 1e-7, 0.0, 2e-7,
        ];
        let out = [
            0.25, 0.38, 0.70, 0.1, 0.05, 0.0, 0.8, 0.3, 0.02, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3,
        ];
        for site in [Site::Apply, Site::Kept, Site::Transfer] {
            for ch in [3usize, 1] {
                let (inp, o) = (&input[..15 / 3 * ch], &out[..15 / 3 * ch]);
                let f = field(inp, o, ch, weights, site);
                // At the floor where ℓ is kept; near zero (E63) where it is
                // filtered or transferred.
                let caught = if site == Site::Kept {
                    f.floored
                } else {
                    f.near
                };
                assert!(caught >= 2, "{site:?} {ch}: {caught}");
                let mut back = inp.to_vec();
                reapply(&mut back, inp, ch, &f.ell, &f.rest, 1);
                for (b, e) in back.iter().zip(o) {
                    assert!(close(*b, *e), "{ch}: {b} against {e}");
                    assert!(b.is_finite());
                }
            }
        }
    }

    /// A pure brightness change leaves no remainder: `Δc` is 0 up to
    /// rounding, so smoothing it changes no colour.
    #[test]
    fn a_brightness_change_has_no_remainder() {
        let weights = [0.2126, 0.7152, 0.0722];
        let input = [0.2, 0.4, 0.6, 0.7, 0.1, 0.3];
        let out: Vec<f32> = input.iter().map(|v| v * 0.5).collect();
        for plane in field(&input, &out, 3, weights, Site::Apply).rest {
            for v in plane {
                assert!(v.abs() < 1e-6, "{v}");
            }
        }
    }

    /// The field as it was before Pass 126, kept here to hold the claim
    /// that a pixel with no negative channel is untouched by it.
    fn field_before_126(pi: &[f32], po: &[f32], weights: [f32; 3]) -> (f32, f32, Vec<f32>) {
        let (yi, yo) = (luma(pi, weights), luma(po, weights));
        let l = (yo.max(FLOOR) / yi.max(FLOOR)).log2();
        let l = if l.abs() > ELL_MAX {
            l.clamp(-ELL_MAX, ELL_MAX)
        } else {
            l
        };
        let g = l.exp2();
        let rest = (0..pi.len()).map(|k| po[k] - pi[k] * g).collect();
        (yi.max(GUIDE_FLOOR).log2(), l, rest)
    }

    /// Index-seeded values in `lo..hi`.
    fn values(n: usize, seed: u32, lo: f32, hi: f32) -> Vec<f32> {
        (0..n as u32)
            .map(|i| {
                let mut x = (i ^ seed.wrapping_mul(0x9E37_79B9)).wrapping_mul(0x85EB_CA6B);
                x ^= x >> 15;
                x = x.wrapping_mul(0xC2B2_AE35);
                x ^= x >> 13;
                lo + (hi - lo) * (x as f32 / u32::MAX as f32)
            })
            .collect()
    }

    /// Pass 126 and E63: wherever no input channel is negative and the
    /// pixel is not near zero, the field is the one before either pass, bit
    /// for bit, at every site; where `ℓ` is kept (Dehaze), at every pixel
    /// with no negative input, whatever the output. A pixel near zero (an
    /// output channel below 0, a luma below the guide's floor, a change past
    /// [`NEAR_STOPS`]) takes `ℓ = 0` and its whole change as remainder.
    #[test]
    fn a_pixel_with_no_negative_input_keeps_its_field() {
        let weights = [0.2290, 0.6917, 0.0793];
        let input = values(3 * 4096, 1, 0.0, 1.5);
        let out = values(3 * 4096, 2, -0.2, 1.5);
        for site in [Site::Apply, Site::Kept, Site::Transfer] {
            let f = field(&input, &out, 3, weights, site);
            assert_eq!(f.signed, 0);
            let mut near = 0u64;
            for (p, (pi, po)) in input
                .as_chunks::<3>()
                .0
                .iter()
                .zip(out.as_chunks::<3>().0)
                .enumerate()
            {
                let (yi, yo) = (luma(pi, weights), luma(po, weights));
                if site != Site::Kept && near_zero(yi, yo, po, false) {
                    near += 1;
                    assert_eq!(f.ell[p], 0.0, "{site:?} {p}");
                    for k in 0..3 {
                        assert_eq!(f.rest[k][p].to_bits(), (po[k] - pi[k]).to_bits());
                    }
                    continue;
                }
                let (guide, l, rest) = field_before_126(pi, po, weights);
                assert_eq!(f.luminance[p].to_bits(), guide.to_bits(), "{site:?} {p}");
                assert_eq!(f.ell[p].to_bits(), l.to_bits(), "{site:?} {p}");
                for (k, r) in rest.iter().enumerate() {
                    assert_eq!(f.rest[k][p].to_bits(), r.to_bits(), "{site:?} {p} {k}");
                }
            }
            assert_eq!(f.near, near, "{site:?}");
            if site == Site::Kept {
                assert_eq!(near, 0);
            } else {
                // About 31% of the outputs have a channel below 0.
                assert!(near > 800 && near < 4096, "{site:?}: {near}");
            }
        }
    }

    /// Pass 126, the repro's sources: an input whose luma cancels to 0 or
    /// below while its channels stay large made `ℓ` about 16 stops and
    /// `Δc` about 1e4. In `apply` it takes no gain, its whole change is
    /// remainder; in `transfer` its gain is the magnitudes' and `Δc` stays
    /// within `|out| + Ŷ_out / w_min`. Either way it is counted, finite and
    /// given back unsmoothed.
    #[test]
    fn a_negative_input_has_a_bounded_field() {
        let weights = [0.2290, 0.6917, 0.0793];
        // `Y_in` = −1.7e-4, then 0, then a lone −0.0005 on a dark pixel.
        let input = [
            -0.136, 0.025, 0.168, 0.1, -0.0331, 0.0, 0.001, 0.0002, -0.0005,
        ];
        let out: Vec<f32> = input.iter().map(|v| v + 0.065).collect();
        let w_min = weights.iter().fold(f32::INFINITY, |a, w| a.min(*w));
        for site in [Site::Apply, Site::Kept, Site::Transfer] {
            let f = field(&input, &out, 3, weights, site);
            assert_eq!(f.signed, 3, "{site:?}");
            for (p, (pi, po)) in input
                .as_chunks::<3>()
                .0
                .iter()
                .zip(out.as_chunks::<3>().0)
                .enumerate()
            {
                assert!(f.ell[p].is_finite() && f.luminance[p].is_finite());
                let bound =
                    (0..3).fold(0.0f32, |a, k| a.max(po[k].abs())) + magnitude(po, weights) / w_min;
                for k in 0..3 {
                    let r = f.rest[k][p];
                    match site {
                        Site::Apply | Site::Kept => {
                            assert_eq!(f.ell[p], 0.0);
                            assert_eq!(r.to_bits(), (po[k] - pi[k]).to_bits());
                        }
                        Site::Transfer => assert!(r.abs() <= bound * 1.0001, "{p} {k}: {r}"),
                    }
                }
            }
            let mut back = input.to_vec();
            reapply(&mut back, &input, 3, &f.ell, &f.rest, 1);
            for (b, e) in back.iter().zip(&out) {
                assert!(close(*b, *e), "{site:?}: {b} against {e}");
            }
        }
    }

    /// Pass 126: the decision copy of a frame with no negative sample is the
    /// one before the pass, bit for bit (its luma the signed one); with a
    /// strongly negative channel beside a dark edge, the copy's hue moves
    /// less than 0.5° (the signed luma moved it 1.5°: the diagnosis of F1's
    /// miss, the gradient's seam).
    #[test]
    fn the_decision_copy_reads_negatives_by_their_magnitudes() {
        let weights = [0.2290, 0.6917, 0.0793];
        let plan = plan(
            AdjustmentSmoothing {
                radius: 0.1,
                strength: 1.0,
            },
            Parts::Decision,
            false,
            48,
        );
        let (w, h) = (48usize, 48usize);
        // Without a negative: against the signed luma's copy, computed here,
        // at a size of one run and at one of several.
        for (w, h) in [(w, h), (96, 160)] {
            let input = values(3 * w * h, 3, 0.0, 1.2);
            let copy = smooth_chroma(&input, (w, h), (0, 0), weights, &plan, 3);
            let y: Vec<f32> = input
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| luma(p, weights))
                .collect();
            for k in 0..3 {
                let mut c: Vec<f32> = input
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(&y)
                    .map(|(p, y)| p[k] - y)
                    .collect();
                let guide = c.clone();
                filter(
                    &guide,
                    &mut c,
                    (w, h),
                    (0, 0),
                    plan.radius_px,
                    plan.eps_decision,
                    false,
                    1,
                );
                for (i, v) in c.iter().enumerate() {
                    assert_eq!(copy[i * 3 + k].to_bits(), (y[i] + v).to_bits(), "{i} {k}");
                }
            }
        }
        // Rec.2020's green in P3 (encoded) above a near-black half, the blue
        // rising along x: the copy keeps each pixel's hue.
        let input: Vec<f32> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                if y < h / 2 {
                    [-3.66, 1.03, 0.02 + 0.004 * x as f32]
                } else {
                    [1e-4, 2e-4, 1e-4]
                }
            })
            .collect();
        let copy = smooth_chroma(&input, (w, h), (0, 0), weights, &plan, 3);
        let hue = |p: &[f32]| {
            let (g, b) = (p[1].max(0.0), p[2].max(0.0));
            60.0 * (2.0 + b / g)
        };
        for x in 0..w {
            let i = (h / 2 - 1) * w + x;
            let (a, b) = (hue(&input[3 * i..3 * i + 3]), hue(&copy[3 * i..3 * i + 3]));
            assert!((a - b).abs() < 0.5, "x {x}: hue {a} → {b}");
        }
    }

    /// Pass 126: a pure brightness change on a pixel with mixed signs, as
    /// `transfer` reads it, still leaves no remainder (its gain is the
    /// magnitudes' ratio, which a gain keeps).
    #[test]
    fn a_brightness_change_with_mixed_signs_has_no_remainder_in_transfer() {
        let weights = [0.2290, 0.6917, 0.0793];
        let input = [-0.136, 0.025, 0.168, 0.4, -0.05, 0.2];
        let out: Vec<f32> = input.iter().map(|v| v * 0.5).collect();
        let f = field(&input, &out, 3, weights, Site::Transfer);
        for plane in f.rest {
            for v in plane {
                assert!(v.abs() < 1e-6, "{v}");
            }
        }
    }

    // ── E63: a pixel near zero, and the hold ────────────────────────────────

    /// E63's fixture: a dark, noisy ramp, `lo…hi` (the stage's values) along
    /// x on a log scale, each channel scaled by `1 ± noise` (index-seeded)
    /// and a warm cast; nothing below 0.
    fn dark_ramp((w, h): (usize, usize), lo: f32, hi: f32, noise: f32, seed: u32) -> Vec<f32> {
        let u = values(3 * w * h, seed, -1.0, 1.0);
        (0..w * h)
            .flat_map(|p| {
                let x = p % w;
                let base = lo * (hi / lo).powf(x as f32 / (w - 1) as f32);
                let u = &u;
                [1.05f32, 1.0, 0.9]
                    .into_iter()
                    .enumerate()
                    .map(move |(k, cast)| (base * (1.0 + noise * u[3 * p + k]) * cast).max(0.0))
            })
            .collect()
    }

    /// [`Tone`](crate::color::grade::Tone)'s offset at Shadows and Blacks,
    /// as the op computes it, added to every channel.
    fn tone(input: &[f32], shadows: f32, blacks: f32, weights: [f32; 3]) -> Vec<f32> {
        use crate::color::grade_run::{TONE_BLACKS, TONE_SCALES, TONE_SHADOWS};
        let ss = |[a, b]: [f32; 2], x: f32| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        input
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| {
                let l = luma(p, weights);
                let d = TONE_SCALES[0] * shadows * (1.0 - ss(TONE_SHADOWS, l))
                    + TONE_SCALES[1] * blacks * (1.0 - ss(TONE_BLACKS, l));
                [p[0] + d, p[1] + d, p[2] + d]
            })
            .collect()
    }

    /// E63: an additive op taking a dark pixel to (or past) 0 from a
    /// positive input is near zero: `ℓ = 0`, its change whole as remainder,
    /// and the unsmoothed field gives the output back. Before, `ℓ` was about
    /// −17 stops at the first pixel.
    #[test]
    fn a_near_zero_output_takes_its_change_as_remainder() {
        let weights = [0.2290, 0.6917, 0.0793];
        let input = [0.020, 0.018, 0.015, 0.30, 0.28, 0.25, 0.010, 0.012, 0.011];
        // A dark pixel with one channel taken past 0, a mid one darkened
        // by 0.28 stops, a dark one taken past 0 on every channel.
        let out = [
            0.0002, 0.0, -0.003, 0.25, 0.23, 0.20, -0.015, -0.013, -0.014,
        ];
        for site in [Site::Apply, Site::Transfer] {
            let f = field(&input, &out, 3, weights, site);
            assert_eq!(f.near, 2, "{site:?}");
            for p in [0usize, 2] {
                assert_eq!(f.ell[p], 0.0);
                for k in 0..3 {
                    assert_eq!(
                        f.rest[k][p].to_bits(),
                        (out[3 * p + k] - input[3 * p + k]).to_bits()
                    );
                }
            }
            // The mid pixel keeps its gain.
            assert!(f.ell[1] < -0.2 && f.ell[1] > -0.4, "{}", f.ell[1]);
            let mut back = input.to_vec();
            reapply(&mut back, &input, 3, &f.ell, &f.rest, 1);
            for (b, e) in back.iter().zip(&out) {
                assert!(close(*b, *e), "{site:?}: {b} against {e}");
            }
        }
        // Dehaze's `ℓ` is never filtered: it keeps its arithmetic.
        let f = field(&input, &out, 3, weights, Site::Kept);
        assert_eq!(f.near, 0);
        assert!(f.ell[0] < -8.0);
    }

    /// E63, the report's bars on a dark noisy ramp under a smoothed Tone
    /// (radius 6 and 16 px; the fast guided filter at `s` 1 and 4): Shadows
    /// −0.1 and −1 and Blacks −1, which only darken, leave no sample more
    /// than 1/16 above the larger of its input and the op's own output, and
    /// whiten nothing (all three channels ≥ 0.98 where the op's output has a
    /// luma under 0.5). Before E63 the same runs reached 46–82 (a gain the
    /// filter extrapolated where Tone took a pixel to 0) and whitened up to
    /// 67 pixels of 6144. Shadows +1 (a lift) whitens nothing either.
    #[test]
    fn a_smoothed_tone_never_whitens_a_dark_ramp() {
        let weights = [0.2290, 0.6917, 0.0793];
        let (w, h) = (96usize, 64usize);
        for (lo, hi, noise, seed) in [(0.002f32, 0.6f32, 0.9f32, 7u32), (0.005, 0.5, 0.5, 8)] {
            let input = dark_ramp((w, h), lo, hi, noise, seed);
            for radius in [0.1f32, 0.25] {
                let plan = plan(
                    AdjustmentSmoothing {
                        radius,
                        strength: 1.0,
                    },
                    Parts::LuminanceAndChroma,
                    false,
                    h,
                );
                for (shadows, blacks) in [(-0.1f32, 0.0f32), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0)] {
                    let own = tone(&input, shadows, blacks, weights);
                    let mut calm = own.clone();
                    let ran = apply(&mut calm, &input, 3, (w, h), (0, 0), weights, &plan, 3);
                    let case = format!("{lo} {radius} shadows {shadows} blacks {blacks}");
                    assert!(ran.near > 0, "{case}: nothing near zero");
                    assert!(calm.iter().all(|v| v.is_finite()), "{case}");
                    let whitened = calm
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(own.as_chunks::<3>().0)
                        .filter(|(c, o)| luma(*o, weights) < 0.5 && c.iter().all(|v| *v >= 0.98))
                        .count();
                    assert_eq!(whitened, 0, "{case}: whitened");
                    if shadows <= 0.0 && blacks <= 0.0 {
                        let over = calm
                            .iter()
                            .zip(own.iter().zip(&input))
                            .map(|(c, (o, i))| c - o.max(*i))
                            .fold(f32::NEG_INFINITY, f32::max);
                        assert!(
                            over <= 1.0 / 16.0,
                            "{case}: {over} above the op and its input"
                        );
                    }
                }
            }
        }
    }

    /// E63: the hold keeps every pixel's `ℓ'` in the range of `ℓ` over its
    /// footprint (checked here against a direct scan of the footprint's
    /// pixels), and it is the frame's: a window of the frame padded by
    /// [`reach`] holds its inner pixels to the full frame's bytes, at 1 and 7
    /// threads alike.
    #[test]
    fn the_hold_is_the_footprints_range_regional_and_thread_free() {
        let weights = [0.2290, 0.6917, 0.0793];
        let (w, h) = (160usize, 120usize);
        let input = dark_ramp((w, h), 0.002, 0.6, 0.9, 11);
        let own = tone(&input, -0.4, -0.5, weights);
        let plan = plan(
            AdjustmentSmoothing {
                radius: 0.1,
                strength: 1.0,
            },
            Parts::LuminanceAndChroma,
            false,
            h,
        );
        let (s, coarse) = detail::fast_guided_geometry(plan.radius_px);
        assert!(s > 1, "a subsampled filter: s {s}");

        // The range, against a scan of the footprint.
        let f = field(&input, &own, 3, weights, Site::Apply);
        let hold = Hold::of(&f.ell, (w, h), (0, 0), plan.radius_px, 5);
        let mut wide = vec![0f32; w * h];
        for (i, v) in wide.iter_mut().enumerate() {
            *v = if i.is_multiple_of(2) { 99.0 } else { -99.0 };
        }
        let held = hold.clamp(&mut wide, 3);
        assert_eq!(held as usize, w * h);
        let cells = |c: usize, n: usize| {
            let lo = c.saturating_sub(2 * coarse + 1) * s;
            lo..((c + 2 * coarse + 2) * s).min(n)
        };
        for y in (0..h).step_by(7) {
            for x in (0..w).step_by(5) {
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for yy in cells(y / s, h) {
                    for xx in cells(x / s, w) {
                        lo = lo.min(f.ell[yy * w + xx]);
                        hi = hi.max(f.ell[yy * w + xx]);
                    }
                }
                let want = if (y * w + x).is_multiple_of(2) {
                    hi
                } else {
                    lo
                };
                assert_eq!(wide[y * w + x].to_bits(), want.to_bits(), "{x} {y}");
            }
        }

        // The frame's, on any thread count.
        let run = |at: (usize, usize), (rw, rh): (usize, usize), threads: usize| {
            let cut = |p: &[f32]| -> Vec<f32> {
                (at.1..at.1 + rh)
                    .flat_map(|y| {
                        p[(y * w + at.0) * 3..(y * w + at.0 + rw) * 3]
                            .iter()
                            .copied()
                    })
                    .collect()
            };
            let (inp, mut out) = (cut(&input), cut(&own));
            let ran = apply(&mut out, &inp, 3, (rw, rh), at, weights, &plan, threads);
            (out, ran)
        };
        let (full, ran) = run((0, 0), (w, h), 1);
        assert!(ran.near > 0 && ran.held > 0, "{ran:?}");
        assert!(run((0, 0), (w, h), 7).0 == full, "1 thread = 7");
        let margin = reach(&plan);
        let (x0, y0, rw, rh) = (50usize, 40usize, 40usize, 30usize);
        let at = (x0 - margin, y0 - margin);
        let size = (rw + 2 * margin, rh + 2 * margin);
        assert!(at.0 + size.0 <= w && at.1 + size.1 <= h, "the window fits");
        for threads in [1usize, 7] {
            let (window, _) = run(at, size, threads);
            for y in 0..rh {
                for x in 0..rw {
                    for k in 0..3 {
                        let a = window[((y + margin) * size.0 + x + margin) * 3 + k];
                        let b = full[((y0 + y) * w + x0 + x) * 3 + k];
                        assert_eq!(a.to_bits(), b.to_bits(), "{threads}: {x} {y} {k}");
                    }
                }
            }
        }
    }
}
