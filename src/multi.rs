//! Multi-image rows (Photoshop's Align Layers / Merge to HDR / focus
//! stacking): three calls over [`RasterRef`] pictures — a PNG, TIFF or
//! JPEG XL, by path or by bytes, the variant naming the format. No other
//! input format is taken and nothing is sniffed into another.
//!
//! Conventions, stated once here and on each type:
//!
//! - **Alignment sign.** [`AlignReport::shift_px`] is the shift `s` such
//!   that `reference(p) ≈ moving(p − s)` for a pixel `p` of the reference.
//!   [`HdrFrame::shift_px`] is read the same way: the frame is sampled at
//!   `p − shift_px` for output pixel `p`.
//! - **HDR merge model.** A frame's sample is taken into linear PixlRGB
//!   (alpha dropped; item 7). For a linear value `v` the encoded estimate is
//!   `z = clamp(v, 0, 1)^(1/2.2)`, the Debevec-style triangle weight is
//!   `w(z) = z·(1 − z)` (0 at either clipped end), and the radiance sample
//!   is `v / 2^ev`. The output is the weighted average over the frames
//!   whose shifted sample lands in-frame, per channel; a pixel with zero
//!   total weight is `0.0`. Shifting is direct integer sampling (nearest,
//!   no interpolation).
//! - **Focus stacking is modality-neutral.** It works on the decoded
//!   integer buffers as stored — no colour conversion — and copies the
//!   winning frame's bytes bit-exactly. Energy is a Laplacian magnitude of
//!   a BT.709 luma plane, 5×5 box-blurred; argmax ties go to the lowest
//!   frame index.
//!
//! Outputs are bit-identical at any thread count: per-pixel work is cut
//! into runs of whole pixels or rows, per-shift correlation sums are
//! `f64` sums taken in a fixed order inside each shift, focus counts are
//! integers merged in run order, and the HDR average sums frames in
//! index order inside each pixel.

use crate::analyze::weight_units;
use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::request::Resampler;

// ── Shared validation / decoding ─────────────────────────────────────────────

// ── 1. Alignment ─────────────────────────────────────────────────────────────

/// What [`align_translation`] found.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AlignReport {
    /// The winning shift `[x, y]` in full-resolution pixels, with the
    /// convention `reference(p) ≈ moving(p − shift_px)`: sampling the
    /// moving picture at `p − shift_px` matches the reference at `p`.
    pub shift_px: [i32; 2],
    /// Normalised cross-correlation at the winner, `-1..=1`, measured at
    /// full resolution over the overlap. A flat (zero-variance) overlap
    /// has no correlation and reports `0.0`.
    pub score: f32,
    /// The best coarse-search NCC at any shift outside the winner's
    /// immediate neighbourhood (Chebyshev distance > 1 in scaled pixels),
    /// `-1..=1`; `-1.0` when no such shift was scored. How far the winner
    /// stands from its nearest rival.
    pub second_peak: f32,
    /// The common downscale factor of the coarse search: both luma planes
    /// were scaled by this factor (aspect preserved) so each long side is
    /// at most 256 px. `1.0` when both pictures already fit.
    pub scale_factor: f64,
}

/// The search over two luma planes `(samples, width, height)`: the model of
/// [`align_translation`], shared with the graph's `AlignTranslation`. The
/// aspect refusal names `field`.
pub(crate) fn align_luma(
    reference: (&[f32], u32, u32),
    moving: (&[f32], u32, u32),
    max_shift: [u32; 2],
    threads: usize,
    cancel: &Cancel<'_>,
    field: &str,
) -> Result<AlignReport, PixlError> {
    let (luma_ref, ref_w, ref_h) = reference;
    let (luma_mov, mov_w, mov_h) = moving;
    // Same-scene brackets and crops share an aspect (to rounding).
    let ar_ref = ref_w as f64 / ref_h as f64;
    let ar_mov = mov_w as f64 / mov_h as f64;
    if (ar_mov - ar_ref).abs() / ar_ref > 0.01 {
        return Err(PixlError::invalid(
            field,
            format!(
                "the moving picture is {}x{} (aspect {ar_mov:.4}) and the reference is \
                 {}x{} (aspect {ar_ref:.4}) — aspects differ by more than 1%; alignment \
                 is for pictures of the same frame, so send a moving picture at the \
                 reference's aspect",
                mov_w, mov_h, ref_w, ref_h
            ),
        ));
    }

    // One common factor for both: each long side lands at ≤256 px, and a
    // scaled shift converts back by the same division for both pictures.
    let longest = ref_w.max(ref_h).max(mov_w).max(mov_h) as f64;
    let factor = (256.0 / longest).min(1.0);
    let scaled = |w: u32, h: u32| -> (u32, u32) {
        (
            ((w as f64 * factor).round() as u32).max(1),
            ((h as f64 * factor).round() as u32).max(1),
        )
    };
    let (rw_s, rh_s) = scaled(ref_w, ref_h);
    let (mw_s, mh_s) = scaled(mov_w, mov_h);
    let small_ref = crate::resize::resize_f32(
        luma_ref.to_vec(),
        ref_w,
        ref_h,
        1,
        rw_s,
        rh_s,
        Resampler::Bilinear,
        threads,
    )?;
    let small_mov = crate::resize::resize_f32(
        luma_mov.to_vec(),
        mov_w,
        mov_h,
        1,
        mw_s,
        mh_s,
        Resampler::Bilinear,
        threads,
    )?;
    cancel.check("align")?;

    // Scaled search bound, clamped to shifts that can overlap at all.
    let bound = |axis: usize, dim: u32| -> i32 {
        let scaled_bound = (max_shift[axis] as f64 * factor).ceil() as i32;
        scaled_bound.min(dim as i32)
    };
    let (max_sx, max_sy) = (bound(0, rw_s.max(mw_s)), bound(1, rh_s.max(mh_s)));
    let ((sx_s, sy_s, _), second) = ncc_search(
        &small_ref, rw_s, rh_s, &small_mov, mw_s, mh_s, -max_sx, max_sx, -max_sy, max_sy, threads,
    );
    cancel.check("align")?;

    // Refine ±2 px at each doubling of the scale up to full resolution: a
    // coarse winner is only good to about a pixel of its own level. Each
    // centre is held inside the caller's bound, so the range is never empty
    // and max_shift [0, 0] scores only shift 0.
    let held =
        |s: i32, ratio: f64, bound: i32| ((s as f64 * ratio).round() as i32).clamp(-bound, bound);
    let (mx, my) = (
        max_shift[0].min(i32::MAX as u32) as i32,
        max_shift[1].min(i32::MAX as u32) as i32,
    );
    let around = |centre: i32, bound: i32| {
        (
            centre.saturating_sub(2).max(-bound),
            centre.saturating_add(2).min(bound),
        )
    };
    let (mut at, mut sx, mut sy) = (factor, sx_s, sy_s);
    let score = loop {
        let next = (at * 2.0).min(1.0);
        let level = |luma: &[f32], w: u32, h: u32| -> Result<(Vec<f32>, u32, u32), PixlError> {
            let (lw, lh) = (
                ((w as f64 * next).round() as u32).max(1),
                ((h as f64 * next).round() as u32).max(1),
            );
            let small = crate::resize::resize_f32(
                luma.to_vec(),
                w,
                h,
                1,
                lw,
                lh,
                Resampler::Bilinear,
                threads,
            )?;
            Ok((small, lw, lh))
        };
        let resized = if next < 1.0 {
            Some((
                level(luma_ref, ref_w, ref_h)?,
                level(luma_mov, mov_w, mov_h)?,
            ))
        } else {
            None
        };
        let (a, aw, ah, b, bw, bh) = match &resized {
            Some(((a, aw, ah), (b, bw, bh))) => (a.as_slice(), *aw, *ah, b.as_slice(), *bw, *bh),
            None => (luma_ref, ref_w, ref_h, luma_mov, mov_w, mov_h),
        };
        let bound = |max: i32| (max as f64 * next).ceil() as i32;
        let (bx, by) = (bound(mx), bound(my));
        let (x_lo, x_hi) = around(held(sx, next / at, bx), bx);
        let (y_lo, y_hi) = around(held(sy, next / at, by), by);
        let ((x, y, score), _) = ncc_search(a, aw, ah, b, bw, bh, x_lo, x_hi, y_lo, y_hi, threads);
        cancel.check("align")?;
        (at, sx, sy) = (next, x, y);
        if next >= 1.0 {
            break score;
        }
    };

    Ok(AlignReport {
        shift_px: [sx, sy],
        score: score as f32,
        second_peak: second.clamp(-1.0, 1.0) as f32,
        scale_factor: factor,
    })
}

/// NCC of `a(p)` against `b(p − s)` over their overlap, or `None` when the
/// overlap holds fewer than 4 samples or either side is flat (zero
/// variance: the correlation is undefined, not 0 or 1). The sums are
/// `f64`, taken in row order inside the shift, so the score is the same
/// however the candidate search is cut across threads.
#[expect(clippy::too_many_arguments)]
fn ncc_at(
    a: &[f32],
    aw: u32,
    ah: u32,
    b: &[f32],
    bw: u32,
    bh: u32,
    sx: i32,
    sy: i32,
) -> Option<f64> {
    let (aw, ah, bw, bh) = (aw as i32, ah as i32, bw as i32, bh as i32);
    let x_lo = sx.max(0);
    let x_hi = (sx + bw).min(aw);
    let y_lo = sy.max(0);
    let y_hi = (sy + bh).min(ah);
    if x_hi <= x_lo || y_hi <= y_lo {
        return None;
    }
    let n = ((x_hi - x_lo) * (y_hi - y_lo)) as f64;
    if n < 4.0 {
        return None;
    }
    let (mut sa, mut sb) = (0.0f64, 0.0f64);
    for y in y_lo..y_hi {
        let a_row = (y * aw + x_lo) as usize;
        let b_row = ((y - sy) * bw + (x_lo - sx)) as usize;
        for k in 0..(x_hi - x_lo) as usize {
            sa += a[a_row + k] as f64;
            sb += b[b_row + k] as f64;
        }
    }
    let (ma, mb) = (sa / n, sb / n);
    let (mut va, mut vb, mut cov) = (0.0f64, 0.0f64, 0.0f64);
    for y in y_lo..y_hi {
        let a_row = (y * aw + x_lo) as usize;
        let b_row = ((y - sy) * bw + (x_lo - sx)) as usize;
        for k in 0..(x_hi - x_lo) as usize {
            let da = a[a_row + k] as f64 - ma;
            let db = b[b_row + k] as f64 - mb;
            va += da * da;
            vb += db * db;
            cov += da * db;
        }
    }
    let denom = (va * vb).sqrt();
    if denom <= 0.0 {
        return None;
    }
    let score = cov / denom;
    if score.is_finite() {
        Some(score.clamp(-1.0, 1.0))
    } else {
        None
    }
}

/// Best shift in `[sx_lo, sx_hi] × [sy_lo, sy_hi]` by NCC (ties keep the
/// first shift in row-major order: smallest `sy`, then smallest `sx`), and
/// the best score outside the winner's immediate neighbourhood. With no
/// scorable shift the winner is `(0, 0)` at `0.0`.
#[expect(clippy::too_many_arguments)]
fn ncc_search(
    a: &[f32],
    aw: u32,
    ah: u32,
    b: &[f32],
    bw: u32,
    bh: u32,
    sx_lo: i32,
    sx_hi: i32,
    sy_lo: i32,
    sy_hi: i32,
    threads: usize,
) -> ((i32, i32, f64), f64) {
    let rows = (sy_hi - sy_lo + 1).max(0) as usize;
    let cols = (sx_hi - sx_lo + 1).max(0) as usize;
    if rows == 0 || cols == 0 {
        return ((0, 0, 0.0), 0.0);
    }
    // Candidate scoring by shift rows; each shift's sums are computed
    // whole by one run, in that run, so the score cannot depend on the cut.
    let per_row: Vec<Vec<(i32, i32, f64)>> = crate::par::map_ranges_min(
        rows,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut out = Vec::with_capacity(count * cols);
            for r in first..first + count {
                let sy = sy_lo + r as i32;
                for c in 0..cols {
                    let sx = sx_lo + c as i32;
                    if let Some(s) = ncc_at(a, aw, ah, b, bw, bh, sx, sy) {
                        out.push((sx, sy, s));
                    }
                }
            }
            out
        },
    );
    let mut best: Option<(i32, i32, f64)> = None;
    let mut second = f64::NEG_INFINITY;
    // Candidates arrive in the sequential scan order (runs in order, shifts
    // in order), so the tie rule is the sequential one at any thread count.
    let candidates: Vec<(i32, i32, f64)> = per_row.into_iter().flatten().collect();
    for &(sx, sy, s) in &candidates {
        if best.is_none_or(|(_, _, bs)| s > bs) {
            best = Some((sx, sy, s));
        }
    }
    let Some((bx, by, bs)) = best else {
        return ((0, 0, 0.0), 0.0);
    };
    for &(sx, sy, s) in &candidates {
        if ((sx - bx).abs() > 1 || (sy - by).abs() > 1) && s > second {
            second = s;
        }
    }
    ((bx, by, bs), if second.is_finite() { second } else { -1.0 })
}

/// The best integer shift `s` with `reference(p) ≈ moving(p − s)`, searching
/// `|sx| ≤ max_sx`, `|sy| ≤ max_sy`, on single-plane luma buffers: the
/// sequential core of [`align_translation`]'s searches (one thread, so a
/// test's expectation is a hand computation).
#[cfg_attr(not(test), allow(dead_code))]
#[expect(clippy::too_many_arguments)]
fn ncc_best(
    a: &[f32],
    aw: u32,
    ah: u32,
    b: &[f32],
    bw: u32,
    bh: u32,
    max_sx: u32,
    max_sy: u32,
) -> (i32, i32, f32) {
    let ((sx, sy, s), _) = ncc_search(
        a,
        aw,
        ah,
        b,
        bw,
        bh,
        -(max_sx as i32),
        max_sx as i32,
        -(max_sy as i32),
        max_sy as i32,
        1,
    );
    (sx, sy, s as f32)
}

// ── 2. HDR merge ─────────────────────────────────────────────────────────────

/// The merge of linear RGB frames `(samples, width, height)` (3 channels)
/// onto an `out.0 × out.1` canvas: the model of [`merge_hdr`], shared with
/// the graph's `MergeHdr`. `evs` and `shifts` are per frame.
pub(crate) fn merge_linear(
    frames: &[(&[f32], u32, u32)],
    evs: &[f32],
    shifts: &[[i32; 2]],
    out: (u32, u32),
    threads: usize,
) -> Vec<f32> {
    let (out_w, out_h) = out;
    let inv_exposure: Vec<f32> = evs.iter().map(|&ev| f32::powf(0.5, ev)).collect();
    let n = out_w as usize * out_h as usize;
    let mut out = vec![0.0f32; n * 3];
    crate::par::for_each_run(&mut out, 3, threads, |first, run| {
        for (i, px) in run.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let p = first + i;
            let (x, y) = ((p % out_w as usize) as i64, (p / out_w as usize) as i64);
            let mut sum = [0.0f32; 3];
            let mut wsum = [0.0f32; 3];
            hdr_samples(frames, shifts, (x, y), |k, c, v, w| {
                sum[c] += w * (v * inv_exposure[k]);
                wsum[c] += w;
            });
            for c in 0..3 {
                // Zero total weight (clipped everywhere it is covered, or
                // covered nowhere): 0.0, as stated.
                px[c] = if wsum[c] > 0.0 { sum[c] / wsum[c] } else { 0.0 };
            }
        }
    });
    out
}

/// What output pixel `(x, y)` takes of each frame: `take(frame, channel,
/// value, weight)` for every sample in-frame and of weight above 0, frames in
/// order.
#[inline]
fn hdr_samples(
    frames: &[(&[f32], u32, u32)],
    shifts: &[[i32; 2]],
    (x, y): (i64, i64),
    mut take: impl FnMut(usize, usize, f32, f32),
) {
    for (k, &(linear, fw, fh)) in frames.iter().enumerate() {
        // i64: a stated shift near i32::MIN must not wrap the subtraction.
        let (sx, sy) = (x - i64::from(shifts[k][0]), y - i64::from(shifts[k][1]));
        if sx < 0 || sy < 0 || sx >= i64::from(fw) || sy >= i64::from(fh) {
            continue;
        }
        let base = (sy as usize * fw as usize + sx as usize) * 3;
        for c in 0..3 {
            let v = linear[base + c];
            let w = hdr_weight(v);
            if w > 0.0 {
                take(k, c, v, w);
            }
        }
    }
}

/// How much of one frame a merge or a stack used.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FrameShare {
    /// This frame's weight over every frame's, `0..=1`.
    pub weight: f32,
    /// The share of the picture's pixels where this frame's weight is the
    /// largest, ties to the earliest frame; a pixel no frame weighs is no
    /// one's.
    pub largest: f32,
}

/// How much of each frame went into a merge or a stack.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FrameUseReport {
    /// One per frame, in edge order.
    pub frames: Vec<FrameShare>,
}

impl FrameUseReport {
    /// From each frame's weight units and largest pixels, over `pixels`.
    pub(crate) fn of(units: &[u64], largest: &[u64], pixels: usize) -> FrameUseReport {
        // A picture no frame weighs anywhere has shares of 0.
        let all = units.iter().sum::<u64>().max(1) as f64;
        FrameUseReport {
            frames: units
                .iter()
                .zip(largest)
                .map(|(&w, &n)| FrameShare {
                    weight: (w as f64 / all) as f32,
                    largest: (n as f64 / pixels as f64) as f32,
                })
                .collect(),
        }
    }
}

/// What [`merge_linear`] takes of each frame: its weights summed over the
/// channels, and each pixel given to the frame that weighs most there. The
/// sums are whole weight units, the same at any thread count.
pub(crate) fn merge_use(
    frames: &[(&[f32], u32, u32)],
    shifts: &[[i32; 2]],
    out: (u32, u32),
    threads: usize,
) -> FrameUseReport {
    let (out_w, n) = (out.0 as usize, out.0 as usize * out.1 as usize);
    let parts = crate::par::map_ranges_min(
        n,
        crate::par::MIN_UNITS_PER_RUN,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut units = vec![0u64; frames.len()];
            let mut largest = vec![0u64; frames.len()];
            let mut here = vec![0u64; frames.len()];
            for p in first..first + count {
                here.fill(0);
                let at = ((p % out_w) as i64, (p / out_w) as i64);
                hdr_samples(frames, shifts, at, |k, _, _, w| here[k] += weight_units(w));
                let mut best = None;
                for (k, &w) in here.iter().enumerate() {
                    units[k] += w;
                    if w > best.map_or(0, |(_, b)| b) {
                        best = Some((k, w));
                    }
                }
                if let Some((k, _)) = best {
                    largest[k] += 1;
                }
            }
            (units, largest)
        },
    );
    let mut units = vec![0u64; frames.len()];
    let mut largest = vec![0u64; frames.len()];
    for (u, l) in parts {
        units.iter_mut().zip(u).for_each(|(a, b)| *a += b);
        largest.iter_mut().zip(l).for_each(|(a, b)| *a += b);
    }
    FrameUseReport::of(&units, &largest, n)
}

/// Debevec triangle weight of one linear sample: with the stated encoded
/// estimate `z = clamp(v, 0, 1)^(1/2.2)`, `w = z·(1 − z)` — 0 at either
/// clipped end (and for an out-of-range `v`, which clamps to an end).
fn hdr_weight(v: f32) -> f32 {
    let z = v.clamp(0.0, 1.0).powf(1.0 / 2.2);
    z * (1.0 - z)
}

// ── 3. Focus stacking ────────────────────────────────────────────────────────

/// Blurred focus energy of one luma plane: `|4·c − up − down − left −
/// right|` (neighbours clamped to the edge), then a 5×5 box blur (taps
/// clamped to the edge, summed in tap order, divided by 25).
pub(crate) fn stack_energy(luma: &[f32], w: u32, h: u32, threads: usize) -> Vec<f32> {
    let (w, h) = (w as usize, h as usize);
    let at = |luma: &[f32], x: usize, y: usize| luma[y * w + x];
    let clamp_x = |x: i32| x.clamp(0, (w - 1) as i32) as usize;
    let clamp_y = |y: i32| y.clamp(0, (h - 1) as i32) as usize;
    let n = w * h;
    let mut raw = vec![0.0f32; n];
    crate::par::for_each_run(&mut raw, 1, threads, |first, run| {
        for (i, v) in run.iter_mut().enumerate() {
            let p = first + i;
            let (x, y) = (p % w, p / w);
            let c = at(luma, x, y);
            let lap = 4.0 * c
                - at(luma, clamp_x(x as i32 - 1), y)
                - at(luma, clamp_x(x as i32 + 1), y)
                - at(luma, x, clamp_y(y as i32 - 1))
                - at(luma, x, clamp_y(y as i32 + 1));
            *v = lap.abs();
        }
    });
    let mut out = vec![0.0f32; n];
    crate::par::for_each_run(&mut out, 1, threads, |first, run| {
        for (i, v) in run.iter_mut().enumerate() {
            let p = first + i;
            let (x, y) = (p % w, p / w);
            let mut sum = 0.0f32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    sum += at(&raw, clamp_x(x as i32 + dx), clamp_y(y as i32 + dy));
                }
            }
            *v = sum / 25.0;
        }
    });
    out
}

/// The frame with the highest energy at pixel `p`; ties keep the lowest
/// index (strict `>` replacement).
pub(crate) fn winning_frame(energies: &[Vec<f32>], p: usize) -> usize {
    let mut best = 0;
    for (i, e) in energies.iter().enumerate().skip(1) {
        if e[p] > energies[best][p] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic, varied single plane.
    fn pattern(w: u32, h: u32) -> Vec<f32> {
        (0..w * h)
            .map(|p| {
                let (x, y) = ((p % w) as f32, (p / w) as f32);
                ((x * 7.0 + y * 13.0 + (x * y).sin() * 3.0).rem_euclid(11.0)) / 11.0
            })
            .collect()
    }

    /// Smooth aperiodic texture at the continuous point `(x, y)`.
    fn texture(x: f64, y: f64) -> f32 {
        (0.5 + 0.2 * (x / 53.0).sin()
            + 0.15 * (x / 131.0 + y / 37.0).sin()
            + 0.1 * (y / 29.0 + x / 211.0).sin()) as f32
    }

    #[test]
    fn a_large_pictures_shift_is_found_to_the_pixel() {
        // (width, true shift, max_shift): 40 is not a multiple of the coarse
        // step 16, and 10 sits on its bound, under one coarse pixel.
        for (w, shift, max) in [
            (4096u32, [40i32, 0i32], [200u32, 200u32]),
            (4096, [10, 0], [10, 10]),
            (2048, [37, -19], [64, 64]),
        ] {
            let h = 256u32;
            let plane = |dx: i32, dy: i32| -> Vec<f32> {
                (0..w * h)
                    .map(|p| {
                        let (x, y) = ((p % w) as i32 + dx, (p / w) as i32 + dy);
                        texture(f64::from(x), f64::from(y))
                    })
                    .collect()
            };
            // reference(p) = moving(p − s), so moving(q) = reference(q + s).
            let (reference, moving) = (plane(0, 0), plane(shift[0], shift[1]));
            let report = align_luma(
                (&reference, w, h),
                (&moving, w, h),
                max,
                2,
                &Cancel::NONE,
                "moving",
            )
            .unwrap();
            assert_eq!(report.shift_px, shift, "width {w}, max {max:?}");
        }
    }

    #[test]
    fn a_merge_recovers_the_radiance_of_synthetic_brackets() {
        // Radiances 0.25 and 2.0 at 0, +1 and −2 stops, clipped at 1: the
        // bright one is seen by the −2 frame alone. A third pixel is clipped
        // everywhere.
        let evs = [0.0f32, 1.0, -2.0];
        let frames: Vec<Vec<f32>> = evs
            .iter()
            .map(|ev| {
                [0.25f32, 2.0, 16.0]
                    .iter()
                    .flat_map(|r| [(r * 2f32.powf(*ev)).min(1.0); 3])
                    .collect()
            })
            .collect();
        let refs: Vec<(&[f32], u32, u32)> = frames.iter().map(|f| (&f[..], 3, 1)).collect();
        let out = merge_linear(&refs, &evs, &[[0, 0]; 3], (3, 1), 1);
        for (got, want) in out.iter().step_by(3).zip([0.25f32, 2.0, 0.0]) {
            assert!((got - want).abs() < 1e-6, "{got} {want}");
        }
        // Output pixel p reads each frame at p − shift.
        let ramp = [0.1f32, 0.1, 0.1, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3];
        let refs = [(&ramp[..], 3, 1); 2];
        let out = merge_linear(&refs, &[0.0; 2], &[[1, 0]; 2], (3, 1), 1);
        for (got, want) in out.iter().step_by(3).zip([0.0f32, 0.1, 0.2]) {
            assert!((got - want).abs() < 1e-6, "{got} {want}");
        }
    }

    #[test]
    fn ncc_best_recovers_a_known_shift_exactly() {
        let (w, h) = (10, 8);
        let a = pattern(w, h);
        // b(p − s) = a(p) for s = (2, −1): b's sample at q is a(q + s)
        // where that is in a, else a dull value that matches nothing.
        let s = (2i32, -1i32);
        let mut b = vec![0.37f32; (w * h) as usize];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let (ax, ay) = (x + s.0, y + s.1);
                if (0..w as i32).contains(&ax) && (0..h as i32).contains(&ay) {
                    b[(y * w as i32 + x) as usize] = a[(ay * w as i32 + ax) as usize];
                }
            }
        }
        let (sx, sy, score) = ncc_best(&a, w, h, &b, w, h, 3, 3);
        assert_eq!(
            (sx, sy),
            s,
            "shift convention: reference(p) ≈ moving(p − shift)"
        );
        assert!(score > 0.99, "score {score}");
    }

    #[test]
    fn ncc_best_unshifted_is_zero_with_score_one() {
        let (w, h) = (9, 7);
        let a = pattern(w, h);
        let (sx, sy, score) = ncc_best(&a, w, h, &a, w, h, 4, 4);
        assert_eq!((sx, sy), (0, 0));
        assert!((score - 1.0).abs() < 1e-6, "score {score}");
    }

    #[test]
    fn hdr_weight_is_zero_at_clipped_ends_and_positive_between() {
        assert_eq!(hdr_weight(0.0), 0.0);
        assert_eq!(hdr_weight(1.0), 0.0);
        assert_eq!(hdr_weight(-0.5), 0.0);
        assert_eq!(hdr_weight(2.0), 0.0);
        let mid = hdr_weight(0.25f32.powf(2.2));
        assert!(
            mid > 0.18 && mid < 0.20,
            "triangle at z=0.25 is 0.1875, got {mid}"
        );
        assert!(hdr_weight(0.5) > hdr_weight(0.05));
    }

    #[test]
    fn focus_energy_picks_the_sharp_plane_and_ties_to_first() {
        let (w, h) = (7u32, 7u32);
        let flat = vec![0.5f32; (w * h) as usize];
        let sharp: Vec<f32> = (0..w * h)
            .map(|p| {
                let (x, y) = (p % w, p / w);
                if (x + y).is_multiple_of(2) { 1.0 } else { 0.0 }
            })
            .collect();
        let e_flat = stack_energy(&flat, w, h, 1);
        let e_sharp = stack_energy(&sharp, w, h, 1);
        assert!(e_flat.iter().all(|&v| v == 0.0));
        let centre = (h / 2 * w + w / 2) as usize;
        assert!(e_sharp[centre] > 0.0);
        let energies = vec![e_flat.clone(), e_sharp];
        assert_eq!(winning_frame(&energies, centre), 1);
        let tied = vec![e_flat.clone(), e_flat];
        assert_eq!(winning_frame(&tied, centre), 0);
    }

    #[test]
    fn focus_energy_is_the_same_at_any_thread_count() {
        let (w, h) = (31, 17);
        let plane = pattern(w, h);
        let one = stack_energy(&plane, w, h, 1);
        let four = stack_energy(&plane, w, h, 4);
        assert_eq!(one, four);
    }
}
