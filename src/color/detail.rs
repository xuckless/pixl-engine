//! The spatial detail operations: capture sharpening, edge-aware local
//! contrast ("clarity" and "texture") and dark-channel haze removal — the
//! code for the statements on [`Sharpen`], [`LocalContrast`] and [`Dehaze`].
//!
//! Each operation's maths is stated here, on the function that runs it; the
//! request types in [`super::grade`] point at this file. Every operation is
//! the identity at `amount == 0.0` and returns before touching a sample or
//! allocating a plane.
//!
//! Sharpening and local contrast work on the stage's luminance
//! `L = Σ luma_i v_i` (the sample itself on a single-channel image) and add
//! the change they make to it, `ΔL`, to every channel equally: the chroma
//! differences `v_i − L` never move, so neither shifts a hue or fringes an
//! edge with colour. Dehaze is a model of the light, not of luminance, and
//! moves each channel by the haze model.
//!
//! # The filters
//!
//! * **Gaussian** — separable, the kernel `exp(−j² / 2σ²)` for
//!   `|j| ≤ ⌈3σ⌉`, normalised to sum 1 (in `f64`, then stored as `f32`),
//!   edges mirrored (`−1 → 1`, as the denoiser's wavelet does).
//! * **Box mean** — the mean over the `(2r + 1)²` window *clipped to the
//!   buffer*: only the samples inside are averaged, so a constant stays that
//!   constant up to the edge. A horizontal then a vertical running sum, each
//!   accumulated in `f64` and divided by the number of samples it holds.
//!   A chain of box means walks the plane once ([`box_walk`]).
//! * **Minimum** — the minimum over the same clipped window, by van Herk /
//!   Gil–Werman (three comparisons a sample whatever the radius),
//!   horizontally then vertically. A minimum is exact, so this one has no
//!   rounding at all.
//! * **Guided filter** (He, Sun and Tang, 2010), with guide `I`, input `p`,
//!   box radius `r` and regulariser `ε`, all means being the box mean above:
//!
//!   ```text
//!   a = cov(I, p) / (var(I) + ε)     cov = mean(I·p) − mean(I)·mean(p)
//!   b = mean(p) − a · mean(I)        var = max(mean(I²) − mean(I)², 0)
//!   q = mean(a) · I + mean(b)
//!   ```
//!
//!   `q` follows `p` where `I` is flat at the scale of `r` and follows the
//!   edges of `I` where its variance is well above `ε`; `ε` is in the
//!   stage's units squared.
//!
//! # Threads
//!
//! Every pass is cut into contiguous whole rows — or, for a vertical running
//! sum, whole columns — and each row's or column's arithmetic is exactly the
//! single-threaded arithmetic, so the output is bit-identical whatever
//! `threads` is. The one reduction, dehaze's atmospheric light, is taken over
//! a set chosen with integer counts and summed in pixel order.
//!
//! # Where they belong
//!
//! Every constant here (the halo limit, the edge-mask threshold, the guided
//! filters' `ε`) is in the stage's units and was set for display-referred
//! values in `0..=1`: run these in an `Encoded` stage, as a RAW converter
//! runs its Detail and Presence panels on a rendered image. In
//! `LinearWorking` they still run and do the same arithmetic, but a
//! highlight at 8.0 has eight times the detail a highlight at 1.0 has, so
//! bright areas are limited harder and treated as edges sooner. Nothing is
//! clamped: a sharpened edge or a dehazed shadow may leave `0..=1`, and the
//! stage's own egress (or the output) deals with it as it would with any
//! other operation's result.
//!
//! # Region renders
//!
//! Pixel positions are the buffer's; radii given as fractions are fractions
//! of the *frame's* shorter side ([`Window::shorter_side`]), so a preview and
//! an export filter at the same scale of the picture. The box, minimum and
//! Gaussian all stop at the buffer's edge, and dehaze measures its
//! atmospheric light over the buffer it is given: a region render sees its
//! region and margin, not the frame, exactly as the denoiser does.

use std::ops::{AddAssign, SubAssign};

use crate::color::effects::smoothstep;
use crate::color::grade::{Dehaze, GaussianBlur, HighPass, LocalContrast, MotionBlur, Sharpen};
use crate::error::PixlError;
use crate::framing::Window;

// ── Constants ────────────────────────────────────────────────────────────────

/// Sharpen: the halo limiter's knee is `T = 0.02 × 50^detail` — 0.02 at
/// `detail = 0`, 1.0 at `detail = 1`.
const SHARPEN_LIMIT_AT_ZERO: f32 = 0.02;
const SHARPEN_LIMIT_GROWTH: f32 = 50.0;
/// Sharpen: σ in pixels of the blur the edge mask's gradient is taken on.
pub(crate) const SHARPEN_MASK_SIGMA: f32 = 1.0;
/// Sharpen: the gradient, in stage units per pixel, at the middle of the
/// edge mask's ramp when `masking = 1`.
const SHARPEN_MASK_GRADIENT: f32 = 0.05;

/// Local contrast: the guided filter's `ε`, in stage units squared — an
/// edge of about 0.1 is where the base starts to follow the picture rather
/// than smooth over it.
pub(crate) const CLARITY_EPSILON: f32 = 0.01;

/// Dehaze: how much haze the prior removes (He, Sun and Tang keep 5% so
/// distance still reads).
pub(crate) const DEHAZE_OMEGA: f32 = 0.95;
/// Dehaze: the floor on the transmission, so the densest haze is not
/// amplified without bound.
pub(crate) const DEHAZE_T0: f32 = 0.1;
/// Dehaze: the fraction of pixels, haziest first, the atmospheric light is
/// the mean colour of.
const DEHAZE_BRIGHTEST: f64 = 0.001;
/// Dehaze: the refining guided filter's radius, as a multiple of the patch
/// radius, and its `ε`. v1's `1e-4` followed every edge, so a dark swimmer
/// got its own `t` near 1 while its water's fell and the two inverted; at
/// `1e-2` `t` runs smooth across a small subject and follows only the large
/// boundaries (a horizon), Pass 94d run D1: 7 subjects at 86–136%
/// of their contrast against −27…29%.
pub(crate) const DEHAZE_GUIDE_SCALE: usize = 4;
pub(crate) const DEHAZE_EPSILON: f32 = 1e-2;
/// Dehaze: at `amount = -1` the veil leaves this much of the picture:
/// `t' = 1 − 0.5 × |amount|`.
pub(crate) const DEHAZE_VEIL: f32 = 0.5;
/// Dehaze: an atmospheric light with a channel below this is black — there
/// is no haze to model, and dividing by it would only amplify noise.
pub(crate) const DEHAZE_MIN_LIGHT: f32 = 1e-4;
/// Dehaze: the width of the soft toe and shoulder that hold a recovered
/// value inside its input's range, in the stage's values.
pub(crate) const DEHAZE_KNEE: f32 = 0.04;

/// `x` held above `lo`: unchanged from `lo + k` up, below it rolling softly
/// toward `lo` as `lo + k·e^{(x−lo−k)/k}` — continuous with its slope,
/// monotone, never reaching `lo`.
fn toe_above(x: f32, lo: f32) -> f32 {
    let d = x - lo;
    if d >= DEHAZE_KNEE {
        x
    } else {
        lo + DEHAZE_KNEE * ((d - DEHAZE_KNEE) / DEHAZE_KNEE).exp()
    }
}

/// A recovered value `j` held inside its input's range,
/// `[min(0, i), max(1, i)]`, by the toe and the shoulder: within `k` of
/// either end it rolls softly toward it instead of passing through. A value
/// already outside `[0, 1]` (a wide gamut's negative, a highlight above
/// white) bounds its own range, so nothing above white is clamped to it.
/// Shared with the adjustment smoothing, which re-applies Dehaze's change
/// and holds it the same way.
pub(crate) fn dehaze_hold(j: f32, i: f32) -> f32 {
    let (lo, hi) = (i.min(0.0), i.max(1.0));
    let j = toe_above(j, lo);
    hi - toe_above(hi - j, 0.0)
}

// ── Sharpen ──────────────────────────────────────────────────────────────────

/// How far sharpening reads from the pixel it writes, in pixels: the
/// Gaussian's `⌈3σ⌉`, or the edge mask's blur and gradient when that is
/// wider. Non-zero, so a masked group containing it runs over the whole
/// frame.
pub fn sharpen_reach(s: &Sharpen) -> usize {
    let blur = kernel_radius(s.radius);
    if s.masking > 0.0 {
        blur.max(kernel_radius(SHARPEN_MASK_SIGMA) + 1)
    } else {
        blur
    }
}

/// Capture sharpening: an unsharp mask on the stage's luminance with a halo
/// limiter and an edge mask. Returns the report line.
///
/// ```text
/// L  = Σ luma_i v_i                         (v itself on one channel)
/// h  = L − G_σ(L)                           σ = radius px, the Gaussian above
/// T  = 0.02 × 50^detail                     the halo limiter's knee
/// h' = h / √(1 + (h / T)²)                  ≈ h below T, → ±T above it
/// M  = G_1(L)                               σ = 1 px
/// g  = √(∂x M² + ∂y M²)                     central differences, mirrored edges
/// m  = 1                                    masking = 0
///    = smoothstep(0.5 t, 1.5 t, g)          t = masking × 0.05 per pixel
/// v_c = v_c + amount × m × h'               every channel alike
/// ```
///
/// So `detail = 0` lets texture (`|h|` well under 0.02) through almost
/// untouched but holds the overshoot at a strong edge to about 0.02 ×
/// amount; `detail = 1` puts the knee at 1.0, which a display-referred edge
/// never reaches, so edges are sharpened as hard as texture. `masking`
/// raises the gradient an area needs before it is sharpened at all: at 1 the
/// ramp runs from 0.025 to 0.075 per pixel, which spares flat skies and
/// skin and their noise.
pub fn sharpen(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    s: &Sharpen,
    luma: [f32; 3],
    threads: usize,
) -> Result<String, PixlError> {
    if s.amount == 0.0 {
        return Ok("sharpen: amount 0.00, nothing to do".to_string());
    }
    let (w, h) = geometry("sharpen", buf, ch, window)?;
    let l = luminance(buf, ch, luma, w, threads);

    let kernel = gaussian_kernel(s.radius);
    let mut blurred = vec![0f32; w * h];
    let mut tmp = vec![0f32; w * h];
    gaussian(&l, &mut tmp, &mut blurred, w, h, &kernel, threads);

    let (limit, [lo, hi]) = sharpen_limits(s);
    let mask = if s.masking > 0.0 {
        // `tmp` is free again: it carries the small Gaussian's row pass and
        // then the mask itself; one more plane holds `M`.
        let small = gaussian_kernel(SHARPEN_MASK_SIGMA);
        let mut smooth = vec![0f32; w * h];
        gaussian(&l, &mut tmp, &mut smooth, w, h, &small, threads);
        edge_mask(&smooth, &mut tmp, w, h, lo, hi, threads);
        Some(tmp)
    } else {
        None
    };

    let amount = s.amount;
    let (l, blurred) = (&l, &blurred);
    let mask = mask.as_deref();
    for_lines(buf, w * ch, threads, |y0, rows| {
        let first = y0 * w;
        for (i, px) in rows.chunks_exact_mut(ch).enumerate() {
            let p = first + i;
            let hp = l[p] - blurred[p];
            let x = hp / limit;
            let q = hp / (1.0 + x * x).sqrt();
            let m = mask.map_or(1.0, |m| m[p]);
            let d = amount * m * q;
            if d != 0.0 {
                for v in px.iter_mut() {
                    *v += d;
                }
            }
        }
    });

    Ok(sharpen_line(s))
}

/// The halo limiter's knee and the edge mask's ramp (its lower and upper
/// gradient), which [`sharpen`] runs with.
pub(crate) fn sharpen_limits(s: &Sharpen) -> (f32, [f32; 2]) {
    let ramp = s.masking * SHARPEN_MASK_GRADIENT;
    (
        SHARPEN_LIMIT_AT_ZERO * SHARPEN_LIMIT_GROWTH.powf(s.detail),
        [0.5 * ramp, 1.5 * ramp],
    )
}

pub(crate) fn sharpen_line(s: &Sharpen) -> String {
    let (limit, [lo, hi]) = sharpen_limits(s);
    format!(
        "sharpen: amount {:.2}, radius {:.2} px (Gaussian ±{} px), detail {:.2} (halo knee {:.3}), masking {:.2}{}",
        s.amount,
        s.radius,
        kernel_radius(s.radius),
        s.detail,
        limit,
        s.masking,
        if s.masking > 0.0 {
            format!(" (edge ramp {:.4}–{:.4} per px)", lo, hi)
        } else {
            " (off)".to_string()
        }
    )
}

/// `dst = smoothstep(lo, hi, |∇ src|)` with central differences and mirrored
/// edges.
fn edge_mask(src: &[f32], dst: &mut [f32], w: usize, h: usize, lo: f32, hi: f32, threads: usize) {
    for_lines(dst, w, threads, |y0, rows| {
        for (yi, out) in rows.chunks_exact_mut(w).enumerate() {
            let y = y0 + yi;
            let up = &src[reflect(y as isize - 1, h) * w..][..w];
            let down = &src[reflect(y as isize + 1, h) * w..][..w];
            let row = &src[y * w..][..w];
            for (x, o) in out.iter_mut().enumerate() {
                // Only the two end columns have a tap to mirror.
                let xl = if x > 0 { x - 1 } else { reflect(-1, w) };
                let xr = if x + 1 < w {
                    x + 1
                } else {
                    reflect(w as isize, w)
                };
                let (left, right) = (row[xl], row[xr]);
                let gx = 0.5 * (right - left);
                let gy = 0.5 * (down[x] - up[x]);
                *o = smoothstep(lo, hi, (gx * gx + gy * gy).sqrt());
            }
        }
    });
}

// ── Edges ────────────────────────────────────────────────────────────────────

/// How far an edge plane at `sigma_px` reads from a pixel: the Gaussian's
/// taps and one more for the gradient's central difference.
pub(crate) fn edge_reach(sigma_px: f32) -> usize {
    kernel_radius(sigma_px) + 1
}

/// The edge strength of a luminance plane, as a coverage:
///
/// ```text
/// e = √(2π) · σ · |∇ (G_σ ∗ L)|        σ in pixels, central differences
/// coverage = smoothstep(low, high, e)
/// ```
///
/// A step of height `Δ` in `L`, blurred by the Gaussian, has its steepest
/// gradient `Δ / (√(2π) σ)`, so `e` is the step's own height at its centre
/// whatever the resolution: `low` and `high` are luminance steps, and the
/// same numbers select the same edges on a preview and on the export (with
/// `σ` a fraction of the frame). Well below a pixel of `σ` the discrete
/// gradient no longer reaches `Δ`, and `e` falls short of it. Mirrored
/// edges; a sample reads only its own taps, so any split of the rows gives
/// the same plane.
pub(crate) fn edge_plane(
    luma: &[f32],
    w: usize,
    h: usize,
    sigma_px: f32,
    low: f32,
    high: f32,
    threads: usize,
) -> Vec<f32> {
    let kernel = gaussian_kernel(sigma_px);
    let mut tmp = vec![0f32; w * h];
    let mut blurred = vec![0f32; w * h];
    gaussian(luma, &mut tmp, &mut blurred, w, h, &kernel, threads);
    let norm = (2.0 * std::f32::consts::PI).sqrt() * sigma_px;
    edge_mask(&blurred, &mut tmp, w, h, low / norm, high / norm, threads);
    tmp
}

/// The stage's luminance of `buf` (`ch` channels, `w` wide): `Σ luma_i v_i`,
/// or the sample itself for one channel.
pub(crate) fn luminance_plane(
    buf: &[f32],
    ch: usize,
    luma: [f32; 3],
    w: usize,
    threads: usize,
) -> Vec<f32> {
    luminance(buf, ch, luma, w, threads)
}

// ── Local contrast ───────────────────────────────────────────────────────────

/// Edge-aware local contrast. Returns the report line.
///
/// ```text
/// r    = max(1, round(radius × shorter side of the frame))    pixels
/// base = guided filter of L, guided by L itself, radius r, ε = 0.01
/// d    = L − base                                             the detail at that scale
/// l    = clamp(L, 0, 1)                                       for the weight only
///        (in an HDR pipeline, the tone on PQ's scale: `grade_run::ToneScale`)
/// w    = 1 − midtones × (1 − 4 l (1 − l))
/// L'   = base + d × (1 + amount × w)
/// v_c  = v_c + (L' − L)  =  v_c + amount × w × d              every channel alike
/// ```
///
/// Positive `amount` multiplies the detail above the base ("clarity" at a
/// coarse radius, "texture" at a fine one); `-1` removes it entirely and
/// leaves the edge-preserving base. Because the base follows edges whose
/// local variance is well above ε, strong edges are left mostly where they
/// were and the halos an unsharp mask of the same radius would draw do not
/// appear. The change is additive in `L`, so each pixel's chroma
/// differences are exactly what they were.
pub fn local_contrast(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    lc: &LocalContrast,
    luma: [f32; 3],
    tones: Option<&[f32]>,
    threads: usize,
) -> Result<String, PixlError> {
    if lc.amount == 0.0 {
        return Ok("local contrast: amount 0.00, nothing to do".to_string());
    }
    let (w, h) = geometry("local contrast", buf, ch, window)?;
    let r = frame_radius(lc.radius, window);
    let l = luminance(buf, ch, luma, w, threads);
    let base = guided_self(&l, w, h, r, CLARITY_EPSILON, threads);

    let (amount, midtones) = (lc.amount, lc.midtones);
    let (l, base) = (&l, &base);
    for_lines(buf, w * ch, threads, |y0, rows| {
        let first = y0 * w;
        for (i, px) in rows.chunks_exact_mut(ch).enumerate() {
            let p = first + i;
            let lv = l[p];
            let c = match tones {
                Some(t) => t[p],
                None => lv.clamp(0.0, 1.0),
            };
            let weight = 1.0 - midtones * (1.0 - 4.0 * c * (1.0 - c));
            let delta = amount * weight * (lv - base[p]);
            if delta != 0.0 {
                for v in px.iter_mut() {
                    *v += delta;
                }
            }
        }
    });

    Ok(local_contrast_line(lc, window))
}

pub(crate) fn local_contrast_line(lc: &LocalContrast, window: &Window) -> String {
    let r = frame_radius(lc.radius, window);
    format!(
        "local contrast: amount {:+.2}, radius {:.4} of {} px = {r} px, midtones {:.2}, guided filter ε {CLARITY_EPSILON}",
        lc.amount,
        lc.radius,
        window.shorter_side(),
        lc.midtones
    )
}

// ── Gaussian blur, motion blur, high pass ────────────────────────────────────

/// How far a Gaussian (or a high pass measured against one) at `sigma`
/// pixels reads from the pixel it writes: the kernel's `⌈3σ⌉` taps a side.
pub(crate) fn gaussian_reach(sigma: f32) -> usize {
    kernel_radius(sigma)
}

/// How far motion blur at `distance` pixels reads: `⌈distance / 2⌉ + 1`,
/// the furthest tap's reach plus the bilinear tap's own pixel.
pub(crate) fn motion_reach(distance: f32) -> usize {
    (distance / 2.0).ceil() as usize + 1
}

/// The Gaussian kernel in `f64`: `exp(−j² / 2σ²)` for `|j| ≤ ⌈3σ⌉`,
/// normalised. Kept in `f64` here (Sharpen's plane filter is `f32`) so a
/// constant plane comes through a pass bit-identical: the tap sum of a
/// constant in `f64` is within a few `f64` ulps of the constant, far inside
/// the `f32` rounding step, whatever `sigma`.
pub(crate) fn gaussian_kernel_f64(sigma: f32) -> Vec<f64> {
    let k = kernel_radius(sigma) as isize;
    let s2 = 2.0 * (sigma as f64) * (sigma as f64);
    let raw: Vec<f64> = (-k..=k).map(|j| (-((j * j) as f64) / s2).exp()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|v| v / total).collect()
}

/// `src` (`w × h`, `ch` interleaved) blurred separably, rows then columns,
/// mirrored edges, each pass summed in `f64` in tap order and rounded once to
/// `f32` — every output a function of its taps alone, in any thread split.
///
/// One walk down the picture: each run of rows keeps its rows filtered along
/// x in a ring the kernel's height and sums each output row from it, so no
/// plane is written and read back whole. Neighbouring runs filter the rows
/// they both reach, each to the same bits.
fn convolve(
    src: &[f32],
    ch: usize,
    w: usize,
    h: usize,
    kernel: &[f64],
    threads: usize,
) -> Vec<f32> {
    let k = kernel.len() / 2;
    let line = w * ch;
    let ring_rows = kernel.len().min(h);
    // The samples of a row whose every tap is on it.
    let inner = k.min(w) * ch..w.saturating_sub(k).max(k.min(w)) * ch;
    let mut out = vec![0f32; src.len()];
    for_lines(&mut out, line, threads, |y0, rows| {
        let mut ring = vec![0f32; ring_rows * line];
        let mut acc = vec![0.0f64; line];
        // The first source row the ring does not hold yet.
        let mut next = y0.saturating_sub(k);
        for (yi, out) in rows.chunks_exact_mut(line).enumerate() {
            let y = y0 + yi;
            while next < (y + k + 1).min(h) {
                let s = &src[next * line..][..line];
                // A tap a row at a time: the sums stay in tap order, and the
                // additions of neighbouring pixels run side by side.
                acc.fill(0.0);
                if !inner.is_empty() {
                    for (j, &kv) in kernel.iter().enumerate() {
                        let tap = &s[inner.start + j * ch - k * ch..][..inner.len()];
                        for (a, &v) in acc[inner.clone()].iter_mut().zip(tap) {
                            *a += kv * v as f64;
                        }
                    }
                }
                for i in (0..inner.start).chain(inner.end..line) {
                    let (x, c) = (i / ch, i % ch);
                    for (j, &kv) in kernel.iter().enumerate() {
                        let at = reflect(x as isize + j as isize - k as isize, w);
                        acc[i] += kv * s[at * ch + c] as f64;
                    }
                }
                let slot = &mut ring[(next % ring_rows) * line..][..line];
                for (o, &a) in slot.iter_mut().zip(&acc) {
                    *o = a as f32;
                }
                next += 1;
            }
            // Columns a row of sums at a time, each sum still in tap order. A
            // mirrored tap lands among the rows within `k`, which the ring
            // holds.
            acc.fill(0.0);
            for (j, &kv) in kernel.iter().enumerate() {
                let at = reflect(y as isize + j as isize - k as isize, h);
                let row = &ring[(at % ring_rows) * line..][..line];
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += kv * v as f64;
                }
            }
            for (o, &a) in out.iter_mut().zip(&acc) {
                *o = a as f32;
            }
        }
    });
    out
}

/// Every channel of `buf` Gaussian-blurred at `sigma`, interleaved as it
/// came in.
pub(crate) fn blurred(
    buf: &[f32],
    ch: usize,
    w: usize,
    h: usize,
    sigma: f32,
    threads: usize,
) -> Vec<f32> {
    convolve(buf, ch, w, h, &gaussian_kernel_f64(sigma), threads)
}

/// A separable Gaussian blur of every channel. Returns the report line.
pub fn gaussian_blur(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    g: &GaussianBlur,
    threads: usize,
) -> Result<String, PixlError> {
    let (w, h) = geometry("gaussian blur", buf, ch, window)?;
    buf.copy_from_slice(&blurred(buf, ch, w, h, g.sigma, threads));
    Ok(gaussian_blur_line(g))
}

pub(crate) fn gaussian_blur_line(g: &GaussianBlur) -> String {
    format!(
        "gaussian blur: sigma {:.2} px (Gaussian ±{} px, mirrored edges)",
        g.sigma,
        kernel_radius(g.sigma)
    )
}

/// The detail above a Gaussian, on a 0.5 pedestal, every channel:
/// `v − G_σ(v) + 0.5`, nothing clamped. Returns the report line.
pub fn high_pass(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    hp: &HighPass,
    threads: usize,
) -> Result<String, PixlError> {
    let (w, h) = geometry("high pass", buf, ch, window)?;
    let bl = blurred(buf, ch, w, h, hp.sigma, threads);
    for_lines(buf, w * ch, threads, |y0, rows| {
        let src = &bl[y0 * w * ch..];
        for (px, np) in rows.chunks_exact_mut(ch).zip(src.chunks_exact(ch)) {
            for (v, &b) in px.iter_mut().zip(np) {
                *v = *v - b + 0.5;
            }
        }
    });
    Ok(high_pass_line(hp))
}

pub(crate) fn high_pass_line(hp: &HighPass) -> String {
    format!(
        "high pass: sigma {:.2} px (v − Gaussian(v) + 0.5, Gaussian ±{} px, mirrored edges)",
        hp.sigma,
        kernel_radius(hp.sigma)
    )
}

/// One bilinear sample of `src` (`w × h × ch`, channel `c`) at the
/// fractional position `(sx, sy)`, mirrored edges.
fn bilinear(
    src: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    (x0, fx): (isize, f64),
    (y0, fy): (isize, f64),
    c: usize,
) -> f64 {
    let at = |x: isize, y: isize| src[(reflect(y, h) * w + reflect(x, w)) * ch + c] as f64;
    let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
    let bot = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
    top * (1.0 - fy) + bot * fy
}

/// Motion blur: the average of `max(1, ceil(distance))` bilinear taps along
/// the line through each pixel (see [`MotionBlur`]). Returns the report
/// line; `distance` 0 touches nothing.
pub fn motion_blur(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    m: &MotionBlur,
    threads: usize,
) -> Result<String, PixlError> {
    if m.is_identity() {
        return Ok(format!(
            "motion blur: distance {:.2} px at {:.1}°, nothing to do",
            m.distance, m.angle_degrees
        ));
    }
    let (w, h) = geometry("motion blur", buf, ch, window)?;
    let n = motion_taps(m);
    let theta = (m.angle_degrees.rem_euclid(360.0) as f64).to_radians();
    let (dirx, diry) = (theta.cos(), theta.sin());
    let half = m.distance as f64 / 2.0;
    // Each tap's offset, split once into whole pixels and a fraction: added
    // to a pixel's coordinate as one number, the fraction would round by how
    // far the pixel is from the buffer's origin, and a region would not be
    // the full render cut.
    let split = |v: f64| (v.floor() as isize, v - v.floor());
    let offsets: Vec<[(isize, f64); 2]> = (0..n)
        .map(|i| {
            let off = if n == 1 {
                0.0
            } else {
                -half + i as f64 * (m.distance as f64) / (n - 1) as f64
            };
            [split(off * dirx), split(off * diry)]
        })
        .collect();
    let src = buf.to_vec();
    for_lines(buf, w * ch, threads, |y0, rows| {
        for (yi, row) in rows.chunks_exact_mut(w * ch).enumerate() {
            let y = (y0 + yi) as isize;
            for (x, px) in row.chunks_exact_mut(ch).enumerate() {
                for (c, out) in px.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    for &[(ix, fx), (iy, fy)] in &offsets {
                        acc += bilinear(&src, w, h, ch, (x as isize + ix, fx), (y + iy, fy), c);
                    }
                    *out = (acc / n as f64) as f32;
                }
            }
        }
    });
    Ok(motion_blur_line(m))
}

/// The taps a motion blur averages.
pub(crate) fn motion_taps(m: &MotionBlur) -> usize {
    (m.distance.ceil() as usize).max(1)
}

pub(crate) fn motion_blur_line(m: &MotionBlur) -> String {
    let n = motion_taps(m);
    format!(
        "motion blur: distance {:.2} px at {:.1}°, {n} taps (mirrored edges)",
        m.distance, m.angle_degrees
    )
}

// ── Dehaze ───────────────────────────────────────────────────────────────────

/// The patch radius in pixels Dehaze measures `A` with on `window`'s frame:
/// what a held light was measured with (Pass 116e).
pub(crate) fn dehaze_radius_px(d: &Dehaze, window: &Window) -> usize {
    frame_radius(d.radius, window)
}

/// [`dehaze`] with the atmospheric light `held` (Pass 116e): `A` is then
/// not measured, and the rest is the same arithmetic. Returns the line and
/// the light it used, measured or held (`None` at amount 0, where nothing
/// is measured).
pub(crate) fn dehaze_held(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    d: &Dehaze,
    luma: [f32; 3],
    held: Option<[f32; 3]>,
    threads: usize,
) -> Result<(String, Option<[f32; 3]>), PixlError> {
    if d.amount == 0.0 {
        return Ok(("dehaze: amount 0.00, nothing to do".to_string(), None));
    }
    if ch != 3 {
        return Err(PixlError::grade(
            "dehaze",
            "the dark-channel prior needs three colour channels",
        ));
    }
    let (w, h) = geometry("dehaze", buf, ch, window)?;
    let r = frame_radius(d.radius, window);
    let n = w * h;
    let patch = format!(
        "patch radius {:.4} of {} px = {r} px",
        d.radius,
        window.shorter_side()
    );

    // The dark channel, and the atmospheric light from its top 0.1%; or
    // the light held from an earlier render. The dark channel is kept: the
    // transmission is the same minimum, scaled (below).
    let (a, from, dark) = match held {
        Some(a) => (a, "kept from an earlier render".to_string(), None),
        None => {
            let (dark, a, taken) = dark_and_light(buf, w, h, r, threads);
            (a, format!("from the {taken} haziest px"), Some(dark))
        }
    };
    let ya = luma[0] * a[0] + luma[1] * a[1] + luma[2] * a[2];
    let light = format!(
        "atmospheric light ({:.4}, {:.4}, {:.4}) {from}",
        a[0], a[1], a[2]
    );
    if a.iter().any(|&c| c.is_nan() || c < DEHAZE_MIN_LIGHT) {
        return Ok((
            format!(
                "dehaze: amount {:+.2}, {patch}, {light}: the haziest part of the picture is black, so there is no haze to model; nothing done",
                d.amount
            ),
            Some(a),
        ));
    }
    // Each channel of the light may be above the floor while its luminance
    // is not: PixlRGB's blue weight is negative (Pass 98).
    if ya.is_nan() || ya < DEHAZE_MIN_LIGHT {
        return Ok((
            format!(
                "dehaze: amount {:+.2}, {patch}, {light}: its luminance is {ya:.4}, too dark to model haze against; nothing done",
                d.amount
            ),
            Some(a),
        ));
    }

    if d.amount < 0.0 {
        drop(dark);
        let t = 1.0 - DEHAZE_VEIL * (-d.amount);
        let veil = [a[0] * (1.0 - t), a[1] * (1.0 - t), a[2] * (1.0 - t)];
        for_lines(buf, w * 3, threads, |_, rows| {
            for px in rows.as_chunks_mut::<3>().0 {
                for c in 0..3 {
                    px[c] = px[c] * t + veil[c];
                }
            }
        });
        return Ok((
            format!(
                "dehaze: amount {:+.2} (adding haze: veil t' {t:.3}), {patch}, {light}",
                d.amount
            ),
            Some(a),
        ));
    }

    // The raw transmission, from the dark channel of I / Y_A: a neutral
    // light, so the estimate is of how hazy a place is, not of its hue.
    // `1 / Y_A` is positive and finite and rounding is monotone, so the
    // patch minimum of `min_c v_c / Y_A` is the patch minimum of `min_c
    // v_c` (the dark channel just measured), divided: the same bits (up to
    // the sign of a zero, which `1 − ω × 0` does not see). Reused in place,
    // so the transmission costs no plane of its own (E24, 0.21.0).
    let inv = 1.0 / ya;
    let t = match dark {
        Some(mut t) => {
            for_lines(&mut t, w, threads, |_, out| {
                for o in out.iter_mut() {
                    *o = 1.0 - DEHAZE_OMEGA * (*o * inv);
                }
            });
            t
        }
        None => {
            let mut t = vec![0f32; n];
            for_lines(&mut t, w, threads, |y0, out| {
                let src = &buf[y0 * w * 3..];
                for (o, px) in out.iter_mut().zip(src.as_chunks::<3>().0) {
                    *o = px[0].min(px[1]).min(px[2]) * inv;
                }
            });
            min_filter(&mut t, w, h, r, threads);
            for_lines(&mut t, w, threads, |_, out| {
                for o in out.iter_mut() {
                    *o = 1.0 - DEHAZE_OMEGA * *o;
                }
            });
            t
        }
    };

    // Refined along the picture's own edges, by the fast guided filter. The
    // guide is the luminance, read from the pixels where it is needed: the
    // same sums as a luminance plane, without the plane.
    let rg = r.saturating_mul(DEHAZE_GUIDE_SCALE);
    let at = (window.x as usize, window.y as usize);
    let fast_guided = |mut t: Vec<f32>| -> Vec<f32> {
        let guide = |i: usize| {
            let px = &buf[i * 3..i * 3 + 3];
            luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2]
        };
        fast_guided_by(
            &guide,
            &mut t,
            w,
            h,
            at,
            fast_guided_geometry(rg),
            DEHAZE_EPSILON,
            false,
            threads,
        );
        t
    };
    #[cfg(test)]
    let t = if DEHAZE_FULL_GUIDE.with(|f| f.get()) {
        let l = luminance(buf, 3, luma, w, threads);
        reference::guided(&l, t, w, h, rg, DEHAZE_EPSILON, threads)
    } else {
        fast_guided(t)
    };
    #[cfg(not(test))]
    let t = fast_guided(t);
    let (sub, coarse) = fast_guided_geometry(rg);

    // Each channel about its own local level, one channel at a time.
    #[cfg(test)]
    if BOX_F64.with(|f| f.get()) {
        reference::recover_planes(buf, w, h, &t, rg, d.amount, threads);
    } else {
        recover_banded(buf, w, h, &t, rg, d.amount, threads);
    }
    #[cfg(not(test))]
    recover_banded(buf, w, h, &t, rg, d.amount, threads);

    // For the report, in pixel order so it is the same number every time.
    let mean_t = t
        .iter()
        .map(|&v| v.clamp(DEHAZE_T0, 1.0) as f64)
        .sum::<f64>()
        / n.max(1) as f64;
    let at_floor = t.iter().filter(|&&v| v.is_nan() || v <= DEHAZE_T0).count();
    Ok((
        format!(
            "dehaze v2: amount {:+.2}, {patch}, {light}, transmission against its luminance {ya:.4}, ω {DEHAZE_OMEGA}, refined by a fast guided filter over {rg} px (ε {DEHAZE_EPSILON}; subsampled {sub}×, coarse radius {coarse}), mean {mean_t:.3} (floor {DEHAZE_T0}, held there at {at_floor} px); recovered about each channel's local mean over {rg} px, held in its input's range",
            d.amount
        ),
        Some(a),
    ))
}

/// Dehaze's atmospheric light from `buf` (RGB, `w × h`) with a patch of
/// radius `r`: the dark channel, its minimum over the patch, and the mean
/// colour of its haziest pixels; and how many those were. What the device
/// path measures on a readback (Pass 116e).
pub(crate) fn dehaze_light(
    buf: &[f32],
    w: usize,
    h: usize,
    r: usize,
    threads: usize,
) -> ([f32; 3], usize) {
    let (_, a, taken) = dark_and_light(buf, w, h, r, threads);
    (a, taken)
}

/// [`dehaze_light`], and the dark channel's patch minimum it was measured
/// from (`w × h`), which the transmission reuses.
fn dark_and_light(
    buf: &[f32],
    w: usize,
    h: usize,
    r: usize,
    threads: usize,
) -> (Vec<f32>, [f32; 3], usize) {
    let mut dark = vec![0f32; w * h];
    for_lines(&mut dark, w, threads, |y0, out| {
        let src = &buf[y0 * w * 3..];
        for (o, px) in out.iter_mut().zip(src.as_chunks::<3>().0) {
            *o = px[0].min(px[1]).min(px[2]);
        }
    });
    min_filter(&mut dark, w, h, r, threads);
    let (a, taken) = atmospheric_light(buf, &dark, w, h, threads);
    (dark, a, taken)
}

/// Dehaze's recovery, `v_c ← v_c + amount × (hold((v_c − M_c) / t' + M_c,
/// v_c) − v_c)` with `M_c` the clipped box mean of channel `c` over radius
/// `rg`, one channel at a time, without a frame-sized plane (E24, 0.21.0).
///
/// [`box_mean`] is a horizontal pass of exact fixed-point sums rounded to
/// `f32`, then a vertical one. Here the horizontal pass runs a band of rows
/// ahead into a ring of `min(h, BAND + 2 rg + 1)` rows (read from the
/// channel before any of it is changed: a row is filtered before the band
/// that changes it), and the vertical running sums are carried down the
/// frame band by band, one accumulator a column. Every sum is the integer
/// [`box_columns`] takes, so `M_c` is the same `f32`, and so is the pixel.
/// What is held is the ring, one band of `M_c` and the accumulators, where
/// [`box_mean`] held two planes.
fn recover_banded(
    buf: &mut [f32],
    w: usize,
    h: usize,
    t: &[f32],
    rg: usize,
    amount: f32,
    threads: usize,
) {
    const BAND: usize = 64;
    if w == 0 || h == 0 {
        return;
    }
    let scales = box_scales(rg.saturating_mul(2).saturating_add(1).min(w.max(h)));
    let ring_rows = BAND
        .saturating_add(rg.saturating_mul(2))
        .saturating_add(1)
        .min(h);
    let band_cap = BAND.min(h);
    let mut ring = vec![0f32; ring_rows * w];
    let mut m = vec![0f32; band_cap * w];
    let per = w.div_ceil(run_count(w, h, threads));
    let mut acc = vec![0i128; w];

    for c in 0..3 {
        acc.fill(0);
        let mut filtered = 0usize;
        for y0 in (0..h).step_by(BAND) {
            let y1 = (y0 + BAND).min(h);

            // The horizontal pass of every row the band's sums reach.
            let upto = y1.saturating_add(rg).saturating_add(1).min(h);
            if upto > filtered {
                let count = upto - filtered;
                let start = filtered % ring_rows;
                let first = count.min(ring_rows - start);
                let src: &[f32] = buf;
                let (scales, first_row) = (&scales, filtered);
                let fill = |slots: &mut [f32], row0: usize| {
                    for_lines(slots, w, threads, |i0, rows| {
                        let mut line = vec![0f32; w];
                        for (k, out) in rows.chunks_exact_mut(w).enumerate() {
                            let y = row0 + i0 + k;
                            for (l, px) in line
                                .iter_mut()
                                .zip(src[y * w * 3..][..w * 3].as_chunks::<3>().0)
                            {
                                *l = px[c];
                            }
                            box_line(&line, out, rg, scales);
                        }
                    });
                };
                fill(&mut ring[start * w..(start + first) * w], first_row);
                if count > first {
                    fill(&mut ring[..(count - first) * w], first_row + first);
                }
                filtered = upto;
            }

            // The vertical pass: each run of columns carries its sums down.
            let band = y1 - y0;
            let mband = &mut m[..band * w];
            let mut segments: Vec<Vec<&mut [f32]>> = (0..w.div_ceil(per))
                .map(|_| Vec::with_capacity(band))
                .collect();
            for row in mband.chunks_exact_mut(w) {
                let mut rest = row;
                for seg in segments.iter_mut() {
                    let take = per.min(rest.len());
                    let (head, tail) = std::mem::take(&mut rest).split_at_mut(take);
                    seg.push(head);
                    rest = tail;
                }
            }
            let (ring, scales) = (&ring, &scales);
            let job = |x0: usize, acc: &mut [i128], rows: &mut [&mut [f32]]| {
                let cw = acc.len();
                let row = |y: usize| &ring[(y % ring_rows) * w + x0..][..cw];
                if y0 == 0 {
                    for y in 0..=rg.min(h - 1) {
                        for (a, &v) in acc.iter_mut().zip(row(y)) {
                            *a += box_fixed(v);
                        }
                    }
                }
                for (k, out) in rows.iter_mut().enumerate() {
                    let y = y0 + k;
                    let scale = scales[box_count(y, h, rg)];
                    for (o, &a) in out.iter_mut().zip(acc.iter()) {
                        *o = (box_sum(a) * scale) as f32;
                    }
                    if y + rg + 1 < h {
                        for (a, &v) in acc.iter_mut().zip(row(y + rg + 1)) {
                            *a += box_fixed(v);
                        }
                    }
                    if y >= rg {
                        for (a, &v) in acc.iter_mut().zip(row(y - rg)) {
                            *a -= box_fixed(v);
                        }
                    }
                }
            };
            if segments.len() == 1 {
                job(0, &mut acc, &mut segments[0]);
            } else {
                std::thread::scope(|scope| {
                    let job = &job;
                    let handles: Vec<_> = acc
                        .chunks_mut(per)
                        .zip(segments)
                        .enumerate()
                        .map(|(i, (acc, mut seg))| scope.spawn(move || job(i * per, acc, &mut seg)))
                        .collect();
                    for handle in handles {
                        if let Err(payload) = handle.join() {
                            std::panic::resume_unwind(payload);
                        }
                    }
                });
            }

            // The band's pixels, about their level.
            let mb: &[f32] = &m[..band * w];
            for_lines(
                &mut buf[y0 * w * 3..y1 * w * 3],
                w * 3,
                threads,
                |i0, rows| {
                    for (i, px) in rows.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let q = i0 * w + i;
                        let p = y0 * w + q;
                        let tt = t[p].clamp(DEHAZE_T0, 1.0);
                        let v = px[c];
                        let mm = mb[q];
                        let j = dehaze_hold((v - mm) / tt + mm, v);
                        px[c] = v + amount * (j - v);
                    }
                },
            );
        }
    }
}

/// The mean colour of the `⌈0.1% × N⌉` pixels with the largest dark
/// channel, ties going to the lower pixel index; and how many that was.
fn atmospheric_light(
    buf: &[f32],
    dark: &[f32],
    w: usize,
    h: usize,
    threads: usize,
) -> ([f32; 3], usize) {
    let n = w * h;
    if n == 0 {
        return ([0.0; 3], 0);
    }
    let take = haziest_count(n);

    // A histogram of the top 16 bits of each value's order-preserving key.
    // Integer counts, so the merge is exact in any order.
    let parts = map_lines(h, w, threads, |y0, rows| {
        let mut hist = vec![0u32; 1 << 16];
        for &v in &dark[y0 * w..(y0 + rows) * w] {
            hist[(order_key(v) >> 16) as usize] += 1;
        }
        hist
    });
    let mut hist = vec![0u64; 1 << 16];
    for part in &parts {
        for (acc, &c) in hist.iter_mut().zip(part) {
            *acc += c as u64;
        }
    }
    drop(parts);

    // The bucket the cut falls in, and how many are taken above it.
    let mut above = 0usize;
    let mut bucket = 0usize;
    for b in (0..hist.len()).rev() {
        let c = hist[b] as usize;
        if above + c >= take {
            bucket = b;
            break;
        }
        above += c;
    }

    // Every pixel of that bucket and above, in pixel order.
    let listed: Vec<(u32, usize)> = map_lines(h, w, threads, |y0, rows| {
        let mut found = Vec::new();
        let base = y0 * w;
        for (i, &v) in dark[base..(y0 + rows) * w].iter().enumerate() {
            let k = order_key(v);
            if (k >> 16) as usize >= bucket {
                found.push((k, base + i));
            }
        }
        found
    })
    .concat();
    haziest_mean(listed, take, |p| {
        [buf[p * 3], buf[p * 3 + 1], buf[p * 3 + 2]]
    })
}

/// How many of `n` pixels Dehaze's atmospheric light is the mean of:
/// `⌈0.1% × n⌉`, at least one where there is a pixel.
pub(crate) fn haziest_count(n: usize) -> usize {
    ((n as f64 * DEHAZE_BRIGHTEST).ceil() as usize).min(n)
}

/// What follows the candidates for Dehaze's atmospheric light, on the CPU and
/// for the device's list: the mean colour of the `take` first of `listed` —
/// `(order key of the dark channel, index)`, every pixel whose key's top 16
/// bits reach the cut's — by key (largest first) then index, summed in index
/// order; and how many that was. `colour` answers an index; indexes are in
/// pixel order.
pub(crate) fn haziest_mean(
    mut listed: Vec<(u32, usize)>,
    take: usize,
    colour: impl Fn(usize) -> [f32; 3],
) -> ([f32; 3], usize) {
    let rank = |a: &(u32, usize), b: &(u32, usize)| b.0.cmp(&a.0).then(a.1.cmp(&b.1));
    if take < listed.len() {
        listed.select_nth_unstable_by(take, rank);
        listed.truncate(take);
    }
    listed.sort_unstable_by_key(|&(_, i)| i);
    let mut sum = [0f64; 3];
    for &(_, i) in &listed {
        for (s, v) in sum.iter_mut().zip(colour(i)) {
            *s += v as f64;
        }
    }
    let count = listed.len().max(1) as f64;
    (sum.map(|s| (s / count) as f32), listed.len())
}

/// A `u32` that orders like the float it came from (negative below positive),
/// with one zero: the minima that make a dark channel may answer either zero,
/// so both have `+0.0`'s key. `dehaze.wgsl`'s `light_key`.
#[inline]
pub(crate) fn order_key(v: f32) -> u32 {
    let b = if v == 0.0 { 0 } else { v.to_bits() };
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

// ── Shared pieces ────────────────────────────────────────────────────────────

/// The buffer's width and height, after checking it is the window's size.
fn geometry(
    stage: &str,
    buf: &[f32],
    ch: usize,
    window: &Window,
) -> Result<(usize, usize), PixlError> {
    let (w, h) = (window.width as usize, window.height as usize);
    if !(ch == 1 || ch == 3) || buf.len() != w * h * ch {
        return Err(PixlError::grade(
            stage,
            format!(
                "a {w}x{h} buffer of {ch} channel(s) needs {} samples, it holds {}",
                w * h * ch,
                buf.len()
            ),
        ));
    }
    Ok((w, h))
}

/// A radius given as a fraction of the frame's shorter side, in pixels, at
/// least one.
/// How far Dehaze reads around a pixel once its atmospheric light is
/// taken (Pass 129), on a frame whose shorter side is `shorter`: the dark
/// channel's minimum over the patch, then the guided filter that refines the
/// transmission. The light itself is measured from everything the op is
/// shown, which no margin makes local.
pub(crate) fn dehaze_window(d: &Dehaze, shorter: u32) -> usize {
    let r = radius_on(d.radius, shorter);
    r.saturating_add(fast_guided_reach(r.saturating_mul(DEHAZE_GUIDE_SCALE)))
}

pub(crate) fn frame_radius(fraction: f32, window: &Window) -> usize {
    radius_on(fraction, window.shorter_side())
}

fn radius_on(fraction: f32, shorter: u32) -> usize {
    ((fraction as f64 * shorter as f64).round() as usize).max(1)
}

/// How far local contrast reads, in pixels, on a frame whose shorter side is
/// `shorter`: the guided filter's two box means of radius `r`, one over the
/// other. A region whose margin reaches it renders exactly as the frame
/// does, and a masked group pads its crop by it.
pub(crate) fn local_contrast_reach(lc: &LocalContrast, shorter: u32) -> usize {
    2 * radius_on(lc.radius, shorter)
}

/// `L = Σ luma_i v_i` per pixel (the sample itself for one channel) — the
/// same arithmetic the other operations use for the stage's luminance.
fn luminance(buf: &[f32], ch: usize, luma: [f32; 3], w: usize, threads: usize) -> Vec<f32> {
    let mut l = vec![0f32; buf.len() / ch];
    for_lines(&mut l, w, threads, |y0, out| {
        let src = &buf[y0 * w * ch..];
        if ch == 1 {
            out.copy_from_slice(&src[..out.len()]);
        } else {
            for (o, px) in out.iter_mut().zip(src.as_chunks::<3>().0) {
                *o = luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
            }
        }
    });
    l
}

/// Mirror an index into `0..len` (`-1 → 1`, `len → len − 2`), for any
/// distance.
#[inline]
pub(crate) fn reflect(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut r = i.rem_euclid(period);
    if r >= len as isize {
        r = period - r;
    }
    r as usize
}

// ── Gaussian ─────────────────────────────────────────────────────────────────

fn kernel_radius(sigma: f32) -> usize {
    ((3.0 * sigma).ceil() as usize).max(1)
}

/// `exp(−j² / 2σ²)` for `|j| ≤ ⌈3σ⌉`, normalised to sum 1.
fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let k = kernel_radius(sigma) as isize;
    let s2 = 2.0 * (sigma as f64) * (sigma as f64);
    let raw: Vec<f64> = (-k..=k).map(|j| (-((j * j) as f64) / s2).exp()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|v| (v / total) as f32).collect()
}

/// `dst = src ⊛ kernel` separably, rows into `tmp` then columns into `dst`,
/// mirrored edges. Each output row is a sum over input rows in a fixed tap
/// order, so any split of the rows gives the same arithmetic.
#[allow(clippy::too_many_arguments)]
fn gaussian(
    src: &[f32],
    tmp: &mut [f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    kernel: &[f32],
    threads: usize,
) {
    let k = kernel.len() / 2;
    for_lines(tmp, w, threads, |y0, rows| {
        for (yi, out) in rows.chunks_exact_mut(w).enumerate() {
            let s = &src[(y0 + yi) * w..][..w];
            for (x, o) in out.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                if x >= k && x + k < w {
                    for (j, &kv) in kernel.iter().enumerate() {
                        acc += kv * s[x + j - k];
                    }
                } else {
                    for (j, &kv) in kernel.iter().enumerate() {
                        acc += kv * s[reflect(x as isize + j as isize - k as isize, w)];
                    }
                }
                *o = acc;
            }
        }
    });
    let tmp: &[f32] = tmp;
    for_lines(dst, w, threads, |y0, rows| {
        for (yi, out) in rows.chunks_exact_mut(w).enumerate() {
            let y = (y0 + yi) as isize;
            out.iter_mut().for_each(|o| *o = 0.0);
            for (j, &kv) in kernel.iter().enumerate() {
                let row = &tmp[reflect(y + j as isize - k as isize, h) * w..][..w];
                for (o, &v) in out.iter_mut().zip(row) {
                    *o += kv * v;
                }
            }
        }
    });
}

// ── Box mean ─────────────────────────────────────────────────────────────────

/// The fixed-point scale the box mean sums in: `1.0` is `2^48`, finer than
/// an `f32`'s own step anywhere above `2^-24`, so the grid costs nothing a
/// sample had. A sample is clamped to `±2^28` before it is scaled: the
/// guided filter box-averages squares, so this is a value of ±16384 squared,
/// past what any exposure a picture needs reaches. The sums are `i128`,
/// which no window can overflow.
const BOX_ONE: f64 = (1u64 << 48) as f64;
const BOX_LIMIT: f32 = 268_435_456.0;

/// A sample on the fixed-point grid, rounded half away from zero (two
/// instructions; `f64::round` is a library call on baseline x86-64). NaN
/// comes out as 0.
#[inline]
fn box_fixed(v: f32) -> i128 {
    let x = v.clamp(-BOX_LIMIT, BOX_LIMIT) as f64 * BOX_ONE;
    let r = x + 0.5f64.copysign(x);
    // Below 2^62 (a value of 16384) the `i64` conversion is exact and one
    // instruction; `as i128` is the library call.
    if r.abs() < (1u64 << 62) as f64 {
        r as i64 as i128
    } else {
        r as i128
    }
}

/// A sum as an `f64`, a fixed function of it: the high and low halves
/// converted and joined, two hardware conversions where `i128 as f64` is a
/// library call. Not always the nearest `f64`, which nothing here needs —
/// only that the same sum always gives the same number.
#[inline]
fn box_sum(s: i128) -> f64 {
    const TWO_64: f64 = 18_446_744_073_709_551_616.0;
    ((s >> 64) as i64) as f64 * TWO_64 + (s as u64) as f64
}

/// `1 / (count × BOX_ONE)` for every window size up to `taps`: the mean is
/// `sum × scale[count]`, rounded once to `f32`.
fn box_scales(taps: usize) -> Vec<f64> {
    (0..=taps)
        .map(|n| {
            if n == 0 {
                0.0
            } else {
                1.0 / (n as f64 * BOX_ONE)
            }
        })
        .collect()
}

/// How many samples of a line of `len` the box of radius `r` at `i` holds.
fn box_count(i: usize, len: usize, r: usize) -> usize {
    (i + r).min(len - 1) - i.saturating_sub(r) + 1
}

/// The mean over `[i − r, i + r]` clipped to the line: an exact running sum
/// of the samples on the fixed-point grid, scaled by the number of samples
/// inside. Exact, so the mean at `i` is a function of its taps alone — not
/// of where the line began, which is what makes a region's box mean the
/// frame's wherever the region holds all of a window.
fn box_line(src: &[f32], dst: &mut [f32], r: usize, scales: &[f64]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let mut sum = 0i128;
    for &v in &src[..=r.min(n - 1)] {
        sum += box_fixed(v);
    }
    for i in 0..n {
        dst[i] = (box_sum(sum) * scales[box_count(i, n, r)]) as f32;
        if i + r + 1 < n {
            sum += box_fixed(src[i + r + 1]);
        }
        if i >= r {
            sum -= box_fixed(src[i - r]);
        }
    }
}

/// The horizontal pass, `src` rows into `dst` rows.
fn box_rows(src: &[f32], dst: &mut [f32], w: usize, r: usize, scales: &[f64], threads: usize) {
    for_lines(dst, w, threads, |y0, rows| {
        for (yi, out) in rows.chunks_exact_mut(w).enumerate() {
            box_line(&src[(y0 + yi) * w..][..w], out, r, scales);
        }
    });
}

/// The vertical pass, `src` columns into `dst` columns: the same exact
/// running sum as [`box_line`], one accumulator per column, over runs of
/// whole columns. Each run gets its own column segment of every row of
/// `dst`, so no two threads touch the same sample.
fn box_columns(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
    scales: &[f64],
    threads: usize,
) {
    for_column_runs(dst, w, h, threads, |x0, rows| {
        let cw = rows.first().map_or(0, |row| row.len());
        let mut acc = vec![0i128; cw];
        let column = |y: usize| &src[y * w + x0..][..cw];
        for y in 0..=r.min(h - 1) {
            for (a, &v) in acc.iter_mut().zip(column(y)) {
                *a += box_fixed(v);
            }
        }
        for (y, out) in rows.iter_mut().enumerate() {
            let scale = scales[box_count(y, h, r)];
            for (o, &a) in out.iter_mut().zip(&acc) {
                *o = (box_sum(a) * scale) as f32;
            }
            if y + r + 1 < h {
                for (a, &v) in acc.iter_mut().zip(column(y + r + 1)) {
                    *a += box_fixed(v);
                }
            }
            if y >= r {
                for (a, &v) in acc.iter_mut().zip(column(y - r)) {
                    *a -= box_fixed(v);
                }
            }
        }
    });
}

/// Cut `dst` (`h` rows of `w`) into runs of whole columns and hand each run
/// its segment of every row: `job(first column, segments)`, on scoped
/// threads.
fn for_column_runs<F>(dst: &mut [f32], w: usize, h: usize, threads: usize, job: F)
where
    F: Fn(usize, &mut [&mut [f32]]) + Sync,
{
    if w == 0 || h == 0 {
        return;
    }
    let runs = run_count(w, h, threads);
    let per = w.div_ceil(runs);
    let mut segments: Vec<Vec<&mut [f32]>> = (0..w.div_ceil(per))
        .map(|_| Vec::with_capacity(h))
        .collect();
    for row in dst.chunks_exact_mut(w) {
        let mut rest = row;
        for seg in segments.iter_mut() {
            let take = per.min(rest.len());
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(take);
            seg.push(head);
            rest = tail;
        }
    }
    if segments.len() == 1 {
        job(0, &mut segments[0]);
        return;
    }
    std::thread::scope(|scope| {
        let job = &job;
        let handles: Vec<_> = segments
            .into_iter()
            .enumerate()
            .map(|(i, mut seg)| scope.spawn(move || job(i * per, &mut seg)))
            .collect();
        for handle in handles {
            if let Err(payload) = handle.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

/// The clipped `(2r + 1)²` box mean of `plane`, in place, through `scratch`
/// (the plane's size). Every output is the exact mean of its taps on the
/// fixed-point grid, rounded once to `f32`: the same number on any thread
/// count and in any buffer that holds all of its window. Where a window
/// meets the buffer's edge it averages the taps it has — at the frame's own
/// edge and at a region's inner edge alike, so a region whose margin covers
/// the reach is exact.
pub(crate) fn box_mean(
    plane: &mut [f32],
    scratch: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
    threads: usize,
) {
    #[cfg(test)]
    if BOX_F64.with(|f| f.get()) {
        reference::box_rows_f64(plane, scratch, w, r, threads);
        reference::box_columns_f64(scratch, plane, w, h, r, threads);
        return;
    }
    let scales = box_scales((2 * r + 1).min(w.max(h)));
    box_rows(plane, scratch, w, r, &scales, threads);
    box_columns(scratch, plane, w, h, r, &scales, threads);
}

// ── Box passes in one walk ───────────────────────────────────────────────────

/// The bytes the runs of a walk may hold in scratch rows at once, for
/// [`box_walk`]'s rings and Shift Edge's row tables: one run's can be larger
/// (it is the least the op works in), and then it is the only run.
pub(crate) const RUN_SCRATCH_BYTES: usize = 512 << 20;

/// A chain of box passes, each a sum along the rows and then down the
/// columns, with a pointwise step after it: what [`box_walk`] runs. The sums
/// are exact, so a sum is the same number from wherever its run began.
pub(crate) trait BoxPasses: Sync {
    /// A sample of a working row.
    type Sample: Copy + Default;
    /// A column's sum of [`BoxPasses::Sample`]s.
    type Sum: Copy + Default + AddAssign + SubAssign;
    /// Row `y` of what the first pass reads.
    fn load(&self, y: usize, line: &mut [Self::Sample]);
    /// The sum along a row, from `src` into `dst`.
    fn along(&self, src: &[Self::Sample], dst: &mut [Self::Sample]);
    /// A sample as it is added to a column's sum.
    fn wide(v: Self::Sample) -> Self::Sum;
    /// Row `y` of the next pass's input, from this pass's column sums.
    fn between(&self, y: usize, sums: &[Self::Sum], line: &mut [Self::Sample]);
    /// Row `y` of the output, from the last pass's column sums.
    fn last(&self, y: usize, sums: &[Self::Sum], out: &mut [f32]);
}

/// One pass over a run of rows.
struct BoxPass<T, S> {
    /// The rows summed along x that the window still holds, row `y` in slot
    /// `y % slots`.
    ring: Vec<T>,
    /// Each column's sum of the ring's rows inside the window.
    sums: Vec<S>,
    /// The row the next push brings.
    next: usize,
    /// The next row to come out, below `end`.
    out: usize,
    end: usize,
    /// The row handed to the next pass.
    line: Vec<T>,
}

/// `passes` box passes of radius `r` over `h` rows into `out` (rows of `w`),
/// working rows `row` samples wide, in one walk down the plane a run: each
/// row is loaded once and goes through every pass as soon as its window is
/// whole, so no plane is written and read back between passes. A run also
/// walks the `r` rows a pass that its first and last rows reach, and holds
/// `2r + 1` rows a pass; the runs are as many as keep those within
/// [`RUN_SCRATCH_BYTES`].
#[expect(clippy::too_many_arguments)]
pub(crate) fn box_walk<B: BoxPasses>(
    boxes: &B,
    out: &mut [f32],
    w: usize,
    row: usize,
    h: usize,
    r: usize,
    passes: usize,
    threads: usize,
) {
    if out.is_empty() {
        return;
    }
    let slots = r.saturating_mul(2).saturating_add(1).min(h);
    let ring = slots.saturating_mul(row);
    let bytes = ring
        .saturating_mul(passes)
        .saturating_mul(std::mem::size_of::<B::Sample>());
    let runs = (RUN_SCRATCH_BYTES / bytes.max(1)).max(1);
    let min_rows = MIN_SAMPLES_PER_RUN.div_ceil(w).max(h.div_ceil(runs));
    let threads = crate::par::Threads::Scoped(threads as u32);
    crate::par::for_each_run_min(out, w, min_rows, &threads, |y0, rows| {
        let y1 = y0 + rows.len() / w;
        let mut chain: Vec<BoxPass<B::Sample, B::Sum>> = (0..passes)
            .map(|k| {
                // The rows the passes after this one reach.
                let margin = r.saturating_mul(passes - 1 - k);
                let first = y0.saturating_sub(margin);
                BoxPass {
                    ring: vec![Default::default(); ring],
                    sums: vec![Default::default(); row],
                    next: first.saturating_sub(r),
                    out: first,
                    end: y1.saturating_add(margin).min(h),
                    line: vec![Default::default(); row],
                }
            })
            .collect();
        let reach = r.saturating_mul(passes);
        let mut input = vec![B::Sample::default(); row];
        for y in y0.saturating_sub(reach)..y1.saturating_add(reach).min(h) {
            boxes.load(y, &mut input);
            box_push(boxes, &mut chain, &input, rows, (w, h, y0), r);
        }
    });
}

/// Bring the next row into the first of `chain`, and pass on every row whose
/// window that completes; the last pass writes into `out`, whose first row is
/// `y0`.
fn box_push<B: BoxPasses>(
    boxes: &B,
    chain: &mut [BoxPass<B::Sample, B::Sum>],
    src: &[B::Sample],
    out: &mut [f32],
    (w, h, y0): (usize, usize, usize),
    r: usize,
) {
    let Some((pass, rest)) = chain.split_first_mut() else {
        return;
    };
    let row = src.len();
    let slots = pass.ring.len() / row;
    let slot = &mut pass.ring[(pass.next % slots) * row..][..row];
    boxes.along(src, slot);
    for (a, &v) in pass.sums.iter_mut().zip(slot.iter()) {
        *a += B::wide(v);
    }
    pass.next += 1;
    while pass.out < pass.end && (pass.next == h || pass.out.saturating_add(r) < pass.next) {
        let y = pass.out;
        if rest.is_empty() {
            boxes.last(y, &pass.sums, &mut out[(y - y0) * w..][..w]);
        } else {
            boxes.between(y, &pass.sums, &mut pass.line);
            box_push(boxes, rest, &pass.line, out, (w, h, y0), r);
        }
        if y >= r {
            let gone = &pass.ring[((y - r) % slots) * row..][..row];
            for (a, &v) in pass.sums.iter_mut().zip(gone) {
                *a -= B::wide(v);
            }
        }
        pass.out += 1;
    }
}

/// Box means of `src` (`w × h`), each the clipped mean [`box_mean`] takes.
struct Means<'a> {
    src: &'a [f32],
    w: usize,
    h: usize,
    r: usize,
    scales: Vec<f64>,
}

impl Means<'_> {
    /// Row `y`'s means, from its window's column sums.
    fn means(&self, y: usize, sums: &[i128], line: &mut [f32]) {
        let scale = self.scales[box_count(y, self.h, self.r)];
        for (o, &a) in line.iter_mut().zip(sums) {
            *o = (box_sum(a) * scale) as f32;
        }
    }
}

impl BoxPasses for Means<'_> {
    type Sample = f32;
    type Sum = i128;

    fn load(&self, y: usize, line: &mut [f32]) {
        line.copy_from_slice(&self.src[y * self.w..][..self.w]);
    }

    fn along(&self, src: &[f32], dst: &mut [f32]) {
        box_line(src, dst, self.r, &self.scales);
    }

    fn wide(v: f32) -> i128 {
        box_fixed(v)
    }

    fn between(&self, y: usize, sums: &[i128], line: &mut [f32]) {
        self.means(y, sums, line);
    }

    fn last(&self, y: usize, sums: &[i128], out: &mut [f32]) {
        self.means(y, sums, out);
    }
}

/// `passes` box means of radius `r` in a row, `src` into `dst`: what as many
/// [`box_mean`]s would leave, in one walk.
pub(crate) fn box_means(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
    passes: usize,
    threads: usize,
) {
    let means = Means {
        src,
        w,
        h,
        r,
        scales: box_scales(r.saturating_mul(2).saturating_add(1).min(w.max(h))),
    };
    box_walk(&means, dst, w, w, h, r, passes, threads);
}

#[cfg(test)]
thread_local! {
    /// Test-only: run [`box_mean`] as it was before its sums were exact (an
    /// `f64` running sum), so a test can measure how far that moved an op.
    pub(crate) static BOX_F64: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only: refine Dehaze's transmission with the full-resolution
    /// guided filter it used before Pass 11.
    pub(crate) static DEHAZE_FULL_GUIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The box mean as it was before Pass 9, and the full-resolution guided
/// filter Dehaze refined with before Pass 11: the references the exact box
/// mean and the fast guided filter are measured against.
#[cfg(test)]
mod reference {
    use super::{
        DEHAZE_EPSILON, DEHAZE_GUIDE_SCALE, DEHAZE_MIN_LIGHT, DEHAZE_OMEGA, DEHAZE_T0, DEHAZE_VEIL,
        Dehaze, Window, atmospheric_light, box_mean, dehaze_hold, fast_guided, for_column_runs,
        for_lines, frame_radius, luminance, min_rows, transpose,
    };

    /// Dehaze as it was before E24 (0.21.0), whole, for a test to call
    /// beside [`super::dehaze_held`]: the dark channel's minimum through a
    /// transpose, the transmission's own plane and minimum, a luminance
    /// plane for the guide and a plane per channel's box mean. The bits the
    /// lean path must write.
    pub(super) fn dehaze_planes(
        buf: &mut [f32],
        window: &Window,
        d: &Dehaze,
        luma: [f32; 3],
        held: Option<[f32; 3]>,
        threads: usize,
    ) {
        if d.amount == 0.0 {
            return;
        }
        let (w, h) = (window.width as usize, window.height as usize);
        assert_eq!(buf.len(), w * h * 3);
        let r = frame_radius(d.radius, window);
        let n = w * h;
        let a = match held {
            Some(a) => a,
            None => {
                let mut dark = vec![0f32; n];
                for_lines(&mut dark, w, threads, |y0, out| {
                    let src = &buf[y0 * w * 3..];
                    for (o, px) in out.iter_mut().zip(src.as_chunks::<3>().0) {
                        *o = px[0].min(px[1]).min(px[2]);
                    }
                });
                min_filter_transposed(&mut dark, w, h, r, threads);
                atmospheric_light(buf, &dark, w, h, threads).0
            }
        };
        let ya = luma[0] * a[0] + luma[1] * a[1] + luma[2] * a[2];
        if a.iter().any(|&c| c.is_nan() || c < DEHAZE_MIN_LIGHT)
            || ya.is_nan()
            || ya < DEHAZE_MIN_LIGHT
        {
            return;
        }
        if d.amount < 0.0 {
            let t = 1.0 - DEHAZE_VEIL * (-d.amount);
            let veil = [a[0] * (1.0 - t), a[1] * (1.0 - t), a[2] * (1.0 - t)];
            for px in buf.as_chunks_mut::<3>().0 {
                for c in 0..3 {
                    px[c] = px[c] * t + veil[c];
                }
            }
            return;
        }
        let inv = 1.0 / ya;
        let mut t = vec![0f32; n];
        for_lines(&mut t, w, threads, |y0, out| {
            let src = &buf[y0 * w * 3..];
            for (o, px) in out.iter_mut().zip(src.as_chunks::<3>().0) {
                *o = px[0].min(px[1]).min(px[2]) * inv;
            }
        });
        min_filter_transposed(&mut t, w, h, r, threads);
        for o in t.iter_mut() {
            *o = 1.0 - DEHAZE_OMEGA * *o;
        }
        let rg = r.saturating_mul(DEHAZE_GUIDE_SCALE);
        let l = luminance(buf, 3, luma, w, threads);
        let at = (window.x as usize, window.y as usize);
        fast_guided(&l, &mut t, w, h, at, rg, DEHAZE_EPSILON, threads);
        drop(l);
        recover_planes(buf, w, h, &t, rg, d.amount, threads);
    }

    /// [`super::min_filter`] as it was before E24: rows, then columns
    /// through a transpose and a frame-sized scratch plane.
    pub(super) fn min_filter_transposed(
        plane: &mut [f32],
        w: usize,
        h: usize,
        r: usize,
        threads: usize,
    ) {
        let mut t = vec![0f32; w * h];
        min_rows(plane, &mut t, w, r, threads);
        transpose(&t, plane, w, h, threads);
        min_rows(plane, &mut t, h, r, threads);
        transpose(&t, plane, h, w, threads);
    }

    /// Dehaze's recovery as it was before E24: each channel copied into a
    /// plane and box-averaged through a second.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn recover_planes(
        buf: &mut [f32],
        w: usize,
        h: usize,
        t: &[f32],
        rg: usize,
        amount: f32,
        threads: usize,
    ) {
        let n = w * h;
        let mut plane = vec![0f32; n];
        let mut scratch = vec![0f32; n];
        for c in 0..3 {
            for_lines(&mut plane, w, threads, |y0, out| {
                let src = &buf[y0 * w * 3..];
                for (o, px) in out.iter_mut().zip(src.as_chunks::<3>().0) {
                    *o = px[c];
                }
            });
            box_mean(&mut plane, &mut scratch, w, h, rg, threads);
            let m = &plane;
            for_lines(buf, w * 3, threads, |y0, rows| {
                let first = y0 * w;
                for (i, px) in rows.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let p = first + i;
                    let tt = t[p].clamp(DEHAZE_T0, 1.0);
                    let v = px[c];
                    let j = dehaze_hold((v - m[p]) / tt + m[p], v);
                    px[c] = v + amount * (j - v);
                }
            });
        }
    }

    /// The mean over `[i − r, i + r]` clipped to the line, as a running sum in
    /// `f64` divided by the number of samples inside.
    fn box_line_f64(src: &[f32], dst: &mut [f32], r: usize) {
        let n = src.len();
        if n == 0 {
            return;
        }
        let mut sum = 0f64;
        for &v in &src[..=r.min(n - 1)] {
            sum += v as f64;
        }
        for i in 0..n {
            let count = ((i + r).min(n - 1) - i.saturating_sub(r) + 1) as f64;
            dst[i] = (sum / count) as f32;
            if i + r + 1 < n {
                sum += src[i + r + 1] as f64;
            }
            if i >= r {
                sum -= src[i - r] as f64;
            }
        }
    }

    /// The horizontal pass, `src` rows into `dst` rows.
    pub(super) fn box_rows_f64(src: &[f32], dst: &mut [f32], w: usize, r: usize, threads: usize) {
        for_lines(dst, w, threads, |y0, rows| {
            for (yi, out) in rows.chunks_exact_mut(w).enumerate() {
                box_line_f64(&src[(y0 + yi) * w..][..w], out, r);
            }
        });
    }

    /// The vertical pass, `src` columns into `dst` columns: the same running sum
    /// as [`box_line`], one accumulator per column, over runs of whole columns.
    /// Each run gets its own column segment of every row of `dst`, so no two
    /// threads touch the same sample and each column's arithmetic is the
    /// single-threaded arithmetic.
    pub(super) fn box_columns_f64(
        src: &[f32],
        dst: &mut [f32],
        w: usize,
        h: usize,
        r: usize,
        threads: usize,
    ) {
        let job = |x0: usize, rows: &mut [&mut [f32]]| {
            let cw = rows.first().map_or(0, |row| row.len());
            let mut acc = vec![0f64; cw];
            let column = |y: usize| &src[y * w + x0..][..cw];
            for y in 0..=r.min(h - 1) {
                for (a, &v) in acc.iter_mut().zip(column(y)) {
                    *a += v as f64;
                }
            }
            for (y, out) in rows.iter_mut().enumerate() {
                let count = ((y + r).min(h - 1) - y.saturating_sub(r) + 1) as f64;
                for (o, &a) in out.iter_mut().zip(&acc) {
                    *o = (a / count) as f32;
                }
                if y + r + 1 < h {
                    for (a, &v) in acc.iter_mut().zip(column(y + r + 1)) {
                        *a += v as f64;
                    }
                }
                if y >= r {
                    for (a, &v) in acc.iter_mut().zip(column(y - r)) {
                        *a -= v as f64;
                    }
                }
            }
        };
        for_column_runs(dst, w, h, threads, job);
    }

    /// The guided filter of `p` by `guide`: six planes at the peak (the guide,
    /// four means and one scratch; `p` itself is reused once its two means are
    /// taken).
    pub(super) fn guided(
        guide: &[f32],
        mut p: Vec<f32>,
        w: usize,
        h: usize,
        r: usize,
        eps: f32,
        threads: usize,
    ) -> Vec<f32> {
        let n = w * h;
        let mut scratch = vec![0f32; n];
        let mut mean_i = guide.to_vec();
        box_mean(&mut mean_i, &mut scratch, w, h, r, threads);
        let mut mean_ip = vec![0f32; n];
        {
            let p: &[f32] = &p;
            for_lines(&mut mean_ip, w, threads, |y0, out| {
                let base = y0 * w;
                for (k, o) in out.iter_mut().enumerate() {
                    *o = guide[base + k] * p[base + k];
                }
            });
        }
        box_mean(&mut mean_ip, &mut scratch, w, h, r, threads);
        let mut mean_p = p.clone();
        box_mean(&mut mean_p, &mut scratch, w, h, r, threads);
        // `p` is done with: it becomes mean(I²).
        for_lines(&mut p, w, threads, |y0, out| {
            for (o, &g) in out.iter_mut().zip(&guide[y0 * w..]) {
                *o = g * g;
            }
        });
        let mut mean_ii = p;
        box_mean(&mut mean_ii, &mut scratch, w, h, r, threads);

        // a into `mean_ip`, b into `mean_p`.
        {
            let (mi, mp, mii) = (&mean_i, &mean_p, &mean_ii);
            for_lines(&mut mean_ip, w, threads, |y0, out| {
                let base = y0 * w;
                for (k, o) in out.iter_mut().enumerate() {
                    let (m, pm) = (mi[base + k], mp[base + k]);
                    let cov = *o - m * pm;
                    let var = (mii[base + k] - m * m).max(0.0);
                    *o = cov / (var + eps);
                }
            });
        }
        drop(mean_ii);
        {
            let (a, mi) = (&mean_ip, &mean_i);
            for_lines(&mut mean_p, w, threads, |y0, out| {
                let base = y0 * w;
                for (k, o) in out.iter_mut().enumerate() {
                    *o -= a[base + k] * mi[base + k];
                }
            });
        }
        box_mean(&mut mean_ip, &mut scratch, w, h, r, threads);
        box_mean(&mut mean_p, &mut scratch, w, h, r, threads);
        {
            let a: &[f32] = &mean_ip;
            for_lines(&mut mean_p, w, threads, |y0, out| {
                let base = y0 * w;
                for (k, o) in out.iter_mut().enumerate() {
                    *o += a[base + k] * guide[base + k];
                }
            });
        }
        mean_p
    }
}

// ── Minimum ──────────────────────────────────────────────────────────────────

/// The minimum over `[i − r, i + r]` clipped to the line, by van Herk /
/// Gil–Werman: the line is padded with `+∞` by `r` on both sides and cut into
/// blocks of `k = 2r + 1`; `g` is the running minimum from each block's
/// start, `hh` the running minimum to each block's end, and every window of
/// length `k` is `min(hh[start], g[end])`.
fn min_line(src: &[f32], dst: &mut [f32], r: usize, g: &mut Vec<f32>, hh: &mut Vec<f32>) {
    let n = src.len();
    let k = 2 * r + 1;
    let padded = n + 2 * r;
    let at = |i: usize| {
        if i >= r && i < r + n {
            src[i - r]
        } else {
            f32::INFINITY
        }
    };
    g.clear();
    g.resize(padded, f32::INFINITY);
    hh.clear();
    hh.resize(padded, f32::INFINITY);
    for i in 0..padded {
        g[i] = if i.is_multiple_of(k) {
            at(i)
        } else {
            g[i - 1].min(at(i))
        };
    }
    for i in (0..padded).rev() {
        hh[i] = if i % k == k - 1 || i == padded - 1 {
            at(i)
        } else {
            hh[i + 1].min(at(i))
        };
    }
    for (j, o) in dst.iter_mut().enumerate() {
        *o = hh[j].min(g[j + k - 1]);
    }
}

/// The rows of the transposing minimum: the test reference since E24.
#[cfg(test)]
fn min_rows(src: &[f32], dst: &mut [f32], w: usize, r: usize, threads: usize) {
    for_lines(dst, w, threads, |y0, rows| {
        let (mut g, mut hh) = (Vec::new(), Vec::new());
        for (yi, out) in rows.chunks_exact_mut(w).enumerate() {
            min_line(&src[(y0 + yi) * w..][..w], out, r, &mut g, &mut hh);
        }
    });
}

#[cfg(test)]
/// `dst[x][y] = src[y][x]`: `src` is `h` lines of `w`, `dst` `w` lines of
/// `h`. Blocked so a run reads a few cache lines of `src` at a time.
fn transpose(src: &[f32], dst: &mut [f32], w: usize, h: usize, threads: usize) {
    const BLOCK: usize = 32;
    for_lines(dst, h, threads, |x0, lines| {
        let count = lines.len().checked_div(h).unwrap_or(0);
        for yb in (0..h).step_by(BLOCK) {
            let ye = (yb + BLOCK).min(h);
            for xi in 0..count {
                let x = x0 + xi;
                for (o, y) in lines[xi * h + yb..xi * h + ye].iter_mut().zip(yb..ye) {
                    *o = src[y * w + x];
                }
            }
        }
    });
}

/// The clipped `(2r + 1)²` maximum of `plane`, in place: the minimum of the
/// negated plane, negated back — both exact. A test reference since Pass 125
/// (a refine's grow was its last caller; the mask's shift takes a disc).
#[cfg(test)]
pub(crate) fn max_filter(plane: &mut [f32], w: usize, h: usize, r: usize, threads: usize) {
    for_lines(plane, w.max(1), threads, |_, run| {
        run.iter_mut().for_each(|v| *v = -*v)
    });
    min_filter(plane, w, h, r, threads);
    for_lines(plane, w.max(1), threads, |_, run| {
        run.iter_mut().for_each(|v| *v = -*v)
    });
}

/// The clipped `(2r + 1)²` minimum of `plane`, in place. Exact, so the
/// split cannot matter.
///
/// In place since E24 (0.21.0), by [`filter_separably`], so nothing
/// frame-sized is allocated. The minimum is exact, so this is the same bits
/// as the transposing form it replaced (`reference::min_filter_transposed`).
pub(crate) fn min_filter(plane: &mut [f32], w: usize, h: usize, r: usize, threads: usize) {
    let pass = || {
        let (mut g, mut hh) = (Vec::new(), Vec::new());
        move |src: &[f32], dst: &mut [f32]| min_line(src, dst, r, &mut g, &mut hh)
    };
    filter_separably(plane, w, h, threads, pass, pass);
}

/// How many columns [`filter_separably`] gathers at a time: a cache line of
/// `f32`.
const COLUMN_BLOCK: usize = 16;

/// `plane` (`w × h`) filtered along its rows, then along its columns, in
/// place. `rows` and `columns` each make one run's line filter (with its own
/// scratch), which writes every sample of `dst` from the whole line `src`.
///
/// A column is not walked down the plane, where every tap is another row
/// away: a block of [`COLUMN_BLOCK`] columns is gathered into lines in one
/// walk down the rows, filtered, and written back a row at a time.
pub(crate) fn filter_separably<R, C>(
    plane: &mut [f32],
    w: usize,
    h: usize,
    threads: usize,
    rows: impl Fn() -> R + Sync,
    columns: impl Fn() -> C + Sync,
) where
    R: FnMut(&[f32], &mut [f32]),
    C: FnMut(&[f32], &mut [f32]),
{
    if w == 0 || h == 0 {
        return;
    }
    for_lines(plane, w, threads, |_, run| {
        let (mut filter, mut line) = (rows(), vec![0f32; w]);
        for row in run.chunks_exact_mut(w) {
            line.copy_from_slice(row);
            filter(&line, row);
        }
    });
    for_column_runs(plane, w, h, threads, |_, run| {
        let cw = run.first().map_or(0, |row| row.len());
        let mut filter = columns();
        let mut src = vec![0f32; COLUMN_BLOCK * h];
        let mut dst = vec![0f32; COLUMN_BLOCK * h];
        for xb in (0..cw).step_by(COLUMN_BLOCK) {
            let bw = COLUMN_BLOCK.min(cw - xb);
            for (y, row) in run.iter().enumerate() {
                for (k, &v) in row[xb..xb + bw].iter().enumerate() {
                    src[k * h + y] = v;
                }
            }
            for (s, d) in src.chunks_exact(h).zip(dst.chunks_exact_mut(h)).take(bw) {
                filter(s, d);
            }
            for (y, row) in run.iter_mut().enumerate() {
                for (k, o) in row[xb..xb + bw].iter_mut().enumerate() {
                    *o = dst[k * h + y];
                }
            }
        }
    });
}

// ── Guided filter ────────────────────────────────────────────────────────────

/// The guided filter of `i` by itself, in one walk: two passes of two box
/// means each (of `I` and `I²`, then of `a` and `b`), a working row holding
/// the two planes' rows end to end.
struct Guided<'a> {
    /// `i` and the scales; its width is one plane's.
    means: Means<'a>,
    eps: f32,
}

impl BoxPasses for Guided<'_> {
    type Sample = f32;
    type Sum = i128;

    fn load(&self, y: usize, line: &mut [f32]) {
        let (i, sq) = line.split_at_mut(self.means.w);
        self.means.load(y, i);
        for (o, &v) in sq.iter_mut().zip(i.iter()) {
            *o = v * v;
        }
    }

    fn along(&self, src: &[f32], dst: &mut [f32]) {
        let w = self.means.w;
        self.means.along(&src[..w], &mut dst[..w]);
        self.means.along(&src[w..], &mut dst[w..]);
    }

    fn wide(v: f32) -> i128 {
        box_fixed(v)
    }

    /// `a` and `b` of the window centred on each pixel.
    fn between(&self, y: usize, sums: &[i128], line: &mut [f32]) {
        self.means.means(y, sums, line);
        let (mean, sq) = line.split_at_mut(self.means.w);
        for (m, s) in mean.iter_mut().zip(sq) {
            let var = (*s - *m * *m).max(0.0);
            let a = var / (var + self.eps);
            *s = *m - a * *m;
            *m = a;
        }
    }

    /// `q = mean(a) · I + mean(b)`.
    fn last(&self, y: usize, sums: &[i128], out: &mut [f32]) {
        let w = self.means.w;
        let (a, b) = sums.split_at(w);
        self.means.means(y, b, out);
        let scale = self.means.scales[box_count(y, self.means.h, self.means.r)];
        for ((o, &a), &i) in out.iter_mut().zip(a).zip(&self.means.src[y * w..][..w]) {
            *o += (box_sum(a) * scale) as f32 * i;
        }
    }
}

/// The guided filter of `i` by itself ([`Guided`]).
fn guided_self(i: &[f32], w: usize, h: usize, r: usize, eps: f32, threads: usize) -> Vec<f32> {
    let mut q = vec![0f32; i.len()];
    let guided = Guided {
        means: Means {
            src: i,
            w,
            h,
            r,
            scales: box_scales(r.saturating_mul(2).saturating_add(1).min(w.max(h))),
        },
        eps,
    };
    box_walk(&guided, &mut q, w, w * 2, h, r, 2, threads);
    q
}

/// He & Sun's guided-filter coefficients of `p` by `guide`, a `w × h` pair,
/// over clipped `(2r + 1)²` boxes: `a = cov(I, p) / (var(I) + ε)` and
/// `b = mean(p) − a · mean(I)`, each then box-averaged again. The filtered
/// plane is `mean(a) · I + mean(b)` — here, or (the fast guided filter) at a
/// finer resolution, with the two coefficient planes resampled to it and the
/// finer guide in place of `I`. Returns `(mean(a), mean(b))`.
pub(crate) fn guided_coefficients(
    guide: &[f32],
    p: &[f32],
    w: usize,
    h: usize,
    r: usize,
    eps: f32,
    threads: usize,
) -> (Vec<f32>, Vec<f32>) {
    let (mut a, mut b) = centred_coefficients(guide, p, w, h, r, eps, threads);
    let mut scratch = vec![0f32; w * h];
    box_mean(&mut a, &mut scratch, w, h, r, threads);
    box_mean(&mut b, &mut scratch, w, h, r, threads);
    (a, b)
}

/// [`guided_coefficients`] before their second box average: each pixel's
/// `a`, `b` are those of the one window centred on it.
pub(crate) fn centred_coefficients(
    guide: &[f32],
    p: &[f32],
    w: usize,
    h: usize,
    r: usize,
    eps: f32,
    threads: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mut scratch = vec![0f32; n];
    let mut mean_i = guide.to_vec();
    box_mean(&mut mean_i, &mut scratch, w, h, r, threads);
    let mut mean_p = p.to_vec();
    box_mean(&mut mean_p, &mut scratch, w, h, r, threads);
    let mut mean_ip = vec![0f32; n];
    for_lines(&mut mean_ip, w, threads, |y0, out| {
        let base = y0 * w;
        for (k, o) in out.iter_mut().enumerate() {
            *o = guide[base + k] * p[base + k];
        }
    });
    box_mean(&mut mean_ip, &mut scratch, w, h, r, threads);
    let mut mean_ii = vec![0f32; n];
    for_lines(&mut mean_ii, w, threads, |y0, out| {
        for (o, &i) in out.iter_mut().zip(&guide[y0 * w..]) {
            *o = i * i;
        }
    });
    box_mean(&mut mean_ii, &mut scratch, w, h, r, threads);
    // a into `mean_ip`, then b into `mean_p`.
    {
        let (mi, mp, mii) = (&mean_i, &mean_p, &mean_ii);
        for_lines(&mut mean_ip, w, threads, |y0, out| {
            let base = y0 * w;
            for (k, o) in out.iter_mut().enumerate() {
                let (m, pm) = (mi[base + k], mp[base + k]);
                let var = (mii[base + k] - m * m).max(0.0);
                let cov = *o - m * pm;
                *o = cov / (var + eps);
            }
        });
    }
    drop(mean_ii);
    {
        let (a, mi) = (&mean_ip, &mean_i);
        for_lines(&mut mean_p, w, threads, |y0, out| {
            let base = y0 * w;
            for (k, o) in out.iter_mut().enumerate() {
                *o -= a[base + k] * mi[base + k];
            }
        });
    }
    drop(mean_i);
    (mean_ip, mean_p)
}

// ── Fast guided filter ───────────────────────────────────────────────────────

/// The subsampling and the coarse box radius of [`fast_guided`] for a box
/// radius of `r` frame pixels: `s = max(1, ⌊r/4⌋)` and `r_s = max(1,
/// round(r / s))` — He & Sun's `s ≤ r/4`, so the coarse box is about four
/// cells whatever the resolution, and a preview and its export subsample at
/// the same place relative to the picture.
pub(crate) fn fast_guided_geometry(r: usize) -> (usize, usize) {
    let s = (r / 4).max(1);
    let coarse = ((r as f64 / s as f64).round() as usize).max(1);
    (s, coarse)
}

/// How far [`fast_guided`] reads, in frame pixels: a pixel interpolates two
/// cells, each the box mean of box means `2 r_s` cells across, and a cell is
/// `s` pixels — `s (2 r_s + 3)` covers it with the cell it sits in. A buffer
/// that holds that much of the frame around a pixel gives it the frame's
/// value.
pub(crate) fn fast_guided_reach(r: usize) -> usize {
    let (s, coarse) = fast_guided_geometry(r);
    s * (2 * coarse + 3)
}

/// He & Sun's fast guided filter (2015) of `p` by `guide`, both `w × h`, in
/// place: the buffer is a window of the frame whose top-left pixel is frame
/// pixel `at`. With `s`, `r_s` from [`fast_guided_geometry`]:
///
/// ```text
/// cell (i, j)  = frame pixels [i s, (i+1) s) × [j s, (j+1) s)
/// I_s, p_s     = each cell's mean of guide and p, over the pixels of it the buffer holds
/// a, b         = guided_coefficients(I_s, p_s, r_s, ε), each box-averaged again
/// q(x)         = â(x) · guide(x) + b̂(x)
/// ```
///
/// `â`, `b̂` bilinear between cell centres `((i + ½) s, (j + ½) s)`, held at
/// the outermost centres. The cells sit on **frame** multiples of `s`, so a
/// window holds the frame's own cells wherever it holds them whole, its box
/// means are exact (fixed point), and its interpolation is the frame's: `q`
/// is the frame's value at every pixel [`fast_guided_reach`] or further from
/// the window's inner edges. Memory: two coarse planes and the coefficients,
/// `1/s²` of the frame each; nothing frame-sized beyond what is passed in.
/// At `s = 1` it is the plain guided filter.
#[expect(clippy::too_many_arguments)]
pub(crate) fn fast_guided(
    guide: &[f32],
    p: &mut [f32],
    w: usize,
    h: usize,
    at: (usize, usize),
    r: usize,
    eps: f32,
    threads: usize,
) {
    fast_guided_with(
        guide,
        p,
        w,
        h,
        at,
        fast_guided_geometry(r),
        eps,
        false,
        threads,
    )
}

/// [`fast_guided`] at a stated `(s, r_s)` (`(1, r)` is the plain guided
/// filter), and with `centred` the coefficients of the window centred on
/// each cell, not their box average ([`centred_coefficients`]). Pass 94a's
/// calibration compares them.
#[expect(clippy::too_many_arguments)]
pub(crate) fn fast_guided_with(
    guide: &[f32],
    p: &mut [f32],
    w: usize,
    h: usize,
    at: (usize, usize),
    (s, coarse): (usize, usize),
    eps: f32,
    centred: bool,
    threads: usize,
) {
    fast_guided_by(
        &|i: usize| guide[i],
        p,
        w,
        h,
        at,
        (s, coarse),
        eps,
        centred,
        threads,
    )
}

/// The fast guided filter's cells over a `w × h` buffer whose top-left is
/// frame pixel `at`: `size` cells from frame cell `first`, each `s` pixels.
struct Cells {
    s: usize,
    at: (usize, usize),
    w: usize,
    h: usize,
    first: (usize, usize),
    size: (usize, usize),
}

impl Cells {
    /// Each cell's mean of `plane(y × w + x)` over the buffer pixels it
    /// holds: a sum in `f64` in row-major order, so a whole cell has the
    /// same mean in any window.
    fn means<F: Fn(usize) -> f32 + Sync>(&self, plane: &F, threads: usize) -> Vec<f32> {
        let Cells {
            s,
            at: (fx, fy),
            w,
            h,
            first: (cx0, cy0),
            size: (lw, lh),
        } = *self;
        let mut low = vec![0f32; lw * lh];
        for_lines(&mut low, lw, threads, |j0, rows| {
            for (jj, row) in rows.chunks_exact_mut(lw).enumerate() {
                let cj = cy0 + j0 + jj;
                let (y0, y1) = ((cj * s).max(fy) - fy, ((cj + 1) * s).min(fy + h) - fy);
                for (ii, o) in row.iter_mut().enumerate() {
                    let ci = cx0 + ii;
                    let (x0, x1) = ((ci * s).max(fx) - fx, ((ci + 1) * s).min(fx + w) - fx);
                    let mut sum = 0f64;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            sum += plane(y * w + x) as f64;
                        }
                    }
                    *o = (sum / ((y1 - y0) * (x1 - x0)) as f64) as f32;
                }
            }
        });
        low
    }
}

/// [`fast_guided_with`] with the guide read through `guide(y × w + x)`, so
/// a guide computed from the pixels (Dehaze's luminance) needs no plane of
/// its own. The same arithmetic on the same values: the same bits.
#[expect(clippy::too_many_arguments)]
pub(crate) fn fast_guided_by<G>(
    guide: &G,
    p: &mut [f32],
    w: usize,
    h: usize,
    at: (usize, usize),
    (s, coarse): (usize, usize),
    eps: f32,
    centred: bool,
    threads: usize,
) where
    G: Fn(usize) -> f32 + Sync,
{
    if w == 0 || h == 0 {
        return;
    }
    let (fx, fy) = at;
    let (cx0, cy0) = (fx / s, fy / s);
    let (lw, lh) = ((fx + w).div_ceil(s) - cx0, (fy + h).div_ceil(s) - cy0);

    // Each cell's mean over the buffer pixels it holds: a sum in `f64` in
    // row-major order, so a whole cell has the same mean in any window.
    let cells = Cells {
        s,
        at,
        w,
        h,
        first: (cx0, cy0),
        size: (lw, lh),
    };
    let low_i = cells.means(guide, threads);
    let low_p = {
        let p: &[f32] = p;
        cells.means(&|i: usize| p[i], threads)
    };
    let (a, b) = if centred {
        centred_coefficients(&low_i, &low_p, lw, lh, coarse, eps, threads)
    } else {
        guided_coefficients(&low_i, &low_p, lw, lh, coarse, eps, threads)
    };
    drop((low_i, low_p));

    // Where each column and row falls between cell centres, in frame cell
    // coordinates (so the fraction is the frame's), held to the cells here.
    let place = |first: usize, len: usize, c0: usize, cells: usize| -> Vec<(usize, usize, f32)> {
        (0..len)
            .map(|k| {
                let u = ((first + k) as f64 + 0.5) / s as f64 - 0.5;
                let u = u.clamp(c0 as f64, (c0 + cells - 1) as f64);
                let i0 = u.floor();
                let t = (u - i0) as f32;
                let i0 = i0 as usize - c0;
                (i0, (i0 + 1).min(cells - 1), t)
            })
            .collect()
    };
    let (xs, ys) = (place(fx, w, cx0, lw), place(fy, h, cy0, lh));
    let (a, b, xs, ys) = (&a, &b, &xs, &ys);
    for_lines(p, w, threads, |y0, rows| {
        for (yy, row) in rows.chunks_exact_mut(w).enumerate() {
            let y = y0 + yy;
            let (j0, j1, ty) = ys[y];
            let (ra0, ra1) = (&a[j0 * lw..][..lw], &a[j1 * lw..][..lw]);
            let (rb0, rb1) = (&b[j0 * lw..][..lw], &b[j1 * lw..][..lw]);
            for (x, o) in row.iter_mut().enumerate() {
                let (i0, i1, tx) = xs[x];
                let lerp = |r0: &[f32], r1: &[f32]| {
                    let top = r0[i0] + tx * (r0[i1] - r0[i0]);
                    let bottom = r1[i0] + tx * (r1[i1] - r1[i0]);
                    top + ty * (bottom - top)
                };
                *o = lerp(ra0, ra1) * guide(y * w + x) + lerp(rb0, rb1);
            }
        }
    });
}

/// He & Sun's fast guided filter of `p` by a three-channel `guide`
/// (interleaved RGB, `3 w h` samples), in place: [`fast_guided`] with the
/// colour form of the guided filter (He, Sun & Tang 2013, eq. 14), on the
/// same frame-anchored cells. Per cell, over the box means of radius `r_s`:
///
/// ```text
/// Σ    = the 3×3 covariance of I_s,  cov = the covariance of I_s with p_s
/// a    = (Σ + ε U)⁻¹ cov,  b = mean(p_s) − a · mean(I_s)     (solved in f64)
/// â, b̂ = a, b box-averaged again, then interpolated as fast_guided's are
/// q(x) = â(x) · guide(x) + b̂(x)
/// ```
///
/// A cell whose `Σ + ε U` is not positive definite in `f64` (it is, for any
/// finite guide and `ε > 0`, up to rounding) takes `a = 0`, `b = mean(p_s)`.
/// The same window rules as [`fast_guided`]: a buffer holding
/// [`fast_guided_reach`] of the frame around a pixel gives it the frame's
/// value, on any thread count.
#[expect(clippy::too_many_arguments)]
pub(crate) fn fast_guided_colour(
    guide: &[f32],
    p: &mut [f32],
    w: usize,
    h: usize,
    at: (usize, usize),
    r: usize,
    eps: f32,
    threads: usize,
) {
    if w == 0 || h == 0 {
        return;
    }
    let (s, coarse) = fast_guided_geometry(r);
    let (fx, fy) = at;
    let (cx0, cy0) = (fx / s, fy / s);
    let (lw, lh) = ((fx + w).div_ceil(s) - cx0, (fy + h).div_ceil(s) - cy0);
    let n = lw * lh;

    // Each cell's mean of one channel of a plane `stride` samples a pixel:
    // a sum in `f64` in row-major order, as fast_guided's.
    let cell_means = |plane: &[f32], stride: usize, offset: usize| {
        let mut low = vec![0f32; n];
        for_lines(&mut low, lw, threads, |j0, rows| {
            for (jj, row) in rows.chunks_exact_mut(lw).enumerate() {
                let cj = cy0 + j0 + jj;
                let (y0, y1) = ((cj * s).max(fy) - fy, ((cj + 1) * s).min(fy + h) - fy);
                for (ii, o) in row.iter_mut().enumerate() {
                    let ci = cx0 + ii;
                    let (x0, x1) = ((ci * s).max(fx) - fx, ((ci + 1) * s).min(fx + w) - fx);
                    let mut sum = 0f64;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            sum += plane[(y * w + x) * stride + offset] as f64;
                        }
                    }
                    *o = (sum / ((y1 - y0) * (x1 - x0)) as f64) as f32;
                }
            }
        });
        low
    };
    let low_i = [
        cell_means(guide, 3, 0),
        cell_means(guide, 3, 1),
        cell_means(guide, 3, 2),
    ];
    let low_p = cell_means(p, 1, 0);

    // The box means: I (3), p, I Iᵀ (6, upper triangle), I p (3).
    let mut scratch = vec![0f32; n];
    let mut boxed = |plane: Vec<f32>| {
        let mut plane = plane;
        box_mean(&mut plane, &mut scratch, lw, lh, coarse, threads);
        plane
    };
    let product = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).collect::<Vec<f32>>();
    const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    let ii: Vec<Vec<f32>> = PAIRS
        .iter()
        .map(|&(a, b)| boxed(product(&low_i[a], &low_i[b])))
        .collect();
    let ip: Vec<Vec<f32>> = (0..3).map(|c| boxed(product(&low_i[c], &low_p))).collect();
    let mi: Vec<Vec<f32>> = low_i.iter().map(|c| boxed(c.clone())).collect();
    let mp = boxed(low_p);
    drop(low_i);

    // a (three planes) and b, per cell.
    let mut coef = vec![0f32; n * 4];
    {
        let (ii, ip, mi, mp) = (&ii, &ip, &mi, &mp);
        let eps = eps as f64;
        for_lines(&mut coef, lw * 4, threads, |j0, rows| {
            for (k, o) in rows.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let i = j0 * lw + k;
                let m = [mi[0][i] as f64, mi[1][i] as f64, mi[2][i] as f64];
                let pm = mp[i] as f64;
                let c = |q: usize| {
                    let (a, b) = PAIRS[q];
                    ii[q][i] as f64 - m[a] * m[b]
                };
                // Σ + εU, symmetric: [s00 s01 s02; s01 s11 s12; s02 s12 s22].
                let (s00, s01, s02, s11, s12, s22) =
                    (c(0) + eps, c(1), c(2), c(3) + eps, c(4), c(5) + eps);
                let v = [
                    ip[0][i] as f64 - m[0] * pm,
                    ip[1][i] as f64 - m[1] * pm,
                    ip[2][i] as f64 - m[2] * pm,
                ];
                // The inverse by cofactors.
                let (c00, c01, c02) = (
                    s11 * s22 - s12 * s12,
                    s02 * s12 - s01 * s22,
                    s01 * s12 - s02 * s11,
                );
                let (c11, c12, c22) = (
                    s00 * s22 - s02 * s02,
                    s01 * s02 - s00 * s12,
                    s00 * s11 - s01 * s01,
                );
                let det = s00 * c00 + s01 * c01 + s02 * c02;
                let a = if det > 0.0 && det.is_finite() {
                    [
                        (c00 * v[0] + c01 * v[1] + c02 * v[2]) / det,
                        (c01 * v[0] + c11 * v[1] + c12 * v[2]) / det,
                        (c02 * v[0] + c12 * v[1] + c22 * v[2]) / det,
                    ]
                } else {
                    [0.0; 3]
                };
                let b = pm - a[0] * m[0] - a[1] * m[1] - a[2] * m[2];
                o.copy_from_slice(&[a[0] as f32, a[1] as f32, a[2] as f32, b as f32]);
            }
        });
    }
    drop((ii, ip, mi, mp));
    let planes: Vec<Vec<f32>> = (0..4)
        .map(|c| boxed(coef.iter().skip(c).step_by(4).copied().collect()))
        .collect();
    drop(coef);

    // Where each column and row falls between cell centres: fast_guided's.
    let place = |first: usize, len: usize, c0: usize, cells: usize| -> Vec<(usize, usize, f32)> {
        (0..len)
            .map(|k| {
                let u = ((first + k) as f64 + 0.5) / s as f64 - 0.5;
                let u = u.clamp(c0 as f64, (c0 + cells - 1) as f64);
                let i0 = u.floor();
                let t = (u - i0) as f32;
                let i0 = i0 as usize - c0;
                (i0, (i0 + 1).min(cells - 1), t)
            })
            .collect()
    };
    let (xs, ys) = (place(fx, w, cx0, lw), place(fy, h, cy0, lh));
    let (planes, xs, ys) = (&planes, &xs, &ys);
    for_lines(p, w, threads, |y0, rows| {
        for (yy, row) in rows.chunks_exact_mut(w).enumerate() {
            let y = y0 + yy;
            let (j0, j1, ty) = ys[y];
            for (x, o) in row.iter_mut().enumerate() {
                let (i0, i1, tx) = xs[x];
                let lerp = |plane: &[f32]| {
                    let (r0, r1) = (&plane[j0 * lw..][..lw], &plane[j1 * lw..][..lw]);
                    let top = r0[i0] + tx * (r0[i1] - r0[i0]);
                    let bottom = r1[i0] + tx * (r1[i1] - r1[i0]);
                    top + ty * (bottom - top)
                };
                let px = &guide[(y * w + x) * 3..][..3];
                *o = lerp(&planes[0]) * px[0]
                    + lerp(&planes[1]) * px[1]
                    + lerp(&planes[2]) * px[2]
                    + lerp(&planes[3]);
            }
        }
    });
}

// ── Threads ──────────────────────────────────────────────────────────────────

/// Below this many samples a run costs more to start than it saves. Only the
/// split depends on it, never a result.
const MIN_SAMPLES_PER_RUN: usize = 1 << 14;

/// How many runs `lines` lines of `line_len` samples are cut into, on the
/// shared `par` splitter with this module's minimum samples per run.
fn run_count(lines: usize, line_len: usize, threads: usize) -> usize {
    crate::par::runs_min(lines * line_len, threads, MIN_SAMPLES_PER_RUN).min(lines.max(1))
}

/// Run `f(first_line, run)` over `data` cut into contiguous runs of whole
/// lines of `stride` elements, on the shared `par` splitter.
fn for_lines<T, F>(data: &mut [T], stride: usize, threads: usize, f: F)
where
    T: Send + 'static,
    F: Fn(usize, &mut [T]) + Sync,
{
    if stride == 0 || data.is_empty() {
        return;
    }
    let min_units = MIN_SAMPLES_PER_RUN.div_ceil(stride.max(1)).max(1);
    crate::par::for_each_run_min(
        data,
        stride,
        min_units,
        &crate::par::Threads::Scoped(threads as u32),
        f,
    );
}

/// `f(first_line, count)` over `lines` lines cut into contiguous runs,
/// collecting what each returns in line order, on the shared `par` splitter.
fn map_lines<R, F>(lines: usize, line_len: usize, threads: usize, f: F) -> Vec<R>
where
    R: Send + 'static,
    F: Fn(usize, usize) -> R + Sync,
{
    let min_units = MIN_SAMPLES_PER_RUN.div_ceil(line_len.max(1)).max(1);
    crate::par::map_ranges_min(
        lines,
        min_units,
        &crate::par::Threads::Scoped(threads as u32),
        f,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::mask::MaskBounds;

    const REC2020: [f32; 3] = [0.2627, 0.6780, 0.0593];

    /// A deterministic uniform source (an LCG), `0..1`.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
        }
    }

    fn random_plane(w: usize, h: usize, seed: u64) -> Vec<f32> {
        let mut rng = Lcg(seed);
        (0..w * h).map(|_| rng.next()).collect()
    }

    /// A smooth picture with edges and texture, three channels.
    fn picture(w: usize, h: usize, seed: u64) -> Vec<f32> {
        let mut rng = Lcg(seed);
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let step = if x > w / 3 && y < 2 * h / 3 {
                    0.35
                } else {
                    0.0
                };
                let base = 0.2 + 0.3 * (x as f32 / w as f32) + step;
                let tex = 0.03 * (rng.next() - 0.5);
                out.push(base + tex + 0.05);
                out.push(base + tex);
                out.push(base + tex - 0.04 + 0.1 * (y as f32 / h as f32));
            }
        }
        out
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Run `f` with the box mean as it was before its sums were exact.
    fn with_f64_box<R>(f: impl FnOnce() -> R) -> R {
        BOX_F64.with(|b| b.set(true));
        let out = f();
        BOX_F64.with(|b| b.set(false));
        out
    }

    /// The rectangle `(x0, y0, w, h)` of a `fw`-wide interleaved buffer.
    fn cut(
        buf: &[f32],
        fw: usize,
        ch: usize,
        (x0, y0, w, h): (usize, usize, usize, usize),
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h * ch);
        for y in y0..y0 + h {
            out.extend_from_slice(&buf[(y * fw + x0) * ch..(y * fw + x0 + w) * ch]);
        }
        out
    }

    /// Sharpen on a step, LocalContrast on two levels and Dehaze both ways,
    /// each against its stated formula worked in `f64` here.
    #[test]
    fn sharpen_local_contrast_and_the_veil_are_their_stated_formulas() {
        let w = 12usize;
        let window = Window::full(w as u32, 1);
        let step: Vec<f32> = (0..w).map(|x| if x < 6 { 0.2 } else { 0.7 }).collect();
        let at = |x: isize| {
            // The plane filters' mirror: the edge sample is not repeated.
            let n = w as isize;
            let m = x.rem_euclid(2 * n - 2);
            f64::from(step[if m < n { m } else { 2 * n - 2 - m } as usize])
        };

        let s = Sharpen {
            amount: 1.5,
            radius: 1.0,
            detail: 0.5,
            masking: 0.0,
        };
        let taps: Vec<f64> = (-3i32..=3)
            .map(|j| (-f64::from(j * j) / 2.0).exp())
            .collect();
        let sum: f64 = taps.iter().sum();
        let knee = 0.02 * 50f64.powf(0.5);
        let mut got = step.clone();
        sharpen(&mut got, 1, &window, &s, REC2020, 1).unwrap();
        for (x, g) in got.iter().enumerate() {
            let blurred: f64 = (-3isize..=3)
                .map(|j| taps[(j + 3) as usize] / sum * at(x as isize + j))
                .sum();
            let h = at(x as isize) - blurred;
            let want = at(x as isize) + 1.5 * h / (1.0 + (h / knee) * (h / knee)).sqrt();
            assert!(
                (f64::from(*g) - want).abs() < 1e-5,
                "sharpen {x}: {g} vs {want}"
            );
        }

        // The guided filter at r = 1 on one row: boxes clipped to the row.
        let lc = LocalContrast {
            amount: 1.0,
            radius: 0.2,
            midtones: 0.5,
        };
        let boxed = |v: &[f64]| -> Vec<f64> {
            (0..w)
                .map(|i| {
                    let (lo, hi) = (i.saturating_sub(1), (i + 1).min(w - 1));
                    v[lo..=hi].iter().sum::<f64>() / (hi - lo + 1) as f64
                })
                .collect()
        };
        let l: Vec<f64> = step.iter().map(|&v| f64::from(v)).collect();
        let mean = boxed(&l);
        let square = boxed(&l.iter().map(|v| v * v).collect::<Vec<_>>());
        let a: Vec<f64> = mean
            .iter()
            .zip(&square)
            .map(|(m, sq)| {
                let var = (sq - m * m).max(0.0);
                var / (var + 0.01)
            })
            .collect();
        let b: Vec<f64> = mean.iter().zip(&a).map(|(m, a)| m * (1.0 - a)).collect();
        let (a, b) = (boxed(&a), boxed(&b));
        let mut got = step.clone();
        local_contrast(&mut got, 1, &window, &lc, REC2020, None, 1).unwrap();
        for (i, g) in got.iter().enumerate() {
            let base = a[i] * l[i] + b[i];
            let weight = 1.0 - 0.5 * (1.0 - 4.0 * l[i] * (1.0 - l[i]));
            let want = l[i] + weight * (l[i] - base);
            assert!(
                (f64::from(*g) - want).abs() < 1e-5,
                "clarity {i}: {g} vs {want}"
            );
        }

        // A negative Dehaze: `v t' + A (1 − t')`, `t' = 1 − 0.5 |amount|`.
        let d = Dehaze {
            amount: -0.6,
            radius: 0.05,
            smoothing: None,
        };
        let light = [0.8f32, 0.7, 0.9];
        let mut got = vec![0.1f32, 0.4, 1.3];
        dehaze_held(
            &mut got,
            3,
            &Window::full(1, 1),
            &d,
            REC2020,
            Some(light),
            1,
        )
        .unwrap();
        for ((g, v), a) in got.iter().zip([0.1f64, 0.4, 1.3]).zip(light) {
            let want = v * 0.7 + f64::from(a) * 0.3;
            assert!((f64::from(*g) - want).abs() < 1e-6, "veil: {g} vs {want}");
        }

        // A positive Dehaze where blue, the darkest channel, is 0.2 all
        // over: `t = 1 − 0.95 × 0.2 / Y_A` everywhere, and each channel is
        // recovered about its box mean over 4 px (the patch's 1 px × 4).
        let d = Dehaze {
            amount: 0.8,
            radius: 0.05,
            smoothing: None,
        };
        let input: Vec<f32> = (0..w)
            .flat_map(|x| [if x.is_multiple_of(3) { 0.6 } else { 0.4 }, 0.5, 0.2])
            .collect();
        let mut got = input.clone();
        dehaze_held(&mut got, 3, &window, &d, REC2020, Some([0.8; 3]), 1).unwrap();
        let y_a: f64 = REC2020
            .iter()
            .map(|&k| f64::from(k) * f64::from(0.8f32))
            .sum();
        let t = 1.0 - 0.95 * f64::from(0.2f32) / y_a;
        for x in 0..w {
            for c in 0..3 {
                let v = |i: usize| f64::from(input[i * 3 + c]);
                let (lo, hi) = (x.saturating_sub(4), (x + 4).min(w - 1));
                let mean = (lo..=hi).map(v).sum::<f64>() / (hi - lo + 1) as f64;
                let want = v(x) + 0.8 * ((v(x) - mean) / t + mean - v(x));
                let g = f64::from(got[x * 3 + c]);
                assert!((g - want).abs() < 1e-5, "dehaze {x} {c}: {g} vs {want}");
            }
        }
    }

    /// The colour guided filter with cells of one pixel (`r < 8`) against
    /// the 3×3 solve of He, Sun and Tang (eq. 14) worked in `f64` per pixel.
    #[test]
    fn the_colour_guided_filter_at_full_resolution_is_the_3x3_solve() {
        let (w, h, r, eps) = (12usize, 9usize, 3usize, 0.01f32);
        assert_eq!(fast_guided_geometry(r), (1, r));
        let guide = random_plane(w * 3, h, 5);
        let p = random_plane(w, h, 6);
        let boxed = |v: &[f64]| -> Vec<f64> {
            (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let (mut sum, mut n) = (0.0, 0.0);
                    for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                        for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                            sum += v[yy * w + xx];
                            n += 1.0;
                        }
                    }
                    sum / n
                })
                .collect()
        };
        let channel: Vec<Vec<f64>> = (0..3)
            .map(|c| (0..w * h).map(|i| f64::from(guide[i * 3 + c])).collect())
            .collect();
        let target: Vec<f64> = p.iter().map(|&v| f64::from(v)).collect();
        let times = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).collect::<Vec<_>>();
        let mean: Vec<Vec<f64>> = channel.iter().map(|c| boxed(c)).collect();
        let mean_p = boxed(&target);
        let second: Vec<Vec<Vec<f64>>> = channel
            .iter()
            .map(|a| channel.iter().map(|b| boxed(&times(a, b))).collect())
            .collect();
        let cross: Vec<Vec<f64>> = channel.iter().map(|c| boxed(&times(c, &target))).collect();
        let mut coef = vec![vec![0f64; w * h]; 4];
        for i in 0..w * h {
            // Gauss–Jordan on the augmented 3×4 system (Σ + εU | cov).
            let mut m = [[0f64; 4]; 3];
            for (a, row) in m.iter_mut().enumerate() {
                for (b, v) in row.iter_mut().take(3).enumerate() {
                    *v = second[a][b][i] - mean[a][i] * mean[b][i];
                }
                row[a] += f64::from(eps);
                row[3] = cross[a][i] - mean[a][i] * mean_p[i];
            }
            for col in 0..3 {
                let pivot = m[col];
                for (k, row) in m.iter_mut().enumerate() {
                    if k != col {
                        let f = row[col] / pivot[col];
                        for (v, q) in row.iter_mut().zip(pivot) {
                            *v -= f * q;
                        }
                    }
                }
            }
            let (slopes, offset) = coef.split_at_mut(3);
            offset[0][i] = mean_p[i];
            for (a, slope) in slopes.iter_mut().enumerate() {
                slope[i] = m[a][3] / m[a][a];
                offset[0][i] -= slope[i] * mean[a][i];
            }
        }
        let coef: Vec<Vec<f64>> = coef.iter().map(|c| boxed(c)).collect();
        let mut got = p.clone();
        fast_guided_colour(&guide, &mut got, w, h, (0, 0), r, eps, 2);
        for (i, g) in got.iter().enumerate() {
            let want = (0..3).map(|c| coef[c][i] * channel[c][i]).sum::<f64>() + coef[3][i];
            assert!((f64::from(*g) - want).abs() < 1e-4, "{i}: {g} vs {want}");
        }
    }

    /// The guided filter scales with its input, `q(kI, k²ε) = k q(I, ε)`:
    /// held on an edge whose squares are far past 16384 (a `LinearWorking`
    /// stage after an exposure push).
    #[test]
    fn the_guided_filter_holds_its_scale_on_values_past_128() {
        let (w, h, k) = (48usize, 16usize, 64.0f32);
        let small: Vec<f32> = (0..w * h)
            .map(|i| if i % w < w / 2 { 0.75 } else { 7.8125 })
            .collect();
        let large: Vec<f32> = small.iter().map(|v| v * k).collect();
        let q = guided_self(&small, w, h, 4, 0.01, 1);
        let qk = guided_self(&large, w, h, 4, 0.01 * k * k, 1);
        for (a, b) in q.iter().zip(&qk) {
            assert!((a * k - b).abs() <= 1e-3 * b.abs(), "{} against {b}", a * k);
        }
    }

    /// A region of a motion blur is the full render cut, far from the origin
    /// too: the taps' fractions do not round by where the buffer starts.
    #[test]
    fn a_motion_blur_far_from_the_origin_is_the_full_render_cut() {
        let (w, h, x0) = (65536usize, 128usize, 57344usize);
        let m = MotionBlur {
            distance: 6.3,
            angle_degrees: 35.0,
        };
        let src = random_plane(w, h, 3);
        let mut full = src.clone();
        let window = Window::full(w as u32, h as u32);
        motion_blur(&mut full, 1, &window, &m, 4).unwrap();
        let mut part: Vec<f32> = src.chunks_exact(w).flat_map(|r| r[x0..].to_vec()).collect();
        let cut = Window {
            x: x0 as u32,
            width: (w - x0) as u32,
            ..window
        };
        motion_blur(&mut part, 1, &cut, &m, 4).unwrap();
        let margin = motion_reach(m.distance);
        for (f, p) in full.chunks_exact(w).zip(part.chunks_exact(w - x0)) {
            assert!(f[x0 + margin..] == p[margin..]);
        }
    }

    /// The point of the exact sums: a box mean over a window of a plane is the
    /// plane's own box mean wherever the window holds the whole box — bit for
    /// bit, whatever the thread count.
    #[test]
    fn a_windows_box_mean_is_the_planes_wherever_it_holds_the_box() {
        let (w, h, r) = (300usize, 200usize, 7usize);
        let mut rng = Lcg(23);
        // A highlight band left of the window and above it, then dim detail:
        // an `f64` running sum that passed through the band carries its
        // rounding into the dim means, one that started inside the window
        // does not, so the two disagree in the last bit here and there.
        let plane: Vec<f32> = (0..w * h)
            .map(|i| {
                let v = rng.next() - 0.25;
                if i % w < 30 || i / w < 15 {
                    10_000.0 + v
                } else {
                    0.01 * v
                }
            })
            .collect();
        let (x0, y0, ww, hh) = (37usize, 21usize, 150usize, 110usize);
        let mismatches = |threads: usize| {
            let mut full = plane.clone();
            box_mean(&mut full, &mut vec![0f32; w * h], w, h, r, 1);
            let mut part = cut(&plane, w, 1, (x0, y0, ww, hh));
            box_mean(&mut part, &mut vec![0f32; ww * hh], ww, hh, r, threads);
            let mut differ = 0;
            for y in r..hh - r {
                for x in r..ww - r {
                    differ += (part[y * ww + x].to_bits() != full[(y0 + y) * w + x0 + x].to_bits())
                        as usize;
                }
            }
            differ
        };
        for threads in [1, 5] {
            assert_eq!(mismatches(threads), 0, "{threads} threads");
        }
        // The f64 running sum it replaced does not hold this.
        assert!(with_f64_box(|| mismatches(1)) > 0);
    }

    /// And so local contrast over a window of the frame, given a margin of
    /// its reach, is the frame's local contrast there.
    #[test]
    fn local_contrast_over_a_window_with_its_reach_as_margin_is_the_frame_cut() {
        let (fw, fh) = (320usize, 240usize);
        let src = picture(fw, fh, 9);
        let lc = LocalContrast {
            amount: 0.8,
            radius: 0.03,
            midtones: 0.3,
        };
        let reach = local_contrast_reach(&lc, fh as u32);
        assert_eq!(reach, 14, "two boxes of round(0.03 × 240) = 7 px");
        let mut full = src.clone();
        local_contrast(
            &mut full,
            3,
            &Window::full(fw as u32, fh as u32),
            &lc,
            REC2020,
            None,
            4,
        )
        .unwrap();
        let (x0, y0, w, h) = (60usize, 50usize, 160usize, 120usize);
        let mut part = cut(&src, fw, 3, (x0, y0, w, h));
        let window = Window {
            frame_width: fw as u32,
            frame_height: fh as u32,
            x: x0 as u32,
            y: y0 as u32,
            width: w as u32,
            height: h as u32,
        };
        local_contrast(&mut part, 3, &window, &lc, REC2020, None, 3).unwrap();
        let inner = (reach, reach, w - 2 * reach, h - 2 * reach);
        assert_eq!(
            bits(&cut(&part, w, 3, inner)),
            bits(&cut(
                &full,
                fw,
                3,
                (x0 + reach, y0 + reach, inner.2, inner.3)
            ))
        );
    }

    #[test]
    fn the_fast_guided_filter_at_one_cell_a_pixel_is_the_plain_guided_filter() {
        let (w, h) = (160usize, 120usize);
        let guide = random_plane(w, h, 3);
        let p: Vec<f32> = guide.iter().map(|v| (v * 5.0).sin().abs()).collect();
        for r in [1usize, 4, 7] {
            assert_eq!(fast_guided_geometry(r).0, 1, "r {r} is not subsampled");
            let mut fast = p.clone();
            fast_guided(&guide, &mut fast, w, h, (0, 0), r, 1e-3, 3);
            let plain = reference::guided(&guide, p.clone(), w, h, r, 1e-3, 3);
            assert_eq!(bits(&fast), bits(&plain), "r {r}");
        }
    }

    #[test]
    fn the_fast_guided_filter_over_a_window_is_the_frames_beyond_its_reach() {
        let (fw, fh) = (300usize, 200usize);
        let pic = picture(fw, fh, 17);
        let guide = luminance(&pic, 3, REC2020, fw, 1);
        let p: Vec<f32> = (0..fw * fh)
            .map(|i| if (i % fw) * 2 < fw { 1.0 } else { 0.0 })
            .collect();
        let r = 24;
        assert_eq!(fast_guided_geometry(r), (6, 4));
        let reach = fast_guided_reach(r);
        assert_eq!(reach, 6 * 11);
        let mut full = p.clone();
        fast_guided(&guide, &mut full, fw, fh, (0, 0), r, 1e-3, 1);
        // One window whose corner is not on a cell boundary, one that is.
        for (x0, y0, w, h) in [(37usize, 13usize, 250usize, 180usize), (0, 0, 220, 170)] {
            for threads in [1, 5] {
                let g = cut(&guide, fw, 1, (x0, y0, w, h));
                let mut part = cut(&p, fw, 1, (x0, y0, w, h));
                fast_guided(&g, &mut part, w, h, (x0, y0), r, 1e-3, threads);
                // The frame's own edges are no window edge: no margin there.
                let lo = |o: usize| if o == 0 { 0 } else { reach };
                let (ax, ay) = (lo(x0), lo(y0));
                let bx = if x0 + w == fw { w } else { w - reach };
                let by = if y0 + h == fh { h } else { h - reach };
                for y in ay..by {
                    for x in ax..bx {
                        assert_eq!(
                            part[y * w + x].to_bits(),
                            full[(y0 + y) * fw + x0 + x].to_bits(),
                            "({x}, {y}) of the window at ({x0}, {y0}), {threads} threads"
                        );
                    }
                }
            }
        }
    }

    /// The fast walks against the plain form, every tap mirrored and one
    /// pixel at a time. The sizes have an interior, none, and several runs.
    #[test]
    fn the_blur_and_the_edge_mask_are_the_mirrored_tap_sums() {
        let kernel = gaussian_kernel_f64(2.0);
        let k = (kernel.len() / 2) as isize;
        for (w, h) in [
            (40usize, 30usize),
            (13, 9),
            (5, 3),
            (1, 7),
            (7, 1),
            (200, 180),
        ] {
            let src = random_plane(w, h, 11);
            let at = |p: &[f32], x: isize, y: isize| p[reflect(y, h) * w + reflect(x, w)];
            let xy = |i: usize| ((i % w) as isize, (i / w) as isize);
            let pass = |p: &[f32], (dx, dy): (isize, isize)| -> Vec<f32> {
                (0..w * h)
                    .map(|i| {
                        let (x, y) = xy(i);
                        let mut acc = 0.0f64;
                        for (j, &kv) in kernel.iter().enumerate() {
                            let t = j as isize - k;
                            acc += kv * at(p, x + t * dx, y + t * dy) as f64;
                        }
                        acc as f32
                    })
                    .collect()
            };
            let want = pass(&pass(&src, (1, 0)), (0, 1));
            // Three channels, each the plane's own blur.
            let three: Vec<f32> = src.iter().flat_map(|&v| [v; 3]).collect();
            for threads in [1, 3, 8] {
                let got = convolve(&src, 1, w, h, &kernel, threads);
                assert_eq!(bits(&got), bits(&want), "blur {w}x{h} threads {threads}");
                let got = blurred(&three, 3, w, h, 2.0, threads);
                let each: Vec<f32> = want.iter().flat_map(|&v| [v; 3]).collect();
                assert_eq!(bits(&got), bits(&each), "blurred {w}x{h} threads {threads}");
            }

            let want: Vec<f32> = (0..w * h)
                .map(|i| {
                    let (x, y) = xy(i);
                    let gx = 0.5 * (at(&src, x + 1, y) - at(&src, x - 1, y));
                    let gy = 0.5 * (at(&src, x, y + 1) - at(&src, x, y - 1));
                    smoothstep(0.05, 0.4, (gx * gx + gy * gy).sqrt())
                })
                .collect();
            let mut got = vec![0f32; w * h];
            edge_mask(&src, &mut got, w, h, 0.05, 0.4, 3);
            assert_eq!(bits(&got), bits(&want), "edge mask {w}x{h}");
        }
    }

    /// [`guided_self`] as it was, a plane at a time through [`box_mean`].
    fn guided_self_planes(i: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
        let mut scratch = vec![0f32; w * h];
        let mut boxed = |mut p: Vec<f32>| {
            box_mean(&mut p, &mut scratch, w, h, r, 1);
            p
        };
        let mean = boxed(i.to_vec());
        let sq = boxed(i.iter().map(|&v| v * v).collect());
        let a: Vec<f32> = mean
            .iter()
            .zip(&sq)
            .map(|(&m, &s)| {
                let var = (s - m * m).max(0.0);
                var / (var + eps)
            })
            .collect();
        let b = mean.iter().zip(&a).map(|(&m, &a)| m - a * m).collect();
        let (a, mut q) = (boxed(a), boxed(b));
        for ((o, &a), &i) in q.iter_mut().zip(&a).zip(i) {
            *o += a * i;
        }
        q
    }

    /// Planes whose rows, columns or windows are degenerate, and two tall and
    /// wide enough to be cut into runs, with both infinities in them; each
    /// with radii inside and past it.
    #[test]
    fn the_walks_are_their_plane_at_a_time_forms() {
        for (w, h) in [
            (1usize, 1usize),
            (1, 40),
            (40, 1),
            (7, 5),
            (1, 40_000),
            (211, 397),
        ] {
            let mut src = random_plane(w, h, 31);
            src[0] = f32::INFINITY;
            src[w * h / 2] = f32::NEG_INFINITY;
            for r in [1usize, 4, 60, 500] {
                let guided = guided_self_planes(&src, w, h, r, 0.01);
                let mut means = src.clone();
                let mut scratch = vec![0f32; w * h];
                for _ in 0..3 {
                    box_mean(&mut means, &mut scratch, w, h, r, 1);
                }
                for threads in [1, 3, 8] {
                    let at = format!("{w}x{h} r {r} threads {threads}");
                    let got = guided_self(&src, w, h, r, 0.01, threads);
                    assert_eq!(bits(&got), bits(&guided), "guided {at}");
                    let mut got = vec![0f32; w * h];
                    box_means(&src, &mut got, w, h, r, 3, threads);
                    assert_eq!(bits(&got), bits(&means), "three means {at}");
                }
            }
        }
    }

    #[test]
    fn the_guided_coefficients_are_the_same_on_any_thread_count() {
        let (w, h) = (200usize, 180usize);
        let (guide, p) = (random_plane(w, h, 5), random_plane(w, h, 6));
        let one = centred_coefficients(&guide, &p, w, h, 3, 1e-3, 1);
        let many = centred_coefficients(&guide, &p, w, h, 3, 1e-3, 3);
        assert_eq!((bits(&one.0), bits(&one.1)), (bits(&many.0), bits(&many.1)));
    }

    #[test]
    fn the_maximum_filter_is_the_brute_force_maximum() {
        let (w, h) = (37usize, 23usize);
        let plane = random_plane(w, h, 29);
        for r in [1usize, 3, 9] {
            let mut got = plane.clone();
            max_filter(&mut got, w, h, r, 3);
            for y in 0..h {
                for x in 0..w {
                    let mut m = f32::NEG_INFINITY;
                    for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                        for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                            m = m.max(plane[yy * w + xx]);
                        }
                    }
                    assert_eq!(got[y * w + x], m, "({x}, {y}) r {r}");
                }
            }
        }
    }

    #[test]
    fn the_box_mean_is_the_clipped_window_mean() {
        let (w, h) = (23, 17);
        let src = random_plane(w, h, 1);
        for r in [1, 3, 9, 40] {
            let mut got = src.clone();
            let mut scratch = vec![0f32; w * h];
            box_mean(&mut got, &mut scratch, w, h, r, 3);
            for y in 0..h {
                for x in 0..w {
                    let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
                    let (x0, x1) = (x.saturating_sub(r), (x + r).min(w - 1));
                    let mut s = 0f64;
                    for yy in y0..=y1 {
                        for xx in x0..=x1 {
                            s += src[yy * w + xx] as f64;
                        }
                    }
                    let want = s / ((y1 - y0 + 1) * (x1 - x0 + 1)) as f64;
                    assert!(
                        (got[y * w + x] as f64 - want).abs() < 1e-6,
                        "r {r} at {x},{y}: {} vs {want}",
                        got[y * w + x]
                    );
                }
            }
        }
    }

    #[test]
    fn a_constant_stays_that_constant_through_every_filter_up_to_the_edge() {
        let (w, h) = (31, 12);
        let mut plane = vec![0.37f32; w * h];
        let mut scratch = vec![0f32; w * h];
        box_mean(&mut plane, &mut scratch, w, h, 5, 2);
        assert!(plane.iter().all(|&v| (v - 0.37).abs() < 1e-7));
        let mut plane = vec![0.37f32; w * h];
        min_filter(&mut plane, w, h, 4, 2);
        assert!(plane.iter().all(|&v| v == 0.37));
        let src = vec![0.37f32; w * h];
        let (mut tmp, mut dst) = (vec![0f32; w * h], vec![0f32; w * h]);
        gaussian(&src, &mut tmp, &mut dst, w, h, &gaussian_kernel(2.0), 2);
        assert!(dst.iter().all(|&v| (v - 0.37).abs() < 1e-6));
        let base = guided_self(&src, w, h, 3, 0.01, 2);
        assert!(base.iter().all(|&v| (v - 0.37).abs() < 1e-6));
    }

    #[test]
    fn the_minimum_filter_is_the_brute_force_minimum_exactly() {
        for (w, h) in [(19, 13), (1, 7), (8, 1), (40, 33)] {
            let src = random_plane(w, h, 9);
            for r in [1, 2, 5, 25] {
                let mut got = src.clone();
                min_filter(&mut got, w, h, r, 4);
                for y in 0..h {
                    for x in 0..w {
                        let mut m = f32::INFINITY;
                        for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                            for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                                m = m.min(src[yy * w + xx]);
                            }
                        }
                        assert_eq!(got[y * w + x], m, "{w}x{h} r {r} at {x},{y}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_transpose_there_and_back_is_the_identity() {
        let (w, h) = (70, 45);
        let src = random_plane(w, h, 4);
        let mut t = vec![0f32; w * h];
        let mut back = vec![0f32; w * h];
        transpose(&src, &mut t, w, h, 5);
        assert_eq!(t[3 * h + 7], src[7 * w + 3]);
        transpose(&t, &mut back, h, w, 5);
        assert_eq!(bits(&back), bits(&src));
    }

    #[test]
    fn the_gaussian_kernel_sums_to_one_and_has_the_stated_reach() {
        for sigma in [0.5f32, 1.0, 2.2, 3.0] {
            let k = gaussian_kernel(sigma);
            assert_eq!(k.len(), 2 * (3.0 * sigma).ceil() as usize + 1);
            let s: f32 = k.iter().sum();
            assert!((s - 1.0).abs() < 1e-6);
            assert!(k.windows(2).take(k.len() / 2).all(|p| p[0] < p[1]));
        }
    }

    #[test]
    fn the_guided_filter_keeps_a_strong_edge_and_smooths_weak_texture() {
        let (w, h) = (64, 32);
        let mut rng = Lcg(3);
        let src: Vec<f32> = (0..w * h)
            .map(|i| if i % w < w / 2 { 0.2 } else { 0.8 } + 0.01 * (rng.next() - 0.5))
            .collect();
        let base = guided_self(&src, w, h, 4, 0.01, 1);
        let row = 16 * w;
        // The step survives: either side of it is still well apart.
        assert!(base[row + w / 2 - 1] < 0.4 && base[row + w / 2] > 0.6);
        // The texture is gone far from the edge.
        let var = |v: &[f32]| {
            let m = v.iter().sum::<f32>() / v.len() as f32;
            v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / v.len() as f32
        };
        let before = var(&src[row..row + 20]);
        let after = var(&base[row..row + 20]);
        assert!(after < before * 0.2, "{after} vs {before}");
    }

    /// The in-place minimum is the transposing one's, bit for bit.
    #[test]
    fn the_minimum_in_place_is_the_transposing_minimum() {
        for &(w, h, r) in &[
            (37usize, 23usize, 2usize),
            (5, 90, 7),
            (90, 5, 40),
            (1, 1, 3),
            (16, 33, 0),
        ] {
            let src = random_plane(w, h, (w + h + r) as u64);
            let mut want = src.clone();
            reference::min_filter_transposed(&mut want, w, h, r, 1);
            for threads in [1, 4] {
                let mut got = src.clone();
                min_filter(&mut got, w, h, r, threads);
                assert_eq!(bits(&got), bits(&want), "{w}×{h} r {r} threads {threads}");
            }
        }
    }

    #[test]
    fn sharpening_and_local_contrast_move_luminance_only() {
        let (w, h) = (96, 64);
        let src = picture(w, h, 8);
        let window = Window::full(w as u32, h as u32);
        let l = |px: &[f32]| REC2020[0] * px[0] + REC2020[1] * px[1] + REC2020[2] * px[2];
        let check = |out: &[f32]| {
            let mut moved = false;
            for (p, q) in out.as_chunks::<3>().0.iter().zip(src.as_chunks::<3>().0) {
                let (lp, lq) = (l(p), l(q));
                moved |= (lp - lq).abs() > 1e-4;
                for c in 0..3 {
                    assert!(((p[c] - lp) - (q[c] - lq)).abs() < 2e-6, "chroma moved");
                }
            }
            assert!(moved, "nothing moved");
        };
        let mut a = src.clone();
        sharpen(
            &mut a,
            3,
            &window,
            &Sharpen {
                amount: 2.0,
                radius: 1.0,
                detail: 1.0,
                masking: 0.0,
            },
            REC2020,
            1,
        )
        .unwrap();
        check(&a);
        let mut b = src.clone();
        local_contrast(
            &mut b,
            3,
            &window,
            &LocalContrast {
                amount: 1.0,
                radius: 0.05,
                midtones: 0.0,
            },
            REC2020,
            None,
            1,
        )
        .unwrap();
        check(&b);
    }

    #[test]
    fn detail_zero_holds_the_overshoot_of_a_hard_edge_and_detail_one_does_not() {
        let (w, h) = (64, 8);
        let src: Vec<f32> = (0..w * h)
            .map(|i| if i % w < w / 2 { 0.2 } else { 0.8 })
            .collect();
        let window = Window::full(w as u32, h as u32);
        let over = |detail: f32| {
            let mut out = src.clone();
            sharpen(
                &mut out,
                1,
                &window,
                &Sharpen {
                    amount: 1.0,
                    radius: 1.5,
                    detail,
                    masking: 0.0,
                },
                [1.0, 0.0, 0.0],
                1,
            )
            .unwrap();
            out.iter().cloned().fold(f32::MIN, f32::max) - 0.8
        };
        let (held, free) = (over(0.0), over(1.0));
        assert!(
            held > 0.0 && held <= 0.02 + 1e-6,
            "detail 0 overshoot {held}"
        );
        assert!(free > 5.0 * held, "detail 1 overshoot {free} vs {held}");
    }

    #[test]
    fn masking_spares_flat_noise_and_still_sharpens_an_edge() {
        let (w, h) = (80, 40);
        let mut rng = Lcg(21);
        let src: Vec<f32> = (0..w * h)
            .map(|i| if i % w < w / 2 { 0.3 } else { 0.7 } + 0.004 * (rng.next() - 0.5))
            .collect();
        let window = Window::full(w as u32, h as u32);
        let run = |masking: f32| {
            let mut out = src.clone();
            sharpen(
                &mut out,
                1,
                &window,
                &Sharpen {
                    amount: 2.0,
                    radius: 1.0,
                    detail: 1.0,
                    masking,
                },
                [1.0, 0.0, 0.0],
                1,
            )
            .unwrap();
            out
        };
        let (open, masked) = (run(0.0), run(1.0));
        let flat = |v: &[f32]| {
            (0..h)
                .map(|y| (v[y * w + 10] - src[y * w + 10]).abs())
                .sum::<f32>()
        };
        assert!(flat(&open) > 0.0);
        assert_eq!(flat(&masked), 0.0, "masking 1 must leave flat noise alone");
        let edge = (h / 2) * w + w / 2;
        assert!(
            masked[edge] > src[edge] + 0.01,
            "the edge is still sharpened"
        );
    }

    /// A haze-free scene by the prior's own terms (every pixel has a dark
    /// channel), veiled by a transmission falling from 0.9 at the bottom to
    /// 0.05 at the top, so the haziest pixels are nearly the light itself.
    fn hazy_scene(w: usize, h: usize, a: [f32; 3]) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Lcg(17);
        let mut clean = Vec::with_capacity(w * h * 3);
        let mut hazy = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            let t = 0.05 + 0.85 * y as f32 / (h - 1) as f32;
            for x in 0..w {
                let tex = 0.05 * rng.next();
                let px = if (x / 8 + y / 8).is_multiple_of(2) {
                    [0.7 + tex, 0.45 + tex, 0.04]
                } else {
                    [0.08, 0.35 + tex, 0.6 + tex]
                };
                for c in 0..3 {
                    clean.push(px[c]);
                    hazy.push(px[c] * t + a[c] * (1.0 - t));
                }
            }
        }
        (clean, hazy)
    }

    /// Set from v2's first run (Pass 94d, 2026-10-07: the detail moved 83%
    /// of the way, the mean luma 0.6776 → 0.6821), each with a 20% margin
    /// toward failing.
    const DEHAZE_TOWARD: f64 = 0.66;
    const DEHAZE_LEVEL: f64 = 0.0054;

    /// [`dehaze_held`] with no light held: its line.
    fn dehaze(
        buf: &mut [f32],
        ch: usize,
        window: &Window,
        d: &Dehaze,
        luma: [f32; 3],
        threads: usize,
    ) -> Result<String, PixlError> {
        dehaze_held(buf, ch, window, d, luma, None, threads).map(|(line, _)| line)
    }

    /// E24 (0.21.0): Dehaze without its frame-sized planes (the dark
    /// channel reused as the transmission, the guide read from the pixels,
    /// the minimum in place, the box means banded) writes the bits the
    /// planes did — over frames shorter and taller than its ring, regions at
    /// odd offsets, values outside `0..=1`, any thread count, and a held
    /// light.
    #[test]
    fn dehaze_without_its_planes_writes_the_same_bits() {
        for &(w, h, radius) in &[
            (97usize, 61usize, 0.02f32),
            (64, 300, 0.01),
            (300, 64, 0.05),
            (211, 157, 0.2),
            (40, 33, 1.0),
            (1, 50, 0.1),
            (50, 1, 0.1),
        ] {
            let mut src = picture(w, h, (w * h) as u64);
            // Some samples outside the display range, as a linear stage has.
            for (i, v) in src.iter_mut().enumerate() {
                if i.is_multiple_of(37) {
                    *v = -*v * 0.3;
                } else if i.is_multiple_of(53) {
                    *v *= 3.0;
                }
            }
            let window = Window {
                x: 13,
                y: 7,
                width: w as u32,
                height: h as u32,
                frame_width: w as u32 + 40,
                frame_height: h as u32 + 30,
            };
            for amount in [0.8f32, -0.5] {
                let d = Dehaze {
                    amount,
                    radius,
                    smoothing: None,
                };
                for threads in [1usize, 3, 8] {
                    let mut got = src.clone();
                    dehaze(&mut got, 3, &window, &d, REC2020, threads).unwrap();
                    let mut want = src.clone();
                    reference::dehaze_planes(&mut want, &window, &d, REC2020, None, threads);
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{w}×{h} radius {radius} amount {amount} threads {threads}"
                    );
                    let light = Some([0.6, 0.65, 0.7]);
                    let mut got = src.clone();
                    dehaze_held(&mut got, 3, &window, &d, REC2020, light, threads).unwrap();
                    let mut want = src.clone();
                    reference::dehaze_planes(&mut want, &window, &d, REC2020, light, threads);
                    assert_eq!(bits(&got), bits(&want), "held, {w}×{h} radius {radius}");
                }
            }
        }
    }

    /// Dehaze v2 on a synthetic veil (Pass 94d). This test's bar was
    /// "the error against the clean scene halves": the inversion of the
    /// haze model, v1's. It was retired for recovery about
    /// the local mean (C) on 2026-10-07: v2 restores local contrast and
    /// keeps each region's level, and a uniform veil over the whole frame
    /// is not subtracted (v2: error 0.2815 against the hazy 0.2818). It now
    /// states v2:
    /// - (a) the detail at the recovery's scale (`L − box(L)`, radius 4r)
    ///   rises toward the clean scene's;
    /// - (b) the mean luma stays;
    /// - (c) adding haze is byte for byte the veil it always was,
    ///   `v·t' + A·(1 − t')`, `A` measured as `dehaze` measures it.
    ///
    /// Bounds (a) and (b) **set from v2's first run**.
    #[test]
    fn dehaze_on_a_synthetic_veil_raises_its_contrast_and_keeps_its_level() {
        let (w, h) = (160, 120);
        let (clean, hazy) = hazy_scene(w, h, [0.9, 0.92, 0.95]);
        let window = Window::full(w as u32, h as u32);
        let mut out = hazy.clone();
        let line = dehaze(
            &mut out,
            3,
            &window,
            &Dehaze {
                amount: 1.0,
                radius: 0.03,
                smoothing: None,
            },
            REC2020,
            3,
        )
        .unwrap();
        assert!(line.contains("atmospheric light"), "{line}");
        let luma = |x: &[f32]| -> Vec<f32> {
            x.as_chunks::<3>()
                .0
                .iter()
                .map(|p| REC2020[0] * p[0] + REC2020[1] * p[1] + REC2020[2] * p[2])
                .collect()
        };
        // The recovery's own scale: 4 × the 4 px patch.
        let detail = |x: &[f32]| {
            let l = luma(x);
            let mut base = l.clone();
            let mut scratch = vec![0f32; l.len()];
            box_mean(&mut base, &mut scratch, w, h, 16, 1);
            let d: Vec<f64> = l
                .iter()
                .zip(&base)
                .map(|(&a, &b)| f64::from(a - b))
                .collect();
            let m = d.iter().sum::<f64>() / d.len() as f64;
            (d.iter().map(|v| (v - m).powi(2)).sum::<f64>() / d.len() as f64).sqrt()
        };
        let mean = |x: &[f32]| luma(x).iter().map(|&v| f64::from(v)).sum::<f64>() / (w * h) as f64;
        let (d_clean, d_hazy, d_out) = (detail(&clean), detail(&hazy), detail(&out));
        let (m_hazy, m_out) = (mean(&hazy), mean(&out));
        let toward = (d_out - d_hazy) / (d_clean - d_hazy);
        println!(
            "MEASURED synthetic veil: detail {d_clean:.4} clean, {d_hazy:.4} hazy, {d_out:.4} dehazed ({:.0}% of the way); mean luma {m_hazy:.4} → {m_out:.4}",
            100.0 * toward
        );
        assert!(
            toward >= DEHAZE_TOWARD,
            "detail moved {toward:.3} of the way: {line}"
        );
        assert!(
            (m_out - m_hazy).abs() <= DEHAZE_LEVEL,
            "mean luma {m_hazy:.4} → {m_out:.4}: {line}"
        );

        // Adding haze: bit for bit the veil, A measured as dehaze measures it.
        let mut veiled = clean.clone();
        dehaze(
            &mut veiled,
            3,
            &window,
            &Dehaze {
                amount: -1.0,
                radius: 0.03,
                smoothing: None,
            },
            REC2020,
            3,
        )
        .unwrap();
        let mut dark: Vec<f32> = clean
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p[0].min(p[1]).min(p[2]))
            .collect();
        min_filter(&mut dark, w, h, frame_radius(0.03, &window), 3);
        let (a, _) = atmospheric_light(&clean, &dark, w, h, 3);
        let t = 1.0 - DEHAZE_VEIL;
        let veil = [a[0] * (1.0 - t), a[1] * (1.0 - t), a[2] * (1.0 - t)];
        let expected: Vec<f32> = clean
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[0] * t + veil[0], p[1] * t + veil[1], p[2] * t + veil[2]])
            .collect();
        assert_eq!(
            veiled.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    /// v2 holds each sample in its own range, `[min(0, I), max(1, I)]`: on
    /// an HDR input (values up to 4.0, a few slightly negative, as a wide
    /// gamut's) nothing comes out non-finite or past `max(1, I)`, and
    /// nothing above white is clamped down to 1 (Pass 98's sanity checks
    /// look for this).
    #[test]
    fn dehaze_v2_holds_an_hdr_input_in_its_own_range() {
        let (w, h) = (160, 120);
        let (_, hazy) = hazy_scene(w, h, [0.9, 0.92, 0.95]);
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let src: Vec<f32> = hazy
            .iter()
            .map(|&v| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                match state % 16 {
                    0 => v * 4.0,
                    1 => 1.0 + 3.0 * v,
                    2 => -0.02 * v,
                    _ => v,
                }
            })
            .collect();
        let window = Window::full(w as u32, h as u32);
        for amount in [0.3f32, 1.0] {
            let mut out = src.clone();
            let line = dehaze(
                &mut out,
                3,
                &window,
                &Dehaze {
                    amount,
                    radius: 0.03,
                    smoothing: None,
                },
                REC2020,
                3,
            )
            .unwrap();
            assert!(line.starts_with("dehaze v2:"), "{line}");
            let mut above_white_kept = 0usize;
            for (k, (&o, &i)) in out.iter().zip(&src).enumerate() {
                assert!(o.is_finite(), "amount {amount}: sample {k} is {o}");
                assert!(
                    o <= i.max(1.0) && o >= i.min(0.0),
                    "amount {amount}: sample {k}: {i} → {o}, outside [{}, {}]",
                    i.min(0.0),
                    i.max(1.0)
                );
                above_white_kept += usize::from(o > 1.0);
            }
            assert!(
                above_white_kept > 0,
                "amount {amount}: every highlight held to 1"
            );
        }
    }

    #[test]
    fn a_sub_window_resolves_radii_against_the_frame() {
        let full = Window::full(4000, 3000);
        let sub = full.sub(MaskBounds {
            x: 100,
            y: 200,
            width: 300,
            height: 200,
        });
        assert_eq!(frame_radius(0.01, &sub), 30);
        assert_eq!(frame_radius(0.0001, &sub), 1);
    }

    #[test]
    fn the_order_key_orders_like_the_floats() {
        let vals = [-3.0f32, -0.5, -1e-40, 0.0, 1e-40, 1e-8, 0.5, 1.0, 7.0];
        for pair in vals.windows(2) {
            assert!(order_key(pair[0]) < order_key(pair[1]), "{pair:?}");
        }
        assert_eq!(order_key(-0.0), order_key(0.0));
    }

    #[test]
    fn the_atmospheric_light_takes_ties_by_index_and_is_the_mean_colour() {
        // Four pixels share the top dark value; with 0.1% of 2000 = 2 taken,
        // the two lowest indices win.
        let (w, h) = (50, 40);
        let mut buf = vec![0.1f32; w * h * 3];
        let mut dark = vec![0.1f32; w * h];
        for (k, &p) in [700usize, 30, 1999, 400].iter().enumerate() {
            dark[p] = 0.9;
            for c in 0..3 {
                buf[p * 3 + c] = 0.5 + 0.1 * k as f32 + 0.01 * c as f32;
            }
        }
        let (a, n) = atmospheric_light(&buf, &dark, w, h, 4);
        assert_eq!(n, 2);
        // Pixels 30 (k = 1) and 400 (k = 3).
        for c in 0..3 {
            let want = (0.6 + 0.8) / 2.0 + 0.01 * c as f32;
            assert!((a[c] - want).abs() < 1e-6, "{a:?}");
        }
    }
}
