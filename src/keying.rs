//! Professional keying and roto hold-across-frames: pure functions on
//! `f32` buffers the caller already decoded (Primatte-lite in spirit).
//!
//! This module goes beyond [`crate::clipfx::chroma_key`] (which stays as
//! the simple key): [`keyer`] adds dominance-based spill cleanup of the
//! alpha, a scaled despill, sub-pixel edge erosion, light wrap and
//! matched grain on top of the same stated base key.
//! [`stabilise_masks`] and [`track_mask`] hold a roto mask across
//! frames by block-flow motion ([`crate::clipfx::block_flow`]) and
//! temporal smoothing ([`crate::clipfx::smooth_mask`]).
//!
//! Concepts after storytold/effectcraft: the spill suppressor and
//! advanced spill of `crates/effects/src/keying.rs` and the screen
//! removal / despill of `crates/effects/src/keylight.rs` (pull the
//! key's dominant channel down toward the larger of the other two, by
//! the excess over that maximum), and the roto propagation of
//! `crates/track/src/roto.rs` (warp the previous matte to the next
//! frame by optical flow, keep its shape as the prior). PIXL's
//! versions are the stated, smaller formulas below: like clipfx they
//! are pure, deterministic, sequential, and refuse a combination by
//! the field to change instead of guessing.
//!
//! ## The keyer stack, in order ([`keyer`])
//!
//! Input is straight (non-premultiplied) RGBA `f32`, stride 4; the
//! input alpha is ignored, exactly as in `chroma_key`. Samples are
//! assumed `0..=1`-ish (linear-ish, as clipfx states); RGB is never
//! clamped on the way out — only alpha is brought into `0..=1` — and
//! non-finite inputs are refused by field while a non-finite output
//! would be an [`PixlError::Invariant`] by stage.
//!
//! 1. **Base alpha and despill base.** [`crate::clipfx::chroma_key`]
//!    at (`tolerance`, `softness`): alpha is the smoothstep of the RGB
//!    distance from `key_colour` between `tolerance` and
//!    `tolerance + softness`, and its despilled RGB pulls the key's
//!    dominant channel toward the larger other channel by
//!    `other_max + (dom − other_max)·alpha`.
//! 2. **Dominance cleanup of alpha.** Per pixel, with `dom` the key's
//!    dominant channel and `e = key_colour`-side excess
//!    `c[dom] − max(other two)` in the *input* pixel:
//!    `cut = spill_suppression · clamp(e / max(key_dom, 1e-6), 0, 1) ·
//!    (1 − |2α − 1|)`, then `α *= 1 − cut`. The triangular factor is 1
//!    at α = ½ and 0 at α ∈ {0, 1}: only semi-transparent (edge /
//!    spill) pixels lose alpha, solid foreground and already-keyed
//!    background are untouched, and a pixel with no dominant-channel
//!    excess (`e ≤ 0`) is untouched at any alpha. More spill colour
//!    in, at the same base alpha, means strictly lower alpha.
//! 3. **Despill (colour).** The output RGB blends the original and
//!    the step-1 despilled RGB by `spill_suppression`:
//!    `rgb = (1−s)·orig + s·despilled`. At `s = 0` the colours are the
//!    caller's untouched; at `s = 1` they are clipfx's despill.
//! 4. **Edge cleanup.** A stated sub-pixel erosion by inverse
//!    unsharp masking of alpha: with `blur3` the 3×3 box mean of
//!    alpha (edges clamped by replicating the border pixel),
//!    `α2 = clamp01(α − c·(α − blur3(α)))` for `c = edge_cleanup`.
//!    A pixel above its neighbourhood mean (the inside of a soft
//!    edge) loses alpha; `c = 0` is the identity. (It is a smoothing
//!    toward the local mean, so the just-outside pixel gains a
//!    little — the stated trade, not a morphological erosion.)
//! 5. **Light wrap.** Where `0 < α < 1` (the cleaned alpha),
//!    `rgb = mix(rgb, background, strength·(1 − α))`: edge pixels
//!    pick up the colour of light bouncing off the background plate.
//! 6. **Matched grain.** Where `α < 1`,
//!    `rgb += gauss(seed, pixel, channel) · grain_sigma · (1 − α)`,
//!    added to every channel. `gauss` is the stated approximation:
//!    the sum of three uniforms in `[0, 1)`, minus 1.5, times 2 (so
//!    its standard deviation is ≈ `grain_sigma` before the `(1−α)`
//!    scale), each uniform from a splitmix64-style hash of
//!    `(seed, pixel index, channel, draw)`. Same seed, same grain,
//!    bit for bit; `grain_sigma = 0` adds exactly nothing.
//!
//! Output is straight RGB plus alpha as two planes: `KeyerOutput {
//! alpha, rgb }` with `rgb` at `3·w·h` samples.
//!
//! ## Roto across frames
//!
//! - [`stabilise_masks`]: per frame `i > 0`, the dominant (modal)
//!   translation between luma frames `i−1` and `i` is found by
//!   [`crate::clipfx::block_flow`] (grey replicated to 3 channels; the
//!   mode ties break by smaller Manhattan shift, then lexicographic).
//!   The previous *output* mask is shifted by that translation
//!   (integer shift, nearest sample, border replicated —
//!   "wrap-clamp") and held against the raw mask:
//!   `out_i = clamp01((1−blend)·mask_i + blend·shift(prev_out))`.
//!   The recursion is the hold: structure proven in earlier frames
//!   carries forward, shifted with the picture. Frame 0 is its raw
//!   mask, clamped to `0..=1`.
//! - [`track_mask`]: no per-frame masks — only `mask0` and the luma
//!   sequence (whose first frame `mask0` belongs to). Each step warps
//!   the previous output by the per-block flow of
//!   [`crate::clipfx::block_flow`] (each pixel takes the motion of
//!   its `flow_block` block; backward nearest sample, border
//!   replicated), then tempers the warp with
//!   [`crate::clipfx::smooth_mask`] against the previous output:
//!   `out_i = smooth_mask(prev_out, warped, alpha_pass, alpha_cut)`
//!   clamped to `0..=1`. It propagates shape only; it cannot invent
//!   new silhouette detail the flow does not carry.
//!
//! All functions are sequential and deterministic: the same buffers
//! and parameters give the same samples at any thread count a caller
//! may wrap around them (there is no internal parallelism to vary).

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::cancel::Cancel;
#[cfg(test)]
use crate::clipfx::luma_flow;
use crate::clipfx::{chroma_key, smooth_mask};
use crate::error::PixlError;
use crate::par;

/// Light wrap for [`keyer`]: edge pixels are mixed toward
/// `background` by `strength · (1 − alpha)`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LightWrap {
    /// The background plate's colour the edge borrows light from.
    pub background: [f32; 3],
    /// `0..=1`: how far toward `background` a fully wrapped pixel goes.
    pub strength: f32,
}

/// Every stated choice of [`keyer`], in one record. There is no
/// default and no "auto" anywhere on it: the caller names the key.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct KeyerParams {
    /// The colour being removed, in the input's RGB units.
    pub key_colour: [f32; 3],
    /// RGB distance at/below which alpha is 0 (`>= 0`).
    pub tolerance: f32,
    /// Distance over which alpha smoothsteps 0 → 1 (`> 0`).
    pub softness: f32,
    /// `0..=1`: dominance alpha cut (step 2) and despill blend (step 3).
    pub spill_suppression: f32,
    /// `0..=1`: edge erosion strength `c` (step 4); 0 is the identity.
    pub edge_cleanup: f32,
    /// Optional light wrap (step 5).
    pub light_wrap: Option<LightWrap>,
    /// `>= 0`: matched-grain standard deviation before the `(1−α)`
    /// scale (step 6); 0 adds nothing.
    pub grain_sigma: f32,
    /// Hash seed for the grain; the same seed gives the same grain.
    pub seed: u32,
}

impl KeyerParams {
    /// Refuse a value the stack cannot run, by its `params.…` field.
    pub(crate) fn check(&self) -> Result<(), PixlError> {
        check_finite(&self.key_colour, "params.key_colour")?;
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(PixlError::invalid(
                "params.tolerance",
                format!("must be finite and non-negative, got {}", self.tolerance),
            ));
        }
        if !self.softness.is_finite() || self.softness <= 0.0 {
            return Err(PixlError::invalid(
                "params.softness",
                format!("must be finite and positive, got {}", self.softness),
            ));
        }
        finite_in_range(self.spill_suppression, "params.spill_suppression", 0.0, 1.0)?;
        finite_in_range(self.edge_cleanup, "params.edge_cleanup", 0.0, 1.0)?;
        if !self.grain_sigma.is_finite() || self.grain_sigma < 0.0 {
            return Err(PixlError::invalid(
                "params.grain_sigma",
                format!("must be finite and non-negative, got {}", self.grain_sigma),
            ));
        }
        if let Some(wrap) = &self.light_wrap {
            check_finite(&wrap.background, "params.light_wrap.background")?;
            finite_in_range(wrap.strength, "params.light_wrap.strength", 0.0, 1.0)?;
        }
        Ok(())
    }
}

/// [`keyer`]'s output: straight (non-premultiplied) RGB at `3·w·h`
/// samples beside alpha at `w·h` samples, each `0..=1`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct KeyerOutput {
    /// Per-pixel alpha, `w·h` samples in `0..=1`.
    pub alpha: Vec<f32>,
    /// Despill-corrected straight RGB, `3·w·h` samples (finite, not
    /// clamped to `0..=1`).
    pub rgb: Vec<f32>,
}

/// Parameters of [`stabilise_masks`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StabiliseParams {
    /// Block-matching search radius in pixels (`>= 0`).
    pub search: i32,
    /// Block size in pixels (`>= 1`) of the flow estimate.
    pub flow_block: u32,
    /// `0..=1`: weight of the shifted previous output in the hold;
    /// 0 passes every raw mask through untouched.
    pub blend: f32,
}

/// Parameters of [`track_mask`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TrackMaskParams {
    /// Block size in pixels (`>= 1`) of the flow estimate.
    pub flow_block: u32,
    /// Block-matching search radius in pixels (`>= 1` is the caller's
    /// to state; 0 measures no motion).
    pub search: i32,
    /// [`crate::clipfx::smooth_mask`]'s `alpha_pass` (`0..=1`).
    pub alpha_pass: f32,
    /// [`crate::clipfx::smooth_mask`]'s `alpha_cut` (`0..=1`).
    pub alpha_cut: f32,
}

fn check_finite(samples: &[f32], field: &str) -> Result<(), PixlError> {
    for (i, v) in samples.iter().enumerate() {
        if !v.is_finite() {
            return Err(PixlError::invalid(
                field,
                format!("sample {i} is {v}; every sample must be a number"),
            ));
        }
    }
    Ok(())
}

fn check_output(samples: &[f32], stage: &str) -> Result<(), PixlError> {
    for (i, v) in samples.iter().enumerate() {
        if !v.is_finite() {
            return Err(PixlError::invariant(
                stage,
                format!("sample {i} is {v} after {stage}"),
            ));
        }
    }
    Ok(())
}

fn finite_in_range(v: f32, field: &str, lo: f32, hi: f32) -> Result<(), PixlError> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(PixlError::invalid(
            field,
            format!("must be finite and in {lo}..={hi}, got {v}"),
        ));
    }
    Ok(())
}

/// The key's dominant channel, with clipfx's tie order (red, then
/// green, then blue).
pub(crate) fn dominant(key: [f32; 3]) -> usize {
    if key[0] >= key[1] && key[0] >= key[2] {
        0
    } else if key[1] >= key[2] {
        1
    } else {
        2
    }
}

fn other_max(c: [f32; 3], dom: usize) -> f32 {
    c.iter()
        .enumerate()
        .filter(|(i, _)| *i != dom)
        .map(|(_, v)| *v)
        .fold(f32::MIN, f32::max)
}

/// splitmix64-style hash → uniform in `[0, 1)`, for the stated grain.
fn hash_uniform(seed: u32, pixel: usize, channel: usize, draw: u64) -> f32 {
    let mut z = (seed as u64)
        .wrapping_add(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((pixel as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add(((channel as u64) << 32) | draw)
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Top 24 bits / 2^24: exact in f32, in [0, 1).
    ((z >> 40) as f32) / 16_777_216.0
}

/// The stated gaussian approximation: `(u0 + u1 + u2 − 1.5) · 2`,
/// standard deviation ≈ 1.
fn hash_gauss(seed: u32, pixel: usize, channel: usize) -> f32 {
    let s = hash_uniform(seed, pixel, channel, 0)
        + hash_uniform(seed, pixel, channel, 1)
        + hash_uniform(seed, pixel, channel, 2);
    (s - 1.5) * 2.0
}

/// Key an RGBA `f32` picture (stride 4, input alpha ignored) with the
/// stated stack (module docs): clipfx base key, dominance alpha cut,
/// scaled despill, edge erosion, light wrap, matched grain. Returns
/// straight RGB beside alpha. Every parameter is refused by its
/// `params.…` field name; non-finite input is refused, a non-finite
/// output is an invariant.
pub fn keyer(
    rgba: &[f32],
    width: u32,
    height: u32,
    params: &KeyerParams,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<KeyerOutput, PixlError> {
    if width == 0 {
        return Err(PixlError::invalid("width", "must be at least 1"));
    }
    if height == 0 {
        return Err(PixlError::invalid("height", "must be at least 1"));
    }
    let n = width as usize * height as usize;
    if rgba.len() != n * 4 {
        return Err(PixlError::invalid(
            "rgba",
            format!(
                "{} x {} RGBA needs {} samples, got {}",
                width,
                height,
                n * 4,
                rgba.len()
            ),
        ));
    }
    check_finite(rgba, "rgba")?;
    params.check()?;

    // Step 1: the base key, exactly clipfx's (its fields are already
    // validated above under `params.…` names, so it cannot refuse).
    let (alpha, despilled) = chroma_key(
        rgba,
        width,
        height,
        params.key_colour,
        params.tolerance,
        params.softness,
        threads,
        cancel,
    )?;
    let dom = dominant(params.key_colour);
    let key_dom = params.key_colour[dom].max(1e-6);
    let s = params.spill_suppression;
    let wu = width as usize;

    // Steps 2–3, per pixel: dominance alpha cut on the input colour,
    // and the despill blend on RGB.
    let parts = par::map_ranges_min(
        height as usize,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first_row, rows| {
            cancel.check("keying.keyer")?;
            let mut a_out = Vec::with_capacity(rows * wu);
            let mut rgb_out = Vec::with_capacity(rows * wu * 3);
            for px in first_row * wu..(first_row + rows) * wu {
                let c = [rgba[px * 4], rgba[px * 4 + 1], rgba[px * 4 + 2]];
                let e = c[dom] - other_max(c, dom);
                let a = alpha[px];
                let mid = 1.0 - (2.0 * a - 1.0).abs();
                let cut = s * (e / key_dom).clamp(0.0, 1.0) * mid;
                a_out.push((a * (1.0 - cut)).clamp(0.0, 1.0));
                for ch in 0..3 {
                    rgb_out.push(c[ch] * (1.0 - s) + despilled[px * 3 + ch] * s);
                }
            }
            Ok::<_, PixlError>((a_out, rgb_out))
        },
    );
    let mut alpha = Vec::with_capacity(n);
    let mut rgb = Vec::with_capacity(n * 3);
    for part in parts {
        let (a, r) = part?;
        alpha.extend_from_slice(&a);
        rgb.extend_from_slice(&r);
    }

    // Step 4: edge erosion by inverse unsharp masking of alpha.
    let c = params.edge_cleanup;
    if c > 0.0 {
        let w = width as i32;
        let h = height as i32;
        let prev = alpha.clone();
        par::for_each_run_min(
            &mut alpha,
            wu,
            par::min_rows(wu),
            &crate::par::Threads::Scoped(threads as u32),
            |y0, out| {
                if cancel.requested() {
                    return;
                }
                for (yi, row) in out.chunks_exact_mut(wu).enumerate() {
                    let y = (y0 + yi) as i32;
                    for (x, slot) in row.iter_mut().enumerate() {
                        let x = x as i32;
                        let mut sum = 0.0f32;
                        for dy in -1..=1 {
                            let yy = (y + dy).clamp(0, h - 1) as usize;
                            for dx in -1..=1 {
                                let xx = (x + dx).clamp(0, w - 1) as usize;
                                sum += prev[yy * wu + xx];
                            }
                        }
                        let blur = sum / 9.0;
                        let i = y as usize * wu + x as usize;
                        *slot = (prev[i] - c * (prev[i] - blur)).clamp(0.0, 1.0);
                    }
                }
            },
        );
        cancel.check("keying.keyer")?;
    }

    // Steps 5–6: light wrap, then matched grain, both keyed to the
    // cleaned alpha; neither touches RGB where alpha says solid.
    par::for_each_run(&mut rgb, 3, threads, |first_px, run| {
        if cancel.requested() {
            return;
        }
        for (i, px) in run.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let k = first_px + i;
            let a = alpha[k];
            if let Some(wrap) = &params.light_wrap
                && a > 0.0
                && a < 1.0
            {
                let m = wrap.strength * (1.0 - a);
                for (v, back) in px.iter_mut().zip(wrap.background) {
                    *v += (back - *v) * m;
                }
            }
            if params.grain_sigma > 0.0 && a < 1.0 {
                let scale = params.grain_sigma * (1.0 - a);
                for (ch, v) in px.iter_mut().enumerate() {
                    *v += hash_gauss(params.seed, k, ch) * scale;
                }
            }
        }
    });
    cancel.check("keying.keyer")?;

    check_output(&rgb, "keying.keyer")?;
    for (i, v) in alpha.iter().enumerate() {
        if !v.is_finite() || !(0.0..=1.0).contains(v) {
            return Err(PixlError::invariant(
                "keying.keyer",
                format!("alpha sample {i} is {v} after keying"),
            ));
        }
    }
    Ok(KeyerOutput { alpha, rgb })
}

/// The luma [`crate::clipfx::block_flow`] finds in a grey picture replicated
/// to three channels: the mean of the three, as it rounds.
fn grey_luma(planes: &[Vec<f32>]) -> Vec<Vec<f32>> {
    planes
        .iter()
        .map(|grey| grey.iter().map(|&v| (v + v + v) / 3.0).collect())
        .collect()
}

/// The modal block shift, tie-broken by smaller Manhattan length then
/// lexicographically — the documented dominant translation.
pub(crate) fn dominant_shift(flow: &[[i32; 2]]) -> [i32; 2] {
    let mut counts = BTreeMap::<[i32; 2], usize>::new();
    for &shift in flow {
        *counts.entry(shift).or_default() += 1;
    }
    counts
        .into_iter()
        .max_by_key(|&([dx, dy], count)| (count, Reverse((dx.abs() + dy.abs(), dx, dy))))
        .map_or([0, 0], |(shift, _)| shift)
}

/// Shift a mask plane by an integer translation: the sample at
/// `(x, y)` comes from `(x − dx, y − dy)`, border replicated
/// (wrap-clamp). Content therefore moves by `(+dx, +dy)`.
fn shift_plane(src: &[f32], width: u32, height: u32, dx: i32, dy: i32) -> Vec<f32> {
    let (w, h) = (width as i32, height as i32);
    let mut out = Vec::with_capacity(src.len());
    for y in 0..h {
        let sy = (y - dy).clamp(0, h - 1) as usize;
        for x in 0..w {
            let sx = (x - dx).clamp(0, w - 1) as usize;
            out.push(src[sy * width as usize + sx]);
        }
    }
    out
}

fn check_plane_set(
    planes: &[Vec<f32>],
    n: usize,
    width: u32,
    height: u32,
    field: &str,
) -> Result<(), PixlError> {
    if width == 0 {
        return Err(PixlError::invalid("width", "must be at least 1"));
    }
    if height == 0 {
        return Err(PixlError::invalid("height", "must be at least 1"));
    }
    for (i, p) in planes.iter().enumerate() {
        if p.len() != n {
            return Err(PixlError::invalid(
                field,
                format!(
                    "{field}[{i}] is {} samples for {width} x {height}, needs {n}",
                    p.len()
                ),
            ));
        }
        check_finite(p, &format!("{field}[{i}]"))?;
    }
    Ok(())
}

/// Hold roto masks across frames (module docs): recursive,
/// shift-compensated temporal hold. `frames_luma` and `masks` are
/// parallel per-frame planes (`masks[i]` is the raw mask drawn for
/// frame `i`); the output has the same length. Frame 0 is its raw
/// mask clamped to `0..=1`; frame `i > 0` blends its raw mask with
/// the previous output shifted by the dominant block-flow
/// translation of `frames_luma[i−1] → frames_luma[i]`. An empty
/// sequence returns an empty sequence.
#[cfg(test)]
pub(crate) fn stabilise_masks(
    frames_luma: &[Vec<f32>],
    masks: &[Vec<f32>],
    width: u32,
    height: u32,
    params: &StabiliseParams,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<Vec<Vec<f32>>, PixlError> {
    let (block, search) = (params.flow_block, params.search);
    let find = |_: usize, a: &[f32], b: &[f32]| {
        luma_flow(a, b, width, height, block, search, threads, cancel).map(Arc::new)
    };
    stabilise_masks_by(frames_luma, masks, width, height, params, cancel, find)
}

/// [`stabilise_masks`], each frame's flow from the one before it (`find`, by
/// the later frame's place) the caller's to make or to have kept.
pub(crate) fn stabilise_masks_by(
    frames_luma: &[Vec<f32>],
    masks: &[Vec<f32>],
    width: u32,
    height: u32,
    params: &StabiliseParams,
    cancel: Cancel<'_>,
    mut find: impl FnMut(usize, &[f32], &[f32]) -> Result<Arc<Vec<[i32; 2]>>, PixlError>,
) -> Result<Vec<Vec<f32>>, PixlError> {
    if params.search < 0 {
        return Err(PixlError::invalid(
            "params.search",
            format!("must be non-negative, got {}", params.search),
        ));
    }
    if params.flow_block == 0 {
        return Err(PixlError::invalid(
            "params.flow_block",
            "must be at least 1",
        ));
    }
    finite_in_range(params.blend, "params.blend", 0.0, 1.0)?;
    if frames_luma.len() != masks.len() {
        return Err(PixlError::invalid(
            "frames_luma",
            format!(
                "{} luma frames but {} masks; they are parallel sequences",
                frames_luma.len(),
                masks.len()
            ),
        ));
    }
    let n = width as usize * height as usize;
    check_plane_set(frames_luma, n, width, height, "frames_luma")?;
    check_plane_set(masks, n, width, height, "masks")?;
    if masks.is_empty() {
        return Ok(Vec::new());
    }

    let clamp01 = |v: f32| v.clamp(0.0, 1.0);
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(masks.len());
    out.push(masks[0].iter().map(|&v| clamp01(v)).collect());
    let moved = grey_luma(frames_luma);
    for i in 1..masks.len() {
        cancel.check("keying.stabilise_masks")?;
        let flow = find(i, &moved[i - 1], &moved[i])?;
        let [dx, dy] = dominant_shift(&flow);
        let held = shift_plane(&out[i - 1], width, height, dx, dy);
        let blended: Vec<f32> = masks[i]
            .iter()
            .zip(&held)
            .map(|(&m, &p)| clamp01((1.0 - params.blend) * m + params.blend * p))
            .collect();
        check_output(&blended, "keying.stabilise_masks")?;
        out.push(blended);
    }
    Ok(out)
}

/// Propagate `mask0` (drawn on `lumas[0]`) through the luma sequence
/// by flow warp (module docs): one output mask per luma frame,
/// frame 0 being `mask0` clamped to `0..=1`. Each later frame warps
/// the previous output by its per-block flow (backward nearest
/// sample, border replicated) and tempers it with
/// [`crate::clipfx::smooth_mask`] against the previous output. An
/// empty `lumas` returns an empty sequence.
#[cfg(test)]
pub(crate) fn track_mask(
    mask0: &[f32],
    lumas: &[Vec<f32>],
    width: u32,
    height: u32,
    params: &TrackMaskParams,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<Vec<Vec<f32>>, PixlError> {
    let (block, search) = (params.flow_block, params.search);
    let find = |_: usize, a: &[f32], b: &[f32]| {
        luma_flow(a, b, width, height, block, search, threads, cancel).map(Arc::new)
    };
    track_mask_by(mask0, lumas, width, height, params, cancel, find)
}

/// [`track_mask`], each frame's flow from the one before it (`find`, by the
/// later frame's place) the caller's to make or to have kept.
pub(crate) fn track_mask_by(
    mask0: &[f32],
    lumas: &[Vec<f32>],
    width: u32,
    height: u32,
    params: &TrackMaskParams,
    cancel: Cancel<'_>,
    mut find: impl FnMut(usize, &[f32], &[f32]) -> Result<Arc<Vec<[i32; 2]>>, PixlError>,
) -> Result<Vec<Vec<f32>>, PixlError> {
    if params.search < 0 {
        return Err(PixlError::invalid(
            "params.search",
            format!("must be non-negative, got {}", params.search),
        ));
    }
    if params.flow_block == 0 {
        return Err(PixlError::invalid(
            "params.flow_block",
            "must be at least 1",
        ));
    }
    finite_in_range(params.alpha_pass, "params.alpha_pass", 0.0, 1.0)?;
    finite_in_range(params.alpha_cut, "params.alpha_cut", 0.0, 1.0)?;
    let n = width as usize * height as usize;
    if mask0.len() != n {
        return Err(PixlError::invalid(
            "mask0",
            format!(
                "{} x {} needs {n} samples, got {}",
                width,
                height,
                mask0.len()
            ),
        ));
    }
    check_finite(mask0, "mask0")?;
    check_plane_set(lumas, n, width, height, "lumas")?;
    if lumas.is_empty() {
        return Ok(Vec::new());
    }

    // Block geometry exactly as block_flow lays it out: centres every
    // flow_block pixels starting at flow_block/2, row-major.
    let block = params.flow_block as i32;
    let blocks = |side: u32| ((side as i32 - block / 2 + block - 1) / block).max(0) as usize;
    let (nbx, nby) = (blocks(width), blocks(height));
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(lumas.len());
    out.push(mask0.iter().map(|&v| v.clamp(0.0, 1.0)).collect());
    let moved = grey_luma(lumas);
    for i in 1..lumas.len() {
        cancel.check("keying.track_mask")?;
        let flow = find(i, &moved[i - 1], &moved[i])?;
        let prev = out[i - 1].clone();
        let mut warped = Vec::with_capacity(n);
        for y in 0..height as i32 {
            cancel.check("keying.track_mask")?;
            let by = ((y / block) as usize).min(nby.saturating_sub(1));
            for x in 0..width as i32 {
                let bx = ((x / block) as usize).min(nbx.saturating_sub(1));
                let [dx, dy] = flow.get(by * nbx.max(1) + bx).copied().unwrap_or([0, 0]);
                let sx = (x - dx).clamp(0, width as i32 - 1) as usize;
                let sy = (y - dy).clamp(0, height as i32 - 1) as usize;
                warped.push(prev[sy * width as usize + sx]);
            }
        }
        // Temporal tempering against the previous output, per the
        // stated model, then the mask range is the contract.
        let smoothed = smooth_mask(&prev, &warped, params.alpha_pass, params.alpha_cut);
        let frame: Vec<f32> = smoothed.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
        check_output(&frame, "keying.track_mask")?;
        out.push(frame);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::Cancel;

    /// Every block has its own shift: here only the picture's lower half
    /// moves (two pixels right), and the mask drawn there goes with it, in a
    /// picture taller than wide as in one wider than tall.
    #[test]
    fn a_tracked_mask_takes_its_own_blocks_shift() {
        for (w, h) in [(16u32, 48u32), (48, 16)] {
            let moved = |y: u32| if y >= h / 2 { 2 } else { 0 };
            let luma = |frame: u32| -> Vec<f32> {
                (0..w * h)
                    .map(|i| {
                        let (x, y) = (i % w + 8 - frame * moved(i / w), i / w);
                        let v = (x * 7919 + y * 104_729) % 251;
                        v as f32 / 251.0
                    })
                    .collect()
            };
            let mask: Vec<f32> = (0..w * h).map(|i| f32::from(u8::from(i % w < 8))).collect();
            let out = track_mask(
                &mask,
                &[luma(0), luma(1)],
                w,
                h,
                &TrackMaskParams {
                    flow_block: 4,
                    search: 3,
                    alpha_pass: 1.0,
                    alpha_cut: 1.0,
                },
                1,
                Cancel::NONE,
            )
            .expect("a tracked mask");
            for y in [h / 4, h - 2] {
                let edge = (0..w)
                    .filter(|x| out[1][(y * w + x) as usize] == 1.0)
                    .count();
                assert_eq!(edge as u32, 8 + moved(y), "{w}x{h}, row {y}");
            }
        }
    }

    /// The commonest shift; among equals the shortest, then the smallest.
    #[test]
    fn the_dominant_shift_counts_once_and_breaks_ties() {
        for (flow, want) in [
            (vec![], [0, 0]),
            (vec![[3, 0], [1, 0], [3, 0]], [3, 0]),
            (vec![[2, 2], [0, -1]], [0, -1]),
            (vec![[1, 0], [0, 1], [-1, 0]], [-1, 0]),
        ] {
            assert_eq!(dominant_shift(&flow), want, "{flow:?}");
        }
        // 4K in blocks of 4: half a million blocks, one pass.
        assert_eq!(dominant_shift(&vec![[1, 1]; 518_400]), [1, 1]);
    }

    /// Stabilise on a textured frame moved (3, 2): each output is
    /// `(1 − b) · raw + b · (the previous output shifted (3, 2))`, edges
    /// held, the first the clamped raw mask.
    #[test]
    fn a_stabilised_mask_is_the_blend_with_the_shifted_previous_one() {
        let (w, h) = (48u32, 40u32);
        let luma = |dx: u32, dy: u32| -> Vec<f32> {
            (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w + 16 - dx, i / w + 16 - dy);
                    ((x * 7919 + y * 104_729) % 251) as f32 / 251.0
                })
                .collect()
        };
        let disc = |cx: i32, cy: i32| -> Vec<f32> {
            (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as i32 - cx, (i / w) as i32 - cy);
                    if x * x + y * y <= 64 { 1.5 } else { -0.5 }
                })
                .collect()
        };
        let frames = [luma(0, 0), luma(3, 2)];
        let masks = [disc(20, 18), disc(30, 18)];
        for blend in [0.0f32, 0.25, 1.0] {
            let run = |threads| {
                stabilise_masks(
                    &frames,
                    &masks,
                    w,
                    h,
                    &StabiliseParams {
                        search: 4,
                        flow_block: 8,
                        blend,
                    },
                    threads,
                    Cancel::NONE,
                )
                .expect("stabilised masks")
            };
            let out = run(1);
            assert_eq!(out, run(7));
            for i in 0..(w * h) as usize {
                let (x, y) = (i as u32 % w, i as u32 / w);
                let prev = (y.saturating_sub(2) * w + x.saturating_sub(3)) as usize;
                let first = masks[0][prev].clamp(0.0, 1.0);
                let want = ((1.0 - blend) * masks[1][i] + blend * first).clamp(0.0, 1.0);
                assert_eq!(out[0][i], masks[0][i].clamp(0.0, 1.0));
                assert_eq!(out[1][i], want, "blend {blend} at {x},{y}");
            }
        }
        let params = StabiliseParams {
            search: 4,
            flow_block: 8,
            blend: 0.5,
        };
        assert!(matches!(
            stabilise_masks(&frames, &masks[..1], w, h, &params, 1, Cancel::NONE),
            Err(PixlError::InvalidRequest { field, .. }) if field == "frames_luma"
        ));
    }
}
