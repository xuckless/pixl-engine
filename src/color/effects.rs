//! The placed and tonal effects: a vignette fitted to a caller-named
//! rectangle, seeded film grain, and three-way colour grading — the code for
//! the statements on [`Vignette`], [`Grain`] and [`ColourGrade`].
//!
//! Each operation's maths is stated here, on the function that runs it; the
//! request types in [`super::grade`] point at this file. Every operation is
//! the identity at its stated identity values and returns before touching a
//! sample or allocating anything but its report line.
//!
//! All three are pointwise. The vignette and the grain also depend on where a
//! pixel sits, and that is always a position in the **frame**, computed from
//! the [`Window`]: buffer pixel `(i, j)` is frame pixel
//! `(X, Y) = (window.x + i, window.y + j)`, whose centre is at
//! `(X + 0.5, Y + 0.5)` in frame pixels — `(0, 0)` the top-left corner of
//! the first pixel, as for a mask polygon. The arithmetic for a pixel is a
//! function of that position alone, so a region render or a cropped masked
//! group gives a pixel exactly the value a full-frame run would, and the
//! work can be cut into runs of whole pixels on any number of threads without
//! changing a bit.
//!
//! `L = Σ luma_i v_i` is the stage's luminance (the sample itself on a
//! single-channel image), and in an SDR pipeline `l = clamp(L, 0, 1)` is
//! what the tonal weights read: the clamp is on the weight's input only,
//! never on a pixel. The weights are placed for display-referred values, so
//! these belong in an `Encoded` stage; in `LinearWorking` scene-linear mid
//! grey (0.18) reads as a shadow and everything from diffuse white up as the
//! brightest highlight. In an HDR pipeline with headroom (the master,
//! Preserve or Assign with `hdr`, an expansion) `l` is the pixel's tone on
//! PQ's scale instead, whatever the stage's space (`grade_run::ToneScale`,
//! Pass 77): white at 0.77 of the master's scale, the headroom above it.
//! The weights get it as a plane (`tones`), one value a pixel.

use crate::color::grade::{
    ColourGrade, Defringe, Grain, GrainResponse, LogWheels, Rgb, Vignette, VignetteStyle, Wheel,
};
use crate::color::grade_run::Spline;
use crate::error::PixlError;
use crate::framing::Window;

// ── Constants ────────────────────────────────────────────────────────────────

/// Vignette: `amount = ±1` is `±2` stops at full strength.
pub(crate) const VIGNETTE_STOPS: f32 = 2.0;
/// Vignette: the superellipse exponent at `roundness = -1`
/// (`p = 2 × 8^−roundness`).
const VIGNETTE_SQUARENESS: f32 = 8.0;

/// Grain: the added luminance is `amount × 0.1 × n × w_mid`, `n` the noise
/// below.
const GRAIN_AMPLITUDE: f32 = 0.1;
/// Grain: the standard deviation of `n` — the lattice's `√(1/3)` times the
/// quintic blend's variance factor `E[(1 − q)² + q²]² = 0.78355²`.
const GRAIN_NOISE_SIGMA: f32 = 0.4524;
/// Grain: the coarse octave's cell, in fine cells.
const GRAIN_COARSE: f64 = 2.5;

/// Colour grade: the ranges' crossovers before `balance` moves them.
const GRADE_CROSSOVERS: [f32; 2] = [1.0 / 3.0, 2.0 / 3.0];
/// Colour grade: the half-width of each crossover is `0.05 + 0.28 × blending`.
const GRADE_OVERLAP_MIN: f32 = 0.05;
const GRADE_OVERLAP_RANGE: f32 = 0.28;
/// Colour grade: a wheel at saturation 1 moves chroma by this length (a
/// unit vector in RGB, scaled); a wheel at luminance ±1 moves every channel
/// by this much.
const GRADE_TINT: f32 = 0.2;
const GRADE_LIFT: f32 = 0.2;

// ── Vignette ─────────────────────────────────────────────────────────────────

/// Post-crop vignette, fitted to a rectangle of the frame. Returns the report
/// line.
///
/// The rectangle, in frame pixels: centre `c = (centre.x × W, centre.y × H)`,
/// half-extents `(hx, hy) = (half_size.x × W, half_size.y × H)` along its own
/// axes, turned `θ = rotation_degrees` **clockwise** on screen (y down) about
/// `c` — the direction `framing.rotate_degrees` turns a picture. A pixel's
/// offset is turned back by `−θ` into the rectangle's axes:
///
/// ```text
/// (dx, dy) = (X + 0.5 − c.x, Y + 0.5 − c.y)
/// u =  dx cos θ + dy sin θ                        along the rectangle's width
/// v = −dx sin θ + dy cos θ                        along its height
/// p = 2 × 8^−roundness   for roundness < 0      16 at −1: nearly the rectangle
///   = 2                  otherwise              an ellipse
/// ρ_r = min(hx, hy)                             the circle's radius at +1
/// (sx, sy) = (hx, hy)                          roundness ≤ 0
///          = (hx + k (ρ_r − hx), hy + k (ρ_r − hy))  k = roundness > 0
/// D(a, b) = (|a|^p + |b|^p)^(1/p)
/// ρ = D(u / sx, v / sy) / D(hx / sx, hy / sy)   0 at the centre, 1 at the corners
/// f = smoothstep(midpoint, midpoint + feather, ρ)   a step at midpoint when feather = 0
///
/// Exposure { highlights }:
/// e = amount × 2 × f                            stops
///   × (1 − highlights × smoothstep(0.5, 1, l))  only when amount < 0
/// v_c = v_c × 2^e                               every channel alike
///
/// ColourPriority:
/// e = amount × 2 × f                            stops, no protection
/// m = 2^e                                       amount < 0
///   = min(2^e, max(1, 1 / max_c v_c))           amount > 0 (2^e when max_c v_c ≤ 0)
/// v_c = v_c × m                                 every channel alike
///
/// PaintOverlay:
/// t = 0 (amount < 0) or 1 (amount > 0)
/// v_c = v_c + |amount| × f × (t − v_c)          every channel alike
/// ```
///
/// So at `roundness = 1` the shape is a circle in *pixels* (the rectangle's
/// shorter half-extent on both axes), at 0 the ellipse through the
/// rectangle's edge midpoints, and toward −1 it approaches the rectangle.
/// `ρ` is normalised so the rectangle's corners are always at 1: `midpoint`
/// is where the falloff starts on the way from the centre (0) to the corners
/// (1), and `feather` is the width of the transition — full strength is
/// reached at `midpoint + feather`, beyond the corners when that is above 1.
/// Negative `amount` darkens, positive lightens; `highlights` spares bright
/// pixels from a darkening (highlight priority) and does nothing to a
/// lightening. The paint overlay mixes toward black or white instead of
/// scaling: at full strength and `amount` ±1 a corner is exactly 0 or 1.
///
/// In a linear stage `2^e` is exposure in stops. In an `Encoded` stage it is
/// the same plain multiplier of the encoded value — stronger in light than
/// the same number of stops, and what a vignette on display-referred values
/// does. Pixels with `f = 0` (inside the midpoint) are not touched.
pub fn vignette(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    v: &Vignette,
    luma: [f32; 3],
    tones: Option<&[f32]>,
    threads: usize,
) -> Result<String, PixlError> {
    if v.amount == 0.0 {
        return Ok("vignette: amount 0.00, nothing to do".to_string());
    }
    let w = geometry("vignette", buf, ch, window)?;
    let shape = VignetteShape::new(v, window);
    let stops = v.amount * VIGNETTE_STOPS;
    let held = match v.style {
        VignetteStyle::Exposure { highlights } => {
            let protect = if v.amount < 0.0 { highlights } else { 0.0 };
            crate::par::for_each_run(buf, ch, threads, |first, run| {
                for (k, px) in run.chunks_exact_mut(ch).enumerate() {
                    let p = first + k;
                    let (x, y) = (window.x as usize + p % w, window.y as usize + p / w);
                    let f = shape.falloff(x, y);
                    if f == 0.0 {
                        continue;
                    }
                    let mut e = stops * f;
                    if protect > 0.0 {
                        let l = match tones {
                            Some(t) => t[p],
                            None => luminance(px, luma).clamp(0.0, 1.0),
                        };
                        e *= 1.0 - protect * smoothstep(0.5, 1.0, l);
                    }
                    if e == 0.0 {
                        continue;
                    }
                    let m = e.exp2();
                    for c in px.iter_mut() {
                        *c *= m;
                    }
                }
            });
            0
        }
        VignetteStyle::ColourPriority => {
            let lighten = v.amount > 0.0;
            crate::par::map_runs(buf, ch, threads, |first, run| {
                let mut held = 0u64;
                for (k, px) in run.chunks_exact_mut(ch).enumerate() {
                    let p = first + k;
                    let (x, y) = (window.x as usize + p % w, window.y as usize + p / w);
                    let f = shape.falloff(x, y);
                    if f == 0.0 {
                        continue;
                    }
                    let e = stops * f;
                    if e == 0.0 {
                        continue;
                    }
                    let mut m = e.exp2();
                    if lighten {
                        let top = px.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        if top > 0.0 {
                            let room = (1.0 / top).max(1.0);
                            if room < m {
                                m = room;
                                held += 1;
                            }
                        }
                    }
                    if m == 1.0 {
                        continue;
                    }
                    for c in px.iter_mut() {
                        *c *= m;
                    }
                }
                held
            })
            .into_iter()
            .sum::<u64>()
        }
        VignetteStyle::PaintOverlay => {
            let target = if v.amount < 0.0 { 0.0 } else { 1.0 };
            let strength = v.amount.abs();
            crate::par::for_each_run(buf, ch, threads, |first, run| {
                for (k, px) in run.chunks_exact_mut(ch).enumerate() {
                    let p = first + k;
                    let (x, y) = (window.x as usize + p % w, window.y as usize + p / w);
                    let f = shape.falloff(x, y);
                    if f == 0.0 {
                        continue;
                    }
                    let t = strength * f;
                    for c in px.iter_mut() {
                        *c += t * (target - *c);
                    }
                }
            });
            0
        }
    };
    Ok(vignette_line(v, &shape, held))
}

/// A vignette's report line; `held` is how many pixels a colour-priority
/// lightening held at white (counted by whichever device ran it).
pub(crate) fn vignette_line(v: &Vignette, shape: &VignetteShape, held: u64) -> String {
    let stops = v.amount * VIGNETTE_STOPS;
    let (style, highlights) = match v.style {
        VignetteStyle::Exposure { highlights } => (
            format!("{:+.2} stops, ×{:.3} at full strength", stops, stops.exp2()),
            format!(", highlights {highlights:.2}"),
        ),
        VignetteStyle::ColourPriority => (
            format!(
                "colour priority, {:+.2} stops, ×{:.3} at full strength",
                stops,
                stops.exp2()
            ),
            if v.amount > 0.0 {
                format!(", {held} px held at white")
            } else {
                String::new()
            },
        ),
        VignetteStyle::PaintOverlay => (
            format!(
                "paint overlay toward {:.0} at full strength",
                if v.amount < 0.0 { 0.0 } else { 1.0 }
            ),
            String::new(),
        ),
    };
    format!(
        "vignette: amount {:+.2} ({style}), midpoint {:.2}, feather {:.2}, roundness {:+.2} (exponent {:.2}){highlights}; fitted to ±{:.1}×±{:.1} px about ({:.1}, {:.1}) px, turned {:+.1}° clockwise",
        v.amount,
        v.midpoint,
        v.feather,
        v.roundness,
        shape.p,
        shape.hx,
        shape.hy,
        shape.cx,
        shape.cy,
        v.rotation_degrees
    )
}

/// The vignette's geometry, resolved to frame pixels once (the GPU's
/// kernel reads these words: `gpu::effects`).
pub(crate) struct VignetteShape {
    pub(crate) cx: f32,
    pub(crate) cy: f32,
    pub(crate) hx: f32,
    pub(crate) hy: f32,
    pub(crate) sin: f32,
    pub(crate) cos: f32,
    pub(crate) p: f32,
    pub(crate) sx: f32,
    pub(crate) sy: f32,
    pub(crate) corner: f32,
    pub(crate) start: f32,
    pub(crate) width: f32,
}

impl VignetteShape {
    pub(crate) fn new(v: &Vignette, window: &Window) -> Self {
        let (fw, fh) = (window.frame_width as f32, window.frame_height as f32);
        let (hx, hy) = (v.half_size.x * fw, v.half_size.y * fh);
        let p = if v.roundness < 0.0 {
            2.0 * VIGNETTE_SQUARENESS.powf(-v.roundness)
        } else {
            2.0
        };
        let radius = hx.min(hy);
        let (sx, sy) = if v.roundness > 0.0 {
            (
                hx + v.roundness * (radius - hx),
                hy + v.roundness * (radius - hy),
            )
        } else {
            (hx, hy)
        };
        let (sin, cos) = v.rotation_degrees.to_radians().sin_cos();
        let mut shape = VignetteShape {
            cx: v.centre.x * fw,
            cy: v.centre.y * fh,
            hx,
            hy,
            sin,
            cos,
            p,
            sx,
            sy,
            corner: 1.0,
            start: v.midpoint,
            width: v.feather,
        };
        shape.corner = shape.distance(hx / sx, hy / sy);
        shape
    }

    #[inline]
    fn distance(&self, a: f32, b: f32) -> f32 {
        let (a, b) = (a.abs(), b.abs());
        if self.p == 2.0 {
            (a * a + b * b).sqrt()
        } else {
            (a.powf(self.p) + b.powf(self.p)).powf(1.0 / self.p)
        }
    }

    /// `f` for frame pixel `(x, y)`.
    #[inline]
    fn falloff(&self, x: usize, y: usize) -> f32 {
        let dx = x as f32 + 0.5 - self.cx;
        let dy = y as f32 + 0.5 - self.cy;
        let u = dx * self.cos + dy * self.sin;
        let v = dy * self.cos - dx * self.sin;
        let rho = self.distance(u / self.sx, v / self.sy) / self.corner;
        smoothstep(self.start, self.start + self.width, rho)
    }
}

// ── Grain ────────────────────────────────────────────────────────────────────

/// Film grain. Returns the report line.
///
/// Value noise on a lattice in the frame, seeded by the caller:
///
/// ```text
/// c      = size × shorter side of the frame                  the cell, in pixels
/// (x, y) = (X + 0.5, Y + 0.5) / c                             in cells
/// ν(s, i, j)  = uniform in (−1, 1), the top 23 bits of a SplitMix64 hash of
///               (s, i, j) — (2k + 1) / 2²³ − 1, exactly symmetric about 0
/// q(t)   = 6t⁵ − 15t⁴ + 10t³                                 the quintic fade
/// n_s(x, y) = bilinear blend of ν at the four lattice points around (x, y),
///             weighted by q of the fractional parts
/// N_c(f, k) = ((1 − roughness) n_f(x, y) + roughness n_k(x / 2.5, y / 2.5))
///             / √((1 − roughness)² + roughness²)       on cells of c, streams f and k
/// n      = N_c(fine, coarse)                                  the luminance noise
/// w      = 4 l (1 − l)              response Midtones: 1 at mid grey, 0 at black and white
///        = curve(l)                 response Curve: the caller's monotone cubic
/// v_c    = v_c + amount × 0.1 × n × w                         every channel alike
///
/// chroma (E43), when chroma.amount > 0:
/// c'     = c × chroma.size                                    the colour grain's cell
/// n_a, n_b = N_c'(a fine, a coarse), N_c'(b fine, b coarse)   two more pairs of streams
/// a      = unit((1, 0, 0) − luma_r (1, 1, 1))                 a red–cyan axis
/// b      = unit(β − (β·a) a),  β = (0, 0, 1) − luma_b (1, 1, 1)   a blue–yellow axis, ⊥ a
/// v_c    = v_c + chroma.amount × 0.1 × w × (n_a a_c + n_b b_c)
/// ```
///
/// `a` and `b` lie in the plane `Σ luma_i v_i = 0` (each is a colour minus
/// its own luminance times white, and the weights sum to 1), so the colour
/// grain adds no luminance in the stage's weights, to rounding, and they are
/// orthogonal unit vectors, so each axis carries the spread one luminance
/// grain of the same amount has.
///
/// The fine and coarse octaves hash from separate streams of `seed`, so
/// they are independent; so are the colour grain's four. `n` is zero-mean by
/// construction (every lattice value is, and `n` is linear in them), and the
/// normalisation keeps its spread the same at every roughness — roughness
/// changes the grain's character (clumps 2.5 cells across mixed in), not its
/// strength. `n` has a standard deviation of 0.452 (the lattice's `√(1/3)`
/// times the quintic blend's variance factor `0.78355²`, square-rooted), so
/// at `amount = 1` the grain on mid grey has a standard deviation of about
/// 0.045 — roughly eleven 8-bit code values.
///
/// It is a function of `(seed, X, Y, c)` and the pixel's own luminance only:
/// the same seed puts the same grain on the same part of the picture on a
/// preview, a region render and the export, whatever the buffer or the
/// thread count, and a different seed gives different grain. The midtone
/// response keeps the grain off pure black and white, where half of it would
/// be clipped away and the mean would drift; a stated curve may put it
/// there. Nothing is clamped. With `response: Midtones` and `chroma.amount`
/// 0 the arithmetic is 0.20.0's, so the bytes are.
pub fn grain(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    g: &Grain,
    luma: [f32; 3],
    tones: Option<&[f32]>,
    threads: usize,
) -> Result<String, PixlError> {
    if g.amount == 0.0 && g.chroma.amount == 0.0 {
        return Ok("grain: amount 0.00, chroma 0.00, nothing to do".to_string());
    }
    let w = geometry("grain", buf, ch, window)?;
    let colour = g.chroma.amount != 0.0;
    if colour && ch != 3 {
        return Err(PixlError::grade(
            "grain",
            "a single-channel buffer has no colour to grain",
        ));
    }
    let GrainScale {
        cell,
        coarse,
        chroma_cell,
        chroma_coarse,
        wf,
        wc,
        amp,
        camp,
        streams,
    } = GrainScale::new(g, window);
    let response = match &g.response {
        GrainResponse::Midtones => None,
        GrainResponse::Curve(c) => Some(Spline::new(c)),
    };
    let response = response.as_ref();
    let (axis_a, axis_b) = chroma_axes(luma);

    crate::par::for_each_run(buf, ch, threads, |first, run| {
        let mut fine = Octave::new(streams[0], cell);
        let mut rough = Octave::new(streams[1], coarse);
        let mut a_fine = Octave::new(streams[2], chroma_cell);
        let mut a_rough = Octave::new(streams[3], chroma_coarse);
        let mut b_fine = Octave::new(streams[4], chroma_cell);
        let mut b_rough = Octave::new(streams[5], chroma_coarse);
        for (k, px) in run.chunks_exact_mut(ch).enumerate() {
            let p = first + k;
            let x = (window.x as usize + p % w) as f64 + 0.5;
            let y = (window.y as usize + p / w) as f64 + 0.5;
            let l = match tones {
                Some(t) => t[p],
                None => luminance(px, luma).clamp(0.0, 1.0),
            };
            let weight = match response {
                None => 4.0 * l * (1.0 - l),
                Some(s) => s.eval(l),
            };
            if amp != 0.0 {
                let mut n = 0.0f32;
                if wf > 0.0 {
                    n += wf * fine.at(x, y);
                }
                if wc > 0.0 {
                    n += wc * rough.at(x, y);
                }
                let d = amp * n * weight;
                if d != 0.0 {
                    for c in px.iter_mut() {
                        *c += d;
                    }
                }
            }
            if colour {
                let mut na = 0.0f32;
                let mut nb = 0.0f32;
                if wf > 0.0 {
                    na += wf * a_fine.at(x, y);
                    nb += wf * b_fine.at(x, y);
                }
                if wc > 0.0 {
                    na += wc * a_rough.at(x, y);
                    nb += wc * b_rough.at(x, y);
                }
                let s = camp * weight;
                for (i, c) in px.iter_mut().enumerate() {
                    let d = s * (na * axis_a[i] + nb * axis_b[i]);
                    if d != 0.0 {
                        *c += d;
                    }
                }
            }
        }
    });

    Ok(grain_line(g, window))
}

/// What a grain's arithmetic is scaled by, from the op and the frame: the
/// cells in pixels, the octaves' weights, the amplitudes and the six
/// streams (fine, coarse; the colour grain's a and b pairs).
pub(crate) struct GrainScale {
    pub(crate) cell: f64,
    pub(crate) coarse: f64,
    pub(crate) chroma_cell: f64,
    pub(crate) chroma_coarse: f64,
    pub(crate) wf: f32,
    pub(crate) wc: f32,
    pub(crate) amp: f32,
    pub(crate) camp: f32,
    pub(crate) streams: [u64; 6],
}

impl GrainScale {
    pub(crate) fn new(g: &Grain, window: &Window) -> GrainScale {
        let cell = g.size as f64 * window.shorter_side() as f64;
        let (wf, wc) = (1.0 - g.roughness, g.roughness);
        let norm = 1.0 / (wf * wf + wc * wc).sqrt();
        GrainScale {
            cell,
            coarse: cell * GRAIN_COARSE,
            chroma_cell: cell * g.chroma.size as f64,
            chroma_coarse: cell * g.chroma.size as f64 * GRAIN_COARSE,
            wf: wf * norm,
            wc: wc * norm,
            amp: g.amount * GRAIN_AMPLITUDE,
            camp: g.chroma.amount * GRAIN_AMPLITUDE,
            streams: [
                mix64(g.seed ^ 0x6772_6169_6e5f_6669), // "grain_fi"
                mix64(g.seed ^ 0x6772_6169_6e5f_636f), // "grain_co"
                mix64(g.seed ^ 0x6772_6169_6e5f_6166), // "grain_af"
                mix64(g.seed ^ 0x6772_6169_6e5f_6163), // "grain_ac"
                mix64(g.seed ^ 0x6772_6169_6e5f_6266), // "grain_bf"
                mix64(g.seed ^ 0x6772_6169_6e5f_6263), // "grain_bc"
            ],
        }
    }
}

/// A grain's report line (it reads nothing from the pixels).
pub(crate) fn grain_line(g: &Grain, window: &Window) -> String {
    let GrainScale {
        cell,
        coarse,
        chroma_cell,
        amp,
        camp,
        ..
    } = GrainScale::new(g, window);
    let colour = g.chroma.amount != 0.0;
    let response_line = match &g.response {
        GrainResponse::Midtones => "midtones 4l(1 − l)".to_string(),
        GrainResponse::Curve(c) => format!("a curve of {} points", c.points.len()),
    };
    let chroma_line = if colour {
        format!(
            "chroma {:.2} (σ ≈ {:.4} per axis at weight 1) on {:.2} px cells",
            g.chroma.amount,
            camp * GRAIN_NOISE_SIGMA,
            chroma_cell
        )
    } else {
        "chroma 0.00".to_string()
    };
    format!(
        "grain: amount {:.2} (σ ≈ {:.4} at weight 1), size {:.4} of {} px = {:.2} px cells, roughness {:.2} (coarse cells {:.2} px), response {response_line}, {chroma_line}, seed {}",
        g.amount,
        amp * GRAIN_NOISE_SIGMA,
        g.size,
        window.shorter_side(),
        cell,
        g.roughness,
        coarse,
        g.seed
    )
}

/// The colour grain's two axes in the stage's RGB: orthogonal unit vectors
/// with no luminance under `luma` (see [`grain`]).
pub(crate) fn chroma_axes(luma: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let unit = |v: [f64; 3]| {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if len > 0.0 {
            v.map(|x| x / len)
        } else {
            [0.0; 3]
        }
    };
    let l = luma.map(f64::from);
    let a = unit([1.0 - l[0], -l[0], -l[0]]);
    let beta = [-l[2], -l[2], 1.0 - l[2]];
    let dot = beta[0] * a[0] + beta[1] * a[1] + beta[2] * a[2];
    let b = unit([0, 1, 2].map(|k| beta[k] - dot * a[k]));
    (a.map(|x| x as f32), b.map(|x| x as f32))
}

/// One octave of value noise, remembering the last lattice cell it looked
/// up: neighbouring pixels share a cell, and the values are the same
/// whether they are remembered or recomputed.
struct Octave {
    stream: u64,
    cell: f64,
    at: Option<(i64, i64)>,
    corners: [f32; 4],
}

impl Octave {
    fn new(stream: u64, cell: f64) -> Self {
        Octave {
            stream,
            cell,
            at: None,
            corners: [0.0; 4],
        }
    }

    /// The noise at `(x, y)` in frame pixels.
    #[inline]
    fn at(&mut self, x: f64, y: f64) -> f32 {
        let (gx, gy) = (x / self.cell, y / self.cell);
        let (fx, fy) = (gx.floor(), gy.floor());
        let (i, j) = (fx as i64, fy as i64);
        if self.at != Some((i, j)) {
            self.corners = [
                lattice(self.stream, i, j),
                lattice(self.stream, i + 1, j),
                lattice(self.stream, i, j + 1),
                lattice(self.stream, i + 1, j + 1),
            ];
            self.at = Some((i, j));
        }
        let sx = fade((gx - fx) as f32);
        let sy = fade((gy - fy) as f32);
        let [v00, v10, v01, v11] = self.corners;
        let top = v00 + sx * (v10 - v00);
        let bottom = v01 + sx * (v11 - v01);
        top + sy * (bottom - top)
    }
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// The SplitMix64 finaliser.
#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The lattice value at `(i, j)`: `(2k + 1) / 2²³ − 1` for the hash's top 23
/// bits `k` — exact in `f32`, and `k ↔ 2²³ − 1 − k` maps it to its negative.
#[inline]
fn lattice(stream: u64, i: i64, j: i64) -> f32 {
    let h = mix64(
        stream
            ^ mix64(
                (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ (j as u64)
                        .wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
                        .rotate_left(31),
            ),
    );
    let k = (h >> 41) as f32;
    (2.0 * k + 1.0) * (1.0 / 8_388_608.0) - 1.0
}

// ── Colour grade ─────────────────────────────────────────────────────────────

/// Three-way colour grading. Returns the report line.
///
/// The ranges, on `l = clamp(L, 0, 1)` (in an HDR pipeline, the tone on
/// PQ's scale; see the module):
///
/// ```text
/// l_b = l^(2^−balance)                     balance moves every tone at once; 0 and 1 stay put
/// δ   = 0.05 + 0.28 × blending             the half-width of each crossover
/// w_s = 1 − smoothstep(1/3 − δ, 1/3 + δ, l_b)
/// w_h =     smoothstep(2/3 − δ, 2/3 + δ, l_b)
/// w_m = 1 − w_s − w_h                      never negative: w_h ≤ 1 − w_s for any δ
/// ```
///
/// Positive `balance` raises `l_b`, so more of the picture counts as
/// highlight and less as shadow (the crossovers, in `l`, move down to
/// `(1/3)^(2^balance)` and `(2/3)^(2^balance)`); negative does the opposite.
/// `blending` widens the overlap from a near-hard split to one where every
/// range reaches well into its neighbours.
///
/// Each wheel is a tint and a lift. The tint is the fully saturated colour
/// of its hue (HSV `(hue, 1, 1)`, hue 0 red, 120 green, 240 blue) with its
/// own luminance taken away and scaled to unit length, so it has **zero
/// luminance** in the stage's weights:
///
/// ```text
/// rgb   = hsv(hue, 1, 1);   y = Σ luma_i rgb_i;   τ = (rgb − y) / |rgb − y|
/// T     = saturation × 0.2 × τ             the wheel's tint
/// Λ     = luminance × 0.2                  the wheel's lift
/// v_c   = v_c + w_s (T_s,c + Λ_s) + w_m (T_m,c + Λ_m) + w_h (T_h,c + Λ_h)
///             + (T_g,c + Λ_g)              the global wheel at weight 1
/// ```
///
/// So `Σ luma_c ΔV_c = w_s Λ_s + w_m Λ_m + w_h Λ_h + Λ_g`: the tints never
/// move the stage's luminance (to rounding), and the lifts move nothing but
/// it. Both are additive, as the panel's are on display-referred values: a
/// tint on a near-black pixel can take a channel below zero, which is not
/// clamped here. On a single-channel image only the lifts apply (a tint is
/// refused at validation).
pub fn color_grade(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    c: &ColourGrade,
    luma: [f32; 3],
    tones: Option<&[f32]>,
    threads: usize,
) -> Result<String, PixlError> {
    if color_grade_is_identity(c) {
        return Ok("colour grade: every wheel at identity, nothing to do".to_string());
    }
    geometry("colour grade", buf, ch, window)?;
    let [shadows, midtones, highlights, global] = color_grade_wheels(c, ch, luma);
    let exponent = (-c.balance).exp2();
    let balance = c.balance;
    let delta = color_grade_delta(c);
    let [c1, c2] = GRADE_CROSSOVERS;

    crate::par::for_each_run(buf, ch, threads, |first, run| {
        for (k, px) in run.chunks_exact_mut(ch).enumerate() {
            let l = match tones {
                Some(t) => t[first + k],
                None => luminance(px, luma).clamp(0.0, 1.0),
            };
            let lb = if balance == 0.0 { l } else { l.powf(exponent) };
            let ws = 1.0 - smoothstep(c1 - delta, c1 + delta, lb);
            let wh = smoothstep(c2 - delta, c2 + delta, lb);
            let wm = 1.0 - ws - wh;
            for (i, v) in px.iter_mut().enumerate() {
                let d = ws * shadows[i] + wm * midtones[i] + wh * highlights[i] + global[i];
                // A zero offset adds nothing — and `x + 0` would turn
                // -0.0 into +0.0, breaking an unchanged sample's bits.
                if d != 0.0 {
                    *v += d;
                }
            }
        }
    });

    Ok(color_grade_line(c))
}

/// Each wheel of a colour grade as the offset it adds (shadows,
/// midtones, highlights, global): its tint (on three channels) plus its
/// lift.
pub(crate) fn color_grade_wheels(c: &ColourGrade, ch: usize, luma: [f32; 3]) -> [[f32; 3]; 4] {
    let wheel = |w: &Wheel| -> [f32; 3] {
        let lift = w.luminance * GRADE_LIFT;
        let tint = if ch == 3 && w.saturation != 0.0 {
            let t = hue_tint(w.hue, luma);
            let s = w.saturation * GRADE_TINT;
            [t[0] * s, t[1] * s, t[2] * s]
        } else {
            [0.0; 3]
        };
        [tint[0] + lift, tint[1] + lift, tint[2] + lift]
    };
    [&c.shadows, &c.midtones, &c.highlights, &c.global].map(wheel)
}

/// The half-width of a colour grade's crossovers.
pub(crate) fn color_grade_delta(c: &ColourGrade) -> f32 {
    GRADE_OVERLAP_MIN + GRADE_OVERLAP_RANGE * c.blending
}

/// A colour grade's report line (it reads nothing from the pixels).
pub(crate) fn color_grade_line(c: &ColourGrade) -> String {
    let idle = |w: &Wheel| w.saturation == 0.0 && w.luminance == 0.0;
    let exponent = (-c.balance).exp2();
    let delta = color_grade_delta(c);
    let [c1, c2] = GRADE_CROSSOVERS;
    let describe = |w: &Wheel| {
        if idle(w) {
            "—".to_string()
        } else {
            format!(
                "{:.0}° sat {:.2} lum {:+.2}",
                w.hue, w.saturation, w.luminance
            )
        }
    };
    format!(
        "colour grade: shadows {}, midtones {}, highlights {}, global {}; blending {:.2} (crossover ±{:.3}), balance {:+.2} (crossovers at l {:.3} and {:.3})",
        describe(&c.shadows),
        describe(&c.midtones),
        describe(&c.highlights),
        describe(&c.global),
        c.blending,
        delta,
        c.balance,
        c1.powf(1.0 / exponent),
        c2.powf(1.0 / exponent),
    )
}

/// Log wheels (E74), as [`LogWheels`] states them: per pixel, the stage's
/// luma `y` (unclamped), the shadows' and highlights' weights by
/// smoothstep about `low_range` and `high_range` (a step at `transition`
/// 0), and
///
/// ```text
/// Δ_c = offset_c + midtone_c + w_s (shadow_c − midtone_c) + w_h (highlight_c − midtone_c)
/// ```
///
/// added to each channel, a zero `Δ_c` skipped (so `−0.0` stays `−0.0`).
/// Pointwise and position-free, so a region and any thread count give the
/// same bits. Every wheel at zero returns before touching a sample.
pub fn log_wheels(
    buf: &mut [f32],
    ch: usize,
    w: &LogWheels,
    luma: [f32; 3],
    threads: usize,
) -> Result<String, PixlError> {
    let line = log_wheels_said(w);
    if w.is_identity() {
        return Ok(line);
    }
    if !(ch == 1 || ch == 3) || !buf.len().is_multiple_of(ch) {
        return Err(PixlError::grade(
            "log wheels",
            format!(
                "a buffer of {} samples is not whole {ch}-channel pixels",
                buf.len()
            ),
        ));
    }
    let [base, ds, dh] = log_wheels_offsets(w);
    let (lo, hi, t) = (w.low_range, w.high_range, w.transition);
    crate::par::for_each_run(buf, ch, threads, |_, run| {
        for px in run.chunks_exact_mut(ch) {
            let y = luminance(px, luma);
            // At t = 0 `smoothstep` is the step at the edge.
            let ws = 1.0 - smoothstep(lo - t, lo + t, y);
            let wh = smoothstep(hi - t, hi + t, y);
            for (c, v) in px.iter_mut().enumerate() {
                let d = base[c] + ws * ds[c] + wh * dh[c];
                if d != 0.0 {
                    *v += d;
                }
            }
        }
    });
    Ok(line)
}

/// [`log_wheels`]' report line, an op at its identity saying so.
pub(crate) fn log_wheels_said(w: &LogWheels) -> String {
    let line = log_wheels_line(w);
    if w.is_identity() {
        format!("{line}: every wheel at zero, nothing to do")
    } else {
        line
    }
}

/// Log wheels' per-channel offsets: the constant part (`offset +
/// midtone`) and the shadow's and highlight's differences from the
/// midtone, so equal wheels leave only the constant.
pub(crate) fn log_wheels_offsets(w: &LogWheels) -> [[f32; 3]; 3] {
    let rgb = |v: Rgb| [v.r, v.g, v.b];
    let (s, m, h, o) = (
        rgb(w.shadow),
        rgb(w.midtone),
        rgb(w.highlight),
        rgb(w.offset),
    );
    [
        std::array::from_fn(|c| o[c] + m[c]),
        std::array::from_fn(|c| s[c] - m[c]),
        std::array::from_fn(|c| h[c] - m[c]),
    ]
}

/// Log wheels' report line, before what the run adds.
pub(crate) fn log_wheels_line(w: &LogWheels) -> String {
    let describe = |v: Rgb| {
        if v.r == 0.0 && v.g == 0.0 && v.b == 0.0 {
            "—".to_string()
        } else {
            format!("({:+.4}, {:+.4}, {:+.4})", v.r, v.g, v.b)
        }
    };
    format!(
        "log wheels: shadow {}, midtone {}, highlight {}, offset {}; ranges at luma {:.4} and {:.4}, transition ±{:.4}",
        describe(w.shadow),
        describe(w.midtone),
        describe(w.highlight),
        describe(w.offset),
        w.low_range,
        w.high_range,
        w.transition
    )
}

/// Whether every wheel of a colour grade is at its identity.
pub(crate) fn color_grade_is_identity(c: &ColourGrade) -> bool {
    let idle = |w: &Wheel| w.saturation == 0.0 && w.luminance == 0.0;
    idle(&c.shadows) && idle(&c.midtones) && idle(&c.highlights) && idle(&c.global)
}

/// The zero-luminance unit tint of a hue in the stage's RGB.
fn hue_tint(hue: f32, luma: [f32; 3]) -> [f32; 3] {
    let h = hue.rem_euclid(360.0) / 60.0;
    let sector = h.floor();
    let f = h - sector;
    let rgb = match sector as u32 % 6 {
        0 => [1.0, f, 0.0],
        1 => [1.0 - f, 1.0, 0.0],
        2 => [0.0, 1.0, f],
        3 => [0.0, 1.0 - f, 1.0],
        4 => [f, 0.0, 1.0],
        _ => [1.0, 0.0, 1.0 - f],
    };
    let y = luma[0] * rgb[0] + luma[1] * rgb[1] + luma[2] * rgb[2];
    let t = [rgb[0] - y, rgb[1] - y, rgb[2] - y];
    let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    if len > 0.0 {
        [t[0] / len, t[1] / len, t[2] / len]
    } else {
        [0.0; 3]
    }
}

// ── Defringe ─────────────────────────────────────────────────────────────────

/// Purple and green fringes on edges pulled toward grey — the maths is
/// stated on [`Defringe`]. The one operation here that reads neighbours: the
/// edge weight is the gradient of the stage's luminance blurred at `σ`
/// (`crate::color::detail::edge_plane`), with `σ` a fraction of the
/// **frame's** shorter side, so a region with a margin of `⌈3σ⌉ + 1` pixels
/// gets exactly the full frame's values. A pixel whose weight is 0 is not
/// touched.
pub fn defringe(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    d: &Defringe,
    luma: [f32; 3],
    threads: usize,
) -> Result<String, PixlError> {
    if d.is_identity() {
        return Ok("defringe: amounts 0, nothing to do".to_string());
    }
    let w = geometry("defringe", buf, ch, window)?;
    if ch != 3 {
        return Err(PixlError::grade(
            "defringe",
            "a single-channel buffer has no fringe colour",
        ));
    }
    let h = window.height as usize;
    let sigma_px = d.edges.sigma_px(window.shorter_side());
    let l = crate::color::detail::luminance_plane(buf, ch, luma, w, threads);
    let edge =
        crate::color::detail::edge_plane(&l, w, h, sigma_px, d.edges.low, d.edges.high, threads);
    let (l, edge) = (&l, &edge);
    let hue_weight = |hue: f32, band: &crate::color::grade::KeyBand| {
        let dist = (hue - band.centre).rem_euclid(360.0);
        crate::color::grade_run::band_weight(dist.min(360.0 - dist), band)
    };
    let changed: u64 = crate::par::map_runs(buf, 3, threads, |first, run| {
        let mut changed = 0u64;
        for (k, px) in run.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let p = first + k;
            let e = edge[p];
            if e <= 0.0 {
                continue;
            }
            let (hue, s, v) = crate::color::grade_run::rgb_to_hsv(px);
            if s <= 0.0 || v <= 0.0 {
                continue;
            }
            let purple = d.purple.amount * hue_weight(hue, &d.purple.hue);
            let green = d.green.amount * hue_weight(hue, &d.green.hue);
            let amount = e * purple.max(green);
            if amount > 0.0 {
                crate::color::grade_run::scale_chroma(px, l[p], 1.0 - amount);
                changed += 1;
            }
        }
        changed
    })
    .into_iter()
    .sum();
    Ok(defringe_line(d, sigma_px, changed))
}

pub(crate) fn defringe_line(d: &Defringe, sigma_px: f32, changed: u64) -> String {
    format!(
        "defringe: purple {:.0}° ±{:.0}° soft {:.0}° amount {:.2}, green {:.0}° ±{:.0}° soft {:.0}° amount {:.2}, edges σ {:.4} ({sigma_px:.2} px) steps {:.3}–{:.3}; {changed} pixel(s) changed",
        d.purple.hue.centre,
        d.purple.hue.width / 2.0,
        d.purple.hue.softness,
        d.purple.amount,
        d.green.hue.centre,
        d.green.hue.width / 2.0,
        d.green.hue.softness,
        d.green.amount,
        d.edges.sigma,
        d.edges.low,
        d.edges.high
    )
}

// ── Shared pieces ────────────────────────────────────────────────────────────

/// The buffer's width, after checking it is the window's size.
fn geometry(stage: &str, buf: &[f32], ch: usize, window: &Window) -> Result<usize, PixlError> {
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
    Ok(w)
}

#[inline]
fn luminance(px: &[f32], luma: [f32; 3]) -> f32 {
    if px.len() == 1 {
        px[0]
    } else {
        luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2]
    }
}

#[inline]
pub(crate) fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    if hi <= lo {
        return if x >= lo { 1.0 } else { 0.0 };
    }
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::mask::{MaskBounds, Point};

    const REC2020: [f32; 3] = [0.2627, 0.6780, 0.0593];

    /// Defringe on a vertical step from dark neutral to purple: beside the
    /// step the edge weight is 1, so the chroma goes by `amount` about the
    /// pixel's own luminance, `L + (1 − a)(v − L)`; past the blur's reach
    /// (and on the neutral side, which has no hue) no bit moves.
    #[test]
    fn defringe_takes_amount_of_the_chroma_beside_an_edge() {
        use crate::color::grade::{FringeBand, KeyBand};
        use crate::color::mask::EdgeKey;
        let (w, h) = (32usize, 32usize);
        let (dark, purple) = ([0.05f32; 3], [0.9f32, 0.2, 0.9]);
        let input: Vec<f32> = (0..w * h)
            .flat_map(|i| if i % w < 16 { dark } else { purple })
            .collect();
        let band = |centre, amount| FringeBand {
            hue: KeyBand {
                centre,
                width: 40.0,
                softness: 10.0,
            },
            amount,
        };
        let d = Defringe {
            purple: band(300.0, 0.6),
            green: band(120.0, 0.0),
            edges: EdgeKey {
                sigma: 0.03,
                low: 0.0,
                high: 0.001,
            },
        };
        let mut got = input.clone();
        let window = Window::full(w as u32, h as u32);
        defringe(&mut got, 3, &window, &d, REC2020, 1).unwrap();
        let l: f64 = REC2020
            .iter()
            .zip(purple)
            .map(|(&k, v)| f64::from(k) * f64::from(v))
            .sum();
        for y in 0..h {
            let at = |x: usize| (y * w + x) * 3..(y * w + x) * 3 + 3;
            for (g, v) in got[at(16)].iter().zip(purple) {
                let want = l + 0.4 * (f64::from(v) - l);
                assert!((f64::from(*g) - want).abs() < 1e-6, "{y}: {g} vs {want}");
            }
            for x in [0, 15, 28] {
                assert_eq!(bits(&got[at(x)]), bits(&input[at(x)]), "{x},{y}");
            }
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn ramp(w: usize, h: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let l = x as f32 / (w - 1) as f32;
                out.extend_from_slice(&[l, 0.9 * l + 0.05 * (y % 3) as f32, 0.8 * l + 0.1]);
            }
        }
        out
    }

    fn vignette_op() -> Vignette {
        Vignette {
            amount: -0.7,
            midpoint: 0.3,
            roundness: -0.4,
            feather: 0.5,
            style: VignetteStyle::Exposure { highlights: 0.4 },
            centre: Point { x: 0.45, y: 0.55 },
            half_size: Point { x: 0.5, y: 0.45 },
            rotation_degrees: 7.0,
        }
    }

    #[test]
    fn colour_grade_keeps_a_zero_offset_samples_bits() {
        // A black pixel takes only the shadows wheel (idle here); that
        // channel's offset is 0, and -0.0 + 0 must not come back +0.0.
        // The highlights wheel is live so the op does not early-return.
        let idle = Wheel {
            hue: 0.0,
            saturation: 0.0,
            luminance: 0.0,
        };
        let live = Wheel {
            hue: 0.0,
            saturation: 0.0,
            luminance: 0.5,
        };
        let c = ColourGrade {
            shadows: idle,
            midtones: idle,
            highlights: live,
            global: idle,
            blending: 0.5,
            balance: 0.0,
            smoothing: None,
        };
        let mut buf = vec![-0.0f32; 3];
        color_grade(&mut buf, 3, &Window::full(1, 1), &c, REC2020, None, 1).unwrap();
        assert_eq!(bits(&buf), vec![(-0.0f32).to_bits(); 3]);
    }

    /// Colour priority (E24): a darkening is `Exposure { highlights: 0 }`'s
    /// bits; a lightening scales every channel alike and stops the largest
    /// at white, leaves a colour at or past white alone, and lightens a
    /// dark one as the plain gain does.
    #[test]
    fn colour_priority_keeps_hue_and_stops_a_lightening_at_white() {
        let (w, h) = (40usize, 30usize);
        let window = Window::full(w as u32, h as u32);
        let mut source = ramp(w, h);
        // A bright colour, a colour past white and a dark one in a corner.
        source[..3].copy_from_slice(&[0.9, 0.6, 0.3]);
        source[3..6].copy_from_slice(&[1.4, 0.8, 0.2]);
        source[6..9].copy_from_slice(&[0.05, 0.04, 0.02]);
        let with = |style: VignetteStyle, amount: f32| Vignette {
            amount,
            style,
            ..vignette_op()
        };
        for threads in [1, 4] {
            let mut a = source.clone();
            let mut b = source.clone();
            vignette(
                &mut a,
                3,
                &window,
                &with(VignetteStyle::ColourPriority, -0.6),
                REC2020,
                None,
                threads,
            )
            .unwrap();
            vignette(
                &mut b,
                3,
                &window,
                &with(VignetteStyle::Exposure { highlights: 0.0 }, -0.6),
                REC2020,
                None,
                threads,
            )
            .unwrap();
            assert_eq!(bits(&a), bits(&b));
        }
        let mut lit = source.clone();
        let mut plain = source.clone();
        let line = vignette(
            &mut lit,
            3,
            &window,
            &with(VignetteStyle::ColourPriority, 0.9),
            REC2020,
            None,
            2,
        )
        .unwrap();
        assert!(
            line.contains("colour priority") && line.contains("held at white"),
            "{line}"
        );
        vignette(
            &mut plain,
            3,
            &window,
            &with(VignetteStyle::Exposure { highlights: 0.0 }, 0.9),
            REC2020,
            None,
            2,
        )
        .unwrap();
        // The bright corner: its largest channel stops at white, its ratios kept.
        assert!(plain[0] > 1.0, "{:?}", &plain[..3]);
        assert!((lit[0] - 1.0).abs() < 1e-6, "{:?}", &lit[..3]);
        assert!((lit[1] / lit[0] - 0.6 / 0.9).abs() < 1e-5);
        assert!((lit[2] / lit[0] - 0.3 / 0.9).abs() < 1e-5);
        // Past white: untouched.
        assert_eq!(bits(&lit[3..6]), bits(&source[3..6]));
        // Dark: the plain gain.
        assert_eq!(bits(&lit[6..9]), bits(&plain[6..9]));
        // Nothing leaves 0..=1 that was inside it.
        for (o, i) in lit.iter().zip(&source) {
            if *i <= 1.0 {
                assert!(*o <= 1.0 + 1e-6, "{i} → {o}");
            }
        }
        // Amount 0: the identity.
        let mut same = source.clone();
        vignette(
            &mut same,
            3,
            &window,
            &with(VignetteStyle::ColourPriority, 0.0),
            REC2020,
            None,
            2,
        )
        .unwrap();
        assert_eq!(bits(&same), bits(&source));
    }

    #[test]
    fn a_paint_overlay_reaches_black_or_white_and_leaves_its_centre_alone() {
        let (w, h) = (48usize, 32usize);
        let window = Window::full(w as u32, h as u32);
        let source = ramp(w, h);
        let paint = |amount: f32| Vignette {
            amount,
            midpoint: 0.5,
            roundness: 0.0,
            feather: 0.0,
            style: VignetteStyle::PaintOverlay,
            centre: Point { x: 0.5, y: 0.5 },
            half_size: Point { x: 0.5, y: 0.5 },
            rotation_degrees: 0.0,
        };
        for (amount, target) in [(-1.0f32, 0.0f32), (1.0, 1.0)] {
            let mut buf = source.clone();
            let line = vignette(&mut buf, 3, &window, &paint(amount), REC2020, None, 3).unwrap();
            assert!(line.contains("paint overlay"), "{line}");
            // The corners are past the midpoint: at full strength and ±1
            // they are exactly the target.
            for corner in [0, w - 1, (h - 1) * w, h * w - 1] {
                assert_eq!(&buf[corner * 3..corner * 3 + 3], &[target; 3], "{amount}");
            }
            // The centre is inside it, and bit-identical.
            let c = (h / 2) * w + w / 2;
            assert_eq!(
                bits(&buf[c * 3..c * 3 + 3]),
                bits(&source[c * 3..c * 3 + 3])
            );
        }
        // Half strength mixes halfway.
        let mut buf = source.clone();
        vignette(&mut buf, 3, &window, &paint(-0.5), REC2020, None, 1).unwrap();
        assert!((buf[0] - 0.5 * source[0]).abs() < 1e-6);
    }

    fn grain_op() -> Grain {
        Grain {
            amount: 0.6,
            size: 0.01,
            roughness: 0.4,
            seed: 42,
            response: GrainResponse::Midtones,
            chroma: crate::color::grade::ChromaGrain::NONE,
        }
    }

    fn grade_op() -> ColourGrade {
        ColourGrade {
            shadows: Wheel {
                hue: 220.0,
                saturation: 0.5,
                luminance: 0.1,
            },
            midtones: Wheel {
                hue: 30.0,
                saturation: 0.2,
                luminance: 0.0,
            },
            highlights: Wheel {
                hue: 50.0,
                saturation: 0.4,
                luminance: -0.1,
            },
            global: Wheel {
                hue: 300.0,
                saturation: 0.1,
                luminance: 0.05,
            },
            blending: 0.5,
            balance: 0.3,
            smoothing: None,
        }
    }

    /// Run every effect over `buf` in `window`.
    fn all(buf: &mut [f32], window: &Window, threads: usize) -> Vec<String> {
        vec![
            vignette(buf, 3, window, &vignette_op(), REC2020, None, threads).unwrap(),
            grain(buf, 3, window, &grain_op(), REC2020, None, threads).unwrap(),
            grain(buf, 3, window, &film_grain(), REC2020, None, threads).unwrap(),
            color_grade(buf, 3, window, &grade_op(), REC2020, None, threads).unwrap(),
        ]
    }

    /// E43: a colour grain on a stated curve.
    fn film_grain() -> Grain {
        Grain {
            amount: 0.4,
            size: 0.008,
            roughness: 0.6,
            seed: 7,
            response: GrainResponse::Curve(crate::color::grade::Curve {
                points: vec![
                    crate::color::grade::CurvePoint { x: 0.0, y: 1.5 },
                    crate::color::grade::CurvePoint { x: 0.4, y: 1.0 },
                    crate::color::grade::CurvePoint { x: 1.0, y: 0.2 },
                ],
            }),
            chroma: crate::color::grade::ChromaGrain {
                amount: 0.7,
                size: 2.5,
            },
        }
    }

    /// 0.20.0's grain, transcribed: the loop as it stood before E43.
    fn grain_0_20(buf: &mut [f32], window: &Window, g: &Grain, luma: [f32; 3]) {
        let w = window.width as usize;
        let cell = g.size as f64 * window.shorter_side() as f64;
        let coarse = cell * GRAIN_COARSE;
        let (wf, wc) = (1.0 - g.roughness, g.roughness);
        let norm = 1.0 / (wf * wf + wc * wc).sqrt();
        let (wf, wc) = (wf * norm, wc * norm);
        let amp = g.amount * GRAIN_AMPLITUDE;
        let mut fine = Octave::new(mix64(g.seed ^ 0x6772_6169_6e5f_6669), cell);
        let mut rough = Octave::new(mix64(g.seed ^ 0x6772_6169_6e5f_636f), coarse);
        for (p, px) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let x = (window.x as usize + p % w) as f64 + 0.5;
            let y = (window.y as usize + p / w) as f64 + 0.5;
            let mut n = 0.0f32;
            if wf > 0.0 {
                n += wf * fine.at(x, y);
            }
            if wc > 0.0 {
                n += wc * rough.at(x, y);
            }
            let l = luminance(px, luma).clamp(0.0, 1.0);
            let d = amp * n * (4.0 * l * (1.0 - l));
            if d != 0.0 {
                for c in px.iter_mut() {
                    *c += d;
                }
            }
        }
    }

    /// E43: `response: Midtones` and no colour grain is 0.20.0's grain, bit
    /// for bit, at any thread count.
    #[test]
    fn the_midtone_grain_without_colour_is_0_20s_to_the_bit() {
        let (w, h) = (257, 190);
        let src = ramp(w, h);
        let window = Window::full(w as u32, h as u32);
        let g = grain_op();
        let mut want = src.clone();
        grain_0_20(&mut want, &window, &g, REC2020);
        assert_ne!(bits(&want), bits(&src));
        for threads in [1, 3, 8] {
            let mut got = src.clone();
            grain(&mut got, 3, &window, &g, REC2020, None, threads).unwrap();
            assert_eq!(bits(&got), bits(&want), "threads {threads}");
        }
    }

    /// E43: the colour grain adds no luminance, its two axes are
    /// orthogonal unit vectors, and each channel's spread is the stated
    /// `amount × 0.1 × 0.452 × √(a_c² + b_c²)` on mid grey.
    #[test]
    fn the_colour_grain_carries_no_luminance_and_has_the_stated_spread() {
        let (a, b) = chroma_axes(REC2020);
        let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        assert!(dot(a, REC2020).abs() < 1e-6 && dot(b, REC2020).abs() < 1e-6);
        assert!(dot(a, b).abs() < 1e-6);
        assert!((dot(a, a) - 1.0).abs() < 1e-6 && (dot(b, b) - 1.0).abs() < 1e-6);

        let (w, h) = (600u32, 600u32);
        let mut flat = vec![0.5f32; (w * h * 3) as usize];
        let g = Grain {
            amount: 0.0,
            roughness: 0.0,
            chroma: crate::color::grade::ChromaGrain {
                amount: 1.0,
                size: 1.0,
            },
            ..grain_op()
        };
        let line = grain(&mut flat, 3, &Window::full(w, h), &g, REC2020, None, 4).unwrap();
        assert!(line.contains("chroma 1.00"), "{line}");
        let mut sq = [0f64; 3];
        for px in flat.as_chunks::<3>().0 {
            let y = REC2020[0] * px[0] + REC2020[1] * px[1] + REC2020[2] * px[2];
            assert!((y - 0.5).abs() < 2e-6, "luminance moved: {y}");
            for c in 0..3 {
                sq[c] += ((px[c] - 0.5) as f64).powi(2);
            }
        }
        let n = (w * h) as f64;
        for c in 0..3 {
            let sd = (sq[c] / n).sqrt();
            let want = (GRAIN_AMPLITUDE * GRAIN_NOISE_SIGMA) as f64
                * ((a[c] * a[c] + b[c] * b[c]) as f64).sqrt();
            assert!(
                (sd / want - 1.0).abs() < 0.1,
                "channel {c}: σ {sd} vs {want}"
            );
        }
    }

    /// E43: a flat curve at 1 gives the same spread in the shadows as at
    /// mid grey, where the midtone response fades it out.
    #[test]
    fn a_flat_response_is_one_strength_at_every_tone() {
        let flat_curve = GrainResponse::Curve(crate::color::grade::Curve {
            points: vec![
                crate::color::grade::CurvePoint { x: 0.0, y: 1.0 },
                crate::color::grade::CurvePoint { x: 1.0, y: 1.0 },
            ],
        });
        let (w, h) = (500u32, 500u32);
        let spread = |level: f32, response: GrainResponse| {
            let mut buf = vec![level; (w * h * 3) as usize];
            let g = Grain {
                amount: 1.0,
                roughness: 0.0,
                response,
                ..grain_op()
            };
            grain(&mut buf, 3, &Window::full(w, h), &g, REC2020, None, 2).unwrap();
            let d: Vec<f64> = buf
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| (p[0] - level) as f64)
                .collect();
            (d.iter().map(|v| v * v).sum::<f64>() / d.len() as f64).sqrt()
        };
        let (dark, mid) = (spread(0.1, flat_curve.clone()), spread(0.5, flat_curve));
        assert!((dark / mid - 1.0).abs() < 1e-3, "{dark} vs {mid}");
        let want = (GRAIN_AMPLITUDE * GRAIN_NOISE_SIGMA) as f64;
        assert!((mid / want - 1.0).abs() < 0.1, "{mid} vs {want}");
        // The midtone response at 0.1 is 4 × 0.1 × 0.9 = 0.36 of it.
        let midtone = spread(0.1, GrainResponse::Midtones);
        assert!((midtone / dark - 0.36).abs() < 1e-3, "{midtone} vs {dark}");
    }

    #[test]
    fn every_effect_is_bit_identical_whatever_the_thread_count() {
        let (w, h) = (300, 200);
        let src = ramp(w, h);
        let window = Window::full(w as u32, h as u32);
        let mut one = src.clone();
        let lines = all(&mut one, &window, 1);
        for threads in [2, 7, 16] {
            let mut many = src.clone();
            assert_eq!(all(&mut many, &window, threads), lines);
            assert_eq!(bits(&many), bits(&one), "threads {threads}");
        }
        assert_ne!(bits(&one), bits(&src));
    }

    #[test]
    fn a_sub_window_gets_exactly_the_values_the_full_frame_gets() {
        let (w, h) = (240, 160);
        let src = ramp(w, h);
        let full = Window::full(w as u32, h as u32);
        let mut whole = src.clone();
        all(&mut whole, &full, 3);

        let rect = MaskBounds {
            x: 37,
            y: 51,
            width: 101,
            height: 64,
        };
        let mut part = Vec::new();
        for y in rect.y..rect.y + rect.height {
            let start = (y as usize * w + rect.x as usize) * 3;
            part.extend_from_slice(&src[start..start + rect.width as usize * 3]);
        }
        all(&mut part, &full.sub(rect), 3);
        for y in 0..rect.height as usize {
            let start = ((rect.y as usize + y) * w + rect.x as usize) * 3;
            let row = rect.width as usize * 3;
            assert_eq!(
                bits(&part[y * row..(y + 1) * row]),
                bits(&whole[start..start + row]),
                "row {y}"
            );
        }
    }

    #[test]
    fn the_lattice_is_symmetric_and_the_fade_is_smooth() {
        assert_eq!(fade(0.0), 0.0);
        assert_eq!(fade(1.0), 1.0);
        assert!((fade(0.5) - 0.5).abs() < 1e-7);
        let mut sum = 0f64;
        let mut sq = 0f64;
        let n = 200_000;
        for i in 0..n {
            let v = lattice(7, i, i / 3) as f64;
            assert!(v > -1.0 && v < 1.0);
            sum += v;
            sq += v * v;
        }
        let mean = sum / n as f64;
        let sd = (sq / n as f64 - mean * mean).sqrt();
        assert!(mean.abs() < 0.01, "lattice mean {mean}");
        assert!((sd - 1.0 / 3f64.sqrt()).abs() < 0.01, "lattice sd {sd}");
    }

    #[test]
    fn the_noise_has_the_stated_spread_at_every_roughness() {
        // σ is on the report line and in the docs; hold it to that.
        for roughness in [0.0f32, 0.5, 1.0] {
            let (wf, wc) = (1.0 - roughness, roughness);
            let norm = 1.0 / (wf * wf + wc * wc).sqrt();
            let mut fine = Octave::new(mix64(1), 3.0);
            let mut coarse = Octave::new(mix64(2), 7.5);
            let mut sum = 0f64;
            let mut sq = 0f64;
            let (w, h) = (600, 600);
            for y in 0..h {
                for x in 0..w {
                    let (x, y) = (x as f64 + 0.5, y as f64 + 0.5);
                    let n = norm * (wf * fine.at(x, y) + wc * coarse.at(x, y));
                    sum += n as f64;
                    sq += (n * n) as f64;
                }
            }
            let count = (w * h) as f64;
            let mean = sum / count;
            let sd = (sq / count - mean * mean).sqrt();
            assert!(mean.abs() < 0.03, "roughness {roughness}: mean {mean}");
            assert!(
                (sd - GRAIN_NOISE_SIGMA as f64).abs() < 0.03,
                "roughness {roughness}: σ {sd}"
            );
        }
    }

    #[test]
    fn a_tint_has_no_luminance_and_every_hue_has_one() {
        for hue in (0..360).step_by(15) {
            let t = hue_tint(hue as f32, REC2020);
            let y = REC2020[0] * t[0] + REC2020[1] * t[1] + REC2020[2] * t[2];
            assert!(y.abs() < 1e-6, "hue {hue}: luminance {y}");
            let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5);
        }
        // Red points at red, blue at blue.
        assert!(hue_tint(0.0, REC2020)[0] > 0.5);
        assert!(hue_tint(240.0, REC2020)[2] > 0.5);
    }

    #[test]
    fn a_circle_is_round_in_pixels_on_a_wide_frame() {
        let window = Window::full(400, 200);
        let v = Vignette {
            roundness: 1.0,
            centre: Point { x: 0.5, y: 0.5 },
            half_size: Point { x: 0.5, y: 0.5 },
            rotation_degrees: 0.0,
            ..vignette_op()
        };
        let shape = VignetteShape::new(&v, &window);
        // 60 px right of the centre and 60 px below it are the same distance.
        let right = shape.falloff(200 + 59, 99);
        let below = shape.falloff(199, 100 + 59);
        assert!((right - below).abs() < 1e-6, "{right} vs {below}");
    }

    // ── Log wheels (E74) ──────────────────────────────────────────────────

    const AP1: [f32; 3] = [0.272_228_7, 0.674_081_8, 0.053_689_52];

    fn rgb(r: f32, g: f32, b: f32) -> Rgb {
        Rgb { r, g, b }
    }

    fn wheels(shadow: Rgb, midtone: Rgb, highlight: Rgb, offset: Rgb) -> LogWheels {
        LogWheels {
            shadow,
            midtone,
            highlight,
            offset,
            low_range: 0.333,
            high_range: 0.55,
            transition: 0.05,
            smoothing: None,
        }
    }

    /// ACEScct-like values: 0.07 (black) to 0.7 (a bright highlight), and a
    /// signed zero to see that nothing touches it.
    fn log_ramp() -> Vec<f32> {
        let mut out = ramp(64, 9)
            .iter()
            .map(|v| 0.07 + 0.63 * v)
            .collect::<Vec<_>>();
        out[1] = -0.0;
        out
    }

    #[test]
    fn log_wheels_at_zero_touch_no_sample() {
        let src = log_ramp();
        let mut buf = src.clone();
        let w = wheels(Rgb::ZERO, Rgb::ZERO, Rgb::ZERO, Rgb::ZERO);
        let line = log_wheels(&mut buf, 3, &w, AP1, 3).unwrap();
        assert_eq!(bits(&buf), bits(&src));
        assert!(line.contains("nothing to do"), "{line}");
        // A zero channel of a non-zero wheel is skipped too: −0.0 stays.
        let mut buf = src.clone();
        let w = wheels(Rgb::ZERO, Rgb::ZERO, Rgb::ZERO, rgb(0.01, 0.0, 0.0));
        log_wheels(&mut buf, 3, &w, AP1, 3).unwrap();
        assert_eq!(buf[1].to_bits(), (-0.0f32).to_bits());
        for (a, b) in buf.as_chunks::<3>().0.iter().zip(src.as_chunks::<3>().0) {
            assert_eq!(a[0], b[0] + 0.01);
            assert_eq!(
                (a[1].to_bits(), a[2].to_bits()),
                (b[1].to_bits(), b[2].to_bits())
            );
        }
    }

    #[test]
    fn equal_wheels_are_an_offset_bit_for_bit() {
        let k = rgb(0.012, -0.007, 0.0031);
        let src = log_ramp();
        let mut by_wheels = src.clone();
        log_wheels(&mut by_wheels, 3, &wheels(k, k, k, Rgb::ZERO), AP1, 2).unwrap();
        let mut by_offset = src.clone();
        log_wheels(
            &mut by_offset,
            3,
            &wheels(Rgb::ZERO, Rgb::ZERO, Rgb::ZERO, k),
            AP1,
            5,
        )
        .unwrap();
        assert_eq!(bits(&by_wheels), bits(&by_offset));
        assert_ne!(bits(&by_wheels), bits(&src));
    }

    #[test]
    fn a_shadow_wheel_leaves_what_is_above_its_range_alone() {
        let w = wheels(rgb(0.03, -0.02, 0.01), Rgb::ZERO, Rgb::ZERO, Rgb::ZERO);
        let src = log_ramp();
        let mut buf = src.clone();
        log_wheels(&mut buf, 3, &w, AP1, 4).unwrap();
        let (mut above, mut below) = (0, 0);
        for (a, b) in buf.as_chunks::<3>().0.iter().zip(src.as_chunks::<3>().0) {
            let y = luminance(b, AP1);
            if y >= w.low_range + w.transition {
                assert_eq!(bits(a), bits(b), "y {y}");
                above += 1;
            } else if y <= w.low_range - w.transition {
                // Wholly shadow: the wheel as stated.
                assert_eq!(a[0], b[0] + 0.03);
                below += 1;
            }
        }
        assert!(above > 0 && below > 0, "{above} {below}");
    }

    #[test]
    fn the_weights_are_a_partition_of_unity() {
        // Each wheel alone moves a pixel by its weight; the three weights
        // sum to 1 at every tone, so no tone is moved twice or missed.
        let k = 0.02f32;
        let src = log_ramp();
        let z = Rgb::ZERO;
        let kk = rgb(k, k, k);
        let delta = |w: LogWheels| -> Vec<f32> {
            let mut b = src.clone();
            log_wheels(&mut b, 3, &w, AP1, 1).unwrap();
            b.iter().zip(&src).map(|(a, s)| a - s).collect()
        };
        let (ds, dm, dh) = (
            delta(wheels(kk, z, z, z)),
            delta(wheels(z, kk, z, z)),
            delta(wheels(z, z, kk, z)),
        );
        let mut middle = 0;
        for i in 0..src.len() {
            let total = ds[i] + dm[i] + dh[i];
            assert!((total - k).abs() < 1e-6, "{i}: {total}");
            middle += usize::from(dm[i] > 0.0 && ds[i] > 0.0);
        }
        assert!(middle > 0, "the ramp crosses a handover");
    }

    #[test]
    fn a_hard_step_at_zero_transition() {
        let mut w = wheels(rgb(0.1, 0.1, 0.1), Rgb::ZERO, Rgb::ZERO, Rgb::ZERO);
        w.transition = 0.0;
        let mut px = [0.3329f32, 0.333, 0.3331];
        log_wheels(&mut px, 1, &w, AP1, 1).unwrap();
        assert_eq!(px, [0.3329 + 0.1, 0.333, 0.3331]);
    }

    #[test]
    fn log_wheels_are_the_same_at_any_thread_count() {
        let w = wheels(
            rgb(0.02, -0.01, 0.03),
            rgb(-0.004, 0.006, 0.0),
            rgb(0.01, 0.01, -0.02),
            rgb(0.001, 0.0, -0.001),
        );
        let src = log_ramp();
        let at = |threads| {
            let mut b = src.clone();
            log_wheels(&mut b, 3, &w, AP1, threads).unwrap();
            bits(&b)
        };
        assert_eq!(at(1), at(7));
    }
}
