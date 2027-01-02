//! Animation data as pure functions: graph-editor Bézier curves over
//! [`Time`], per-character weights, trim paths and path morphing.
//!
//! Adapted, in PIXL's explicit-field idiom, from storytold/effectcraft:
//!
//! - `crates/keyframe` (`lib.rs` there: per-key temporal Bézier easing with
//!   speed/influence handles, roving and auto-Bézier keys, and the
//!   bracketed Newton/bisection solve for `x(u) = t`) — here a curve is
//!   stated directly in graph-editor space: each [`BezierKey`] carries its
//!   in/out handles as `(dt_seconds, dvalue)` offsets from the key, and
//!   [`BezierCurve::sample`] solves the cubic exactly as that crate does.
//!   effectcraft's speed/influence parameterisation is *not* carried: PIXL
//!   states the handles themselves, and [`from_track`] derives them from a
//!   [`Track`]'s easing (stated approximation there).
//! - `crates/text/src/selectors.rs` (Range selector weights over characters,
//!   with a soft-edged band) — here [`char_weights`] is the one stated band
//!   formula, which the `TextAnimator` node applies per character.
//! - `crates/path/src/interp.rs` (de Casteljau vertex insertion and
//!   in-betweening of two paths) — here [`morph_paths`] is the strict 1:1
//!   case: same counts or a refusal by field, no correspondence search.
//!
//! PIXL's differences, stated rather than inherited:
//!
//! - Everything is a pure function of its stated arguments returning a new
//!   value; nothing owns a clock, a graph editor, or mutable curve state.
//! - A curve is validated strictly ([`BezierCurve::validate`]): increasing
//!   times, finite samples, and handle `dt`s inside their segments, so the
//!   `x(u)` solve is monotone by construction. [`BezierCurve::sample`] on an
//!   unvalidated curve still answers (bracketed solve), but the contract is
//!   the validated one.
//! - [`trim_path`] reuses `document`'s own crate-private flattening (the
//!   rule the renderer paints: each cubic subdivided
//!   `clamp(ceil(control-polygon-length / 2px), 1, 64)` times), so a trim
//!   cuts exactly the outline a render would paint. Output knots are
//!   corners (handles equal anchors): a trimmed path is a polyline.

use std::borrow::Cow;

use crate::document::{Flat, Knot, Subpath, VectorPath, flatten, validate_path};
use crate::error::PixlError;
use crate::video::{Easing, Keyframe, Lerp, Time, Track};

fn invalid(field: impl std::fmt::Display, detail: impl std::fmt::Display) -> PixlError {
    PixlError::invalid(&field.to_string(), detail)
}

fn finite(field: impl std::fmt::Display, v: f64) -> Result<(), PixlError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(invalid(field, format!("must be finite, got {v}")))
    }
}

fn finite32(field: impl std::fmt::Display, v: f32) -> Result<(), PixlError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(invalid(field, format!("must be finite, got {v}")))
    }
}

/// [`Lerp`] for `f64`, which `video` does not provide (it implements the
/// trait for the `f32` shapes a timeline animates). [`BezierCurve`] is the
/// `f64` graph-editor curve, so a `Track<f64>` is what [`from_track`] and
/// [`to_track`] convert; the interpolation is the same one rounding PixlRGB
/// values never take — an `f64` midpoint, stated here once.
impl Lerp for f64 {
    fn lerp(a: f64, b: f64, u: f32) -> f64 {
        a + (b - a) * f64::from(u)
    }
}

// ── Bézier keyframe curves (graph editor) ────────────────────────────────────

/// One key of a [`BezierCurve`]: a value at a time, with graph-editor
/// handles stated as offsets `(dt_seconds, dvalue)` from the key itself —
/// the in-handle points back toward the previous key (`dt <= 0` in a
/// validated curve), the out-handle forward (`dt >= 0`). The first key's
/// in-handle and the last key's out-handle take no part in any segment;
/// they are still stated (and must be finite), never defaulted.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BezierKey {
    /// When the key sits, on the curve's clock.
    pub at: Time,
    /// The value at that time, in the unit of what the curve drives.
    pub value: f64,
    /// `(seconds, value)` offset from the key to its handle towards the
    /// previous key; the seconds are 0 or less.
    pub in_handle: (f64, f64),
    /// `(seconds, value)` offset from the key to its handle towards the next
    /// key; the seconds are 0 or more.
    pub out_handle: (f64, f64),
}

/// A scalar animation curve in graph-editor space: strictly increasing
/// keys ([`BezierCurve::validate`]), sampled by [`BezierCurve::sample`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BezierCurve {
    /// At least one, strictly increasing in time.
    pub keys: Vec<BezierKey>,
}

/// The velocity a curve reports where `dx/du` vanishes is clamped to this
/// magnitude (units per second): [`BezierCurve::velocity`] never returns a
/// non-finite number.
const MAX_VELOCITY: f64 = 1e30;

/// Cubic Bézier evaluation (Bernstein form), as in effectcraft's
/// `crates/keyframe`.
pub(crate) fn bez(p0: f64, p1: f64, p2: f64, p3: f64, u: f64) -> f64 {
    let v = 1.0 - u;
    v * v * v * p0 + 3.0 * v * v * u * p1 + 3.0 * v * u * u * p2 + u * u * u * p3
}

fn bez_d(p0: f64, p1: f64, p2: f64, p3: f64, u: f64) -> f64 {
    let v = 1.0 - u;
    3.0 * v * v * (p1 - p0) + 6.0 * v * u * (p2 - p1) + 3.0 * u * u * (p3 - p2)
}

/// Solve `bez(x0..x3, u) = x` for `u` in `0..=1`: Newton steps kept inside a
/// bisection bracket (the effectcraft `solve_u` strategy), so a monotone
/// `x` always converges and a non-monotone one still returns a bracketed
/// answer rather than leaving the bracket.
pub(crate) fn solve_u(x0: f64, x1: f64, x2: f64, x3: f64, x: f64) -> f64 {
    if x <= x0.min(x3) {
        return if x0 <= x3 { 0.0 } else { 1.0 };
    }
    if x >= x0.max(x3) {
        return if x0 <= x3 { 1.0 } else { 0.0 };
    }
    let span = (x3 - x0).abs().max(f64::MIN_POSITIVE);
    let mut u = ((x - x0) / (x3 - x0)).clamp(0.0, 1.0);
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..64 {
        let f = bez(x0, x1, x2, x3, u) - x;
        if f.abs() <= 1e-12 * span {
            return u;
        }
        if (f < 0.0) == (x3 >= x0) {
            lo = u;
        } else {
            hi = u;
        }
        let d = bez_d(x0, x1, x2, x3, u);
        let next = if d.abs() > 1e-15 { u - f / d } else { f64::NAN };
        u = if next.is_finite() && next > lo && next < hi {
            next
        } else {
            (lo + hi) * 0.5
        };
        if hi - lo <= 1e-15 {
            break;
        }
    }
    u
}

impl BezierCurve {
    /// Segment `i`'s control points in `(seconds, value)` space:
    /// `P0 = key_i`, `P1 = key_i + out_handle`, `P2 = key_{i+1} + in_handle`,
    /// `P3 = key_{i+1}`. Callers guarantee `i + 1 < keys.len()`.
    fn controls(&self, i: usize) -> [(f64, f64); 4] {
        let a = &self.keys[i];
        let b = &self.keys[i + 1];
        [
            (a.at.to_f64(), a.value),
            (a.at.to_f64() + a.out_handle.0, a.value + a.out_handle.1),
            (b.at.to_f64() + b.in_handle.0, b.value + b.in_handle.1),
            (b.at.to_f64(), b.value),
        ]
    }

    /// The curve's contract, by field: at least one key; every time valid
    /// and strictly increasing; every value and handle finite; and each
    /// handle's `dt` inside its segment — `out_handle.0 ∈ [0, seg_len]` on
    /// the left key, `in_handle.0 ∈ [−seg_len, 0]` on the right — so `x(u)`
    /// is monotone and [`sample`](BezierCurve::sample)'s solve is exact in
    /// its bracket. A `1e-9` tolerance absorbs a stated handle that lands a
    /// rounding-step outside its segment.
    pub fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.keys.is_empty() {
            return Err(invalid(field, "a Bézier curve needs at least one key"));
        }
        for (i, k) in self.keys.iter().enumerate() {
            let kf = format!("{field}.keys[{i}]");
            if k.at.timescale == 0 {
                return Err(invalid(
                    format!("{kf}.at"),
                    "timescale must be greater than 0, got 0",
                ));
            }
            if i > 0 && k.at <= self.keys[i - 1].at {
                return Err(invalid(
                    format!("{kf}.at"),
                    "key times must be strictly increasing",
                ));
            }
            finite(format_args!("{kf}.value"), k.value)?;
            finite(format_args!("{kf}.in_handle.0"), k.in_handle.0)?;
            finite(format_args!("{kf}.in_handle.1"), k.in_handle.1)?;
            finite(format_args!("{kf}.out_handle.0"), k.out_handle.0)?;
            finite(format_args!("{kf}.out_handle.1"), k.out_handle.1)?;
            if i > 0 {
                let seg = (k.at - self.keys[i - 1].at).to_f64();
                let prev_out = self.keys[i - 1].out_handle.0;
                if prev_out < -1e-9 || prev_out > seg + 1e-9 {
                    return Err(invalid(
                        format!("{field}.keys[{}].out_handle.0", i - 1),
                        format!(
                            "out-handle dt {prev_out} is outside its segment of {seg} s — state it within [0, segment length]"
                        ),
                    ));
                }
                if k.in_handle.0 < -seg - 1e-9 || k.in_handle.0 > 1e-9 {
                    return Err(invalid(
                        format!("{kf}.in_handle.0"),
                        format!(
                            "in-handle dt {} is outside its segment of {seg} s — state it within [−segment length, 0]",
                            k.in_handle.0
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// The value at `t`: before the first key the first value, after the
    /// last the last (clamped, never extrapolated). Inside a segment the
    /// cubic through `(t0, v0)`, `(t0+out_dt, v0+out_dv)`,
    /// `(t1+in_dt, v1+in_dv)`, `(t1, v1)` is evaluated at the `u` solving
    /// `x(u) = t`. An empty (invalid) curve samples `0.0`.
    pub fn sample(&self, t: Time) -> f64 {
        let Some(first) = self.keys.first() else {
            return 0.0;
        };
        if t <= first.at {
            return first.value;
        }
        let last = self.keys.last().unwrap_or(first);
        if t >= last.at {
            return last.value;
        }
        let i = self
            .keys
            .partition_point(|k| k.at <= t)
            .saturating_sub(1)
            .min(self.keys.len() - 2);
        let [p0, p1, p2, p3] = self.controls(i);
        let u = solve_u(p0.0, p1.0, p2.0, p3.0, t.to_f64());
        bez(p0.1, p1.1, p2.1, p3.1, u)
    }

    /// `dy/dt` at `t`, analytically `(dy/du) / (dx/du)` on the segment
    /// containing `t` (at an interior key, the segment leaving it; at the
    /// last key, the segment arriving). Outside the curve's span the value
    /// is clamped flat, so the velocity is `0`. Where `dx/du ≈ 0` the
    /// slope is infinite in exact arithmetic; the result is clamped to
    /// `±1e30` (sign of `dy/du`), and is `0` when `dy/du` vanishes too — a
    /// velocity is metadata, but it is still always a finite number here.
    pub fn velocity(&self, t: Time) -> f64 {
        if self.keys.len() < 2 {
            return 0.0;
        }
        let first = &self.keys[0];
        let last = &self.keys[self.keys.len() - 1];
        if t < first.at || t > last.at {
            return 0.0;
        }
        let i = self
            .keys
            .partition_point(|k| k.at <= t)
            .saturating_sub(1)
            .min(self.keys.len() - 2);
        let [p0, p1, p2, p3] = self.controls(i);
        let u = solve_u(p0.0, p1.0, p2.0, p3.0, t.to_f64());
        let dx = bez_d(p0.0, p1.0, p2.0, p3.0, u);
        let dy = bez_d(p0.1, p1.1, p2.1, p3.1, u);
        if dx.abs() <= 1e-12 {
            if dy.abs() <= 1e-12 {
                0.0
            } else {
                dy.signum() * MAX_VELOCITY
            }
        } else {
            (dy / dx).clamp(-MAX_VELOCITY, MAX_VELOCITY)
        }
    }

    /// This curve as a [`Track<f64>`] under one stated easing: every key
    /// keeps its time and value and takes `easing` (governing the segment
    /// leaving it); the handle shapes are dropped. That drop is the stated
    /// loss — the track re-eases every segment uniformly, so a curve whose
    /// segments differ in shape does not come back unchanged.
    pub fn to_track(&self, easing: Easing) -> Track<f64> {
        Track {
            keys: self
                .keys
                .iter()
                .map(|k| Keyframe {
                    at: k.at,
                    value: k.value,
                    easing,
                })
                .collect(),
        }
    }

    /// A track as a graph-editor curve. Each segment's handles are derived
    /// from its easing's end slopes: with `seg` the segment seconds and
    /// `dv` the value change, `dt = seg/3` on both sides and
    /// `dv_out = dv · e′(0)/3`, `dv_in = −dv · e′(1)/3`, the derivatives
    /// taken numerically (central finite difference, `h = 1e-4`, of the
    /// easing polynomial extension). Stated approximation: a cubic Bézier with those
    /// handles reproduces `Linear` and `Smoothstep` exactly (their
    /// end-slope handles *are* those easings), and approximates
    /// `EaseInOutCubic` / `EaseOutCubic` — the Bézier is the cubic with the
    /// same end slopes and `seg/3` handle times, not the easing itself.
    /// The first key's in-handle and the last key's out-handle are `(0, 0)`.
    pub fn from_track(track: &Track<f64>) -> Result<BezierCurve, PixlError> {
        from_track(track)
    }
}

/// The easing polynomials of [`Easing::apply`] in `f64`, unclamped (the
/// one-sided differences at the ends stay inside the branch that defines
/// them). Mirrors `video`'s formulas exactly.
fn easing_f64(e: Easing, u: f64) -> f64 {
    match e {
        Easing::Linear => u,
        Easing::Smoothstep => u * u * (3.0 - 2.0 * u),
        Easing::EaseInOutCubic => {
            if u < 0.5 {
                4.0 * u * u * u
            } else {
                let v = -2.0 * u + 2.0;
                1.0 - v * v * v / 2.0
            }
        }
        Easing::EaseOutCubic => {
            let v = 1.0 - u;
            1.0 - v * v * v
        }
    }
}

fn easing_deriv(e: Easing, at_end: bool) -> f64 {
    // Central difference on the polynomial extension past the ends: the
    // easings are polynomials on each side of 0.5, so extending past 0/1
    // stays in-branch and the error is O(h²).
    const H: f64 = 1e-4;
    if at_end {
        (easing_f64(e, 1.0 + H) - easing_f64(e, 1.0 - H)) / (2.0 * H)
    } else {
        (easing_f64(e, H) - easing_f64(e, -H)) / (2.0 * H)
    }
}

/// A `Track<f64>` as a graph-editor curve; see
/// [`BezierCurve::from_track`] for the handle derivation and its stated
/// approximation. Refused by field `track` when the track is empty, its
/// key times are not strictly increasing, or a value is not finite.
pub fn from_track(track: &Track<f64>) -> Result<BezierCurve, PixlError> {
    if track.keys.is_empty() {
        return Err(invalid("track", "an animated track needs at least one key"));
    }
    for (i, k) in track.keys.iter().enumerate() {
        if k.at.timescale == 0 {
            return Err(invalid(
                format!("track.keys[{i}].at"),
                "timescale must be greater than 0, got 0",
            ));
        }
        if i > 0 && k.at <= track.keys[i - 1].at {
            return Err(invalid(
                format!("track.keys[{i}].at"),
                "key times must be strictly increasing",
            ));
        }
        finite(format_args!("track.keys[{i}].value"), k.value)?;
    }
    let mut keys: Vec<BezierKey> = track
        .keys
        .iter()
        .map(|k| BezierKey {
            at: k.at,
            value: k.value,
            in_handle: (0.0, 0.0),
            out_handle: (0.0, 0.0),
        })
        .collect();
    for i in 0..track.keys.len().saturating_sub(1) {
        let a = &track.keys[i];
        let b = &track.keys[i + 1];
        let seg = (b.at - a.at).to_f64();
        let dv = b.value - a.value;
        let dt = seg / 3.0;
        keys[i].out_handle = (dt, dv * easing_deriv(a.easing, false) / 3.0);
        keys[i + 1].in_handle = (-dt, -dv * easing_deriv(a.easing, true) / 3.0);
    }
    let curve = BezierCurve { keys };
    curve.validate("track")?;
    Ok(curve)
}

// ── Text animators (per character) ───────────────────────────────────────────

/// Smoothstep on a clamped argument: `0` below `0`, `1` above `1`.
fn smoothstep(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Selector weight per character: a smooth band over character centres.
/// Character `i` of `count` sits at `d = (i + 0.5) / count`, and
///
/// ```text
/// w(d) = S((d − (start − feather/2)) / feather)
///      · (1 − S((d − (end − feather/2)) / feather))
/// ```
///
/// with `S` smoothstep — each edge falls across `feather` characters
/// centred on the stated boundary (half inside the range, half outside),
/// so a character centred exactly on `start` or `end` weighs `0.5` when
/// the edges do not overlap. `feather = 0` is the hard band
/// `start <= d < end`. `start`/`end` are fractions in `0..=1` with
/// `end > start` (refused by field `end` otherwise); `feather` is in
/// characters, `>= 0`. A count of `0` yields no weights.
pub fn char_weights(
    count: usize,
    start: f32,
    end: f32,
    feather: f32,
) -> Result<Vec<f32>, PixlError> {
    finite32("start", start)?;
    finite32("end", end)?;
    finite32("feather", feather)?;
    if !(0.0..=1.0).contains(&start) {
        return Err(invalid(
            "start",
            format!("selector start must be in 0..=1, got {start}"),
        ));
    }
    if !(0.0..=1.0).contains(&end) {
        return Err(invalid(
            "end",
            format!("selector end must be in 0..=1, got {end}"),
        ));
    }
    if end <= start {
        return Err(invalid(
            "end",
            format!("selector end ({end}) must be greater than start ({start})"),
        ));
    }
    if feather < 0.0 {
        return Err(invalid(
            "feather",
            format!("feather must be >= 0, got {feather}"),
        ));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let weights = (0..count)
        .map(|i| {
            let d = (i as f32 + 0.5) / count as f32;
            if feather == 0.0 {
                if d >= start && d < end { 1.0 } else { 0.0 }
            } else {
                smoothstep(
                    (d - (start - feather / (2.0 * count as f32))) / (feather / count as f32),
                ) * (1.0
                    - smoothstep(
                        (d - (end - feather / (2.0 * count as f32))) / (feather / count as f32),
                    ))
            }
        })
        .collect();
    Ok(weights)
}

// ── Shape repeater ───────────────────────────────────────────────────────────

// ── Trim paths ───────────────────────────────────────────────────────────────

fn corner_knot(p: [f64; 2]) -> Knot {
    let a = [p[0] as f32, p[1] as f32];
    Knot {
        anchor: a,
        in_ctrl: a,
        out_ctrl: a,
    }
}

/// Trim every subpath of `path` to the arc-length window
/// `[start_pct, end_pct]` of its own length (each subpath is trimmed
/// independently, by its own percentages). `0 <= start_pct <= end_pct <= 1`,
/// refused by field otherwise.
///
/// The path is flattened by `document`'s rasteriser flattening (see the
/// module docs), arc-length parameterised per subpath, and cut: the
/// output points are the cut ends plus every flattened vertex strictly
/// inside the window, as corner knots. An open subpath stays open. A
/// closed subpath is trimmed along its loop into an *open* subpath,
/// unless the window is the full `0..=1`, which keeps it closed (with the
/// flattened vertices, no repeated closing point). A zero-length window
/// (`start_pct == end_pct`) yields a single-point subpath per subpath; a
/// subpath of zero length (or no flattened points) contributes nothing.
/// `fill_rule`, `inverted`, and each subpath's effective operation are
/// preserved.
pub fn trim_path(path: &VectorPath, start_pct: f32, end_pct: f32) -> Result<VectorPath, PixlError> {
    trim_outline(path, start_pct, end_pct, || Cow::Owned(flatten(path)))
}

/// [`trim_path`] of `path`, whose [`flatten`] `outline` gives: asked for once
/// the request stands, so that a caller who holds it lends it.
pub(crate) fn trim_outline<'a>(
    path: &VectorPath,
    start_pct: f32,
    end_pct: f32,
    outline: impl FnOnce() -> Cow<'a, [Flat]>,
) -> Result<VectorPath, PixlError> {
    finite32("start_pct", start_pct)?;
    finite32("end_pct", end_pct)?;
    if !(0.0..=1.0).contains(&start_pct) {
        return Err(invalid(
            "start_pct",
            format!("trim start must be in 0..=1, got {start_pct}"),
        ));
    }
    if !(0.0..=1.0).contains(&end_pct) {
        return Err(invalid(
            "end_pct",
            format!("trim end must be in 0..=1, got {end_pct}"),
        ));
    }
    if start_pct > end_pct {
        return Err(invalid(
            "start_pct",
            format!("trim start ({start_pct}) must not exceed trim end ({end_pct})"),
        ));
    }
    validate_path(path, "path")?;
    let full = start_pct == 0.0 && end_pct == 1.0;
    let mut subpaths = Vec::new();
    for flat in outline().iter() {
        let pts = &flat.pts;
        if pts.is_empty() {
            continue;
        }
        let n = pts.len();
        // Edge i runs pts[i] -> pts[(i+1) % n] when closed, else pts[i+1].
        let edge_count = if flat.closed { n } else { n.saturating_sub(1) };
        if edge_count == 0 {
            subpaths.push(Subpath {
                closed: false,
                knots: vec![corner_knot(pts[0])],
                op: flat.op,
            });
            continue;
        }
        let mut cum = vec![0.0_f64];
        for i in 0..edge_count {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            cum.push(cum.last().copied().unwrap_or(0.0) + (b[0] - a[0]).hypot(b[1] - a[1]));
        }
        let total = cum.last().copied().unwrap_or(0.0);
        if total <= 0.0 {
            subpaths.push(Subpath {
                closed: false,
                knots: vec![corner_knot(pts[0])],
                op: flat.op,
            });
            continue;
        }
        if flat.closed && full {
            subpaths.push(Subpath {
                closed: true,
                knots: pts.iter().map(|&p| corner_knot(p)).collect(),
                op: flat.op,
            });
            continue;
        }
        let point_at = |d: f64| -> [f64; 2] {
            let d = if flat.closed {
                let m = d % total;
                if m < 0.0 { m + total } else { m }
            } else {
                d.clamp(0.0, total)
            };
            let seg = cum
                .partition_point(|&c| c <= d)
                .saturating_sub(1)
                .min(edge_count - 1);
            let seg_len = cum[seg + 1] - cum[seg];
            let u = if seg_len > 0.0 {
                (d - cum[seg]) / seg_len
            } else {
                0.0
            };
            let a = pts[seg];
            let b = pts[(seg + 1) % n];
            [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]
        };
        let (lo, hi) = (f64::from(start_pct) * total, f64::from(end_pct) * total);
        let mut interior: Vec<(f64, [f64; 2])> = Vec::new();
        for i in 0..n {
            let cands: &[f64] = if flat.closed {
                &[cum[i], cum[i] + total]
            } else {
                &[cum[i]]
            };
            for &cand in cands {
                if cand > lo && cand < hi {
                    interior.push((cand, pts[i]));
                }
            }
        }
        interior.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut out_pts: Vec<[f64; 2]> = Vec::new();
        let mut push = |p: [f64; 2]| {
            if out_pts
                .last()
                .is_none_or(|q| (p[0] - q[0]).abs() > 1e-12 || (p[1] - q[1]).abs() > 1e-12)
            {
                out_pts.push(p);
            }
        };
        push(point_at(lo));
        for (_, p) in interior {
            push(p);
        }
        if hi > lo {
            push(point_at(hi));
        }
        subpaths.push(Subpath {
            closed: false,
            knots: out_pts.into_iter().map(corner_knot).collect(),
            op: flat.op,
        });
    }
    Ok(VectorPath {
        subpaths,
        fill_rule: path.fill_rule,
        inverted: path.inverted,
    })
}

// ── Path morphing ────────────────────────────────────────────────────────────

/// In-between two paths knot by knot: `t = 0` is `a`, `t = 1` is `b`, and
/// every anchor, in-control and out-control is linearly interpolated.
/// The correspondence is the stated one — knot `i` of `a` with knot `i` of
/// `b` — so the shapes must match structurally: same subpath count, same
/// closed flag per subpath, same knot count per subpath. Any mismatch
/// refuses by field `b` (naming the subpath and what differs) rather than
/// searching for a correspondence. `t` must be finite and in `0..=1`.
/// `fill_rule`, `inverted` and each subpath's operation come from `a`.
pub fn morph_paths(a: &VectorPath, b: &VectorPath, t: f32) -> Result<VectorPath, PixlError> {
    finite32("t", t)?;
    if !(0.0..=1.0).contains(&t) {
        return Err(invalid(
            "t",
            format!("morph position must be in 0..=1, got {t}"),
        ));
    }
    validate_path(a, "a")?;
    validate_path(b, "b")?;
    if a.subpaths.len() != b.subpaths.len() {
        return Err(invalid(
            "b.subpaths",
            format!(
                "morph needs the same subpath count: a has {}, b has {}",
                a.subpaths.len(),
                b.subpaths.len()
            ),
        ));
    }
    let mut subpaths = Vec::with_capacity(a.subpaths.len());
    for (i, (sa, sb)) in a.subpaths.iter().zip(b.subpaths.iter()).enumerate() {
        if sa.closed != sb.closed {
            return Err(invalid(
                format!("b.subpaths[{i}].closed"),
                format!(
                    "morph needs matching closed flags: a is {}, b is {}",
                    sa.closed, sb.closed
                ),
            ));
        }
        if sa.knots.len() != sb.knots.len() {
            return Err(invalid(
                format!("b.subpaths[{i}].knots"),
                format!(
                    "morph needs the same knot count: a has {}, b has {}",
                    sa.knots.len(),
                    sb.knots.len()
                ),
            ));
        }
        let lerp2 = |x: [f32; 2], y: [f32; 2]| [x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t];
        subpaths.push(Subpath {
            closed: sa.closed,
            knots: sa
                .knots
                .iter()
                .zip(sb.knots.iter())
                .map(|(ka, kb)| Knot {
                    anchor: lerp2(ka.anchor, kb.anchor),
                    in_ctrl: lerp2(ka.in_ctrl, kb.in_ctrl),
                    out_ctrl: lerp2(ka.out_ctrl, kb.out_ctrl),
                })
                .collect(),
            op: sa.op,
        });
    }
    Ok(VectorPath {
        subpaths,
        fill_rule: a.fill_rule,
        inverted: a.inverted,
    })
}
