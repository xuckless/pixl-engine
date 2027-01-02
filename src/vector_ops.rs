//! Path operations over a document's [`VectorPath`]: simplify, corner
//! rounding, stroke outlining (with an optional variable-width profile),
//! arrowheads, raster-based booleans and closed-path offsets.
//!
//! Everything here works on the flattened polyline `document`'s own
//! rasteriser uses (each cubic subdivided
//! `clamp(ceil(control-polygon-length / 2px), 1, 64)` times — the rule is
//! reused, not duplicated) and rebuilds corner-knot subpaths: every
//! output knot's handles equal its anchor, so an output path is a
//! polyline in Bézier clothing. Curves therefore come back polygonal,
//! at the flattening the document renderer itself paints.
//!
//! Stated limits, beside each operation:
//!
//! - [`boolean_outlines`] is **resolution-dependent**: both fills are sampled on
//!   an axis-aligned grid at the caller's resolution and the result is
//!   traced by marching squares. It is the honest tractable boolean
//!   here, not an exact arrangement (craft-libs' `pathops` computes the
//!   exact one); fine features thinner than a grid cell can vanish.
//! - [`offset_outline`] does **no self-intersection cleanup**: a tight
//!   concave offset may self-intersect and is emitted as-is.
//! - [`rounded_corners`] rounds the flattened polyline's vertices, so a
//!   smooth curve's flattening points are filleted like any other
//!   shallow vertex (each by at most half its shorter neighbour edge).

use std::collections::HashMap;

use crate::cancel::Cancel;
use crate::document::{
    FillRule as DocFillRule, Flat, Knot, LineCap, LineJoin, PathOp, StrokeAlign, Subpath,
    VectorPath, VectorStroke, arc_span, arc_table, check_dash_steps, components, dash_intervals,
    field_of, flatten, loop_winding, loops_near, validate_path, validate_stroke,
};
use crate::error::PixlError;
use crate::par;

type P = [f64; 2];
/// One flattened subpath being built: points, closed, operation.
type FlatSub = (Vec<P>, bool, PathOp);
/// A marching-squares grid edge: (0 = horizontal, 1 = vertical, id).
type EdgeKey = (u8, usize);
type Seg = (EdgeKey, EdgeKey);

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}
fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}
fn mul(a: P, k: f64) -> P {
    [a[0] * k, a[1] * k]
}
fn len(a: P) -> f64 {
    a[0].hypot(a[1])
}
fn norm(a: P) -> P {
    let l = len(a);
    if l > 0.0 {
        [a[0] / l, a[1] / l]
    } else {
        [0.0, 0.0]
    }
}
/// Left normal in y-down coordinates.
fn perp(d: P) -> P {
    [d[1], -d[0]]
}
fn cross(a: P, b: P) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn dist(a: P, b: P) -> f64 {
    len(sub(a, b))
}

/// Wrap an angle to `(-π, π]`.
fn wrap_angle(a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let mut a = a % tau;
    if a <= -std::f64::consts::PI {
        a += tau;
    } else if a > std::f64::consts::PI {
        a -= tau;
    }
    a
}

/// Drop consecutive (near-)duplicate points, and for a closed loop a
/// repeated first point at the end.
fn dedup(pts: &mut Vec<P>, closed: bool) {
    let mut out: Vec<P> = Vec::with_capacity(pts.len());
    for &p in pts.iter() {
        if out.last().is_some_and(|q| dist(p, *q) < 1e-12) {
            continue;
        }
        out.push(p);
    }
    if closed && out.len() > 1 && dist(out[0], out[out.len() - 1]) < 1e-12 {
        out.pop();
    }
    *pts = out;
}

/// The path's subpaths flattened (document's rule), points deduplicated;
/// `(points, closed, op)` per subpath.
fn flats_of(path: &VectorPath) -> Vec<FlatSub> {
    flatten(path)
        .into_iter()
        .map(|f| {
            let mut pts = f.pts;
            dedup(&mut pts, f.closed);
            (pts, f.closed, f.op)
        })
        .collect()
}

fn to_path(
    subs: Vec<FlatSub>,
    fill_rule: DocFillRule,
    inverted: bool,
) -> Result<VectorPath, PixlError> {
    let mut subpaths = Vec::with_capacity(subs.len());
    for (pts, closed, op) in subs {
        let mut knots = Vec::with_capacity(pts.len());
        for p in pts {
            let a = [p[0] as f32, p[1] as f32];
            if !a[0].is_finite() || !a[1].is_finite() {
                return Err(PixlError::invalid(
                    "path",
                    "an operation produced a point outside the finite f32 range — state a smaller size, radius or offset",
                ));
            }
            knots.push(Knot {
                anchor: a,
                in_ctrl: a,
                out_ctrl: a,
            });
        }
        subpaths.push(Subpath { closed, knots, op });
    }
    Ok(VectorPath {
        subpaths,
        fill_rule,
        inverted,
    })
}

/// Cumulative arc lengths at each point (closing segment included when
/// `closed`), and the total.
fn cumlen(pts: &[P], closed: bool) -> (Vec<f64>, f64) {
    let n = pts.len();
    let mut cum = vec![0.0; n];
    let mut acc = 0.0f64;
    for i in 1..n {
        acc += dist(pts[i - 1], pts[i]);
        cum[i] = acc;
    }
    if closed && n > 1 {
        acc += dist(pts[n - 1], pts[0]);
    }
    (cum, acc)
}

/// Ray-cast parity inside-test for a closed loop.
fn point_in_loop(p: P, pts: &[P]) -> bool {
    let n = pts.len();
    let mut inside = false;
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if x > p[0] {
                inside = !inside;
            }
        }
    }
    inside
}

/// Which side of travel is a closed loop's interior: `+1` when the left
/// normal (per [`perp`]) at the first segment's midpoint points inside,
/// else `-1`; and the probe point `1e-6` of that segment inside.
fn inward(pts: &[P]) -> (f64, P) {
    if pts.len() < 2 {
        return (1.0, [0.0, 0.0]);
    }
    let (a, b) = (pts[0], pts[1]);
    let l = dist(a, b);
    if l <= 0.0 {
        return (1.0, a);
    }
    let mid = mul(add(a, b), 0.5);
    let off = mul(perp(norm(sub(b, a))), l * 1e-6);
    if point_in_loop(add(mid, off), pts) {
        (1.0, add(mid, off))
    } else {
        (-1.0, sub(mid, off))
    }
}

// ── Width profiles ─────────────────────────────────────────────────────

/// A variable stroke width: `(arc-length fraction, multiplier)` points,
/// `t` in `0..=1` along a subpath (around the loop for a closed one).
/// The width at `t` is the stroke's `width` times the piecewise-linear
/// multiplier; outside the stated points the end multipliers clamp (the
/// endpoints `0` and `1` need not be stated).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WidthProfile {
    /// `(position, multiplier)` pairs: the position a fraction of the path's
    /// length, `0..=1`, the multiplier applied to the stroke's width.
    pub points: Vec<(f32, f32)>,
}

impl WidthProfile {
    /// The multiplier at arc-length fraction `t` (clamped to `0..=1`;
    /// an empty profile — refused by [`WidthProfile::validate`] where a
    /// profile is validated — reads as 1).
    pub fn at(&self, t: f32) -> f32 {
        if self.points.is_empty() {
            return 1.0;
        }
        let t = t.clamp(0.0, 1.0);
        let first = self.points[0];
        let last = self.points[self.points.len() - 1];
        if t <= first.0 {
            return first.1;
        }
        if t >= last.0 {
            return last.1;
        }
        for w in self.points.windows(2) {
            let (a, b) = (w[0], w[1]);
            if t >= a.0 && t <= b.0 {
                let u = if b.0 > a.0 {
                    (t - a.0) / (b.0 - a.0)
                } else {
                    0.0
                };
                return a.1 + u * (b.1 - a.1);
            }
        }
        last.1
    }

    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.points.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.points"),
                "a width profile needs at least one point — state (t, multiplier) pairs",
            ));
        }
        let mut prev: Option<f32> = None;
        for (i, &(t, m)) in self.points.iter().enumerate() {
            let f = format!("{field}.points[{i}]");
            if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                return Err(PixlError::invalid(
                    &f,
                    format!("its fraction t must be finite and within 0..=1, got {t}"),
                ));
            }
            if !m.is_finite() || !(0.0..=10_000.0).contains(&m) {
                return Err(PixlError::invalid(
                    &f,
                    format!("its multiplier must be finite and within 0..=10000, got {m}"),
                ));
            }
            if let Some(p) = prev
                && t <= p
            {
                return Err(PixlError::invalid(
                    &f,
                    format!("profile fractions must be strictly increasing, got {t} after {p}"),
                ));
            }
            prev = Some(t);
        }
        Ok(())
    }
}

// ── Simplify ───────────────────────────────────────────────────────────

/// Douglas–Peucker over `pts` in f64 at `tolerance`.
fn douglas_peucker(pts: &[P], tolerance: f64) -> Vec<P> {
    let n = pts.len();
    if n < 3 {
        return pts.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack: Vec<(usize, usize)> = vec![(0, n - 1)];
    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let (pa, pb) = (pts[a], pts[b]);
        let ab = sub(pb, pa);
        let lab = len(ab);
        let mut best = -1.0f64;
        let mut at = usize::MAX;
        for (off, &pt) in pts[a + 1..b].iter().enumerate() {
            let i = a + 1 + off;
            let d = if lab > 0.0 {
                (cross(ab, sub(pt, pa)) / lab).abs()
            } else {
                dist(pt, pa)
            };
            if d > best {
                best = d;
                at = i;
            }
        }
        if best > tolerance && at != usize::MAX {
            keep[at] = true;
            stack.push((a, at));
            stack.push((at, b));
        }
    }
    pts.iter()
        .zip(&keep)
        .filter(|&(_, &k)| k)
        .map(|(&p, _)| p)
        .collect()
}

/// Simplify a path: flatten each subpath (document's rule), then
/// Douglas–Peucker it in f64 at `tolerance` user units (finite, `> 0`).
/// A closed subpath is simplified as a loop (the chain from its first
/// point around and back) and stays closed. The output has corner knots
/// only — handle shapes are flattened away, by construction.
pub fn simplify(path: &VectorPath, tolerance: f32) -> Result<VectorPath, PixlError> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(PixlError::invalid(
            "tolerance",
            format!("must be finite and greater than 0, got {tolerance}"),
        ));
    }
    validate_path(path, "path")?;
    let tol = f64::from(tolerance);
    let mut out = Vec::new();
    for (pts, closed, op) in flats_of(path) {
        let kept = if pts.len() < 2 {
            pts
        } else if closed {
            let mut chain = pts.clone();
            chain.push(pts[0]);
            let mut k = douglas_peucker(&chain, tol);
            k.pop();
            if k.len() < 3 { pts } else { k }
        } else {
            douglas_peucker(&pts, tol)
        };
        out.push((kept, closed, op));
    }
    to_path(out, path.fill_rule, path.inverted)
}

// ── Rounded corners ────────────────────────────────────────────────────

/// Drop collinear points (the flattening's interior points on straight
/// runs), keeping the vertices a corner could be at.
fn drop_collinear(pts: &[P], closed: bool) -> Vec<P> {
    let n = pts.len();
    if n < 3 {
        return pts.to_vec();
    }
    let mut out = Vec::new();
    for i in 0..n {
        let (prev, v, next) = if closed {
            (pts[(i + n - 1) % n], pts[i], pts[(i + 1) % n])
        } else {
            if i == 0 || i == n - 1 {
                out.push(pts[i]);
                continue;
            }
            (pts[i - 1], pts[i], pts[i + 1])
        };
        let d1 = norm(sub(v, prev));
        let d2 = norm(sub(next, v));
        if dot(d1, d2) > 1.0 - 1e-9 {
            continue; // straight through: not a corner
        }
        out.push(v);
    }
    out
}

/// The arc replacing vertex `v` (between `prev` and `next`) at `radius`:
/// the tangent length is `radius / tan(φ/2)` (φ the angle between the
/// edge directions from `v`), clamped to half the shorter adjacent
/// segment; the arc is sampled as 4 corner knots on the circle through
/// the two tangent points. Returns `[v]` when no fillet fits.
fn fillet_arc(v: P, prev: P, next: P, radius: f64) -> Vec<P> {
    let a = norm(sub(prev, v));
    let b = norm(sub(next, v));
    if a == [0.0, 0.0] || b == [0.0, 0.0] {
        return vec![v];
    }
    let phi = dot(a, b).clamp(-1.0, 1.0).acos();
    let half = phi / 2.0;
    let tan_half = half.tan();
    if !tan_half.is_finite() || tan_half <= 0.0 || half.sin() < 1e-12 {
        return vec![v];
    }
    let max_t = 0.5 * dist(v, prev).min(dist(v, next));
    let t_len = (radius / tan_half).min(max_t);
    if t_len <= 0.0 {
        return vec![v];
    }
    let r_eff = t_len * tan_half;
    let bis = add(a, b);
    if len(bis) < 1e-12 {
        return vec![v];
    }
    let centre = add(v, mul(norm(bis), r_eff / half.sin()));
    let p1 = add(v, mul(a, t_len));
    let p2 = add(v, mul(b, t_len));
    let a0 = (p1[1] - centre[1]).atan2(p1[0] - centre[0]);
    let a1 = (p2[1] - centre[1]).atan2(p2[0] - centre[0]);
    let delta = wrap_angle(a1 - a0);
    (0..=4)
        .map(|k| {
            let ang = a0 + delta * k as f64 / 4.0;
            [centre[0] + r_eff * ang.cos(), centre[1] + r_eff * ang.sin()]
        })
        .collect()
}

/// Round a path's corners: at each interior vertex of the flattened,
/// collinear-cleaned polyline (every vertex of a closed subpath), replace
/// the vertex with a circular arc sampled as 4 corner knots, radius
/// clamped as [`fillet_arc`] states. `radius` must be finite and
/// `>= 0`; `0` returns the flattened path's corner knots. Output knots
/// are corners only.
pub fn rounded_corners(path: &VectorPath, radius: f32) -> Result<VectorPath, PixlError> {
    if !radius.is_finite() || radius < 0.0 {
        return Err(PixlError::invalid(
            "radius",
            format!("must be finite and at least 0, got {radius}"),
        ));
    }
    validate_path(path, "path")?;
    let r = f64::from(radius);
    let mut out = Vec::new();
    for (pts, closed, op) in flats_of(path) {
        if r == 0.0 || pts.len() < 3 {
            out.push((pts, closed, op));
            continue;
        }
        let kept = drop_collinear(&pts, closed);
        let n = kept.len();
        if n < 3 {
            out.push((kept, closed, op));
            continue;
        }
        let mut built: Vec<P> = Vec::new();
        if closed {
            for i in 0..n {
                let v = kept[i];
                let arc = fillet_arc(v, kept[(i + n - 1) % n], kept[(i + 1) % n], r);
                built.extend(arc);
            }
        } else {
            built.push(kept[0]);
            for i in 1..n - 1 {
                built.extend(fillet_arc(kept[i], kept[i - 1], kept[i + 1], r));
            }
            built.push(kept[n - 1]);
        }
        dedup(&mut built, closed);
        out.push((built, closed, op));
    }
    to_path(out, path.fill_rule, path.inverted)
}

// ── Stroke outlining ────────────────────────────────────────────────────

/// Arc points (4 steps, endpoints included) around `v` at `radius` from
/// offset point `p1` to `p2`, the short way; a U-turn sweeps π toward
/// the side `dprev` indicates (PhotoCraft's `join_piece` choice).
fn arc_fan(v: P, radius: f64, p1: P, p2: P, dprev: P) -> Vec<P> {
    let a0 = (p1[1] - v[1]).atan2(p1[0] - v[0]);
    let a1 = (p2[1] - v[1]).atan2(p2[0] - v[0]);
    let mut delta = wrap_angle(a1 - a0);
    if delta.abs() < 1e-12 && radius > 0.0 {
        let n1 = sub(p1, v);
        delta = std::f64::consts::PI * if cross(n1, dprev) > 0.0 { 1.0 } else { -1.0 };
    }
    (0..=4)
        .map(|k| {
            let ang = a0 + delta * k as f64 / 4.0;
            [v[0] + radius * ang.cos(), v[1] + radius * ang.sin()]
        })
        .collect()
}

/// Intersection of the lines `(p1, d1)` and `(p2, d2)`.
fn line_intersect(p1: P, d1: P, p2: P, d2: P) -> Option<P> {
    let den = cross(d1, d2);
    if den.abs() < 1e-12 {
        return None;
    }
    let t = cross(sub(p2, p1), d2) / den;
    Some(add(p1, mul(d1, t)))
}

/// The offset-chain points at vertex `v` on side `sigma` (±1 times the
/// left normal) at distance `delta`: on the outer side of the turn the
/// join applies (miter with bevel fallback past `miter_limit`, bevel,
/// or a round fan); on the inner side the two offset lines intersect,
/// unless that point lies further back than `reach` (the straight runs
/// before and after) — near a reversal it is arbitrarily far —
/// and then the side goes through the vertex itself.
#[expect(clippy::too_many_arguments)]
fn vertex_side(
    v: P,
    dprev: P,
    dnext: P,
    sigma: f64,
    delta: f64,
    join: LineJoin,
    miter_limit: f64,
    reach: [f64; 2],
) -> Vec<P> {
    let n1 = mul(perp(dprev), sigma);
    let n2 = mul(perp(dnext), sigma);
    let p1 = add(v, mul(n1, delta));
    let p2 = add(v, mul(n2, delta));
    let cr = cross(dprev, dnext);
    // Straight on, but for rounding: no corner, so no join (a round one would
    // take the pair for a U-turn).
    if cr.abs() < 1e-9 && dot(dprev, dnext) > 0.0 {
        return vec![p1];
    }
    let s_out = if cr > 0.0 {
        1.0
    } else if cr < 0.0 {
        -1.0
    } else {
        0.0
    };
    let is_outer = (s_out != 0.0 && sigma == s_out) || (s_out == 0.0 && dot(dprev, dnext) < 0.0);
    if !is_outer {
        return match line_intersect(p1, dprev, p2, dnext) {
            Some(p) if dot(sub(p1, p), dprev) > reach[0] || dot(sub(p, p2), dnext) > reach[1] => {
                vec![p1, v, p2]
            }
            Some(p) => vec![p],
            None => vec![p1],
        };
    }
    match join {
        LineJoin::Bevel => vec![p1, p2],
        LineJoin::Miter => {
            let cos_half = ((1.0 + dot(dprev, dnext)).clamp(0.0, 2.0) * 0.5).sqrt();
            let bis = add(n1, n2);
            if cos_half < 1e-9 || len(bis) < 1e-12 || 1.0 / cos_half > miter_limit {
                vec![p1, p2]
            } else {
                vec![add(v, mul(norm(bis), delta / cos_half))]
            }
        }
        LineJoin::Round => arc_fan(v, delta, p1, p2, dprev),
    }
}

/// What an offset ring is for.
#[derive(Clone, Copy)]
enum Ring {
    /// An offset path: emitted as it falls, self-intersections and all.
    Offset,
    /// An edge of a closed stroke band: only points that are really the
    /// stated distance from the loop stay.
    Band,
}

/// For each vertex, the length of the straight run ending at it and of the
/// one leaving it: flattening puts many points along a straight side, so one
/// segment's length says nothing about how long the side is.
fn straight_reach(pts: &[P], closed: bool) -> Vec<[f64; 2]> {
    let n = pts.len();
    let corner = |i: usize| {
        if !closed && (i == 0 || i == n - 1) {
            return true;
        }
        let d1 = norm(sub(pts[i], pts[(i + n - 1) % n]));
        let d2 = norm(sub(pts[(i + 1) % n], pts[i]));
        dot(d1, d2) <= 1.0 - 1e-9
    };
    let mut reach = vec![[0.0f64; 2]; n];
    // Two laps each way carry a run across a loop's seam.
    let mut run = 0.0;
    for k in 1..2 * n {
        let (from, to) = ((k - 1) % n, k % n);
        if corner(from) {
            run = 0.0;
        }
        run += dist(pts[from], pts[to]);
        reach[to][0] = run;
    }
    run = 0.0;
    for k in (0..(2 * n).saturating_sub(1)).rev() {
        let (from, to) = (k % n, (k + 1) % n);
        if corner(to) {
            run = 0.0;
        }
        run += dist(pts[from], pts[to]);
        reach[from][1] = run;
    }
    reach
}

/// A loop's edges ordered by their left end, so a point is measured against
/// those near it rather than all of them.
struct LoopEdges<'a> {
    pts: &'a [P],
    by_x: Vec<(f64, usize)>,
    widest: f64,
}

impl<'a> LoopEdges<'a> {
    fn new(pts: &'a [P]) -> Self {
        let n = pts.len();
        let mut widest = 0.0f64;
        let mut by_x: Vec<(f64, usize)> = (0..n)
            .map(|i| {
                let (a, b) = (pts[i][0], pts[(i + 1) % n][0]);
                widest = widest.max((a - b).abs());
                (a.min(b), i)
            })
            .collect();
        by_x.sort_by(|a, b| a.0.total_cmp(&b.0));
        LoopEdges { pts, by_x, widest }
    }

    /// Every edge that reaches into `lo..=hi` along x, and a few beside.
    fn within(&self, lo: f64, hi: f64) -> impl Iterator<Item = usize> + '_ {
        let from = self.by_x.partition_point(|e| e.0 < lo - self.widest);
        self.by_x[from..]
            .iter()
            .take_while(move |e| e.0 <= hi)
            .map(|e| e.1)
    }
}

/// Whether `p`, offset from vertex `j`, is at least `mag` from the whole loop
/// and reached from the vertex without crossing it. A band wider than the
/// shape turns its inner ring inside out; those points fail here.
fn offset_holds(edges: &LoopEdges<'_>, j: usize, p: P, mag: f64) -> bool {
    let pts = edges.pts;
    let n = pts.len();
    let v = pts[j];
    let (lo, hi) = ((p[0] - mag).min(v[0]), (p[0] + mag).max(v[0]));
    edges.within(lo, hi).all(|i| {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let e = sub(b, a);
        let along = (dot(sub(p, a), e) / dot(e, e)).clamp(0.0, 1.0);
        if dist(p, add(a, mul(e, along))) < mag * (1.0 - 1e-6) - 1e-9 {
            return false;
        }
        // The two edges at `v` start there, so they cannot be crossed.
        let ray = sub(p, v);
        let den = cross(ray, e);
        if i == j || (i + 1) % n == j || den == 0.0 {
            return true;
        }
        let t = cross(sub(a, v), e) / den;
        let u = cross(sub(a, v), ray) / den;
        !(t > 1e-9 && t <= 1.0 && (0.0..=1.0).contains(&u))
    })
}

/// An offset ring around a closed (cyclic) polyline: at vertex `j` the
/// ring point(s) sit `mag[j]` from the vertex along `sigma` times the
/// left normals, joins on the outer side of each turn.
fn offset_ring(
    pts: &[P],
    sigma: f64,
    mag: &[f64],
    join: LineJoin,
    miter_limit: f64,
    ring: Ring,
) -> Vec<P> {
    let n = pts.len();
    let mut out: Vec<P> = Vec::new();
    let band = match ring {
        Ring::Offset => None,
        Ring::Band => Some((LoopEdges::new(pts), straight_reach(pts, true))),
    };
    for j in 0..n {
        let v = pts[j];
        let prev = pts[(j + n - 1) % n];
        let next = pts[(j + 1) % n];
        let dprev = norm(sub(v, prev));
        let dnext = norm(sub(next, v));
        let reach = band.as_ref().map_or([f64::INFINITY; 2], |(_, r)| r[j]);
        let side = vertex_side(v, dprev, dnext, sigma, mag[j], join, miter_limit, reach);
        out.extend(side.into_iter().filter(|&p| {
            band.as_ref()
                .is_none_or(|(edges, _)| mag[j] == 0.0 || offset_holds(edges, j, p, mag[j]))
        }));
    }
    dedup(&mut out, true);
    out
}

/// The interior fan points of a round cap at endpoint `v` (radius `hw`)
/// from offset point `from` to `to`, sweeping the semicircle through
/// direction `through`.
fn cap_fan(v: P, hw: f64, from: P, to: P, through: P) -> Vec<P> {
    let a0 = (from[1] - v[1]).atan2(from[0] - v[0]);
    let a1 = (to[1] - v[1]).atan2(to[0] - v[0]);
    let ath = through[1].atan2(through[0]);
    let d_short = wrap_angle(a1 - a0);
    let tau = std::f64::consts::TAU;
    let d_long = if d_short >= 0.0 {
        d_short - tau
    } else {
        d_short + tau
    };
    let pick = |d: f64| wrap_angle(a0 + d / 2.0 - ath).abs();
    let delta = if pick(d_short) <= pick(d_long) {
        d_short
    } else {
        d_long
    };
    (1..4)
        .map(|k| {
            let ang = a0 + delta * k as f64 / 4.0;
            [v[0] + hw * ang.cos(), v[1] + hw * ang.sin()]
        })
        .collect()
}

/// One open ribbon's outline as a single closed loop: left offset chain,
/// end cap, right chain back, start cap. `hw[i]` is the half width at
/// vertex `i`; caps are stated per end (dash ends pass `Butt`).
fn ribbon(
    pts: &[P],
    hw: &[f64],
    cap_start: LineCap,
    cap_end: LineCap,
    join: LineJoin,
    miter_limit: f64,
) -> Result<Vec<P>, PixlError> {
    let n = pts.len();
    if n < 2 || hw.len() != n {
        return Err(PixlError::invalid(
            "path",
            "a stroke subpath needs at least two points and one half-width each",
        ));
    }
    let seg_dir: Vec<P> = (0..n - 1).map(|i| norm(sub(pts[i + 1], pts[i]))).collect();
    let reach = straight_reach(pts, false);
    let chain = |sigma: f64| -> Vec<P> {
        let mut c = vec![add(pts[0], mul(perp(seg_dir[0]), sigma * hw[0]))];
        for i in 1..n - 1 {
            c.extend(vertex_side(
                pts[i],
                seg_dir[i - 1],
                seg_dir[i],
                sigma,
                hw[i],
                join,
                miter_limit,
                reach[i],
            ));
        }
        c.push(add(
            pts[n - 1],
            mul(perp(seg_dir[n - 2]), sigma * hw[n - 1]),
        ));
        c
    };
    let left = chain(1.0);
    let right = chain(-1.0);
    let mut out: Vec<P> = Vec::new();
    out.extend(left.iter().copied());
    // End cap: from the left end point around to the right end point.
    let lend = *left
        .last()
        .ok_or_else(|| PixlError::invariant("vector_ops", "the left offset chain was empty"))?;
    let rend = *right
        .last()
        .ok_or_else(|| PixlError::invariant("vector_ops", "the right offset chain was empty"))?;
    match cap_end {
        LineCap::Butt => {}
        LineCap::Square => {
            let e = mul(seg_dir[n - 2], hw[n - 1]);
            out.push(add(lend, e));
            out.push(add(rend, e));
        }
        LineCap::Round => out.extend(cap_fan(pts[n - 1], hw[n - 1], lend, rend, seg_dir[n - 2])),
    }
    out.extend(right.iter().rev().copied());
    // Start cap: from the right start point around to the left start.
    let (rstart, lstart) = (right[0], left[0]);
    let out_dir = mul(seg_dir[0], -1.0);
    match cap_start {
        LineCap::Butt => {}
        LineCap::Square => {
            let e = mul(out_dir, hw[0]);
            out.push(add(rstart, e));
            out.push(add(lstart, e));
        }
        LineCap::Round => out.extend(cap_fan(pts[0], hw[0], rstart, lstart, out_dir)),
    }
    dedup(&mut out, true);
    Ok(out)
}

/// Dash runs as polylines with their start arc length; a closed loop's
/// seam-crossing dash is stitched into one run. The bool reports a
/// single run covering the whole loop (the caller then outlines the
/// closed band).
fn dash_runs_pts(
    pts: &[P],
    closed: bool,
    pattern: &[f64],
    offset: f64,
) -> (Vec<(Vec<P>, f64)>, bool) {
    let arcs = arc_table(pts, closed);
    let total = arcs.last().copied().unwrap_or(0.0);
    let mut runs: Vec<(Vec<P>, f64)> = dash_intervals(total, pattern, offset)
        .into_iter()
        .map(|(s0, s1)| (arc_span(pts, &arcs, s0, s1), s0))
        .collect();
    let mut full = false;
    if closed && runs.len() == 1 && total > 0.0 {
        let (run, s0) = &runs[0];
        if *s0 <= 0.0 && run.len() >= 2 && dist(run[0], run[run.len() - 1]) < 1e-12 {
            full = true;
        }
    }
    if closed && runs.len() > 1 {
        let first = &runs[0];
        let last = &runs[runs.len() - 1];
        let wraps = first.1 <= 0.0 && {
            let (_, total2) = cumlen(pts, true);
            let end_arc = last.1 + {
                let mut a = 0.0;
                let mut prev = last.0[0];
                for &p in last.0.iter().skip(1) {
                    a += dist(prev, p);
                    prev = p;
                }
                a
            };
            end_arc >= total2 - 1e-9
        };
        if wraps && let Some(last) = runs.last_mut() {
            let tail_s0 = last.1;
            let mut tail = std::mem::take(&mut last.0);
            tail.extend(runs[0].0.iter().skip(1).copied());
            runs[0] = (tail, tail_s0);
        }
    }
    (runs, full)
}

/// `pts` with each side cut evenly into pieces of at most two pixels, 64 at
/// most.
fn sides_cut(pts: &[P], closed: bool) -> Vec<P> {
    let mut out = Vec::with_capacity(pts.len());
    for (i, &a) in pts.iter().enumerate() {
        out.push(a);
        let b = match pts.get(i + 1) {
            Some(b) => *b,
            None if closed => pts[0],
            None => continue,
        };
        let n = (dist(a, b) / 2.0).ceil().clamp(1.0, 64.0) as usize;
        out.extend((1..n).map(|k| {
            let t = k as f64 / n as f64;
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
        }));
    }
    out
}

/// The shared outline core: `width_mult(t)` is the width multiplier at
/// arc-length fraction `t` along a subpath (1 for a uniform stroke).
fn outline_core(
    path: &VectorPath,
    stroke: &VectorStroke,
    width_mult: &dyn Fn(f32) -> f64,
) -> Result<VectorPath, PixlError> {
    validate_path(path, "path")?;
    validate_stroke(stroke, "stroke")?;
    let base_w = f64::from(stroke.width);
    let mut flats = flats_of(path);
    if stroke.width_profile.is_some() {
        // The width is read at each point, so a straight side needs points too.
        for (pts, closed, _) in &mut flats {
            *pts = sides_cut(pts, *closed);
        }
    }
    let pattern: Vec<f64> = stroke
        .dashes
        .iter()
        .map(|&d| f64::from(d) * base_w)
        .collect();
    if !pattern.is_empty() {
        let arc = flats
            .iter()
            .map(|(p, closed, _)| cumlen(p, *closed).1)
            .sum();
        check_dash_steps(arc, &pattern)?;
    }
    let mut out: Vec<FlatSub> = Vec::new();
    for (pts, closed, _op) in flats {
        if pts.is_empty() {
            continue;
        }
        let (cum, total) = cumlen(&pts, closed);
        let width_at = |idx: usize| -> f64 {
            let t = if total > 0.0 { cum[idx] / total } else { 0.0 };
            base_w * width_mult(t as f32)
        };
        if pts.len() == 1 {
            // A dot: round and square caps draw something, butt nothing.
            let hw = width_at(0) / 2.0;
            match stroke.cap {
                LineCap::Butt => {}
                LineCap::Round => {
                    let c = pts[0];
                    let ring: Vec<P> = (0..8)
                        .map(|k| {
                            let a = std::f64::consts::TAU * k as f64 / 8.0;
                            [c[0] + hw * a.cos(), c[1] + hw * a.sin()]
                        })
                        .collect();
                    out.push((ring, true, PathOp::Combine));
                }
                LineCap::Square => {
                    let c = pts[0];
                    out.push((
                        vec![
                            [c[0] - hw, c[1] - hw],
                            [c[0] + hw, c[1] - hw],
                            [c[0] + hw, c[1] + hw],
                            [c[0] - hw, c[1] + hw],
                        ],
                        true,
                        PathOp::Combine,
                    ));
                }
            }
            continue;
        }
        // Dashes: split the outline into dash runs by arc length
        // (pattern in width multiples, as the stroke states it). A
        // closed subpath's dashes are centred whatever `align` states,
        // as in the live rasteriser.
        if !pattern.is_empty() {
            let offset = f64::from(stroke.dash_offset) * base_w;
            let (runs, full) = dash_runs_pts(&pts, closed, &pattern, offset);
            if !(closed && full) {
                for (run, s0) in runs {
                    if run.len() < 2 {
                        continue;
                    }
                    let (rcum, _) = cumlen(&run, false);
                    let hw: Vec<f64> = rcum
                        .iter()
                        .map(|&a| {
                            let t = if total > 0.0 {
                                ((s0 + a) / total).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            base_w * width_mult(t as f32) / 2.0
                        })
                        .collect();
                    let reaches_start = !closed && (s0 + rcum[0]) <= 1e-9;
                    let reaches_end = !closed && (s0 + rcum[rcum.len() - 1]) >= total - 1e-9;
                    let cap_s = if reaches_start {
                        stroke.cap
                    } else {
                        LineCap::Butt
                    };
                    let cap_e = if reaches_end {
                        stroke.cap
                    } else {
                        LineCap::Butt
                    };
                    let loop_pts = ribbon(
                        &run,
                        &hw,
                        cap_s,
                        cap_e,
                        stroke.join,
                        f64::from(stroke.miter_limit),
                    )?;
                    if loop_pts.len() >= 3 {
                        out.push((loop_pts, true, PathOp::Combine));
                    }
                }
                continue;
            }
            // One dash covers the whole closed loop: fall through to the
            // centred closed band below.
        }
        if closed && pts.len() >= 3 {
            // The band as two rings in one component: the outer ring, then
            // the inner one reversed and `Join`ed to it, which `NonZero`
            // makes a hole in this band only. Inside/Centre/Outside are the band fractions stated here.
            // "Inside" is toward the loop's interior, found by the
            // probe in [`inward`] (signed-area-equivalent for a
            // simple loop; a self-intersecting loop uses its first
            // segment's probe).
            let sig_in = inward(&pts).0;
            let (out_frac, in_frac) = match stroke.align {
                StrokeAlign::Inside => (0.0, 1.0),
                StrokeAlign::Centre => (0.5, 0.5),
                StrokeAlign::Outside => (1.0, 0.0),
            };
            let mag_out: Vec<f64> = (0..pts.len()).map(|i| width_at(i) * out_frac).collect();
            let mag_in: Vec<f64> = (0..pts.len()).map(|i| width_at(i) * in_frac).collect();
            let outer = offset_ring(
                &pts,
                -sig_in,
                &mag_out,
                stroke.join,
                f64::from(stroke.miter_limit),
                Ring::Band,
            );
            let mut inner = offset_ring(
                &pts,
                sig_in,
                &mag_in,
                stroke.join,
                f64::from(stroke.miter_limit),
                Ring::Band,
            );
            if outer.len() >= 3 {
                out.push((outer, true, PathOp::Combine));
                if inner.len() >= 3 {
                    inner.reverse();
                    out.push((inner, true, PathOp::Join));
                }
            }
        } else {
            let hw: Vec<f64> = (0..pts.len()).map(|i| width_at(i) / 2.0).collect();
            let loop_pts = ribbon(
                &pts,
                &hw,
                stroke.cap,
                stroke.cap,
                stroke.join,
                f64::from(stroke.miter_limit),
            )?;
            if loop_pts.len() >= 3 {
                out.push((loop_pts, true, PathOp::Combine));
            }
        }
    }
    to_path(out, DocFillRule::NonZero, false)
}

/// Outline a stroke as filled polygons (corner-knot closed subpaths,
/// `NonZero` fill, the inner ring of a closed band reversed and `Join`ed
/// to its outer ring): left/right offset chains of the flattened polyline with
/// the stroke's joins (miter with bevel fallback past `miter_limit`,
/// round as a 4-segment fan, bevel straight) and caps (butt straight,
/// round a 4-segment semicircle, square extended by the half width).
/// Dashes split the outline into one closed subpath per dash run, at most
/// `document::MAX_DASH_STEPS` dashes and gaps (else refused by
/// `stroke.dashes`).
/// `Inside`/`Outside` align on a closed subpath shift the band to that
/// side of the edge (the interior found by a probe just inside the
/// first segment); a dashed or open stroke is centred. If the stroke
/// carries a `width_profile` it is honoured. The result may contain no
/// subpaths (a butt-capped dot paints nothing).
pub fn outline_stroke(path: &VectorPath, stroke: &VectorStroke) -> Result<VectorPath, PixlError> {
    match &stroke.width_profile {
        Some(profile) => outline_core(path, stroke, &|t| f64::from(profile.at(t))),
        None => outline_core(path, stroke, &|_| 1.0),
    }
}

// ── Arrowheads ─────────────────────────────────────────────────────────

/// Arrowhead polygons for a path: one filled quad per requested end of
/// each open subpath (closed subpaths get none), to be appended to a
/// stroke outline. The tip sits on the path end; with outward unit
/// direction `d` there (the last segment's direction at the end, its
/// negation at the start) and wing angle `ω` (`0 < ω < 180` degrees,
/// the angle at the tip between the backward shaft and each wing), the
/// wing points are `tip + size · R(±ω) · (−d)` and the notch is
/// `tip − d · size · 0.35`; the quad is `[wing1, tip, wing2, notch]`.
/// `size` and `wing_angle_degrees` must be finite with `size > 0`.
pub fn arrowhead(
    path: &VectorPath,
    at_start: bool,
    at_end: bool,
    size: f32,
    wing_angle_degrees: f32,
) -> Result<VectorPath, PixlError> {
    if !size.is_finite() || size <= 0.0 {
        return Err(PixlError::invalid(
            "size",
            format!("must be finite and greater than 0, got {size}"),
        ));
    }
    if !wing_angle_degrees.is_finite() || wing_angle_degrees <= 0.0 || wing_angle_degrees >= 180.0 {
        return Err(PixlError::invalid(
            "wing_angle_degrees",
            format!("must be finite and within (0, 180) degrees, got {wing_angle_degrees}"),
        ));
    }
    validate_path(path, "path")?;
    let size = f64::from(size);
    let w = f64::from(wing_angle_degrees).to_radians();
    let rot = |v: P, a: f64| -> P {
        let (c, s) = (a.cos(), a.sin());
        [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
    };
    let head = |tip: P, d: P| -> Vec<P> {
        let back = mul(d, -1.0);
        vec![
            add(tip, mul(rot(back, w), size)),
            tip,
            add(tip, mul(rot(back, -w), size)),
            add(tip, mul(back, size * 0.35)),
        ]
    };
    let mut out: Vec<FlatSub> = Vec::new();
    if at_start || at_end {
        for (pts, closed, _op) in flats_of(path) {
            if closed || pts.len() < 2 {
                continue;
            }
            if at_start {
                let d = mul(norm(sub(pts[1], pts[0])), -1.0);
                out.push((head(pts[0], d), true, PathOp::Combine));
            }
            if at_end {
                let n = pts.len();
                let d = norm(sub(pts[n - 1], pts[n - 2]));
                out.push((head(pts[n - 1], d), true, PathOp::Combine));
            }
        }
    }
    to_path(out, DocFillRule::NonZero, false)
}

// ── Offset ─────────────────────────────────────────────────────────────

/// Offset every closed subpath by `distance` user units, a positive
/// distance growing the filled area (so a hole, a `Subtract` subpath and
/// every loop of an `inverted` path move the other way from an outline),
/// with `join` at outer vertices, emitted as one corner-knot closed subpath
/// per input subpath under the input's `op`, `fill_rule` and `inverted`.
/// Open subpaths have no offset here and are omitted. No self-intersection
/// cleanup: a tight inward offset of a concave corner can cross itself
/// and is emitted as-is (rasterise it knowing that). `distance` must be
/// finite. `flats` is the path flattened.
pub(crate) fn offset_outline(
    path: &VectorPath,
    flats: &[Flat],
    distance: f32,
    join: LineJoin,
) -> Result<VectorPath, PixlError> {
    if !distance.is_finite() {
        return Err(PixlError::invalid(
            "distance",
            format!("must be finite, got {distance}"),
        ));
    }
    validate_path(path, "path")?;
    let d = f64::from(distance);
    let mut out: Vec<FlatSub> = Vec::new();
    for comp in components(flats) {
        let head = flats[comp.start].op;
        // The first loop emitted for a component carries its op.
        let mut op = head;
        for f in &flats[comp.clone()] {
            let mut pts = f.pts.clone();
            dedup(&mut pts, f.closed);
            if !f.closed || pts.len() < 3 {
                continue;
            }
            // Straight-run flattening points carry no offset information and
            // would fold back along the inner edge near a corner.
            let pts = drop_collinear(&pts, true);
            if pts.len() < 3 {
                continue;
            }
            let (sig_in, probe) = inward(&pts);
            let hole = is_hole(flats, &comp, probe, path.fill_rule) != path.inverted;
            let sigma = if (d >= 0.0) != hole { -sig_in } else { sig_in };
            let mags = vec![d.abs(); pts.len()];
            let ring = offset_ring(&pts, sigma, &mags, join, 10.0, Ring::Offset);
            if ring.len() >= 3 {
                out.push((ring, true, op));
                op = PathOp::Join;
            }
        }
    }
    to_path(out, path.fill_rule, path.inverted)
}

/// Whether growing the path's filled area shrinks the loop whose interior
/// holds `probe`, a loop of component `comp`: its component leaves the
/// interior empty, or the component's op takes its fill away.
fn is_hole(flats: &[Flat], comp: &std::ops::Range<usize>, probe: P, rule: DocFillRule) -> bool {
    let winding: i32 = flats[comp.clone()]
        .iter()
        .filter(|f| f.pts.len() >= 2)
        .map(|f| loop_winding(probe, &f.pts))
        .sum();
    let empty = match rule {
        DocFillRule::NonZero => winding == 0,
        DocFillRule::EvenOdd => winding % 2 == 0,
    };
    let takes_away = match flats[comp.start].op {
        PathOp::Combine | PathOp::Join | PathOp::Intersect => false,
        PathOp::Subtract => true,
        PathOp::Exclude => {
            let before = loops_near(&flats[..comp.start], probe[1]);
            field_of(probe, &before, rule, false) > 0.5
        }
    };
    empty != takes_away
}

// ── Booleans by raster + marching squares ──────────────────────────────

/// How two filled paths combine in [`boolean_outlines`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum BoolOp {
    /// The area in either path.
    Union,
    /// The area in both.
    Intersect,
    /// The first path's area without the second's.
    Subtract,
    /// The area in exactly one of the two.
    Xor,
}

/// The grid cap for [`boolean_outlines`]: nodes (not cells) a call may sample.
const MAX_BOOLEAN_NODES: usize = 8_388_608;

/// Four directions round a node, turned off the axes and diagonals so that
/// none runs along a common shared edge.
const AROUND: [P; 4] = [[1.0, 0.37], [-0.37, 1.0], [-1.0, -0.37], [0.37, -1.0]];

/// Combine two paths' fills (`a` op `b`) by sampling both fills on a
/// grid at `resolution` pixels per user unit (finite, `> 0`) and
/// tracing the combined region's contours with marching squares
/// (linear interpolation on cell edges). Each operand is filled exactly
/// as the document rasteriser fills it — components, `PathOp`s, fill
/// rule and `inverted` included — through its distance field
/// ([`field_of`]` − ½`), and the two fields combine as signed-distance
/// fields (`max`/`min`/`min(fa, −fb)`, xor as
/// `min(max(fa, fb), −min(fa, fb))`), so contours land on the true
/// edges to within a cell.
///
/// A node where the two fields cancel exactly (an edge the shapes share)
/// is decided by sampling just around it.
///
/// The output's subpaths are closed corner-knot loops in one component
/// (the later ones `Join`ed) under [`DocFillRule::EvenOdd`], so holes work
/// whatever the winding; an unbounded result (from `inverted` operands) is
/// stated `inverted`. This
/// is the stated, resolution-dependent boolean: features thinner than
/// a grid cell (a hairline sliver, a sharp spike) can shrink, vanish,
/// or change topology, and diagonal edges come back faceted at the
/// grid pitch. It is not an exact arrangement.
pub(crate) fn boolean_outlines(
    (a, flats_a): (&VectorPath, &[Flat]),
    (b, flats_b): (&VectorPath, &[Flat]),
    op: BoolOp,
    resolution: f32,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<VectorPath, PixlError> {
    if !resolution.is_finite() || resolution <= 0.0 {
        return Err(PixlError::invalid(
            "resolution",
            format!("must be finite and greater than 0 px per user unit, got {resolution}"),
        ));
    }
    validate_path(a, "a")?;
    validate_path(b, "b")?;
    let cell = 1.0 / f64::from(resolution);
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for path in [a, b] {
        for sp in &path.subpaths {
            for k in &sp.knots {
                for p in [k.anchor, k.in_ctrl, k.out_ctrl] {
                    lo[0] = lo[0].min(f64::from(p[0]));
                    lo[1] = lo[1].min(f64::from(p[1]));
                    hi[0] = hi[0].max(f64::from(p[0]));
                    hi[1] = hi[1].max(f64::from(p[1]));
                }
            }
        }
    }
    if !lo[0].is_finite() {
        lo = [0.0, 0.0];
        hi = [cell, cell];
    }
    let nx = (((hi[0] - lo[0]) / cell).ceil() as usize)
        .saturating_add(3)
        .max(3);
    let ny = (((hi[1] - lo[1]) / cell).ceil() as usize)
        .saturating_add(3)
        .max(3);
    if nx.checked_mul(ny).is_none_or(|n| n > MAX_BOOLEAN_NODES) {
        return Err(PixlError::invalid(
            "resolution",
            format!(
                "the sampling grid would be {nx}×{ny} nodes, over the {MAX_BOOLEAN_NODES} limit — state a lower resolution for this pair of paths"
            ),
        ));
    }
    let origin = [lo[0] - cell, lo[1] - cell];
    let row_parts = par::map_ranges_min(
        ny,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first_row, rows| {
            let mut out = Vec::with_capacity(rows * nx);
            for j in first_row..first_row + rows {
                cancel.check("vector_ops.boolean")?;
                // The segments that can tell at this row's height, and a
                // little round it.
                let y = origin[1] + j as f64 * cell;
                let (near_a, near_b) = (loops_near(flats_a, y), loops_near(flats_b, y));
                let field_at = |p: P| {
                    let fa = f64::from(field_of(p, &near_a, a.fill_rule, a.inverted)) - 0.5;
                    let fb = f64::from(field_of(p, &near_b, b.fill_rule, b.inverted)) - 0.5;
                    match op {
                        BoolOp::Union => fa.max(fb),
                        BoolOp::Intersect => fa.min(fb),
                        BoolOp::Subtract => fa.min(-fb),
                        BoolOp::Xor => fa.max(fb).min(-fa.min(fb)),
                    }
                };
                for i in 0..nx {
                    let p = [origin[0] + i as f64 * cell, y];
                    let mut v = field_at(p);
                    // On an edge both shapes share, both fields are 0: the
                    // node is inside when everything around it is.
                    let around = |o: &P| field_at(add(p, mul(*o, cell.min(1.0) * 1e-3))) > 0.0;
                    if v.abs() <= 1e-6 && AROUND.iter().all(around) {
                        v = 0.5;
                    }
                    out.push(v);
                }
            }
            Ok::<_, PixlError>(out)
        },
    );
    let mut field: Vec<f64> = Vec::with_capacity(nx * ny);
    for part in row_parts {
        field.extend(part?);
    }
    // Marching squares. Edge keys: (0 = horizontal, 1 = vertical, id)
    // with id = j*nx + i for the edge starting at node (i, j).
    let mut crossings: HashMap<EdgeKey, P> = HashMap::new();
    let point_of = |key: EdgeKey, crossings: &mut HashMap<EdgeKey, P>| -> P {
        if let Some(&p) = crossings.get(&key) {
            return p;
        }
        let (kind, id) = key;
        let (i, j) = (id % nx, id / nx);
        let fv = |i: usize, j: usize| field[j * nx + i];
        let p = if kind == 0 {
            let (va, vb) = (fv(i, j), fv(i + 1, j));
            let t = if (va - vb).abs() > 0.0 {
                (va / (va - vb)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            [
                origin[0] + (i as f64 + t) * cell,
                origin[1] + j as f64 * cell,
            ]
        } else {
            let (va, vb) = (fv(i, j), fv(i, j + 1));
            let t = if (va - vb).abs() > 0.0 {
                (va / (va - vb)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            [
                origin[0] + i as f64 * cell,
                origin[1] + (j as f64 + t) * cell,
            ]
        };
        crossings.insert(key, p);
        p
    };
    let mut segments: Vec<Seg> = Vec::new();
    for j in 0..ny - 1 {
        cancel.check("vector_ops.boolean")?;
        for i in 0..nx - 1 {
            let v = [
                field[j * nx + i],           // TL
                field[j * nx + i + 1],       // TR
                field[(j + 1) * nx + i + 1], // BR
                field[(j + 1) * nx + i],     // BL
            ];
            let inside: Vec<bool> = v.iter().map(|&x| x > 0.0).collect();
            // Edges: 0 top (TL-TR), 1 right (TR-BR), 2 bottom (BL-BR), 3 left (TL-BL).
            let edges: [EdgeKey; 4] = [
                (0, j * nx + i),
                (1, j * nx + i + 1),
                (0, (j + 1) * nx + i),
                (1, j * nx + i),
            ];
            let crossed: Vec<usize> = [
                inside[0] != inside[1],
                inside[1] != inside[2],
                inside[3] != inside[2],
                inside[0] != inside[3],
            ]
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c)
            .map(|(e, _)| e)
            .collect();
            let seg = |e0: usize, e1: usize, segments: &mut Vec<Seg>| {
                segments.push((edges[e0], edges[e1]));
            };
            match crossed.len() {
                2 => seg(crossed[0], crossed[1], &mut segments),
                4 => {
                    // Saddle: the centre average decides the pairing.
                    let centre_in = (v[0] + v[1] + v[2] + v[3]) / 4.0 > 0.0;
                    // Cut off the two corners that disagree with the centre.
                    if inside[0] == centre_in {
                        seg(0, 1, &mut segments);
                        seg(2, 3, &mut segments);
                    } else {
                        seg(0, 3, &mut segments);
                        seg(1, 2, &mut segments);
                    }
                }
                _ => {}
            }
        }
    }
    // Stitch segments into loops by shared edge-crossing points.
    let mut adjacency: HashMap<EdgeKey, Vec<usize>> = HashMap::new();
    for (si, &(k0, k1)) in segments.iter().enumerate() {
        adjacency.entry(k0).or_default().push(si);
        adjacency.entry(k1).or_default().push(si);
    }
    let mut used = vec![false; segments.len()];
    let mut out: Vec<FlatSub> = Vec::new();
    for si in 0..segments.len() {
        cancel.check("vector_ops.boolean")?;
        if used[si] {
            continue;
        }
        used[si] = true;
        let (k0, k1) = segments[si];
        let mut keys: Vec<EdgeKey> = vec![k0, k1];
        // Walk forward from the tail until the loop closes or runs out.
        while let Some(&tail) = keys.last() {
            let Some(cands) = adjacency.get(&tail) else {
                break;
            };
            let next_seg = cands.iter().copied().find(|&s| !used[s]);
            let Some(ns) = next_seg else { break };
            used[ns] = true;
            let (s0, s1) = segments[ns];
            let other = if s0 == tail { s1 } else { s0 };
            if other == keys[0] {
                break;
            }
            keys.push(other);
        }
        // Walk backward from the head the same way (an open chain's
        // other half; a loop already closed by the forward walk).
        loop {
            if keys.len() > 1 && keys.first() == keys.last() {
                break;
            }
            let Some(&head) = keys.first() else { break };
            let Some(cands) = adjacency.get(&head).cloned() else {
                break;
            };
            let next_seg = cands.iter().copied().find(|&s| !used[s]);
            let Some(ns) = next_seg else { break };
            used[ns] = true;
            let (s0, s1) = segments[ns];
            let other = if s0 == head { s1 } else { s0 };
            if keys.last() == Some(&other) {
                break;
            }
            keys.insert(0, other);
        }
        if keys.len() >= 3 {
            let mut pts: Vec<P> = keys.iter().map(|&k| point_of(k, &mut crossings)).collect();
            dedup(&mut pts, true);
            if pts.len() >= 3 {
                let joins = if out.is_empty() {
                    PathOp::Combine
                } else {
                    PathOp::Join
                };
                out.push((pts, true, joins));
            }
        }
    }
    // The value at infinity, which the contours divide the plane against.
    let unbounded = match op {
        BoolOp::Union => a.inverted || b.inverted,
        BoolOp::Intersect => a.inverted && b.inverted,
        BoolOp::Subtract => a.inverted && !b.inverted,
        BoolOp::Xor => a.inverted != b.inverted,
    };
    to_path(out, DocFillRule::EvenOdd, unbounded)
}
