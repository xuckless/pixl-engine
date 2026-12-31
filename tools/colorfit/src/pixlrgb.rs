//! PixlRGB's primaries (Pass 78): the smallest triangles that hold every
//! colour, and the figures shown beside them.
//! This is how the candidates for the primaries were found, so
//! that the choice can be reproduced.
//!
//! - **The visible range** is the convex hull of the chromaticities of
//!   every row of the CIE 1931 2° table (360–830 nm at 1 nm,
//!   [`data::observer_table`]): every mixture of spectral lights lies on a
//!   chord between them, and the purple line closes it. Past 780 nm the
//!   table holds three significant figures, so its red end scatters by up
//!   to 0.001 in x; those rows are held as they are.
//! - **A candidate** is the triangle of least area, measured in a
//!   [`Plane`] (CIE 1931 xy, or CIE 1976 u′v′, where equal areas are
//!   closer to equally many colours to the eye), of every triangle that
//!   holds a set of chromaticities. u′v′ is a projective map of xy, so a
//!   triangle in one is a triangle in the other, and a hull's image is the
//!   hull. Each side of the triangle is a supporting line of the set's hull
//!   (a side that touched nothing could be moved in), so a triangle is
//!   three normal directions `φ`, each side `x cos φ + y sin φ = h(φ)`
//!   with `h` the hull's support function. [`smallest`] scores every
//!   triple of directions on a 1° grid that bounds a triangle, refines the
//!   eight best (each more than 6° from the others in some direction) by
//!   Nelder and Mead's simplex, and keeps the least; it reports the area
//!   each start reached, so a reader can see that they agree.
//! - **Rounded outward** to four decimals ([`round_outward`]): of every
//!   triangle whose coordinates lie within one ten-thousandth below to two
//!   above each corner's own (four values a coordinate), the least in the
//!   candidate's plane that still holds every point and keeps the
//!   candidate's own rule.
//! - **Six candidates** ([`candidates`]): the smallest in u′v′ and in xy
//!   around the visible range; the same around the visible range and the
//!   table white-balanced from tungsten (A to D65 by Bradford, where real
//!   colours lit by tungsten land after white balance); the smallest in
//!   xy with every corner at `y ≥ 0` (no primary of negative luminance);
//!   and the smallest in u′v′ around the visible range and the standard
//!   spaces' primaries as published ([`STANDARD`]), the chosen one ([`CHOSEN`]).
//! - **The standard primaries lie past the locus.** Display P3's red
//!   (0.680, 0.320) and Rec.2020's (0.708, 0.292) are published with
//!   `x + y = 1`, so `Z = 0`, which no light has: P3's lies 1.15e-4 outside
//!   the visible range and Rec.2020's 3.9e-5 (in xy), and Rec.2020's green
//!   and blue 2.9e-4 and 2.5e-4. The first five candidates do not hold them
//!   (the u′v′ one misses P3's red by 1.00e-4 and Rec.2020's by 1.45e-5).
//!   The chosen one does, so every colour of every standard space PIXL
//!   reads is positive in PixlRGB. The master's guard leaves the same
//!   region alone ([`guard_range`]).
//! - **The figures** ([`shares`], [`code_step`], [`luminance`]): how much
//!   of the visible range a triangle covers and how much of it is not a
//!   colour, in each plane; how far one 8- or 16-bit code on a pure 2.2
//!   curve moves a mid-saturated colour; and the luminance weights.
//!
//! White is D65 (0.3127, 0.3290), by decision.

use std::path::Path;

use crate::matrix::{self, M3};
use crate::{data, illuminant, lab, spectrum};

/// A chromaticity, or a point of a plane.
pub type Xy = [f64; 2];

/// D65, PixlRGB's white.
pub const D65: Xy = [0.3127, 0.3290];

/// The plane a triangle's area is measured in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plane {
    /// CIE 1931 xy.
    Xy,
    /// CIE 1976 u′v′.
    Uv,
}

impl Plane {
    /// A chromaticity's point in this plane.
    pub fn of(self, p: Xy) -> Xy {
        match self {
            Plane::Xy => p,
            Plane::Uv => uv(p),
        }
    }

    /// The chromaticity of a point of this plane.
    pub fn back(self, q: Xy) -> Xy {
        match self {
            Plane::Xy => q,
            Plane::Uv => xy_of_uv(q),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Plane::Xy => "xy",
            Plane::Uv => "u'v'",
        }
    }
}

/// CIE 1976 u′v′ of a chromaticity: `u′ = 4x/(−2x + 12y + 3)`,
/// `v′ = 9y/(−2x + 12y + 3)`.
pub fn uv(p: Xy) -> Xy {
    let d = -2.0 * p[0] + 12.0 * p[1] + 3.0;
    [4.0 * p[0] / d, 9.0 * p[1] / d]
}

/// The chromaticity of a u′v′ point: `x = 9u′/(6u′ − 16v′ + 12)`,
/// `y = 4v′/(6u′ − 16v′ + 12)`.
pub fn xy_of_uv(q: Xy) -> Xy {
    let d = 6.0 * q[0] - 16.0 * q[1] + 12.0;
    [9.0 * q[0] / d, 4.0 * q[1] / d]
}

fn cross(o: Xy, a: Xy, b: Xy) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// A polygon's signed area (shoelace): positive counter-clockwise.
pub fn area(poly: &[Xy]) -> f64 {
    let n = poly.len();
    (0..n)
        .map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        / 2.0
}

/// The convex hull, counter-clockwise, without collinear points (Andrew's
/// monotone chain).
pub fn hull(points: &[Xy]) -> Vec<Xy> {
    let mut p = points.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let mut lower: Vec<Xy> = Vec::new();
    for &q in &p {
        while let Some(&[a, b]) = lower.last_chunk()
            && cross(a, b, q) <= 0.0
        {
            lower.pop();
        }
        lower.push(q);
    }
    let mut upper: Vec<Xy> = Vec::new();
    for &q in p.iter().rev() {
        while let Some(&[a, b]) = upper.last_chunk()
            && cross(a, b, q) <= 0.0
        {
            upper.pop();
        }
        upper.push(q);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn counter_clockwise(t: [Xy; 3]) -> [Xy; 3] {
    if area(&t) > 0.0 {
        t
    } else {
        [t[0], t[2], t[1]]
    }
}

/// `subject` cut to the convex, counter-clockwise polygon `convex`
/// (Sutherland and Hodgman).
pub fn clip(subject: &[Xy], convex: &[Xy]) -> Vec<Xy> {
    let meet = |p: Xy, q: Xy, a: Xy, b: Xy| {
        let d = (p[0] - q[0]) * (a[1] - b[1]) - (p[1] - q[1]) * (a[0] - b[0]);
        let t = ((p[0] - a[0]) * (a[1] - b[1]) - (p[1] - a[1]) * (a[0] - b[0])) / d;
        [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]
    };
    let mut out = subject.to_vec();
    for i in 0..convex.len() {
        if out.is_empty() {
            break;
        }
        let (a, b) = (convex[i], convex[(i + 1) % convex.len()]);
        let input = std::mem::take(&mut out);
        let mut s = input[input.len() - 1];
        for &e in &input {
            let (e_in, s_in) = (cross(a, b, e) >= 0.0, cross(a, b, s) >= 0.0);
            if e_in {
                if !s_in {
                    out.push(meet(s, e, a, b));
                }
                out.push(e);
            } else if s_in {
                out.push(meet(s, e, a, b));
            }
            s = e;
        }
    }
    out
}

/// The smallest signed distance (in the points' own plane) from any of
/// `points` to the nearest side of triangle `t`: negative when one lies
/// outside it.
pub fn margin(t: [Xy; 3], points: &[Xy]) -> f64 {
    let t = counter_clockwise(t);
    let mut m = f64::INFINITY;
    for k in 0..3 {
        let (a, b) = (t[k], t[(k + 1) % 3]);
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        for &p in points {
            m = m.min(cross(a, b, p) / len);
        }
    }
    m
}

/// Whether a triangle holds a point (on the edge counts).
pub fn holds(t: [Xy; 3], p: Xy) -> bool {
    let t = counter_clockwise(t);
    (0..3).all(|k| cross(t[k], t[(k + 1) % 3], p) >= 0.0)
}

/// The table's chromaticities, with each row's wavelength and XYZ.
pub fn table(dir: &Path) -> Result<Vec<(f64, Xy, [f64; 3])>, String> {
    let rows = data::observer_table(&dir.join("cmf_1931.json"))?;
    Ok(rows
        .into_iter()
        .map(|(nm, xyz)| (nm, spectrum::xy(xyz), xyz))
        .collect())
}

/// The table white-balanced from tungsten: every row's XYZ through
/// Bradford's adaptation from illuminant A's white (on the harness's 5 nm
/// grid, [`spectrum::Observer::white`]) to D65 (0.3127, 0.3290).
pub fn white_balanced_from_a(dir: &Path, rows: &[(f64, Xy, [f64; 3])]) -> Result<Vec<Xy>, String> {
    let observer = data::observer(&dir.join("cmf_1931.json"))?;
    let a = observer.white(&illuminant::a());
    let to_d65 = matrix::bradford(a, matrix::xyz_of_xy(D65[0], D65[1]));
    Ok(rows
        .iter()
        .map(|&(_, _, xyz)| spectrum::xy(matrix::apply(&to_d65, xyz)))
        .collect())
}

/// The point on the convex polygon `h` furthest along direction `φ`: the
/// support function `h(φ) = max x cos φ + y sin φ`.
fn support(h: &[Xy], phi: f64) -> f64 {
    let (c, s) = (phi.cos(), phi.sin());
    h.iter()
        .map(|p| p[0] * c + p[1] * s)
        .fold(f64::NEG_INFINITY, f64::max)
}

/// The triangle of the three lines with normals `φ` at offsets `h`: corner
/// `k` is where lines `k` and `k + 1` meet.
fn triangle_of(phi: [f64; 3], h: [f64; 3]) -> Option<[Xy; 3]> {
    let mut t = [[0.0; 2]; 3];
    for k in 0..3 {
        let (a, b) = (phi[k], phi[(k + 1) % 3]);
        let (ca, sa, cb, sb) = (a.cos(), a.sin(), b.cos(), b.sin());
        let det = ca * sb - sa * cb;
        if det.abs() < 1e-12 {
            return None;
        }
        let (ha, hb) = (h[k], h[(k + 1) % 3]);
        t[k] = [(ha * sb - hb * sa) / det, (ca * hb - cb * ha) / det];
    }
    Some(t)
}

/// Three directions bound a triangle when each turn from one to the next
/// is less than a half turn.
fn bounded(phi: [f64; 3]) -> bool {
    let tau = std::f64::consts::TAU;
    let gaps = [
        (phi[1] - phi[0]).rem_euclid(tau),
        (phi[2] - phi[1]).rem_euclid(tau),
        (phi[0] - phi[2]).rem_euclid(tau),
    ];
    gaps.iter()
        .all(|&g| g > 1e-9 && g < std::f64::consts::PI - 1e-9)
}

/// What [`smallest`] found.
#[derive(Debug, Clone)]
pub struct Smallest {
    /// The triangle, in the plane it was found in.
    pub triangle: [Xy; 3],
    /// Its area.
    pub area: f64,
    /// The area each start of the simplex reached, least first.
    pub starts: Vec<f64>,
}

/// The least-area triangle around the convex polygon `h` (counter-clockwise,
/// as [`hull`] gives it) whose corners `penalty` gives 0; `penalty` is
/// positive and growing as a triangle breaks the caller's rule. `None`
/// when no triangle on the grid keeps the rule.
pub fn smallest(h: &[Xy], penalty: &dyn Fn(&[Xy; 3]) -> f64) -> Option<Smallest> {
    const STEPS: usize = 360;
    const STARTS: usize = 8;
    let step = std::f64::consts::TAU / STEPS as f64;
    let phi: Vec<f64> = (0..STEPS).map(|i| i as f64 * step).collect();
    let hs: Vec<f64> = phi.iter().map(|&p| support(h, p)).collect();
    let half = STEPS / 2;
    let mut scored: Vec<(f64, [usize; 3])> = Vec::new();
    for i in 0..STEPS {
        for j in i + 1..(i + half).min(STEPS) {
            for k in j + 1..(j + half).min(STEPS) {
                if i + STEPS - k >= half {
                    continue;
                }
                let Some(t) = triangle_of([phi[i], phi[j], phi[k]], [hs[i], hs[j], hs[k]]) else {
                    continue;
                };
                if penalty(&t) > 0.0 {
                    continue;
                }
                scored.push((area(&t).abs(), [i, j, k]));
            }
        }
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut seeds: Vec<[f64; 3]> = Vec::new();
    let apart = 6f64.to_radians();
    for &(_, [i, j, k]) in &scored {
        let p = [phi[i], phi[j], phi[k]];
        let far = |q: &[f64; 3]| {
            (0..3)
                .map(|m| {
                    (p[m] - q[m])
                        .abs()
                        .min(std::f64::consts::TAU - (p[m] - q[m]).abs())
                })
                .fold(0.0, f64::max)
                > apart
        };
        if seeds.iter().all(far) {
            seeds.push(p);
        }
        if seeds.len() >= STARTS {
            break;
        }
    }
    let score = |p: [f64; 3]| -> f64 {
        if !bounded(p) {
            return 1e9;
        }
        match triangle_of(p, p.map(|x| support(h, x))) {
            Some(t) => area(&t).abs() + 1e6 * penalty(&t),
            None => 1e9,
        }
    };
    let mut runs: Vec<(f64, [f64; 3])> = seeds
        .iter()
        .map(|&s| {
            let p = simplex(&score, s, step);
            (score(p), p)
        })
        .collect();
    runs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let &(best, p) = runs.first()?;
    let triangle = triangle_of(p, p.map(|x| support(h, x)))?;
    Some(Smallest {
        triangle,
        area: best,
        starts: runs.iter().map(|r| r.0).collect(),
    })
}

/// Nelder and Mead's simplex over three directions, with the classic
/// coefficients (reflection 1, expansion 2, contraction ½ toward the worst
/// point, shrink ½), until the values agree to 1e-15 and the corners to
/// 1e-13, or 20 000 iterations.
fn simplex(f: &dyn Fn([f64; 3]) -> f64, x0: [f64; 3], step: f64) -> [f64; 3] {
    let mut pts: Vec<[f64; 3]> = vec![x0];
    for i in 0..3 {
        let mut p = x0;
        p[i] += step;
        pts.push(p);
    }
    let mut vals: Vec<f64> = pts.iter().map(|&p| f(p)).collect();
    for _ in 0..20_000 {
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
        pts = order.iter().map(|&i| pts[i]).collect();
        vals = order.iter().map(|&i| vals[i]).collect();
        let spread = (0..3)
            .map(|j| (pts[3][j] - pts[0][j]).abs())
            .fold(0.0, f64::max);
        if (vals[3] - vals[0]).abs() < 1e-15 && spread < 1e-13 {
            break;
        }
        let c: [f64; 3] = std::array::from_fn(|j| (pts[0][j] + pts[1][j] + pts[2][j]) / 3.0);
        let along = |t: f64| -> [f64; 3] { std::array::from_fn(|j| c[j] + t * (c[j] - pts[3][j])) };
        let (xr, fr) = {
            let x = along(1.0);
            (x, f(x))
        };
        if fr < vals[0] {
            let xe = along(2.0);
            let fe = f(xe);
            (pts[3], vals[3]) = if fe < fr { (xe, fe) } else { (xr, fr) };
        } else if fr < vals[2] {
            (pts[3], vals[3]) = (xr, fr);
        } else {
            let xc = along(-0.5);
            let fc = f(xc);
            if fc < vals[3] {
                (pts[3], vals[3]) = (xc, fc);
            } else {
                for i in 1..4 {
                    pts[i] = std::array::from_fn(|j| pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]));
                    vals[i] = f(pts[i]);
                }
            }
        }
    }
    let best = (0..4)
        .min_by(|&a, &b| vals[a].total_cmp(&vals[b]))
        .unwrap_or(0);
    pts[best]
}

/// Red the corner of largest x, green of the others the one of largest
/// y, blue the last.
pub fn in_rgb_order(t: [Xy; 3]) -> [Xy; 3] {
    let r = (0..3)
        .max_by(|&a, &b| t[a][0].total_cmp(&t[b][0]))
        .unwrap_or(0);
    let rest: Vec<usize> = (0..3).filter(|&k| k != r).collect();
    let (g, b) = if t[rest[0]][1] >= t[rest[1]][1] {
        (rest[0], rest[1])
    } else {
        (rest[1], rest[0])
    };
    [t[r], t[g], t[b]]
}

/// The triangle `t` (xy) rounded outward to four decimals: of the
/// triangles whose six coordinates each lie in `{⌊10⁴v⌋ − 1, …, ⌊10⁴v⌋ + 2}
/// / 10⁴`, the least in `plane` that holds every one of `points` (xy) and
/// that `allowed` accepts; the first found on a tie, in the order the
/// coordinates and offsets are listed.
pub fn round_outward(
    t: [Xy; 3],
    points: &[Xy],
    plane: Plane,
    allowed: &dyn Fn(&[Xy; 3]) -> bool,
) -> Option<[Xy; 3]> {
    let h = hull(points);
    let options: Vec<[f64; 4]> = t
        .iter()
        .flat_map(|p| p.iter())
        .map(|&v| {
            let f = (v * 1e4).floor();
            [-1.0, 0.0, 1.0, 2.0].map(|k| (f + k) / 1e4)
        })
        .collect();
    let mut best: Option<(f64, [Xy; 3])> = None;
    for code in 0..4usize.pow(6) {
        let c: [f64; 6] = std::array::from_fn(|i| options[i][(code >> (2 * (5 - i))) & 3]);
        let q = [[c[0], c[1]], [c[2], c[3]], [c[4], c[5]]];
        if margin(q, &h) < 0.0 || !allowed(&q) {
            continue;
        }
        let a = area(&q.map(|p| plane.of(p))).abs();
        if best.is_none_or(|(b, _)| a < b) {
            best = Some((a, q));
        }
    }
    best.map(|b| b.1)
}

/// A candidate for the primaries.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// A short name for the chart page (`uv`, `xy`, `uvA`, `xyA`, `y0`,
    /// `uvS`).
    pub id: &'static str,
    pub name: &'static str,
    /// The plane its area was least in.
    pub plane: Plane,
    /// The points it holds besides the visible range: the table
    /// white-balanced from tungsten.
    pub with_tungsten: bool,
    /// Every corner at `y ≥ 0`.
    pub y_non_negative: bool,
    /// The points it holds besides the visible range: the standard spaces'
    /// primaries ([`STANDARD`]).
    pub with_standards: bool,
    /// Red, green, blue (CIE 1931 xy), rounded outward.
    pub primaries: [Xy; 3],
    /// What [`smallest`] found, before rounding.
    pub found: Smallest,
}

/// The chosen candidate (option B, 2026-10-03): the smallest in
/// u′v′ around the visible range and the standard primaries.
pub const CHOSEN: &str = "uvS";

/// The spaces whose primaries, as published, PixlRGB holds besides every
/// colour: the four PIXL names (`ColorSpaceRef`) with RGB primaries.
pub const STANDARD: [(&str, [Xy; 3]); 4] = [
    ("sRGB", [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]]),
    (
        "Display P3",
        [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
    ),
    ("Adobe RGB", [[0.64, 0.33], [0.21, 0.71], [0.15, 0.06]]),
    ("Rec.2020", [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]),
];

/// The standard primaries ([`STANDARD`]) as one list of points.
pub fn standard_primaries() -> Vec<Xy> {
    STANDARD.iter().flat_map(|s| s.1).collect()
}

/// What the master's guard counts as a colour (xy, counter-clockwise): the
/// convex hull of the visible range and the standard primaries. Every
/// chromaticity a camera, a file in a standard space or a mixture of
/// lights can state lies in it; a per-channel edit in PixlRGB can leave it.
pub fn guard_range(dir: &Path) -> Result<Vec<Xy>, String> {
    let rows = table(dir)?;
    let points: Vec<Xy> = rows
        .iter()
        .map(|r| r.1)
        .chain(standard_primaries())
        .collect();
    Ok(hull(&points))
}

/// The six candidates, from the data in `dir` (`tests/colour`).
pub fn candidates(dir: &Path) -> Result<Vec<Candidate>, String> {
    let rows = table(dir)?;
    let range: Vec<Xy> = rows.iter().map(|r| r.1).collect();
    let tungsten = white_balanced_from_a(dir, &rows)?;
    let with_tungsten: Vec<Xy> = range.iter().chain(&tungsten).copied().collect();
    let with_standards: Vec<Xy> = range.iter().copied().chain(standard_primaries()).collect();
    type Spec = (&'static str, &'static str, Plane, bool, bool, bool);
    let specs: [Spec; 6] = [
        ("uv", "Smallest in u'v'", Plane::Uv, false, false, false),
        ("xy", "Smallest in xy", Plane::Xy, false, false, false),
        (
            "uvA",
            "Smallest in u'v', tungsten too",
            Plane::Uv,
            true,
            false,
            false,
        ),
        (
            "xyA",
            "Smallest in xy, tungsten too",
            Plane::Xy,
            true,
            false,
            false,
        ),
        (
            "y0",
            "Smallest in xy, no negative luminance",
            Plane::Xy,
            false,
            true,
            false,
        ),
        (
            CHOSEN,
            "Smallest in u'v', standard primaries too (chosen)",
            Plane::Uv,
            false,
            false,
            true,
        ),
    ];
    let mut out = Vec::new();
    for (id, name, plane, tungsten, y0, standards) in specs {
        let points = if tungsten {
            &with_tungsten
        } else if standards {
            &with_standards
        } else {
            &range
        };
        let h = hull(&points.iter().map(|&p| plane.of(p)).collect::<Vec<_>>());
        let below = |t: &[Xy; 3]| -> f64 {
            if y0 {
                t.iter().map(|p| (-plane.back(*p)[1]).max(0.0)).sum()
            } else {
                0.0
            }
        };
        let found = smallest(&h, &below).ok_or_else(|| format!("{id}: no triangle on the grid"))?;
        let xy = in_rgb_order(found.triangle.map(|p| plane.back(p)));
        let keeps = |t: &[Xy; 3]| !y0 || t.iter().all(|p| p[1] >= 0.0);
        let primaries = round_outward(xy, points, plane, &keeps)
            .ok_or_else(|| format!("{id}: no rounding holds every point"))?;
        out.push(Candidate {
            id,
            name,
            plane,
            with_tungsten: tungsten,
            y_non_negative: y0,
            with_standards: standards,
            primaries,
            found,
        });
    }
    Ok(out)
}

/// The spaces a candidate is set beside (their primaries as published).
pub const REFERENCES: [(&str, [Xy; 3]); 7] = [
    ("sRGB", [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]]),
    (
        "Display P3",
        [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
    ),
    ("Adobe RGB", [[0.64, 0.33], [0.21, 0.71], [0.15, 0.06]]),
    ("Rec.2020", [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]),
    (
        "ProPhoto",
        [[0.7347, 0.2653], [0.1596, 0.8404], [0.0366, 0.0001]],
    ),
    ("ACES AP1", [[0.713, 0.293], [0.165, 0.830], [0.128, 0.044]]),
    (
        "ACES AP0",
        [[0.7347, 0.2653], [0.0, 1.0], [0.0001, -0.0770]],
    ),
];

/// How a triangle sits on the visible range, in one plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shares {
    /// The share of the visible range inside the triangle.
    pub covered: f64,
    /// The share of the triangle outside the visible range.
    pub not_a_colour: f64,
    /// The triangle's area over the visible range's.
    pub relative: f64,
}

/// [`Shares`] of triangle `t` (xy) against the visible range `range` (xy,
/// any order), measured in `plane`.
pub fn shares(t: [Xy; 3], range: &[Xy], plane: Plane) -> Shares {
    let region = hull(&range.iter().map(|&p| plane.of(p)).collect::<Vec<_>>());
    let tri = counter_clockwise(t.map(|p| plane.of(p)));
    let (whole, own) = (area(&region), area(&tri));
    let inside = area(&clip(&region, &tri)).abs();
    Shares {
        covered: inside / whole,
        not_a_colour: 1.0 - inside / own,
        relative: own / whole,
    }
}

/// The luminance weights of linear RGB on primaries `p` with white D65:
/// the Y row of RGB → XYZ.
/// `None` for primaries that do not span a plane.
pub fn luminance(p: [Xy; 3]) -> Option<[f64; 3]> {
    rgb_to_xyz(p).map(|m| m[1])
}

/// RGB → XYZ with D65 at `Y = 1`: the columns `(x, y, 1 − x − y)` of each
/// primary, each scaled so that RGB (1, 1, 1) is the white. Unlike
/// [`matrix::rgb_to_xyz`] it does not divide by a primary's `y`, so a
/// primary on `y = 0` (no luminance) is allowed.
fn rgb_to_xyz(p: [Xy; 3]) -> Option<M3> {
    let m: M3 = std::array::from_fn(|r| {
        std::array::from_fn(|c| [p[c][0], p[c][1], 1.0 - p[c][0] - p[c][1]][r])
    });
    let s = matrix::apply(&matrix::invert(&m)?, matrix::xyz_of_xy(D65[0], D65[1]));
    Some(matrix::mul(&m, &matrix::diag(s)))
}

/// One code step on a pure 2.2 curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    /// The mean of the colours' largest ΔE2000.
    pub mean: f64,
    /// The largest.
    pub max: f64,
    /// How many of the colours the primaries hold (with no negative
    /// channel).
    pub measured: usize,
}

/// How far one code moves a mid-saturated colour, in an integer file on
/// primaries `p` (white D65 at the top code) on the pure 2.2 curve:
/// twelve colours at L* 50, C*ab 40, one every 30° of hue (CIELab against
/// D65), each moved one code up and down in each channel, `v = (v^(1/2.2) ±
/// 1/(2^bits − 1))^2.2`, keeping the largest CIEDE2000; the mean and the
/// largest over the colours the primaries hold. `None` when they hold none.
pub fn code_step(p: [Xy; 3], bits: u32) -> Option<Step> {
    let to_xyz = rgb_to_xyz(p)?;
    let from_xyz = matrix::invert(&to_xyz)?;
    let white = matrix::xyz_of_xy(D65[0], D65[1]);
    let q = f64::from((1u32 << bits) - 1);
    let mut worst_of = Vec::new();
    for h in 0..12 {
        let hue = f64::from(h * 30).to_radians();
        let colour = [50.0, 40.0 * hue.cos(), 40.0 * hue.sin()];
        let rgb = matrix::apply(&from_xyz, xyz_of_lab(colour, white));
        if rgb.iter().any(|&v| v < 0.0) {
            continue;
        }
        let e = rgb.map(|v| v.powf(1.0 / 2.2));
        let mut worst: f64 = 0.0;
        for ch in 0..3 {
            for d in [-1.0, 1.0] {
                let mut moved = e;
                moved[ch] += d / q;
                let xyz = matrix::apply(&to_xyz, moved.map(|v| v.max(0.0).powf(2.2)));
                worst = worst.max(lab::delta_e_2000(colour, lab::lab(xyz, white)));
            }
        }
        worst_of.push(worst);
    }
    if worst_of.is_empty() {
        return None;
    }
    Some(Step {
        mean: worst_of.iter().sum::<f64>() / worst_of.len() as f64,
        max: worst_of.iter().copied().fold(0.0, f64::max),
        measured: worst_of.len(),
    })
}

/// XYZ of a CIELab colour against `white` ([`lab::lab`] inverted, with the
/// same constants).
pub fn xyz_of_lab(c: [f64; 3], white: [f64; 3]) -> [f64; 3] {
    const KAPPA: f64 = 24389.0 / 27.0;
    let f_inv = |f: f64| {
        if f > 6.0 / 29.0 {
            f * f * f
        } else {
            (116.0 * f - 16.0) / KAPPA
        }
    };
    let fy = (c[0] + 16.0) / 116.0;
    [
        white[0] * f_inv(fy + c[1] / 500.0),
        white[1] * f_inv(fy),
        white[2] * f_inv(fy - c[2] / 200.0),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uv_and_xy_are_each_others_inverse() {
        for p in [
            [0.3127, 0.329],
            [0.7347, 0.2653],
            [-0.3259, 1.3214],
            [0.1414, -0.0105],
        ] {
            let back = xy_of_uv(uv(p));
            assert!(
                (back[0] - p[0]).abs() < 1e-14 && (back[1] - p[1]).abs() < 1e-14,
                "{p:?} {back:?}"
            );
        }
    }

    #[test]
    fn the_smallest_triangle_around_a_triangle_is_itself() {
        let t = [[0.0, 0.0], [3.0, 0.5], [1.0, 2.0]];
        let s = smallest(&hull(&t), &|_| 0.0).unwrap();
        assert!((s.area - area(&t).abs()).abs() < 1e-9, "{s:?}");
    }

    #[test]
    fn the_smallest_triangle_around_a_square_is_twice_its_area() {
        // The least enclosing triangle of a unit square has area 2.
        let sq = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let s = smallest(&hull(&sq), &|_| 0.0).unwrap();
        assert!((s.area - 2.0).abs() < 1e-9, "{s:?}");
        assert!(margin(s.triangle, &sq) > -1e-9);
    }

    #[test]
    fn rounding_outward_keeps_every_point_and_the_rule() {
        let pts = [[0.2, 0.1], [0.6, 0.15], [0.35, 0.7], [0.5, 0.5]];
        let s = smallest(&hull(&pts), &|_| 0.0).unwrap();
        let r = round_outward(s.triangle, &pts, Plane::Xy, &|t| {
            t.iter().all(|p| p[1] >= -1.0)
        })
        .unwrap();
        assert!(margin(r, &pts) >= 0.0);
        for p in r.iter().flatten() {
            assert!(
                ((p * 1e4).round() - p * 1e4).abs() < 1e-6,
                "{p} has more than four decimals"
            );
        }
    }

    #[test]
    fn a_lab_colour_comes_back_from_its_xyz() {
        let white = matrix::xyz_of_xy(D65[0], D65[1]);
        for c in [[50.0, 40.0, -10.0], [5.0, 2.0, 1.0], [95.0, -20.0, 30.0]] {
            let back = lab::lab(xyz_of_lab(c, white), white);
            assert!(
                (0..3).all(|i| (back[i] - c[i]).abs() < 1e-10),
                "{c:?} {back:?}"
            );
        }
    }
}
