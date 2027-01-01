//! Upright: a perspective correction suggested from the picture's own lines.
//!
//! Pure and advisory, like `suggest_encode`: `convert` never calls it, and
//! the [`Transform`] it returns is the caller's to show, edit or ignore.
//!
//! # How
//!
//! The picture is read as `convert` would read it — decoded, oriented, and
//! through the same `lens` correction — and its luminance is resized so its
//! longer side is at most 1024 pixels. Straight segments are found there
//! (`crate::lines`, LSD) and kept when at least 1.5% of that side long.
//! A segment within 35° of vertical is a candidate *vertical*, within 35° of
//! horizontal a candidate *horizontal*.
//!
//! In the camera model [`Transform`] states (`f = focal × diagonal`, a
//! point `p` the ray `(p − c, f)`), parallel lines in the scene meet at a
//! vanishing point whose ray is their direction. For each family the
//! vanishing point is found robustly: every pair of the 80 longest
//! candidates proposes one (the intersection of their lines), each is scored
//! by the total length of candidates pointing at it to within 1.5°, and the
//! best — the first on a tie, pairs taken in order — is refitted twice by
//! least squares on its inliers (the smallest eigenvector of `Σ w l lᵀ`, `l`
//! each line's normalised coefficients, `w` its length). Then:
//!
//! * `Level`: the roll `γ` that makes the lines within 20° of vertical or
//!   horizontal exactly so — the length-weighted median of their individual
//!   answers.
//! * `Vertical`: the vertical vanishing ray `u` (pointing down the picture)
//!   taken to straight down: `vertical = atan(−u_z / u_y)`, then the roll
//!   that turns what is left onto the vertical; `horizontal = 0`.
//! * `Full`: `u` and the horizontal vanishing ray `h` (pointing right) taken
//!   to down and right: the rotation whose rows are `e_x`, `e_y = u/|u|`,
//!   `e_z = e_x × e_y` (`e_x` is `h` made orthogonal to `e_y`), split into
//!   `R_z(rotate) R_x(vertical) R_y(horizontal)`. The two families must be
//!   within 15° of square in the scene (`u · h`): a building's are; lanes
//!   converging on a road are not, and neither is anything with the wrong
//!   `focal`.
//!
//! A mode the lines cannot support is refused by `mode`, saying what was
//! found — never answered with a lesser one.
//!
//! [`upright_from_lines`] is Lightroom's *Guided* Upright: the caller draws
//! the lines that should be vertical or horizontal, and the same solver runs
//! on them exactly, with no detection and no pixels.

use std::time::Instant;

use crate::color::mask::Point;
use crate::error::PixlError;
use crate::framing::Transform;

/// Which angles to solve for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum UprightMode {
    /// The roll only.
    Level,
    /// The pitch and the roll: converging verticals made parallel.
    Vertical,
    /// Pitch, yaw and roll: verticals and horizontals both.
    Full,
}

/// A straight line in the frame, as fractions of it (the axes scaled
/// independently, as a mask polygon's points are).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GuideLine {
    /// One end of the line, as fractions of the frame.
    pub from: Point,
    /// The other end, as fractions of the frame.
    pub to: Point,
}

/// What `suggest_upright` found and suggests.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct UprightReport {
    /// The suggestion: the solved angles, the request's `focal`, `aspect` 0,
    /// `scale` 1, `offset` (0, 0).
    pub transform: Transform,
    /// The frame the lines are fractions of (oriented, lens-corrected).
    pub frame_width: u32,
    /// The frame's height in pixels.
    pub frame_height: u32,
    /// Every segment the detector kept, before any was classified.
    pub segments_found: u32,
    /// The lines the answer was solved from (the inliers of each vanishing
    /// point, or the lines `Level` used), for a host to draw.
    pub vertical: Vec<GuideLine>,
    /// The same for the horizontal vanishing point.
    pub horizontal: Vec<GuideLine>,
    /// Wall-clock time spent decoding, in milliseconds.
    pub decode_ms: u64,
    /// Wall-clock time spent finding and solving the lines, in milliseconds.
    pub detect_ms: u64,
}

// ── Geometry ─────────────────────────────────────────────────────────────────

type V3 = [f64; 3];

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

fn unit(a: V3) -> Option<V3> {
    let n = norm(a);
    (n > 1e-300 && n.is_finite()).then(|| [a[0] / n, a[1] / n, a[2] / n])
}

/// A line of the frame in the camera's normalised coordinates
/// (`(p − c) / f`).
#[derive(Debug, Clone, Copy)]
struct Line {
    /// `l · (u, v, 1)` is the signed distance from the line.
    coeffs: V3,
    mid: (f64, f64),
    dir: (f64, f64),
    /// Length in frame pixels: the weight.
    weight: f64,
    /// The segment in frame pixels, for the report.
    from: (f64, f64),
    to: (f64, f64),
}

impl Line {
    fn new(from: (f64, f64), to: (f64, f64), (cx, cy): (f64, f64), f: f64) -> Option<Line> {
        let a = [(from.0 - cx) / f, (from.1 - cy) / f, 1.0];
        let b = [(to.0 - cx) / f, (to.1 - cy) / f, 1.0];
        let l = cross(a, b);
        let n = l[0].hypot(l[1]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = dx.hypot(dy);
        if !(n > 0.0 && len > 0.0) {
            return None;
        }
        Some(Line {
            coeffs: [l[0] / n, l[1] / n, l[2] / n],
            mid: ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0),
            dir: (dx / len, dy / len),
            weight: (to.0 - from.0).hypot(to.1 - from.1),
            from,
            to,
        })
    }

    /// The angle between the line and the direction from its midpoint to a
    /// vanishing point (homogeneous; at infinity when its last term is 0).
    fn residual(&self, vp: V3) -> f64 {
        let g = (vp[0] - self.mid.0 * vp[2], vp[1] - self.mid.1 * vp[2]);
        let n = g.0.hypot(g.1);
        if n < 1e-15 {
            return std::f64::consts::FRAC_PI_2;
        }
        ((self.dir.0 * g.0 + self.dir.1 * g.1).abs() / n)
            .min(1.0)
            .acos()
    }

    /// How far from vertical (`true`) or horizontal the line is, in degrees.
    fn off_axis(&self, vertical: bool) -> f64 {
        let (dx, dy) = (self.dir.0.abs(), self.dir.1.abs());
        if vertical {
            dx.atan2(dy).to_degrees()
        } else {
            dy.atan2(dx).to_degrees()
        }
    }

    /// The roll that makes this line exactly vertical or horizontal.
    fn roll(&self, vertical: bool) -> f64 {
        let (mut dx, mut dy) = self.dir;
        if vertical {
            if dy < 0.0 {
                (dx, dy) = (-dx, -dy);
            }
            (dx / dy).atan()
        } else {
            if dx < 0.0 {
                (dx, dy) = (-dx, -dy);
            }
            -(dy / dx).atan()
        }
    }
}

/// Eigenvalues and eigenvectors of a symmetric 3 × 3 matrix by cyclic
/// Jacobi rotations; the eigenvector of the smallest eigenvalue.
fn smallest_eigenvector(m: [[f64; 3]; 3]) -> V3 {
    let mut a = m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-300 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
            let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in a.iter_mut() {
                let (akp, akq) = (row[p], row[q]);
                row[p] = c * akp - s * akq;
                row[q] = s * akp + c * akq;
            }
            let (rp, rq) = (a[p], a[q]);
            a[p] = [
                c * rp[0] - s * rq[0],
                c * rp[1] - s * rq[1],
                c * rp[2] - s * rq[2],
            ];
            a[q] = [
                s * rp[0] + c * rq[0],
                s * rp[1] + c * rq[1],
                s * rp[2] + c * rq[2],
            ];
            for row in v.iter_mut() {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let k = (0..3)
        .min_by(|&i, &j| a[i][i].total_cmp(&a[j][j]))
        .unwrap_or(0);
    [v[0][k], v[1][k], v[2][k]]
}

/// The least-squares vanishing point of `lines`: the unit `v` minimising
/// `Σ w (l · v)²`.
fn fit(lines: &[&Line]) -> Option<V3> {
    if lines.len() < 2 {
        return None;
    }
    let mut m = [[0f64; 3]; 3];
    for l in lines {
        for (r, row) in m.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v += l.weight * l.coeffs[r] * l.coeffs[c];
            }
        }
    }
    unit(smallest_eigenvector(m))
}

/// Inliers of a vanishing point: lines pointing at it within `tolerance`.
fn inliers(lines: &[Line], vp: V3, tolerance: f64) -> Vec<&Line> {
    lines
        .iter()
        .filter(|l| l.residual(vp) < tolerance)
        .collect()
}

const INLIER: f64 = 1.5 * std::f64::consts::PI / 180.0;
const CANDIDATES: usize = 80;

/// A vanishing point that the most line length agrees on, and its inliers.
fn robust_vp(lines: &[Line]) -> Option<(V3, Vec<&Line>)> {
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|&a, &b| lines[b].weight.total_cmp(&lines[a].weight).then(a.cmp(&b)));
    order.truncate(CANDIDATES);
    let mut best: Option<(f64, V3)> = None;
    for (n, &i) in order.iter().enumerate() {
        for &j in &order[n + 1..] {
            let Some(vp) = unit(cross(lines[i].coeffs, lines[j].coeffs)) else {
                continue;
            };
            let score: f64 = lines
                .iter()
                .filter(|l| l.residual(vp) < INLIER)
                .map(|l| l.weight)
                .sum();
            if best.is_none_or(|(s, _)| score > s) {
                best = Some((score, vp));
            }
        }
    }
    let (_, mut vp) = best?;
    for _ in 0..2 {
        let found = inliers(lines, vp, INLIER);
        vp = fit(&found)?;
    }
    let found = inliers(lines, vp, INLIER);
    (found.len() >= 2).then_some((vp, found))
}

/// The length-weighted median of `(value, weight)` pairs (the lower one on
/// an exact split).
fn weighted_median(mut items: Vec<(f64, f64)>) -> Option<f64> {
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = items.iter().map(|i| i.1).sum();
    let mut run = 0.0;
    for (v, w) in &items {
        run += w;
        if run >= total / 2.0 {
            return Some(*v);
        }
    }
    None
}

/// Pitch and roll taking the vertical vanishing ray `u` to straight down.
fn vertical_angles(u: V3) -> (f64, f64) {
    let u = if u[1] < 0.0 { [-u[0], -u[1], -u[2]] } else { u };
    let alpha = (-u[2] / u[1]).atan();
    let y = u[1] * alpha.cos() - u[2] * alpha.sin();
    let gamma = (u[0] / y).atan();
    (alpha, gamma)
}

/// Yaw and roll taking the horizontal vanishing ray `h` to straight right.
fn horizontal_angles(h: V3) -> (f64, f64) {
    let h = if h[0] < 0.0 { [-h[0], -h[1], -h[2]] } else { h };
    let beta = (h[2] / h[0]).atan();
    let x = h[0] * beta.cos() + h[2] * beta.sin();
    let gamma = (-h[1] / x).atan();
    (beta, gamma)
}

/// Pitch, yaw and roll taking `u` down and `h` right.
fn full_angles(u: V3, h: V3) -> Option<(f64, f64, f64)> {
    let u = if u[1] < 0.0 { [-u[0], -u[1], -u[2]] } else { u };
    let h = if h[0] < 0.0 { [-h[0], -h[1], -h[2]] } else { h };
    let ey = unit(u)?;
    let d = dot(h, ey);
    let ex = unit([h[0] - d * ey[0], h[1] - d * ey[1], h[2] - d * ey[2]])?;
    let ez = cross(ex, ey);
    if ez[2] <= 0.0 {
        return None;
    }
    // R's rows are ex, ey, ez; R = R_z(γ) R_x(α) R_y(β).
    let alpha = ez[1].clamp(-1.0, 1.0).asin();
    let beta = (-ez[0]).atan2(ez[2]);
    let gamma = (-ex[1]).atan2(ey[1]);
    Some((alpha, beta, gamma))
}

/// How square two vanishing rays are, in degrees (`0..=90`): the angle
/// between the directions of the two line families in the scene, 90 for a
/// building's verticals and horizontals seen with the right focal length.
fn squareness(u: V3, h: V3) -> f64 {
    (dot(u, h).abs() / (norm(u) * norm(h)))
        .min(1.0)
        .acos()
        .to_degrees()
}

/// `Full` is refused when its two families are further than this from
/// square: what it found is not a building's verticals and horizontals (the
/// lanes of a road converge like verticals), or `focal` is not the lens's.
const SQUARE_WITHIN: f64 = 15.0;

/// A transform from solved angles (radians), checked against what a
/// [`Transform`] takes.
fn transform_of(
    (vertical, horizontal, rotate): (f64, f64, f64),
    focal: f32,
    field: &str,
) -> Result<Transform, PixlError> {
    let t = Transform {
        vertical: vertical.to_degrees() as f32,
        horizontal: horizontal.to_degrees() as f32,
        rotate: rotate.to_degrees() as f32,
        focal,
        aspect: 0.0,
        scale: 1.0,
        offset: Point { x: 0.0, y: 0.0 },
    };
    // NaN-aware (Pass 98): a ray along an axis gives 0/0, and an angle
    // that is not a number is beyond what a Transform takes.
    if !(t.vertical.abs() <= 80.0 && t.horizontal.abs() <= 80.0 && t.rotate.abs() <= 45.0) {
        return Err(PixlError::unsupported(
            "upright",
            format!(
                "{field}: the lines ask for vertical {:.1}°, horizontal {:.1}°, rotate {:.1}°, beyond what a Transform takes (±80°, ±80°, ±45°) — check focal, or the lines",
                t.vertical, t.horizontal, t.rotate
            ),
        ));
    }
    Ok(t)
}

fn check_focal(focal: f32) -> Result<(), PixlError> {
    if !(focal.is_finite() && (0.05..=20.0).contains(&focal)) {
        return Err(PixlError::invalid(
            "focal",
            format!("must be 0.05–20 (a fraction of the diagonal), got {focal}"),
        ));
    }
    Ok(())
}

/// A guided Upright: the transform that makes the caller's lines vertical
/// or horizontal, whichever each is nearer (a line within 45° of vertical
/// should be vertical). Two or more of each give pitch, yaw and roll; two
/// or more verticals alone pitch and roll; two or more horizontals alone yaw
/// and roll; one or two lines that are not two of a kind, the roll alone.
/// The lines are fractions of a `frame_width × frame_height` frame (the one
/// the transform will apply to: oriented, lens-corrected). Pure: reads
/// nothing.
pub fn upright_from_lines(
    lines: Vec<GuideLine>,
    frame_width: u32,
    frame_height: u32,
    focal: f32,
) -> Result<Transform, PixlError> {
    check_focal(focal)?;
    if frame_width == 0 || frame_height == 0 {
        return Err(PixlError::invalid(
            "frame_width",
            format!("the frame must have a size, got {frame_width}x{frame_height}"),
        ));
    }
    if lines.is_empty() || lines.len() > 16 {
        return Err(PixlError::invalid(
            "lines",
            format!("takes 1–16 lines, got {}", lines.len()),
        ));
    }
    let (w, h) = (frame_width as f64, frame_height as f64);
    let f = focal as f64 * w.hypot(h);
    let mut verticals = Vec::new();
    let mut horizontals = Vec::new();
    for (i, g) in lines.iter().enumerate() {
        for (name, v) in [
            ("from.x", g.from.x),
            ("from.y", g.from.y),
            ("to.x", g.to.x),
            ("to.y", g.to.y),
        ] {
            if !v.is_finite() {
                return Err(PixlError::invalid(
                    &format!("lines[{i}].{name}"),
                    format!("must be finite, got {v}"),
                ));
            }
        }
        let from = (g.from.x as f64 * w, g.from.y as f64 * h);
        let to = (g.to.x as f64 * w, g.to.y as f64 * h);
        let line = Line::new(from, to, (w / 2.0, h / 2.0), f)
            .ok_or_else(|| PixlError::invalid(&format!("lines[{i}]"), "has no length"))?;
        if line.off_axis(true) <= 45.0 {
            verticals.push(line);
        } else {
            horizontals.push(line);
        }
    }
    let fit_all = |ls: &[Line]| fit(&ls.iter().collect::<Vec<_>>());
    let angles = match (verticals.len(), horizontals.len()) {
        (v, hz) if v >= 2 && hz >= 2 => {
            let (Some(u), Some(hv)) = (fit_all(&verticals), fit_all(&horizontals)) else {
                return Err(PixlError::invalid("lines", "the lines meet nowhere"));
            };
            let square = squareness(u, hv);
            if square < 90.0 - SQUARE_WITHIN {
                return Err(PixlError::invalid(
                    "lines",
                    format!(
                        "the vertical and the horizontal lines are {square:.1}° apart in the scene, not square — check the lines, or focal"
                    ),
                ));
            }
            full_angles(u, hv).ok_or_else(|| {
                PixlError::invalid(
                    "lines",
                    "the vertical and horizontal lines ask for a camera turned past sideways — check them, or focal",
                )
            })?
        }
        (v, 0) if v >= 2 => {
            let u = fit_all(&verticals)
                .ok_or_else(|| PixlError::invalid("lines", "the lines meet nowhere"))?;
            let (a, g) = vertical_angles(u);
            (a, 0.0, g)
        }
        (0, hz) if hz >= 2 => {
            let hv = fit_all(&horizontals)
                .ok_or_else(|| PixlError::invalid("lines", "the lines meet nowhere"))?;
            let (b, g) = horizontal_angles(hv);
            (0.0, b, g)
        }
        (v, hz) if v <= 1 && hz <= 1 => {
            let rolls: Vec<f64> = verticals
                .iter()
                .map(|l| l.roll(true))
                .chain(horizontals.iter().map(|l| l.roll(false)))
                .collect();
            (0.0, 0.0, rolls.iter().sum::<f64>() / rolls.len() as f64)
        }
        (v, hz) => {
            return Err(PixlError::invalid(
                "lines",
                format!(
                    "{v} vertical and {hz} horizontal line(s): a single line of one kind beside two or more of the other says nothing the solver can use — draw a second one for pitch, yaw and roll, or remove it"
                ),
            ));
        }
    };
    transform_of(angles, focal, "lines")
}

// ── From the picture ─────────────────────────────────────────────────────────

/// The longest side lines are detected at.
const DETECT_SIDE: u32 = 1024;
/// Candidates within this many degrees of vertical or horizontal.
const CANDIDATE_DEGREES: f64 = 35.0;
/// `Level` reads lines within this many degrees of an axis.
const LEVEL_DEGREES: f64 = 20.0;

/// [`suggest_upright`] on a frame: its lines found in its display
/// luminance, the correction `mode` asks for at `focal`.
pub(crate) fn upright_of(
    frame: &crate::analysis_frame::LinearFrame,
    mode: UprightMode,
    focal: f32,
    threads: usize,
) -> Result<UprightReport, PixlError> {
    check_focal(focal)?;
    let (luma, fw, fh) = (display_luma(frame), frame.width, frame.height);
    let decode_ms = frame.decode_ms;

    let started = Instant::now();
    let scale = (DETECT_SIDE as f64 / fw.max(fh) as f64).min(1.0);
    let (dw, dh) = (
        ((fw as f64 * scale).round() as u32).max(3),
        ((fh as f64 * scale).round() as u32).max(3),
    );
    let small = crate::resize::resize_f32(
        luma,
        fw,
        fh,
        1,
        dw,
        dh,
        crate::request::Resampler::Lanczos3,
        threads,
    )?;
    let segments = crate::lines::detect(&small, dw as usize, dh as usize, threads);
    let detect_ms = started.elapsed().as_millis() as u64;

    let (w, h) = (fw as f64, fh as f64);
    let (sx, sy) = (w / dw as f64, h / dh as f64);
    let f = focal as f64 * w.hypot(h);
    let min_length = 0.015 * dw.max(dh) as f64;
    let lines: Vec<Line> = segments
        .iter()
        .filter(|s| s.length() >= min_length)
        .filter_map(|s| {
            Line::new(
                (s.x1 * sx, s.y1 * sy),
                (s.x2 * sx, s.y2 * sy),
                (w / 2.0, h / 2.0),
                f,
            )
        })
        .collect();
    let verticals: Vec<Line> = lines
        .iter()
        .copied()
        .filter(|l| l.off_axis(true) <= CANDIDATE_DEGREES)
        .collect();
    let horizontals: Vec<Line> = lines
        .iter()
        .copied()
        .filter(|l| l.off_axis(false) <= CANDIDATE_DEGREES)
        .collect();

    let refuse = |what: String| {
        PixlError::unsupported(
            "upright",
            format!(
                "mode: {what} — ask for a lesser mode, or draw the lines with upright_from_lines"
            ),
        )
    };
    let (angles, used_v, used_h): (_, Vec<&Line>, Vec<&Line>) = match mode {
        UprightMode::Level => {
            let used_v: Vec<&Line> = verticals
                .iter()
                .filter(|l| l.off_axis(true) <= LEVEL_DEGREES)
                .collect();
            let used_h: Vec<&Line> = horizontals
                .iter()
                .filter(|l| l.off_axis(false) <= LEVEL_DEGREES)
                .collect();
            let rolls: Vec<(f64, f64)> = used_v
                .iter()
                .map(|l| (l.roll(true), l.weight))
                .chain(used_h.iter().map(|l| (l.roll(false), l.weight)))
                .collect();
            let gamma = weighted_median(rolls).ok_or_else(|| {
                refuse(format!(
                    "Level found no line within {LEVEL_DEGREES}° of vertical or horizontal among {} segment(s)",
                    segments.len()
                ))
            })?;
            ((0.0, 0.0, gamma), used_v, used_h)
        }
        UprightMode::Vertical => {
            let (u, found) = robust_vp(&verticals).ok_or_else(|| {
                refuse(format!(
                    "Vertical needs two or more vertical lines that meet, and found {} candidate(s)",
                    verticals.len()
                ))
            })?;
            let (a, g) = vertical_angles(u);
            ((a, 0.0, g), found, Vec::new())
        }
        UprightMode::Full => {
            let (u, found_v) = robust_vp(&verticals).ok_or_else(|| {
                refuse(format!(
                    "Full needs two or more vertical lines that meet, and found {} candidate(s)",
                    verticals.len()
                ))
            })?;
            let (hv, found_h) = robust_vp(&horizontals).ok_or_else(|| {
                refuse(format!(
                    "Full needs two or more horizontal lines that meet, and found {} candidate(s)",
                    horizontals.len()
                ))
            })?;
            let square = squareness(u, hv);
            if square < 90.0 - SQUARE_WITHIN {
                return Err(refuse(format!(
                    "Full found vertical and horizontal line families {square:.1}° apart in the scene, not square (within {SQUARE_WITHIN}°) — the picture may have no true verticals (a road's lanes converge like them), or focal is not the lens's"
                )));
            }
            // Squareness is only as good as the vanishing points it is
            // computed from: a family of a few short, nearly parallel
            // fragments has a vanishing point that rests on any one of
            // them (dropping it swings the ray by tens of degrees), and
            // such a family cannot show the two are square. Refuse, by
            // the same name, when a leave-one-out refit swings either
            // vanishing ray by more than the squareness tolerance.
            let swing = |found: &[&Line], vp: V3| -> f64 {
                if found.len() < 3 {
                    return f64::INFINITY;
                }
                let mut worst = 0.0f64;
                for skip in 0..found.len() {
                    let rest: Vec<&Line> = found
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != skip)
                        .map(|(_, l)| *l)
                        .collect();
                    let Some(v) = fit(&rest) else {
                        return f64::INFINITY;
                    };
                    let d = (dot(v, vp).abs() / (norm(v) * norm(vp))).min(1.0);
                    worst = worst.max(d.acos().to_degrees());
                }
                worst
            };
            let (swing_v, swing_h) = (swing(&found_v, u), swing(&found_h, hv));
            if swing_v > SQUARE_WITHIN || swing_h > SQUARE_WITHIN {
                let (what, s) = if swing_v >= swing_h {
                    ("vertical", swing_v)
                } else {
                    ("horizontal", swing_h)
                };
                return Err(refuse(format!(
                    "Full found vertical and horizontal line families {square:.1}° apart in the scene, not square within {SQUARE_WITHIN}° on this evidence: the {what} vanishing point rests on too few lines — dropping one swings it by {s:.1}° — the picture may have no true verticals (a road's lanes converge like them), or focal is not the lens's"
                )));
            }
            let angles = full_angles(u, hv).ok_or_else(|| {
                refuse("Full found vertical and horizontal lines that ask for a camera turned past sideways".to_string())
            })?;
            (angles, found_v, found_h)
        }
    };
    let transform = transform_of(angles, focal, "mode")?;
    let guide = |l: &&Line| GuideLine {
        from: Point {
            x: (l.from.0 / w) as f32,
            y: (l.from.1 / h) as f32,
        },
        to: Point {
            x: (l.to.0 / w) as f32,
            y: (l.to.1 / h) as f32,
        },
    };
    Ok(UprightReport {
        transform,
        frame_width: fw,
        frame_height: fh,
        segments_found: segments.len() as u32,
        vertical: used_v.iter().map(guide).collect(),
        horizontal: used_h.iter().map(guide).collect(),
        decode_ms,
        detect_ms,
    })
}

/// The frame's luminance as a display would show it: the working space's
/// luminance through the sRGB curve, `0..=1`.
fn display_luma(frame: &crate::analysis_frame::LinearFrame) -> Vec<f32> {
    let encode = |y: f32| {
        let y = y.clamp(0.0, 1.0);
        if y <= 0.003_130_8 {
            12.92 * y
        } else {
            1.055 * y.powf(1.0 / 2.4) - 0.055
        }
    };
    let w = crate::color::pixlrgb::luma();
    match frame.channels {
        1 => frame.samples.iter().map(|&y| encode(y)).collect(),
        _ => frame
            .samples
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| encode(w[0] * p[0] + w[1] * p[1] + w[2] * p[2]))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of a scene with verticals and horizontals, seen through a
    /// camera turned by `(α, β, γ)`: where do the scene's lines land?
    fn project(t: &Transform, w: u32, h: u32, p: (f64, f64)) -> (f64, f64) {
        // The transform maps picture → corrected; the picture point of a
        // corrected point is the inverse.
        let inv = crate::framing::invert3(&t.homography(w, h)).unwrap();
        let x = inv[0][0] * p.0 + inv[0][1] * p.1 + inv[0][2];
        let y = inv[1][0] * p.0 + inv[1][1] * p.1 + inv[1][2];
        let z = inv[2][0] * p.0 + inv[2][1] * p.1 + inv[2][2];
        (x / z, y / z)
    }

    #[test]
    fn guided_lines_give_back_the_transform_that_bent_them() {
        let (w, h) = (1200u32, 800u32);
        let truth = Transform {
            vertical: 12.0,
            horizontal: -7.0,
            rotate: 2.5,
            focal: 0.8,
            ..Transform::IDENTITY
        };
        let line = |a: (f64, f64), b: (f64, f64)| {
            let (pa, pb) = (project(&truth, w, h, a), project(&truth, w, h, b));
            GuideLine {
                from: Point {
                    x: (pa.0 / w as f64) as f32,
                    y: (pa.1 / h as f64) as f32,
                },
                to: Point {
                    x: (pb.0 / w as f64) as f32,
                    y: (pb.1 / h as f64) as f32,
                },
            }
        };
        let lines = vec![
            line((300.0, 150.0), (300.0, 650.0)),
            line((900.0, 150.0), (900.0, 650.0)),
            line((250.0, 200.0), (950.0, 200.0)),
            line((250.0, 600.0), (950.0, 600.0)),
        ];
        let got = upright_from_lines(lines.clone(), w, h, 0.8).unwrap();
        for (a, b, name) in [
            (got.vertical, truth.vertical, "vertical"),
            (got.horizontal, truth.horizontal, "horizontal"),
            (got.rotate, truth.rotate, "rotate"),
        ] {
            assert!((a - b).abs() < 2e-3, "{name}: {a} for {b}");
        }
        // Verticals alone: pitch and roll of a camera with no yaw.
        let tilt = Transform {
            horizontal: 0.0,
            ..truth
        };
        let line2 = |a: (f64, f64), b: (f64, f64)| {
            let (pa, pb) = (project(&tilt, w, h, a), project(&tilt, w, h, b));
            GuideLine {
                from: Point {
                    x: (pa.0 / w as f64) as f32,
                    y: (pa.1 / h as f64) as f32,
                },
                to: Point {
                    x: (pb.0 / w as f64) as f32,
                    y: (pb.1 / h as f64) as f32,
                },
            }
        };
        let got = upright_from_lines(
            vec![
                line2((300.0, 150.0), (300.0, 650.0)),
                line2((900.0, 150.0), (900.0, 650.0)),
            ],
            w,
            h,
            0.8,
        )
        .unwrap();
        assert!((got.vertical - 12.0).abs() < 2e-3, "{got:?}");
        assert!((got.rotate - 2.5).abs() < 2e-3, "{got:?}");
        assert_eq!(got.horizontal, 0.0);
        // One line: the roll alone.
        let level = upright_from_lines(
            vec![GuideLine {
                from: Point { x: 0.1, y: 0.5 },
                to: Point {
                    x: 0.9,
                    y: 0.5 + 0.8 * (1200.0 / 800.0) * 0.05f32.tan(),
                },
            }],
            w,
            h,
            1.0,
        )
        .unwrap();
        assert!(
            (level.rotate + 0.05f32.to_degrees()).abs() < 1e-3,
            "{level:?}"
        );
        // One of a kind beside two of the other is refused.
        match upright_from_lines(lines[..3].to_vec(), w, h, 0.8) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "lines"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_eigenvector_is_the_smallest() {
        let m = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 0.1]];
        let v = smallest_eigenvector(m);
        let mv = [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ];
        let lambda = dot(v, mv);
        for k in 0..3 {
            assert!((mv[k] - lambda * v[k]).abs() < 1e-12);
        }
        assert!(lambda < 0.1);
    }
}
