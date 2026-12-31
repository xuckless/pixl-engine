//! Straight line segments in a picture: LSD, the line segment detector of
//! von Gioi, Jakubowicz, Morel and Randall ("LSD: a Line Segment Detector",
//! Image Processing On Line 2 (2012), pp. 35–55), written from the paper —
//! not ported from its reference code — and without its rectangle
//! refinement step.
//!
//! On a luminance image in `0..=1`:
//!
//! 1. **Gradient** on 2 × 2 blocks: with `a = I(x+1, y+1) − I(x, y)` and
//!    `b = I(x+1, y) − I(x, y+1)`, `gx = a + b`, `gy = a − b`, magnitude
//!    `√((gx² + gy²) / 4)`, and the *level-line* angle `atan2(gx, −gy)`.
//!    Pixels whose magnitude is at most `ρ = q / sin τ` (`q = 2/255`, the
//!    quantisation error of 8-bit samples; `τ = 22.5°`) have no angle.
//! 2. **Seeds** in decreasing gradient magnitude (ties in index order), each
//!    grown into a **line-support region**: 8-connected pixels whose angle is
//!    within `τ` of the region's, the region's angle the direction of the
//!    summed unit vectors, updated at every pixel added.
//! 3. A region smaller than `−log₁₀ N / log₁₀ p` pixels cannot be meaningful
//!    and is dropped (`N = (W H)^(5/2) · 11` tests, `p = τ / π`).
//! 4. **The rectangle**: centred on the magnitude-weighted centre of mass,
//!    along the principal axis of the region's magnitude-weighted inertia
//!    (turned by π if that disagrees with the region's angle by more than
//!    `τ`), as long and as wide as the region's projections.
//! 5. **Validation** by the number of false alarms: of the `n` pixels in the
//!    rectangle, `k` have an angle within `τ` of its; the segment is kept
//!    when `N · B(n, k, p) ≤ 1`, `B` the binomial tail.
//!
//! Everything is sequential after the gradient, so the segments are the same
//! whatever the thread count.

use std::f64::consts::PI;

/// A segment in the image's pixel-edge coordinates (pixel `k`'s centre at
/// `k + ½`), with the width of its rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Segment {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub width: f64,
    /// `−log₁₀ NFA`: how far from chance it is (0 is the threshold).
    pub significance: f64,
}

impl Segment {
    pub(crate) fn length(&self) -> f64 {
        (self.x2 - self.x1).hypot(self.y2 - self.y1)
    }
}

const TAU_DEGREES: f64 = 22.5;
const QUANT: f64 = 2.0 / 255.0;
const NOT_DEF: f64 = -1024.0;

/// Whether angle `a` is within `prec` of `theta`, both level-line angles.
#[inline]
fn aligned(a: f64, theta: f64, prec: f64) -> bool {
    if a == NOT_DEF {
        return false;
    }
    let mut d = (theta - a).abs();
    if d > 1.5 * PI {
        d = (d - 2.0 * PI).abs();
    }
    d <= prec
}

/// The absolute difference of two angles, in `0..=π`.
fn angle_diff(a: f64, b: f64) -> f64 {
    let mut d = a - b;
    while d <= -PI {
        d += 2.0 * PI;
    }
    while d > PI {
        d -= 2.0 * PI;
    }
    d.abs()
}

/// `ln Γ(x)` for `x > 0`: Lanczos' approximation (the coefficients LSD's
/// paper cites).
fn log_gamma(x: f64) -> f64 {
    const Q: [f64; 7] = [
        75122.6331530,
        80916.6278952,
        36308.2951477,
        8687.24529705,
        1168.92649479,
        83.8676043424,
        2.50662827511,
    ];
    let mut a = (x + 0.5) * (x + 5.5).ln() - (x + 5.5);
    let mut b = 0.0;
    for (n, q) in Q.iter().enumerate() {
        a -= (x + n as f64).ln();
        b += q * x.powi(n as i32);
    }
    a + b.ln()
}

/// `−log₁₀ NFA` for `k` aligned points of `n`, probability `p`, `log₁₀ N`
/// tests: the binomial tail summed from `k` until the rest is below a tenth
/// of the result.
fn significance(n: usize, k: usize, p: f64, log_nt: f64) -> f64 {
    if n == 0 || k == 0 {
        return -log_nt;
    }
    if n == k {
        return -log_nt - n as f64 * p.log10();
    }
    let (nf, kf) = (n as f64, k as f64);
    let p_term = p / (1.0 - p);
    let log1 = log_gamma(nf + 1.0) - log_gamma(kf + 1.0) - log_gamma(nf - kf + 1.0)
        + kf * p.ln()
        + (nf - kf) * (1.0 - p).ln();
    let mut term = log1.exp();
    if term == 0.0 {
        return if kf > nf * p {
            -log1 / std::f64::consts::LN_10 - log_nt
        } else {
            -log_nt
        };
    }
    let mut tail = term;
    for i in k + 1..=n {
        let bin = (n - i + 1) as f64 / i as f64;
        let mult = bin * p_term;
        term *= mult;
        tail += term;
        if bin < 1.0 {
            let rest = term * ((1.0 - mult.powi((n - i + 1) as i32)) / (1.0 - mult) - 1.0);
            if rest < 0.1 * (-tail.log10() - log_nt).abs() * tail {
                break;
            }
        }
    }
    -tail.log10() - log_nt
}

/// The line segments of a `w × h` luminance image (`0..=1`).
pub(crate) fn detect(img: &[f32], w: usize, h: usize, threads: usize) -> Vec<Segment> {
    if w < 3 || h < 3 || img.len() != w * h {
        return Vec::new();
    }
    let prec = PI * TAU_DEGREES / 180.0;
    let p = TAU_DEGREES / 180.0;
    let rho = QUANT / prec.sin();
    let log_nt = 5.0 * ((w as f64).log10() + (h as f64).log10()) / 2.0 + 11f64.log10();
    let min_region = (-log_nt / p.log10()).max(2.0) as usize;

    // The gradient, row by row (each row reads its own block of the image).
    let mut angle = vec![NOT_DEF; w * h];
    let mut magnitude = vec![0f64; w * h];
    {
        let mut rows: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); h - 1];
        crate::par::for_each_run(&mut rows, 1, threads, |first, run| {
            for (k, (ang, mag)) in run.iter_mut().enumerate() {
                let y = first + k;
                ang.resize(w, NOT_DEF);
                mag.resize(w, 0.0);
                for x in 0..w - 1 {
                    let at = |xx: usize, yy: usize| img[yy * w + xx] as f64;
                    let a = at(x + 1, y + 1) - at(x, y);
                    let b = at(x + 1, y) - at(x, y + 1);
                    let (gx, gy) = (a + b, a - b);
                    let m = ((gx * gx + gy * gy) / 4.0).sqrt();
                    mag[x] = m;
                    if m > rho {
                        ang[x] = gx.atan2(-gy);
                    }
                }
            }
        });
        for (y, (ang, mag)) in rows.into_iter().enumerate() {
            angle[y * w..y * w + w].copy_from_slice(&ang);
            magnitude[y * w..y * w + w].copy_from_slice(&mag);
        }
    }

    // Seeds, strongest first.
    let mut order: Vec<usize> = (0..w * h).filter(|&i| angle[i] != NOT_DEF).collect();
    order.sort_by(|&a, &b| magnitude[b].total_cmp(&magnitude[a]).then(a.cmp(&b)));

    let mut used = vec![false; w * h];
    let mut segments = Vec::new();
    let mut region: Vec<usize> = Vec::new();
    for &seed in &order {
        if used[seed] {
            continue;
        }
        // Grow the line-support region.
        region.clear();
        region.push(seed);
        used[seed] = true;
        let mut theta = angle[seed];
        let (mut sx, mut sy) = (theta.cos(), theta.sin());
        let mut i = 0;
        while i < region.len() {
            let (x, y) = ((region[i] % w) as i64, (region[i] / w) as i64);
            for dy in -1..=1i64 {
                for dx in -1..=1i64 {
                    let (xx, yy) = (x + dx, y + dy);
                    if xx < 0 || yy < 0 || xx >= w as i64 || yy >= h as i64 {
                        continue;
                    }
                    let at = yy as usize * w + xx as usize;
                    if used[at] || !aligned(angle[at], theta, prec) {
                        continue;
                    }
                    used[at] = true;
                    region.push(at);
                    sx += angle[at].cos();
                    sy += angle[at].sin();
                    theta = sy.atan2(sx);
                }
            }
            i += 1;
        }
        if region.len() < min_region {
            continue;
        }

        // The rectangle.
        let (mut cx, mut cy, mut sum) = (0f64, 0f64, 0f64);
        for &at in &region {
            let m = magnitude[at];
            cx += (at % w) as f64 * m;
            cy += (at / w) as f64 * m;
            sum += m;
        }
        if sum <= 0.0 {
            continue;
        }
        (cx, cy) = (cx / sum, cy / sum);
        let (mut ixx, mut iyy, mut ixy) = (0f64, 0f64, 0f64);
        for &at in &region {
            let m = magnitude[at];
            let (dx, dy) = ((at % w) as f64 - cx, (at / w) as f64 - cy);
            ixx += m * dy * dy;
            iyy += m * dx * dx;
            ixy -= m * dx * dy;
        }
        let lambda = 0.5 * (ixx + iyy - ((ixx - iyy).powi(2) + 4.0 * ixy * ixy).sqrt());
        let mut axis = if ixx.abs() > iyy.abs() {
            (lambda - ixx).atan2(ixy)
        } else {
            ixy.atan2(lambda - iyy)
        };
        if angle_diff(axis, theta) > prec {
            axis += PI;
        }
        let (dx, dy) = (axis.cos(), axis.sin());
        let (mut l_min, mut l_max, mut w_min, mut w_max) = (0f64, 0f64, 0f64, 0f64);
        for &at in &region {
            let (px, py) = ((at % w) as f64 - cx, (at / w) as f64 - cy);
            let l = px * dx + py * dy;
            let t = -px * dy + py * dx;
            l_min = l_min.min(l);
            l_max = l_max.max(l);
            w_min = w_min.min(t);
            w_max = w_max.max(t);
        }
        let width = (w_max - w_min).max(1.0);

        // Validation: aligned points in the rectangle, against chance.
        let corners = [
            (cx + l_min * dx - w_min * dy, cy + l_min * dy + w_min * dx),
            (cx + l_max * dx - w_min * dy, cy + l_max * dy + w_min * dx),
            (cx + l_min * dx - w_max * dy, cy + l_min * dy + w_max * dx),
            (cx + l_max * dx - w_max * dy, cy + l_max * dy + w_max * dx),
        ];
        let bx0 = corners
            .iter()
            .map(|c| c.0)
            .fold(f64::INFINITY, f64::min)
            .floor()
            .max(0.0) as usize;
        let bx1 = (corners
            .iter()
            .map(|c| c.0)
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as usize)
            .min(w - 1);
        let by0 = corners
            .iter()
            .map(|c| c.1)
            .fold(f64::INFINITY, f64::min)
            .floor()
            .max(0.0) as usize;
        let by1 = (corners
            .iter()
            .map(|c| c.1)
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as usize)
            .min(h - 1);
        let (mut n, mut k) = (0usize, 0usize);
        for yy in by0..=by1 {
            for xx in bx0..=bx1 {
                let (px, py) = (xx as f64 - cx, yy as f64 - cy);
                let l = px * dx + py * dy;
                let t = -px * dy + py * dx;
                if l < l_min - 0.5 || l > l_max + 0.5 || t < w_min - 0.5 || t > w_max + 0.5 {
                    continue;
                }
                n += 1;
                if aligned(angle[yy * w + xx], axis, prec) {
                    k += 1;
                }
            }
        }
        let s = significance(n, k, p, log_nt);
        if s <= 0.0 {
            continue;
        }
        // Gradient pixel (x, y) sits between pixel centres x and x + 1: at
        // x + 1 in pixel-edge coordinates.
        segments.push(Segment {
            x1: cx + l_min * dx + 1.0,
            y1: cy + l_min * dy + 1.0,
            x2: cx + l_max * dx + 1.0,
            y2: cy + l_max * dy + 1.0,
            width,
            significance: s,
        });
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tilted_edge_is_found_where_it_is() {
        // A step edge through (60, 20) and (80, 100): dark left, light right,
        // antialiased by area.
        let (w, h) = (140usize, 120usize);
        let (x1, y1, x2, y2) = (60.0f64, 20.0f64, 80.0f64, 100.0f64);
        let (nx, ny) = (y2 - y1, -(x2 - x1));
        let norm = nx.hypot(ny);
        let img: Vec<f32> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let d = ((x as f64 + 0.5 - x1) * nx + (y as f64 + 0.5 - y1) * ny) / norm;
                    (0.2 + 0.6 * (d + 0.5).clamp(0.0, 1.0)) as f32
                })
            })
            .collect();
        let found = detect(&img, w, h, 3);
        let best = found
            .iter()
            .max_by(|a, b| a.length().total_cmp(&b.length()))
            .expect("a segment");
        let want = (x2 - x1).atan2(y2 - y1);
        let got = (best.x2 - best.x1).atan2(best.y2 - best.y1);
        let diff = angle_diff(got, want).min(angle_diff(got + PI, want));
        assert!(
            diff.to_degrees() < 0.5,
            "{best:?}: {:.3}°",
            diff.to_degrees()
        );
        assert!(best.length() > 150.0 * 0.4, "{best:?}");
        // The midpoint sits on the edge.
        let (mx, my) = ((best.x1 + best.x2) / 2.0, (best.y1 + best.y2) / 2.0);
        let d = ((mx - x1) * nx + (my - y1) * ny) / norm;
        assert!(d.abs() < 1.0, "{best:?} is {d} px off the edge");
        // And the thread count changes nothing.
        assert_eq!(found, detect(&img, w, h, 1));
    }

    #[test]
    fn a_flat_picture_has_no_lines() {
        let img = vec![0.5f32; 64 * 64];
        assert!(detect(&img, 64, 64, 2).is_empty());
    }

    #[test]
    fn the_binomial_tail_is_the_formula() {
        // n = 10, k = 8, p = 0.125: Σ_{i=8}^{10} C(10, i) pⁱ (1 − p)^(10−i).
        let p: f64 = 0.125;
        let c =
            |n: u64, k: u64| -> f64 { (1..=k).map(|i| (n - k + i) as f64 / i as f64).product() };
        let tail: f64 = (8..=10)
            .map(|i| c(10, i) * p.powi(i as i32) * (1.0 - p).powi(10 - i as i32))
            .sum();
        let got = significance(10, 8, p, 0.0);
        // The sum stops once what is left is under a tenth of it: within a
        // factor of 1.1, which is all a threshold at 1 needs.
        assert!(
            (got - (-tail.log10())).abs() < 1.1f64.log10(),
            "{got} vs {}",
            -tail.log10()
        );
        // All k = n: exactly pⁿ.
        assert!((significance(6, 6, p, 0.0) + 6.0 * p.log10()).abs() < 1e-12);
    }
}
