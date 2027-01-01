//! Lateral chromatic aberration, measured: how far a lens puts red and blue
//! from green, as a [`LateralCa`] for `ConvertRequest::lens`.
//!
//! Pure and advisory: `convert` never calls it, and the answer is the
//! caller's to show, edit or ignore — Lightroom's "Remove Chromatic
//! Aberration" as a measurement.
//!
//! # How
//!
//! A lens images red a little larger or smaller than green about its optical
//! centre `C`, so an edge that runs across the radial direction sits at
//! radius `r` in green and `r + s` in red. The measurement is made where
//! `convert` applies the correction: on the picture as decoded and oriented
//! (before any distortion correction), in the planes the request names
//! ([`ChannelPlanes`]): `Frame`, the **source's own linear primaries** — an
//! sRGB file's red, not the working space's — or `Camera`, a developed
//! RAW's camera planes (`Meta::camera_planes`, Pass 61), where `Develop`
//! and `Scene` measure alike. The answer is a [`LateralCa`] in the same
//! planes, so `convert` corrects where the shift was measured.
//!
//! 1. **Edges.** On a grid (every `max(2, ⌈shorter side / 1500⌉)` pixels, at
//!    least 12 from the frame's edges, and farther than a fifth of the half
//!    diagonal from `C`), green's gradient `∇G` by central differences. A
//!    point is kept when the gradient runs within 25° of the radial direction
//!    and `|∇G · r̂| ≥ 0.01`; the 20 000 strongest are measured (ties in
//!    scan order).
//! 2. **Shift.** Along the radial line through the point, green is sampled
//!    (bilinearly) every half pixel over ±5 px and differentiated; red and
//!    blue are sampled the same way at offsets `s` from −2.5 to +2.5 px in
//!    quarter pixels. The offset whose derivative profile correlates best
//!    with green's (normalised cross-correlation at least 0.8, not at the
//!    end of the search) is refined by a parabola through its neighbours:
//!    that is the channel's radial shift at the point, positive outward.
//! 3. **Fit.** `Scale`: `s = (k − 1) r` in pixels, least squares. `Poly3`
//!    (Lensfun's TCA): with `ρ = r / R` in the geometry's unit, `s / R =
//!    (v − 1) ρ + c ρ² + b ρ³`, least squares. Then the points whose residual
//!    is beyond `3 × 1.4826 × MAD` (at least 0.02 px) are dropped and the fit
//!    is made again, once.
//!
//! The report gives the RMS shift before and the RMS residual after, per
//! channel, over the points kept. Every point is measured on its own and the
//! sums are taken in the points' order, so the answer is the same at any
//! thread count.

use std::time::Instant;

use crate::error::PixlError;
use crate::lens::{ChannelPlanes, LateralCa, LateralCaModel, LensGeometry, RadiusUnit, TcaPoly3};
use crate::metadata::ImagePlanes;

/// Which model to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LateralCaFit {
    /// One radial scale per channel ([`LateralCaModel::Scale`]).
    Scale,
    /// Lensfun's third-order polynomial ([`LateralCaModel::Poly3`]); needs a
    /// unit that is the same on both axes.
    Poly3,
}

/// What was measured and suggested.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LateralCaReport {
    /// The suggestion, at `amount` 1, in the request's geometry.
    pub lateral_ca: LateralCa,
    /// Edge points whose red and blue shifts were both measured and kept.
    pub red_points: u32,
    /// Edge points whose shifts were kept for the blue fit.
    pub blue_points: u32,
    /// RMS radial shift of the kept points, and RMS residual after the fit,
    /// in pixels.
    pub red_before_px: f32,
    /// The same for red after the fit, in pixels.
    pub red_after_px: f32,
    /// RMS radial shift of the kept blue points, in pixels.
    pub blue_before_px: f32,
    /// RMS residual of blue after the fit, in pixels.
    pub blue_after_px: f32,
    /// Time spent decoding, in milliseconds.
    pub decode_ms: u64,
    /// Time spent measuring and fitting, in milliseconds.
    pub measure_ms: u64,
}

const MAX_POINTS: usize = 20_000;
const MIN_POINTS: usize = 50;
const MARGIN: usize = 12;
const HALF_SPAN: f64 = 5.0;
const SEARCH: f64 = 2.5;
const SEARCH_STEP: f64 = 0.25;
const MIN_CORRELATION: f64 = 0.8;

/// [`suggest_lateral_ca`] on a frame: red and blue measured against green
/// in `in_planes` (the frame's own primaries, or a developed RAW's camera
/// planes) along the radius `geometry` states, fitted by `model`.
pub(crate) fn lateral_ca_of(
    frame: &crate::analysis_frame::LinearFrame,
    geometry: LensGeometry,
    model: LateralCaFit,
    in_planes: ChannelPlanes,
    threads: usize,
) -> Result<LateralCaReport, PixlError> {
    geometry.validate("geometry")?;
    if model == LateralCaFit::Poly3
        && let RadiusUnit::Focal { x, y } = geometry.unit
        && x != y
    {
        return Err(PixlError::invalid(
            "geometry.unit",
            "Poly3 is a radius polynomial, and a Focal unit with different x and y has no one radius — name equal x and y, or fit Scale",
        ));
    }
    let (planes, w, h) = source_planes(frame, in_planes)?;
    let decode_ms = frame.decode_ms;

    let started = Instant::now();
    let (fw, fh) = (w as f64, h as f64);
    let (cx, cy) = (geometry.centre.x as f64 * fw, geometry.centre.y as f64 * fh);
    let unit = match geometry.unit {
        RadiusUnit::HalfShorterSide => fw.min(fh) / 2.0,
        RadiusUnit::HalfDiagonal => fw.hypot(fh) / 2.0,
        RadiusUnit::FarthestCorner => [(0.0, 0.0), (fw, 0.0), (0.0, fh), (fw, fh)]
            .iter()
            .map(|(x, y)| (x - cx).hypot(y - cy))
            .fold(0f64, f64::max),
        RadiusUnit::Focal { x, .. } => x as f64 * fw.max(fh),
    };
    let points = edge_points(&planes[1], w, h, (cx, cy), threads);
    let shifts = measure(&planes, w, h, (cx, cy), &points, threads);
    let red: Vec<(f64, f64)> = shifts
        .iter()
        .filter_map(|s| s.red.map(|v| (s.r, v)))
        .collect();
    let blue: Vec<(f64, f64)> = shifts
        .iter()
        .filter_map(|s| s.blue.map(|v| (s.r, v)))
        .collect();
    if red.len() < MIN_POINTS || blue.len() < MIN_POINTS {
        return Err(PixlError::unsupported(
            "lateral ca",
            format!(
                "found {} red and {} blue edge measurements across the radial direction, and a fit needs {MIN_POINTS} of each — the picture has too few sharp edges away from the centre",
                red.len(),
                blue.len()
            ),
        ));
    }
    let red_fit = fit(&red, model, unit);
    let blue_fit = fit(&blue, model, unit);
    let measure_ms = started.elapsed().as_millis() as u64;

    // A fit that is not a number is no measurement (Pass 98).
    let finite = |p: &Params| match p {
        Params::Scale(v) => (*v as f32).is_finite(),
        Params::Poly3(v) => v.iter().all(|x| (*x as f32).is_finite()),
    };
    if !(finite(&red_fit.params) && finite(&blue_fit.params)) {
        return Err(PixlError::invalid(
            "geometry",
            "the edges measured in this geometry's radius make a fit that is not a number — check geometry.unit",
        ));
    }
    let fitted = match (model, red_fit.params, blue_fit.params) {
        (LateralCaFit::Scale, Params::Scale(r), Params::Scale(b)) => LateralCaModel::Scale {
            red: r as f32,
            blue: b as f32,
        },
        (_, Params::Poly3(r), Params::Poly3(b)) => LateralCaModel::Poly3 {
            red: TcaPoly3 {
                v: r[0] as f32,
                c: r[1] as f32,
                b: r[2] as f32,
            },
            blue: TcaPoly3 {
                v: b[0] as f32,
                c: b[1] as f32,
                b: b[2] as f32,
            },
        },
        _ => {
            return Err(PixlError::grade(
                "lateral ca",
                "the two channels were fitted with different models",
            ));
        }
    };
    Ok(LateralCaReport {
        lateral_ca: LateralCa {
            model: fitted,
            geometry,
            amount: 1.0,
            planes: in_planes,
        },
        red_points: red_fit.kept as u32,
        blue_points: blue_fit.kept as u32,
        red_before_px: red_fit.before as f32,
        red_after_px: red_fit.after as f32,
        blue_before_px: blue_fit.before as f32,
        blue_after_px: blue_fit.after as f32,
        decode_ms,
        measure_ms,
    })
}

/// What `Camera` is refused with on a source that has no camera planes.
const CAMERA_REFUSED: &str = "ChannelPlanes::Camera names a developed RAW's camera planes, and this source has none (only a RAW developed by RawMode::Develop or Scene from a three-colour sensor has them) — name ChannelPlanes::Frame";

/// The frame's red, green and blue planes, linear: in its own primaries,
/// or a developed RAW's camera planes, as the lens stage places channels.
fn source_planes(
    frame: &crate::analysis_frame::LinearFrame,
    in_planes: ChannelPlanes,
) -> Result<([Vec<f32>; 3], usize, usize), PixlError> {
    if frame.channels != 3 {
        return Err(PixlError::unsupported(
            "lateral ca of a single-channel image",
            "one channel has no red and blue to measure against green",
        ));
    }
    let m = match (in_planes, frame.planes) {
        (ChannelPlanes::Frame, _) => frame
            .primaries
            .ok_or_else(|| {
                PixlError::unsupported(
                    "lateral ca",
                    "the source's ICC profile is not a matrix/TRC profile, so it names no red and blue to measure — convert the file to a matrix/TRC space first",
                )
            })?
            .map(|row| row.map(f64::from)),
        (ChannelPlanes::Camera, ImagePlanes::Camera(c)) => {
            c.to_frame.map(|row| row.map(f64::from))
        }
        (ChannelPlanes::Camera, ImagePlanes::Frame) => {
            return Err(PixlError::invalid("planes", CAMERA_REFUSED))
        }
    };
    let inv = crate::framing::invert3(&m).ok_or_else(|| {
        PixlError::color("lateral ca", "the source's primaries are not independent")
    })?;
    let (w, h) = (frame.width as usize, frame.height as usize);
    let mut planes = [vec![0f32; w * h], vec![0f32; w * h], vec![0f32; w * h]];
    for (i, px) in frame.samples.as_chunks::<3>().0.iter().enumerate() {
        let v = [px[0] as f64, px[1] as f64, px[2] as f64];
        for (c, plane) in planes.iter_mut().enumerate() {
            plane[i] = (inv[c][0] * v[0] + inv[c][1] * v[1] + inv[c][2] * v[2]) as f32;
        }
    }
    Ok((planes, w, h))
}

/// Bilinear sample of a plane at a continuous point (pixel `k`'s centre at
/// `k + ½`), clamped at the edges.
#[inline]
fn sample(plane: &[f32], w: usize, h: usize, (x, y): (f64, f64)) -> f64 {
    let (x, y) = (x - 0.5, y - 0.5);
    let x0 = x.floor();
    let y0 = y.floor();
    let (fx, fy) = (x - x0, y - y0);
    let at = |xi: f64, yi: f64| {
        let xi = (xi.max(0.0) as usize).min(w - 1);
        let yi = (yi.max(0.0) as usize).min(h - 1);
        plane[yi * w + xi] as f64
    };
    let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1.0, y0) * fx;
    let bottom = at(x0, y0 + 1.0) * (1.0 - fx) + at(x0 + 1.0, y0 + 1.0) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// The strongest radial edges in green, as pixel indices.
fn edge_points(
    green: &[f32],
    w: usize,
    h: usize,
    (cx, cy): (f64, f64),
    threads: usize,
) -> Vec<(usize, usize)> {
    let step = (w.min(h).div_ceil(1500)).max(2);
    let min_r = (w as f64).hypot(h as f64) / 2.0 / 5.0;
    let cos_min = 25f64.to_radians().cos();
    if w <= 2 * MARGIN || h <= 2 * MARGIN {
        return Vec::new();
    }
    let rows: Vec<usize> = (MARGIN..h - MARGIN).step_by(step).collect();
    let found = crate::par::map_ranges(rows.len(), threads, |first, count| {
        let mut out = Vec::new();
        for &y in &rows[first..first + count] {
            for x in (MARGIN..w - MARGIN).step_by(step) {
                let (px, py) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
                let r = px.hypot(py);
                if r < min_r {
                    continue;
                }
                let gx = 0.5 * (green[y * w + x + 1] as f64 - green[y * w + x - 1] as f64);
                let gy = 0.5 * (green[(y + 1) * w + x] as f64 - green[(y - 1) * w + x] as f64);
                let g = gx.hypot(gy);
                if g <= 0.0 {
                    continue;
                }
                let radial = (gx * px + gy * py) / r;
                if radial.abs() / g >= cos_min && radial.abs() >= 0.01 {
                    out.push((radial.abs(), y * w + x));
                }
            }
        }
        out
    });
    let mut all: Vec<(f64, usize)> = found.into_iter().flatten().collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    all.truncate(MAX_POINTS);
    all.into_iter().map(|(_, i)| (i % w, i / w)).collect()
}

/// One edge point's measurement: its radius, and red's and blue's radial
/// shift from green where they could be measured.
struct Shift {
    r: f64,
    red: Option<f64>,
    blue: Option<f64>,
}

fn measure(
    planes: &[Vec<f32>; 3],
    w: usize,
    h: usize,
    (cx, cy): (f64, f64),
    points: &[(usize, usize)],
    threads: usize,
) -> Vec<Shift> {
    let taps = (2.0 * HALF_SPAN / 0.5) as usize + 1;
    let shifts = (2.0 * SEARCH / SEARCH_STEP) as usize + 1;
    crate::par::map_ranges(points.len(), threads, |first, count| {
        let mut out = Vec::with_capacity(count);
        let mut g = vec![0f64; taps];
        let mut c = vec![0f64; taps];
        for &(x, y) in &points[first..first + count] {
            let p = (x as f64 + 0.5, y as f64 + 0.5);
            let (dx, dy) = (p.0 - cx, p.1 - cy);
            let r = dx.hypot(dy);
            let u = (dx / r, dy / r);
            let at = |t: f64| (p.0 + t * u.0, p.1 + t * u.1);
            for (i, v) in g.iter_mut().enumerate() {
                *v = sample(&planes[1], w, h, at(-HALF_SPAN + 0.5 * i as f64));
            }
            let dg: Vec<f64> = g.windows(3).map(|s| s[2] - s[0]).collect();
            let mut shift_of = |plane: &[f32]| -> Option<f64> {
                let mut scores = Vec::with_capacity(shifts);
                for j in 0..shifts {
                    let s = -SEARCH + SEARCH_STEP * j as f64;
                    for (i, v) in c.iter_mut().enumerate() {
                        *v = sample(plane, w, h, at(-HALF_SPAN + 0.5 * i as f64 + s));
                    }
                    let dc: Vec<f64> = c.windows(3).map(|v| v[2] - v[0]).collect();
                    scores.push(ncc(&dg, &dc));
                }
                let best =
                    (0..shifts).max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a)))?;
                if best == 0 || best + 1 == shifts || scores[best] < MIN_CORRELATION {
                    return None;
                }
                let (a, b, cc) = (scores[best - 1], scores[best], scores[best + 1]);
                let denom = a - 2.0 * b + cc;
                let delta = if denom.abs() > 1e-12 {
                    0.5 * (a - cc) / denom
                } else {
                    0.0
                };
                Some(-SEARCH + SEARCH_STEP * (best as f64 + delta.clamp(-0.5, 0.5)))
            };
            let red = shift_of(&planes[0]);
            let blue = shift_of(&planes[2]);
            out.push(Shift { r, red, blue });
        }
        out
    })
    .into_iter()
    .flatten()
    .collect()
}

/// Normalised cross-correlation of two profiles.
fn ncc(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (x - ma, y - mb);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa <= 0.0 || bb <= 0.0 {
        return 0.0;
    }
    let r = ab / (aa * bb).sqrt();
    // A score that is not a number correlates with nothing (Pass 98):
    // `total_cmp` would rank a NaN above every real score.
    if r.is_finite() { r } else { 0.0 }
}

enum Params {
    Scale(f64),
    Poly3([f64; 3]),
}

struct Fitted {
    params: Params,
    kept: usize,
    before: f64,
    after: f64,
}

/// Least squares of `(r, s)` pairs to the model, refitted once without the
/// outliers.
fn fit(data: &[(f64, f64)], model: LateralCaFit, unit: f64) -> Fitted {
    let solve = |pts: &[&(f64, f64)]| -> ([f64; 3], Box<dyn Fn(f64) -> f64>) {
        match model {
            LateralCaFit::Scale => {
                let (mut sr, mut rr) = (0f64, 0f64);
                for (r, s) in pts {
                    sr += s * r;
                    rr += r * r;
                }
                let a = if rr > 0.0 { sr / rr } else { 0.0 };
                ([a, 0.0, 0.0], Box::new(move |r| a * r))
            }
            LateralCaFit::Poly3 => {
                // s/R = a ρ + c ρ² + b ρ³, normal equations.
                let mut m = [[0f64; 3]; 3];
                let mut v = [0f64; 3];
                for (r, s) in pts {
                    let rho = r / unit;
                    let basis = [rho, rho * rho, rho * rho * rho];
                    for i in 0..3 {
                        v[i] += basis[i] * s / unit;
                        for j in 0..3 {
                            m[i][j] += basis[i] * basis[j];
                        }
                    }
                }
                let x = crate::framing::invert3(&m)
                    .map(|inv| {
                        [
                            inv[0][0] * v[0] + inv[0][1] * v[1] + inv[0][2] * v[2],
                            inv[1][0] * v[0] + inv[1][1] * v[1] + inv[1][2] * v[2],
                            inv[2][0] * v[0] + inv[2][1] * v[1] + inv[2][2] * v[2],
                        ]
                    })
                    .unwrap_or([0.0; 3]);
                (
                    x,
                    Box::new(move |r| {
                        let rho = r / unit;
                        unit * (x[0] * rho + x[1] * rho * rho + x[2] * rho * rho * rho)
                    }),
                )
            }
        }
    };
    let all: Vec<&(f64, f64)> = data.iter().collect();
    let (_, predict) = solve(&all);
    let residuals: Vec<f64> = data.iter().map(|(r, s)| s - predict(*r)).collect();
    let mut sorted: Vec<f64> = residuals.iter().map(|v| v.abs()).collect();
    sorted.sort_by(f64::total_cmp);
    let mad = sorted[sorted.len() / 2];
    let limit = (3.0 * 1.4826 * mad).max(0.02);
    let kept: Vec<&(f64, f64)> = data
        .iter()
        .zip(&residuals)
        .filter(|(_, res)| res.abs() <= limit)
        .map(|(d, _)| d)
        .collect();
    let (x, predict) = solve(&kept);
    let n = kept.len().max(1) as f64;
    let before = (kept.iter().map(|(_, s)| s * s).sum::<f64>() / n).sqrt();
    let after = (kept
        .iter()
        .map(|(r, s)| (s - predict(*r)).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    let params = match model {
        LateralCaFit::Scale => Params::Scale(1.0 + x[0]),
        LateralCaFit::Poly3 => Params::Poly3([1.0 + x[0], x[1], x[2]]),
    };
    Fitted {
        params,
        kept: kept.len(),
        before,
        after,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_fit_recovers_its_slope_and_drops_an_outlier() {
        let mut data: Vec<(f64, f64)> = (1..200)
            .map(|i| (i as f64 * 5.0, 0.002 * i as f64 * 5.0))
            .collect();
        data.push((500.0, 9.0));
        let f = fit(&data, LateralCaFit::Scale, 1000.0);
        match f.params {
            Params::Scale(k) => assert!((k - 1.002).abs() < 1e-9, "{k}"),
            _ => panic!(),
        }
        assert_eq!(f.kept, 199);
        assert!(f.after < 1e-9);
    }

    #[test]
    fn a_poly3_fit_recovers_its_coefficients() {
        let (v, c, b) = (1.001f64, -0.0004f64, 0.0003f64);
        let unit = 800.0;
        let data: Vec<(f64, f64)> = (1..300)
            .map(|i| {
                let r = i as f64 * 3.0;
                let rho = r / unit;
                (r, unit * rho * ((v - 1.0) + c * rho + b * rho * rho))
            })
            .collect();
        let f = fit(&data, LateralCaFit::Poly3, unit);
        match f.params {
            Params::Poly3(x) => {
                assert!(
                    (x[0] - v).abs() < 1e-9 && (x[1] - c).abs() < 1e-9 && (x[2] - b).abs() < 1e-9,
                    "{x:?}"
                );
            }
            _ => panic!(),
        }
    }
}
