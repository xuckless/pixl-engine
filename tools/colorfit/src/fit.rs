//! The fitter (Pass 69): a camera's colour from its spectral
//! sensitivities, in DNG's terms.
//!
//! The procedure is the Academy's, P-2013-001 ("Recommended Procedures for
//! the Creation and Use of Digital Camera System Input Device Transforms",
//! revision of 2020-01-23, §4.7), written from the document with DNG's
//! profile connection space in place of ACES's:
//!
//! 1. **The training colours** (§4.7.1–4.7.3): each reflectance `r_i` lit by
//!    the light `h`, `t_i = h ∗ r_i`, and its XYZ `x_i = Xᵀ t_i`, the light's
//!    own white `w = Xᵀ h` at `Y = 1`.
//! 2. **The white** (§4.7.4, the first alternative): `x′_i = φ(Bradford, w,
//!    D50) x_i`, adapted by Bradford's transform from the light's white to
//!    D50 (the DNG SDK's chromaticity 0.3457, 0.3585, `Y = 1`), where a
//!    DNG ForwardMatrix lands. The document adapts to ACES's white; DNG
//!    adapts to D50.
//! 3. **The camera** (§4.7.5–4.7.6): `b = 1 / (Cᵀ h)` and `v_i = b ∗ Cᵀ t_i`,
//!    so the perfect reflector is `(1, 1, 1)`.
//! 4. **The start** (§4.7.7): the white-preserving linear regression of
//!    Finlayson and Drew (1997), which the document recommends — the `F`
//!    minimising `Σ |F v_i − x′_i|²` with every row held to the white,
//!    `F · (1, 1, 1) = D50`. Six free parameters, two per row.
//! 5. **The cost** (§4.7.8–4.7.9): the mean CIEDE2000 between `F v_i` and
//!    `x′_i`, both in CIELab against D50 — the document's sum of distances
//!    in a colour appearance space, with CIEDE2000 as the distance — and
//!    minimised over the six parameters ([`minimise`], Nelder–Mead).
//!
//! The result is a calibration in DNG's own terms ([`Calibration`]): the
//! ForwardMatrix `F` (the white-balanced camera → XYZ D50) and the
//! ColorMatrix `C = diag(n) · F⁻¹ · φ(Bradford, w, D50)` (XYZ under the light
//! → the camera, `n` the camera's neutral), the one consistent with `F`: it
//! takes the light's white to the camera's neutral exactly, and a colour
//! under the light to the camera value `F` was fitted on.
//!
//! The data a camera is fitted from is rawtoaces-data's (Apache-2.0), and
//! the lights beside A are the CIE's published tables (CC BY-SA 4.0, each
//! credited by DOI in `tests/colour/README.md`): their data points are used
//! as facts, and the matrices fitted from them are PIXL's.

use crate::harness::Chart;
use crate::lab;
use crate::matrix::{self, M3};
use crate::spectrum::{Observer, Spd};

/// The forward matrix's white: D50 as the DNG SDK states it (xy 0.3457,
/// 0.3585), the white PIXL's engine normalises a ForwardMatrix to.
pub const D50: [f64; 2] = [0.3457, 0.3585];

/// D50's XYZ, `Y = 1`.
pub fn d50() -> [f64; 3] {
    matrix::xyz_of_xy(D50[0], D50[1])
}

/// One light's training set (steps 1–3): for each patch, the camera's
/// white-balanced response `v_i` and the target `x′_i` (XYZ adapted to
/// D50).
#[derive(Debug, Clone)]
pub struct Training {
    pub balanced: Vec<[f64; 3]>,
    pub targets: Vec<[f64; 3]>,
    /// The camera's neutral under the light: its response to the perfect
    /// reflector, the largest channel 1 (DNG's AsShotNeutral).
    pub neutral: [f64; 3],
    /// The light's white, XYZ at `Y = 1`.
    pub white: [f64; 3],
}

impl Training {
    /// The training set of a camera of `sensitivity` under `light`, over the
    /// chart's patches `patches` (indices into `chart.reflectances`).
    pub fn new(
        sensitivity: &[Spd; 3],
        observer: &Observer,
        light: &Spd,
        chart: &Chart,
        patches: &[usize],
    ) -> Training {
        let respond = |r: &Spd| -> [f64; 3] {
            let t = light.times(r);
            std::array::from_fn(|c| sensitivity[c].dot(&t))
        };
        let camera_white = respond(&chart.reflectances[chart.white()]);
        let white = observer.white(light);
        let adapt = matrix::bradford(white, d50());
        let (balanced, targets) = patches
            .iter()
            .map(|&i| {
                let r = &chart.reflectances[i];
                let raw = respond(r);
                let v = std::array::from_fn(|c| raw[c] / camera_white[c]);
                (v, matrix::apply(&adapt, observer.xyz(light, r)))
            })
            .unzip();
        let top = camera_white.iter().cloned().fold(0.0, f64::max);
        Training {
            balanced,
            targets,
            neutral: camera_white.map(|v| v / top),
            white,
        }
    }

    /// Several training sets as one: their patches together (a calibration
    /// fitted under more than one light).
    pub fn joined(sets: &[Training]) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
        sets.iter()
            .flat_map(|s| s.balanced.iter().copied().zip(s.targets.iter().copied()))
            .unzip()
    }
}

/// Finlayson and Drew's white-preserving regression (step 4): the `F`
/// minimising `Σ |F v_i − x_i|²` subject to `F · (1, 1, 1) = white`. Row by
/// row, with `A = Σ v vᵀ` and `m₀ = A⁻¹ Σ v x_r` the unconstrained row, the
/// Lagrange solution is `m = m₀ + A⁻¹1 (W_r − 1·m₀) / (1ᵀA⁻¹1)`.
pub fn regression(v: &[[f64; 3]], x: &[[f64; 3]], white: [f64; 3]) -> M3 {
    assert_eq!(v.len(), x.len());
    let mut a = [[0.0; 3]; 3];
    let mut y = [[0.0; 3]; 3];
    for (b, x) in v.iter().zip(x) {
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] += b[r] * b[c];
                y[r][c] += b[c] * x[r];
            }
        }
    }
    let a_inv = matrix::invert(&a).expect("the training patches span the camera's space");
    let ones = matrix::apply(&a_inv, [1.0; 3]);
    let denominator: f64 = ones.iter().sum();
    std::array::from_fn(|r| {
        let m0 = matrix::apply(&a_inv, y[r]);
        let k = (white[r] - m0.iter().sum::<f64>()) / denominator;
        std::array::from_fn(|c| m0[c] + k * ones[c])
    })
}

/// The six free parameters of a matrix whose rows are held to `white`
/// (P-2013-001's `β`): each row's first two entries; the third is
/// `W_r − β₁ − β₂`.
fn parameters(m: &M3) -> [f64; 6] {
    [m[0][0], m[0][1], m[1][0], m[1][1], m[2][0], m[2][1]]
}

fn held(p: &[f64; 6], white: [f64; 3]) -> M3 {
    std::array::from_fn(|r| {
        let (a, b) = (p[2 * r], p[2 * r + 1]);
        [a, b, white[r] - a - b]
    })
}

/// The mean CIEDE2000 of `F v_i` against targets already in CIELab, both
/// against `white`.
pub fn mean_delta_e(f: &M3, v: &[[f64; 3]], target_lab: &[[f64; 3]], white: [f64; 3]) -> f64 {
    let sum: f64 = v
        .iter()
        .zip(target_lab)
        .map(|(v, t)| lab::delta_e_2000(*t, lab::lab(matrix::apply(f, *v), white)))
        .sum();
    sum / v.len() as f64
}

/// What [`minimise`] found.
#[derive(Debug, Clone)]
pub struct Minimised {
    pub matrix: M3,
    /// The mean CIEDE2000 there, over the training patches.
    pub mean: f64,
    /// Evaluations of the cost, over every run.
    pub evaluations: usize,
    /// Runs of the simplex: the first, and each restart from the best point
    /// that still improved on it.
    pub runs: usize,
}

/// The simplex's first step from the start, in each parameter.
const STEP: f64 = 0.02;
/// A run ends when the simplex's costs lie within this of each other and
/// its points within [`TOLERANCE_X`] of the best.
const TOLERANCE_F: f64 = 1e-13;
const TOLERANCE_X: f64 = 1e-11;
/// Evaluations allowed per run.
const BUDGET: usize = 40_000;
/// Restarts end when one improves the cost by less than this, or after
/// [`RUNS`] runs.
const RESTART_GAIN: f64 = 1e-12;
const RUNS: usize = 12;

/// Minimise the mean CIEDE2000 of `F v_i` against `targets` (XYZ, in
/// CIELab against `white`) over the matrices whose rows are held to
/// `white`, from `start` (step 5).
///
/// Nelder and Mead's simplex (the coefficients of Lagarias et al., 1998:
/// reflection 1, expansion 2, contraction ½, shrink ½), from a simplex of
/// [`STEP`] along each parameter; a run ends when its costs and points have
/// met the tolerances (or its budget is spent), and the search restarts
/// from the best point with a fresh simplex until a restart gains less
/// than [`RESTART_GAIN`]. It needs no derivative, which the mean of
/// distances does not have where a patch is matched exactly. Deterministic:
/// the same inputs give the same bits.
pub fn minimise(start: &M3, v: &[[f64; 3]], targets: &[[f64; 3]], white: [f64; 3]) -> Minimised {
    let target_lab: Vec<[f64; 3]> = targets.iter().map(|x| lab::lab(*x, white)).collect();
    let mut evaluations = 0;
    let mut cost = |p: &[f64; 6]| {
        evaluations += 1;
        mean_delta_e(&held(p, white), v, &target_lab, white)
    };
    let mut best = parameters(start);
    let mut best_cost = cost(&best);
    let mut runs = 0;
    while runs < RUNS {
        runs += 1;
        let (p, c) = simplex(&mut cost, best, best_cost);
        let gain = best_cost - c;
        if c < best_cost {
            best = p;
            best_cost = c;
        }
        if gain < RESTART_GAIN {
            break;
        }
    }
    Minimised {
        matrix: held(&best, white),
        mean: best_cost,
        evaluations,
        runs,
    }
}

/// One run of the simplex from `start` (whose cost is `start_cost`).
fn simplex(
    cost: &mut impl FnMut(&[f64; 6]) -> f64,
    start: [f64; 6],
    start_cost: f64,
) -> ([f64; 6], f64) {
    let mut points: Vec<([f64; 6], f64)> = vec![(start, start_cost)];
    for j in 0..6 {
        let mut p = start;
        p[j] += STEP;
        let c = cost(&p);
        points.push((p, c));
    }
    let mut spent = 6;
    let along = |from: &[f64; 6], to: &[f64; 6], t: f64| -> [f64; 6] {
        std::array::from_fn(|j| from[j] + t * (to[j] - from[j]))
    };
    loop {
        // Best first; a tie keeps the earlier point first.
        points.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (best, best_cost) = points[0];
        let worst_cost = points[6].1;
        let spread = points[1..]
            .iter()
            .flat_map(|(p, _)| p.iter().zip(&best).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f64::max);
        if (worst_cost - best_cost <= TOLERANCE_F && spread <= TOLERANCE_X) || spent >= BUDGET {
            return (best, best_cost);
        }
        let centroid: [f64; 6] =
            std::array::from_fn(|j| points[..6].iter().map(|(p, _)| p[j]).sum::<f64>() / 6.0);
        let worst = points[6].0;
        let reflected = along(&centroid, &worst, -1.0);
        let reflected_cost = cost(&reflected);
        spent += 1;
        if reflected_cost < best_cost {
            let expanded = along(&centroid, &worst, -2.0);
            let expanded_cost = cost(&expanded);
            spent += 1;
            points[6] = if expanded_cost < reflected_cost {
                (expanded, expanded_cost)
            } else {
                (reflected, reflected_cost)
            };
            continue;
        }
        if reflected_cost < points[5].1 {
            points[6] = (reflected, reflected_cost);
            continue;
        }
        // Contract: outside the simplex if the reflection improved on the
        // worst, inside otherwise; shrink towards the best if that fails.
        let (contracted, contracted_cost, accept) = if reflected_cost < worst_cost {
            let p = along(&centroid, &reflected, 0.5);
            let c = cost(&p);
            (p, c, c <= reflected_cost)
        } else {
            let p = along(&centroid, &worst, 0.5);
            let c = cost(&p);
            (p, c, c < worst_cost)
        };
        spent += 1;
        if accept {
            points[6] = (contracted, contracted_cost);
            continue;
        }
        for point in points.iter_mut().skip(1) {
            let p = along(&best, &point.0, 0.5);
            *point = (p, cost(&p));
            spent += 1;
        }
    }
}

/// A calibration, as DNG states one (DNG 1.7.1 chapter 6), with what its
/// fit measured.
#[derive(Debug, Clone)]
pub struct Calibration {
    /// ForwardMatrix: the white-balanced camera → XYZ D50, every row
    /// summing to D50's.
    pub forward_matrix: M3,
    /// ColorMatrix: XYZ under the light → the camera,
    /// `diag(n) · F⁻¹ · φ(Bradford, w, D50)`.
    pub color_matrix: M3,
    /// The camera's neutral under the light (the largest channel 1).
    pub neutral: [f64; 3],
    /// The light's white, XYZ at `Y = 1`.
    pub white: [f64; 3],
    /// The regression the minimiser started from (step 4).
    pub regression: M3,
    /// The mean CIEDE2000 over the training patches at the start and at the
    /// end.
    pub regression_mean: f64,
    pub fitted: Minimised,
}

/// The colour matrix consistent with forward matrix `f` under a light of
/// white `white` (XYZ) and camera neutral `neutral`:
/// `diag(n) · F⁻¹ · φ(Bradford, w, D50)`.
pub fn color_matrix(f: &M3, neutral: [f64; 3], white: [f64; 3]) -> M3 {
    let f_inv = matrix::invert(f).expect("an invertible forward matrix");
    matrix::mul(
        &matrix::diag(neutral),
        &matrix::mul(&f_inv, &matrix::bradford(white, d50())),
    )
}

/// Fit one calibration under one light, from the training patches of
/// `training` (the whole procedure).
pub fn calibrate(training: &Training) -> Calibration {
    calibrate_on(
        &training.balanced,
        &training.targets,
        training.neutral,
        training.white,
    )
}

/// Fit one calibration on the patches `v`/`targets` (possibly from more
/// than one light, [`Training::joined`]), its colour matrix built for the
/// light whose white is `white` and whose neutral is `neutral`.
pub fn calibrate_on(
    v: &[[f64; 3]],
    targets: &[[f64; 3]],
    neutral: [f64; 3],
    white: [f64; 3],
) -> Calibration {
    let pcs = d50();
    let start = regression(v, targets, pcs);
    let target_lab: Vec<[f64; 3]> = targets.iter().map(|x| lab::lab(*x, pcs)).collect();
    let regression_mean = mean_delta_e(&start, v, &target_lab, pcs);
    let fitted = minimise(&start, v, targets, pcs);
    Calibration {
        color_matrix: color_matrix(&fitted.matrix, neutral, white),
        forward_matrix: fitted.matrix,
        neutral,
        white,
        regression: start,
        regression_mean,
        fitted,
    }
}

/// The lights the third calibration is fitted under together (the rule, 2026-10-03: a body behind today's colour only under LED or
/// fluorescent light gets it): F2, F11 and LED-B3, all near 4100 K. Its
/// colour matrix is built for the first, F2 (DNG's CoolWhiteFluorescent,
/// 4150 K).
pub const FLUORESCENT_AND_LED: [&str; 3] = ["F2", "F11", "LED-B3"];

/// The third calibration: one forward matrix fitted on the training patches
/// under every light of [`FLUORESCENT_AND_LED`] at once.
pub fn third(
    sensitivity: &[Spd; 3],
    setup: &crate::harness::Setup,
    patches: &[usize],
) -> Result<Calibration, String> {
    let sets = FLUORESCENT_AND_LED
        .iter()
        .map(|name| {
            let light = setup
                .light(name)
                .ok_or_else(|| format!("no light {name}"))?;
            Ok(Training::new(
                sensitivity,
                &setup.observer,
                &light.spd,
                &setup.chart,
                patches,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let (v, x) = Training::joined(&sets);
    Ok(calibrate_on(&v, &x, sets[0].neutral, sets[0].white))
}
