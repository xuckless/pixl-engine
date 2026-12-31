//! Illuminants computed from their definitions: CIE A from the CIE's
//! formula, Planck's law, and the CIE daylight series from its components.
//! Each is normalised to 100 at 560 nm, as the CIE tabulates them.

use crate::spectrum::Spd;

/// CIE standard illuminant A, as the CIE defines it (CIE 015:2018 §3.1,
/// ISO/CIE 11664-2), with `λ` in nm:
/// `S_A(λ) = 100 (560/λ)⁵ (e^{1.435·10⁷ / (2848 · 560)} − 1) / (e^{1.435·10⁷ / (2848 λ)} − 1)`.
/// That is Planck's law at 2848 K under the radiation constant of 1931
/// (`c₂ = 1.435·10⁻² m K`), the same curve as 2856 K under today's.
pub fn a() -> Spd {
    let e = |l: f64| (1.435e7 / (2848.0 * l)).exp() - 1.0;
    Spd::from_fn(|l| 100.0 * (560.0 / l).powi(5) * e(560.0) / e(l))
}

/// A blackbody at `kelvin` (Planck's law, `c₂ = 1.4388·10⁻² m K`, CODATA's
/// value to the five figures CIE 015 uses), 100 at 560 nm.
pub fn planck(kelvin: f64) -> Spd {
    let e = |l: f64| (1.4388e7 / (kelvin * l)).exp() - 1.0;
    Spd::from_fn(|l| 100.0 * (560.0 / l).powi(5) * e(560.0) / e(l))
}

/// The nominal correlated colour temperature behind a CIE daylight name:
/// D50, D55, D65 and D75 were defined at 5000 … 7500 K under the old
/// radiation constant, so their temperatures today are `n × 1.4388/1.4380`
/// (D65: 6503.6 K) (CIE 015:2018 §3.1).
pub fn nominal(n: f64) -> f64 {
    n * 1.4388 / 1.4380
}

/// The CIE daylight components S0, S1, S2.
#[derive(Debug, Clone)]
pub struct DaylightBasis {
    pub s0: Spd,
    pub s1: Spd,
    pub s2: Spd,
}

/// The CIE daylight illuminant at correlated colour temperature `kelvin`
/// (4000–25 000 K), CIE 015:2018 §3.1 and Annex B:
/// - `x_D = −4.6070·10⁹/T³ + 2.9678·10⁶/T² + 0.09911·10³/T + 0.244063` up
///   to 7000 K, `−2.0064·10⁹/T³ + 1.9018·10⁶/T² + 0.24748·10³/T + 0.237040`
///   above; `y_D = −3.000 x_D² + 2.870 x_D − 0.275`;
/// - `M = 0.0241 + 0.2562 x_D − 0.7341 y_D`,
///   `M₁ = (−1.3515 − 1.7703 x_D + 5.9114 y_D)/M`,
///   `M₂ = (0.0300 − 31.4424 x_D + 30.0717 y_D)/M`, each rounded to three
///   decimals, as the CIE does to make its tables;
/// - `S = S₀ + M₁ S₁ + M₂ S₂`, then 100 at 560 nm.
pub fn daylight(basis: &DaylightBasis, kelvin: f64) -> Spd {
    assert!(
        (4000.0..=25000.0).contains(&kelvin),
        "{kelvin} K is outside the daylight locus"
    );
    let t = kelvin;
    let x = if t <= 7000.0 {
        -4.6070e9 / t.powi(3) + 2.9678e6 / t.powi(2) + 0.09911e3 / t + 0.244063
    } else {
        -2.0064e9 / t.powi(3) + 1.9018e6 / t.powi(2) + 0.24748e3 / t + 0.237040
    };
    let y = -3.000 * x * x + 2.870 * x - 0.275;
    let m = 0.0241 + 0.2562 * x - 0.7341 * y;
    let round3 = |v: f64| (v * 1000.0).round() / 1000.0;
    let m1 = round3((-1.3515 - 1.7703 * x + 5.9114 * y) / m);
    let m2 = round3((0.0300 - 31.4424 * x + 30.0717 * y) / m);
    let s = Spd(std::array::from_fn(|i| {
        basis.s0.0[i] + m1 * basis.s1.0[i] + m2 * basis.s2.0[i]
    }));
    let k = 100.0 / s.at(560.0);
    s.scaled(k)
}

/// `light` scaled to 100 at 560 nm.
pub fn at_560(light: &Spd) -> Spd {
    light.scaled(100.0 / light.at(560.0))
}
