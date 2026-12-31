//! CIELab and CIEDE2000.

/// CIE 1976 L*a*b* of `xyz` against reference white `white` (CIE 015:2018
/// §8.2.1), with the exact constants `ε = 216/24389` and `κ = 24389/27`.
pub fn lab(xyz: [f64; 3], white: [f64; 3]) -> [f64; 3] {
    const EPSILON: f64 = 216.0 / 24389.0;
    const KAPPA: f64 = 24389.0 / 27.0;
    let f = |t: f64| {
        if t > EPSILON {
            t.cbrt()
        } else {
            (KAPPA * t + 16.0) / 116.0
        }
    };
    let [fx, fy, fz] = std::array::from_fn(|i| f(xyz[i] / white[i]));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIEDE2000 between two L*a*b* colours, `k_L = k_C = k_H = 1` (CIE 142,
/// as Sharma, Wu and Dalal (2005) write it out: their equations 1–22, with
/// their conventions for a zero chroma and for the hue mean across 0°).
pub fn delta_e_2000(a: [f64; 3], b: [f64; 3]) -> f64 {
    let pow7 = |v: f64| v.powi(7);
    let c1 = a[1].hypot(a[2]);
    let c2 = b[1].hypot(b[2]);
    let c_mean = (c1 + c2) / 2.0;
    let g = 0.5 * (1.0 - (pow7(c_mean) / (pow7(c_mean) + pow7(25.0))).sqrt());
    let a1 = (1.0 + g) * a[1];
    let a2 = (1.0 + g) * b[1];
    let c1p = a1.hypot(a[2]);
    let c2p = a2.hypot(b[2]);
    let hue = |ap: f64, bp: f64| {
        if ap == 0.0 && bp == 0.0 {
            0.0
        } else {
            bp.atan2(ap).to_degrees().rem_euclid(360.0)
        }
    };
    let h1 = hue(a1, a[2]);
    let h2 = hue(a2, b[2]);

    let dl = b[0] - a[0];
    let dc = c2p - c1p;
    let dh = if c1p * c2p == 0.0 {
        0.0
    } else if (h2 - h1).abs() <= 180.0 {
        h2 - h1
    } else if h2 - h1 > 180.0 {
        h2 - h1 - 360.0
    } else {
        h2 - h1 + 360.0
    };
    let dh_big = 2.0 * (c1p * c2p).sqrt() * (dh.to_radians() / 2.0).sin();

    let l_mean = (a[0] + b[0]) / 2.0;
    let c_mean_p = (c1p + c2p) / 2.0;
    let h_mean = if c1p * c2p == 0.0 {
        h1 + h2
    } else if (h1 - h2).abs() <= 180.0 {
        (h1 + h2) / 2.0
    } else if h1 + h2 < 360.0 {
        (h1 + h2 + 360.0) / 2.0
    } else {
        (h1 + h2 - 360.0) / 2.0
    };
    let cos = |deg: f64| deg.to_radians().cos();
    let t =
        1.0 - 0.17 * cos(h_mean - 30.0) + 0.24 * cos(2.0 * h_mean) + 0.32 * cos(3.0 * h_mean + 6.0)
            - 0.20 * cos(4.0 * h_mean - 63.0);
    let d_theta = 30.0 * (-((h_mean - 275.0) / 25.0).powi(2)).exp();
    let r_c = 2.0 * (pow7(c_mean_p) / (pow7(c_mean_p) + pow7(25.0))).sqrt();
    let s_l = 1.0 + 0.015 * (l_mean - 50.0).powi(2) / (20.0 + (l_mean - 50.0).powi(2)).sqrt();
    let s_c = 1.0 + 0.045 * c_mean_p;
    let s_h = 1.0 + 0.015 * c_mean_p * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;
    let (l, c, h) = (dl / s_l, dc / s_c, dh_big / s_h);
    (l * l + c * c + h * h + r_t * c * h).sqrt()
}
