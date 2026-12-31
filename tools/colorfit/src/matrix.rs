//! 3 × 3 arithmetic in `f64`, chromaticities and Bradford's adaptation.

pub type M3 = [[f64; 3]; 3];

pub const IDENTITY: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

pub fn apply(m: &M3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| (0..3).map(|k| m[r][k] * v[k]).sum())
}

pub fn diag(v: [f64; 3]) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| if r == c { v[r] } else { 0.0 }))
}

/// The inverse by cofactors; `None` for a singular matrix.
pub fn invert(m: &M3) -> Option<M3> {
    let cof = |r: usize, c: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det: f64 = (0..3).map(|c| m[0][c] * cof(0, c)).sum();
    (det != 0.0 && det.is_finite())
        .then(|| std::array::from_fn(|r| std::array::from_fn(|c| cof(c, r) / det)))
}

/// XYZ of chromaticity `(x, y)` at `Y = 1`.
pub fn xyz_of_xy(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// RGB → XYZ for primaries `p` (xy) and white `w` (xy): the primaries'
/// XYZ scaled so that RGB (1, 1, 1) is the white at `Y = 1`.
pub fn rgb_to_xyz(p: [[f64; 2]; 3], w: [f64; 2]) -> M3 {
    let cols = p.map(|xy| xyz_of_xy(xy[0], xy[1]));
    let m: M3 = std::array::from_fn(|r| std::array::from_fn(|c| cols[c][r]));
    let s = apply(
        &invert(&m).expect("independent primaries"),
        xyz_of_xy(w[0], w[1]),
    );
    mul(&m, &diag(s))
}

/// Bradford's cone response matrix (the linearised form the DNG SDK and
/// ICC use).
pub const BRADFORD: M3 = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// Bradford's adaptation from white `from` to white `to` (XYZ): the cone
/// responses scaled by the whites' ratio.
pub fn bradford(from: [f64; 3], to: [f64; 3]) -> M3 {
    let (s, d) = (apply(&BRADFORD, from), apply(&BRADFORD, to));
    let inverse = invert(&BRADFORD).expect("Bradford's matrix is invertible");
    mul(
        &inverse,
        &mul(&diag([d[0] / s[0], d[1] / s[1], d[2] / s[2]]), &BRADFORD),
    )
}
