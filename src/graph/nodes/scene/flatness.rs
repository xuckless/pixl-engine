//! A path as straight segments no farther from its curves than a stated
//! distance, for the solid `SceneExtrude` builds of it.

use crate::document::{Knot, Subpath, VectorPath};
use crate::error::PixlError;

/// The most segments one path is cut into.
const MAX_SEGMENTS: usize = 1 << 18;

/// `path` with every curve cut into chords of equal parameter, each within
/// `tolerance` pixels of the curve (Wang's bound for a cubic:
/// `n = ⌈√(3M / 4·tolerance)⌉`, `M` the larger second difference of its
/// control points). A straight segment stays one. Past [`MAX_SEGMENTS`] in all
/// it is refused by `field`.
pub(crate) fn at_flatness(
    path: &VectorPath,
    tolerance: f64,
    field: &str,
) -> Result<VectorPath, PixlError> {
    let mut left = MAX_SEGMENTS;
    let mut subpaths = Vec::with_capacity(path.subpaths.len());
    for sp in &path.subpaths {
        let n = sp.knots.len();
        let segments = if sp.closed { n } else { n.saturating_sub(1) };
        let mut knots = Vec::new();
        let mut put = |p: [f64; 2]| {
            let p = [p[0] as f32, p[1] as f32];
            knots.push(Knot {
                anchor: p,
                in_ctrl: p,
                out_ctrl: p,
            });
        };
        for s in 0..segments {
            let (a, b) = (&sp.knots[s], &sp.knots[(s + 1) % n]);
            let c = [a.anchor, a.out_ctrl, b.in_ctrl, b.anchor].map(|p| p.map(f64::from));
            let bend = |i: usize| {
                let second = |k: usize| c[i][k] - 2.0 * c[i + 1][k] + c[i + 2][k];
                second(0).hypot(second(1))
            };
            let chords = if c[1] == c[0] && c[2] == c[3] {
                1
            } else {
                // A float past `usize` saturates, and is then refused.
                ((0.75 * bend(0).max(bend(1)) / tolerance).sqrt().ceil() as usize).max(1)
            };
            left = left.checked_sub(chords).ok_or_else(|| {
                PixlError::invalid(
                    field,
                    format!("cuts the path into more than {MAX_SEGMENTS} segments"),
                )
            })?;
            for k in 0..chords {
                let t = k as f64 / chords as f64;
                let u = 1.0 - t;
                let w = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
                put([0, 1].map(|axis| (0..4).map(|i| w[i] * c[i][axis]).sum()));
            }
        }
        if !sp.closed
            && let Some(last) = sp.knots.last()
        {
            put(last.anchor.map(f64::from));
        }
        subpaths.push(Subpath {
            closed: sp.closed,
            knots,
            op: sp.op,
        });
    }
    Ok(VectorPath {
        subpaths,
        fill_rule: path.fill_rule,
        inverted: path.inverted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::Cancel;
    use crate::document::{FillRule, PathOp};
    use crate::graph::nodes::scene::extrude::{Bevel, Sides, extrude};

    /// A parabolic arch of base 12 and height 6 holds 48; `n` chords of equal
    /// parameter under it hold `48 (1 − 1/n²)`. Its second differences are 8,
    /// so at 0.064 px it is cut into 10. The solid 2 deep holds twice that,
    /// and is closed: its triangles' area vectors add to nothing.
    #[test]
    fn an_extrusion_at_a_flatness_has_its_volume_and_is_closed() {
        let knot = |anchor: [f32; 2], in_ctrl: [f32; 2], out_ctrl: [f32; 2]| Knot {
            anchor,
            in_ctrl,
            out_ctrl,
        };
        let path = VectorPath {
            subpaths: vec![Subpath {
                closed: true,
                knots: vec![
                    knot([0.0, 0.0], [4.0, 8.0], [0.0, 0.0]),
                    knot([12.0, 0.0], [12.0, 0.0], [8.0, 8.0]),
                ],
                op: PathOp::Combine,
            }],
            fill_rule: FillRule::NonZero,
            inverted: false,
        };
        let flat = at_flatness(&path, 0.064, "flatness").unwrap();
        assert_eq!(flat.subpaths[0].knots.len(), 1 + 10);
        let mesh = extrude(&flat, 2.0, &Bevel::None, &Sides::Flat, Cancel::NONE, "n").unwrap();
        let (mut volume, mut open) = (0.0, [0.0f64; 3]);
        for t in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize].map(f64::from));
            let cross = |u: [f64; 3], v: [f64; 3]| {
                [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ]
            };
            let n = cross(
                [0, 1, 2].map(|k| b[k] - a[k]),
                [0, 1, 2].map(|k| c[k] - a[k]),
            );
            for k in 0..3 {
                open[k] += n[k] / 2.0;
            }
            volume += (0..3).map(|k| a[k] * cross(b, c)[k]).sum::<f64>() / 6.0;
        }
        let want = 2.0 * 48.0 * (1.0 - 1.0 / 100.0);
        assert!((volume - want).abs() < 1e-3, "{volume} for {want}");
        assert!(open.iter().all(|v| v.abs() < 1e-3), "{open:?}");
    }
}
