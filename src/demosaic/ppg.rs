//! Patterned Pixel Grouping for a Bayer mosaic, written from Chuan-kai Lin's
//! published description ("Pixel Grouping for Color Filter Array
//! Demosaicing", 2003), in `f32` and unclamped. Positions below are
//! photosites relative to the one being filled (rows, columns).
//!
//! 1. **Green at red and blue photosites.** Four gradients,
//!    `N = 2|c₀ − c(−2,0)| + |g(−1,0) − g(1,0)|`, `E = 2|c₀ − c(0,2)| +
//!    |g(0,−1) − g(0,1)|`, `W` and `S` likewise; the smallest wins (N, E, W, S
//!    on a tie) and green is `(3g₁ + g₋₁ + c₀ − c₂) / 4` along it — `g₁` the
//!    green on that side, `g₋₁` the one opposite, `c₂` the same colour two
//!    steps that way.
//! 2. **Red and blue at green photosites**, by hue transit along each axis
//!    (the colour beside it in the row horizontally, the other vertically):
//!    `hue(L₁, L₂, L₃, V₁, V₃)` is `V₁ + (V₃ − V₁)(L₂ − L₁)/(L₃ − L₁)` where the
//!    greens `L₁, L₂, L₃` are monotone, else `(V₁ + V₃)/2 + (2L₂ − L₁ − L₃)/4`.
//! 3. **Blue at red photosites and red at blue**: on the diagonal with the
//!    smaller gradient `|v₁ − v₋₁| + |c₂ − c₀| + |c₀ − c₋₂| + |g₁ − g₀| +
//!    |g₀ − g₋₁|` (north-east against north-west; north-west on a tie), hue
//!    transit along it.
//!
//! The three steps run 3 px or more from the frame's edge (their reach);
//! inside that band every missing colour is the mean of its photosites in
//! the 3 × 3 ([`mean_around`]), as Lin's border step does. Steps 2 and 3
//! read only the mosaic and step 1's green, so each pixel is a function of
//! the mosaic alone and the rows can be cut any way.
//!
//! rawler's PPG, which `Scene` ran before, is the same algorithm with two
//! slips: its step 1 gradients take `g(−1,0) − g(1,0)` without the absolute
//! value, and its north-west step 3 gradient adds `g₀` where it subtracts.

use super::{Cfa, mean_around};
use crate::par;

/// How far from the edge the three steps reach.
const BAND: usize = 3;

pub(super) fn ppg(
    mosaic: &[f32],
    width: usize,
    height: usize,
    cfa: &Cfa,
    threads: usize,
) -> Vec<f32> {
    let at = |row: usize, col: usize| mosaic[row * width + col];
    let inner = |row: usize, col: usize| {
        row >= BAND && row + BAND < height && col >= BAND && col + BAND < width
    };

    // ── step 1: green everywhere ─────────────────────────────────────────────
    let mut green = vec![0f32; width * height];
    par::for_each_run_min(
        &mut green,
        width,
        par::min_rows(width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (j, line) in rows.chunks_exact_mut(width).enumerate() {
                let row = first + j;
                for (col, g) in line.iter_mut().enumerate() {
                    *g = if cfa.colour(row, col) == 1 {
                        at(row, col)
                    } else if inner(row, col) {
                        green_at(&at, row, col)
                    } else {
                        mean_around(mosaic, width, height, cfa, row, col, 1)
                    };
                }
            }
        },
    );
    let g = |row: usize, col: usize| green[row * width + col];

    // ── steps 2 and 3: red and blue ──────────────────────────────────────────
    let mut out = vec![0f32; width * height * 3];
    par::for_each_run_min(
        &mut out,
        3 * width,
        par::min_rows(width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (j, line) in rows.chunks_exact_mut(3 * width).enumerate() {
                let row = first + j;
                for col in 0..width {
                    let px = &mut line[3 * col..3 * col + 3];
                    let own = cfa.colour(row, col);
                    px[own] = at(row, col);
                    px[1] = g(row, col);
                    if !inner(row, col) {
                        for c in [0, 2] {
                            if c != own {
                                px[c] = mean_around(mosaic, width, height, cfa, row, col, c);
                            }
                        }
                        continue;
                    }
                    let g0 = px[1];
                    if own == 1 {
                        let across = cfa.colour(row, col + 1);
                        px[across] = hue(
                            g(row, col - 1),
                            g0,
                            g(row, col + 1),
                            at(row, col - 1),
                            at(row, col + 1),
                        );
                        let down = cfa.colour(row + 1, col);
                        px[down] = hue(
                            g(row - 1, col),
                            g0,
                            g(row + 1, col),
                            at(row - 1, col),
                            at(row + 1, col),
                        );
                    } else {
                        let c0 = px[own];
                        // (row, col) offsets of the diagonal's near and far ends.
                        let gradient = |dr: isize, dc: isize| {
                            let p = |k: isize| {
                                (
                                    row.wrapping_add_signed(k * dr),
                                    col.wrapping_add_signed(k * dc),
                                )
                            };
                            let ((r1, c1), (r2, c2), (rm1, cm1), (rm2, cm2)) =
                                (p(1), p(2), p(-1), p(-2));
                            (at(r1, c1) - at(rm1, cm1)).abs()
                                + (at(r2, c2) - c0).abs()
                                + (c0 - at(rm2, cm2)).abs()
                                + (g(r1, c1) - g0).abs()
                                + (g0 - g(rm1, cm1)).abs()
                        };
                        let (ne, nw) = (gradient(-1, 1), gradient(-1, -1));
                        let (dr, dc): (isize, isize) = if ne < nw { (-1, 1) } else { (-1, -1) };
                        let (r1, c1) = (row.wrapping_add_signed(dr), col.wrapping_add_signed(dc));
                        let (r3, c3) = (row.wrapping_add_signed(-dr), col.wrapping_add_signed(-dc));
                        px[2 - own] = hue(g(r1, c1), g0, g(r3, c3), at(r1, c1), at(r3, c3));
                    }
                }
            }
        },
    );
    out
}

/// Step 1 at a red or blue photosite at least 3 px from every edge.
fn green_at(at: &impl Fn(usize, usize) -> f32, row: usize, col: usize) -> f32 {
    let c0 = at(row, col);
    let p = |dr: isize, dc: isize| at(row.wrapping_add_signed(dr), col.wrapping_add_signed(dc));
    let (gn, gs, gw, ge) = (p(-1, 0), p(1, 0), p(0, -1), p(0, 1));
    let (cn, cs, cw, ce) = (p(-2, 0), p(2, 0), p(0, -2), p(0, 2));
    let n = (c0 - cn).abs() * 2.0 + (gn - gs).abs();
    let e = (c0 - ce).abs() * 2.0 + (gw - ge).abs();
    let w = (c0 - cw).abs() * 2.0 + (gw - ge).abs();
    let s = (c0 - cs).abs() * 2.0 + (gn - gs).abs();
    let min = n.min(e).min(w).min(s);
    if n == min {
        (gn * 3.0 + gs + c0 - cn) / 4.0
    } else if e == min {
        (ge * 3.0 + gw + c0 - ce) / 4.0
    } else if w == min {
        (gw * 3.0 + ge + c0 - cw) / 4.0
    } else {
        (gs * 3.0 + gn + c0 - cs) / 4.0
    }
}

/// Lin's hue transit: `v₂` from `v₁` and `v₃` beside it, following the
/// greens where they are monotone.
fn hue(l1: f32, l2: f32, l3: f32, v1: f32, v3: f32) -> f32 {
    if (l1 < l2 && l2 < l3) || (l1 > l2 && l2 > l3) {
        v1 + (v3 - v1) * (l2 - l1) / (l3 - l1)
    } else {
        (v1 + v3) / 2.0 + (l2 * 2.0 - l1 - l3) / 4.0
    }
}
