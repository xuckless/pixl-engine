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
//!
//! The interior of each row runs over slices of the rows it reads, computing
//! at every column and selecting by the column's phase, so that the compiler
//! can vectorise it.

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
    // The columns the steps run on, in a row they run on.
    let n = width.saturating_sub(2 * BAND);
    let inner = |row: usize| n > 0 && row >= BAND && row + BAND < height;
    // The parity of `row`'s red or blue columns (the others are green).
    let parity = |row: usize| usize::from(cfa.colour(row, 0) == 1);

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
                line.copy_from_slice(&mosaic[row * width..][..width]);
                let p = parity(row);
                for col in border(width, inner(row)).filter(|col| col % 2 == p) {
                    line[col] = mean_around(mosaic, width, height, cfa, row, col, 1);
                }
                if inner(row) {
                    green_row(&mut line[BAND..][..n], mosaic, width, row, p);
                }
            }
        },
    );
    let green: &[f32] = &green;

    // ── steps 2 and 3: red and blue ──────────────────────────────────────────
    let mut out = vec![0f32; width * height * 3];
    par::for_each_run_min(
        &mut out,
        3 * width,
        par::min_rows(width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            // One row's hue transits, by column: along the row and down it
            // (for its green photosites), and along the diagonal (for the
            // others).
            let mut transits = vec![0f32; 3 * n];
            for (j, line) in rows.chunks_exact_mut(3 * width).enumerate() {
                let row = first + j;
                let p = parity(row);
                let own = cfa.colour(row, p);
                for col in border(width, inner(row)) {
                    let here = if col % 2 == p { own } else { 1 };
                    let px = &mut line[3 * col..][..3];
                    px[here] = mosaic[row * width + col];
                    px[1] = green[row * width + col];
                    for c in [0, 2] {
                        if c != here {
                            px[c] = mean_around(mosaic, width, height, cfa, row, col, c);
                        }
                    }
                }
                if !inner(row) {
                    continue;
                }
                let m = |r: usize, c: usize| &mosaic[r * width + c..][..n];
                let g = |r: usize, c: usize| &green[r * width + c..][..n];
                let (m0, g0) = (m(row, BAND), g(row, BAND));
                let (across, rest) = transits.split_at_mut(n);
                let (down, diagonal) = rest.split_at_mut(n);

                // The green photosites: along the row, then down the column.
                let (gw, ge) = (g(row, BAND - 1), g(row, BAND + 1));
                let (mw, me) = (m(row, BAND - 1), m(row, BAND + 1));
                for (i, v) in across.iter_mut().enumerate() {
                    *v = hue(gw[i], g0[i], ge[i], mw[i], me[i]);
                }
                let (gn, gs) = (g(row - 1, BAND), g(row + 1, BAND));
                let (mn, ms) = (m(row - 1, BAND), m(row + 1, BAND));
                for (i, v) in down.iter_mut().enumerate() {
                    *v = hue(gn[i], g0[i], gs[i], mn[i], ms[i]);
                }

                // The red and blue photosites: the diagonal with the smaller
                // gradient.
                let (m_ne, m_sw) = (m(row - 1, BAND + 1), m(row + 1, BAND - 1));
                let (m_nw, m_se) = (m(row - 1, BAND - 1), m(row + 1, BAND + 1));
                let (m_ne2, m_sw2) = (m(row - 2, BAND + 2), m(row + 2, BAND - 2));
                let (m_nw2, m_se2) = (m(row - 2, BAND - 2), m(row + 2, BAND + 2));
                let (g_ne, g_sw) = (g(row - 1, BAND + 1), g(row + 1, BAND - 1));
                let (g_nw, g_se) = (g(row - 1, BAND - 1), g(row + 1, BAND + 1));
                for (i, v) in diagonal.iter_mut().enumerate() {
                    let (c0, here) = (m0[i], g0[i]);
                    let ne = (m_ne[i] - m_sw[i]).abs()
                        + (m_ne2[i] - c0).abs()
                        + (c0 - m_sw2[i]).abs()
                        + (g_ne[i] - here).abs()
                        + (here - g_sw[i]).abs();
                    let nw = (m_nw[i] - m_se[i]).abs()
                        + (m_nw2[i] - c0).abs()
                        + (c0 - m_se2[i]).abs()
                        + (g_nw[i] - here).abs()
                        + (here - g_se[i]).abs();
                    let east = ne < nw;
                    let pick = |a: f32, b: f32| if east { a } else { b };
                    *v = hue(
                        pick(g_ne[i], g_nw[i]),
                        here,
                        pick(g_sw[i], g_se[i]),
                        pick(m_ne[i], m_nw[i]),
                        pick(m_sw[i], m_se[i]),
                    );
                }

                for (i, px) in line[3 * BAND..][..3 * n]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    let is_green = (BAND + i) % 2 != p;
                    px[1] = g0[i];
                    px[own] = if is_green { across[i] } else { m0[i] };
                    px[2 - own] = if is_green { down[i] } else { diagonal[i] };
                }
            }
        },
    );
    out
}

/// The columns of a row the three steps do not reach: [`BAND`] at either end
/// of a row they run on, else every one.
fn border(width: usize, inner: bool) -> impl Iterator<Item = usize> {
    let edge = if inner { BAND } else { width };
    (0..edge).chain(width.saturating_sub(edge).max(edge)..width)
}

/// Step 1 along `row`, into `line` (its columns from [`BAND`]): the columns of
/// parity `p` get green from [`green_at`], the others are green already.
fn green_row(line: &mut [f32], mosaic: &[f32], width: usize, row: usize, p: usize) {
    let n = line.len();
    let at = |r: usize, c: usize| &mosaic[r * width + c..][..n];
    let c0 = at(row, BAND);
    let (gn, gs) = (at(row - 1, BAND), at(row + 1, BAND));
    let (gw, ge) = (at(row, BAND - 1), at(row, BAND + 1));
    let (cn, cs) = (at(row - 2, BAND), at(row + 2, BAND));
    let (cw, ce) = (at(row, BAND - 2), at(row, BAND + 2));
    for (i, out) in line.iter_mut().enumerate() {
        let green = green_at(
            c0[i],
            [gn[i], gs[i], gw[i], ge[i]],
            [cn[i], cs[i], cw[i], ce[i]],
        );
        *out = if (BAND + i) % 2 == p { green } else { c0[i] };
    }
}

/// Step 1 at a red or blue photosite of value `c0`: its four green neighbours
/// and the four of its colour two steps away, each north, south, west, east.
#[inline]
fn green_at(c0: f32, [gn, gs, gw, ge]: [f32; 4], [cn, cs, cw, ce]: [f32; 4]) -> f32 {
    let n = (c0 - cn).abs() * 2.0 + (gn - gs).abs();
    let e = (c0 - ce).abs() * 2.0 + (gw - ge).abs();
    let w = (c0 - cw).abs() * 2.0 + (gw - ge).abs();
    let s = (c0 - cs).abs() * 2.0 + (gn - gs).abs();
    let min = n.min(e).min(w).min(s);
    // From the last choice to the first, so that a tie goes N, E, W, S.
    let green = (gs * 3.0 + gn + c0 - cs) / 4.0;
    let green = if w == min {
        (gw * 3.0 + ge + c0 - cw) / 4.0
    } else {
        green
    };
    let green = if e == min {
        (ge * 3.0 + gw + c0 - ce) / 4.0
    } else {
        green
    };
    if n == min {
        (gn * 3.0 + gs + c0 - cn) / 4.0
    } else {
        green
    }
}

/// Lin's hue transit: `v₂` from `v₁` and `v₃` beside it, following the
/// greens where they are monotone. Both answers are worked out and one
/// selected.
#[inline]
fn hue(l1: f32, l2: f32, l3: f32, v1: f32, v3: f32) -> f32 {
    let monotone = ((l1 < l2) & (l2 < l3)) | ((l1 > l2) & (l2 > l3));
    let along = v1 + (v3 - v1) * (l2 - l1) / (l3 - l1);
    let mean = (v1 + v3) / 2.0 + (l2 * 2.0 - l1 - l3) / 4.0;
    if monotone { along } else { mean }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PPG said plainly, a photosite at a time.
    fn plain(mosaic: &[f32], width: usize, height: usize, cfa: &Cfa) -> Vec<f32> {
        let at = |row: usize, col: usize| mosaic[row * width + col];
        let inner = |row: usize, col: usize| {
            row >= BAND && row + BAND < height && col >= BAND && col + BAND < width
        };
        let off = |v: usize, d: isize| v.wrapping_add_signed(d);
        let mut green = vec![0f32; width * height];
        for row in 0..height {
            for col in 0..width {
                green[row * width + col] = if cfa.colour(row, col) == 1 {
                    at(row, col)
                } else if !inner(row, col) {
                    mean_around(mosaic, width, height, cfa, row, col, 1)
                } else {
                    let c0 = at(row, col);
                    let p = |dr, dc| at(off(row, dr), off(col, dc));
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
                };
            }
        }
        let g = |row: usize, col: usize| green[row * width + col];
        let transit = |l1: f32, l2: f32, l3: f32, v1: f32, v3: f32| {
            if (l1 < l2 && l2 < l3) || (l1 > l2 && l2 > l3) {
                v1 + (v3 - v1) * (l2 - l1) / (l3 - l1)
            } else {
                (v1 + v3) / 2.0 + (l2 * 2.0 - l1 - l3) / 4.0
            }
        };
        let mut out = vec![0f32; width * height * 3];
        for row in 0..height {
            for col in 0..width {
                let px = &mut out[3 * (row * width + col)..][..3];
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
                    for (dr, dc) in [(0, 1), (1, 0)] {
                        let (r1, c1) = (off(row, -dr), off(col, -dc));
                        let (r3, c3) = (off(row, dr), off(col, dc));
                        px[cfa.colour(r3, c3)] =
                            transit(g(r1, c1), g0, g(r3, c3), at(r1, c1), at(r3, c3));
                    }
                } else {
                    let c0 = px[own];
                    let gradient = |dc: isize| {
                        let p = |k: isize| (off(row, -k), off(col, k * dc));
                        let ((r1, c1), (r2, c2), (rm1, cm1), (rm2, cm2)) =
                            (p(1), p(2), p(-1), p(-2));
                        (at(r1, c1) - at(rm1, cm1)).abs()
                            + (at(r2, c2) - c0).abs()
                            + (c0 - at(rm2, cm2)).abs()
                            + (g(r1, c1) - g0).abs()
                            + (g0 - g(rm1, cm1)).abs()
                    };
                    let dc = if gradient(1) < gradient(-1) { 1 } else { -1 };
                    let (r1, c1) = (off(row, -1), off(col, dc));
                    let (r3, c3) = (off(row, 1), off(col, -dc));
                    px[2 - own] = transit(g(r1, c1), g0, g(r3, c3), at(r1, c1), at(r3, c3));
                }
            }
        }
        out
    }

    #[test]
    fn the_rows_by_phase_are_the_plain_steps_bit_for_bit() {
        let bayer = Cfa::new(2, 2, vec![0, 1, 1, 2]).unwrap();
        // Frames with no inner photosite, with one, and with rows for several
        // threads; odd and even sides.
        for (width, height) in [(5, 9), (9, 5), (7, 7), (8, 10), (97, 180), (98, 91)] {
            // Few levels, so that gradients tie and greens are monotone, flat
            // and neither; some below black and above clip.
            let mut seed = 0x9e37_79b9_u32;
            let mosaic: Vec<f32> = (0..width * height)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let level = (seed % 11) as f32 / 8.0 - 0.125;
                    // Fine noise over the right half.
                    if i % width > width / 2 {
                        level + (seed >> 8) as f32 * 1e-9
                    } else {
                        level
                    }
                })
                .collect();
            for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let cfa = bayer.shifted(x, y);
                let want = plain(&mosaic, width, height, &cfa);
                for threads in [1, 5] {
                    let got = ppg(&mosaic, width, height, &cfa, threads);
                    assert!(
                        got.len() == want.len()
                            && got
                                .iter()
                                .zip(&want)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{width}×{height} {} {threads}",
                        cfa.name()
                    );
                }
            }
        }
    }
}
