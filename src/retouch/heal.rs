//! The membrane a heal adds to its source.
//!
//! A heal copies texture from the source and lets the destination's own
//! surroundings decide the colour. With `d = destination − source` known on
//! the ring of pixels just outside the spot, the correction `m` is the
//! **harmonic** function inside the spot that equals `d` on that ring —
//! `Δm = 0` with the discrete four-neighbour Laplacian, `m = d` on the ring
//! (Dirichlet). Where the spot reaches the frame's edge there is no ring, and
//! the stencil takes only the neighbours inside the frame (a reflecting,
//! Neumann edge). The healed pixel is `source + m`: on the ring it is exactly
//! the destination, so the seam vanishes, and inside the texture is the
//! source's with a smooth shift of colour (Pérez, Gangnet and Blake's
//! Poisson blend with the source's own gradients as the guide).
//!
//! # The solve
//!
//! In `f64`, every channel at once, by geometric multigrid.
//!
//! - **The start** is the ring's values carried across each row and each
//!   column of the spot: along a row, the pixels between two ring pixels get
//!   their linear interpolation (one ring pixel: its value), likewise along a
//!   column, and a pixel takes the mean of the estimates it has (none: the
//!   mean of the whole ring). A `d` that is linear in position is harmonic,
//!   and this start is then already the answer.
//! - **Levels.** Each coarser level is the one below in 2 × 2 cells; a cell
//!   is solved for when all four of its cells are. Every level has the same
//!   operator, `a·e − Σ e_neighbour = f`, with `a = 4` less one for each side
//!   that is the frame's edge (Neumann) and a neighbour not solved for
//!   holding 0 (Dirichlet: the error is 0 on the ring). A coarse level's zero
//!   sits at the centre of the next coarse cell, half a cell past its last
//!   one, so a coarse domain that took in cells any of whose four were
//!   solved for would be wider than the spot by a coarse cell, compounding
//!   level by level: it over-corrects the smooth error and the cycle grows
//!   it (measured: ×2 a cycle on a disc; two of four still diverged, three
//!   of four took 43 cycles on a blob). All four keeps each level inside the
//!   spot; the shapes the tests hold converge in 14–22 cycles. Levels stop
//!   at 16 cells or fewer, or when a level is no smaller than the one below.
//! - **A V-cycle**: two red-black Gauss–Seidel sweeps (red cells, `x + y`
//!   even, from their black neighbours, then black from red); the residual,
//!   summed over each coarse cell's four; the cycle one level down, from
//!   zero; the correction brought back bilinearly (9/16, 3/16, 3/16, 1/16 of
//!   the four nearest coarse cells, reflected at the frame's edge, 0 past the
//!   ring); two more sweeps. The coarsest level is swept until nothing
//!   changes.
//! - **It stops** after the first cycle that leaves the largest residual —
//!   `|f − (a·m − Σ m_neighbour)| / a`, the change one more sweep would make
//!   — below [`TOLERANCE`], or after [`MAX_CYCLES`]; the report says which,
//!   with the cycles run and that residual.
//!
//! **Threads change nothing.** A half-sweep reads only the other colour,
//! which it does not write; the residual, the restriction and the
//! correction each write one cell from values nothing else in that pass
//! writes. Every cell's arithmetic is the same however the cells are shared
//! out, and the largest residual is a maximum.

use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::par;

/// A cycle that leaves every cell's residual below this ends the solve. In
/// the retouch space's values, where 1.0 is white (a 16-bit code is
/// 1.5e-5). The membrane's error is at most about `R² / 6` times the
/// residual for a spot of radius `R` pixels (the smoothest mode's), which
/// this keeps under 1e-6 up to `R = 750`.
pub(crate) const TOLERANCE: f64 = 1e-11;

/// The most V-cycles a solve runs.
pub(crate) const MAX_CYCLES: u32 = 60;

/// A pixel of the box the spot sits in.
pub(crate) const ABSENT: u8 = 0;
/// Inside the spot: solved for.
pub(crate) const UNKNOWN: u8 = 1;
/// On the ring: `m` is given.
pub(crate) const FIXED: u8 = 2;

/// Sweeps before and after the coarse correction.
const SMOOTH: usize = 2;
/// A level this small is the coarsest.
const COARSEST: usize = 16;
/// Fewer cells than this per run are swept on one thread: a spawn costs
/// more than the work.
const MIN_PER_RUN: usize = 16_384;

const NONE: u32 = u32::MAX;
/// A reference to a cell of either colour: the colour in the top bit.
const COLOUR_BIT: u32 = 1 << 31;

/// What a solve produced.
pub(crate) struct Solved {
    /// `ch` values per unknown, in the box's scan order.
    pub m: Vec<f64>,
    pub cycles: u32,
    pub residual: f64,
    pub converged: bool,
}

/// The sides of the box that are the frame's edge: left, right, top, bottom.
pub(crate) type FrameEdges = [bool; 4];

/// One level: its cells split by colour, each colour's arrays in its own
/// order.
struct Level {
    /// Cells per colour, as `(x, y)` on this level's grid.
    cells: [Vec<(u32, u32)>; 2],
    /// The four neighbours of each cell (other colour's index, or `NONE`).
    nbr: [Vec<[u32; 4]>; 2],
    /// `a` for each cell.
    diag: [Vec<f64>; 2],
    e: [Vec<f64>; 2],
    f: [Vec<f64>; 2],
    r: [Vec<f64>; 2],
    /// For each cell of the level above (coarser): its four children here,
    /// colour-tagged, `NONE` where there is none. Empty on the finest level.
    children: [Vec<[u32; 4]>; 2],
    /// For each cell: the four cells of the coarser level it is interpolated
    /// from, colour-tagged, weights 9, 3, 3, 1; empty on the coarsest level.
    parents: [Vec<[u32; 4]>; 2],
}

impl Level {
    fn len(&self) -> usize {
        self.cells[0].len() + self.cells[1].len()
    }
}

/// Solve for `m` on the `UNKNOWN` cells of a `bw × bh` box, given `ch`
/// values per `FIXED` cell (in scan order) in `ring`. `edges` says which
/// sides of the box are the frame's edge. The caller guarantees that every
/// neighbour of an unknown inside the box is an unknown or fixed, that one
/// outside the box is outside the frame, and that there is a fixed cell.
pub(crate) fn solve(
    kind: &[u8],
    (bw, bh): (usize, usize),
    edges: FrameEdges,
    ch: usize,
    ring: &[f64],
    threads: usize,
    cancel: Cancel,
) -> Result<Solved, PixlError> {
    debug_assert_eq!(kind.len(), bw * bh);
    if bw * bh >= (1usize << 31) {
        return Err(PixlError::grade(
            "retouch",
            "a heal this large is past what the solver indexes",
        ));
    }
    // The finest level, with the ring folded into `f`.
    let mut fixed_index = vec![NONE; bw * bh];
    let mut fixed = 0u32;
    for (k, &c) in kind.iter().enumerate() {
        if c == FIXED {
            fixed_index[k] = fixed;
            fixed += 1;
        }
    }
    debug_assert_eq!(ring.len(), fixed as usize * ch);
    let unknown: Vec<bool> = kind.iter().map(|&c| c == UNKNOWN).collect();
    let (mut top, map) = level_from(&unknown, (bw, bh), edges, ch);
    for c in 0..2 {
        for (i, &(x, y)) in top.cells[c].iter().enumerate() {
            let (x, y) = (x as usize, y as usize);
            let mut near = |q: usize| {
                let j = fixed_index[q];
                if j != NONE {
                    for (k, v) in top.f[c][i * ch..(i + 1) * ch].iter_mut().enumerate() {
                        *v += ring[j as usize * ch + k];
                    }
                }
            };
            let k = y * bw + x;
            if x > 0 {
                near(k - 1);
            }
            if x + 1 < bw {
                near(k + 1);
            }
            if y > 0 {
                near(k - bw);
            }
            if y + 1 < bh {
                near(k + bw);
            }
        }
    }
    start(&mut top, kind, (bw, bh), &map, &fixed_index, ch, ring);
    drop(fixed_index);

    // Coarser levels until one is small enough to sweep out.
    let mut levels = vec![top];
    let mut grid = (bw, bh);
    let mut solved_here = unknown;
    let mut map_here = map.clone();
    while levels.last().map_or(0, Level::len) > COARSEST {
        let (cw, ch_) = (grid.0.div_ceil(2), grid.1.div_ceil(2));
        let mut children_solved = vec![0u8; cw * ch_];
        for y in 0..grid.1 {
            for x in 0..grid.0 {
                if solved_here[y * grid.0 + x] {
                    children_solved[(y / 2) * cw + x / 2] += 1;
                }
            }
        }
        let coarse_unknown: Vec<bool> = children_solved.iter().map(|&n| n == 4).collect();
        let (mut coarse, coarse_map) = level_from(&coarse_unknown, (cw, ch_), edges, ch);
        if coarse.len() >= levels.last().map_or(0, Level::len) {
            break;
        }
        // Children: each coarse cell's four below.
        for c in 0..2 {
            coarse.children[c] = coarse.cells[c]
                .iter()
                .map(|&(x, y)| {
                    let mut out = [NONE; 4];
                    for (n, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].iter().enumerate() {
                        let (fx, fy) = (2 * x as usize + dx, 2 * y as usize + dy);
                        if fx < grid.0 && fy < grid.1 {
                            out[n] = map_here[fy * grid.0 + fx];
                        }
                    }
                    out
                })
                .collect();
        }
        // Parents: the four coarse cells each fine cell is interpolated from.
        let Some(fine) = levels.last_mut() else {
            break;
        };
        for c in 0..2 {
            fine.parents[c] = fine.cells[c]
                .iter()
                .map(|&(x, y)| {
                    let (x, y) = (x as i64, y as i64);
                    let (px, py) = (x / 2, y / 2);
                    let side = |v: i64, odd: bool, len: usize, lo: bool, hi: bool| -> Option<i64> {
                        let n = if odd { v + 1 } else { v - 1 };
                        if n < 0 {
                            lo.then_some(v)
                        } else if n >= len as i64 {
                            hi.then_some(v)
                        } else {
                            Some(n)
                        }
                    };
                    let qx = side(px, x % 2 == 1, cw, edges[0], edges[1]);
                    let qy = side(py, y % 2 == 1, ch_, edges[2], edges[3]);
                    let at = |ax: Option<i64>, ay: Option<i64>| match (ax, ay) {
                        (Some(ax), Some(ay)) => coarse_map[ay as usize * cw + ax as usize],
                        _ => NONE,
                    };
                    [
                        at(Some(px), Some(py)),
                        at(qx, Some(py)),
                        at(Some(px), qy),
                        at(qx, qy),
                    ]
                })
                .collect();
        }
        levels.push(coarse);
        grid = (cw, ch_);
        solved_here = coarse_unknown;
        map_here = coarse_map;
    }
    drop(map_here);
    drop(solved_here);

    let mut cycles = 0u32;
    let mut residual = largest_residual(&mut levels[0], ch, threads);
    while residual >= TOLERANCE && cycles < MAX_CYCLES {
        cancel.check("retouch")?;
        v_cycle(&mut levels, ch, threads);
        cycles += 1;
        residual = largest_residual(&mut levels[0], ch, threads);
    }

    // Back into scan order.
    let top = &levels[0];
    let mut m = Vec::with_capacity(top.len() * ch);
    for k in (0..bw * bh).filter(|&k| kind[k] == UNKNOWN) {
        let (c, i) = untag(map[k]);
        m.extend_from_slice(&top.e[c][i * ch..(i + 1) * ch]);
    }
    Ok(Solved {
        m,
        cycles,
        residual,
        converged: residual < TOLERANCE,
    })
}

#[inline]
fn tag(colour: usize, i: usize) -> u32 {
    i as u32 | if colour == 1 { COLOUR_BIT } else { 0 }
}

#[inline]
fn untag(t: u32) -> (usize, usize) {
    (usize::from(t & COLOUR_BIT != 0), (t & !COLOUR_BIT) as usize)
}

/// A level over a `w × h` grid whose solved cells are `solved`: its cells by
/// colour, their neighbours and diagonal, zeroed values; and the grid's map
/// from cell to colour-tagged index.
fn level_from(
    solved: &[bool],
    (w, h): (usize, usize),
    edges: FrameEdges,
    ch: usize,
) -> (Level, Vec<u32>) {
    let mut map = vec![NONE; w * h];
    let mut cells: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()];
    for y in 0..h {
        for x in 0..w {
            if solved[y * w + x] {
                let c = (x + y) % 2;
                map[y * w + x] = tag(c, cells[c].len());
                cells[c].push((x as u32, y as u32));
            }
        }
    }
    let mut nbr: [Vec<[u32; 4]>; 2] = [Vec::new(), Vec::new()];
    let mut diag: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for c in 0..2 {
        for &(x, y) in &cells[c] {
            let (x, y) = (x as usize, y as usize);
            let mut refs = [NONE; 4];
            let mut a = 4.0;
            // left, right, up, down; off the grid on a frame side is no
            // neighbour at all (Neumann), anywhere else a zero.
            let sides = [
                (x > 0, edges[0], x.wrapping_sub(1), y),
                (x + 1 < w, edges[1], x + 1, y),
                (y > 0, edges[2], x, y.wrapping_sub(1)),
                (y + 1 < h, edges[3], x, y + 1),
            ];
            for (n, &(inside, frame_edge, qx, qy)) in sides.iter().enumerate() {
                if inside {
                    let t = map[qy * w + qx];
                    if t != NONE {
                        refs[n] = t & !COLOUR_BIT;
                    }
                } else if frame_edge {
                    a -= 1.0;
                }
            }
            nbr[c].push(refs);
            diag[c].push(a);
        }
    }
    let zeros = |c: usize| vec![0f64; cells[c].len() * ch];
    let level = Level {
        e: [zeros(0), zeros(1)],
        f: [zeros(0), zeros(1)],
        r: [zeros(0), zeros(1)],
        nbr,
        diag,
        children: [Vec::new(), Vec::new()],
        parents: [Vec::new(), Vec::new()],
        cells,
    };
    (level, map)
}

/// One V-cycle from `levels[0]` down.
fn v_cycle(levels: &mut [Level], ch: usize, threads: usize) {
    let Some((here, below)) = levels.split_first_mut() else {
        return;
    };
    if below.is_empty() {
        // The coarsest: swept until a sweep changes nothing that matters.
        for _ in 0..1000 {
            if sweep(here, ch, threads) < 1e-15 {
                break;
            }
        }
        return;
    }
    for _ in 0..SMOOTH {
        sweep(here, ch, threads);
    }
    residuals(here, ch, threads);
    let coarse = &mut below[0];
    // The coarse right-hand side: each cell's four residuals summed; its
    // correction starts from zero.
    for c in 0..2 {
        let children = &coarse.children[c];
        let fine_r = &here.r;
        par::for_each_run_min(
            &mut coarse.f[c],
            ch,
            MIN_PER_RUN,
            &crate::par::Threads::Scoped(threads as u32),
            |first, run| {
                for (i, v) in run.chunks_exact_mut(ch).enumerate() {
                    v.fill(0.0);
                    for &t in &children[first + i] {
                        if t == NONE {
                            continue;
                        }
                        let (cc, j) = untag(t);
                        for (k, s) in v.iter_mut().enumerate() {
                            *s += fine_r[cc][j * ch + k];
                        }
                    }
                }
            },
        );
        coarse.e[c].fill(0.0);
    }
    v_cycle(below, ch, threads);
    // The correction, bilinearly.
    let coarse = &below[0];
    for c in 0..2 {
        let parents = &here.parents[c];
        let ce = &coarse.e;
        par::for_each_run_min(
            &mut here.e[c],
            ch,
            MIN_PER_RUN,
            &crate::par::Threads::Scoped(threads as u32),
            |first, run| {
                for (i, v) in run.chunks_exact_mut(ch).enumerate() {
                    let p = &parents[first + i];
                    for (k, s) in v.iter_mut().enumerate() {
                        let at = |t: u32| {
                            if t == NONE {
                                0.0
                            } else {
                                let (cc, j) = untag(t);
                                ce[cc][j * ch + k]
                            }
                        };
                        *s += (9.0 * at(p[0]) + 3.0 * at(p[1]) + 3.0 * at(p[2]) + at(p[3])) / 16.0;
                    }
                }
            },
        );
    }
    for _ in 0..SMOOTH {
        sweep(here, ch, threads);
    }
}

/// One red-black Gauss–Seidel sweep; the largest change it made.
fn sweep(level: &mut Level, ch: usize, threads: usize) -> f64 {
    let mut worst = 0f64;
    for c in 0..2 {
        let [e0, e1] = &mut level.e;
        let (mine, other) = if c == 0 { (e0, &*e1) } else { (e1, &*e0) };
        let (nbr, diag, f) = (&level.nbr[c], &level.diag[c], &level.f[c]);
        let changes = par::map_runs_min(
            mine,
            ch,
            MIN_PER_RUN,
            &crate::par::Threads::Scoped(threads as u32),
            |first, run| {
                let mut worst = 0f64;
                for (i, v) in run.chunks_exact_mut(ch).enumerate() {
                    let n = first + i;
                    for (k, s) in v.iter_mut().enumerate() {
                        let mut sum = f[n * ch + k];
                        for &q in &nbr[n] {
                            if q != NONE {
                                sum += other[q as usize * ch + k];
                            }
                        }
                        let next = sum / diag[n];
                        worst = worst.max((next - *s).abs());
                        *s = next;
                    }
                }
                worst
            },
        );
        worst = changes.into_iter().fold(worst, f64::max);
    }
    worst
}

/// `r = f − (a·e − Σ e_neighbour)` for every cell.
fn residuals(level: &mut Level, ch: usize, threads: usize) {
    for c in 0..2 {
        let (e, other) = (&level.e[c], &level.e[1 - c]);
        let (nbr, diag, f) = (&level.nbr[c], &level.diag[c], &level.f[c]);
        par::for_each_run_min(
            &mut level.r[c],
            ch,
            MIN_PER_RUN,
            &crate::par::Threads::Scoped(threads as u32),
            |first, run| {
                for (i, v) in run.chunks_exact_mut(ch).enumerate() {
                    let n = first + i;
                    for (k, s) in v.iter_mut().enumerate() {
                        let mut applied = diag[n] * e[n * ch + k];
                        for &q in &nbr[n] {
                            if q != NONE {
                                applied -= other[q as usize * ch + k];
                            }
                        }
                        *s = f[n * ch + k] - applied;
                    }
                }
            },
        );
    }
}

/// The largest `|r| / a` on a level (its residuals left in `r`).
fn largest_residual(level: &mut Level, ch: usize, threads: usize) -> f64 {
    residuals(level, ch, threads);
    let mut worst = 0f64;
    for c in 0..2 {
        for (i, v) in level.r[c].chunks_exact(ch).enumerate() {
            for s in v {
                worst = worst.max(s.abs() / level.diag[c][i]);
            }
        }
    }
    worst
}

/// The start on the finest level (see the module): row and column
/// interpolation of the ring into `e`.
fn start(
    top: &mut Level,
    kind: &[u8],
    (bw, bh): (usize, usize),
    map: &[u32],
    fixed_index: &[u32],
    ch: usize,
    ring: &[f64],
) {
    let total = top.len();
    // Estimates summed per cell, numbered colour 0 first.
    let slot = |t: u32| {
        let (c, i) = untag(t);
        if c == 0 { i } else { top.cells[0].len() + i }
    };
    let mut sum = vec![0f64; total * ch];
    let mut count = vec![0u32; total];
    let mut line = |len: usize, at: &dyn Fn(usize) -> usize| {
        let mut i = 0;
        while i < len {
            if kind[at(i)] != UNKNOWN {
                i += 1;
                continue;
            }
            let first = i;
            while i < len && kind[at(i)] == UNKNOWN {
                i += 1;
            }
            let last = i - 1;
            let fixed_at = |j: Option<usize>| {
                j.filter(|&j| kind[at(j)] == FIXED)
                    .map(|j| fixed_index[at(j)] as usize)
            };
            let before = fixed_at(first.checked_sub(1));
            let after = fixed_at((last + 1 < len).then_some(last + 1));
            if before.is_none() && after.is_none() {
                continue;
            }
            for j in first..=last {
                let s = slot(map[at(j)]);
                for c in 0..ch {
                    sum[s * ch + c] += match (before, after) {
                        (Some(a), Some(b)) => {
                            let t = (j + 1 - first) as f64 / (last + 2 - first) as f64;
                            let (va, vb) = (ring[a * ch + c], ring[b * ch + c]);
                            va + (vb - va) * t
                        }
                        (Some(a), None) => ring[a * ch + c],
                        (None, Some(b)) => ring[b * ch + c],
                        (None, None) => 0.0,
                    };
                }
                count[s] += 1;
            }
        }
    };
    for y in 0..bh {
        line(bw, &|i| y * bw + i);
    }
    for x in 0..bw {
        line(bh, &|i| i * bw + x);
    }
    let fixed = ring.len() / ch.max(1);
    let mut mean = [0f64; 3];
    for j in 0..fixed {
        for (c, m) in mean.iter_mut().enumerate().take(ch) {
            *m += ring[j * ch + c];
        }
    }
    for m in mean.iter_mut() {
        *m /= fixed.max(1) as f64;
    }
    let reds = top.cells[0].len();
    for s in 0..total {
        let (c, i) = if s < reds { (0, s) } else { (1, s - reds) };
        for k in 0..ch {
            top.e[c][i * ch + k] = if count[s] > 0 {
                sum[s * ch + k] / count[s] as f64
            } else {
                mean[k]
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A disc of unknowns in a box, the ring around it given by `f`.
    fn disc(n: usize, r: f64, f: impl Fn(f64, f64) -> f64) -> (Vec<u8>, Vec<f64>) {
        let c = n as f64 / 2.0;
        let inside = |x: usize, y: usize| {
            ((x as f64 + 0.5 - c).powi(2) + (y as f64 + 0.5 - c).powi(2)).sqrt() < r
        };
        let mut kind = vec![ABSENT; n * n];
        let mut ring = Vec::new();
        for y in 0..n {
            for x in 0..n {
                if inside(x, y) {
                    kind[y * n + x] = UNKNOWN;
                }
            }
        }
        for y in 0..n {
            for x in 0..n {
                if kind[y * n + x] == UNKNOWN {
                    continue;
                }
                let touches = [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)]
                    .iter()
                    .any(|(dx, dy)| {
                        let (qx, qy) = (x as i64 + dx, y as i64 + dy);
                        (0..n as i64).contains(&qx)
                            && (0..n as i64).contains(&qy)
                            && kind[qy as usize * n + qx as usize] == UNKNOWN
                    });
                if touches {
                    kind[y * n + x] = FIXED;
                    ring.push(f(x as f64, y as f64));
                }
            }
        }
        (kind, ring)
    }

    const NO_EDGES: FrameEdges = [false; 4];

    #[test]
    fn a_linear_ring_is_its_own_answer_from_the_start() {
        let (kind, ring) = disc(40, 15.0, |x, y| 0.3 + 0.01 * x - 0.004 * y);
        let s = solve(&kind, (40, 40), NO_EDGES, 1, &ring, 1, Cancel::NONE).unwrap();
        assert!(s.converged);
        assert_eq!(s.cycles, 0, "the start is already harmonic");
        let mut i = 0;
        for y in 0..40 {
            for x in 0..40 {
                if kind[y * 40 + x] == UNKNOWN {
                    let want = 0.3 + 0.01 * x as f64 - 0.004 * y as f64;
                    assert!((s.m[i] - want).abs() < 1e-12, "{} vs {want}", s.m[i]);
                    i += 1;
                }
            }
        }
    }

    #[test]
    fn a_harmonic_ring_is_matched_inside_and_threads_change_nothing() {
        // x² − y² is harmonic, and the five-point Laplacian holds it exactly.
        let f = |x: f64, y: f64| ((x - 30.0).powi(2) - (y - 30.0).powi(2)) / 900.0;
        let (kind, ring) = disc(400, 190.0, f);
        let one = solve(&kind, (400, 400), NO_EDGES, 1, &ring, 1, Cancel::NONE).unwrap();
        let many = solve(&kind, (400, 400), NO_EDGES, 1, &ring, 7, Cancel::NONE).unwrap();
        assert!(one.converged, "{} cycles, {}", one.cycles, one.residual);
        assert!(one.cycles <= 20, "{} cycles", one.cycles);
        assert_eq!(one.cycles, many.cycles);
        assert!(
            one.m
                .iter()
                .zip(&many.m)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let mut i = 0;
        let mut worst = 0f64;
        for y in 0..400 {
            for x in 0..400 {
                if kind[y * 400 + x] == UNKNOWN {
                    worst = worst.max((one.m[i] - f(x as f64, y as f64)).abs());
                    i += 1;
                }
            }
        }
        assert!(
            worst < 1e-8,
            "largest error {worst} after {} cycles",
            one.cycles
        );
    }

    /// A box whose unknowns are `inside`, the ring around them from `f`.
    fn shape(
        (w, h): (usize, usize),
        inside: impl Fn(f64, f64) -> bool,
        f: impl Fn(f64, f64) -> f64,
    ) -> (Vec<u8>, Vec<f64>) {
        let mut kind = vec![ABSENT; w * h];
        for y in 0..h {
            for x in 0..w {
                if inside(x as f64 + 0.5, y as f64 + 0.5) {
                    kind[y * w + x] = UNKNOWN;
                }
            }
        }
        let mut ring = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if kind[y * w + x] == UNKNOWN {
                    continue;
                }
                let touches = [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)]
                    .iter()
                    .any(|(dx, dy)| {
                        let (qx, qy) = (x as i64 + dx, y as i64 + dy);
                        (0..w as i64).contains(&qx)
                            && (0..h as i64).contains(&qy)
                            && kind[qy as usize * w + qx as usize] == UNKNOWN
                    });
                if touches {
                    kind[y * w + x] = FIXED;
                    ring.push(f(x as f64, y as f64));
                }
            }
        }
        (kind, ring)
    }

    #[test]
    fn every_shape_a_spot_can_take_converges() {
        let noise = |x: f64, y: f64| ((x * 12.9898 + y * 78.233).sin() * 43758.5453).fract();
        let seg = |x: f64, y: f64, a: (f64, f64), b: (f64, f64)| {
            let (vx, vy) = (b.0 - a.0, b.1 - a.1);
            let t = (((x - a.0) * vx + (y - a.1) * vy) / (vx * vx + vy * vy)).clamp(0.0, 1.0);
            (x - a.0 - t * vx).hypot(y - a.1 - t * vy)
        };
        type Case = (
            &'static str,
            (usize, usize),
            FrameEdges,
            Box<dyn Fn(f64, f64) -> bool>,
        );
        let cases: Vec<Case> = vec![
            (
                "annulus",
                (300, 300),
                NO_EDGES,
                Box::new(|x, y| {
                    let d = (x - 150.0).hypot(y - 150.0);
                    d > 40.0 && d < 140.0
                }),
            ),
            (
                "stroke 5 px",
                (820, 620),
                NO_EDGES,
                Box::new(move |x, y| seg(x, y, (10.0, 10.0), (810.0, 610.0)) < 2.5),
            ),
            (
                "line 1 px",
                (402, 5),
                NO_EDGES,
                Box::new(|x, y| y > 2.0 && y < 3.0 && x > 1.0 && x < 401.0),
            ),
            (
                "frame edge",
                (150, 300),
                [true, false, true, false],
                Box::new(|x, y| x.hypot(y) < 140.0),
            ),
            (
                "blob",
                (400, 400),
                NO_EDGES,
                Box::new(|x, y| {
                    [
                        (120.0, 150.0, 90.0),
                        (250.0, 200.0, 110.0),
                        (180.0, 300.0, 70.0),
                    ]
                    .iter()
                    .any(|&(cx, cy, r)| (x - cx).hypot(y - cy) < r)
                }),
            ),
        ];
        for (name, size, edges, inside) in cases {
            let (kind, ring) = shape(size, inside, noise);
            let s = solve(&kind, size, edges, 1, &ring, 4, Cancel::NONE).unwrap();
            eprintln!("{name}: {} cycles, residual {:e}", s.cycles, s.residual);
            assert!(
                s.converged,
                "{name}: {} cycles, residual {}",
                s.cycles, s.residual
            );
        }
    }

    #[test]
    fn a_frame_edge_reflects() {
        // Unknowns fill the left part of a strip whose left side is the
        // frame's edge; the ring is a constant on the right: the answer is
        // that constant everywhere.
        let (w, h) = (60usize, 20usize);
        let mut kind = vec![UNKNOWN; w * h];
        for y in 0..h {
            kind[y * w + w - 1] = FIXED;
        }
        let ring = vec![0.25; h];
        let s = solve(
            &kind,
            (w, h),
            [true, false, true, true],
            1,
            &ring,
            3,
            Cancel::NONE,
        )
        .unwrap();
        assert!(s.converged);
        assert!(
            s.m.iter().all(|v| (v - 0.25).abs() < 1e-9),
            "{:?}",
            &s.m[..4]
        );
    }
}
