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
//! Every channel at once, by conjugate gradients with one multigrid V-cycle
//! as the preconditioner. The channels share the cells and nothing else: each
//! has its own α and β. The iteration (`m`, `r`, `p`, `q`, α, β and the stop
//! test) is in `f64`; the cycle, whole, is in `f32`.
//!
//! - **The start** is the ring's values carried across each row and each
//!   column of the spot: along a row, the pixels between two ring pixels get
//!   their linear interpolation (one ring pixel: its value), likewise along a
//!   column, and a pixel takes the mean of the estimates it has (none: the
//!   mean of the whole ring). A `d` that is linear in position is harmonic,
//!   and this start is then already the answer.
//! - **A step.** `z` is one V-cycle on the residual `r`, each channel of it
//!   divided by its largest magnitude first and `z` multiplied back, so `f32`
//!   works near 1 however small `r` has become. The direction is `z` made
//!   A-orthogonal to the one before, `p = z − (z·q / p·q)·p` with `q = A·p`;
//!   then `m += α·p` and `r −= α·q`, with `α = p·r / p·q`. This is the
//!   flexible (Polak–Ribière) form of the method, with `q` standing for the
//!   change in `r`: the cycle is not symmetric (it restricts by a sum of four
//!   and brings back bilinearly, which are not transposes) nor exact, and
//!   this form asks neither. A channel whose `p·q` is 0 has nothing left to
//!   move, and takes 0 for α and β.
//! - **Why `f32` still reaches [`TOLERANCE`].** The preconditioner only
//!   chooses the direction `p`. `q = A·p`, α and the updates of `m` and `r`
//!   are `f64`, so `r` stays the residual of `m` to `f64`'s rounding whatever
//!   `p` is; the cycle's rounding (about 1e-7 of `z`, far under the error one
//!   cycle leaves) can cost a step, never accuracy.
//! - **Levels.** Each coarser level is the one below in 2 × 2 cells; a cell
//!   is solved for when all four of its cells are. Every level has the same
//!   operator, `a·e − Σ e_neighbour = f`, with `a = 4` less one for each side
//!   that is the frame's edge (Neumann) and a neighbour not solved for
//!   holding 0 (Dirichlet: the error is 0 on the ring). A coarse level's zero
//!   sits at the centre of the next coarse cell, half a cell past its last
//!   one, so a coarse domain that took in cells any of whose four were
//!   solved for would be wider than the spot by a coarse cell, compounding
//!   level by level: it over-corrects the smooth error and the cycle grows
//!   it (measured on the bare cycle: ×2 a cycle on a disc; two of four still
//!   diverged, three of four took 43 cycles on a blob). All four keeps each
//!   level inside the spot. Levels stop at 16 cells or fewer, or when a level
//!   is no smaller than the one below.
//! - **A V-cycle**, from zero: two red-black Gauss–Seidel sweeps (red cells,
//!   `x + y` even, from their black neighbours, then black from red; the
//!   first half-sweep is `f / a`, its neighbours all being 0); the residual,
//!   summed over each coarse cell's four, of which the black two are 0 after
//!   that order and are not computed; the cycle one level down; the
//!   correction brought back bilinearly (9/16, 3/16, 3/16, 1/16 of the four
//!   nearest coarse cells, reflected at the frame's edge, 0 past the ring) to
//!   the red cells only, the black being recomputed from them at once; two
//!   sweeps in the mirrored order, black then red. The coarsest level takes
//!   [`COARSE_SWEEPS`] sweeps.
//! - **It stops** after the first step that leaves the largest residual —
//!   `|r| / a`, the change one more sweep would make — below [`TOLERANCE`],
//!   or after [`MAX_CYCLES`]; the report says which, with the cycles run and
//!   that residual. The shapes the tests hold take MEASURE cycles.
//!
//! # Layout
//!
//! Each colour of a level is an array of its cells in scan order, the
//! channels of a cell together. Inside a spot nearly every row is unbroken:
//! the four neighbours of cells `at + k` then lie at `n + k` of the other
//! colour, so each row's cells are kept as spans, and a run is walked as
//! flat slices (every channel does the same arithmetic, so the interleaving
//! costs no vector width). Cells at an edge go by the neighbour table.
//!
//! All of this follows from the spot's mask alone ([`Shape`]). With a
//! [`RenderCache`] it is kept under the mask, its box and the frame's edges,
//! so a spot moved without changing those only solves. No value of any solve
//! is kept: a picture does not depend on what was drawn before it.
//!
//! **Threads change nothing.** A half-sweep reads only the other colour,
//! which it does not write; every other pass writes each cell from values
//! nothing else in that pass writes. A dot product is summed over fixed
//! blocks of cells and the blocks are added in order, never over a thread's
//! share, and the largest residual is a maximum.
//!
//! One [`par::Team`] serves the whole solve, so no pass starts a thread; a
//! level too small to share runs on the calling thread alone.
//!
//! A missing neighbour or parent is an index to a zero kept past a colour's
//! last cell, so no pass branches on it. Adding or taking that zero changes
//! no bit: no sum it enters starts at −0.

use std::ops::Add;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::graph::{NodeKey, RenderCache};
use crate::par::{self, Team};

/// A step that leaves every cell's residual below this ends the solve. In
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
/// Sweeps that stand for its solve: red-black Gauss–Seidel on a 4 × 4 block
/// shrinks the error by 0.65 a sweep, and the cycle is only a preconditioner.
const COARSE_SWEEPS: usize = 32;
/// The fewest cells a worker's share of a pass holds: below it, waking the
/// worker costs more than the work. Also the cells in a block of a dot
/// product, which no thread count moves.
const MIN_PER_RUN: usize = par::MIN_UNITS_PER_RUN;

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

/// Cells `at..at + len` of one colour, and how their neighbours are found.
struct Span {
    at: usize,
    len: usize,
    /// `Some(n)`: all four neighbours of each are solved for (so `a = 4`), and
    /// those of cell `at + k` are at `n + k` of the other colour. `None`: by
    /// the table, cell by cell.
    run: Option<[usize; 4]>,
}

/// One level's shape: its cells split by colour, each colour's arrays in its
/// own order.
struct Grid {
    size: (usize, usize),
    /// Each grid cell's colour-tagged index, `NONE` where it is not solved.
    map: Vec<u32>,
    /// Cells per colour, as `(x, y)` on this level's grid.
    cells: [Vec<(u32, u32)>; 2],
    /// The four neighbours of each cell, in the other colour: left, right,
    /// up, down; one that is not solved for is that colour's zero, past its
    /// last cell.
    nbr: [Vec<[u32; 4]>; 2],
    /// `a` for each cell.
    diag: [Vec<f32>; 2],
    /// Every cell, in order.
    spans: [Vec<Span>; 2],
    /// For each cell of this level: its two children of colour 0 in the
    /// finer level. Empty on the finest.
    children: [Vec<[u32; 2]>; 2],
    /// For each cell of colour 0: the four cells of the coarser level it is
    /// interpolated from, colour-tagged, weights 9, 3, 3, 1, colour 0's zero
    /// where there is none; empty on the coarsest level.
    parents: Vec<[u32; 4]>,
}

impl Grid {
    fn len(&self) -> usize {
        self.cells[0].len() + self.cells[1].len()
    }

    /// A level over a `w × h` grid whose solved cells are `solved`.
    fn new(
        solved: impl Fn(usize, usize) -> bool,
        (w, h): (usize, usize),
        edges: FrameEdges,
    ) -> Grid {
        let mut map = vec![NONE; w * h];
        let mut cells: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()];
        for y in 0..h {
            for x in 0..w {
                if solved(x, y) {
                    let c = (x + y) % 2;
                    map[y * w + x] = tag(c, cells[c].len());
                    cells[c].push((x as u32, y as u32));
                }
            }
        }
        let mut nbr = [0, 1].map(|c: usize| Vec::with_capacity(cells[c].len()));
        let mut diag = [0, 1].map(|c: usize| Vec::with_capacity(cells[c].len()));
        let mut spans: [Vec<Span>; 2] = [Vec::new(), Vec::new()];
        for c in 0..2 {
            let others = cells[1 - c].len() as u32;
            for (i, &(x, y)) in cells[c].iter().enumerate() {
                let (x, y) = (x as usize, y as usize);
                let mut refs = [others; 4];
                let mut a = 4f32;
                // Off the grid on a frame side is no neighbour at all
                // (Neumann), anywhere else a zero.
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
                let run = refs
                    .iter()
                    .all(|&j| j < others)
                    .then(|| refs.map(|j| j as usize));
                match spans[c].last_mut() {
                    Some(s) if run == s.run.map(|n| n.map(|j| j + s.len)) => s.len += 1,
                    _ => spans[c].push(Span { at: i, len: 1, run }),
                }
            }
        }
        Grid {
            size: (w, h),
            map,
            cells,
            nbr,
            diag,
            spans,
            children: [Vec::new(), Vec::new()],
            parents: Vec::new(),
        }
    }
}

/// What a solve needs of a spot's mask, and nothing of the picture.
struct Shape {
    /// Each box pixel's place in the ring, `NONE` off it.
    fixed_index: Vec<u32>,
    /// The ring's pixels.
    fixed: usize,
    /// The levels, the finest first.
    grids: Vec<Grid>,
}

impl Shape {
    fn new(kind: &[u8], (bw, bh): (usize, usize), edges: FrameEdges) -> Shape {
        let mut fixed_index = vec![NONE; bw * bh];
        let mut fixed = 0;
        for (k, &c) in kind.iter().enumerate() {
            if c == FIXED {
                fixed_index[k] = fixed as u32;
                fixed += 1;
            }
        }
        let unknown = |x: usize, y: usize| kind[y * bw + x] == UNKNOWN;
        // Coarser levels until one is small enough to sweep out.
        let mut grids = vec![Grid::new(unknown, (bw, bh), edges)];
        while let Some(fine) = grids.last_mut()
            && fine.len() > COARSEST
        {
            let (w, h) = fine.size;
            let (cw, rows) = (w.div_ceil(2), h.div_ceil(2));
            let all_four = |x: usize, y: usize| {
                let (fx, fy) = (2 * x, 2 * y);
                fx + 1 < w
                    && fy + 1 < h
                    && [0, 1, w, w + 1]
                        .iter()
                        .all(|d| fine.map[fy * w + fx + d] != NONE)
            };
            let mut coarse = Grid::new(all_four, (cw, rows), edges);
            if coarse.len() >= fine.len() {
                break;
            }
            // Children: of each coarse cell's four below, the two of colour 0,
            // whose tag is their index.
            for c in 0..2 {
                coarse.children[c] = coarse.cells[c]
                    .iter()
                    .map(|&(x, y)| {
                        let k = 2 * y as usize * w + 2 * x as usize;
                        [fine.map[k], fine.map[k + w + 1]]
                    })
                    .collect();
            }
            // Parents: the four coarse cells each fine cell is interpolated
            // from.
            let orphan = tag(0, coarse.cells[0].len());
            fine.parents = fine.cells[0]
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
                    let qy = side(py, y % 2 == 1, rows, edges[2], edges[3]);
                    let at = |ax: Option<i64>, ay: Option<i64>| {
                        ax.zip(ay)
                            .map(|(ax, ay)| coarse.map[ay as usize * cw + ax as usize])
                            .filter(|&t| t != NONE)
                            .unwrap_or(orphan)
                    };
                    [
                        at(Some(px), Some(py)),
                        at(qx, Some(py)),
                        at(Some(px), qy),
                        at(qx, qy),
                    ]
                })
                .collect();
            grids.push(coarse);
        }
        Shape {
            fixed_index,
            fixed,
            grids,
        }
    }

    /// What it holds, for the cache's budget.
    fn bytes(&self) -> usize {
        let of = |g: &Grid| {
            let cells = g.len();
            std::mem::size_of_val(g.map.as_slice())
                + cells * (size_of::<(u32, u32)>() + size_of::<[u32; 4]>() + size_of::<f32>())
                + g.spans.iter().map(Vec::len).sum::<usize>() * size_of::<Span>()
                + g.children.iter().map(Vec::len).sum::<usize>() * size_of::<[u32; 2]>()
                + std::mem::size_of_val(g.parents.as_slice())
        };
        std::mem::size_of_val(self.fixed_index.as_slice())
            + self.grids.iter().map(of).sum::<usize>()
    }
}

/// One level's values for the cycle, `CH` a cell.
struct Level<const CH: usize> {
    /// One zero past the last cell.
    e: [Vec<[f32; CH]>; 2],
    f: [Vec<[f32; CH]>; 2],
    /// The residual of colour 0 after the first sweeps.
    r: Vec<[f32; CH]>,
}

/// Solve for `m` on the `UNKNOWN` cells of a `bw × bh` box, given `ch`
/// values per `FIXED` cell (in scan order) in `ring`. `edges` says which
/// sides of the box are the frame's edge. The caller guarantees that every
/// neighbour of an unknown inside the box is an unknown or fixed, that one
/// outside the box is outside the frame, and that there is a fixed cell.
/// `cache` holds the shape of the box's mask between calls; the answer is the
/// same bits with or without it.
#[expect(clippy::too_many_arguments)]
pub(crate) fn solve(
    kind: &[u8],
    (bw, bh): (usize, usize),
    edges: FrameEdges,
    ch: usize,
    ring: &[f64],
    threads: usize,
    cancel: Cancel,
    cache: Option<&RenderCache>,
) -> Result<Solved, PixlError> {
    debug_assert_eq!(kind.len(), bw * bh);
    if bw * bh >= (1usize << 31) {
        return Err(PixlError::grade(
            "retouch",
            "a heal this large is past what the solver indexes",
        ));
    }
    let kept = cache.map(|cache| {
        let mut h = Sha256::new();
        h.update(b"Retouch.heal.shape");
        h.update((bw as u64).to_le_bytes());
        h.update((bh as u64).to_le_bytes());
        h.update(edges.map(u8::from));
        h.update(kind);
        (cache, NodeKey(h.finalize().into()))
    });
    let shape = match kept.and_then(|(cache, key)| cache.state(&key)?.downcast::<Shape>().ok()) {
        Some(shape) => shape,
        None => {
            let shape = Arc::new(Shape::new(kind, (bw, bh), edges));
            if let Some((cache, key)) = kept {
                cache.put_state(key, shape.clone(), shape.bytes());
            }
            shape
        }
    };
    match ch {
        1 => multigrid::<1>(&shape, kind, (bw, bh), ring, threads, cancel),
        3 => multigrid::<3>(&shape, kind, (bw, bh), ring, threads, cancel),
        _ => Err(PixlError::invariant(
            "retouch",
            "a heal of neither 1 nor 3 channels",
        )),
    }
}

/// [`solve`], `CH` values a cell.
fn multigrid<const CH: usize>(
    shape: &Shape,
    kind: &[u8],
    (bw, bh): (usize, usize),
    ring: &[f64],
    threads: usize,
    cancel: Cancel,
) -> Result<Solved, PixlError> {
    debug_assert_eq!(ring.len(), shape.fixed * CH);
    let Some(top) = shape.grids.first() else {
        return Err(PixlError::invariant("retouch", "a heal with no level"));
    };
    let mut levels: Vec<Level<CH>> = shape
        .grids
        .iter()
        .map(|g| {
            let zeros = |c: usize, past: usize| vec![[0f32; CH]; g.cells[c].len() + past];
            Level {
                e: [zeros(0, 1), zeros(1, 1)],
                f: [zeros(0, 0), zeros(1, 0)],
                r: zeros(0, 0),
            }
        })
        .collect();
    // The residual, first with the ring folded in.
    let mut r = [0, 1].map(|c: usize| vec![[0f64; CH]; top.cells[c].len()]);
    for c in 0..2 {
        for (r, &(x, y)) in r[c].iter_mut().zip(&top.cells[c]) {
            let (x, y) = (x as usize, y as usize);
            let mut near = |q: usize| {
                let j = shape.fixed_index[q];
                if j != NONE {
                    for (v, d) in r.iter_mut().zip(&ring[j as usize * CH..]) {
                        *v += d;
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
    // The answer, from the start, with a zero past each colour's last cell;
    // the direction likewise; and `A` times the direction.
    let mut m = start::<CH>(top, kind, (bw, bh), &shape.fixed_index, ring);
    let mut p = [0, 1].map(|c: usize| vec![[0f64; CH]; top.cells[c].len() + 1]);
    let mut q = [0, 1].map(|c: usize| vec![[0f64; CH]; top.cells[c].len()]);

    // A share of the larger colour of the finest level.
    let widest = top.cells.iter().map(Vec::len).max().unwrap_or(0);
    let members = par::runs_min(widest, threads, MIN_PER_RUN);
    let none = (0f64, [0f64; CH]);
    let (cycles, residual) = par::with_team(members, |team| {
        // The largest `|r| / a`, and each channel's largest `|r|`.
        let mut most = none;
        for c in 0..2 {
            let (mine, other) = (&m[c], &m[1 - c]);
            let blocks = r[c].chunks_mut(MIN_PER_RUN).enumerate();
            most = blockwise(team, blocks, none, |(b, r)| {
                let first = *b * MIN_PER_RUN;
                let mine = &mine[first..];
                stencil(top, c, first, r, mine, mine, other, |r, m, _, s, a| {
                    *r -= a * m - s;
                });
                measure(r, &top.diag[c][first..])
            })
            .fold(most, larger);
        }

        let mut cycles = 0u32;
        // `p·q` of the direction before: none yet.
        let mut pq = [0f64; CH];
        while most.0 >= TOLERANCE && cycles < MAX_CYCLES {
            cancel.check("retouch")?;
            // The cycle's right-hand side: `r` over its largest.
            let largest = most.1;
            // (One so small that its inverse overflows is 0.)
            let down = largest.map(|s| if s >= f64::MIN_POSITIVE { 1.0 / s } else { 0.0 });
            if let Some(finest) = levels.first_mut() {
                for (f, r) in finest.f.iter_mut().zip(&r) {
                    team.max_over(f, MIN_PER_RUN, |first, run| {
                        for (f, r) in run.iter_mut().zip(&r[first..]) {
                            *f = std::array::from_fn(|k| (r[k] * down[k]) as f32);
                        }
                        0.0
                    });
                }
            }
            v_cycle(&shape.grids, &mut levels, team);
            let Some(finest) = levels.first() else {
                break;
            };
            let mut zq = [0f64; CH];
            for c in 0..2 {
                let blocks = finest.e[c]
                    .chunks(MIN_PER_RUN)
                    .zip(q[c].chunks(MIN_PER_RUN));
                zq = blockwise(team, blocks, [0.0; CH], |(z, q)| dot(z, q)).fold(zq, add);
            }
            let beta: [f64; CH] = std::array::from_fn(|k| {
                if pq[k] > 0.0 {
                    -zq[k] * largest[k] / pq[k]
                } else {
                    0.0
                }
            });
            for c in 0..2 {
                let z = &finest.e[c];
                let cells = top.cells[c].len();
                team.max_over(&mut p[c][..cells], MIN_PER_RUN, |first, run| {
                    for (p, z) in run.iter_mut().zip(&z[first..]) {
                        for (k, p) in p.iter_mut().enumerate() {
                            *p = f64::from(z[k]) * largest[k] + beta[k] * *p;
                        }
                    }
                    0.0
                });
            }
            pq = [0.0; CH];
            let mut pr = [0f64; CH];
            for c in 0..2 {
                let (mine, other, r) = (&p[c], &p[1 - c], &r[c]);
                let blocks = q[c].chunks_mut(MIN_PER_RUN).enumerate();
                let sums = blockwise(team, blocks, ([0.0; CH], [0.0; CH]), |(b, q)| {
                    let first = *b * MIN_PER_RUN;
                    let p = &mine[first..][..q.len()];
                    stencil(top, c, first, q, p, p, other, |q, p, _, s, a| {
                        *q = a * p - s
                    });
                    (dot(p, q), dot(p, &r[first..]))
                });
                (pq, pr) = sums.fold((pq, pr), |(pq, pr), (a, b)| (add(pq, a), add(pr, b)));
            }
            let alpha: [f64; CH] =
                std::array::from_fn(|k| if pq[k] > 0.0 { pr[k] / pq[k] } else { 0.0 });
            most = none;
            for c in 0..2 {
                let blocks = m[c]
                    .chunks_mut(MIN_PER_RUN)
                    .zip(r[c].chunks_mut(MIN_PER_RUN))
                    .zip(p[c].chunks(MIN_PER_RUN))
                    .zip(q[c].chunks(MIN_PER_RUN))
                    .zip(top.diag[c].chunks(MIN_PER_RUN));
                most = blockwise(team, blocks, none, |((((m, r), p), q), diag)| {
                    let moved = m.iter_mut().zip(r.iter_mut()).zip(p.iter().zip(q.iter()));
                    for ((m, r), (p, q)) in moved {
                        for k in 0..CH {
                            m[k] += alpha[k] * p[k];
                            r[k] -= alpha[k] * q[k];
                        }
                    }
                    measure(r, diag)
                })
                .fold(most, larger);
            }
            cycles += 1;
        }
        Ok::<_, PixlError>((cycles, most.0))
    })?;

    // Back into scan order.
    let mut out = Vec::with_capacity(top.len() * CH);
    for &t in top.map.iter().filter(|&&t| t != NONE) {
        let (c, i) = untag(t);
        out.extend_from_slice(&m[c][i]);
    }
    Ok(Solved {
        m: out,
        cycles,
        residual,
        converged: residual < TOLERANCE,
    })
}

/// Run `f` on every block, shared among the team, and give what each
/// returned in block order, so a sum over them is the same at any thread
/// count.
fn blockwise<B: Send, T: Copy + Send>(
    team: &mut Team,
    blocks: impl Iterator<Item = B>,
    zero: T,
    f: impl Fn(&mut B) -> T + Sync,
) -> impl Iterator<Item = T> {
    let mut held: Vec<(B, T)> = blocks.map(|b| (b, zero)).collect();
    team.max_over(&mut held, 1, |_, run| {
        for (block, out) in run {
            *out = f(block);
        }
        0.0
    });
    held.into_iter().map(|(_, out)| out)
}

/// `u · v` of each channel over the cells both hold.
fn dot<T: Copy + Into<f64>, const CH: usize>(u: &[[T; CH]], v: &[[f64; CH]]) -> [f64; CH] {
    let mut sum = [0f64; CH];
    for (u, v) in u.iter().zip(v) {
        for ((s, &u), v) in sum.iter_mut().zip(u).zip(v) {
            *s += u.into() * v;
        }
    }
    sum
}

fn add<const CH: usize>(a: [f64; CH], b: [f64; CH]) -> [f64; CH] {
    std::array::from_fn(|k| a[k] + b[k])
}

/// The largest `|r| / a` of these cells, and each channel's largest `|r|`.
fn measure<const CH: usize>(r: &[[f64; CH]], diag: &[f32]) -> (f64, [f64; CH]) {
    let mut worst = 0f64;
    let mut largest = [0f64; CH];
    for (r, &a) in r.iter().zip(diag) {
        let a = f64::from(a);
        for (l, r) in largest.iter_mut().zip(r) {
            *l = l.max(r.abs());
            worst = worst.max(r.abs() / a);
        }
    }
    (worst, largest)
}

fn larger<const CH: usize>(a: (f64, [f64; CH]), b: (f64, [f64; CH])) -> (f64, [f64; CH]) {
    (a.0.max(b.0), std::array::from_fn(|k| a.1[k].max(b.1[k])))
}

/// `each(out, x, y, Σ neighbour, a)` on every value of `out`, the cells from
/// `first` of colour `c`. `x` and `y` start at the same cell; `other` is the
/// other colour whole, with its zero.
#[expect(clippy::too_many_arguments)]
#[inline]
fn stencil<T: Copy + From<f32> + Add<Output = T>, const CH: usize>(
    grid: &Grid,
    c: usize,
    first: usize,
    out: &mut [[T; CH]],
    x: &[[T; CH]],
    y: &[[T; CH]],
    other: &[[T; CH]],
    each: impl Fn(&mut T, T, T, T, T),
) {
    let end = first + out.len();
    let spans = &grid.spans[c];
    let from = spans.partition_point(|s| s.at + s.len <= first);
    for s in spans[from..].iter().take_while(|s| s.at < end) {
        let (lo, hi) = (s.at.max(first), (s.at + s.len).min(end));
        let (at, len) = (lo - first, hi - lo);
        match s.run {
            Some(near) => {
                let [left, right, up, down] =
                    near.map(|n| other[n + (lo - s.at)..][..len].as_flattened());
                let mine = out[at..][..len]
                    .as_flattened_mut()
                    .iter_mut()
                    .zip(x[at..][..len].as_flattened())
                    .zip(y[at..][..len].as_flattened());
                let four = left.iter().zip(right).zip(up).zip(down);
                for (((out, &x), &y), (((&l, &r), &u), &d)) in mine.zip(four) {
                    each(out, x, y, l + r + u + d, T::from(4.0));
                }
            }
            None => {
                let cells = out[at..][..len]
                    .iter_mut()
                    .zip(&x[at..][..len])
                    .zip(&y[at..][..len]);
                let near = grid.nbr[c][lo..hi].iter().zip(&grid.diag[c][lo..hi]);
                for (((out, x), y), (four, &a)) in cells.zip(near) {
                    let [l, r, u, d] = four.map(|j| &other[j as usize]);
                    for k in 0..CH {
                        each(
                            &mut out[k],
                            x[k],
                            y[k],
                            l[k] + r[k] + u[k] + d[k],
                            T::from(a),
                        );
                    }
                }
            }
        }
    }
}

#[inline]
fn tag(colour: usize, i: usize) -> u32 {
    i as u32 | if colour == 1 { COLOUR_BIT } else { 0 }
}

#[inline]
fn untag(t: u32) -> (usize, usize) {
    (usize::from(t & COLOUR_BIT != 0), (t & !COLOUR_BIT) as usize)
}

/// One V-cycle from `levels[0]` down: `e` from zero towards the solution of
/// its `f`.
fn v_cycle<const CH: usize>(grids: &[Grid], levels: &mut [Level<CH>], team: &mut Team) {
    let (Some((grid, grids)), Some((here, below))) =
        (grids.split_first(), levels.split_first_mut())
    else {
        return;
    };
    // From zero, colour 0's neighbours are all 0: `f / a`. Every other value
    // of `e` is written before it is read.
    let (f, diag) = (&here.f[0], &grid.diag[0]);
    team.max_over(&mut here.e[0][..f.len()], MIN_PER_RUN, |first, run| {
        for ((e, f), &a) in run.iter_mut().zip(&f[first..]).zip(&diag[first..]) {
            *e = f.map(|f| f / a);
        }
        0.0
    });
    sweep(grid, here, 1, team);
    let sweeps = if below.is_empty() {
        COARSE_SWEEPS
    } else {
        SMOOTH
    };
    for _ in 1..sweeps {
        sweep(grid, here, 0, team);
        sweep(grid, here, 1, team);
    }
    let (Some(coarse_grid), Some(coarse)) = (grids.first(), below.first_mut()) else {
        return;
    };
    // `r = f − (a·e − Σ e_neighbour)` for colour 0; colour 1's is 0 after a
    // sweep that ends on it.
    let [e, other] = &here.e;
    let f = &here.f[0];
    team.max_over(&mut here.r, MIN_PER_RUN, |first, run| {
        let (f, e) = (&f[first..], &e[first..]);
        stencil(grid, 0, first, run, f, e, other, |r, f, e, s, a| {
            *r = f - (a * e - s);
        });
        0.0
    });
    // The coarse right-hand side: each cell's residuals summed.
    let fine_r = &here.r[..];
    for (f, children) in coarse.f.iter_mut().zip(&coarse_grid.children) {
        team.max_over(f, MIN_PER_RUN, |first, run| {
            for (v, two) in run.iter_mut().zip(&children[first..]) {
                let [a, b] = two.map(|j| &fine_r[j as usize]);
                *v = std::array::from_fn(|k| a[k] + b[k]);
            }
            0.0
        });
    }
    v_cycle(grids, below, team);
    // The correction, bilinearly, to colour 0: the sweeps that follow make
    // colour 1 from it.
    let Some(coarse) = below.first() else {
        return;
    };
    let ce = [&coarse.e[0][..], &coarse.e[1][..]];
    let parents = &grid.parents;
    team.max_over(
        &mut here.e[0][..parents.len()],
        MIN_PER_RUN,
        |first, run| {
            for (v, four) in run.iter_mut().zip(&parents[first..]) {
                let [near, across, down, far] = four.map(|t| {
                    let (cc, j) = untag(t);
                    &ce[cc][j]
                });
                for (k, s) in v.iter_mut().enumerate() {
                    *s += (9.0 * near[k] + 3.0 * across[k] + 3.0 * down[k] + far[k]) / 16.0;
                }
            }
            0.0
        },
    );
    for _ in 0..SMOOTH {
        sweep(grid, here, 1, team);
        sweep(grid, here, 0, team);
    }
}

/// One Gauss–Seidel half-sweep: colour `c` from the other.
fn sweep<const CH: usize>(grid: &Grid, level: &mut Level<CH>, c: usize, team: &mut Team) {
    let [e0, e1] = &mut level.e;
    let (mine, other) = if c == 0 { (e0, &*e1) } else { (e1, &*e0) };
    let f = &level.f[c];
    team.max_over(&mut mine[..f.len()], MIN_PER_RUN, |first, run| {
        let f = &f[first..];
        stencil(grid, c, first, run, f, f, other, |e, f, _, s, a| {
            *e = (f + s) / a;
        });
        0.0
    });
}

/// The start on the finest level (see the module): row and column
/// interpolation of the ring, with a zero past each colour's last cell.
fn start<const CH: usize>(
    top: &Grid,
    kind: &[u8],
    (bw, bh): (usize, usize),
    fixed_index: &[u32],
    ring: &[f64],
) -> [Vec<[f64; CH]>; 2] {
    // The estimates are summed in `e`, and counted here.
    let mut e = [0, 1].map(|c: usize| vec![[0f64; CH]; top.cells[c].len() + 1]);
    let mut count = [0, 1].map(|c: usize| vec![0u8; top.cells[c].len()]);
    let map = &top.map;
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
                let (colour, n) = untag(map[at(j)]);
                for (c, sum) in e[colour][n].iter_mut().enumerate() {
                    *sum += match (before, after) {
                        (Some(a), Some(b)) => {
                            let t = (j + 1 - first) as f64 / (last + 2 - first) as f64;
                            let (va, vb) = (ring[a * CH + c], ring[b * CH + c]);
                            va + (vb - va) * t
                        }
                        (Some(a), None) => ring[a * CH + c],
                        (None, Some(b)) => ring[b * CH + c],
                        (None, None) => 0.0,
                    };
                }
                count[colour][n] += 1;
            }
        }
    };
    for y in 0..bh {
        line(bw, &|i| y * bw + i);
    }
    for x in 0..bw {
        line(bh, &|i| i * bw + x);
    }
    let fixed = ring.len() / CH;
    let mut mean = [0f64; CH];
    for j in 0..fixed {
        for (c, m) in mean.iter_mut().enumerate() {
            *m += ring[j * CH + c];
        }
    }
    for m in mean.iter_mut() {
        *m /= fixed.max(1) as f64;
    }
    for (e, count) in e.iter_mut().zip(&count) {
        for (e, &n) in e.iter_mut().zip(count) {
            *e = if n > 0 {
                e.map(|sum| sum / f64::from(n))
            } else {
                mean
            };
        }
    }
    e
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
        let s = solve(&kind, (40, 40), NO_EDGES, 1, &ring, 1, Cancel::NONE, None).unwrap();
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
        let one = solve(&kind, (400, 400), NO_EDGES, 1, &ring, 1, Cancel::NONE, None).unwrap();
        let many = solve(&kind, (400, 400), NO_EDGES, 1, &ring, 7, Cancel::NONE, None).unwrap();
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
            let s = solve(&kind, size, edges, 1, &ring, 4, Cancel::NONE, None).unwrap();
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
            None,
        )
        .unwrap();
        assert!(s.converged);
        assert!(
            s.m.iter().all(|v| (v - 0.25).abs() < 1e-9),
            "{:?}",
            &s.m[..4]
        );
    }

    /// The answer by over-relaxation on the box itself, swept far past any
    /// tolerance: an independent solve. An unknown's neighbour off the box is
    /// past the frame's edge, so `a` is the neighbours it has.
    fn relaxed(kind: &[u8], (w, h): (usize, usize), ch: usize, ring: &[f64]) -> Vec<f64> {
        let mut v = vec![0f64; w * h * ch];
        let fixed = (0..w * h).filter(|&k| kind[k] == FIXED);
        for (k, d) in fixed.zip(ring.chunks_exact(ch)) {
            v[k * ch..(k + 1) * ch].copy_from_slice(d);
        }
        let unknown: Vec<usize> = (0..w * h).filter(|&k| kind[k] == UNKNOWN).collect();
        for _ in 0..6000 {
            for &k in &unknown {
                let (x, y) = (k % w, k / w);
                let near = [
                    (x > 0).then(|| k - 1),
                    (x + 1 < w).then(|| k + 1),
                    (y > 0).then(|| k - w),
                    (y + 1 < h).then(|| k + w),
                ];
                let a = near.iter().flatten().count() as f64;
                for c in 0..ch {
                    let sum: f64 = near.iter().flatten().map(|&q| v[q * ch + c]).sum();
                    v[k * ch + c] += 1.8 * (sum / a - v[k * ch + c]);
                }
            }
        }
        unknown
            .iter()
            .flat_map(|&k| v[k * ch..(k + 1) * ch].to_vec())
            .collect()
    }

    /// A ring of three channels that are three different systems, the middle
    /// one exactly 0.
    fn three(grey: &[f64]) -> Vec<f64> {
        grey.iter().flat_map(|&v| [v, 0.0, v * v]).collect()
    }

    fn noise(x: f64, y: f64) -> f64 {
        ((x * 12.9898 + y * 78.233).sin() * 43758.5453).fract()
    }

    #[test]
    fn every_spot_agrees_with_a_long_relaxation() {
        type Case = (
            String,
            (usize, usize),
            FrameEdges,
            Box<dyn Fn(f64, f64) -> bool>,
        );
        let disc = |cx: f64, cy: f64, r: f64| -> Box<dyn Fn(f64, f64) -> bool> {
            Box::new(move |x, y| (x - cx).hypot(y - cy) < r)
        };
        let mut cases: Vec<Case> = vec![
            (
                "ring".into(),
                (32, 32),
                NO_EDGES,
                Box::new(|x, y| {
                    let d = (x - 16.0).hypot(y - 16.0);
                    d > 5.0 && d < 14.0
                }),
            ),
            ("one pixel".into(), (3, 3), NO_EDGES, disc(1.5, 1.5, 0.5)),
            (
                "one pixel in a corner".into(),
                (2, 2),
                [true, false, true, false],
                disc(0.5, 0.5, 0.5),
            ),
            (
                "left edge".into(),
                (24, 24),
                [true, false, false, false],
                disc(0.0, 12.0, 9.0),
            ),
            (
                "right edge".into(),
                (24, 24),
                [false, true, false, false],
                disc(24.0, 12.0, 9.0),
            ),
            (
                "top edge".into(),
                (24, 24),
                [false, false, true, false],
                disc(12.0, 0.0, 9.0),
            ),
            (
                "bottom edge".into(),
                (24, 24),
                [false, false, false, true],
                disc(12.0, 24.0, 9.0),
            ),
            // All of the frame but its last column, which is the ring.
            (
                "whole frame".into(),
                (24, 24),
                [true; 4],
                Box::new(|x, _| x < 23.0),
            ),
        ];
        // Blobs: six discs each, placed by a hash.
        for seed in 0..4 {
            let at = move |n: usize, k: usize| noise((seed * 31 + n) as f64, k as f64).abs();
            let discs: Vec<(f64, f64, f64)> = (0..6)
                .map(|n| {
                    (
                        9.0 + 14.0 * at(n, 1),
                        9.0 + 14.0 * at(n, 2),
                        1.0 + 6.0 * at(n, 3),
                    )
                })
                .collect();
            cases.push((
                format!("blob {seed}"),
                (32, 32),
                NO_EDGES,
                Box::new(move |x, y| discs.iter().any(|&(cx, cy, r)| (x - cx).hypot(y - cy) < r)),
            ));
        }
        for (name, size, edges, inside) in cases {
            let (kind, grey) = shape(size, inside, noise);
            let ring = three(&grey);
            let want = relaxed(&kind, size, 3, &ring);
            let one = solve(&kind, size, edges, 3, &ring, 1, Cancel::NONE, None).unwrap();
            assert!(one.converged, "{name}: {} cycles", one.cycles);
            assert_eq!(one.m.len(), want.len(), "{name}");
            // The error is at most about `TOLERANCE · 4 / λ`, λ the smallest
            // eigenvalue: above 4e-3 for boxes this small.
            for (got, want) in one.m.iter().zip(&want) {
                assert!((got - want).abs() < 1e-8, "{name}: {got} vs {want}");
            }
            assert!(
                one.m.as_chunks::<3>().0.iter().all(|m| m[1] == 0.0),
                "{name}"
            );
        }
    }

    #[test]
    fn threads_change_no_bit_of_three_channels() {
        // Many blocks of each colour, so the sums are shared out.
        let (kind, grey) = shape(
            (400, 400),
            |x, y| {
                (x - 120.0).hypot(y - 150.0) < 90.0
                    || (x - 250.0).hypot(y - 200.0) < 110.0
                    || (x - 180.0).hypot(y - 300.0) < 70.0
            },
            noise,
        );
        let ring = three(&grey);
        let run = |threads| {
            let s = solve(
                &kind,
                (400, 400),
                NO_EDGES,
                3,
                &ring,
                threads,
                Cancel::NONE,
                None,
            )
            .unwrap();
            let bits: Vec<u64> = s.m.iter().map(|v| v.to_bits()).collect();
            (s.cycles, s.converged, s.residual.to_bits(), bits)
        };
        let one = run(1);
        assert!(one.1, "{} cycles", one.0);
        for threads in [3, 8] {
            assert!(run(threads) == one, "{threads} threads");
        }
    }

    #[test]
    fn a_kept_shape_gives_the_bits_of_a_fresh_one() {
        // The same mask with another ring (a spot that moved), then another
        // mask in the same box: each as if nothing had been kept.
        let round = |r: f64| move |x: f64, y: f64| (x - 40.0).hypot(y - 40.0) < r;
        let moved = |x: f64, y: f64| noise(x + 500.0, y);
        let cache = RenderCache::new(1 << 24);
        let run = |kind: &[u8], ring: &[f64], cache: Option<&RenderCache>| {
            let s = solve(kind, (80, 80), NO_EDGES, 3, ring, 2, Cancel::NONE, cache).unwrap();
            let bits: Vec<u64> = s.m.iter().map(|v| v.to_bits()).collect();
            (s.cycles, s.residual.to_bits(), bits)
        };
        let (kind, grey) = shape((80, 80), round(30.0), noise);
        run(&kind, &three(&grey), Some(&cache));
        let held = cache.used();
        assert!(held > 0, "the shape is kept");
        let (kind, grey) = shape((80, 80), round(30.0), moved);
        let ring = three(&grey);
        assert_eq!(run(&kind, &ring, Some(&cache)), run(&kind, &ring, None));
        assert_eq!(cache.used(), held, "and found again");
        let (kind, grey) = shape((80, 80), round(29.0), moved);
        let ring = three(&grey);
        assert_eq!(run(&kind, &ring, Some(&cache)), run(&kind, &ring, None));
        assert!(cache.used() > held, "another mask, another shape");
    }

    #[test]
    fn a_cancel_releases_the_team() {
        let noise = |x: f64, y: f64| ((x * 12.9898 + y * 78.233).sin() * 43758.5453).fract();
        let (kind, ring) = shape(
            (300, 300),
            |x, y| (x - 150.0).hypot(y - 150.0) < 140.0,
            noise,
        );
        let token = crate::cancel::CancelToken::new();
        token.cancel();
        let cancel = Cancel::of(Some(&token));
        // The team is at work (the first residual) before the first check;
        // the call returning at all is the workers let go.
        let got = solve(&kind, (300, 300), NO_EDGES, 1, &ring, 8, cancel, None);
        assert!(matches!(got.err(), Some(PixlError::Cancelled { .. })));
    }
}
