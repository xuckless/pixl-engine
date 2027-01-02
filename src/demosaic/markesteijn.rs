//! Frank Markesteijn's demosaic for Fuji's X-Trans mosaic, one pass, as
//! dcraw's `xtrans_interpolate(1)` computes it, in `f32` and unclamped.
//!
//! X-Trans greens repeat every 3 photosites, so each of the nine positions
//! of a 3 × 3 block has a fixed "hexagon" of green neighbours
//! ([`hexagons`]). The algorithm:
//!
//! 1. **Green bounds.** Each red or blue photosite records the smallest and
//!    largest of its six hexagon greens.
//! 2. **Four green estimates** at every red and blue photosite — along the
//!    two axes and the two diagonals of its hexagon, dcraw's weights
//!    (174/−46, 223/33/92, 164/92/33, over 256) — each clamped to the bounds.
//!    Each estimate fills one of four direction buffers.
//! 3. **Red and blue** in each buffer: at the solitary greens (the one green
//!    of a 3 × 3 block with no green beside it) by colour differences along
//!    the axis whose second difference is smaller; at red and blue
//!    photosites the other colour along the axis (or the 3-photosite step)
//!    the greens favour; at the greens of the 2 × 2 blocks along the
//!    hexagon pair that buffer stands for.
//! 4. **Homogeneity.** Each buffer goes to CIELAB (`f(t) = ∛t` above
//!    0.008856, `7.787t + 16/116` below, so a negative stays finite); its
//!    second derivative along the buffer's direction is
//!    `g² + (Δa + g·500/232)² + (Δb − g·500/580)²` with `g` the lightness's.
//!    A pixel counts, per buffer, the 3 × 3 neighbours whose derivative is at
//!    most 8 × the smallest of the four at the pixel; those counts are summed
//!    over 5 × 5.
//! 5. **The result** is the mean of the buffers whose sum is at least 7/8 of
//!    the largest (in integers, as dcraw's `max − (max >> 3)`).
//!
//! The work runs in 512 × 512 tiles overlapping by 16 px, dcraw's, each
//! writing only its interior, so every pixel is written by one tile. Where
//! this differs from dcraw:
//! - Each tile reads the mosaic, never another tile's output. dcraw works in
//!   place, so a tile's top and left margins hold its neighbour's finished
//!   pixels, and the result depends on the order the tiles run in.
//! - Step 3 fills the 2 × 2 green blocks in all four buffers. dcraw's
//!   one-pass fills two and leaves the diagonal buffers' red and blue at 0
//!   there, which only its homogeneity vote keeps out of the result; PIXL's
//!   is what dcraw's three-pass computes in its first pass.
//! - Buffers start at zero for every tile.
//! - The 8 px border is [`mean_around`](super::mean_around) of the mosaic alone.
//! - A photosite's own colour is its mosaic value, not a mean of four copies.

use super::{Cfa, fill_border};
use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::par;

/// dcraw's tile side and the overlap between neighbouring tiles.
const TS: usize = 512;
const OVERLAP: usize = 16;
/// Directions: the two axes and the two diagonals.
const NDIR: usize = 4;
/// The band at the frame's edge the tiles do not reach.
const BORDER: usize = 8;

/// A neighbour's position relative to a photosite, rows then columns.
pub(crate) type Offset = (isize, isize);

/// For each position of a 3 × 3 block, the eight hexagon offsets, and the
/// position of the solitary green. `None` for a tile that is not X-Trans.
pub(crate) type Hexagons = ([[[Offset; 8]; 3]; 3], (usize, usize));

/// The hexagons of a 6 × 6 tile, found as dcraw finds them: walking a
/// photosite's four axis neighbours (and the first again), the run of
/// non-greens decides which way the canonical pattern is turned.
pub(crate) fn hexagons(cfa: &Cfa) -> Option<Hexagons> {
    const ORTH: [isize; 12] = [1, 0, 0, 1, -1, 0, 0, -1, 1, 0, 0, 1];
    const PATT: [[isize; 16]; 2] = [
        [0, 1, 0, -1, 2, 0, -1, 0, 1, 1, 1, -1, 0, 0, 0, 0],
        [0, 1, 0, -2, 1, 0, -2, 0, 1, 1, -2, -2, 1, -1, -1, 1],
    ];
    let colour =
        |row: isize, col: isize| cfa.colour(row.rem_euclid(6) as usize, col.rem_euclid(6) as usize);
    let mut hex = [[[(0isize, 0isize); 8]; 3]; 3];
    let mut found = [[false; 3]; 3];
    let mut solitary = None;
    for row in 0..3isize {
        for col in 0..3isize {
            let g = usize::from(colour(row, col) == 1);
            let mut run = 0;
            for d in (0..10).step_by(2) {
                if colour(row + ORTH[d], col + ORTH[d + 2]) == 1 {
                    run = 0;
                } else {
                    run += 1;
                }
                if run == 4 {
                    solitary = Some((row as usize, col as usize));
                }
                if run == g + 1 {
                    for c in 0..8 {
                        let v = ORTH[d] * PATT[g][c * 2] + ORTH[d + 1] * PATT[g][c * 2 + 1];
                        let h = ORTH[d + 2] * PATT[g][c * 2] + ORTH[d + 3] * PATT[g][c * 2 + 1];
                        hex[row as usize][col as usize][c ^ ((g * 2) & d)] = (v, h);
                    }
                    found[row as usize][col as usize] = true;
                }
            }
        }
    }
    let solitary = solitary?;
    if !found.iter().flatten().all(|&f| f) {
        return None;
    }
    // What the algorithm relies on: the greens repeat every 3, and every red
    // or blue photosite's first six hexagon neighbours are green.
    for row in 0..6isize {
        for col in 0..6isize {
            if (colour(row, col) == 1) != (colour(row % 3, col % 3) == 1) {
                return None;
            }
            if colour(row, col) != 1 {
                let h = &hex[(row % 3) as usize][(col % 3) as usize];
                if h[..6].iter().any(|&(v, x)| colour(row + v, col + x) != 1) {
                    return None;
                }
            }
        }
    }
    Some((hex, solitary))
}

/// The filter's 6 × 6 tile laid out, so that a photosite's colour is two
/// remainders by a constant, not [`Cfa::colour`]'s divisions.
#[derive(Clone, Copy)]
struct Colours([[u8; 6]; 6]);

impl Colours {
    fn new(cfa: &Cfa) -> Self {
        Colours(std::array::from_fn(|row| {
            std::array::from_fn(|col| cfa.colour(row, col) as u8)
        }))
    }

    #[inline]
    fn of(&self, row: usize, col: usize) -> usize {
        usize::from(self.0[row % 6][col % 6])
    }
}

/// The mosaic as dcraw's four-channel image holds it before the tiles run:
/// a photosite's own channel is its value; a red or blue photosite's green
/// channel is its hexagon's smallest green and its fourth channel the
/// largest; every other channel 0.
struct Image<'a> {
    mosaic: &'a [f32],
    bounds: &'a [[f32; 2]],
    width: usize,
    /// The frame row the buffers' first row is.
    top: usize,
    colours: Colours,
}

impl Image<'_> {
    #[inline]
    fn chan(&self, row: usize, col: usize, ch: usize) -> f32 {
        let i = (row - self.top) * self.width + col;
        let own = self.colours.of(row, col);
        if ch == own {
            self.mosaic[i]
        } else if own != 1 && ch == 1 {
            self.bounds[i][0]
        } else if own != 1 && ch == 3 {
            self.bounds[i][1]
        } else {
            0.0
        }
    }

    #[inline]
    fn at(&self, row: usize, col: usize, (v, h): Offset, k: isize, ch: usize) -> f32 {
        self.chan(
            row.wrapping_add_signed(k * v),
            col.wrapping_add_signed(k * h),
            ch,
        )
    }
}

/// One tile's buffers, reused from tile to tile on a thread.
struct Buffers {
    rgb: Vec<[f32; 3]>,
    lab: Vec<[f32; 3]>,
    drv: Vec<f32>,
    homo: Vec<u8>,
}

impl Buffers {
    fn new() -> Self {
        Buffers {
            rgb: vec![[0.0; 3]; NDIR * TS * TS],
            lab: vec![[0.0; 3]; TS * TS],
            drv: vec![0.0; NDIR * TS * TS],
            homo: vec![0; NDIR * TS * TS],
        }
    }
}

/// What one tile writes: a block of the frame, interleaved RGB.
struct Block {
    row: usize,
    col: usize,
    width: usize,
    samples: Vec<f32>,
}

pub(super) fn markesteijn(
    mosaic: &[f32],
    width: usize,
    height: usize,
    cfa: &Cfa,
    camera_to_xyz: [[f32; 3]; 3],
    threads: usize,
    cancel: Cancel,
) -> Result<Vec<f32>, PixlError> {
    markesteijn_rows(
        mosaic,
        width,
        0,
        height,
        cfa,
        camera_to_xyz,
        0..height,
        threads,
        cancel,
    )
}

/// The whole frame's tile rows (each tile's top), and the frame rows each
/// writes, for a frame `height` tall: what [`markesteijn_rows`] runs. A band
/// of the frame computed alone gives the whole frame's samples only if it
/// runs these tiles; `crate::raw::bands` cuts its bands here.
pub(crate) fn tile_rows(height: usize) -> Vec<(usize, std::ops::Range<usize>)> {
    if height < 3 * BORDER {
        return Vec::new();
    }
    let tops = starts(height);
    tops.iter()
        .map(|&top| {
            let r0 = top.min(BORDER);
            let local = if height - top < TS + 4 {
                height - top + 2
            } else {
                (top + TS).min(height - 3) - top
            };
            (top, top + r0..top + local - BORDER)
        })
        .collect()
}

/// How far beyond its rows a tile reads the mosaic: its hexagon offsets
/// (three steps of up to two photosites) and the green bounds' own two.
pub(crate) const TILE_READS: usize = 8;

fn starts(len: usize) -> Vec<usize> {
    (3..)
        .step_by(TS - OVERLAP)
        .take_while(|&s| s + 19 < len)
        .collect()
}

/// [`markesteijn`] of a frame `height` tall, for its rows `rows` only, from
/// `mosaic` holding frame rows `top..top + mosaic.len() / width` (with `cfa`
/// anchored at the frame's first row). It runs the whole frame's tiles that
/// write `rows` — so `mosaic` must hold every row they read, [`TILE_READS`]
/// beyond [`tile_rows`]'s extents — and the frame's border, and returns
/// `rows.len() × width × 3` samples: what the whole frame's demosaic gives
/// those rows, bit for bit.
#[expect(clippy::too_many_arguments)]
pub(crate) fn markesteijn_rows(
    mosaic: &[f32],
    width: usize,
    top: usize,
    height: usize,
    cfa: &Cfa,
    camera_to_xyz: [[f32; 3]; 3],
    rows: std::ops::Range<usize>,
    threads: usize,
    cancel: Cancel,
) -> Result<Vec<f32>, PixlError> {
    let (hex, solitary) = hexagons(cfa).ok_or_else(|| {
        PixlError::unsupported(
            "raw scene develop",
            "the colour filter array is not X-Trans",
        )
    })?;
    let held = mosaic.len() / width.max(1);
    let mut out = vec![0f32; rows.len() * width * 3];

    // A frame too small for one tile is all border.
    if height < 3 * BORDER || width < 3 * BORDER {
        fill_border_rows(
            &mut out,
            mosaic,
            width,
            top,
            height,
            cfa,
            width.max(height),
            rows,
            threads,
        );
        return Ok(out);
    }

    // ── step 1: each red and blue photosite's green bounds ──────────────────
    let colours = Colours::new(cfa);
    let mut bounds = vec![[0f32; 2]; width * held];
    par::for_each_run_min(
        &mut bounds,
        width,
        par::min_rows(width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, lines| {
            for (j, line) in lines.chunks_exact_mut(width).enumerate() {
                let row = top + first + j;
                // The frame's edge, or the edge of the rows held.
                if row < 2 || row + 2 >= height || row < top + 2 || row + 2 >= top + held {
                    continue;
                }
                for (col, b) in line.iter_mut().enumerate().take(width - 2).skip(2) {
                    if colours.of(row, col) == 1 {
                        continue;
                    }
                    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                    for &(v, h) in &hex[row % 3][col % 3][..6] {
                        let g = mosaic[(row.wrapping_add_signed(v) - top) * width
                            + col.wrapping_add_signed(h)];
                        lo = lo.min(g);
                        hi = hi.max(g);
                    }
                    *b = [lo, hi];
                }
            }
        },
    );
    cancel.check("decode")?;

    // ── steps 2–5, tile by tile ─────────────────────────────────────────────
    let image = Image {
        mosaic,
        bounds: &bounds,
        width,
        top,
        colours,
    };
    let tiles: Vec<(usize, usize)> = tile_rows(height)
        .into_iter()
        .filter(|(_, written)| written.start < rows.end && rows.start < written.end)
        .flat_map(|(t, _)| starts(width).into_iter().map(move |left| (t, left)))
        .collect();
    let lab = Lab::new(camera_to_xyz);
    let blocks = par::map_ranges_min(
        tiles.len(),
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut buffers = Buffers::new();
            tiles[first..first + count]
                .iter()
                .map(|&(t, left)| tile(&image, height, &hex, solitary, &lab, t, left, &mut buffers))
                .collect::<Vec<Block>>()
        },
    );
    for block in blocks.into_iter().flatten() {
        for (j, line) in block.samples.chunks_exact(3 * block.width).enumerate() {
            let row = block.row + j;
            if !rows.contains(&row) {
                continue;
            }
            let at = 3 * ((row - rows.start) * width + block.col);
            out[at..at + line.len()].copy_from_slice(line);
        }
    }
    cancel.check("decode")?;

    fill_border_rows(
        &mut out, mosaic, width, top, height, cfa, BORDER, rows, threads,
    );
    Ok(out)
}

/// [`fill_border`] for frame rows `rows` of a frame `height` tall, from
/// `mosaic` holding frame rows from `top`, into `out` (`rows` only).
#[expect(clippy::too_many_arguments)]
fn fill_border_rows(
    out: &mut [f32],
    mosaic: &[f32],
    width: usize,
    top: usize,
    height: usize,
    cfa: &Cfa,
    band: usize,
    rows: std::ops::Range<usize>,
    threads: usize,
) {
    if top == 0 && rows == (0..height) && mosaic.len() == width * height {
        fill_border(out, mosaic, width, height, cfa, band, threads);
        return;
    }
    let held = mosaic.len() / width.max(1);
    // The held rows as a frame of their own: the colour filter array seen
    // from their first row; `mean_around` clamps at their edges, which are
    // the frame's own where the frame's border is filled.
    let local = cfa.shifted(0, top);
    par::for_each_run_min(
        out,
        3 * width,
        par::min_rows(width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, lines| {
            for (j, line) in lines.chunks_exact_mut(3 * width).enumerate() {
                let row = rows.start + first + j;
                let whole = row < band || row + band >= height;
                let r = row - top;
                for col in 0..width {
                    if !whole && col >= band && col + band < width {
                        continue;
                    }
                    let own = local.colour(r, col);
                    for c in 0..3 {
                        line[3 * col + c] = if c == own {
                            mosaic[r * width + col]
                        } else {
                            super::mean_around(mosaic, width, held, &local, r, col, c)
                        };
                    }
                }
            }
        },
    );
}

/// Camera RGB to CIELAB, D65 white at `L = 100`.
struct Lab {
    m: [[f32; 3]; 3],
}

impl Lab {
    fn new(m: [[f32; 3]; 3]) -> Self {
        Lab { m }
    }

    #[inline]
    fn of(&self, rgb: [f32; 3]) -> [f32; 3] {
        let f = |t: f32| {
            if t > 0.008856 {
                t.cbrt()
            } else {
                7.787 * t + 16.0 / 116.0
            }
        };
        let xyz = self
            .m
            .map(|row| row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2]);
        let (x, y, z) = (f(xyz[0]), f(xyz[1]), f(xyz[2]));
        [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
    }
}

#[expect(clippy::too_many_arguments)]
fn tile(
    image: &Image<'_>,
    height: usize,
    hex: &[[[Offset; 8]; 3]; 3],
    (sgrow, sgcol): (usize, usize),
    lab: &Lab,
    top: usize,
    left: usize,
    b: &mut Buffers,
) -> Block {
    let width = image.width;
    let colours = image.colours;
    let ts = TS as isize;
    let mrow = (top + TS).min(height - 3);
    let mcol = (left + TS).min(width - 3);
    let idx = |row: usize, col: usize| (row - top) * TS + (col - left);
    let lin = |(v, h): Offset| v * ts + h;
    let plane = |d: usize| d * TS * TS;

    b.rgb.fill([0.0; 3]);
    b.lab.fill([0.0; 3]);
    b.drv.fill(0.0);
    b.homo.fill(0);

    // The tile's copy of the image, in every direction.
    for row in top..mrow {
        for col in left..mcol {
            let px = [
                image.chan(row, col, 0),
                image.chan(row, col, 1),
                image.chan(row, col, 2),
            ];
            for d in 0..NDIR {
                b.rgb[plane(d) + idx(row, col)] = px;
            }
        }
    }

    // ── step 2: green along both axes and both diagonals ─────────────────────
    for row in top..mrow {
        for col in left..mcol {
            let f = colours.of(row, col);
            if f == 1 {
                continue;
            }
            let hx = &hex[row % 3][col % 3];
            let g = |k: isize, n: usize| image.at(row, col, hx[n], k, 1);
            let own = image.chan(row, col, f);
            let same = |k: isize, n: usize| image.at(row, col, hx[n], k, f);
            let colour = [
                174.0 * (g(1, 1) + g(1, 0)) - 46.0 * (g(2, 1) + g(2, 0)),
                223.0 * g(1, 3) + g(1, 2) * 33.0 + 92.0 * (own - same(-1, 2)),
                164.0 * g(1, 4) + 92.0 * g(-2, 4) + 33.0 * (2.0 * own - same(3, 4) - same(-3, 4)),
                164.0 * g(1, 5) + 92.0 * g(-2, 5) + 33.0 * (2.0 * own - same(3, 5) - same(-3, 5)),
            ];
            let (lo, hi) = (image.chan(row, col, 1), image.chan(row, col, 3));
            let swap = usize::from((row - sgrow).is_multiple_of(3));
            for (c, v) in colour.into_iter().enumerate() {
                b.rgb[plane(c ^ swap) + idx(row, col)][1] = (v / 256.0).min(hi).max(lo);
            }
        }
    }

    // ── step 3a: red and blue at the solitary greens ─────────────────────────
    let first = |start: usize, sg: usize| (start - sg + 4) / 3 * 3 + sg;
    for row in (first(top, sgrow)..mrow - 2).step_by(3) {
        for col in (first(left, sgcol)..mcol - 2).step_by(3) {
            let base = idx(row, col) as isize;
            let mut h = colours.of(row, col + 1);
            let mut diff = [0f32; 6];
            let mut colour = [[0f32; 6]; 3];
            let mut buffer = 0usize;
            let mut i: isize = 1;
            for d in 0..6 {
                for c in 0..2 {
                    let off = i << c;
                    let px = |o: isize| b.rgb[plane(buffer) + (base + o) as usize];
                    let g = 2.0 * px(0)[1] - px(off)[1] - px(-off)[1];
                    colour[h][d] = g + px(off)[h] + px(-off)[h];
                    if d > 1 {
                        let e = px(off)[1] - px(-off)[1] - px(off)[h] + px(-off)[h];
                        diff[d] += e * e + g * g;
                    }
                    h ^= 2;
                }
                if d > 1 && d & 1 == 1 && diff[d - 1] < diff[d] {
                    colour[0][d] = colour[0][d - 1];
                    colour[2][d] = colour[2][d - 1];
                }
                if d < 2 || d & 1 == 1 {
                    let at = plane(buffer) + base as usize;
                    b.rgb[at][0] = colour[0][d] / 2.0;
                    b.rgb[at][2] = colour[2][d] / 2.0;
                    buffer += 1;
                }
                i = if i == 1 { ts } else { 1 };
                h ^= 2;
            }
        }
    }

    // ── step 3b: blue at red photosites and red at blue ──────────────────────
    for row in top + 3..mrow - 3 {
        for col in left + 3..mcol - 3 {
            let f = 2 - colours.of(row, col);
            if f == 1 {
                continue;
            }
            let base = idx(row, col) as isize;
            let c: isize = if !(row - sgrow).is_multiple_of(3) {
                ts
            } else {
                1
            };
            let h: isize = 3 * (c ^ ts ^ 1);
            for d in 0..NDIR {
                let at = |o: isize| b.rgb[plane(d) + (base + o) as usize];
                let g0 = at(0)[1];
                let i = if d > 1
                    || ((d as isize ^ c) & 1) != 0
                    || ((g0 - at(c)[1]).abs() + (g0 - at(-c)[1]).abs())
                        < 2.0 * ((g0 - at(h)[1]).abs() + (g0 - at(-h)[1]).abs())
                {
                    c
                } else {
                    h
                };
                let v = (at(i)[f] + at(-i)[f] + 2.0 * g0 - at(i)[1] - at(-i)[1]) / 2.0;
                b.rgb[plane(d) + base as usize][f] = v;
            }
        }
    }

    // ── step 3c: red and blue at the greens of the 2 × 2 blocks ──────────────
    for row in top + 2..mrow - 2 {
        if (row - sgrow).is_multiple_of(3) {
            continue;
        }
        for col in left + 2..mcol - 2 {
            if (col - sgcol).is_multiple_of(3) {
                continue;
            }
            let base = idx(row, col) as isize;
            let hx = &hex[row % 3][col % 3];
            for d in 0..NDIR {
                let (p, q) = (lin(hx[2 * d]), lin(hx[2 * d + 1]));
                let at = |o: isize| b.rgb[plane(d) + (base + o) as usize];
                let px = if p + q != 0 {
                    let g = 3.0 * at(0)[1] - 2.0 * at(p)[1] - at(q)[1];
                    [0, 2].map(|c| (g + 2.0 * at(p)[c] + at(q)[c]) / 3.0)
                } else {
                    let g = 2.0 * at(0)[1] - at(p)[1] - at(q)[1];
                    [0, 2].map(|c| (g + at(p)[c] + at(q)[c]) / 2.0)
                };
                let at = plane(d) + base as usize;
                b.rgb[at][0] = px[0];
                b.rgb[at][2] = px[1];
            }
        }
    }

    // ── step 4: CIELAB, derivatives, homogeneity ─────────────────────────────
    let (mrow, mcol) = (mrow - top, mcol - left);
    const STEP: [usize; 4] = [1, TS, TS + 1, TS - 1];
    for (d, &f) in STEP.iter().enumerate() {
        for row in 2..mrow - 2 {
            for col in 2..mcol - 2 {
                b.lab[row * TS + col] = lab.of(b.rgb[plane(d) + row * TS + col]);
            }
        }
        for row in 3..mrow - 3 {
            for col in 3..mcol - 3 {
                let i = row * TS + col;
                let (l, a, z) = (b.lab[i], b.lab[i + f], b.lab[i - f]);
                let g = 2.0 * l[0] - a[0] - z[0];
                let da = 2.0 * l[1] - a[1] - z[1] + g * 500.0 / 232.0;
                let db = 2.0 * l[2] - a[2] - z[2] - g * 500.0 / 580.0;
                b.drv[plane(d) + i] = g * g + da * da + db * db;
            }
        }
    }
    for row in 4..mrow - 4 {
        for col in 4..mcol - 4 {
            let i = row * TS + col;
            let tr = 8.0
                * (0..NDIR)
                    .map(|d| b.drv[plane(d) + i])
                    .fold(f32::MAX, f32::min);
            for d in 0..NDIR {
                let mut n = 0u8;
                for v in [i - TS, i, i + TS] {
                    for j in [v - 1, v, v + 1] {
                        n += u8::from(b.drv[plane(d) + j] <= tr);
                    }
                }
                b.homo[plane(d) + i] = n;
            }
        }
    }

    // ── step 5: the mean of the most homogeneous directions ──────────────────
    let mrow = if height - top < TS + 4 {
        height - top + 2
    } else {
        mrow
    };
    let mcol = if width - left < TS + 4 {
        width - left + 2
    } else {
        mcol
    };
    let (r0, c0) = (top.min(BORDER), left.min(BORDER));
    let block_width = mcol - BORDER - c0;
    let mut samples = Vec::with_capacity((mrow - BORDER - r0) * block_width * 3);
    for row in r0..mrow - BORDER {
        for col in c0..mcol - BORDER {
            let i = row * TS + col;
            let mut hm = [0u32; NDIR];
            for (d, sum) in hm.iter_mut().enumerate() {
                for v in 0..5 {
                    for h in 0..5 {
                        *sum += u32::from(b.homo[plane(d) + i + v * TS + h - 2 * TS - 2]);
                    }
                }
            }
            let mut max = hm.iter().copied().max().unwrap_or(0);
            max -= max >> 3;
            let (mut avg, mut n) = ([0f32; 3], 0f32);
            for (d, &sum) in hm.iter().enumerate() {
                if sum >= max {
                    for (a, v) in avg.iter_mut().zip(b.rgb[plane(d) + i]) {
                        *a += v;
                    }
                    n += 1.0;
                }
            }
            let (frow, fcol) = (row + top, col + left);
            let own = colours.of(frow, fcol);
            for (c, v) in avg.iter().enumerate() {
                samples.push(if c == own {
                    image.chan(frow, fcol, own)
                } else {
                    v / n
                });
            }
        }
    }
    Block {
        row: top + r0,
        col: left + c0,
        width: block_width,
        samples,
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::XTRANS;
    use super::*;

    #[test]
    fn every_red_and_blue_photosite_has_a_green_hexagon_in_every_shift() {
        let cfa = Cfa::new(6, 6, XTRANS.to_vec()).unwrap();
        for y in 0..6 {
            for x in 0..6 {
                let shifted = cfa.shifted(x, y);
                let (_, (sr, sc)) = hexagons(&shifted).expect("an X-Trans shift");
                // The solitary green has no green beside it.
                assert_eq!(shifted.colour(sr, sc), 1);
                for (dr, dc) in [(1, 0), (0, 1), (5, 0), (0, 5)] {
                    assert_ne!(shifted.colour(sr + dr, sc + dc), 1, "{x},{y}");
                }
                // The tile laid out answers as the filter does.
                let colours = Colours::new(&shifted);
                assert!(
                    (0..13).all(|r| (0..13).all(|c| colours.of(r, c) == shifted.colour(r, c)))
                );
            }
        }
    }
}
