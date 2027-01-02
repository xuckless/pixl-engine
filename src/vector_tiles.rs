//! What each tile of a vector fill or stroke has to walk. A pixel reads its
//! tile's list instead of every segment of the path; both devices read the one
//! list [`Tiles::of`] makes, and the CPU's coverage is the plain walk's bit
//! for bit (`document::fill_coverage`, and the stroke walk in the tests).
//!
//! **Tiles are fixed to the canvas** ([`Grid`]): squares of `2^k` canvas
//! pixels (`k` may be negative) on whole multiples of their side, the power of
//! two nearest [`TILE`] output pixels. A zoom inside one octave and a pan over
//! the region filed leave the lists as they are.
//!
//! **What a pixel's coverage is.** A fill's is the area of the pixel's square
//! inside it: the winding averaged over the square, from the segments that
//! cross its rows ([`winding_area`]), then the rule ([`winding_cover`]). A
//! stroke's is the box of its band across the pixel ([`band_cover`]). Either
//! is exact where one edge, or two parallel ones, cross the pixel.
//!
//! **Why leaving a segment out is exact.** `p` runs over the pixel centres in
//! the tile's closed square, in canvas pixels. A device's f32 point picks its
//! tile by `floor(p / side)`, an exact division, so the point lies in the
//! square of the tile it reads, whichever side of an edge rounding put it on;
//! it is within a few `ε L` of the true centre, which the margin below covers
//! for the distance, for the winding of what is not listed and for the steps
//! alike. A point past the region is read in the nearest tile, as close to it.
//!
//! * Near. A segment is near the tile when its part within `reach + margin`
//!   of the tile's rows comes within `reach + margin` of its columns. A pixel's
//!   side is at most [`Grid`]'s `pixel`, a power of two fixed by the octave, so
//!   `reach` is half of it for a fill (no further segment enters the pixel's
//!   square), and for a stroke its widest half width, cap or band and half
//!   of it (the box of the band there holds none of the pixel).
//! * Winding. A segment that is not near is wholly left of the pixel's square
//!   and adds nothing, or wholly right of it and adds the rows it crosses:
//!   `share(b.y) − share(a.y)` of [`row_share`], a step at each end. An end
//!   above or below every pixel of the tile is a constant (the tile's
//!   winding); an end level with them is listed as a step, and opposite steps
//!   at one height cancel, so a shape wholly to the right leaves nothing. The
//!   sum is in whole numbers ([`winding_units`]), so a list gives the walk
//!   over every segment, bit for bit.
//! * A whole subpath whose box is past `reach + margin` from the region filed,
//!   on any side, is not filed at all: it is near none of its points, and a
//!   loop that lies wholly to one side winds round none of them.
//! * `margin` is `1/16 + 32 ε L` canvas pixels, `ε` of f32 and `L` the
//!   largest coordinate in the region filed or the path: the device's f32 points,
//!   pixel centres, distances and crossings are each within a few `ε L` of
//!   the true ones, so nothing left out can round into reach.
//!
//! **By runs** ([`Fill::run`], [`Stroke::run`]). The processor reads a row a
//! tile at a time: the tile's number once, and one value for all of it where
//! its list states one (a fill's with no segment and no step: wholly inside or
//! outside; a stroke's with nothing). Else a fill works out each segment's
//! [`Crossing`] of the row once and adds it whole to the pixels left of it,
//! and both give the pixels the numbers [`Fill::coverage`] and
//! [`Stroke::coverage`] give one at a time.

use std::iter::from_fn;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use crate::cancel::Cancel;
use crate::document::{
    Bounds, Crossing, FillRule, Flat, LineCap, NOWHERE, PathOp, StrokeAlign, StrokeRun,
    VectorStroke, components, crosses, dist, row_share, seg_dist, snapped, stroke_runs, union,
    winding_area, winding_cover, winding_units,
};
use crate::error::PixlError;
use crate::graph::{NodeKey, Rect};
use crate::par::{self, Threads};

/// The side a tile is nearest to, in output pixels. A path so dense that the
/// lists would hold more words than their tiles hold such pixels takes twice
/// the side, up to two tiles an axis.
pub(crate) const TILE: u32 = 16;

/// The most pixels a run gives one by one.
pub(crate) const RUN: usize = 32;

/// The coverage plane of `rect`, its rows shared among the caller's threads
/// and each read by runs: `run` is [`Fill::run`], or what is made of one.
pub(crate) fn plane(
    rect: Rect,
    threads: &Threads,
    run: impl Fn(Range<i64>, i64, &mut [f32; RUN]) -> (usize, Option<f32>) + Sync,
) -> Vec<f32> {
    let width = rect.width as usize;
    let mut out = vec![0.0f32; rect.pixels()];
    if width > 0 {
        par::for_each_run_min(
            &mut out,
            width,
            par::min_rows(width),
            threads,
            |first, rows| {
                let mut each = [0.0; RUN];
                for (r, mut row) in rows.chunks_exact_mut(width).enumerate() {
                    let y = rect.y + (first + r) as i64;
                    while !row.is_empty() {
                        let x = rect.right() - row.len() as i64;
                        let (n, even) = run(x..rect.right(), y, &mut each);
                        let (to, rest) = std::mem::take(&mut row).split_at_mut(n);
                        match even {
                            Some(value) => to.fill(value),
                            None => to.copy_from_slice(&each[..n]),
                        }
                        row = rest;
                    }
                }
            },
        );
    }
    out
}

/// The most tiles a path's whole box is filed over, so that a pan files
/// nothing.
const BOX_TILES: f64 = 4096.0;

/// Else the rectangle asked is grown out to whole blocks of this many tiles a
/// side.
const BLOCK: f64 = 32.0;

/// The words of a path's header that state its tiles: the side (f32), the
/// first tile's x and y (i32), the tiles across and down, where the group
/// table begins and where the segment table does.
pub(crate) const TILE_WORDS: usize = 7;

/// The words the lists may always take, however small the region.
const LEAST_BUDGET: u64 = 1 << 18;

/// The region a path is filed over: squares of the canvas `side` canvas pixels
/// long, a power of two, on whole multiples of it, `count` of them along each
/// axis from the `first`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Grid {
    side: f64,
    first: [i64; 2],
    count: [u32; 2],
    /// No side of an output pixel is longer, in canvas pixels: a power of two,
    /// an eighth of the starting side unless the two axes' scales differ.
    pixel: f64,
}

impl Grid {
    /// The tiles for `flats`, filled or stroked by `stroke`, in a picture of
    /// which the output pixels `rect` at `per_canvas` are asked: of the side
    /// nearest [`TILE`] output pixels; over the path's box grown by its ink
    /// where that holds the pixels asked and is at most [`BOX_TILES`], else
    /// over the blocks of [`BLOCK`] tiles that do, cut to the box if it holds
    /// them. One pixel a path is nowhere near takes its own tile alone.
    pub(crate) fn of(
        flats: &[Flat],
        stroke: Option<&VectorStroke>,
        (rect, per_canvas): (Rect, [f64; 2]),
    ) -> Grid {
        let per = per_canvas[0].max(per_canvas[1]);
        let side = 2f64.powi((f64::from(TILE) / per).log2().round() as i32);
        let least = per_canvas[0].min(per_canvas[1]);
        let pixel = 2f64
            .powi((1.0 / least).log2().ceil() as i32)
            .max(side / 8.0);
        let per_side = side.recip();
        let tile = |v: f64| (v * per_side).floor();
        // The first and last tiles of the pixel centres asked.
        let asked = [
            [
                tile((rect.x as f64 + 0.5) / per_canvas[0]),
                tile((rect.y as f64 + 0.5) / per_canvas[1]),
            ],
            [
                tile((rect.right() as f64 - 0.5) / per_canvas[0]),
                tile((rect.bottom() as f64 - 0.5) / per_canvas[1]),
            ],
        ];
        // The ink's reach, and a tile for what a rectangle rounded out to
        // whole pixels adds.
        let grow = stroke.map_or(0.0, widest) + pixel / 2.0 + side;
        let [lo, hi] = flats.iter().map(|f| f.bounds).fold(NOWHERE, union);
        let own = [lo.map(|v| tile(v - grow)), hi.map(|v| tile(v + grow))];
        let holds = (0..2).all(|a| own[0][a] <= asked[0][a] && asked[1][a] <= own[1][a]);
        let across = |a: usize| own[1][a] - own[0][a] + 1.0;
        let apart = (0..2).any(|a| asked[1][a] < own[0][a] || own[1][a] < asked[0][a]);
        let [first, last] = if holds && across(0) * across(1) <= BOX_TILES {
            own
        } else if apart && asked[0] == asked[1] {
            // The clear pixel that stands for a path out of view.
            asked
        } else {
            let mut first = asked[0].map(|t| (t / BLOCK).floor() * BLOCK);
            let mut last = asked[1].map(|t| (t / BLOCK).floor() * BLOCK + BLOCK - 1.0);
            if holds {
                first = [0, 1].map(|a| first[a].max(own[0][a]));
                last = [0, 1].map(|a| last[a].min(own[1][a]));
            }
            [first, last]
        };
        Grid {
            side,
            first: first.map(|v| v as i64),
            count: [0, 1].map(|a| (last[a] - first[a] + 1.0) as u32),
            pixel,
        }
    }

    /// The part of the canvas the tiles cover.
    fn area(self) -> Bounds {
        [
            self.first.map(|f| f as f64 * self.side),
            [0, 1].map(|a| (self.first[a] + i64::from(self.count[a])) as f64 * self.side),
        ]
    }

    /// Whether the words filed by it serve a picture `other` was made for.
    pub(crate) fn holds(self, other: Grid) -> bool {
        let end = |g: Grid, a: usize| g.first[a] + i64::from(g.count[a]);
        (self.side, self.pixel) == (other.side, other.pixel)
            && (0..2).all(|a| self.first[a] <= other.first[a] && end(other, a) <= end(self, a))
    }

    pub(crate) fn tiles(self) -> u64 {
        u64::from(self.count[0]) * u64::from(self.count[1])
    }

    /// The key a path's widest words on tiles of its size are noted under.
    pub(crate) fn widest_key(self, path: NodeKey) -> NodeKey {
        let h = Sha256::new().chain_update(b"widest").chain_update(path.0);
        let h = h.chain_update(self.side.to_bits().to_le_bytes());
        NodeKey(
            h.chain_update(self.pixel.to_bits().to_le_bytes())
                .finalize()
                .into(),
        )
    }

    /// The key the words of a path filed by `grid` stand under (none where the
    /// paint has no path): `path`, its node's key at no scale or rectangle,
    /// and the tiles.
    pub(crate) fn key(path: NodeKey, grid: Option<Grid>) -> NodeKey {
        let mut h = Sha256::new().chain_update(b"filed").chain_update(path.0);
        if let Some(Grid {
            side,
            first,
            count,
            pixel,
        }) = grid
        {
            h.update(side.to_bits().to_le_bytes());
            h.update(pixel.to_bits().to_le_bytes());
            for v in first {
                h.update(v.to_le_bytes());
            }
            for v in count {
                h.update(v.to_le_bytes());
            }
        }
        NodeKey(h.finalize().into())
    }
}

/// The segments from which the lists are filed on the caller's threads.
const PARALLEL_EDGES: usize = 4096;

/// The most segments times tiles of a path whose rows are listed by walking a
/// row's segments once a column; a larger one's are filed in [`Buckets`].
const FEW: usize = 1024;

/// How a row of tiles finds each column's segments. Both give the same words.
#[derive(Clone, Copy, Debug)]
enum Way {
    /// By walking the row's segments once a column.
    Walked,
    /// By filing them in [`Buckets`] by column first.
    Bucketed,
}

/// A step reference whose step is downwards (`−1`).
const DOWN: u32 = 1 << 31;

/// A segment as the lists file it.
struct Edge {
    pts: [[f64; 2]; 2],
    /// Past this distance from `pts` it changes no coverage.
    reach: f64,
}

/// The buffers the filing works in, kept by a worker from path to path.
#[derive(Default)]
pub(crate) struct Scratch {
    /// The segments that meet a row, group after group, with the rows they
    /// meet.
    met: Vec<(u32, Range<usize>)>,
    /// For each group its part of `met` and the rows it is in.
    filed: Vec<(Range<usize>, Range<usize>)>,
    rows: Rows,
    /// Where each tile's next words go.
    at: Vec<u32>,
    /// The arrays a path is gathered in, given back by `packed` for the next.
    edges: Vec<Edge>,
    along: Vec<Along>,
    ops: Vec<PathOp>,
    groups: Vec<Group>,
}

/// One run of rows' entries, and what it files them with.
#[derive(Default)]
struct Rows {
    /// The entries one after another, and each one's tile and length.
    body: Vec<u32>,
    parts: Vec<(usize, u32)>,
    /// A group's segments by row.
    in_row: Buckets,
    /// A row's segments, each with the columns it is near.
    spans: Vec<(u32, Range<usize>)>,
    /// The segments near each column of a row, and those that are wholly to
    /// the right of every column before one.
    near: Buckets,
    enter: Buckets,
    /// The steps level with the row: height, count, reference.
    steps: Vec<(u64, i32, u32)>,
}

/// One group's part of one row of tiles.
struct Row<'a> {
    group: usize,
    counts: Counts,
    edges: &'a [Edge],
    /// A step below the first height is not listed, one past the second is
    /// winding for the whole row.
    level: [f64; 2],
    /// The number of the row's first tile.
    tile: usize,
    /// The columns walked.
    columns: Range<usize>,
}

impl Row<'_> {
    /// The row's entries, column by column from the right, onto `body` and
    /// `parts`, and how many words they are. `near` gives the segments near a
    /// column; `enter` those that are wholly to the right of it and not of the
    /// one after.
    fn list<N, E>(
        self,
        near: impl Fn(usize) -> N,
        enter: impl Fn(usize) -> E,
        steps: &mut Vec<(u64, i32, u32)>,
        body: &mut Vec<u32>,
        parts: &mut Vec<(usize, u32)>,
    ) -> u64
    where
        N: Iterator<Item = u32> + Clone,
        E: Iterator<Item = u32>,
    {
        let [under, over] = self.level;
        let from = body.len();
        let mut winding = 0i32;
        steps.clear();
        for column in self.columns.rev() {
            for s in enter(column) {
                for (end, sign) in [(1, 1), (0, -1)] {
                    let y = self.edges[s as usize].pts[end][1];
                    if y > over {
                        winding += sign;
                    } else if y >= under {
                        let bits = y.to_bits();
                        match steps.iter().position(|t| t.0 == bits) {
                            Some(k) => {
                                steps[k].1 += sign;
                                if steps[k].1 == 0 {
                                    steps.swap_remove(k);
                                }
                            }
                            None => steps.push((bits, sign, s << 1 | end as u32)),
                        }
                    }
                }
            }
            let listed = near(column);
            let any = listed.clone().next().is_some();
            let needed = match self.counts {
                Counts::Loop | Counts::Open => any,
                Counts::Fill { rule, intersect } => {
                    any || !steps.is_empty() || inside(rule, winding) != intersect
                }
            };
            if needed {
                let before = body.len();
                let count: u32 = steps.iter().map(|t| t.1.unsigned_abs()).sum();
                // The segments are counted as they are written.
                body.extend([self.group as u32, winding as u32, 0, count]);
                body.extend(listed);
                body[before + 2] = (body.len() - before - 4) as u32;
                for &(_, n, r) in steps.iter() {
                    let r = if n < 0 { r | DOWN } else { r };
                    body.extend((0..n.unsigned_abs()).map(|_| r));
                }
                parts.push((self.tile + column, (body.len() - before) as u32));
            }
        }
        (body.len() - from) as u64
    }
}

/// Lists by key in one buffer: counted, then filled, each list in the order
/// given.
#[derive(Default)]
struct Buckets {
    ends: Vec<u32>,
    items: Vec<u32>,
}

impl Buckets {
    /// The lists of `pairs` of a key below `keys` and an item.
    fn fill(&mut self, keys: usize, pairs: impl Iterator<Item = (usize, u32)> + Clone) {
        self.ends.clear();
        self.ends.resize(keys, 0);
        for (key, _) in pairs.clone() {
            self.ends[key] += 1;
        }
        // Each count becomes where its list begins, and, filled, where it ends.
        let mut total = 0;
        for end in &mut self.ends {
            let held = *end;
            *end = total;
            total += held;
        }
        self.items.clear();
        self.items.resize(total as usize, 0);
        for (key, item) in pairs {
            self.items[self.ends[key] as usize] = item;
            self.ends[key] += 1;
        }
    }

    fn get(&self, key: usize) -> &[u32] {
        let from = key.checked_sub(1).map_or(0, |k| self.ends[k]);
        &self.items[from as usize..self.ends[key] as usize]
    }
}

/// What a group of segments asks of a tile's list.
#[derive(Clone, Copy)]
enum Counts {
    /// A fill's component: distance and inside.
    Fill { rule: FillRule, intersect: bool },
    /// A closed stroke: distance and inside.
    Loop,
    /// An open stroke or a dash: distance alone.
    Open,
}

struct Group {
    edges: Range<usize>,
    counts: Counts,
}

/// What every comparison of the lists allows, in canvas pixels, among
/// coordinates up to `largest`.
fn margin(largest: f64) -> f64 {
    1.0 / 16.0 + 32.0 * f64::from(f32::EPSILON) * largest
}

/// The largest of `from` and the coordinates of `points`, signs aside.
fn greatest(from: f64, points: &[[f64; 2]]) -> f64 {
    points
        .as_flattened()
        .iter()
        .fold(from, |l, v| l.max(v.abs()))
}

/// Whether a subpath in `bounds`, whose segments change no coverage further
/// than `reach` from them, can change a point of `area`.
fn meets(bounds: Bounds, reach: f64, [first, last]: Bounds) -> bool {
    let r = reach + margin(greatest(0.0, &[bounds[0], bounds[1], first, last]));
    (0..2).all(|axis| bounds[0][axis] - r <= last[axis] && bounds[1][axis] + r >= first[axis])
}

/// The share of a pixel `side` canvas pixels long short of an edge `past` of
/// its centre: all of it half a side inside, none half a side out.
fn ramp(past: f64, side: f64) -> f64 {
    (0.5 - past / side).clamp(0.0, 1.0)
}

/// The box of a band `width` across over a pixel `side` long whose centre
/// lies `past` the band's near edge (negative inside it): the length of the
/// pixel the band holds, so a band of half a pixel covers half wherever it
/// lies, and one wider than a pixel has [`ramp`]'s value at a lone edge.
fn band_cover(past: f64, width: f64, side: f64) -> f64 {
    ramp(past, side) - ramp(past + width, side)
}

/// Whether a winding (or a count of crossings) is inside under `rule`.
fn inside(rule: FillRule, winding: i32) -> bool {
    match rule {
        FillRule::NonZero => winding != 0,
        FillRule::EvenOdd => winding & 1 != 0,
    }
}

/// The lists of one render: for each tile where its entries begin (and, one
/// past the last, where they end), then the entries, in the groups' order. An
/// entry is a group, the winding of the steps that are constant over the
/// tile, a count of segments and one of steps, the segments' places and the
/// steps (`2 segment + end`, [`DOWN`] for `−1`).
struct Tiles {
    grid: Grid,
    /// `1 / grid.side`. The side is a power of two, so this is one too,
    /// exactly, and `v * per_side` and `v / side` round the same exact number:
    /// the same bits, subnormal and overflowing ones too. No finite scale
    /// makes a side below `2⁻¹⁰²³`, the one whose reciprocal is not exact; a
    /// side of 0 or infinity differs only in which NaN it gives, and every
    /// reader's `floor`, `max` and `as` pass that by.
    per_side: f64,
    words: Vec<u32>,
}

/// One group's part of a tile's list.
struct Entry<'a> {
    group: usize,
    winding: i32,
    edges: &'a [u32],
    steps: &'a [u32],
}

impl Entry<'_> {
    /// What everything not listed as a segment adds to the winding averaged
    /// over the pixel of half sides `half` round `p`, in [`winding_units`].
    fn winding_over(&self, edges: &[Edge], p: [f64; 2], half: [f64; 2]) -> i64 {
        let whole = winding_units(1.0) * i64::from(self.winding);
        self.steps.iter().fold(whole, |wind, &r| {
            let end = edges[((r & !DOWN) >> 1) as usize].pts[(r & 1) as usize];
            let part = winding_units(row_share(p, half, end[1]));
            if r & DOWN == 0 {
                wind + part
            } else {
                wind - part
            }
        })
    }

    /// The winding at height `y` of everything not listed as a segment.
    fn winding_at(&self, edges: &[Edge], y: f64) -> i32 {
        self.steps.iter().fold(self.winding, |wind, &r| {
            let end = edges[((r & !DOWN) >> 1) as usize].pts[(r & 1) as usize];
            match (end[1] > y, r & DOWN) {
                (false, _) => wind,
                (true, 0) => wind + 1,
                (true, _) => wind - 1,
            }
        })
    }
}

/// The lists, the group table and the segment table as one upload.
pub(crate) struct Packed {
    pub(crate) words: Vec<u32>,
    /// The header's words of the tiles ([`TILE_WORDS`]).
    pub(crate) tiles: [u32; TILE_WORDS],
}

impl Tiles {
    /// The tiles of `grid`, nothing filed.
    fn over(grid: Grid) -> Tiles {
        Tiles {
            grid,
            per_side: grid.side.recip(),
            words: Vec::new(),
        }
    }

    /// The lists over `grid`, its side doubled where they are too long, with
    /// room after them for the `tail` words [`Tiles::packed`] appends.
    /// `largest` is the [`greatest`] coordinate of `edges`.
    fn of(
        grid: Grid,
        edges: &[Edge],
        groups: &[Group],
        (largest, tail): (f64, usize),
        work: (&Threads, Cancel),
        field: &str,
        scratch: &mut Scratch,
    ) -> Result<Tiles, PixlError> {
        if edges.len() >= (DOWN >> 1) as usize {
            return Err(PixlError::invalid(
                field,
                "more path segments than a GPU word counts",
            ));
        }
        let margin = margin(greatest(largest, &grid.area()));
        // Of the tiles' own pixels, not the scale's: one octave, one answer.
        let [across, down] = grid.count.map(u64::from);
        let budget = (across * down)
            .saturating_mul(u64::from(TILE * TILE))
            .max(LEAST_BUDGET);
        let mut tiles = Tiles::over(grid);
        loop {
            // Two tiles an axis may straddle a multiple of any side.
            let whole = tiles.grid.count.iter().all(|&n| n <= 2);
            let budget = if whole { u64::MAX } else { budget };
            let bounds = (margin, budget, tail);
            let few = (edges.len() as u64).saturating_mul(tiles.grid.tiles()) <= FEW as u64;
            let way = if few { Way::Walked } else { Way::Bucketed };
            if tiles.file(edges, groups, bounds, way, work, field, scratch)? {
                return Ok(tiles);
            }
            let Grid {
                side,
                first,
                count,
                pixel,
            } = tiles.grid;
            let wider = first.map(|f| f.div_euclid(2));
            tiles = Tiles::over(Grid {
                pixel,
                side: 2.0 * side,
                first: wider,
                count: [0, 1].map(|a| {
                    let last = (first[a] + i64::from(count[a]) - 1).div_euclid(2);
                    (last - wider[a] + 1) as u32
                }),
            });
        }
    }

    /// The tiles of the region along `axis` whose closed square meets
    /// `lo..=hi` canvas pixels.
    fn span(&self, lo: f64, hi: f64, axis: usize) -> Range<usize> {
        let Grid { first, count, .. } = self.grid;
        let (origin, count) = (first[axis] as f64, count[axis] as usize);
        let from = ((lo * self.per_side).ceil() - 1.0 - origin).max(0.0);
        let last = (hi * self.per_side).floor() - origin;
        let end = if last < 0.0 {
            0
        } else {
            (last as usize).saturating_add(1).min(count)
        };
        (from as usize).min(count)..end
    }

    /// The closed extent of tile `k` along `axis`, in canvas pixels.
    fn band(&self, k: usize, axis: usize) -> [f64; 2] {
        let from = (self.grid.first[axis] + k as i64) as f64;
        [from * self.grid.side, (from + 1.0) * self.grid.side]
    }

    /// Make `words` over the grid; `false` when they would pass `budget`. Each
    /// run of rows is filed on its own thread, and the lists are the same at
    /// any count.
    #[allow(clippy::too_many_arguments)]
    fn file(
        &mut self,
        edges: &[Edge],
        groups: &[Group],
        (margin, budget, tail): (f64, u64, usize),
        way: Way,
        (threads, cancel): (&Threads, Cancel),
        field: &str,
        scratch: &mut Scratch,
    ) -> Result<bool, PixlError> {
        let [cols, rows] = self.grid.count.map(|n| n as usize);
        let count = cols * rows;
        // How far above and below the tile its pixels' squares reach.
        let rise = self.grid.pixel / 2.0;
        let Scratch {
            met,
            filed,
            rows: kept,
            at,
            ..
        } = scratch;
        met.clear();
        met.reserve(edges.len());
        filed.clear();
        filed.extend(groups.iter().map(|group| {
            let from = met.len();
            met.extend(group.edges.clone().filter_map(|s| {
                let [a, b] = edges[s].pts;
                let r = edges[s].reach + margin;
                let found = self.span(a[1].min(b[1]) - r, a[1].max(b[1]) + r, 1);
                (!found.is_empty()).then_some((s as u32, found))
            }));
            // An intersection empties what it does not cover, so it is in
            // every row; any other group only where it has a segment.
            let reached = match group.counts {
                Counts::Fill {
                    intersect: true, ..
                } => 0..rows,
                Counts::Fill { .. } | Counts::Loop | Counts::Open => {
                    let here = &met[from..];
                    let first = here.iter().map(|t| t.1.start).min().unwrap_or(0);
                    first..here.iter().map(|t| t.1.end).max().unwrap_or(0)
                }
            };
            (from..met.len(), reached)
        }));
        let held = AtomicU64::new(count as u64 + 1);
        let least = if edges.len() < PARALLEL_EDGES {
            rows
        } else {
            1
        };
        let tiles = &*self;
        let (met, filed) = (&*met, &*filed);
        // The entries of the `n` rows from `first`, into `run`; `false` once
        // the lists pass the budget.
        let walk = |first: usize, n: usize, run: &mut Rows| -> Result<bool, PixlError> {
            let Rows {
                body,
                parts,
                in_row,
                spans,
                near,
                enter,
                steps,
            } = run;
            body.clear();
            parts.clear();
            for (g, (group, (part, reached))) in groups.iter().zip(filed).enumerate() {
                cancel.check(field)?;
                let (from, to) = (reached.start.max(first), reached.end.min(first + n));
                if from >= to {
                    continue;
                }
                let of_group = &met[part.clone()];
                if let Way::Bucketed = way {
                    let by_row = of_group.iter().flat_map(|(s, found)| {
                        let found = found.start.max(from)..found.end.min(to);
                        found.map(move |row| (row - from, *s))
                    });
                    in_row.fill(to - from, by_row);
                }
                let winds = match group.counts {
                    Counts::Fill { .. } | Counts::Loop => true,
                    Counts::Open => false,
                };
                for row in from..to {
                    let [top, bottom] = tiles.band(row, 1);
                    // Left of every listed column the loops' windings and
                    // steps add up to nothing.
                    let (mut lo, mut hi) = (cols, 0);
                    spans.clear();
                    let mut span = |s: u32| {
                        let edge = &edges[s as usize];
                        let r = edge.reach + margin;
                        let [left, right] = x_within(edge.pts, top - r, bottom + r);
                        let columns = tiles.span(left - r, right + r, 0);
                        lo = lo.min(columns.start);
                        hi = hi.max(columns.start.max(columns.end));
                        spans.push((s, columns));
                    };
                    match way {
                        Way::Walked => of_group
                            .iter()
                            .filter(|(_, found)| found.contains(&row))
                            .for_each(|&(s, _)| span(s)),
                        Way::Bucketed => in_row.get(row - from).iter().for_each(|&s| span(s)),
                    }
                    let walked = match group.counts {
                        Counts::Fill {
                            intersect: true, ..
                        } => 0..cols,
                        Counts::Fill { .. } | Counts::Loop | Counts::Open => lo..hi,
                    };
                    let lists = Row {
                        group: g,
                        counts: group.counts,
                        edges,
                        level: [top - rise - margin, bottom + rise + margin],
                        tile: row * cols,
                        columns: walked,
                    };
                    let spans: &[(u32, Range<usize>)] = spans;
                    let made = match way {
                        Way::Walked => lists.list(
                            |column: usize| {
                                let near = spans.iter().filter(move |(_, c)| c.contains(&column));
                                near.map(|t| t.0)
                            },
                            |column: usize| {
                                let enter = spans
                                    .iter()
                                    .filter(move |(_, c)| winds && c.start == column + 1);
                                enter.map(|t| t.0)
                            },
                            steps,
                            body,
                            parts,
                        ),
                        Way::Bucketed => {
                            // The buckets hold the columns `lo..=hi` alone.
                            let width = hi.saturating_sub(lo);
                            let listed = spans.iter().flat_map(|(s, columns)| {
                                columns.clone().map(move |column| (column - lo, *s))
                            });
                            near.fill(width, listed);
                            let entering = spans
                                .iter()
                                .filter(|(_, columns)| winds && columns.start > 0)
                                .map(|(s, columns)| (columns.start - lo, *s));
                            enter.fill(width + 1, entering);
                            let (near, enter) = (&*near, &*enter);
                            lists.list(
                                |column: usize| {
                                    let found: &[u32] = if (lo..hi).contains(&column) {
                                        near.get(column - lo)
                                    } else {
                                        &[]
                                    };
                                    found.iter().copied()
                                },
                                |column: usize| {
                                    let found: &[u32] = if (lo..=hi).contains(&(column + 1)) {
                                        enter.get(column + 1 - lo)
                                    } else {
                                        &[]
                                    };
                                    found.iter().copied()
                                },
                                steps,
                                body,
                                parts,
                            )
                        }
                    };
                    // Whoever adds the last words sees them all, so the lists
                    // are refused exactly when they pass the budget.
                    if made > 0 && held.fetch_add(made, Ordering::Relaxed) + made > budget {
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        };
        // One run works in the worker's own buffers.
        let many: Vec<Rows>;
        let done: &[Rows] = if par::runs_min(rows, threads.workers(), least) <= 1 {
            if !walk(0, rows, kept)? {
                return Ok(false);
            }
            std::slice::from_ref(kept)
        } else {
            let runs = par::map_ranges_min(rows, least, threads, |first, n| {
                let mut run = Rows::default();
                walk(first, n, &mut run).map(|fits| fits.then_some(run))
            });
            let mut whole = Vec::with_capacity(runs.len());
            for run in runs {
                match run? {
                    Some(run) => whole.push(run),
                    None => return Ok(false),
                }
            }
            many = whole;
            &many
        };
        let held = held.into_inner();
        if u32::try_from(held).is_err() {
            return Err(PixlError::invalid(
                field,
                "more tile entries than a GPU word counts",
            ));
        }
        // Where each tile begins: its words counted, then summed.
        let mut words = Vec::with_capacity(held as usize + tail);
        words.resize(held as usize, 0u32);
        for &(tile, len) in done.iter().flat_map(|run| &run.parts) {
            words[tile + 1] += len;
        }
        words[0] = (count + 1) as u32;
        for tile in 0..count {
            words[tile + 1] += words[tile];
        }
        at.clear();
        at.extend_from_slice(&words[..count]);
        for run in done {
            let mut from = 0;
            for &(tile, len) in &run.parts {
                let (to, len) = (at[tile] as usize, len as usize);
                words[to..to + len].copy_from_slice(&run.body[from..from + len]);
                at[tile] += len as u32;
                from += len;
            }
        }
        self.words = words;
        Ok(true)
    }

    /// The entries of the tile the canvas point `p` lies in, or of the
    /// nearest one of the region.
    fn at(&self, p: [f64; 2]) -> impl Iterator<Item = Entry<'_>> {
        self.list(self.tile(p))
    }

    /// The number of that tile.
    fn tile(&self, p: [f64; 2]) -> usize {
        let Grid { first, count, .. } = self.grid;
        let tile = |axis: usize| {
            let k = (p[axis] * self.per_side).floor() as i64 - first[axis];
            k.clamp(0, i64::from(count[axis]) - 1) as usize
        };
        tile(1) * count[0] as usize + tile(0)
    }

    /// The tile the pixel `x.start` of the row at canvas height `y` reads, at
    /// `per` output pixels a canvas pixel across, and the first pixel of `x`
    /// that reads another.
    fn along(&self, x: Range<i64>, y: f64, per: f64) -> (usize, i64) {
        let tile = |x: i64| self.tile([(x as f64 + 0.5) / per, y]);
        let t = tile(x.start);
        let Grid {
            side, first, count, ..
        } = self.grid;
        // The tile's number never falls as x grows, and the last column takes
        // every pixel past it.
        let column = t % count[0] as usize;
        if column + 1 == count[0] as usize {
            return (t, x.end);
        }
        let edge = (first[0] + column as i64 + 1) as f64 * side;
        let mut end = ((edge * per - 0.5).ceil() as i64).clamp(x.start + 1, x.end);
        // The guess is put right by the very number each pixel reads.
        while end < x.end && tile(end) == t {
            end += 1;
        }
        while end > x.start + 1 && tile(end - 1) != t {
            end -= 1;
        }
        (t, end)
    }

    /// The entries of tile `t`.
    fn list(&self, t: usize) -> impl Iterator<Item = Entry<'_>> {
        let mut rest = &self.words[self.words[t] as usize..self.words[t + 1] as usize];
        from_fn(move || {
            let [group, winding, edges, steps, tail @ ..] = rest else {
                return None;
            };
            let (edges, tail) = tail.split_at(*edges as usize);
            let (steps, tail) = tail.split_at(*steps as usize);
            rest = tail;
            Some(Entry {
                group: *group as usize,
                winding: *winding as i32,
                edges,
                steps,
            })
        })
    }

    /// The lists, then `groups`, then `segments`, as the kernel reads them.
    fn packed<const N: usize>(
        self,
        groups: impl Iterator<Item = u32>,
        segments: impl Iterator<Item = [u32; N]>,
        field: &str,
    ) -> Result<Packed, PixlError> {
        let words = |n: usize| {
            u32::try_from(n)
                .map_err(|_| PixlError::invalid(field, "more entries than a GPU word counts"))
        };
        let mut all = self.words;
        let groups_at = words(all.len())?;
        all.extend(groups);
        let segments_at = words(all.len())?;
        // A segment's words at once, into the room [`Tiles::of`] left.
        for segment in segments {
            all.extend_from_slice(&segment);
        }
        words(all.len())?;
        let Grid {
            side, first, count, ..
        } = self.grid;
        let near = |v: i64| {
            i32::try_from(v)
                .map_err(|_| PixlError::invalid(field, "a tile past what a GPU word counts"))
        };
        Ok(Packed {
            words: all,
            tiles: [
                (side as f32).to_bits(),
                near(first[0])? as u32,
                near(first[1])? as u32,
                count[0],
                count[1],
                groups_at,
                segments_at,
            ],
        })
    }
}

/// The x extent of the part of the segment `a–b` with y in `lo..=hi`, which
/// it must meet.
fn x_within([a, b]: [[f64; 2]; 2], lo: f64, hi: f64) -> [f64; 2] {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let held = |y: f64| lo <= y && y <= hi;
    let (u, v) = if dy == 0.0 {
        (a[0], b[0])
    } else if held(a[1]) && held(b[1]) {
        // What `at` gives with no division: a bound past one end is 0 of the
        // way (`a`) and past the other 1, and `a + dx`, not `b`, is the number
        // that makes. `0.0 * dx` stays so that a `dx` that is no number does.
        (a[0] + 0.0 * dx, a[0] + dx)
    } else {
        let at = |y: f64| a[0] + ((y - a[1]) / dy).clamp(0.0, 1.0) * dx;
        (at(lo), at(hi))
    };
    [u.min(v), u.max(v)]
}

/// A path's fill, filed by tile.
pub(crate) struct Fill {
    edges: Vec<Edge>,
    /// Each component's head op.
    ops: Vec<PathOp>,
    tiles: Tiles,
    rule: FillRule,
    inverted: bool,
    /// Half the sides of an output pixel, in canvas pixels.
    half: [f64; 2],
    /// Output pixels a canvas pixel on each axis.
    per: [f64; 2],
}

/// A fill op as the kernels read it (`flats.wgsl`'s `fold`).
pub(crate) fn op_code(op: PathOp) -> u32 {
    match op {
        PathOp::Combine => 0,
        PathOp::Join => 1,
        PathOp::Subtract => 2,
        PathOp::Intersect => 3,
        PathOp::Exclude => 4,
    }
}

fn point_words(p: [f64; 2]) -> [u32; 2] {
    p.map(|v| (v as f32).to_bits())
}

impl Fill {
    /// `flats` under `rule`, for the output pixels `rect` at `per_canvas`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        flats: &[Flat],
        rule: FillRule,
        inverted: bool,
        view: (Rect, [f64; 2]),
        threads: &Threads,
        cancel: Cancel,
        field: &str,
        scratch: &mut Scratch,
    ) -> Result<Fill, PixlError> {
        let grid = Grid::of(flats, None, view);
        // No segment further off enters a pixel's square.
        let reach = grid.pixel / 2.0;
        let points = flats.iter().map(|f| f.pts.len()).sum();
        let mut edges = std::mem::take(&mut scratch.edges);
        let mut ops = std::mem::take(&mut scratch.ops);
        let mut groups = std::mem::take(&mut scratch.groups);
        edges.clear();
        edges.reserve(points);
        ops.clear();
        groups.clear();
        let mut largest = 0.0;
        for comp in components(flats) {
            let first = edges.len();
            let op = flats[comp.start].op;
            let mut drawn = false;
            for f in &flats[comp] {
                let n = f.pts.len();
                if n >= 2 {
                    drawn = true;
                    if meets(f.bounds, reach, grid.area()) {
                        // Each point to the next, then the last to the first.
                        let sides = f.pts.windows(2).map(|w| [w[0], w[1]]);
                        let sides = sides.chain([[f.pts[n - 1], f.pts[0]]]);
                        edges.extend(sides.map(|pts| {
                            largest = greatest(largest, &pts);
                            Edge { pts, reach }
                        }));
                    }
                }
            }
            // A component with no segment is not folded at all; one out of
            // view still is, as an intersection empties what it misses.
            if drawn {
                ops.push(op);
                groups.push(Group {
                    edges: first..edges.len(),
                    counts: Counts::Fill {
                        rule,
                        intersect: op == PathOp::Intersect,
                    },
                });
            }
        }
        // A group is a word, a segment four.
        let tail = groups.len() + 4 * edges.len();
        let work = (threads, cancel);
        let tiles = Tiles::of(grid, &edges, &groups, (largest, tail), work, field, scratch)?;
        scratch.groups = groups;
        Ok(Fill {
            edges,
            ops,
            tiles,
            rule,
            inverted,
            half: view.1.map(|per| 0.5 / per),
            per: view.1,
        })
    }

    /// `fill_coverage` of the output pixel whose centre is the canvas point
    /// `p`.
    pub(crate) fn coverage(&self, p: [f64; 2]) -> f32 {
        let mut acc = 0.0f64;
        for e in self.tiles.at(p) {
            let mut winding = e.winding_over(&self.edges, p, self.half);
            for &s in e.edges {
                let [a, b] = self.edges[s as usize].pts;
                winding += winding_area(p, self.half, a, b);
            }
            acc = self.ops[e.group].fold(acc, winding_cover(winding, self.rule));
        }
        self.finish(acc)
    }

    /// The coverage a pixel's folded components make.
    fn finish(&self, acc: f64) -> f32 {
        let cov = if self.inverted { 1.0 - acc } else { acc };
        cov.clamp(0.0, 1.0) as f32
    }

    /// [`Fill::coverage`] of the output pixels of row `y` from `x.start`: how
    /// many of `x` this answers, and their one value where their tile has no
    /// segment and no step, else none and each one's at the start of `out`, at
    /// most [`RUN`] of them.
    pub(crate) fn run(&self, x: Range<i64>, y: i64, out: &mut [f32; RUN]) -> (usize, Option<f32>) {
        let centre = |x: i64| (x as f64 + 0.5) / self.per[0];
        let p = [centre(x.start), (y as f64 + 0.5) / self.per[1]];
        let (t, end) = self.tiles.along(x.clone(), p[1], self.per[0]);
        let len = (end - x.start) as usize;
        if self
            .tiles
            .list(t)
            .all(|e| e.edges.is_empty() && e.steps.is_empty())
        {
            return (len, Some(self.coverage(p)));
        }
        let n = len.min(RUN);
        let width = 2.0 * self.half[0];
        let mut lefts = [0.0f64; RUN];
        let lefts = &mut lefts[..n];
        for (i, left) in lefts.iter_mut().enumerate() {
            *left = centre(x.start + i as i64) - self.half[0];
        }
        let mut acc = [0.0f64; RUN];
        for e in self.tiles.list(t) {
            let mut winding = [e.winding_over(&self.edges, p, self.half); RUN];
            for &s in e.edges {
                let [a, b] = self.edges[s as usize].pts;
                let Some(c) = Crossing::of(p, self.half, a, b) else {
                    continue;
                };
                let [lo, hi] = c.x;
                // As x grows the pixels are wholly left of it, then cross it,
                // then are wholly past it.
                let from = lefts.partition_point(|&l| (lo - l) / width >= 1.0);
                let to = from + lefts[from..].partition_point(|&l| (hi - l) / width > 0.0);
                for v in &mut winding[..from] {
                    *v += c.whole;
                }
                for (v, &left) in winding[from..to].iter_mut().zip(&lefts[from..to]) {
                    *v += c.at(left, width);
                }
            }
            let op = self.ops[e.group];
            // A pixel wound as the one before it is covered as it is.
            let mut last = (winding[0], winding_cover(winding[0], self.rule));
            for (acc, &w) in acc[..n].iter_mut().zip(&winding) {
                if w != last.0 {
                    last = (w, winding_cover(w, self.rule));
                }
                *acc = op.fold(*acc, last.1);
            }
        }
        for (out, &acc) in out[..n].iter_mut().zip(&acc) {
            *out = self.finish(acc);
        }
        (n, None)
    }

    /// The upload: a group is its op, a segment its two points. The arrays
    /// go back to `scratch`.
    pub(crate) fn packed(self, field: &str, scratch: &mut Scratch) -> Result<Packed, PixlError> {
        let segments = self.edges.iter().map(|e| {
            let [[ax, ay], [bx, by]] = e.pts.map(point_words);
            [ax, ay, bx, by]
        });
        let groups = self.ops.iter().map(|&op| op_code(op));
        let packed = self.tiles.packed(groups, segments, field);
        (scratch.edges, scratch.ops) = (self.edges, self.ops);
        packed
    }
}

/// The widest `stroke` gets anywhere along a path, in canvas pixels.
pub(crate) fn widest(stroke: &VectorStroke) -> f64 {
    let points = stroke.width_profile.iter().flat_map(|p| &p.points);
    let most = points
        .map(|&(_, times)| f64::from(times))
        .reduce(f64::max)
        .unwrap_or(1.0);
    f64::from(stroke.width) * most
}

/// What a stroke's term reads of a segment besides its ends.
struct Along {
    /// The arc length along the run where it begins.
    arc: f64,
    /// It is the run's first, or last, segment.
    first: bool,
    last: bool,
    /// A run of one point.
    dot: bool,
    /// The segment a join at its start is made with.
    prev: Option<u32>,
    /// Its length.
    length: f64,
}

/// A stroke's runs, filed by tile.
pub(crate) struct Stroke<'a> {
    edges: Vec<Edge>,
    along: Vec<Along>,
    runs: Vec<StrokeRun<'a>>,
    tiles: Tiles,
    stroke: &'a VectorStroke,
    /// The side of an output pixel, in canvas pixels: across both axes where
    /// their scales differ, by their geometric mean.
    side: f64,
    /// Further than this from a segment's box, no band of a centred loop and no
    /// band, cap or join of an open run covers anything of a pixel: the widest
    /// width and a pixel.
    far: f64,
    /// Output pixels a canvas pixel on each axis.
    per: [f64; 2],
}

/// Whether `p` lies further than `far` from the box of the segment `a–b`.
fn clear_of([a, b]: [[f64; 2]; 2], p: [f64; 2], far: f64) -> bool {
    (0..2).any(|k| p[k] < a[k].min(b[k]) - far || p[k] > a[k].max(b[k]) + far)
}

/// How much of its width a loop's band reaches from the edge.
fn band_share(align: StrokeAlign) -> f64 {
    match align {
        StrokeAlign::Centre => 0.5,
        StrokeAlign::Inside | StrokeAlign::Outside => 1.0,
    }
}

/// The cover of a loop's band aligned to one side of its edge, for a pixel of
/// `side` whose centre lies `near` from the edge, `within` the loop or not.
/// `past` is the least over the segments of the distance less the width there,
/// so the width read at the edge is `near - past`.
fn aligned_cover(align: StrokeAlign, within: bool, [near, past]: [f64; 2], side: f64) -> f64 {
    if within == (align == StrokeAlign::Inside) {
        // The centre lies `near` into the band from its edge.
        ramp(-near, side) - ramp(-past, side)
    } else if ramp(near, side) > 0.0 {
        band_cover(near, near - past, side)
    } else {
        0.0
    }
}

impl<'a> Stroke<'a> {
    /// `stroke` along `flats`, for the output pixels `rect` at `per_canvas`.
    pub(crate) fn new(
        flats: &'a [Flat],
        stroke: &'a VectorStroke,
        view: (Rect, [f64; 2]),
        threads: &Threads,
        cancel: Cancel,
        field: &str,
        scratch: &mut Scratch,
    ) -> Result<Stroke<'a>, PixlError> {
        let widest = widest(stroke);
        let grid = Grid::of(flats, Some(stroke), view);
        // No cap or band covers a pixel further than the widest width and half
        // of the pixel.
        let past = grid.pixel / 2.0;
        let runs = stroke_runs(flats, stroke, |f| {
            meets(f.bounds, widest + past, grid.area())
        })?;
        // A band beside its loop reaches the whole width from it.
        let band = match stroke.align {
            StrokeAlign::Centre => widest / 2.0,
            StrokeAlign::Inside | StrokeAlign::Outside => widest,
        };
        let points = runs.iter().map(|r| r.pts.len()).sum();
        let mut edges = std::mem::take(&mut scratch.edges);
        let mut along = std::mem::take(&mut scratch.along);
        let mut groups = std::mem::take(&mut scratch.groups);
        edges.clear();
        edges.reserve(points);
        along.clear();
        along.reserve(points);
        groups.clear();
        let mut largest = 0.0;
        for run in &runs {
            let first_edge = edges.len();
            let n = run.pts.len();
            let mut arc = 0.0;
            let counts = if run.closed {
                for i in 0..n {
                    let next = if i + 1 == n { 0 } else { i + 1 };
                    let pts = [run.pts[i], run.pts[next]];
                    largest = greatest(largest, &pts);
                    edges.push(Edge {
                        pts,
                        reach: band + past,
                    });
                    let length = dist(pts[0], pts[1]);
                    along.push(Along {
                        arc,
                        first: false,
                        last: false,
                        dot: false,
                        prev: None,
                        length,
                    });
                    arc += length;
                }
                Counts::Loop
            } else if n == 1 {
                if run.caps != [LineCap::Butt; 2] {
                    largest = greatest(largest, &run.pts);
                    edges.push(Edge {
                        pts: [run.pts[0]; 2],
                        reach: widest / 2.0 + past,
                    });
                    along.push(Along {
                        arc,
                        first: true,
                        last: true,
                        dot: true,
                        prev: None,
                        length: 0.0,
                    });
                }
                Counts::Open
            } else {
                let mut prev = None;
                for (i, w) in run.pts.windows(2).enumerate() {
                    let length = dist(w[0], w[1]);
                    let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
                    // A segment of no length draws nothing.
                    if d[0] * d[0] + d[1] * d[1] > 0.0 {
                        let (first, last) = (i == 0, i == n - 2);
                        let square = (first && run.caps[0] == LineCap::Square)
                            || (last && run.caps[1] == LineCap::Square);
                        // A square cap's corner is two half widths out.
                        let half = if square { widest } else { widest / 2.0 };
                        let place = edges.len() as u32;
                        largest = greatest(largest, &[w[0], w[1]]);
                        edges.push(Edge {
                            pts: [w[0], w[1]],
                            reach: half + past,
                        });
                        along.push(Along {
                            arc,
                            first,
                            last,
                            dot: false,
                            prev,
                            length,
                        });
                        prev = Some(place);
                    }
                    arc += length;
                }
                Counts::Open
            };
            groups.push(Group {
                edges: first_edge..edges.len(),
                counts,
            });
        }
        // A run is five words, a segment nine.
        let tail = 5 * runs.len() + 9 * edges.len();
        let work = (threads, cancel);
        let tiles = Tiles::of(grid, &edges, &groups, (largest, tail), work, field, scratch)?;
        scratch.groups = groups;
        let side = (view.1[0] * view.1[1]).sqrt().recip();
        Ok(Stroke {
            edges,
            along,
            runs,
            tiles,
            stroke,
            side,
            far: widest + side,
            per: view.1,
        })
    }

    /// The union of the runs' bands over the output pixel whose centre is the
    /// canvas point `p`, before the stroke's opacity: the most any of them
    /// covers. Joins render round; with a `width_profile` each segment reaches
    /// as far as its own width.
    #[cfg(test)]
    pub(crate) fn coverage(&self, p: [f64; 2]) -> f32 {
        self.cover(self.tiles.tile(p), p)
    }

    /// [`Stroke::coverage`] times `opacity` of the output pixels of row `y`
    /// from `x.start`, as [`Fill::run`] gives a fill's: a tile that lists
    /// nothing is all 0.
    pub(crate) fn run(
        &self,
        x: Range<i64>,
        y: i64,
        opacity: f32,
        out: &mut [f32; RUN],
    ) -> (usize, Option<f32>) {
        let py = (y as f64 + 0.5) / self.per[1];
        let (t, end) = self.tiles.along(x.clone(), py, self.per[0]);
        let len = (end - x.start) as usize;
        if self.tiles.list(t).next().is_none() {
            return (len, Some(0.0));
        }
        let n = len.min(RUN);
        for (i, v) in out[..n].iter_mut().enumerate() {
            let px = ((x.start + i as i64) as f64 + 0.5) / self.per[0];
            *v = self.cover(t, [px, py]) * opacity;
        }
        (n, None)
    }

    /// The coverage at `p` from the lists of tile `t`.
    fn cover(&self, t: usize, p: [f64; 2]) -> f32 {
        let mut cov = 0.0f64;
        for e in self.tiles.list(t) {
            let run = &self.runs[e.group];
            cov = cov.max(if run.closed {
                self.loop_cover(p, run, &e)
            } else {
                self.open_cover(p, run, e.edges)
            });
        }
        snapped(cov) as f32
    }

    /// The cover of a loop's band. A centred one is the most of its segments'
    /// boxes, each as wide as it is there; one beside its edge is read from the
    /// edge ([`aligned_cover`]), so a profile's band is whole where two
    /// segments are as near.
    fn loop_cover(&self, p: [f64; 2], run: &StrokeRun, e: &Entry) -> f64 {
        let share = band_share(self.stroke.align);
        let mut least = [f64::INFINITY; 2];
        let mut centred = 0.0f64;
        let mut winding = e.winding_at(&self.edges, p[1]);
        for &s in e.edges {
            let [a, b] = self.edges[s as usize].pts;
            // A band beside its edge is read from the nearest segment however
            // far it is; a centred one covers nothing there.
            if self.stroke.align == StrokeAlign::Centre && clear_of([a, b], p, self.far) {
                continue;
            }
            let (d, t) = seg_dist(p, a, b);
            let along = &self.along[s as usize];
            let w = run.width_at(self.stroke, along.arc + t * along.length);
            least = [least[0].min(d), least[1].min(d - w * share)];
            centred = centred.max(band_cover(d - w / 2.0, w, self.side));
            winding += i32::from(crosses(p, a, b));
        }
        match self.stroke.align {
            StrokeAlign::Centre => centred,
            StrokeAlign::Inside | StrokeAlign::Outside => {
                let within = inside(FillRule::EvenOdd, winding);
                aligned_cover(self.stroke.align, within, least, self.side)
            }
        }
    }

    /// The cover of an open run's band under its caps: the most, over the
    /// candidates the caps admit, of the band's box at the distance to it.
    /// A `Butt` end is a straight edge through the endpoint, smoothed across
    /// the pixel.
    fn open_cover(&self, p: [f64; 2], run: &StrokeRun, listed: &[u32]) -> f64 {
        // How far along the segment `s` `p` lies, and its length squared.
        let project = |s: u32| {
            let [a, b] = self.edges[s as usize].pts;
            let d = [b[0] - a[0], b[1] - a[1]];
            let dd = d[0] * d[0] + d[1] * d[1];
            (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / dd, dd)
        };
        let mut m = 0.0f64;
        for &s in listed {
            let [a, b] = self.edges[s as usize].pts;
            if clear_of([a, b], p, self.far) {
                continue;
            }
            let along = &self.along[s as usize];
            if along.dot {
                let w = run.width_at(self.stroke, 0.0);
                m = m.max(band_cover(dist(p, a) - w / 2.0, w, self.side));
                continue;
            }
            let d = [b[0] - a[0], b[1] - a[1]];
            let (t, dd) = project(s);
            let l = dd.sqrt();
            let across = ((p[0] - a[0]) * d[1] - (p[1] - a[1]) * d[0]).abs() / l;
            let w = run.width_at(self.stroke, along.arc + t.clamp(0.0, 1.0) * l);
            let hw = w / 2.0;
            let at = |from: f64| band_cover(from - hw, w, self.side);
            // The band of this segment between its ends, and how far past
            // each end `p` lies where the path ends there.
            let ends = [
                (along.first, run.caps[0], -t * l, a),
                (along.last, run.caps[1], (t - 1.0) * l, b),
            ];
            let body = ends
                .iter()
                .filter(|(here, cap, ..)| *here && *cap == LineCap::Butt)
                .fold(at(across), |c, (_, _, past, _)| {
                    c.min(ramp(*past, self.side))
                });
            for (here, cap, past, end) in ends {
                if here && past > 0.0 {
                    m = m.max(match cap {
                        LineCap::Butt => body,
                        LineCap::Round => at(dist(p, end)),
                        LineCap::Square => at(across.hypot((past - hw).max(0.0))),
                    });
                }
            }
            if (0.0..=1.0).contains(&t) {
                m = m.max(body);
            } else if t < 0.0 && along.prev.is_some_and(|q| project(q).0 >= 1.0) {
                // A join covers the wedge between its two segments only: past
                // that it would show beyond a butt end close by.
                m = m.max(at(dist(p, a)));
            }
        }
        m
    }

    /// The upload: a group is its run (closed, the two caps, where it begins
    /// along its subpath and that subpath's length), a segment its two
    /// points, its arc, its flags (1 first, 2 last, 4 dot, 8 joined), the
    /// segment it joins and the way from one point to the other. The arrays
    /// go back to `scratch`.
    pub(crate) fn packed(self, field: &str, scratch: &mut Scratch) -> Result<Packed, PixlError> {
        let cap = |c| match c {
            LineCap::Butt => 0.0f32,
            LineCap::Round => 1.0,
            LineCap::Square => 2.0,
        };
        let runs = self.runs.iter().flat_map(|r| {
            [
                f32::from(u8::from(r.closed)),
                cap(r.caps[0]),
                cap(r.caps[1]),
                r.from as f32,
                r.total as f32,
            ]
            .map(f32::to_bits)
        });
        let segments = self.edges.iter().zip(&self.along).map(|(e, a)| {
            let flags = u32::from(a.first)
                | u32::from(a.last) << 1
                | u32::from(a.dot) << 2
                | u32::from(a.prev.is_some()) << 3;
            let [from, to] = e.pts;
            let [[ax, ay], [bx, by]] = e.pts.map(point_words);
            let [dx, dy] = point_words([to[0] - from[0], to[1] - from[1]]);
            let arc = (a.arc as f32).to_bits();
            [ax, ay, bx, by, arc, flags, a.prev.unwrap_or(0), dx, dy]
        });
        let packed = self.tiles.packed(runs, segments, field);
        (scratch.edges, scratch.along) = (self.edges, self.along);
        packed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{
        Knot, LineJoin, Subpath, VectorPaint, VectorPath, fill_coverage, flatten,
    };
    use crate::vector_ops::WidthProfile;

    /// The stroke walk over every segment of every run: what the tiled one
    /// must give, bit for bit.
    fn plain_stroke(p: [f64; 2], runs: &[StrokeRun], s: &VectorStroke, side: f64) -> f32 {
        let mut cov = 0.0f64;
        for run in runs {
            cov = cov.max(if run.closed {
                let n = run.pts.len();
                let mut least = [f64::INFINITY; 2];
                let (mut arc, mut odd, mut centred) = (0.0f64, false, 0.0f64);
                for i in 0..n {
                    let (a, b) = (run.pts[i], run.pts[(i + 1) % n]);
                    let l = dist(a, b);
                    let (d, t) = seg_dist(p, a, b);
                    let w = run.width_at(s, arc + t * l);
                    least = [least[0].min(d), least[1].min(d - w * band_share(s.align))];
                    centred = centred.max(band_cover(d - w / 2.0, w, side));
                    arc += l;
                    odd ^= crosses(p, a, b);
                }
                match s.align {
                    StrokeAlign::Centre => centred,
                    StrokeAlign::Inside | StrokeAlign::Outside => {
                        aligned_cover(s.align, odd, least, side)
                    }
                }
            } else {
                plain_open(p, run, s, side)
            });
        }
        snapped(cov) as f32
    }

    fn plain_open(p: [f64; 2], run: &StrokeRun, s: &VectorStroke, side: f64) -> f64 {
        let pts = &run.pts;
        let wide = |arc: f64| run.width_at(s, arc);
        if pts.len() == 1 {
            return if run.caps == [LineCap::Butt; 2] {
                0.0
            } else {
                band_cover(dist(p, pts[0]) - wide(0.0) / 2.0, wide(0.0), side)
            };
        }
        let (mut m, mut arc, mut before) = (0.0f64, 0.0f64, 0.0f64);
        let last = pts.len() - 2;
        for i in 0..pts.len() - 1 {
            let (a, b) = (pts[i], pts[i + 1]);
            let cum = arc;
            arc += dist(a, b);
            let d = [b[0] - a[0], b[1] - a[1]];
            let dd = d[0] * d[0] + d[1] * d[1];
            if dd <= 0.0 {
                continue;
            }
            let l = dd.sqrt();
            let t = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / dd;
            let across = ((p[0] - a[0]) * d[1] - (p[1] - a[1]) * d[0]).abs() / l;
            let w = wide(cum + t.clamp(0.0, 1.0) * l);
            let hw = w / 2.0;
            let at = |from: f64| band_cover(from - hw, w, side);
            let ends = [
                (i == 0, run.caps[0], -t * l, a),
                (i == last, run.caps[1], (t - 1.0) * l, b),
            ];
            let body = ends
                .iter()
                .filter(|(here, cap, ..)| *here && *cap == LineCap::Butt)
                .fold(at(across), |c, (_, _, past, _)| c.min(ramp(*past, side)));
            for (here, cap, past, end) in ends {
                if here && past > 0.0 {
                    m = m.max(match cap {
                        LineCap::Butt => body,
                        LineCap::Round => at(dist(p, end)),
                        LineCap::Square => at(across.hypot((past - hw).max(0.0))),
                    });
                }
            }
            if (0.0..=1.0).contains(&t) {
                m = m.max(body);
            } else if t < 0.0 && i > 0 && before >= 1.0 {
                m = m.max(at(dist(p, a)));
            }
            before = t;
        }
        m
    }

    /// A subpath of straight sides.
    fn poly(closed: bool, op: PathOp, pts: &[[f32; 2]]) -> Subpath {
        let knot = |&p: &[f32; 2]| Knot {
            anchor: p,
            in_ctrl: p,
            out_ctrl: p,
        };
        Subpath {
            closed,
            knots: pts.iter().map(knot).collect(),
            op,
        }
    }

    fn square(op: PathOp, [x, y]: [f32; 2], side: f32) -> Subpath {
        let pts = [[x, y], [x + side, y], [x + side, y + side], [x, y + side]];
        poly(true, op, &pts)
    }

    /// Paths made to be nasty for tiles.
    fn nasty() -> Vec<(&'static str, Vec<Subpath>)> {
        use PathOp::{Combine, Exclude, Intersect, Join, Subtract};
        let star = [
            [48.0, 4.0],
            [72.0, 76.0],
            [6.0, 30.0],
            [90.0, 30.0],
            [24.0, 76.0],
        ];
        vec![
            (
                "sides on tile edges and pixel centres",
                vec![
                    square(Combine, [16.0, 32.0], 32.0),
                    square(Combine, [15.5, 0.5], 16.0),
                ],
            ),
            (
                "long sides across many tiles",
                vec![poly(
                    true,
                    Combine,
                    &[[1.0, 2.0], [95.0, 47.3], [3.0, 78.0]],
                )],
            ),
            ("self crossing", vec![poly(true, Combine, &star)]),
            (
                "every op, a hole and a far intersection",
                vec![
                    square(Combine, [4.0, 4.0], 60.0),
                    poly(
                        true,
                        Join,
                        &[[20.0, 20.0], [20.0, 40.0], [40.0, 40.0], [40.0, 20.0]],
                    ),
                    square(Subtract, [50.0, 10.0], 30.0),
                    square(Exclude, [30.0, 50.0], 40.0),
                    square(Intersect, [2.0, 2.0], 70.0),
                ],
            ),
            (
                "an intersection away from all of it",
                vec![
                    square(Combine, [2.0, 2.0], 20.0),
                    square(Intersect, [70.0, 60.0], 10.0),
                ],
            ),
            (
                "off the canvas",
                vec![poly(
                    true,
                    Combine,
                    &[[-9000.0, -50.0], [100_000.0, 31.0], [40.0, 9000.0]],
                )],
            ),
            (
                "open, doubled knots and a lone point",
                vec![
                    poly(
                        false,
                        Combine,
                        &[
                            [8.0, 8.0],
                            [40.0, 12.0],
                            [40.0, 12.0],
                            [12.0, 40.0],
                            [70.0, 70.0],
                        ],
                    ),
                    poly(true, Combine, &[[80.0, 20.0]]),
                    poly(false, Combine, &[[33.0, 64.0], [33.5, 64.0]]),
                ],
            ),
        ]
    }

    /// Outputs: the whole picture, a region off the tile grid, a proxy, a
    /// corner that most shapes miss, a region off the canvas, two more scales
    /// of the octave of 1, and two whose pixel centres fall exactly on tile
    /// edges (`(i + ½) / (33/64)` is 32 at `i = 16`, −32 at `i = −17`), one
    /// from a negative origin.
    const VIEWS: [([i64; 2], [u32; 2], [f64; 2]); 9] = [
        ([0, 0], [96, 80], [1.0, 1.0]),
        ([17, 5], [41, 33], [1.0, 1.0]),
        ([0, 0], [48, 60], [0.5, 0.75]),
        ([64, 48], [20, 20], [1.0, 1.0]),
        ([200, -40], [24, 24], [1.0, 1.0]),
        ([0, 0], [72, 60], [0.75, 0.75]),
        ([-9, 3], [90, 70], [1.375, 1.375]),
        ([0, 0], [56, 48], [0.515625, 0.515625]),
        ([-40, -40], [64, 64], [0.515625, 0.515625]),
    ];

    fn centres(
        ([x, y], [w, h], per): ([i64; 2], [u32; 2], [f64; 2]),
    ) -> impl Iterator<Item = [f64; 2]> {
        (y..y + i64::from(h)).flat_map(move |j| {
            (x..x + i64::from(w))
                .map(move |i| [(i as f64 + 0.5) / per[0], (j as f64 + 0.5) / per[1]])
        })
    }

    fn flats(subpaths: Vec<Subpath>) -> Vec<Flat> {
        flatten(&VectorPath {
            subpaths,
            fill_rule: FillRule::NonZero,
            inverted: false,
        })
    }

    fn check_fill(name: &str, flats: &[Flat], view: ([i64; 2], [u32; 2], [f64; 2])) {
        let ([x, y], [w, h], per) = view;
        for (rule, inverted) in [(FillRule::NonZero, false), (FillRule::EvenOdd, true)] {
            let rect = Rect::new(x, y, w, h);
            let tiled = Fill::new(
                flats,
                rule,
                inverted,
                (rect, per),
                &Threads::Scoped(1),
                Cancel::NONE,
                "fill",
                &mut Scratch::default(),
            )
            .expect("lists");
            let half = per.map(|per| 0.5 / per);
            let three = Threads::Scoped(3);
            let runs = plane(rect, &three, |x, y, out| tiled.run(x, y, out));
            for (p, by_runs) in centres(view).zip(runs) {
                let plain = fill_coverage(p, half, flats, rule, inverted).to_bits();
                assert_eq!(
                    [tiled.coverage(p).to_bits(), by_runs.to_bits()],
                    [plain; 2],
                    "{name} {rule:?} {view:?} at {p:?}"
                );
            }
        }
    }

    /// Numbers in `0..1`, the same every run.
    fn dice(mut state: u64) -> impl FnMut() -> f64 {
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// `winding_area` as it was before its row's part was taken out of it.
    fn old_area(p: [f64; 2], half: [f64; 2], a: [f64; 2], b: [f64; 2]) -> i64 {
        let [from, to] = [a[1], b[1]].map(|y| row_share(p, half, y));
        if from == to {
            return 0;
        }
        let across = |share: f64| {
            let y = p[1] - half[1] + share * 2.0 * half[1];
            let t = ((y - a[1]) / (b[1] - a[1])).clamp(0.0, 1.0);
            (a[0] + t * (b[0] - a[0]) - (p[0] - half[0])) / (2.0 * half[0])
        };
        let (u, v) = (across(from), across(to));
        let (lo, hi) = (u.min(v), u.max(v));
        if hi <= 0.0 {
            0
        } else if lo >= 1.0 {
            winding_units(to) - winding_units(from)
        } else {
            let (c, d) = (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0));
            let left = if hi > lo {
                ((d - c) * (c + d) / 2.0 + (hi - lo.max(1.0)).max(0.0)) / (hi - lo)
            } else {
                c
            };
            winding_units((to - from) * left)
        }
    }

    #[test]
    fn a_segments_area_is_what_it_was() {
        let mut next = dice(0x9e37_79b9_7f4a_7c15);
        for i in 0..200_000 {
            let mut point = || [next() * 8.0 - 4.0, next() * 8.0 - 4.0];
            let (p, a, mut b) = (point(), point(), point());
            // Upright and level sides too.
            if i % 7 == 0 {
                b[0] = a[0];
            } else if i % 11 == 0 {
                b[1] = a[1];
            }
            let half = [0.5, 0.375];
            assert_eq!(
                winding_area(p, half, a, b),
                old_area(p, half, a, b),
                "{p:?} {a:?} {b:?}"
            );
        }
    }

    #[test]
    fn random_paths_by_runs_are_the_plain_walk() {
        let mut next = dice(0x2545_f491_4f6c_dd1d);
        for i in 0..40 {
            let ops = [
                PathOp::Combine,
                PathOp::Join,
                PathOp::Subtract,
                PathOp::Exclude,
            ];
            let subpaths: Vec<Subpath> = (0..1 + i % 4)
                .map(|k| {
                    let pts: Vec<[f32; 2]> = (0..3 + (i + k) % 9)
                        .map(|_| [next() as f32 * 130.0 - 20.0, next() as f32 * 110.0 - 20.0])
                        .collect();
                    poly((i + k) % 3 != 0, ops[(i * 3 + k) % 4], &pts)
                })
                .collect();
            let flats = flats(subpaths);
            let per = 0.3 + next() * 2.0;
            let view = ([-7, 2], [101, 67], [per, per * 1.25]);
            check_fill("random", &flats, view);
        }
    }

    #[test]
    fn a_subpath_out_of_view_is_not_filed() {
        let flats = flats(vec![
            square(PathOp::Combine, [4.0, 4.0], 8.0),
            square(PathOp::Combine, [4000.0, 4.0], 8.0),
            square(PathOp::Combine, [4.0, 4000.0], 8.0),
        ]);
        // The near square's chords alone; all three components are folded.
        let sides = flats[0].pts.len();
        let tiled = Fill::new(
            &flats,
            FillRule::NonZero,
            false,
            (Rect::new(0, 0, 64, 64), [1.0, 1.0]),
            &Threads::Scoped(1),
            Cancel::NONE,
            "fill",
            &mut Scratch::default(),
        )
        .expect("lists");
        assert_eq!((tiled.edges.len(), tiled.ops.len()), (sides, 3));
    }

    /// Enough segments that rows are filed on several threads.
    #[test]
    fn the_lists_are_the_same_at_any_thread_count() {
        let squares: Vec<Subpath> = (0..1200)
            .map(|i| {
                let at = [(i % 40) as f32 * 2.5 - 2.0, (i / 40) as f32 * 2.75 - 2.0];
                let op = if i % 97 == 5 {
                    PathOp::Exclude
                } else {
                    PathOp::Join
                };
                square(op, at, 2.0)
            })
            .collect();
        let flats = flats(squares);
        let view = (Rect::new(0, 0, 96, 80), [1.0, 1.0]);
        let lists = |threads: u32| {
            let rule = FillRule::EvenOdd;
            let threads = Threads::Scoped(threads);
            let scratch = &mut Scratch::default();
            Fill::new(
                &flats,
                rule,
                false,
                view,
                &threads,
                Cancel::NONE,
                "fill",
                scratch,
            )
            .expect("lists")
        };
        let one = lists(1);
        assert!(one.edges.len() >= PARALLEL_EDGES);
        for p in centres(([0, 0], [96, 80], [1.0, 1.0])).step_by(13) {
            assert_eq!(
                one.coverage(p).to_bits(),
                fill_coverage(p, [0.5; 2], &flats, FillRule::EvenOdd, false).to_bits(),
                "at {p:?}"
            );
        }
        for threads in [2, 7, 28] {
            assert_eq!(lists(threads).tiles.words, one.tiles.words, "{threads}");
        }
    }

    /// The words of `flats` filled, then stroked in dashes, filed in `scratch`.
    fn filed(flats: &[Flat], scratch: &mut Scratch) -> [([u32; TILE_WORDS], Vec<u32>); 2] {
        let view = (Rect::new(0, 0, 96, 80), [1.0, 1.0]);
        let one = Threads::Scoped(1);
        let s = VectorStroke {
            width: 5.0,
            paint: VectorPaint::Solid([1.0; 3]),
            opacity: 1.0,
            align: StrokeAlign::Centre,
            cap: LineCap::Square,
            join: LineJoin::Round,
            miter_limit: 4.0,
            dashes: vec![6.0, 2.0],
            dash_offset: 0.0,
            width_profile: None,
        };
        let rule = FillRule::NonZero;
        let fill = Fill::new(
            flats,
            rule,
            false,
            view,
            &one,
            Cancel::NONE,
            "fill",
            scratch,
        )
        .expect("lists")
        .packed("fill", scratch)
        .expect("words");
        let stroke = Stroke::new(flats, &s, view, &one, Cancel::NONE, "stroke", scratch)
            .expect("lists")
            .packed("stroke", scratch)
            .expect("words");
        [(fill.tiles, fill.words), (stroke.tiles, stroke.words)]
    }

    /// One worker files many paths in the same arrays.
    #[test]
    fn a_batch_gives_each_path_the_words_it_had_alone() {
        let mut kept = Scratch::default();
        for (name, subpaths) in nasty() {
            // Dashes along 100 000 px of path are too many to file here.
            if name == "off the canvas" {
                continue;
            }
            let flats = flats(subpaths);
            let alone = filed(&flats, &mut Scratch::default());
            assert!(filed(&flats, &mut kept) == alone, "{name}");
        }
    }

    /// `tiles` filed again each [`Way`]: the same words.
    fn check_ways(name: &str, mut tiles: Tiles, edges: &[Edge], groups: &[Group]) {
        let [walked, bucketed] = [Way::Walked, Way::Bucketed].map(|way| {
            let fits = tiles.file(
                edges,
                groups,
                (margin(100.0), u64::MAX, 0),
                way,
                (&Threads::Scoped(1), Cancel::NONE),
                "path",
                &mut Scratch::default(),
            );
            assert!(fits.expect("lists"));
            std::mem::take(&mut tiles.words)
        });
        assert_eq!(walked, bucketed, "{name}");
    }

    #[test]
    fn a_row_walked_by_column_is_the_row_filed_in_buckets() {
        let mut next = dice(0x6a09_e667_f3bc_c909);
        let random = (0..60).map(|i| {
            let ops = [
                PathOp::Combine,
                PathOp::Join,
                PathOp::Subtract,
                PathOp::Intersect,
                PathOp::Exclude,
            ];
            let subpaths = (0..1 + i % 4)
                .map(|k| {
                    let pts: Vec<[f32; 2]> = (0..2 + (i + k) % 11)
                        .map(|_| [next() as f32 * 130.0 - 20.0, next() as f32 * 110.0 - 20.0])
                        .collect();
                    poly((i + k) % 3 != 0, ops[(i * 3 + k) % 5], &pts)
                })
                .collect();
            ("random", subpaths)
        });
        let s = VectorStroke {
            width: 5.0,
            paint: VectorPaint::Solid([1.0; 3]),
            opacity: 1.0,
            align: StrokeAlign::Centre,
            cap: LineCap::Square,
            join: LineJoin::Round,
            miter_limit: 4.0,
            dashes: Vec::new(),
            dash_offset: 0.0,
            width_profile: None,
        };
        for (name, subpaths) in nasty().into_iter().chain(random) {
            let flats = flats(subpaths);
            for ([x, y], [w, h], per) in VIEWS {
                let view = (Rect::new(x, y, w, h), per);
                let one = Threads::Scoped(1);
                let scratch = &mut Scratch::default();
                let rule = FillRule::NonZero;
                let fill = Fill::new(
                    &flats,
                    rule,
                    false,
                    view,
                    &one,
                    Cancel::NONE,
                    "fill",
                    scratch,
                )
                .expect("lists");
                check_ways(name, fill.tiles, &fill.edges, &scratch.groups);
                let stroke = Stroke::new(&flats, &s, view, &one, Cancel::NONE, "stroke", scratch)
                    .expect("lists");
                check_ways(name, stroke.tiles, &stroke.edges, &scratch.groups);
            }
        }
    }

    #[test]
    fn an_extent_within_a_band_is_the_divided_one() {
        let mut next = dice(0xbb67_ae85_84ca_a73b);
        for _ in 0..100_000 {
            let mut point = || [next() * 900.0 - 100.0, next() * 8.0 - 4.0];
            let [a, b] = [point(), point()];
            let [lo, hi] = [a[1].min(b[1]), a[1].max(b[1])];
            // Bands the segment lies within, on its ends and past them.
            for past in [0.0, 0.25, 7.0] {
                let [lo, hi] = [lo - past, hi + past];
                let at = |y: f64| {
                    let t = ((y - a[1]) / (b[1] - a[1])).clamp(0.0, 1.0);
                    a[0] + t * (b[0] - a[0])
                };
                let (u, v) = (at(lo), at(hi));
                assert_eq!(
                    x_within([a, b], lo, hi).map(f64::to_bits),
                    [u.min(v), u.max(v)].map(f64::to_bits),
                    "{a:?} {b:?} {past}"
                );
            }
        }
    }

    #[test]
    fn a_tiled_fill_is_the_plain_walk() {
        for (name, subpaths) in nasty() {
            let flats = flats(subpaths);
            for view in VIEWS {
                check_fill(name, &flats, view);
            }
        }
    }

    #[test]
    fn a_path_too_dense_for_small_tiles_takes_larger_ones() {
        // A stroke so wide that every segment reaches every tile.
        let zigzag: Vec<[f32; 2]> = (0..1200)
            .map(|i| [(i % 61) as f32 * 4.0, if i % 2 == 0 { 0.0 } else { 250.0 }])
            .collect();
        let flats = flats(vec![poly(false, PathOp::Combine, &zigzag)]);
        let s = VectorStroke {
            width: 900.0,
            paint: VectorPaint::Solid([1.0; 3]),
            opacity: 1.0,
            align: StrokeAlign::Centre,
            cap: LineCap::Round,
            join: LineJoin::Round,
            miter_limit: 4.0,
            dashes: Vec::new(),
            dash_offset: 0.0,
            width_profile: None,
        };
        let runs = stroke_runs(&flats, &s, |_| true).expect("runs");
        let view = (Rect::new(0, 0, 256, 256), [1.0, 1.0]);
        let one = Threads::Scoped(1);
        let scratch = &mut Scratch::default();
        let tiled =
            Stroke::new(&flats, &s, view, &one, Cancel::NONE, "stroke", scratch).expect("lists");
        assert!(tiled.tiles.grid.side > f64::from(TILE));
        for p in centres(([0, 0], [256, 256], [1.0, 1.0])) {
            assert_eq!(
                tiled.coverage(p).to_bits(),
                plain_stroke(p, &runs, &s, 1.0).to_bits(),
                "at {p:?}"
            );
        }
    }

    #[test]
    fn a_tiled_stroke_is_the_plain_walk() {
        use LineCap::{Butt, Round, Square};
        use StrokeAlign::{Centre, Inside, Outside};
        let profile = Some(WidthProfile {
            points: vec![(0.0, 0.2), (0.5, 2.5), (1.0, 1.0)],
        });
        // Width, side, cap, dashes, profile.
        let looks = [
            (0.3, Centre, Butt, vec![], None),
            (0.5, Inside, Round, vec![], None),
            (0.5, Outside, Square, vec![], None),
            (1.0, Centre, Butt, vec![], None),
            (14.0, Centre, Round, vec![], None),
            (7.0, Inside, Square, vec![], None),
            (7.0, Outside, Butt, vec![], None),
            (5.0, Centre, Square, vec![3.0, 2.0], None),
            (6.0, Centre, Butt, vec![], profile.clone()),
            (4.0, Outside, Round, vec![], profile),
        ];
        for (name, subpaths) in nasty() {
            let flats = flats(subpaths);
            for (width, align, cap, dashes, width_profile) in &looks {
                let s = VectorStroke {
                    width: *width,
                    paint: VectorPaint::Solid([1.0; 3]),
                    opacity: 1.0,
                    align: *align,
                    cap: *cap,
                    join: LineJoin::Round,
                    miter_limit: 4.0,
                    dashes: dashes.clone(),
                    dash_offset: 0.0,
                    width_profile: width_profile.clone(),
                };
                // Dashes along 100 000 px of path are too many to walk here.
                if !s.dashes.is_empty() && name == "off the canvas" {
                    continue;
                }
                let runs = stroke_runs(&flats, &s, |_| true).expect("runs");
                for view in VIEWS {
                    let ([x, y], [w, h], per) = view;
                    let rect = Rect::new(x, y, w, h);
                    let one = Threads::Scoped(1);
                    let scratch = &mut Scratch::default();
                    let tiled = Stroke::new(
                        &flats,
                        &s,
                        (rect, per),
                        &one,
                        Cancel::NONE,
                        "stroke",
                        scratch,
                    )
                    .expect("lists");
                    let side = (per[0] * per[1]).sqrt().recip();
                    let three = Threads::Scoped(3);
                    let by_runs = plane(rect, &three, |x, y, out| tiled.run(x, y, 0.7, out));
                    for (p, by_runs) in centres(view).zip(by_runs) {
                        let plain = plain_stroke(p, &runs, &s, side);
                        assert_eq!(
                            [tiled.coverage(p).to_bits(), by_runs.to_bits()],
                            [plain.to_bits(), (plain * 0.7).to_bits()],
                            "{name} {width} {align:?} {cap:?} {view:?} at {p:?}"
                        );
                    }
                }
            }
        }
    }

    enum Drawn<'a> {
        Fill(FillRule),
        Stroke(&'a VectorStroke),
    }

    /// The coverage of `subpaths`, filled or stroked, at every pixel of a
    /// `w × h` picture at scale 1, row by row.
    fn drawn(subpaths: Vec<Subpath>, how: Drawn, [w, h]: [u32; 2]) -> Vec<f64> {
        let flats = flats(subpaths);
        let view = (Rect::new(0, 0, w, h), [1.0, 1.0]);
        let one = Threads::Scoped(1);
        let scratch = &mut Scratch::default();
        let at = centres(([0, 0], [w, h], [1.0, 1.0]));
        match how {
            Drawn::Fill(rule) => {
                let fill = Fill::new(
                    &flats,
                    rule,
                    false,
                    view,
                    &one,
                    Cancel::NONE,
                    "fill",
                    scratch,
                )
                .expect("lists");
                at.map(|p| f64::from(fill.coverage(p))).collect()
            }
            Drawn::Stroke(s) => {
                let stroke = Stroke::new(&flats, s, view, &one, Cancel::NONE, "stroke", scratch)
                    .expect("lists");
                at.map(|p| f64::from(stroke.coverage(p))).collect()
            }
        }
    }

    /// A stem half a pixel wide covers half a pixel of each row wherever it
    /// lies: filled, stroked down its middle, and as a band beside a loop's
    /// edge.
    #[test]
    fn a_half_pixel_stem_covers_half_wherever_it_lies() {
        let line = |x: f32| poly(false, PathOp::Combine, &[[x, -4.0], [x, 20.0]]);
        let bar = |x: f32, w: f32| {
            let pts = [[x, -4.0], [x + w, -4.0], [x + w, 20.0], [x, 20.0]];
            poly(true, PathOp::Combine, &pts)
        };
        let look = |align| VectorStroke {
            width: 0.5,
            paint: VectorPaint::Solid([1.0; 3]),
            opacity: 1.0,
            align,
            cap: LineCap::Butt,
            join: LineJoin::Round,
            miter_limit: 4.0,
            dashes: Vec::new(),
            dash_offset: 0.0,
            width_profile: None,
        };
        let centred = look(StrokeAlign::Centre);
        let inside = look(StrokeAlign::Inside);
        let outside = look(StrokeAlign::Outside);
        // Columns 0..8 hold one of the stem's edges and not a loop's other.
        for k in 0..8u8 {
            let x = 3.0 + f32::from(k) / 8.0;
            let cases = [
                ("fill", bar(x, 0.5), Drawn::Fill(FillRule::NonZero)),
                ("stroke", line(x + 0.25), Drawn::Stroke(&centred)),
                ("inside", bar(x, 40.0), Drawn::Stroke(&inside)),
                ("outside", bar(x + 0.5, 40.0), Drawn::Stroke(&outside)),
            ];
            for (name, path, how) in cases {
                for (row, values) in drawn(vec![path], how, [8, 8]).chunks(8).enumerate() {
                    let sum: f64 = values.iter().sum();
                    assert!((sum - 0.5).abs() < 1e-6, "{name} at {x}, row {row}: {sum}");
                }
            }
        }
    }

    /// Each pixel holds the product of its column's and row's overlap with the
    /// rectangle, at a whole scale and at half of one.
    #[test]
    fn a_rectangle_with_fractional_sides_covers_its_area() {
        let [x0, y0, x1, y1] = [1.3f32, 2.7, 6.8, 5.2];
        let flats = flats(vec![poly(
            true,
            PathOp::Combine,
            &[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        )]);
        for per in [1.0f64, 0.5] {
            let overlap = |i: u32, lo: f32, hi: f32| {
                let (lo, hi) = (f64::from(lo) * per, f64::from(hi) * per);
                (hi.min(f64::from(i) + 1.0) - lo.max(f64::from(i))).max(0.0)
            };
            let fill = Fill::new(
                &flats,
                FillRule::NonZero,
                false,
                (Rect::new(0, 0, 8, 8), [per, per]),
                &Threads::Scoped(1),
                Cancel::NONE,
                "fill",
                &mut Scratch::default(),
            )
            .expect("lists");
            for (k, p) in centres(([0, 0], [8, 8], [per, per])).enumerate() {
                let (i, j) = (k as u32 % 8, k as u32 / 8);
                let want = overlap(i, x0, x1) * overlap(j, y0, y1);
                let got = f64::from(fill.coverage(p));
                assert!(
                    (got - want).abs() < 1e-6,
                    "{per} ({i}, {j}): {got} != {want}"
                );
            }
        }
    }

    #[test]
    fn a_triangles_coverage_sums_to_its_area() {
        let [a, b, c] = [[1.25f32, 1.5], [7.25, 2.5], [3.25, 6.5]];
        let side = |p: [f32; 2]| [f64::from(p[0] - a[0]), f64::from(p[1] - a[1])];
        let ([ux, uy], [vx, vy]) = (side(b), side(c));
        let area = (ux * vy - uy * vx).abs() / 2.0;
        let triangle = vec![poly(true, PathOp::Combine, &[a, b, c])];
        let sum: f64 = drawn(triangle, Drawn::Fill(FillRule::NonZero), [9, 8])
            .iter()
            .sum();
        assert!((sum - area).abs() < 1e-6, "{sum} != {area}");
    }

    /// Two squares wound the same way: solid under non-zero, a hole under
    /// even-odd, each pixel by the area the rule keeps of it.
    #[test]
    fn the_fill_rules_on_nested_squares() {
        let squares = || {
            vec![
                square(PathOp::Combine, [1.5, 1.5], 9.0),
                square(PathOp::Join, [3.5, 3.5], 5.0),
            ]
        };
        // The pixel, then its cover non-zero and even-odd.
        let cases = [
            ([0, 0], 0.0, 0.0),
            ([1, 5], 0.5, 0.5),
            ([2, 5], 1.0, 1.0),
            // Half inside the inner square, then a quarter of it.
            ([3, 5], 1.0, 0.5),
            ([3, 3], 1.0, 0.75),
            ([5, 5], 1.0, 0.0),
        ];
        let nonzero = drawn(squares(), Drawn::Fill(FillRule::NonZero), [12, 12]);
        let evenodd = drawn(squares(), Drawn::Fill(FillRule::EvenOdd), [12, 12]);
        for ([x, y], n, e) in cases {
            let k = y * 12 + x;
            assert_eq!((nonzero[k], evenodd[k]), (n, e), "({x}, {y})");
        }
    }

    #[test]
    fn a_tiles_side_is_the_power_of_two_nearest_sixteen_pixels() {
        // Output pixels a canvas pixel, and the side in canvas pixels whose
        // output size lies in [16 / √2, 16 √2).
        for (per, side) in [
            (1.0, 16.0),
            (0.71, 16.0),
            (0.70, 32.0),
            (1.41, 16.0),
            (1.42, 8.0),
            (4.0, 4.0),
            (32.0, 0.5),
        ] {
            let grid = Grid::of(&[], None, (Rect::new(0, 0, 8, 8), [per, per]));
            assert_eq!(grid.side, side, "{per}");
        }
    }

    #[test]
    fn a_zoom_inside_an_octave_and_a_pan_file_the_same_lists() {
        // The whole picture at three scales with tiles of 16, then a part.
        let views: [([i64; 2], [u32; 2], f64); 4] = [
            ([0, 0], [96, 80], 1.0),
            ([0, 0], [72, 60], 0.75),
            ([0, 0], [132, 110], 1.375),
            ([13, 7], [40, 30], 1.25),
        ];
        let s = VectorStroke {
            width: 7.0,
            paint: VectorPaint::Solid([1.0; 3]),
            opacity: 1.0,
            align: StrokeAlign::Centre,
            cap: LineCap::Round,
            join: LineJoin::Round,
            miter_limit: 4.0,
            dashes: Vec::new(),
            dash_offset: 0.0,
            width_profile: None,
        };
        let star = [
            [48.0, 4.0],
            [72.0, 76.0],
            [6.0, 30.0],
            [90.0, 30.0],
            [24.0, 76.0],
        ];
        let flats = flats(vec![poly(true, PathOp::Combine, &star)]);
        let packed = |([x, y], [w, h], per): ([i64; 2], [u32; 2], f64)| {
            let view = (Rect::new(x, y, w, h), [per, per]);
            let one = Threads::Scoped(1);
            let scratch = &mut Scratch::default();
            let fill = Fill::new(
                &flats,
                FillRule::NonZero,
                false,
                view,
                &one,
                Cancel::NONE,
                "fill",
                scratch,
            )
            .expect("lists")
            .packed("fill", scratch)
            .expect("words");
            let stroke = Stroke::new(&flats, &s, view, &one, Cancel::NONE, "stroke", scratch)
                .expect("lists")
                .packed("stroke", scratch)
                .expect("words");
            [(fill.tiles, fill.words), (stroke.tiles, stroke.words)]
        };
        let first = packed(views[0]);
        for view in &views[1..] {
            assert!(packed(*view) == first, "{view:?}");
        }
        // Past the octave, other tiles.
        assert!(packed(([0, 0], [192, 160], 2.0)) != first);
    }

    #[test]
    fn a_shape_wholly_aside_leaves_nothing() {
        // The tile at the origin: a square far to its right, and one far off.
        let flats = flats(vec![
            square(PathOp::Combine, [200.0, 2.0], 10.0),
            square(PathOp::Combine, [200.0, 200.0], 10.0),
        ]);
        let view = (Rect::new(0, 0, 256, 256), [1.0, 1.0]);
        let one = Threads::Scoped(1);
        let tiled = Fill::new(
            &flats,
            FillRule::NonZero,
            false,
            view,
            &one,
            Cancel::NONE,
            "fill",
            &mut Scratch::default(),
        )
        .expect("lists");
        assert_eq!(tiled.tiles.at([0.5, 0.5]).count(), 0);
        assert_eq!(tiled.tiles.at([205.5, 7.5]).count(), 1);
    }
}
