//! What each tile of a vector fill or stroke has to walk. A pixel reads its
//! tile's list instead of every segment of the path; both devices read the one
//! list [`Tiles::of`] makes, and the CPU's coverage is the plain walk's bit
//! for bit (`document::fill_coverage`, and the stroke walk in the tests).
//!
//! **Why leaving a segment out is exact.** Tiles are [`TILE`] output pixels
//! square; `p` runs over the tile's pixel centres, in canvas pixels.
//!
//! * Distance. A segment is near the tile when its part within `reach + margin`
//!   of the tile's rows comes within `reach + margin` of its columns. `reach`
//!   is the distance past which its term is a saturated coverage: ½ for a
//!   fill (`clamp(½ ∓ d)` is exactly 0 or 1 past it, so the least distance
//!   matters only below it), and a stroke's widest half width, cap or band
//!   plus a pixel (its term is then at least ½, its coverage exactly 0).
//! * Inside. A segment that is not near crosses a pixel's `+x` ray only if it
//!   is wholly to the right, and then by `[b.y > p.y] − [a.y > p.y]`: a step
//!   at each end. An end above or below the tile is a constant (the tile's
//!   winding); an end level with the tile is listed as a step, and opposite
//!   steps at one height cancel, so a shape wholly to the right leaves
//!   nothing.
//! * `margin` is `1/16 + 32 ε L` canvas pixels, `ε` of f32 and `L` the
//!   largest coordinate in the picture or the path: the device's f32 points,
//!   pixel centres, distances and crossings are each within a few `ε L` of
//!   the true ones, so nothing left out can round into reach.

use std::iter::from_fn;
use std::ops::Range;

use crate::cancel::Cancel;
use crate::document::{
    FillRule, Flat, LineCap, PathOp, StrokeAlign, StrokeRun, VectorStroke, components, crosses,
    dist, seg_dist, winds,
};
use crate::error::PixlError;
use crate::graph::Rect;

/// The side of a tile, in output pixels. A path so dense that the lists would
/// hold more words than the picture has pixels takes twice the side, up to
/// one list for the whole picture.
pub(crate) const TILE: u32 = 16;

/// The words the lists may always take, however small the picture.
const LEAST_BUDGET: u64 = 1 << 18;

/// A step reference whose step is downwards (`−1`).
const DOWN: u32 = 1 << 31;

/// A segment as the lists file it.
struct Edge {
    pts: [[f64; 2]; 2],
    /// Past this distance from `pts` it changes no coverage.
    reach: f64,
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
    origin: [f64; 2],
    per_canvas: [f64; 2],
    side: u32,
    across: u32,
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
    /// A tile's side in output pixels.
    pub(crate) side: u32,
    /// Where the group table begins.
    pub(crate) groups: u32,
    /// Where the segment table begins.
    pub(crate) segments: u32,
}

impl Tiles {
    /// The lists for the output pixels `rect` of a picture at `per_canvas`.
    fn of(
        rect: Rect,
        per_canvas: [f64; 2],
        edges: &[Edge],
        groups: &[Group],
        cancel: Cancel,
        field: &str,
    ) -> Result<Tiles, PixlError> {
        if edges.len() >= (DOWN >> 1) as usize {
            return Err(PixlError::invalid(
                field,
                "more path segments than a GPU word counts",
            ));
        }
        let far = [
            rect.x.unsigned_abs().max(rect.right().unsigned_abs()) as f64 / per_canvas[0],
            rect.y.unsigned_abs().max(rect.bottom().unsigned_abs()) as f64 / per_canvas[1],
        ];
        let largest = edges
            .iter()
            .flat_map(|e| e.pts.into_iter().flatten())
            .chain(far)
            .fold(0.0f64, |l, v| l.max(v.abs()));
        let margin = 1.0 / 16.0 + 32.0 * f64::from(f32::EPSILON) * largest;
        let budget = (u64::from(rect.width) * u64::from(rect.height)).max(LEAST_BUDGET);
        let mut tiles = Tiles {
            origin: [rect.x as f64, rect.y as f64],
            per_canvas,
            side: TILE,
            across: 0,
            words: Vec::new(),
        };
        loop {
            let whole = tiles.side >= rect.width.max(rect.height);
            let budget = if whole { u64::MAX } else { budget };
            if tiles.file(rect, edges, groups, margin, budget, cancel, field)? {
                return Ok(tiles);
            }
            tiles.side *= 2;
        }
    }

    /// The tiles from `0..count` along `axis` with a pixel centre in
    /// `lo..=hi` canvas pixels, or between two of their own.
    fn span(&self, lo: f64, hi: f64, axis: usize, count: usize) -> Range<usize> {
        let (per, origin) = (self.per_canvas[axis], self.origin[axis]);
        let side = f64::from(self.side);
        let first = ((lo * per - origin + 0.5) / side - 1.0).ceil().max(0.0);
        let last = ((hi * per - origin - 0.5) / side).floor();
        let end = if last < 0.0 {
            0
        } else {
            (last as usize).saturating_add(1).min(count)
        };
        (first as usize).min(count)..end
    }

    /// The first and last pixel centres of tile `k` along `axis`.
    fn band(&self, k: usize, axis: usize) -> [f64; 2] {
        let from = self.origin[axis] + (k as u64 * u64::from(self.side)) as f64;
        [
            (from + 0.5) / self.per_canvas[axis],
            (from + f64::from(self.side) - 0.5) / self.per_canvas[axis],
        ]
    }

    /// Make `words` at this side; `false` when they would pass `budget`.
    #[allow(clippy::too_many_arguments)]
    fn file(
        &mut self,
        rect: Rect,
        edges: &[Edge],
        groups: &[Group],
        margin: f64,
        budget: u64,
        cancel: Cancel,
        field: &str,
    ) -> Result<bool, PixlError> {
        let cols = rect.width.div_ceil(self.side) as usize;
        let rows = rect.height.div_ceil(self.side) as usize;
        self.across = cols as u32;
        let mut tiles: Vec<Vec<u32>> = vec![Vec::new(); cols * rows];
        let mut held = (tiles.len() + 1) as u64;
        // The segments near each column of a row, and those that are wholly
        // to the right of every column before this one.
        let mut near: Vec<Vec<u32>> = vec![Vec::new(); cols];
        let mut enter: Vec<Vec<u32>> = vec![Vec::new(); cols + 1];
        // The steps level with the row: height, count, reference.
        let mut steps: Vec<(u64, i32, u32)> = Vec::new();
        for (g, group) in groups.iter().enumerate() {
            cancel.check(field)?;
            let touched: Vec<(u32, Range<usize>)> = group
                .edges
                .clone()
                .map(|s| {
                    let [a, b] = edges[s].pts;
                    let r = edges[s].reach + margin;
                    let found = self.span(a[1].min(b[1]) - r, a[1].max(b[1]) + r, 1, rows);
                    (s as u32, found)
                })
                .filter(|(_, found)| !found.is_empty())
                .collect();
            // An intersection empties what it does not cover, so it is in
            // every row; any other group only where it has a segment.
            let reached = match group.counts {
                Counts::Fill {
                    intersect: true, ..
                } => 0..rows,
                Counts::Fill { .. } | Counts::Loop | Counts::Open => {
                    let first = touched.iter().map(|t| t.1.start).min().unwrap_or(0);
                    first..touched.iter().map(|t| t.1.end).max().unwrap_or(0)
                }
            };
            let mut in_row: Vec<Vec<u32>> = vec![Vec::new(); reached.len()];
            for (s, found) in touched {
                for row in found {
                    in_row[row - reached.start].push(s);
                }
            }
            for (row, here) in reached.zip(in_row) {
                let [top, bottom] = self.band(row, 1);
                for s in here {
                    let edge = &edges[s as usize];
                    let r = edge.reach + margin;
                    let [lo, hi] = x_within(edge.pts, top - r, bottom + r);
                    let columns = self.span(lo - r, hi + r, 0, cols);
                    match group.counts {
                        Counts::Fill { .. } | Counts::Loop => {
                            if columns.start > 0 {
                                enter[columns.start].push(s);
                            }
                        }
                        Counts::Open => {}
                    }
                    for column in columns {
                        near[column].push(s);
                    }
                }
                let mut winding = 0i32;
                steps.clear();
                for column in (0..cols).rev() {
                    for s in enter[column + 1].drain(..) {
                        for (end, sign) in [(1, 1), (0, -1)] {
                            let y = edges[s as usize].pts[end][1];
                            if y > bottom + margin {
                                winding += sign;
                            } else if y >= top - margin {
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
                    let listed = &mut near[column];
                    let needed = match group.counts {
                        Counts::Loop | Counts::Open => !listed.is_empty(),
                        Counts::Fill { rule, intersect } => {
                            !listed.is_empty()
                                || !steps.is_empty()
                                || inside(rule, winding) != intersect
                        }
                    };
                    if needed {
                        let tile = &mut tiles[row * cols + column];
                        let before = tile.len();
                        let count: u32 = steps.iter().map(|t| t.1.unsigned_abs()).sum();
                        tile.extend([g as u32, winding as u32, listed.len() as u32, count]);
                        tile.extend_from_slice(listed);
                        for &(_, n, r) in &steps {
                            let r = if n < 0 { r | DOWN } else { r };
                            tile.extend((0..n.unsigned_abs()).map(|_| r));
                        }
                        held += (tile.len() - before) as u64;
                        if held > budget {
                            return Ok(false);
                        }
                    }
                    listed.clear();
                }
            }
        }
        if u32::try_from(held).is_err() {
            return Err(PixlError::invalid(
                field,
                "more tile entries than a GPU word counts",
            ));
        }
        let mut words = Vec::with_capacity(held as usize);
        let mut at = (tiles.len() + 1) as u32;
        for tile in &tiles {
            words.push(at);
            at += tile.len() as u32;
        }
        words.push(at);
        words.extend(tiles.iter().flatten());
        self.words = words;
        Ok(true)
    }

    /// The entries of the tile the canvas point `p`, a pixel centre of the
    /// output, lies in.
    fn at(&self, p: [f64; 2]) -> impl Iterator<Item = Entry<'_>> {
        let tile = |axis: usize| {
            (p[axis] * self.per_canvas[axis] - self.origin[axis]) as usize / self.side as usize
        };
        let t = tile(1) * self.across as usize + tile(0);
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
    fn packed(
        self,
        groups: impl Iterator<Item = u32>,
        segments: impl Iterator<Item = u32>,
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
        all.extend(segments);
        words(all.len())?;
        Ok(Packed {
            words: all,
            side: self.side,
            groups: groups_at,
            segments: segments_at,
        })
    }
}

/// The x extent of the part of the segment `a–b` with y in `lo..=hi`, which
/// it must meet.
fn x_within([a, b]: [[f64; 2]; 2], lo: f64, hi: f64) -> [f64; 2] {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let (u, v) = if dy == 0.0 {
        (a[0], b[0])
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
    pub(crate) fn new(
        flats: &[Flat],
        rule: FillRule,
        inverted: bool,
        (rect, per_canvas): (Rect, [f64; 2]),
        cancel: Cancel,
        field: &str,
    ) -> Result<Fill, PixlError> {
        let (mut edges, mut ops, mut groups) = (Vec::new(), Vec::new(), Vec::new());
        for comp in components(flats) {
            let first = edges.len();
            let op = flats[comp.start].op;
            for f in &flats[comp] {
                let n = f.pts.len();
                if n >= 2 {
                    edges.extend((0..n).map(|i| Edge {
                        pts: [f.pts[i], f.pts[(i + 1) % n]],
                        reach: 0.5,
                    }));
                }
            }
            // A component with no segment is not folded at all.
            if edges.len() > first {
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
        let tiles = Tiles::of(rect, per_canvas, &edges, &groups, cancel, field)?;
        Ok(Fill {
            edges,
            ops,
            tiles,
            rule,
            inverted,
        })
    }

    /// `fill_coverage` at the canvas point `p`, a pixel centre of the output.
    pub(crate) fn coverage(&self, p: [f64; 2]) -> f32 {
        let mut acc = 0.0f64;
        for e in self.tiles.at(p) {
            let mut winding = e.winding_at(&self.edges, p[1]);
            let mut dmin = f64::INFINITY;
            for &s in e.edges {
                let [a, b] = self.edges[s as usize].pts;
                dmin = dmin.min(seg_dist(p, a, b).0);
                winding += match self.rule {
                    FillRule::NonZero => winds(p, a, b),
                    FillRule::EvenOdd => i32::from(crosses(p, a, b)),
                };
            }
            let signed = if inside(self.rule, winding) {
                -dmin
            } else {
                dmin
            };
            let cov = (0.5 - signed).clamp(0.0, 1.0);
            acc = match self.ops[e.group] {
                PathOp::Combine | PathOp::Join => acc + cov - acc * cov,
                PathOp::Subtract => acc * (1.0 - cov),
                PathOp::Intersect => acc * cov,
                PathOp::Exclude => acc * (1.0 - cov) + cov * (1.0 - acc),
            };
        }
        let cov = if self.inverted { 1.0 - acc } else { acc };
        cov.clamp(0.0, 1.0) as f32
    }

    /// The upload: a group is its op, a segment its two points.
    pub(crate) fn packed(self, field: &str) -> Result<Packed, PixlError> {
        let segments = self
            .edges
            .iter()
            .flat_map(|e| e.pts.into_iter().flat_map(point_words));
        self.tiles
            .packed(self.ops.iter().map(|&op| op_code(op)), segments, field)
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
}

/// A stroke's runs, filed by tile.
pub(crate) struct Stroke<'a> {
    edges: Vec<Edge>,
    along: Vec<Along>,
    runs: Vec<StrokeRun>,
    tiles: Tiles,
    stroke: &'a VectorStroke,
}

impl<'a> Stroke<'a> {
    /// `runs` of `stroke`, for the output pixels `rect` at `per_canvas`.
    pub(crate) fn new(
        runs: Vec<StrokeRun>,
        stroke: &'a VectorStroke,
        (rect, per_canvas): (Rect, [f64; 2]),
        cancel: Cancel,
        field: &str,
    ) -> Result<Stroke<'a>, PixlError> {
        let widest = widest(stroke);
        // A band beside its loop reaches the whole width from it.
        let band = match stroke.align {
            StrokeAlign::Centre => widest / 2.0,
            StrokeAlign::Inside | StrokeAlign::Outside => widest,
        };
        let (mut edges, mut along, mut groups) = (Vec::new(), Vec::new(), Vec::new());
        for run in &runs {
            let first_edge = edges.len();
            let n = run.pts.len();
            let mut arc = 0.0;
            let counts = if run.closed {
                for i in 0..n {
                    let pts = [run.pts[i], run.pts[(i + 1) % n]];
                    edges.push(Edge {
                        pts,
                        reach: band + 1.0,
                    });
                    along.push(Along {
                        arc,
                        first: false,
                        last: false,
                        dot: false,
                        prev: None,
                    });
                    arc += dist(pts[0], pts[1]);
                }
                Counts::Loop
            } else if n == 1 {
                if run.caps != [LineCap::Butt; 2] {
                    edges.push(Edge {
                        pts: [run.pts[0]; 2],
                        reach: widest / 2.0 + 1.0,
                    });
                    along.push(Along {
                        arc,
                        first: true,
                        last: true,
                        dot: true,
                        prev: None,
                    });
                }
                Counts::Open
            } else {
                let mut prev = None;
                for (i, w) in run.pts.windows(2).enumerate() {
                    let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
                    // A segment of no length draws nothing.
                    if d[0] * d[0] + d[1] * d[1] > 0.0 {
                        let (first, last) = (i == 0, i == n - 2);
                        let square = (first && run.caps[0] == LineCap::Square)
                            || (last && run.caps[1] == LineCap::Square);
                        // A square cap's corner is two half widths out.
                        let half = if square { widest } else { widest / 2.0 };
                        let place = edges.len() as u32;
                        edges.push(Edge {
                            pts: [w[0], w[1]],
                            reach: half + 1.0,
                        });
                        along.push(Along {
                            arc,
                            first,
                            last,
                            dot: false,
                            prev,
                        });
                        prev = Some(place);
                    }
                    arc += dist(w[0], w[1]);
                }
                Counts::Open
            };
            groups.push(Group {
                edges: first_edge..edges.len(),
                counts,
            });
        }
        let tiles = Tiles::of(rect, per_canvas, &edges, &groups, cancel, field)?;
        Ok(Stroke {
            edges,
            along,
            runs,
            tiles,
            stroke,
        })
    }

    /// The union of the runs' bands at the canvas point `p`, a pixel centre
    /// of the output, before the stroke's opacity. Joins render round; a
    /// stated `width_profile` is read at the nearest point.
    pub(crate) fn coverage(&self, p: [f64; 2]) -> f32 {
        let mut cov = 0.0f64;
        for e in self.tiles.at(p) {
            let run = &self.runs[e.group];
            let outside = if run.closed {
                self.loop_excess(p, run, &e)
            } else {
                self.open_excess(p, run, e.edges)
            };
            cov = cov.max((0.5 - outside).clamp(0.0, 1.0));
        }
        cov as f32
    }

    /// How far `p` lies outside the band of a loop (negative inside), its
    /// width the one at the closest point.
    fn loop_excess(&self, p: [f64; 2], run: &StrokeRun, e: &Entry) -> f64 {
        let mut closest = (f64::INFINITY, 0.0f64);
        let mut winding = e.winding_at(&self.edges, p[1]);
        for &s in e.edges {
            let [a, b] = self.edges[s as usize].pts;
            let (d, t) = seg_dist(p, a, b);
            if d < closest.0 {
                closest = (d, self.along[s as usize].arc + t * dist(a, b));
            }
            winding += i32::from(crosses(p, a, b));
        }
        let (d, arc) = closest;
        let sd = if inside(FillRule::EvenOdd, winding) {
            -d
        } else {
            d
        };
        let w = run.width_at(self.stroke, arc);
        let (lo, hi) = match self.stroke.align {
            StrokeAlign::Inside => (-w, 0.0),
            StrokeAlign::Centre => (-(w / 2.0), w / 2.0),
            StrokeAlign::Outside => (0.0, w),
        };
        (lo - sd).max(sd - hi)
    }

    /// How far `p` lies outside an open run's band under its caps: the least,
    /// over the candidates the caps admit, of `distance − half width there`.
    /// A `Butt` end is a straight edge through the endpoint.
    fn open_excess(&self, p: [f64; 2], run: &StrokeRun, listed: &[u32]) -> f64 {
        // How far along the segment `s` `p` lies, and its length squared.
        let project = |s: u32| {
            let [a, b] = self.edges[s as usize].pts;
            let d = [b[0] - a[0], b[1] - a[1]];
            let dd = d[0] * d[0] + d[1] * d[1];
            (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / dd, dd)
        };
        let mut m = f64::INFINITY;
        for &s in listed {
            let [a, b] = self.edges[s as usize].pts;
            let along = &self.along[s as usize];
            if along.dot {
                m = m.min(dist(p, a) - run.width_at(self.stroke, 0.0) / 2.0);
                continue;
            }
            let d = [b[0] - a[0], b[1] - a[1]];
            let (t, dd) = project(s);
            let l = dd.sqrt();
            let across = ((p[0] - a[0]) * d[1] - (p[1] - a[1]) * d[0]).abs() / l;
            let hw = run.width_at(self.stroke, along.arc + t.clamp(0.0, 1.0) * l) / 2.0;
            // The band of this segment between its ends, and how far past
            // each end `p` lies where the path ends there.
            let ends = [
                (along.first, run.caps[0], -t * l, a),
                (along.last, run.caps[1], (t - 1.0) * l, b),
            ];
            let body = ends
                .iter()
                .filter(|(here, cap, ..)| *here && *cap == LineCap::Butt)
                .fold(across - hw, |e, (_, _, past, _)| e.max(*past));
            for (here, cap, past, end) in ends {
                if here && past > 0.0 {
                    m = m.min(match cap {
                        LineCap::Butt => body,
                        LineCap::Round => dist(p, end) - hw,
                        LineCap::Square => across.hypot((past - hw).max(0.0)) - hw,
                    });
                }
            }
            if (0.0..=1.0).contains(&t) {
                m = m.min(body);
            } else if t < 0.0 && along.prev.is_some_and(|q| project(q).0 >= 1.0) {
                // A join covers the wedge between its two segments only: past
                // that it would show beyond a butt end close by.
                m = m.min(dist(p, a) - hw);
            }
        }
        m
    }

    /// The upload: a group is its run (closed, the two caps, where it begins
    /// along its subpath and that subpath's length), a segment its two
    /// points, its arc, its flags (1 first, 2 last, 4 dot, 8 joined), the
    /// segment it joins and the way from one point to the other.
    pub(crate) fn packed(self, field: &str) -> Result<Packed, PixlError> {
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
        let segments = self.edges.iter().zip(&self.along).flat_map(|(e, a)| {
            let flags = u32::from(a.first)
                | u32::from(a.last) << 1
                | u32::from(a.dot) << 2
                | u32::from(a.prev.is_some()) << 3;
            let [from, to] = e.pts;
            e.pts
                .into_iter()
                .flat_map(point_words)
                .chain([(a.arc as f32).to_bits(), flags, a.prev.unwrap_or(0)])
                .chain(point_words([to[0] - from[0], to[1] - from[1]]))
        });
        self.tiles.packed(runs, segments, field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{
        Knot, LineJoin, Subpath, VectorPaint, VectorPath, fill_coverage, flatten, stroke_runs,
    };
    use crate::vector_ops::WidthProfile;

    /// The stroke walk over every segment of every run: what the tiled one
    /// must give, bit for bit.
    fn plain_stroke(p: [f64; 2], runs: &[StrokeRun], s: &VectorStroke) -> f32 {
        let mut cov = 0.0f64;
        for run in runs {
            let outside = if run.closed {
                let n = run.pts.len();
                let mut closest = (f64::INFINITY, 0.0f64);
                let (mut arc, mut odd) = (0.0f64, false);
                for i in 0..n {
                    let (a, b) = (run.pts[i], run.pts[(i + 1) % n]);
                    let l = dist(a, b);
                    let (d, t) = seg_dist(p, a, b);
                    if d < closest.0 {
                        closest = (d, arc + t * l);
                    }
                    arc += l;
                    odd ^= crosses(p, a, b);
                }
                let sd = if odd { -closest.0 } else { closest.0 };
                let w = run.width_at(s, closest.1);
                let (lo, hi) = match s.align {
                    StrokeAlign::Inside => (-w, 0.0),
                    StrokeAlign::Centre => (-(w / 2.0), w / 2.0),
                    StrokeAlign::Outside => (0.0, w),
                };
                (lo - sd).max(sd - hi)
            } else {
                plain_open(p, run, s)
            };
            cov = cov.max((0.5 - outside).clamp(0.0, 1.0));
        }
        cov as f32
    }

    fn plain_open(p: [f64; 2], run: &StrokeRun, s: &VectorStroke) -> f64 {
        let pts = &run.pts;
        let half = |arc: f64| run.width_at(s, arc) / 2.0;
        if pts.len() == 1 {
            return if run.caps == [LineCap::Butt; 2] {
                f64::INFINITY
            } else {
                dist(p, pts[0]) - half(0.0)
            };
        }
        let (mut m, mut arc, mut before) = (f64::INFINITY, 0.0f64, 0.0f64);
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
            let hw = half(cum + t.clamp(0.0, 1.0) * l);
            let ends = [
                (i == 0, run.caps[0], -t * l, a),
                (i == last, run.caps[1], (t - 1.0) * l, b),
            ];
            let body = ends
                .iter()
                .filter(|(here, cap, ..)| *here && *cap == LineCap::Butt)
                .fold(across - hw, |e, (_, _, past, _)| e.max(*past));
            for (here, cap, past, end) in ends {
                if here && past > 0.0 {
                    m = m.min(match cap {
                        LineCap::Butt => body,
                        LineCap::Round => dist(p, end) - hw,
                        LineCap::Square => across.hypot((past - hw).max(0.0)) - hw,
                    });
                }
            }
            if (0.0..=1.0).contains(&t) {
                m = m.min(body);
            } else if t < 0.0 && i > 0 && before >= 1.0 {
                m = m.min(dist(p, a) - hw);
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

    /// Outputs: the whole picture, a region off the tile grid, and a proxy.
    const VIEWS: [([i64; 2], [u32; 2], [f64; 2]); 3] = [
        ([0, 0], [96, 80], [1.0, 1.0]),
        ([17, 5], [41, 33], [1.0, 1.0]),
        ([0, 0], [48, 60], [0.5, 0.75]),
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
            let tiled =
                Fill::new(flats, rule, inverted, (rect, per), Cancel::NONE, "fill").expect("lists");
            for p in centres(view) {
                assert_eq!(
                    tiled.coverage(p).to_bits(),
                    fill_coverage(p, flats, rule, inverted).to_bits(),
                    "{name} {rule:?} {view:?} at {p:?}"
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
        let runs = stroke_runs(&flats, &s).expect("runs");
        let own = stroke_runs(&flats, &s).expect("runs");
        let view = (Rect::new(0, 0, 256, 256), [1.0, 1.0]);
        let tiled = Stroke::new(own, &s, view, Cancel::NONE, "stroke").expect("lists");
        assert!(tiled.tiles.side > TILE);
        for p in centres(([0, 0], [256, 256], [1.0, 1.0])) {
            assert_eq!(
                tiled.coverage(p).to_bits(),
                plain_stroke(p, &runs, &s).to_bits(),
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
                let runs = stroke_runs(&flats, &s).expect("runs");
                for view in VIEWS {
                    let ([x, y], [w, h], per) = view;
                    let own = stroke_runs(&flats, &s).expect("runs");
                    let rect = Rect::new(x, y, w, h);
                    let tiled =
                        Stroke::new(own, &s, (rect, per), Cancel::NONE, "stroke").expect("lists");
                    for p in centres(view) {
                        assert_eq!(
                            tiled.coverage(p).to_bits(),
                            plain_stroke(p, &runs, &s).to_bits(),
                            "{name} {width} {align:?} {cap:?} {view:?} at {p:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_shape_wholly_aside_leaves_nothing() {
        // The tile at the origin: a square far to its right, and one far off.
        let flats = flats(vec![
            square(PathOp::Combine, [200.0, 2.0], 10.0),
            square(PathOp::Combine, [200.0, 200.0], 10.0),
        ]);
        let view = (Rect::new(0, 0, 256, 256), [1.0, 1.0]);
        let tiled =
            Fill::new(&flats, FillRule::NonZero, false, view, Cancel::NONE, "fill").expect("lists");
        assert_eq!(tiled.tiles.at([0.5, 0.5]).count(), 0);
        assert_eq!(tiled.tiles.at([205.5, 7.5]).count(), 1);
    }
}
