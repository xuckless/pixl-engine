//! Turning a [`Polygon`] into coverage, and softening an edge once it is
//! there. The two pieces of pixel geometry a mask needs, and nothing else —
//! the model is in [`super::mask`], the algebra in [`super::mask_run`].
//!
//! # The rasteriser
//!
//! A scanline fill over [`SUBSAMPLES`] sub-scanlines per pixel row. Every edge
//! of every contour goes into one list, so the fill rule decides what is a
//! hole *across* contours rather than filling each on its own. For each
//! sub-scanline the active edges are intersected, the crossings sorted, and
//! the winding walked into disjoint spans; each span is then added to the row
//! with its **exact** horizontal coverage — whole pixels get `1/N`, the two
//! partial ends get their fraction of it.
//!
//! **Accuracy, stated: exact in x, quantised to `1/16` in y.** A pixel wholly
//! inside comes out exactly `1.0` and one wholly outside exactly `0.0`; a
//! straight edge crossing a pixel is within `1/(2N) = 1/32` of its true area,
//! about 8 of 255 code values, and the errors along an edge are signed and
//! largely cancel over a frame. A rectangle on pixel boundaries is exact,
//! which is what lets a masked grade be compared byte for byte with an
//! unmasked one.
//!
//! The obvious faster alternative — accumulating signed area the way a font
//! rasteriser does — is exact for one contour but only approximates even-odd
//! where contours overlap. An accuracy statement with an exception in it is
//! not one this crate should ship.
//!
//! # Windows and threads
//!
//! Both halves run over a [`Window`] of the frame — the whole of it, or a
//! region's context rectangle — and on the caller's thread count, and neither
//! changes a sample for either: the rasteriser computes every span in frame
//! pixels and keeps the window's columns, and the feather sums exactly (see
//! [`feather`]), so a pixel's weight depends on its taps and nothing else.
//! Where a window's side is not the frame's edge the feather averages the
//! taps it has ([`Edges`]); what lies further in is untouched by that.

use crate::color::detail::{BoxPasses, RUN_SCRATCH_BYTES, box_walk, filter_separably};
use crate::color::mask::{FeatherEdge, FillRule, Polygon};
use crate::framing::Window;
use crate::par;

/// Sub-scanlines per pixel row. 16 is where the vertical quantisation
/// (`1/32` worst case) drops below the 8-bit output it feeds.
pub(crate) const SUBSAMPLES: usize = 16;

/// One non-horizontal edge, in pixel coordinates, pointing down the frame.
#[derive(Clone, Copy)]
struct Edge {
    y_lo: f32,
    y_hi: f32,
    /// x where the edge starts, at `y_lo`.
    x_at_y_lo: f32,
    dx_dy: f32,
    /// `+1` when the contour ran down the frame here, `-1` when it ran up.
    /// The winding direction, and the only thing that tells a hole from a
    /// second outline.
    dir: i32,
}

/// Fill `out` (`window.width × window.height`, row-major) with the polygon's
/// coverage of that window of the frame, in `0.0..=1.0`. Whatever `out` held
/// is overwritten.
///
/// Coordinates are normalised, so this is where they become pixels: `x` is
/// scaled by the **frame's** width and `y` by its height, independently, and
/// every span is computed in frame pixels before the window's columns are
/// taken from it. A pixel's coverage is therefore the same number — to the
/// bit — whether the window is the whole frame or a region of it, and
/// whatever `threads` is: rows are independent once the edge list is built,
/// and a run starting mid-frame begins with exactly the active edges, in
/// exactly the order, the single-threaded sweep would have had there.
pub(crate) fn rasterise(polygon: &Polygon, window: &Window, out: &mut [f32], threads: usize) {
    let (fw, fh) = (window.frame_width as f32, window.frame_height as f32);
    let contours: Vec<Vec<(f32, f32)>> = polygon
        .contours
        .iter()
        .map(|c| c.points.iter().map(|p| (p.x * fw, p.y * fh)).collect())
        .collect();
    rasterise_pixels(&contours, polygon.fill_rule, window, out, threads);
}

/// [`rasterise`], with the contours already in frame pixels (`(x, y)`,
/// pixel `k`'s centre at `k + ½`) — for shapes that are defined in pixels,
/// such as a retouch spot's disc, which is round on the frame and so not on
/// normalised coordinates. The same fill, to the bit, as a polygon whose
/// normalised points scale to these.
pub(crate) fn rasterise_pixels(
    contours: &[Vec<(f32, f32)>],
    fill_rule: FillRule,
    window: &Window,
    out: &mut [f32],
    threads: usize,
) {
    let (fw, fh) = (window.frame_width as usize, window.frame_height as usize);
    let (ww, wh) = (window.width as usize, window.height as usize);
    debug_assert_eq!(out.len(), ww * wh);
    out.fill(0.0);
    if ww == 0 || wh == 0 || fw == 0 || fh == 0 {
        return;
    }

    // Edges, bucketed by the frame row they begin in, so a row only ever looks
    // at edges it could reach.
    let mut starting_at: Vec<Vec<Edge>> = (0..fh).map(|_| Vec::new()).collect();
    for contour in contours {
        let n = contour.len();
        for i in 0..n {
            let (ax, ay) = contour[i];
            let (bx, by) = contour[(i + 1) % n];
            if ay == by {
                // A horizontal edge crosses no scanline; it contributes
                // nothing but a sorting hazard.
                continue;
            }
            let (y_lo, y_hi, x_at_y_lo, dir) = if ay < by {
                (ay, by, ax, 1)
            } else {
                (by, ay, bx, -1)
            };
            let dx_dy = (bx - ax) / (by - ay);
            let row = (y_lo.floor() as isize).clamp(0, fh as isize - 1) as usize;
            starting_at[row].push(Edge {
                y_lo,
                y_hi,
                x_at_y_lo,
                dx_dy,
                dir,
            });
        }
    }

    let (wx, wy) = (window.x as usize, window.y as usize);
    par::for_each_run(out, 1, threads, |first, run| {
        let end = first + run.len();
        let (first_row, last_row) = (first / ww, (end - 1) / ww);

        // The active list as the top-down sweep would hold it on arriving at
        // this run's first row: every edge that began above it and is still
        // running, in the order they joined. Order matters to the last bit —
        // it decides the order of crossings at equal x, and so which spans a
        // pixel's coverage is summed from.
        let top = (wy + first_row) as f32;
        let mut active: Vec<Edge> = starting_at[..wy + first_row]
            .iter()
            .flatten()
            .filter(|e| e.y_hi > top)
            .copied()
            .collect();
        let mut crossings: Vec<(f32, i32)> = Vec::new();

        for r in first_row..=last_row {
            let y = wy + r;
            active.extend_from_slice(&starting_at[y]);
            let row_top = y as f32;
            active.retain(|e| e.y_hi > row_top);
            if active.is_empty() {
                continue;
            }
            // The part of this window row that falls in this run.
            let lo = if r == first_row { first % ww } else { 0 };
            let hi = if r == last_row {
                (end - 1) % ww + 1
            } else {
                ww
            };
            let seg = &mut run[r * ww + lo - first..r * ww + hi - first];
            scan_row(
                fill_rule,
                &active,
                row_top,
                &mut crossings,
                seg,
                wx + lo,
                fw,
            );
        }

        // Spans are disjoint by construction, so the true sum per pixel is at
        // most 1; this only takes the last bit of rounding off.
        for v in run.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
    });
}

/// One frame row's coverage, added into `seg` — the columns
/// `seg_x0..seg_x0 + seg.len()` of it.
fn scan_row(
    fill_rule: FillRule,
    active: &[Edge],
    row_top: f32,
    crossings: &mut Vec<(f32, i32)>,
    seg: &mut [f32],
    seg_x0: usize,
    frame_width: usize,
) {
    let weight = 1.0 / SUBSAMPLES as f32;
    for k in 0..SUBSAMPLES {
        let ys = row_top + (k as f32 + 0.5) * weight;
        crossings.clear();
        for e in active {
            // Half-open in y: a vertex shared by two edges is counted once, so
            // a join neither doubles nor drops a crossing.
            if e.y_lo <= ys && ys < e.y_hi {
                crossings.push((e.x_at_y_lo + (ys - e.y_lo) * e.dx_dy, e.dir));
            }
        }
        if crossings.len() < 2 {
            continue;
        }
        // Nearly sorted from one sub-scanline to the next, which is what an
        // insertion sort is for; `total_cmp` because a crossing is an ordinary
        // finite f32 and `partial_cmp` would need unwrapping.
        insertion_sort_by_x(crossings);

        let mut winding = 0i32;
        let mut span_start = 0f32;
        let mut inside = false;
        for &(x, dir) in crossings.iter() {
            winding += match fill_rule {
                FillRule::NonZero => dir,
                FillRule::EvenOdd => 1,
            };
            let now_inside = match fill_rule {
                FillRule::NonZero => winding != 0,
                FillRule::EvenOdd => winding % 2 != 0,
            };
            if now_inside && !inside {
                span_start = x;
            } else if !now_inside && inside {
                add_span(seg, seg_x0, frame_width, span_start, x, weight);
            }
            inside = now_inside;
        }
    }
}

fn insertion_sort_by_x(crossings: &mut [(f32, i32)]) {
    for i in 1..crossings.len() {
        let item = crossings[i];
        let mut j = i;
        while j > 0 && crossings[j - 1].0.total_cmp(&item.0) == std::cmp::Ordering::Greater {
            crossings[j] = crossings[j - 1];
            j -= 1;
        }
        crossings[j] = item;
    }
}

/// Add `[xa, xb)` of a frame row `frame_width` pixels wide at `weight` per
/// unit of full coverage, the two partial end pixels getting exactly their
/// fraction — into `seg`, which holds that row's columns from `seg_x0`. The
/// value added to a pixel is computed in frame pixels, so it does not depend
/// on which columns `seg` holds.
fn add_span(seg: &mut [f32], seg_x0: usize, frame_width: usize, xa: f32, xb: f32, weight: f32) {
    let xa = xa.max(0.0);
    let xb = xb.min(frame_width as f32);
    if xb <= xa {
        return;
    }
    let len = frame_width;
    let ia = xa.floor() as usize;
    let ib = xb.floor() as usize;
    if ia >= len {
        return;
    }
    let seg_end = seg_x0 + seg.len();
    let add = |seg: &mut [f32], i: usize, v: f32| {
        if (seg_x0..seg_end).contains(&i) {
            seg[i - seg_x0] += v;
        }
    };
    if ia == ib {
        add(seg, ia, (xb - xa) * weight);
        return;
    }
    add(seg, ia, ((ia + 1) as f32 - xa) * weight);
    for i in (ia + 1).max(seg_x0)..ib.min(len).min(seg_end) {
        seg[i - seg_x0] += weight;
    }
    if ib < len {
        add(seg, ib, (xb - ib as f32) * weight);
    }
}

// ── Feathering ───────────────────────────────────────────────────────────────

/// What lies beyond each side of the buffer a feather runs over.
///
/// A side that is the frame's own edge takes the feather's [`FeatherEdge`].
/// A side where the buffer stops but the picture does not — the edge of a
/// region's context rectangle — has picture beyond it that was not decoded;
/// PIXL does not pretend it is empty, and averages the taps it has
/// ([`FeatherEdge::Extend`]'s rule). That is honest at the edge and invisible
/// further in: a feather reaching `3 × r` pixels cannot carry the edge's
/// difference further than that, which is why a region whose margin is at
/// least a feather's reach renders its output rectangle exactly as the whole
/// frame would.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Edges {
    pub left: FeatherEdge,
    pub right: FeatherEdge,
    pub top: FeatherEdge,
    pub bottom: FeatherEdge,
}

impl Edges {
    /// The same rule on every side: a buffer that is the whole frame, or a
    /// smooth, which never invents an edge where the buffer stops.
    pub(crate) fn all(edge: FeatherEdge) -> Edges {
        Edges {
            left: edge,
            right: edge,
            top: edge,
            bottom: edge,
        }
    }

    /// `edge` on the sides where `window` meets the frame's edge, and the
    /// average of the taps it has on the sides where it does not.
    pub(crate) fn of(window: &Window, edge: FeatherEdge) -> Edges {
        let inner = FeatherEdge::Extend;
        let side = |on_frame_edge: bool| if on_frame_edge { edge } else { inner };
        Edges {
            left: side(window.x == 0),
            right: side(window.x + window.width >= window.frame_width),
            top: side(window.y == 0),
            bottom: side(window.y + window.height >= window.frame_height),
        }
    }
}

/// The fixed-point scale the feather sums in: `1.0` is `2^28`, so a sample
/// has 3.7e-9 of resolution and `±8.0` of range (a Lanczos-resampled raster
/// mask rings a little past `0..=1`, never that far), and a sum of the
/// widest window a frame allows fits an `i64` with room to spare.
const FIXED_ONE: f64 = (1u64 << 28) as f64;

fn to_fixed(v: f32) -> i32 {
    // `as` saturates, and takes NaN to 0.
    (v as f64 * FIXED_ONE).round() as i32
}

fn from_fixed(v: i32) -> f32 {
    (v as f64 / FIXED_ONE) as f32
}

/// `sum × inv`, rounded half away from zero. `sum` is exact and `inv` is
/// `1 / count` computed the same way everywhere, so this is a function of
/// the taps alone.
#[inline]
fn divide(sum: i64, inv: f64) -> i32 {
    let q = sum as f64 * inv;
    if q >= 0.0 {
        (q + 0.5) as i32
    } else {
        -((-q + 0.5) as i32)
    }
}

/// Three box passes of radius `r` in each direction over a whole frame:
/// within a few percent of a Gaussian of σ ≈ r, with no kernel to build.
///
/// `edge` decides what lies outside the frame. [`FeatherEdge::Zero`] treats it
/// as unselected, so a plane that runs off the picture fades out within `r` of
/// the border; [`FeatherEdge::Extend`] averages only the taps that landed
/// inside, so a plane that fills the frame stays solid there. One thread;
/// [`feather`] is the general form, and what the engine calls — this is the
/// whole-frame case the tests pin it against.
#[cfg(test)]
pub(crate) fn box_blur_3(plane: &mut [f32], w: usize, h: usize, r: usize, edge: FeatherEdge) {
    feather(plane, w, h, r, Edges::all(edge), 1);
}

/// Three box passes of radius `r` in each direction over a `w × h` plane,
/// with `edges` saying what lies beyond each side, on `threads` threads.
///
/// **Every output sample is a function of its taps alone.** The passes sum
/// in fixed point (`i64` over [`FIXED_ONE`]), where addition is exact and so
/// associative: a sum is the same number however it was reached — from the
/// start of the line or the middle of it, on one thread or eight. A running
/// `f32` sum is not (it drifts in the last ulp with the length of the line),
/// which is what made a feathered mask depend on where its buffer began.
/// Each pass rounds once, to the fixed-point grid, and the result comes back
/// to `f32` at the end. The six passes are one walk down the plane
/// ([`box_walk`]).
///
/// Anything below `1e-6` is then snapped to zero and anything above 1 to 1:
/// a coverage weight of `1e-8` is not a selection anybody can see, and
/// snapping it keeps the plane's support exactly the filter's reach, which
/// is what lets a masked run be cropped to it without changing a sample.
pub(crate) fn feather(
    plane: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
    edges: Edges,
    threads: usize,
) {
    if r == 0 || plane.is_empty() || w == 0 || h == 0 {
        return;
    }
    debug_assert_eq!(plane.len(), w * h);
    // `1 / count` for every count a window can have, built once.
    let inv: Vec<f64> = (0..=2 * r + 1)
        .map(|n| if n == 0 { 0.0 } else { 1.0 / n as f64 })
        .collect();
    let mut out = vec![0f32; plane.len()];
    let boxes = FeatherWalk {
        plane,
        w,
        h,
        r,
        edges,
        inv,
    };
    box_walk(&boxes, &mut out, w, w, h, r, 3, threads);
    par::for_each_run(plane, 1, threads, |first, run| {
        run.copy_from_slice(&out[first..first + run.len()]);
    });
}

/// [`feather`]'s three passes for [`box_walk`], in fixed point.
struct FeatherWalk<'a> {
    plane: &'a [f32],
    w: usize,
    h: usize,
    r: usize,
    edges: Edges,
    inv: Vec<f64>,
}

impl FeatherWalk<'_> {
    /// What row `y`'s column sums are divided by.
    fn down(&self, y: usize) -> f64 {
        let ends = (self.edges.top, self.edges.bottom);
        self.inv[tap_count(y, self.h, self.r, ends)]
    }
}

impl BoxPasses for FeatherWalk<'_> {
    type Sample = i32;
    type Sum = i64;

    fn load(&self, y: usize, line: &mut [i32]) {
        for (v, &s) in line.iter_mut().zip(&self.plane[y * self.w..]) {
            *v = to_fixed(s);
        }
    }

    fn along(&self, src: &[i32], dst: &mut [i32]) {
        let (w, r) = (self.w, self.r);
        let ends = (self.edges.left, self.edges.right);
        let mut sum: i64 = src[..=r.min(w - 1)].iter().map(|&v| v as i64).sum();
        for (i, o) in dst.iter_mut().enumerate() {
            if i > 0 {
                // [i - 1 - r, i - 1 + r] becomes [i - r, i + r].
                if i + r < w {
                    sum += src[i + r] as i64;
                }
                if i > r {
                    sum -= src[i - r - 1] as i64;
                }
            }
            *o = divide(sum, self.inv[tap_count(i, w, r, ends)]);
        }
    }

    fn wide(v: i32) -> i64 {
        v as i64
    }

    fn between(&self, y: usize, sums: &[i64], line: &mut [i32]) {
        let inv = self.down(y);
        for (o, &s) in line.iter_mut().zip(sums) {
            *o = divide(s, inv);
        }
    }

    fn last(&self, y: usize, sums: &[i64], out: &mut [f32]) {
        let inv = self.down(y);
        for (v, &s) in out.iter_mut().zip(sums) {
            let f = from_fixed(divide(s, inv));
            *v = if f < 1e-6 {
                0.0
            } else if f > 1.0 {
                1.0
            } else {
                f
            };
        }
    }
}

/// Smooth, as stated on [`crate::color::mask::MaskComponent::smooth`]: the
/// feather's three box passes of radius `s`, taps beyond the buffer left out
/// on every side ([`FeatherEdge::Extend`]: a smooth never makes an edge where
/// the picture stops), then the half level steepened back by `σ√(2π)`.
/// `s = 0` touches no sample.
pub(crate) fn smooth(plane: &mut [f32], w: usize, h: usize, s: usize, threads: usize) {
    if s == 0 || plane.is_empty() {
        return;
    }
    feather(plane, w, h, s, Edges::all(FeatherEdge::Extend), threads);
    let k = (((s * (s + 1)) as f64).sqrt() * (2.0 * std::f64::consts::PI).sqrt()) as f32;
    par::for_each_run(plane, 1, threads, |_, run| {
        for v in run.iter_mut() {
            *v = (0.5 + (*v - 0.5) * k).clamp(0.0, 1.0);
        }
    });
}

/// Contrast, as stated on [`crate::color::mask::MaskComponent::contrast`]:
/// per sample, the ramp about one half made `1 − t` as wide. `t = 0` touches
/// no sample.
pub(crate) fn contrast(plane: &mut [f32], t: f32, threads: usize) {
    if t <= 0.0 {
        return;
    }
    if t >= 1.0 {
        par::for_each_run(plane, 1, threads, |_, run| {
            for v in run.iter_mut() {
                *v = if *v > 0.5 {
                    1.0
                } else if *v < 0.5 {
                    0.0
                } else {
                    0.5
                };
            }
        });
        return;
    }
    let gain = 1.0 / (1.0 - t);
    par::for_each_run(plane, 1, threads, |_, run| {
        for v in run.iter_mut() {
            *v = (0.5 + (*v - 0.5) * gain).clamp(0.0, 1.0);
        }
    });
}

/// `hw[d]` for `d` in `0..=ρ`: the half width of the flat disc of radius `ρ`
/// on row `d` from its centre, the largest `i` with `i² + d² ≤ ρ²`.
pub(crate) fn disc_half_widths(rho: usize) -> Vec<usize> {
    let rr = rho * rho;
    (0..=rho)
        .map(|d| {
            let left = rr - d * d;
            let mut i = (left as f64).sqrt() as usize;
            while i * i > left {
                i -= 1;
            }
            while (i + 1) * (i + 1) <= left {
                i += 1;
            }
            i
        })
        .collect()
}

/// `⌊log2 n⌋` for `n ≥ 1`.
#[inline]
fn floor_log2(n: usize) -> usize {
    (usize::BITS - 1 - n.leading_zeros()) as usize
}

/// The sparse tables of the source rows a run of output rows reads, in a ring
/// of `min(2·reach + 1, h)` slots: level `l` of a row holds the maximum of the `2^l`
/// samples from each `x`, so the maximum of any span is two reads.
struct RowTables {
    w: usize,
    levels: usize,
    slots: usize,
    data: Vec<f32>,
}

impl RowTables {
    /// The table's shape for a `w × h` plane: its slots and levels.
    fn shape(w: usize, h: usize, reach: usize) -> (usize, usize) {
        let taps = 2 * reach + 1;
        (taps.min(h), floor_log2(taps.min(w)) + 1)
    }

    fn new(w: usize, h: usize, reach: usize) -> RowTables {
        let (slots, levels) = RowTables::shape(w, h, reach);
        RowTables {
            w,
            levels,
            slots,
            data: vec![0.0; slots * levels * w],
        }
    }

    fn build(&mut self, row: usize, src: &[f32]) {
        let (w, levels) = (self.w, self.levels);
        let base = (row % self.slots) * levels * w;
        let t = &mut self.data[base..base + levels * w];
        t[..w].copy_from_slice(src);
        for l in 1..levels {
            let half = 1 << (l - 1);
            let (lower, upper) = t.split_at_mut(l * w);
            let prev = &lower[(l - 1) * w..];
            for (x, o) in upper[..w + 1 - (1 << l)].iter_mut().enumerate() {
                *o = prev[x].max(prev[x + half]);
            }
        }
    }

    /// `acc[x] = max(acc[x], max of row over [x − hw, x + hw])`, clipped to
    /// the row.
    fn fold(&self, row: usize, hw: usize, acc: &mut [f32]) {
        let (w, levels) = (self.w, self.levels);
        let t = &self.data[(row % self.slots) * levels * w..][..levels * w];
        let span = |lo: usize, hi: usize| {
            let l = floor_log2(hi - lo + 1);
            let lv = &t[l * w..];
            lv[lo].max(lv[hi + 1 - (1 << l)])
        };
        if 2 * hw + 1 > w {
            for (x, a) in acc.iter_mut().enumerate() {
                *a = a.max(span(x.saturating_sub(hw), (x + hw).min(w - 1)));
            }
            return;
        }
        for (x, a) in acc[..hw].iter_mut().enumerate() {
            *a = a.max(span(0, x + hw));
        }
        // The middle, where the span is whole: one level, two shifted reads.
        let l = floor_log2(2 * hw + 1);
        let lv = &t[l * w..(l + 1) * w];
        let (left, right) = (&lv[..w - 2 * hw], &lv[2 * hw + 1 - (1 << l)..]);
        for ((a, &p), &q) in acc[hw..w - hw].iter_mut().zip(left).zip(right) {
            *a = a.max(p.max(q));
        }
        for (x, a) in acc.iter_mut().enumerate().skip(w - hw) {
            *a = a.max(span(x - hw, w - 1));
        }
    }
}

/// The least rows a run of Shift Edge takes: enough that the runs' tables
/// stay within [`RUN_SCRATCH_BYTES`] together (512 MiB holds six runs of a
/// 24 MP frame at the widest shift), and that a run builds few rows another
/// run builds too.
fn shift_run_rows(w: usize, h: usize, reach: usize) -> usize {
    let (slots, levels) = RowTables::shape(w, h, reach);
    let table = slots
        .saturating_mul(levels)
        .saturating_mul(w)
        .saturating_mul(std::mem::size_of::<f32>());
    let runs = (RUN_SCRATCH_BYTES / table).max(1);
    par::min_rows(w).max(h.div_ceil(runs))
}

/// Shift Edge, as stated on [`crate::color::mask::MaskComponent::shift`]:
/// `d = n + f` pixels, outward when `grow`. The maximum (or minimum) over the
/// disc of radius `n`, blended by `f` with the one of radius `n + 1`; a disc
/// is its rows' spans, each two reads of its source row's sparse table. Taps
/// beyond the buffer are left out, and every step is exact, so a run of rows
/// is the same on any thread and in any window holding the reach. `d = 0`
/// touches no sample.
pub(crate) fn shift(
    plane: &mut [f32],
    w: usize,
    h: usize,
    n: usize,
    f: f32,
    grow: bool,
    threads: usize,
) {
    if (n == 0 && f <= 0.0) || plane.is_empty() || w == 0 || h == 0 {
        return;
    }
    debug_assert_eq!(plane.len(), w * h);
    let negate = |p: &mut [f32]| {
        par::for_each_run(p, 1, threads, |_, run| {
            run.iter_mut().for_each(|v| *v = -*v)
        })
    };
    // A minimum is the maximum of the negated plane, negated back: exact.
    if !grow {
        negate(plane);
    }
    let a = disc_half_widths(n);
    let b = (f > 0.0).then(|| disc_half_widths(n + 1));
    let reach = if b.is_some() { n + 1 } else { n };
    let mut out = vec![0f32; w * h];
    let src: &[f32] = plane;
    par::for_each_run_min(
        &mut out,
        w,
        shift_run_rows(w, h, reach),
        &crate::par::Threads::Scoped(threads as u32),
        |y0, rows| {
            let count = rows.len() / w;
            if count == 0 {
                return;
            }
            let mut tables = RowTables::new(w, h, reach);
            let mut next = y0.saturating_sub(reach);
            let mut acc_a = vec![0f32; w];
            let mut acc_b = vec![0f32; if b.is_some() { w } else { 0 }];
            for (yi, out_row) in rows.chunks_exact_mut(w).enumerate() {
                let y = y0 + yi;
                while next <= (y + reach).min(h - 1) {
                    tables.build(next, &src[next * w..][..w]);
                    next += 1;
                }
                acc_a.fill(f32::NEG_INFINITY);
                acc_b.fill(f32::NEG_INFINITY);
                for r in y.saturating_sub(reach)..=(y + reach).min(h - 1) {
                    let d = r.abs_diff(y);
                    if d <= n {
                        tables.fold(r, a[d], &mut acc_a);
                    }
                    if let Some(b) = &b {
                        tables.fold(r, b[d], &mut acc_b);
                    }
                }
                if b.is_some() {
                    // `p + f(q − p)`, not `(1 − f)p + fq`: where the two discs
                    // agree (inside the selection, outside it) it is `p` exactly.
                    for ((o, &p), &q) in out_row.iter_mut().zip(&acc_a).zip(&acc_b) {
                        *o = p + f * (q - p);
                    }
                } else {
                    out_row.copy_from_slice(&acc_a);
                }
            }
        },
    );
    plane.copy_from_slice(&out);
    if !grow {
        negate(plane);
    }
}

/// Grow / shrink, as stated on [`crate::color::mask::MaskEdge::grow`]: the
/// maximum (dilate) or minimum (erode) over the square of half-side `r`. A
/// square dilation by `r` is `r` repeated 3×3 dilations composed, and a
/// 2-D square max-filter separates into a horizontal and a vertical
/// sliding-window pass, so this is one pass each way at any `r` and the
/// result is that composition to the bit (`max`/`min` are exact and
/// associative, so the split and the thread count cannot change a sample).
///
/// `edges` is the feather's rule resolved for the window: a side where
/// erosion meets its counter sees taps outside the buffer count as `0`
/// (outside the frame is unselected); a side where the buffer stops but
/// the picture goes on leaves those taps out. Dilation leaves taps out on
/// every side (a `0` tap never wins a maximum over a coverage plane).
/// `r = 0` touches no sample.
pub(crate) fn grow(
    plane: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
    dilate: bool,
    edges: Edges,
    threads: usize,
) {
    if r == 0 || plane.is_empty() || w == 0 || h == 0 {
        return;
    }
    debug_assert_eq!(plane.len(), w * h);
    let pass = |lo: FeatherEdge, hi: FeatherEdge| {
        move || {
            let mut dq = Vec::new();
            move |src: &[f32], dst: &mut [f32]| {
                let (zl, zh) = (lo == FeatherEdge::Zero, hi == FeatherEdge::Zero);
                slide(src, dst, r, dilate, zl, zh, &mut dq);
            }
        }
    };
    filter_separably(
        plane,
        w,
        h,
        threads,
        pass(edges.left, edges.right),
        pass(edges.top, edges.bottom),
    );
}

/// One sliding-window max (or min) of half-width `r` over a line: `out[i]`
/// is the extreme of `src` over `[i − r, i + r]` clipped to the line, with
/// a `0` tap counting where the line's end is a zero side and `i` is within
/// `r` of it (erosion at the frame's edge). A monotone deque: each tap
/// enters and leaves once. `dq` is scratch.
fn slide(
    src: &[f32],
    out: &mut [f32],
    r: usize,
    dilate: bool,
    zero_lo: bool,
    zero_hi: bool,
    dq: &mut Vec<usize>,
) {
    let n = src.len();
    debug_assert_eq!(out.len(), n);
    let better = |a: f32, b: f32| if dilate { b > a } else { b < a };
    dq.clear();
    let mut head = 0usize; // dq[head..] is the deque; dq.len() its back.
    let mut next = 0usize;
    for (i, o) in out.iter_mut().enumerate() {
        let hi = (i + r).min(n - 1);
        while next <= hi {
            while dq.len() > head && better(src[dq[dq.len() - 1]], src[next]) {
                dq.pop();
            }
            dq.push(next);
            next += 1;
        }
        while dq[head] < i.saturating_sub(r) {
            head += 1;
        }
        let mut v = src[dq[head]];
        if !dilate && ((zero_lo && i < r) || (zero_hi && i + r >= n)) {
            v = 0.0;
        }
        *o = v;
    }
}

/// How many taps a box of radius `r` at `i` on a line of `len` averages: all
/// `2r + 1` where the line's ends are `Zero` (the taps beyond count, as
/// zeros), only those on the line where they are `Extend`.
#[inline]
fn tap_count(i: usize, len: usize, r: usize, ends: (FeatherEdge, FeatherEdge)) -> usize {
    let mut n = 2 * r + 1;
    if ends.0 == FeatherEdge::Extend {
        n -= r.saturating_sub(i);
    }
    if ends.1 == FeatherEdge::Extend {
        n -= (i + r).saturating_sub(len - 1);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::mask::{Contour, Point};

    fn poly(points: &[(f32, f32)], fill_rule: FillRule) -> Polygon {
        Polygon {
            contours: vec![Contour {
                points: points.iter().map(|&(x, y)| Point { x, y }).collect(),
            }],
            fill_rule,
        }
    }

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<(f32, f32)> {
        vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    }

    fn run(p: &Polygon, w: u32, h: u32) -> Vec<f32> {
        let mut out = vec![0f32; (w * h) as usize];
        rasterise(p, &Window::full(w, h), &mut out, 1);
        out
    }

    fn window(fw: u32, fh: u32, x: u32, y: u32, w: u32, h: u32) -> Window {
        Window {
            frame_width: fw,
            frame_height: fh,
            x,
            y,
            width: w,
            height: h,
        }
    }

    /// The single top-down sweep this module used before it was windowed and
    /// threaded, kept verbatim as the reference the new one must equal to the
    /// bit.
    fn reference_rasterise(polygon: &Polygon, width: u32, height: u32) -> Vec<f32> {
        let (w, h) = (width as usize, height as usize);
        let mut out = vec![0f32; w * h];
        let mut starting_at: Vec<Vec<Edge>> = (0..h).map(|_| Vec::new()).collect();
        for contour in &polygon.contours {
            let n = contour.points.len();
            for i in 0..n {
                let a = contour.points[i];
                let b = contour.points[(i + 1) % n];
                let (ax, ay) = (a.x * width as f32, a.y * height as f32);
                let (bx, by) = (b.x * width as f32, b.y * height as f32);
                if ay == by {
                    continue;
                }
                let (y_lo, y_hi, x_at_y_lo, dir) = if ay < by {
                    (ay, by, ax, 1)
                } else {
                    (by, ay, bx, -1)
                };
                let dx_dy = (bx - ax) / (by - ay);
                let row = (y_lo.floor() as isize).clamp(0, h as isize - 1) as usize;
                starting_at[row].push(Edge {
                    y_lo,
                    y_hi,
                    x_at_y_lo,
                    dx_dy,
                    dir,
                });
            }
        }
        let weight = 1.0 / SUBSAMPLES as f32;
        let mut active: Vec<Edge> = Vec::new();
        let mut crossings: Vec<(f32, i32)> = Vec::new();
        for y in 0..h {
            active.append(&mut starting_at[y]);
            let row_top = y as f32;
            active.retain(|e| e.y_hi > row_top);
            if active.is_empty() {
                continue;
            }
            let row = &mut out[y * w..(y + 1) * w];
            for k in 0..SUBSAMPLES {
                let ys = row_top + (k as f32 + 0.5) * weight;
                crossings.clear();
                for e in &active {
                    if e.y_lo <= ys && ys < e.y_hi {
                        crossings.push((e.x_at_y_lo + (ys - e.y_lo) * e.dx_dy, e.dir));
                    }
                }
                if crossings.len() < 2 {
                    continue;
                }
                insertion_sort_by_x(&mut crossings);
                let mut winding = 0i32;
                let mut span_start = 0f32;
                let mut inside = false;
                for &(x, dir) in crossings.iter() {
                    winding += match polygon.fill_rule {
                        FillRule::NonZero => dir,
                        FillRule::EvenOdd => 1,
                    };
                    let now_inside = match polygon.fill_rule {
                        FillRule::NonZero => winding != 0,
                        FillRule::EvenOdd => winding % 2 != 0,
                    };
                    if now_inside && !inside {
                        span_start = x;
                    } else if !now_inside && inside {
                        reference_add_span(row, span_start, x, weight);
                    }
                    inside = now_inside;
                }
            }
        }
        for v in out.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
        out
    }

    fn reference_add_span(row: &mut [f32], xa: f32, xb: f32, weight: f32) {
        let w = row.len() as f32;
        let xa = xa.max(0.0);
        let xb = xb.min(w);
        if xb <= xa {
            return;
        }
        let len = row.len();
        let ia = xa.floor() as usize;
        let ib = xb.floor() as usize;
        if ia >= len {
            return;
        }
        if ia == ib {
            row[ia] += (xb - xa) * weight;
            return;
        }
        row[ia] += ((ia + 1) as f32 - xa) * weight;
        for v in row.iter_mut().take(ib.min(len)).skip(ia + 1) {
            *v += weight;
        }
        if ib < len {
            row[ib] += (xb - ib as f32) * weight;
        }
    }

    /// A horizontal pass, `src` into `dst`, cut into runs of whole pixels. A run
    /// may start or end mid-row; each row piece starts its own sum.
    fn pass_rows(
        src: &[i32],
        dst: &mut [i32],
        w: usize,
        r: usize,
        ends: (FeatherEdge, FeatherEdge),
        inv: &[f64],
        threads: usize,
    ) {
        par::for_each_run(dst, 1, threads, |first, run| {
            let end = first + run.len();
            let mut p = first;
            while p < end {
                let (y, xa) = (p / w, p % w);
                let xb = (xa + (end - p)).min(w);
                let line = &src[y * w..(y + 1) * w];
                let out = &mut run[p - first..p - first + (xb - xa)];
                let mut sum: i64 = line[xa.saturating_sub(r)..=(xa + r).min(w - 1)]
                    .iter()
                    .map(|&v| v as i64)
                    .sum();
                for (i, o) in (xa..xb).zip(out.iter_mut()) {
                    if i > xa {
                        // [i - 1 - r, i - 1 + r] becomes [i - r, i + r].
                        if i + r < w {
                            sum += line[i + r] as i64;
                        }
                        if i > r {
                            sum -= line[i - r - 1] as i64;
                        }
                    }
                    *o = divide(sum, inv[tap_count(i, w, r, ends)]);
                }
                p += xb - xa;
            }
        });
    }

    /// A vertical pass, `src` into `dst`, cut into runs of whole pixels and swept
    /// row by row: each run keeps one sum per column, started where the run
    /// starts and slid down it.
    #[expect(clippy::too_many_arguments)]
    fn pass_columns(
        src: &[i32],
        dst: &mut [i32],
        w: usize,
        h: usize,
        r: usize,
        ends: (FeatherEdge, FeatherEdge),
        inv: &[f64],
        threads: usize,
    ) {
        par::for_each_run(dst, 1, threads, |first, run| {
            let end = first + run.len();
            let (y0, y1) = (first / w, (end - 1) / w);
            // The columns this run writes in any row.
            let (c0, c1) = if y0 == y1 {
                (first % w, (end - 1) % w + 1)
            } else {
                (0, w)
            };
            let mut sums = vec![0i64; w];
            for k in y0.saturating_sub(r)..=(y0 + r).min(h - 1) {
                let row = &src[k * w..(k + 1) * w];
                for x in c0..c1 {
                    sums[x] += row[x] as i64;
                }
            }
            for y in y0..=y1 {
                if y > y0 {
                    if y + r < h {
                        let row = &src[(y + r) * w..(y + r + 1) * w];
                        for x in c0..c1 {
                            sums[x] += row[x] as i64;
                        }
                    }
                    if y > r {
                        let row = &src[(y - r - 1) * w..(y - r) * w];
                        for x in c0..c1 {
                            sums[x] -= row[x] as i64;
                        }
                    }
                }
                let inv = inv[tap_count(y, h, r, ends)];
                let xa = if y == y0 { first % w } else { 0 };
                let xb = if y == y1 { (end - 1) % w + 1 } else { w };
                let out = &mut run[y * w + xa - first..y * w + xb - first];
                for (o, &s) in out.iter_mut().zip(&sums[xa..xb]) {
                    *o = divide(s, inv);
                }
            }
        });
    }

    /// [`feather`] as it was, a whole plane a pass.
    fn feather_planes(plane: &mut [f32], w: usize, h: usize, r: usize, edges: Edges) {
        let mut a: Vec<i32> = plane.iter().map(|&s| to_fixed(s)).collect();
        let mut b = vec![0i32; plane.len()];
        let inv: Vec<f64> = (0..=2 * r + 1)
            .map(|n| if n == 0 { 0.0 } else { 1.0 / n as f64 })
            .collect();
        for _ in 0..3 {
            pass_rows(&a, &mut b, w, r, (edges.left, edges.right), &inv, 1);
            pass_columns(&b, &mut a, w, h, r, (edges.top, edges.bottom), &inv, 1);
        }
        for (v, &s) in plane.iter_mut().zip(&a) {
            let f = from_fixed(s);
            *v = if f < 1e-6 {
                0.0
            } else if f > 1.0 {
                1.0
            } else {
                f
            };
        }
    }

    /// The running-`f32`-sum box filter the feather used before it summed in
    /// fixed point, kept as the reference it must stay within a millionth of.
    fn reference_box_blur_3(plane: &mut [f32], w: usize, h: usize, r: usize, edge: FeatherEdge) {
        let mut tmp = vec![0f32; plane.len()];
        let pass = |src: &[f32], dst: &mut [f32], horizontal: bool| {
            let window = (2 * r + 1) as f32;
            let (lines, len, stride, step) = if horizontal {
                (h, w, w, 1)
            } else {
                (w, h, 1, w)
            };
            for line in 0..lines {
                let base = line * stride;
                let at = |i: usize| base + i * step;
                let mut sum: f32 = (0..=r.min(len.saturating_sub(1))).map(|i| src[at(i)]).sum();
                for i in 0..len {
                    let divisor = match edge {
                        FeatherEdge::Zero => window,
                        FeatherEdge::Extend => {
                            let lo = i.saturating_sub(r);
                            let hi = (i + r).min(len - 1);
                            (hi - lo + 1) as f32
                        }
                    };
                    dst[at(i)] = sum / divisor;
                    if i + r + 1 < len {
                        sum += src[at(i + r + 1)];
                    }
                    if i >= r {
                        sum -= src[at(i - r)];
                    }
                }
            }
        };
        for _ in 0..3 {
            pass(plane, &mut tmp, true);
            pass(&tmp, plane, false);
        }
        for v in plane.iter_mut() {
            if *v < 1e-6 {
                *v = 0.0;
            } else if *v > 1.0 {
                *v = 1.0;
            }
        }
    }

    /// Shapes that exercise ties, holes, self-overlap, slivers and edges that
    /// begin above one run and end below it.
    fn awkward_polygons() -> Vec<Polygon> {
        let mut star = Vec::new();
        for k in 0..5 {
            let angle = (-90.0 + (k as f32) * 144.0).to_radians();
            star.push((0.5 + 0.45 * angle.cos(), 0.5 + 0.45 * angle.sin()));
        }
        let ring = Polygon {
            contours: vec![
                Contour {
                    points: rect(0.05, 0.1, 0.93, 0.87)
                        .iter()
                        .map(|&(x, y)| Point { x, y })
                        .collect(),
                },
                Contour {
                    points: vec![
                        Point { x: 0.31, y: 0.33 },
                        Point { x: 0.3, y: 0.71 },
                        Point { x: 0.77, y: 0.69 },
                        Point { x: 0.71, y: 0.3 },
                    ],
                },
            ],
            fill_rule: FillRule::NonZero,
        };
        vec![
            poly(&star, FillRule::NonZero),
            poly(&star, FillRule::EvenOdd),
            ring,
            poly(&[(0.0, 0.0), (1.0, 0.13), (0.37, 1.0)], FillRule::NonZero),
            poly(&rect(0.0, 0.0, 0.0031, 1.0), FillRule::NonZero),
            poly(
                &[(0.13, 0.11), (0.81, 0.2), (0.7, 0.9), (0.2, 0.62)],
                FillRule::EvenOdd,
            ),
        ]
    }

    /// Shift Edge's runs share a byte budget for their row tables, however
    /// many threads the caller states, and give the same bits.
    #[test]
    fn shift_tables_stay_within_their_budget_at_any_thread_count() {
        for (w, h, reach) in [(12_000, 8_000, 400), (6000, 4000, 200), (100, 50, 2)] {
            let (slots, levels) = RowTables::shape(w, h, reach);
            let table = slots * levels * w * 4;
            let runs = (h / shift_run_rows(w, h, reach)).max(1);
            assert!(
                runs == 1 || runs * table <= RUN_SCRATCH_BYTES,
                "{w}x{h} at {reach}: {runs} runs of {table} bytes"
            );
        }
        // A disc taller than the plane holds the plane's rows, no more.
        assert_eq!(RowTables::shape(9, 4, 100).0, 4);
        let (w, h) = (64usize, 24usize);
        let plane: Vec<f32> = (0..w * h).map(|i| (i * 31 % 101) as f32 / 100.0).collect();
        let run = |threads| {
            let mut p = plane.clone();
            shift(&mut p, w, h, 40, 0.25, true, threads);
            p
        };
        assert_eq!(run(1), run(64));
    }

    #[test]
    fn the_rasteriser_is_bit_identical_to_the_single_sweep_it_replaced() {
        // Big enough that eight threads really do get eight runs, and odd
        // enough that the runs start mid-row.
        let (w, h) = (257u32, 263u32);
        for (n, p) in awkward_polygons().iter().enumerate() {
            let reference = reference_rasterise(p, w, h);
            for threads in [1, 2, 3, 8] {
                let mut out = vec![0f32; (w * h) as usize];
                rasterise(p, &Window::full(w, h), &mut out, threads);
                for (i, (a, b)) in out.iter().zip(reference.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "polygon {n}, {threads} thread(s): pixel {i} is {a}, was {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_window_rasterises_to_exactly_that_rectangle_of_the_frame() {
        let (fw, fh) = (240u32, 180u32);
        for p in awkward_polygons() {
            let full = reference_rasterise(&p, fw, fh);
            for (x, y, w, h) in [
                (0, 0, 240, 180),
                (17, 23, 101, 67),
                (139, 0, 101, 180),
                (0, 90, 60, 90),
            ] {
                let win = window(fw, fh, x, y, w, h);
                for threads in [1, 4] {
                    let mut out = vec![0f32; (w * h) as usize];
                    rasterise(&p, &win, &mut out, threads);
                    for yy in 0..h as usize {
                        for xx in 0..w as usize {
                            let a = out[yy * w as usize + xx];
                            let b = full[(y as usize + yy) * fw as usize + x as usize + xx];
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "({xx}, {yy}) of the window at {x},{y}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Degenerate planes, two cut into runs, radii past them, infinities (the
    /// fixed point saturates them) and both edge rules, mixed by side.
    #[test]
    fn the_feather_walk_is_its_plane_at_a_time_form() {
        use FeatherEdge::{Extend, Zero};
        let mixed = Edges {
            left: Zero,
            right: Extend,
            top: Extend,
            bottom: Zero,
        };
        for (w, h) in [
            (1usize, 1usize),
            (1, 40),
            (40, 1),
            (7, 5),
            (1, 40_000),
            (211, 397),
        ] {
            let mut src: Vec<f32> = (0..w * h).map(|i| (i * 31 % 101) as f32 / 100.0).collect();
            src[0] = f32::INFINITY;
            src[w * h / 2] = f32::NEG_INFINITY;
            for r in [1usize, 4, 60, 500] {
                for edges in [Edges::all(Zero), Edges::all(Extend), mixed] {
                    let mut want = src.clone();
                    feather_planes(&mut want, w, h, r, edges);
                    for threads in [1, 3, 8] {
                        let mut got = src.clone();
                        feather(&mut got, w, h, r, edges, threads);
                        let same = got
                            .iter()
                            .zip(&want)
                            .all(|(a, b)| a.to_bits() == b.to_bits());
                        assert!(same, "{w}x{h} r {r} {edges:?} threads {threads}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_fixed_point_feather_is_the_float_one_to_within_a_millionth() {
        let (w, h) = (211usize, 157usize);
        for p in awkward_polygons() {
            for edge in [FeatherEdge::Zero, FeatherEdge::Extend] {
                let plane = run(&p, w as u32, h as u32);
                let mut exact = plane.clone();
                let mut float = plane;
                box_blur_3(&mut exact, w, h, 7, edge);
                reference_box_blur_3(&mut float, w, h, 7, edge);
                for (i, (a, b)) in exact.iter().zip(float.iter()).enumerate() {
                    // Either side of the 1e-6 snap one of them may have been
                    // taken to zero; that is the snap, not a difference.
                    let close = (a - b).abs() < 1e-6 || a.max(*b) < 2e-6;
                    assert!(close, "{edge:?} sample {i}: {a} against {b}");
                }
            }
        }
    }

    #[test]
    fn the_feather_does_not_depend_on_the_thread_count() {
        let (w, h) = (263usize, 251usize);
        for p in awkward_polygons() {
            let plane = run(&p, w as u32, h as u32);
            let mut one = plane.clone();
            feather(&mut one, w, h, 9, Edges::all(FeatherEdge::Zero), 1);
            for threads in [2, 5, 16] {
                let mut many = plane.clone();
                feather(&mut many, w, h, 9, Edges::all(FeatherEdge::Zero), threads);
                assert!(
                    one.iter()
                        .zip(many.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{threads} threads changed a sample"
                );
            }
        }
    }

    /// The property a region render rests on: inside a window, further than
    /// the feather's reach from any edge the window does not share with the
    /// frame, every sample is the whole frame's, to the bit.
    #[test]
    fn a_windowed_feather_equals_the_frames_beyond_its_reach() {
        let (fw, fh) = (240usize, 200usize);
        let r = 4;
        let reach = 3 * r;
        for p in awkward_polygons() {
            for edge in [FeatherEdge::Zero, FeatherEdge::Extend] {
                let mut full = run(&p, fw as u32, fh as u32);
                feather(&mut full, fw, fh, r, Edges::all(edge), 3);
                for (x, y, w, h) in [
                    (30usize, 40usize, 120usize, 90usize),
                    (0, 0, 100, 200),
                    (140, 110, 100, 90),
                ] {
                    let win = window(fw as u32, fh as u32, x as u32, y as u32, w as u32, h as u32);
                    let mut part = vec![0f32; w * h];
                    rasterise(&p, &win, &mut part, 2);
                    feather(&mut part, w, h, r, Edges::of(&win, edge), 2);
                    // Stay `reach` away from the sides that are not the frame's.
                    let x_lo = if x == 0 { 0 } else { reach };
                    let y_lo = if y == 0 { 0 } else { reach };
                    let x_hi = if x + w == fw { w } else { w - reach };
                    let y_hi = if y + h == fh { h } else { h - reach };
                    for yy in y_lo..y_hi {
                        for xx in x_lo..x_hi {
                            let a = part[yy * w + xx];
                            let b = full[(y + yy) * fw + x + xx];
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "{edge:?}: ({xx}, {yy}) of the window at {x},{y}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_full_frame_rectangle_covers_every_pixel_exactly() {
        let out = run(&poly(&rect(0.0, 0.0, 1.0, 1.0), FillRule::NonZero), 37, 23);
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, 1.0, "pixel {i} is {v}, not fully covered");
        }
    }

    #[test]
    fn a_pixel_aligned_half_covers_exactly_half() {
        let out = run(
            &poly(&rect(0.0, 0.0, 0.5, 1.0), FillRule::NonZero),
            100,
            100,
        );
        let sum: f32 = out.iter().sum();
        assert_eq!(sum, 5000.0, "a pixel-aligned edge must be exact");
        // And it is a hard edge, not a ramp.
        assert_eq!(out[49], 1.0);
        assert_eq!(out[50], 0.0);
    }

    #[test]
    fn the_coverage_of_a_sliver_is_its_exact_area() {
        // 0.004 of 100 pixels is 0.4 of the first pixel — exact in x.
        let out = run(
            &poly(&rect(0.0, 0.0, 0.004, 1.0), FillRule::NonZero),
            100,
            100,
        );
        for y in 0..100 {
            assert!(
                (out[y * 100] - 0.4).abs() < 1e-6,
                "row {y} first pixel is {}",
                out[y * 100]
            );
            assert_eq!(out[y * 100 + 1], 0.0);
        }
    }

    #[test]
    fn a_diagonal_half_plane_sums_to_half_within_the_stated_bound() {
        let out = run(
            &poly(&[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], FillRule::NonZero),
            256,
            256,
        );
        let sum: f32 = out.iter().sum();
        let exact = 256.0 * 256.0 / 2.0;
        // 256 edge pixels, each within 1/32 of the truth.
        assert!(
            (sum - exact).abs() < 8.0,
            "a triangle of exactly {exact} covered pixels measured {sum}"
        );
    }

    #[test]
    fn the_two_fill_rules_differ_on_a_self_overlapping_star() {
        // A pentagram: every second vertex of a regular pentagon, so the
        // centre has winding 2 — inside under non-zero, outside under even-odd.
        let mut points = Vec::new();
        for k in 0..5 {
            let angle = (-90.0 + (k as f32) * 144.0).to_radians();
            points.push((0.5 + 0.4 * angle.cos(), 0.5 + 0.4 * angle.sin()));
        }
        let centre = 64 * 128 + 64;
        let nonzero = run(&poly(&points, FillRule::NonZero), 128, 128);
        let evenodd = run(&poly(&points, FillRule::EvenOdd), 128, 128);
        assert_eq!(nonzero[centre], 1.0, "non-zero fills the star's middle");
        assert_eq!(evenodd[centre], 0.0, "even-odd leaves it hollow");
        // A point on an arm is inside under both.
        let arm = 20 * 128 + 64;
        assert_eq!(nonzero[arm], 1.0);
        assert_eq!(evenodd[arm], 1.0);
    }

    #[test]
    fn an_inner_contour_is_a_hole_by_its_winding_under_non_zero_and_always_under_even_odd() {
        let outer = Contour {
            points: rect(0.1, 0.1, 0.9, 0.9)
                .iter()
                .map(|&(x, y)| Point { x, y })
                .collect(),
        };
        let counter_wound = Contour {
            points: vec![
                Point { x: 0.3, y: 0.3 },
                Point { x: 0.3, y: 0.7 },
                Point { x: 0.7, y: 0.7 },
                Point { x: 0.7, y: 0.3 },
            ],
        };
        let same_wound = Contour {
            points: rect(0.3, 0.3, 0.7, 0.7)
                .iter()
                .map(|&(x, y)| Point { x, y })
                .collect(),
        };
        let centre = 64 * 128 + 64;
        let between = 64 * 128 + 25; // inside the outer, outside the inner

        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let p = Polygon {
                contours: vec![outer.clone(), counter_wound.clone()],
                fill_rule: rule,
            };
            let out = run(&p, 128, 128);
            assert_eq!(
                out[centre], 0.0,
                "{rule:?}: a counter-wound inner is a hole"
            );
            assert_eq!(out[between], 1.0, "{rule:?}: the ring is filled");
        }

        let p = Polygon {
            contours: vec![outer.clone(), same_wound.clone()],
            fill_rule: FillRule::NonZero,
        };
        assert_eq!(
            run(&p, 128, 128)[centre],
            1.0,
            "non-zero fills a same-wound inner contour"
        );
        let p = Polygon {
            contours: vec![outer, same_wound],
            fill_rule: FillRule::EvenOdd,
        };
        assert_eq!(
            run(&p, 128, 128)[centre],
            0.0,
            "even-odd makes any inner contour a hole"
        );
    }

    #[test]
    fn the_same_polygon_selects_the_same_fraction_at_any_resolution() {
        let p = poly(
            &[(0.13, 0.11), (0.81, 0.2), (0.7, 0.9), (0.2, 0.62)],
            FillRule::NonZero,
        );
        let small = run(&p, 64, 64);
        let large = run(&p, 512, 512);
        let fraction = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let (a, b) = (fraction(&small), fraction(&large));
        assert!(
            (a - b).abs() < 1e-3,
            "64x64 selects {a} of the frame, 512x512 selects {b}"
        );
    }

    #[test]
    fn a_non_square_frame_scales_the_axes_independently() {
        // The unit square is the frame, not a square region of it: half the
        // width is half the width whatever the aspect.
        let out = run(&poly(&rect(0.0, 0.0, 0.5, 1.0), FillRule::NonZero), 200, 50);
        assert_eq!(out.iter().sum::<f32>(), 200.0 * 50.0 / 2.0);
    }

    #[test]
    fn an_extend_edge_keeps_a_full_frame_plane_solid_and_a_zero_edge_does_not() {
        let (w, h) = (64, 64);
        let mut extend = vec![1f32; w * h];
        box_blur_3(&mut extend, w, h, 6, FeatherEdge::Extend);
        for (i, v) in extend.iter().enumerate() {
            assert!(
                (v - 1.0).abs() < 1e-5,
                "sample {i} fell to {v}; Extend must leave a solid plane solid"
            );
        }

        let mut zero = vec![1f32; w * h];
        box_blur_3(&mut zero, w, h, 6, FeatherEdge::Zero);
        assert!(zero[0] < 0.5, "Zero fades the corner out, got {}", zero[0]);
        assert!(
            (zero[32 * w + 32] - 1.0).abs() < 1e-5,
            "but leaves the middle alone"
        );
    }

    /// The repeated-3×3 morphology the separable `grow` must equal.
    fn reference_grow(plane: &[f32], w: usize, h: usize, r: usize, dilate: bool) -> Vec<f32> {
        let mut cur = plane.to_vec();
        for _ in 0..r {
            let mut next = vec![0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let mut acc = if dilate {
                        f32::NEG_INFINITY
                    } else {
                        f32::INFINITY
                    };
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            let (nx, ny) = (x as isize + dx, y as isize + dy);
                            let v = if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                                if dilate { None } else { Some(0.0) }
                            } else {
                                Some(cur[ny as usize * w + nx as usize])
                            };
                            if let Some(v) = v {
                                acc = if dilate { acc.max(v) } else { acc.min(v) };
                            }
                        }
                    }
                    next[y * w + x] = acc;
                }
            }
            cur = next;
        }
        cur
    }

    #[test]
    fn grow_is_the_repeated_3x3_square_at_any_thread_count() {
        let (w, h) = (37usize, 29usize);
        let mut plane = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                plane[y * w + x] = ((x * 11 + y * 7) % 13) as f32 / 12.0;
            }
        }
        // One hard square in the middle, plus the graded ground.
        for y in 10..19 {
            for x in 12..25 {
                plane[y * w + x] = 1.0;
            }
        }
        for dilate in [true, false] {
            for r in [1usize, 2, 5] {
                let want = reference_grow(&plane, w, h, r, dilate);
                let mut one = plane.clone();
                grow(&mut one, w, h, r, dilate, Edges::all(FeatherEdge::Zero), 1);
                assert_eq!(one, want, "dilate={dilate} r={r}");
                for threads in [3, 8] {
                    let mut many = plane.clone();
                    grow(
                        &mut many,
                        w,
                        h,
                        r,
                        dilate,
                        Edges::all(FeatherEdge::Zero),
                        threads,
                    );
                    assert_eq!(many, want, "dilate={dilate} r={r} threads={threads}");
                }
            }
        }
        // Square metric: the corner pixel diagonally r away is taken in,
        // the one r+1 along the diagonal is not (a disc would refuse both).
        let (w, h) = (31usize, 31usize);
        let mut plane = vec![0f32; w * h];
        plane[15 * w + 15] = 1.0;
        let mut grown = plane.clone();
        grow(&mut grown, w, h, 3, true, Edges::all(FeatherEdge::Zero), 2);
        assert_eq!(
            grown[18 * w + 18],
            1.0,
            "3 along the diagonal: square takes it"
        );
        assert_eq!(grown[19 * w + 19], 0.0, "4 along the diagonal: outside");
        assert_eq!(grown[18 * w + 15], 1.0);
        // Erosion at the frame's edge: outside counts as 0, so a full plane
        // loses a border of r; the centre stays.
        let mut full = vec![1f32; w * h];
        grow(&mut full, w, h, 4, false, Edges::all(FeatherEdge::Zero), 2);
        assert_eq!(full[0], 0.0);
        assert_eq!(
            full[3 * w + 15],
            0.0,
            "3 from the top edge is inside the border"
        );
        assert_eq!(full[4 * w + 15], 1.0, "4 from the top edge survives");
        assert_eq!(full[15 * w + 15], 1.0);
        // r = 0 touches no sample.
        let mut same = plane.clone();
        grow(&mut same, w, h, 0, true, Edges::all(FeatherEdge::Zero), 4);
        assert_eq!(same, plane);
    }

    #[test]
    fn blurring_a_mask_conserves_its_total_weight_away_from_the_border() {
        let (w, h) = (64, 64);
        let mut plane = vec![0f32; w * h];
        // A 40×40 block: its centre is 20 px from the block's edge, beyond the
        // 12 px support of three radius-4 passes, and the block's edge is 12 px
        // from the frame, so nothing spills off it.
        for y in 12..52 {
            for x in 12..52 {
                plane[y * w + x] = 1.0;
            }
        }
        let before: f32 = plane.iter().sum();
        box_blur_3(&mut plane, w, h, 4, FeatherEdge::Zero);
        let after: f32 = plane.iter().sum();
        assert!((before - after).abs() < 1e-2, "{before} became {after}");
        assert!(plane[32 * w + 32] > 0.999, "the centre stays selected");
        assert!(
            plane[8 * w + 32] > 0.0 && plane[8 * w + 32] < 0.5,
            "the edge feathers"
        );
        assert!(plane[0].abs() < 1e-4, "far away stays unselected");
    }
}
