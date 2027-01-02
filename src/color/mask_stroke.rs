//! Brush strokes as vectors (E36): [`BrushStrokes`] placed in a frame's
//! pixels and rasterised over any window of it. The maths is stated on
//! [`BrushStrokes`]; this module is the code for it.
//!
//! Each value is a function of the pixel's position alone, in `f64`, so a
//! window gets exactly the frame's values and any split into runs of rows
//! the same values. Segments are binned into [`TILE`]-pixel tiles of the
//! frame's grid: a pixel reads only the segments whose box (grown by their
//! larger radius) reaches its tile. A segment outside that box gives `0` at
//! the pixel, and `0` changes neither a stroke's maximum nor the screen, so
//! the binning changes no value.

use std::sync::Arc;

use crate::color::mask::{BrushStrokes, Dab};
use crate::error::PixlError;
use crate::framing::Window;

/// The bins' side, in frame pixels.
pub(crate) const TILE: u32 = 64;

/// The pictures of a bitmap tip and its grain: samples in `0..=1`, a row
/// after the other.
pub(crate) struct Texture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) data: Vec<f32>,
}

impl Texture {
    /// Bilinear at texel point `p` (centres at `i + 0.5`), each neighbour's
    /// index brought inside by `wrap`.
    fn at(&self, p: [f64; 2], wrap: fn(i64, i64) -> i64) -> f64 {
        let (w, h) = (i64::from(self.width), i64::from(self.height));
        let (fx, fy) = (p[0] - 0.5, p[1] - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let texel = |x: i64, y: i64| f64::from(self.data[(wrap(y, h) * w + wrap(x, w)) as usize]);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let row = |y: i64| texel(x0, y) + tx * (texel(x0 + 1, y) - texel(x0, y));
        row(y0) + ty * (row(y0 + 1) - row(y0))
    }
}

/// A texture fixed to the frame, repeated: `scale` frame pixels a texel,
/// taking up to `depth` of the ink away where it is dark.
pub(crate) struct Grain {
    pub(crate) texture: Arc<Texture>,
    pub(crate) scale: f64,
    pub(crate) depth: f64,
}

/// What a dab lays down, its pictures read.
pub(crate) enum Stamp {
    Round,
    Square,
    Flat,
    Bitmap {
        mask: Arc<Texture>,
        grain: Option<Grain>,
    },
}

impl Stamp {
    /// How many radii from a dab's centre it reaches.
    pub(crate) fn extent(&self) -> f64 {
        match self {
            Stamp::Round => 1.0,
            Stamp::Square | Stamp::Flat | Stamp::Bitmap { .. } => 1.5,
        }
    }

    /// The dabs each segment of an `n`-dab stroke runs between, but for the
    /// segments it had at `held` dabs: consecutive dabs for a tip that is
    /// swept, each dab alone for a bitmap. A stroke of one dab is that dab,
    /// which no longer stands once there is a second.
    pub(crate) fn pairs(&self, held: usize, n: usize) -> Vec<(usize, usize)> {
        let first = if held < 2 { 0 } else { held };
        match self {
            Stamp::Round | Stamp::Square | Stamp::Flat if n > 1 => {
                (first.max(1)..n).map(|k| (k - 1, k)).collect()
            }
            Stamp::Round | Stamp::Square | Stamp::Flat | Stamp::Bitmap { .. } => {
                (first..n).map(|k| (k, k)).collect()
            }
        }
    }
}

/// The way a tip faces: `(cos θ, sin θ)` of its angle, y down.
pub(crate) enum Turns {
    Same([f64; 2]),
    /// By stroke, then dab.
    PerDab(Vec<Vec<[f64; 2]>>),
}

/// A tip and the way it faces at each dab.
pub(crate) struct Brush {
    pub(crate) stamp: Stamp,
    pub(crate) turns: Turns,
}

impl Brush {
    /// The disc of [`BrushStrokes`].
    pub(crate) const ROUND: Brush = Brush {
        stamp: Stamp::Round,
        turns: Turns::Same([1.0, 0.0]),
    };
}

/// One dab in frame pixels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Placed {
    pub(crate) at: (f64, f64),
    r: f64,
    p: f64,
    turn: [f64; 2],
}

impl Placed {
    pub(crate) fn of(d: &Dab, turn: [f64; 2], width: u32, height: u32) -> Placed {
        let (w, h) = (f64::from(width), f64::from(height));
        Placed {
            at: (f64::from(d.x) * w, f64::from(d.y) * h),
            r: f64::from(d.radius) * w.min(h),
            p: f64::from(d.pressure),
            turn,
        }
    }
}

/// One segment of a stroke, in frame pixels: from `a` along `d`, the radius
/// and the pressure from their values at `a` by their changes along it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Segment {
    pub(crate) a: (f64, f64),
    pub(crate) d: (f64, f64),
    dd: f64,
    r: f64,
    dr: f64,
    p: f64,
    dp: f64,
    turn: [f64; 2],
    dturn: [f64; 2],
    /// The box every pixel a round tip can reach lies in: `x0, y0, x1, y1`.
    bbox: (f64, f64, f64, f64),
}

impl Segment {
    pub(crate) fn between(a: &Placed, b: &Placed) -> Segment {
        let d = (b.at.0 - a.at.0, b.at.1 - a.at.1);
        // A pixel past the larger radius of the segment's box is past its
        // radius; one more pixel keeps the box conservative under rounding.
        let g = a.r.max(b.r) + 1.0;
        // Half a turn changes no swept tip: the shorter way round.
        let side = if a.turn[0] * b.turn[0] + a.turn[1] * b.turn[1] < 0.0 {
            -1.0
        } else {
            1.0
        };
        Segment {
            a: a.at,
            d,
            dd: d.0 * d.0 + d.1 * d.1,
            r: a.r,
            dr: b.r - a.r,
            p: a.p,
            dp: b.p - a.p,
            turn: a.turn,
            dturn: [side * b.turn[0] - a.turn[0], side * b.turn[1] - a.turn[1]],
            bbox: (
                a.at.0.min(b.at.0) - g,
                a.at.1.min(b.at.1) - g,
                a.at.0.max(b.at.0) + g,
                a.at.1.max(b.at.1) + g,
            ),
        }
    }

    /// The box every pixel `stamp` can reach lies in: `x0, y0, x1, y1`.
    pub(crate) fn reach(&self, stamp: &Stamp) -> (f64, f64, f64, f64) {
        let past = (stamp.extent() - 1.0) * self.r.max(self.r + self.dr);
        let (x0, y0, x1, y1) = self.bbox;
        (x0 - past, y0 - past, x1 + past, y1 + past)
    }

    /// The area of the segment's own box, in frame pixels: unrounded, so in
    /// frames it is the same at any resolution.
    pub(crate) fn area(&self) -> f64 {
        let grow = self.r.max(self.r + self.dr);
        (self.d.0.abs() + 2.0 * grow) * (self.d.1.abs() + 2.0 * grow)
    }

    /// The pressure times what `stamp` leaves at the pixel centre `(x, y)`.
    #[inline]
    pub(crate) fn at(&self, x: f64, y: f64, softness: f64, stamp: &Stamp) -> f64 {
        let (vx, vy) = (x - self.a.0, y - self.a.1);
        let t = if self.dd > 0.0 {
            ((vx * self.d.0 + vy * self.d.1) / self.dd).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (qx, qy) = (vx - t * self.d.0, vy - t * self.d.1);
        let r = self.r + t * self.dr;
        if r <= 0.0 {
            return 0.0;
        }
        // The offset in the tip's frame, in radii: along its angle, across it.
        let faced = || {
            let (c, s) = match self.dturn {
                [0.0, 0.0] => (self.turn[0], self.turn[1]),
                [dc, ds] => {
                    let (c, s) = (self.turn[0] + t * dc, self.turn[1] + t * ds);
                    let n = c.hypot(s);
                    (c / n, s / n)
                }
            };
            [(qx * c + qy * s) / r, (qy * c - qx * s) / r]
        };
        let p = self.p + t * self.dp;
        let rho = match stamp {
            Stamp::Round => {
                let d2 = qx * qx + qy * qy;
                if d2 > r * r {
                    return 0.0;
                }
                d2.sqrt() / r
            }
            Stamp::Square => {
                let [u, w] = faced();
                u.abs().max(w.abs())
            }
            Stamp::Flat => {
                let [u, w] = faced();
                u.abs().max(w.abs() * 4.0)
            }
            Stamp::Bitmap { mask, grain } => {
                let longer = f64::from(mask.width.max(mask.height));
                let texel = |v: f64, side: u32| {
                    let at = 0.5 * (v * longer + f64::from(side));
                    (0.0..=f64::from(side)).contains(&at).then_some(at)
                };
                let [u, w] = faced();
                let (Some(tx), Some(ty)) = (texel(u, mask.width), texel(w, mask.height)) else {
                    return 0.0;
                };
                let ink = mask.at([tx, ty], |i, n| i.clamp(0, n - 1));
                let kept = grain.as_ref().map_or(1.0, |g| {
                    let paper = g.texture.at([x / g.scale, y / g.scale], i64::rem_euclid);
                    1.0 - g.depth * (1.0 - paper)
                });
                return p * ink * kept;
            }
        };
        if rho > 1.0 {
            return 0.0;
        }
        let f = if softness == 0.0 {
            1.0
        } else {
            let u = ((1.0 - rho) / softness).clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        };
        p * f
    }
}

pub(crate) struct Stroke {
    pub(crate) flow: f64,
    pub(crate) softness: f64,
    pub(crate) segments: Vec<Segment>,
}

/// Strokes placed in a `width × height` frame.
pub struct StrokePlan {
    strokes: Vec<Stroke>,
    stamp: Arc<Stamp>,
    width: u32,
    height: u32,
    dabs: usize,
    /// The segments' boxes, in frames.
    cover: f64,
}

/// `cover` frames refused past [`BrushStrokes::MAX_COVER`], by
/// `field.strokes`.
pub(crate) fn check_cover(cover: f64, field: &str) -> Result<(), PixlError> {
    if cover > BrushStrokes::MAX_COVER {
        return Err(PixlError::invalid(
            &format!("{field}.strokes"),
            format!(
                "the strokes' segments cover {cover:.0} frames between them, more than {} — paint a stroke set this dense into a MaskShape::Raster plane",
                BrushStrokes::MAX_COVER
            ),
        ));
    }
    Ok(())
}

/// A window's tiles: the first, how many across, and per tile the (stroke,
/// segment) pairs that can reach it, strokes in order.
pub(crate) struct Bins {
    first: (u32, u32),
    across: usize,
    pairs: Vec<Vec<(u32, u32)>>,
}

impl Bins {
    /// The pairs that can reach frame pixel `(x, y)`, inside the window.
    #[inline]
    pub(crate) fn pairs_at(&self, x: usize, y: usize) -> &[(u32, u32)] {
        let tx = x / TILE as usize - self.first.0 as usize;
        let ty = y / TILE as usize - self.first.1 as usize;
        &self.pairs[ty * self.across + tx]
    }
}

/// Place `s` in a `width × height` frame, laid down with `brush`. Refused by
/// `field.strokes` when the segments' boxes add up to more than
/// [`BrushStrokes::MAX_COVER`] frames (the bound is the same at any
/// resolution of one aspect).
pub(crate) fn plan(
    s: &BrushStrokes,
    field: &str,
    width: u32,
    height: u32,
    brush: Brush,
) -> Result<StrokePlan, PixlError> {
    let Brush { stamp, turns } = brush;
    let strokes = s
        .strokes
        .iter()
        .enumerate()
        .map(|(n, st)| {
            let placed: Vec<Placed> = st
                .dabs
                .iter()
                .enumerate()
                .map(|(k, d)| {
                    let turn = match &turns {
                        Turns::Same(turn) => *turn,
                        Turns::PerDab(all) => all[n][k],
                    };
                    Placed::of(d, turn, width, height)
                })
                .collect();
            let segments = stamp
                .pairs(0, placed.len())
                .into_iter()
                .map(|(i, j)| Segment::between(&placed[i], &placed[j]))
                .collect();
            Stroke {
                flow: f64::from(st.flow),
                softness: f64::from(st.softness),
                segments,
            }
        })
        .collect();
    let dabs = s.strokes.iter().map(|st| st.dabs.len()).sum();
    let plan = StrokePlan::of(Arc::new(stamp), strokes, dabs, width, height);
    check_cover(plan.cover, field)?;
    Ok(plan)
}

impl StrokePlan {
    /// `strokes`, of `dabs` dabs between them, laid down with `stamp` in a
    /// `width × height` frame.
    pub(crate) fn of(
        stamp: Arc<Stamp>,
        strokes: Vec<Stroke>,
        dabs: usize,
        width: u32,
        height: u32,
    ) -> StrokePlan {
        let frame = f64::from(width) * f64::from(height);
        let segments = strokes.iter().flat_map(|s| &s.segments);
        let cover = segments.fold(0f64, |sum, s| sum + s.area() / frame);
        StrokePlan {
            strokes,
            stamp,
            width,
            height,
            dabs,
            cover,
        }
    }

    /// The report's line.
    pub(crate) fn describe(&self) -> String {
        format!(
            "strokes: {} stroke{}, {} dab{}, segments cover {:.2} frames, at {}x{}",
            self.strokes.len(),
            if self.strokes.len() == 1 { "" } else { "s" },
            self.dabs,
            if self.dabs == 1 { "" } else { "s" },
            self.cover,
            self.width,
            self.height
        )
    }

    pub(crate) fn stamp(&self) -> &Arc<Stamp> {
        &self.stamp
    }

    /// Two corners of the box of each painting segment's reach, in frame
    /// pixels: every pixel the strokes cover at all is inside their box.
    pub(crate) fn corners(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.strokes
            .iter()
            .filter(|s| s.flow != 0.0)
            .flat_map(|s| &s.segments)
            .flat_map(|s| {
                let (x0, y0, x1, y1) = s.reach(&self.stamp);
                [(x0, y0), (x1, y1)]
            })
    }

    /// The segments' boxes, in frames.
    pub(crate) fn cover(&self) -> f64 {
        self.cover
    }

    /// The bins `window` (not empty) touches.
    pub(crate) fn bins(&self, window: &Window) -> Bins {
        let (tx0, ty0) = (window.x / TILE, window.y / TILE);
        let tx1 = (window.x + window.width - 1) / TILE;
        let ty1 = (window.y + window.height - 1) / TILE;
        let ntx = (tx1 - tx0 + 1) as usize;
        let nty = (ty1 - ty0 + 1) as usize;
        // Per tile, the (stroke, segment) pairs that can reach it: strokes
        // in order, so each stroke's are together.
        let mut bins: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ntx * nty];
        let tile = TILE as f64;
        for (si, s) in self.strokes.iter().enumerate() {
            if s.flow == 0.0 {
                continue;
            }
            for (ki, seg) in s.segments.iter().enumerate() {
                let (x0, y0, x1, y1) = seg.reach(&self.stamp);
                let range = |lo: f64, hi: f64, first: u32, last: u32| {
                    let lo = (lo / tile).floor().max(first as f64);
                    let hi = (hi / tile).floor().min(last as f64);
                    (lo <= hi).then_some((lo as u32, hi as u32))
                };
                let (Some((cx0, cx1)), Some((cy0, cy1))) =
                    (range(x0, x1, tx0, tx1), range(y0, y1, ty0, ty1))
                else {
                    continue;
                };
                for ty in cy0..=cy1 {
                    for tx in cx0..=cx1 {
                        bins[(ty - ty0) as usize * ntx + (tx - tx0) as usize]
                            .push((si as u32, ki as u32));
                    }
                }
            }
        }
        Bins {
            first: (tx0, ty0),
            across: ntx,
            pairs: bins,
        }
    }

    /// The table `ops/segments.wgsl` reads over `window` (not empty) of the
    /// frame, whose origin is canvas pixel `origin`; `None` past what a
    /// word counts.
    pub(crate) fn table(&self, window: &Window, origin: [i32; 2]) -> Option<Vec<u32>> {
        const HEAD: usize = 19;
        const SEGMENT: usize = 18;
        let (shape, mask, grain) = match &*self.stamp {
            Stamp::Round => (0, None, None),
            Stamp::Square => (1, None, None),
            Stamp::Flat => (2, None, None),
            Stamp::Bitmap { mask, grain } => (3, Some(mask), grain.as_ref()),
        };
        let bins = self.bins(window);
        let held: usize = bins.pairs.iter().map(Vec::len).sum();
        let heads = HEAD + bins.pairs.len() + 1;
        // Where each stroke's segments begin among all of them.
        let starts: Vec<usize> = self
            .strokes
            .iter()
            .scan(0, |at, s| {
                let start = *at;
                *at += s.segments.len();
                Some(start)
            })
            .collect();
        let segments: usize = self.strokes.iter().map(|s| s.segments.len()).sum();
        let mask_at = heads + held + segments * SEGMENT;
        let grain_at = mask_at + mask.map_or(0, |t| t.data.len());
        let total = grain_at + grain.map_or(0, |g| g.texture.data.len());
        u32::try_from(total).ok()?;
        let mut words = Vec::with_capacity(total);
        words.extend([
            origin[0] as u32,
            origin[1] as u32,
            self.width,
            self.height,
            TILE,
            bins.first.0,
            bins.first.1,
            bins.across as u32,
            shape,
            mask_at as u32,
            mask.map_or(0, |t| t.width),
            (heads + held) as u32,
            segments as u32,
            mask.map_or(0, |t| t.height),
            grain_at as u32,
            grain.map_or(0, |g| g.texture.width),
            grain.map_or(0, |g| g.texture.height),
            grain.map_or(1.0, |g| g.scale as f32).to_bits(),
            grain.map_or(0.0, |g| g.depth as f32).to_bits(),
        ]);
        let mut at = heads;
        for tile in &bins.pairs {
            words.push(at as u32);
            at += tile.len();
        }
        words.push(at as u32);
        for (si, ki) in bins.pairs.iter().flatten() {
            let segment = starts[*si as usize] + *ki as usize;
            words.push((heads + held + segment * SEGMENT) as u32);
        }
        for (n, s) in self.strokes.iter().enumerate() {
            for k in &s.segments {
                let whole = (k.a.0.floor(), k.a.1.floor());
                words.extend([whole.0 as i32 as u32, whole.1 as i32 as u32]);
                words.extend(
                    [
                        k.a.0 - whole.0,
                        k.a.1 - whole.1,
                        k.d.0,
                        k.d.1,
                        k.dd,
                        k.r,
                        k.dr,
                        k.p,
                        k.dp,
                        s.flow,
                        s.softness,
                    ]
                    .map(|v| (v as f32).to_bits()),
                );
                words.push(n as u32);
                words.extend(
                    [k.turn[0], k.turn[1], k.dturn[0], k.dturn[1]].map(|v| (v as f32).to_bits()),
                );
            }
        }
        for texture in mask.into_iter().chain(grain.map(|g| &g.texture)) {
            words.extend(texture.data.iter().map(|v| v.to_bits()));
        }
        Some(words)
    }

    /// The coverage over `window` of the frame, into `out` (one sample a
    /// pixel), on `threads`.
    pub(crate) fn render(&self, window: &Window, out: &mut [f32], threads: usize) {
        let w = window.width as usize;
        if w == 0 || window.height == 0 {
            return;
        }
        let bins = self.bins(window);
        let (x0, y0) = (window.x as usize, window.y as usize);
        crate::par::for_each_run_min(
            out,
            w,
            crate::par::min_rows(w),
            &crate::par::Threads::Scoped(threads as u32),
            |first, rows| {
                for (r, row) in rows.chunks_exact_mut(w).enumerate() {
                    let fy = y0 + first + r;
                    let y = fy as f64 + 0.5;
                    for (i, v) in row.iter_mut().enumerate() {
                        let fx = x0 + i;
                        *v = self.at(bins.pairs_at(fx, fy), fx as f64 + 0.5, y);
                    }
                }
            },
        );
    }

    /// The coverage at a pixel centre from the pairs that can reach it.
    #[inline]
    fn at(&self, pairs: &[(u32, u32)], x: f64, y: f64) -> f32 {
        self.screen(pairs, x, y).clamp(0.0, 1.0) as f32
    }

    /// [`Self::at`] before it is rounded: the strokes' screen.
    #[inline]
    pub(crate) fn screen(&self, pairs: &[(u32, u32)], x: f64, y: f64) -> f64 {
        let mut m = 0f64;
        let mut i = 0;
        while i < pairs.len() {
            let si = pairs[i].0;
            let s = &self.strokes[si as usize];
            let mut best = 0f64;
            while i < pairs.len() && pairs[i].0 == si {
                best = best.max(s.segments[pairs[i].1 as usize].at(x, y, s.softness, &self.stamp));
                i += 1;
            }
            // `m + c(1 − m)`: the screen, which holds `m ≤ 1` exactly and
            // leaves `m = 1` there.
            m += s.flow * best * (1.0 - m);
            if m >= 1.0 {
                break;
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::mask::{BrushStroke, Dab};

    fn dab(x: f32, y: f32, radius: f32, pressure: f32) -> Dab {
        Dab {
            x,
            y,
            radius,
            pressure,
        }
    }

    fn strokes(strokes: Vec<(Vec<Dab>, f32, f32)>) -> BrushStrokes {
        BrushStrokes {
            strokes: strokes
                .into_iter()
                .map(|(dabs, softness, flow)| BrushStroke {
                    dabs,
                    softness,
                    flow,
                })
                .collect(),
        }
    }

    fn render(s: &BrushStrokes, w: u32, h: u32, window: Window, threads: usize) -> Vec<f32> {
        let plan = plan(s, "mask", w, h, Brush::ROUND).unwrap();
        let mut out = vec![0f32; window.width as usize * window.height as usize];
        plan.render(&window, &mut out, threads);
        out
    }

    /// The direct sum, every segment of every stroke at every pixel, no
    /// bins: what the binned render must equal bit for bit.
    fn direct(s: &BrushStrokes, w: u32, h: u32) -> Vec<f32> {
        let plan = plan(s, "mask", w, h, Brush::ROUND).unwrap();
        let all: Vec<(u32, u32)> = plan
            .strokes
            .iter()
            .enumerate()
            .filter(|(_, st)| st.flow != 0.0)
            .flat_map(|(si, st)| (0..st.segments.len()).map(move |k| (si as u32, k as u32)))
            .collect();
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| plan.at(&all, x as f64 + 0.5, y as f64 + 0.5))
            .collect()
    }

    fn scribble() -> BrushStrokes {
        strokes(vec![
            (
                (0..40)
                    .map(|i| {
                        let t = i as f32 / 39.0;
                        dab(
                            0.1 + 0.8 * t,
                            0.5 + 0.3 * (t * 9.0).sin(),
                            0.04 + 0.03 * t,
                            0.3 + 0.7 * t,
                        )
                    })
                    .collect(),
                0.6,
                0.8,
            ),
            (vec![dab(0.5, 0.5, 0.2, 1.0)], 0.0, 0.5),
            (
                vec![dab(-0.1, 0.2, 0.1, 1.0), dab(1.1, 0.25, 0.05, 0.5)],
                1.0,
                1.0,
            ),
            (vec![dab(0.3, 0.3, 0.3, 1.0)], 0.5, 0.0),
        ])
    }

    #[test]
    fn the_binned_render_is_the_direct_sum_over_any_window_and_threads() {
        let (w, h) = (301u32, 197u32);
        let s = scribble();
        let reference = direct(&s, w, h);
        for threads in [1, 3, 8] {
            let full = render(&s, w, h, Window::full(w, h), threads);
            assert!(
                full.iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{threads} threads"
            );
        }
        let window = Window {
            frame_width: w,
            frame_height: h,
            x: 70,
            y: 33,
            width: 150,
            height: 101,
        };
        let part = render(&s, w, h, window, 4);
        for y in 0..window.height {
            for x in 0..window.width {
                let a = part[(y * window.width + x) as usize];
                let b = reference[((y + window.y) * w + x + window.x) as usize];
                assert_eq!(a.to_bits(), b.to_bits(), "({x}, {y})");
            }
        }
        assert!(reference.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(reference.iter().any(|v| *v > 0.9));
    }

    #[test]
    fn a_hard_dab_covers_its_disc_and_flow_and_pressure_scale_it() {
        let (w, h) = (400u32, 400u32);
        let one = |softness: f32, flow: f32, pressure: f32| {
            render(
                &strokes(vec![(vec![dab(0.5, 0.5, 0.2, pressure)], softness, flow)]),
                w,
                h,
                Window::full(w, h),
                1,
            )
        };
        let hard = one(0.0, 1.0, 1.0);
        let area: f64 = hard.iter().map(|v| *v as f64).sum();
        let disc = std::f64::consts::PI * 80.0 * 80.0;
        assert!((area - disc).abs() / disc < 1.0 / 256.0, "{area} vs {disc}");
        assert!(hard.iter().all(|v| *v == 0.0 || *v == 1.0));
        let half = one(0.0, 0.5, 1.0);
        let pressed = one(0.0, 1.0, 0.5);
        for ((a, b), c) in hard.iter().zip(&half).zip(&pressed) {
            assert_eq!(*b, a * 0.5);
            assert_eq!(*c, a * 0.5);
        }
        // Soft: full in the inner (1 − softness)·r, falling to 0 at r.
        let soft = one(0.5, 1.0, 1.0);
        let at = |x: u32, y: u32| soft[(y * w + x) as usize];
        assert_eq!(at(200, 200), 1.0);
        assert_eq!(at(200 + 39, 200), 1.0);
        assert!(at(200 + 60, 200) > 0.0 && at(200 + 60, 200) < 1.0);
        assert_eq!(at(200 + 81, 200), 0.0);
    }

    #[test]
    fn a_stroke_does_not_build_up_over_itself_and_strokes_screen() {
        let (w, h) = (200u32, 100u32);
        // Dabs close together along one line, flow 0.5: still at most 0.5.
        let line: Vec<Dab> = (0..50)
            .map(|i| dab(0.2 + 0.6 * i as f32 / 49.0, 0.5, 0.1, 1.0))
            .collect();
        let once = render(
            &strokes(vec![(line.clone(), 0.0, 0.5)]),
            w,
            h,
            Window::full(w, h),
            2,
        );
        assert_eq!(once.iter().cloned().fold(0f32, f32::max), 0.5);
        // The same stroke twice: 0.5 + 0.5·(1 − 0.5) = 0.75.
        let twice = render(
            &strokes(vec![(line.clone(), 0.0, 0.5), (line, 0.0, 0.5)]),
            w,
            h,
            Window::full(w, h),
            2,
        );
        assert_eq!(twice.iter().cloned().fold(0f32, f32::max), 0.75);
    }

    #[test]
    fn a_dense_stroke_set_is_refused_by_name_at_any_resolution() {
        let big: Vec<Dab> = (0..200)
            .map(|i| dab(if i % 2 == 0 { 0.0 } else { 1.0 }, 0.5, 1.0, 1.0))
            .collect();
        let s = strokes(vec![(big, 0.5, 1.0)]);
        for (w, h) in [(300u32, 200u32), (6000, 4000)] {
            let e = plan(
                &s,
                "grade.layers[0].mask.components[0].shape.Strokes",
                w,
                h,
                Brush::ROUND,
            )
            .err()
            .unwrap();
            assert!(
                matches!(&e, PixlError::InvalidRequest { field, .. } if field == "grade.layers[0].mask.components[0].shape.Strokes.strokes"),
                "{e:?}"
            );
        }
    }
}
