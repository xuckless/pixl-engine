//! `Boxes`: rounded boxes with borders and shadows, drawn by formula: what an
//! interface or a web page is mostly made of, as one node.
//!
//! Each box, in order, draws its shadow (outside the box only), then its fill
//! and border, each Normal on what lies below.
//!
//! - **Coverage** is the exact area of the pixel's square inside the rounded
//!   box: the product of two spans, less at each corner the part of the pixel
//!   past the corner's quarter ellipse. A border is the outer box's coverage
//!   less the inner's, and the inner corners are ellipses where the widths
//!   differ.
//!   Within a pixel the border, laid on the fill, and the fill inside it are
//!   side by side: the box is one colour there by their shares of the area.
//! - **A shadow** is the shadow box (offset, then grown by `spread`) under a
//!   Gaussian of `sigma`, at the pixel's centre. Where no corner reaches, it is
//!   the product of two error-function differences; the rows the top corners
//!   and the bottom corners reach are each summed in [`SHADOW_STEPS`] strips
//!   (Evan Wallace's method), each strip's mass in y exact and its span in x
//!   taken at its middle. Strips are cut to `centre ± 4σ`, and a shadow is not
//!   drawn past its box grown by `4σ`. At `sigma` 0 it is the shadow box's
//!   coverage.
//!
//! `src/gpu/ops/boxes.wgsl` is the same arithmetic in `f32`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::composite::joined_colour;
use super::document::DOCUMENT_COLOUR;
use super::document::plane_blur::MAX_SIGMA;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, NodeKind, Op, Pixels, PlanCx, PortSpec, Reach, Rect,
    Value, ValueType, unlike,
};
use crate::par;
use crate::time::Rational;

/// The strips a shadow's corner rows are summed in: part of what a shadow is.
const SHADOW_STEPS: usize = 8;
/// How many `sigma` from its box a shadow is drawn.
const SHADOW_SIGMAS: f64 = 4.0;
/// The rows of a band the CPU bins boxes by, and the side of the device's tile
/// (`tpl_tiles.wgsl`).
const TILE: u32 = 32;
/// The most (box, tile) pairs a render bins.
const MAX_ENTRIES: u64 = 1 << 24;
/// A box's record on the device (`ops/boxes.wgsl`).
const RECORD_WORDS: usize = 47;

const UNDER: usize = 0;

/// Rounded boxes drawn on a `width` × `height` canvas, on `under` or on clear.
///
/// Lengths are canvas pixels and follow the render's scale. Colours are
/// working linear with straight alpha; the picture is a document's (SDR,
/// display-referred), and a scene-referred or grey `under` is refused by
/// `inputs`. `under` is cut to the canvas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Boxes {
    /// Canvas pixels, at least 1.
    pub width: u32,
    /// Canvas pixels, at least 1.
    pub height: u32,
    /// Drawn in order.
    pub boxes: Vec<BoxShape>,
}

/// One rounded box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BoxShape {
    /// `[x, y, width, height]` in canvas pixels, finite, neither side below 0.
    pub rect: [f64; 4],
    /// Corner radii: top left, then clockwise; finite, at least 0. Radii that
    /// overlap on a side shrink together (CSS Backgrounds 5.5).
    pub radii: [f64; 4],
    /// The colour inside, under the border; `None` fills nothing.
    pub fill: Option<[f32; 4]>,
    /// `None` draws no border.
    pub border: Option<Border>,
    /// `None` casts none.
    pub shadow: Option<Shadow>,
}

/// A border inside a box's edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Border {
    /// Top, then clockwise, in canvas pixels; finite, at least 0.
    pub widths: [f64; 4],
    /// Working linear, straight alpha in `0..=1`.
    pub colour: [f32; 4],
}

/// A box's drop shadow, drawn outside and under the box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Shadow {
    /// `[x, y]` in canvas pixels, finite.
    pub offset: [f64; 2],
    /// The Gaussian's standard deviation in canvas pixels, `0..=1000`.
    pub sigma: f64,
    /// How far the shadow box is grown on every side (negative shrinks it), in
    /// canvas pixels, finite. A radius grows by it as CSS `box-shadow`'s does:
    /// a sharp corner stays sharp.
    pub spread: f64,
    /// Working linear, straight alpha in `0..=1`.
    pub colour: [f32; 4],
}

/// `[x0, y0, x1, y1]` with the corner radii `[x, y]`, top left then clockwise.
#[derive(Debug, Clone, Copy)]
struct Rounded {
    edges: [f64; 4],
    radii: [[f64; 2]; 4],
}

/// Circles of `radii`, shrunk together until no two on a side overlap.
fn shrunk(edges: [f64; 4], radii: [f64; 4]) -> Rounded {
    let [x0, y0, x1, y1] = edges;
    let [tl, tr, br, bl] = radii;
    let (w, h) = ((x1 - x0).max(0.0), (y1 - y0).max(0.0));
    let f = [(w, tl + tr), (h, tr + br), (w, br + bl), (h, bl + tl)]
        .iter()
        .filter(|(_, sum)| *sum > 0.0)
        .fold(1.0f64, |f, (side, sum)| f.min(side / sum));
    Rounded {
        edges,
        radii: radii.map(|r| [r * f; 2]),
    }
}

/// `asin h − h √(1 − h²)`: the area between a chord of half length `h` of the
/// unit circle and its arc.
fn segment(h: f64) -> f64 {
    h.asin() - h * (1.0 - h * h).sqrt()
}

/// The area of `[a, b] × [c, d]` inside the unit circle, all in `0..=1`.
fn quarter(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let half = |u: f64| ((1.0 - u) * (1.0 + u)).max(0.0).sqrt();
    // Left of `top` the circle passes over the whole rectangle.
    let (top, bottom) = (half(d), half(c));
    let mut area = (d - c) * (b.min(top) - a).max(0.0);
    let (lo, hi) = (a.max(top), b.min(bottom));
    if hi > lo {
        let (s, t) = (half(lo), half(hi));
        let h = (0.5 * (hi - lo).hypot(s - t)).min(std::f64::consts::FRAC_1_SQRT_2);
        area += (hi - lo) * (0.5 * (s + t) - c) + segment(h);
    }
    area
}

/// How far a corner of radius `r` cuts into the row `d` inside its edge.
fn inset(r: f64, d: f64) -> f64 {
    if d < r {
        r - (d * (2.0 * r - d)).max(0.0).sqrt()
    } else {
        0.0
    }
}

/// The error function (Numerical Recipes' `erfcc`, within 1.2e-7).
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let series = [
        0.17087277,
        -0.82215223,
        1.48851587,
        -1.13520398,
        0.27886807,
        -0.18628806,
        0.09678418,
        0.37409196,
        1.00002368,
        -1.26551223,
    ]
    .iter()
    .fold(0.0_f64, |sum, c| sum * t + c);
    let tail = t * (series - x * x).exp();
    if x >= 0.0 { 1.0 - tail } else { tail - 1.0 }
}

impl Rounded {
    /// The area of the pixel at `(x, y)` inside.
    fn area(&self, x: f64, y: f64) -> f64 {
        let [x0, y0, x1, y1] = self.edges;
        let (a0, a1) = (x0.max(x), x1.min(x + 1.0));
        let (b0, b1) = (y0.max(y), y1.min(y + 1.0));
        if !(a1 > a0 && b1 > b0) {
            return 0.0;
        }
        let mut area = (a1 - a0) * (b1 - b0);
        for (k, &[rx, ry]) in self.radii.iter().enumerate() {
            if !(rx > 0.0 && ry > 0.0) {
                continue;
            }
            // From the ellipse's centre towards its corner.
            let (ua, ub) = if k == 1 || k == 2 {
                (a0 - (x1 - rx), a1 - (x1 - rx))
            } else {
                ((x0 + rx) - a1, (x0 + rx) - a0)
            };
            let (va, vb) = if k >= 2 {
                (b0 - (y1 - ry), b1 - (y1 - ry))
            } else {
                ((y0 + ry) - b1, (y0 + ry) - b0)
            };
            let (ua, ub) = (ua.clamp(0.0, rx), ub.clamp(0.0, rx));
            let (va, vb) = (va.clamp(0.0, ry), vb.clamp(0.0, ry));
            if ub > ua && vb > va {
                let inside = rx * ry * quarter(ua / rx, ub / rx, va / ry, vb / ry);
                area -= (ub - ua) * (vb - va) - inside;
            }
        }
        area.clamp(0.0, 1.0)
    }

    /// The box (circular corners) under a Gaussian of `sigma`, at the centre
    /// of the pixel at `(x, y)`.
    fn shadow(&self, sigma: f64, x: f64, y: f64) -> f64 {
        if sigma == 0.0 {
            return self.area(x, y);
        }
        let [x0, y0, x1, y1] = self.edges;
        let [tl, tr, br, bl] = self.radii.map(|r| r[0]);
        let (cx, cy) = (x + 0.5, y + 0.5);
        let k = 1.0 / (sigma * std::f64::consts::SQRT_2);
        let phi = |at: f64| 0.5 * (1.0 + erf(at * k));
        let across = |l: f64, r: f64| phi(r - cx) - phi(l - cx);
        let ya = (y0 + tl.max(tr)).min(y1);
        let yb = (y1 - br.max(bl)).max(ya);
        let mut sum = (phi(yb - cy) - phi(ya - cy)) * across(x0, x1);
        for (start, end) in [(y0, ya), (yb, y1)] {
            let lo = start.max(cy - SHADOW_SIGMAS * sigma);
            let hi = end.min(cy + SHADOW_SIGMAS * sigma);
            if hi <= lo {
                continue;
            }
            let strip = (hi - lo) / SHADOW_STEPS as f64;
            let mut above = phi(lo - cy);
            for n in 0..SHADOW_STEPS {
                let below = phi(lo + (n + 1) as f64 * strip - cy);
                let m = lo + (n as f64 + 0.5) * strip;
                let left = x0 + inset(tl, m - y0).max(inset(bl, y1 - m));
                let right = x1 - inset(tr, m - y0).max(inset(br, y1 - m));
                sum += (below - above) * across(left, right.max(left));
                above = below;
            }
        }
        sum
    }
}

/// A box as it is drawn: a layer it does not have is clear (alpha 0).
struct Placed {
    /// The canvas pixels it may touch.
    bounds: Rect,
    outer: Rounded,
    fill: [f32; 4],
    inner: Rounded,
    border: [f32; 4],
    shadow: Rounded,
    sigma: f64,
    shade: [f32; 4],
}

/// `rgb` laid Normal at `s` on `below` (colour and alpha), as `Composite` does.
fn over(below: &mut [f32; 4], colour: [f32; 4], s: f32) {
    if s <= 0.0 {
        return;
    }
    let ab = below[3];
    let a = s + ab * (1.0 - s);
    for c in 0..3 {
        below[c] = (s * colour[c] + (1.0 - s) * ab * below[c]) / a;
    }
    below[3] = a;
}

impl BoxShape {
    /// The edges of its shadow before the blur, where it casts one.
    fn cast(&self) -> Option<[f64; 4]> {
        let Shadow { offset, spread, .. } = self.shadow?;
        let [x, y, w, h] = self.rect;
        let cast = [
            x + offset[0] - spread,
            y + offset[1] - spread,
            x + w + offset[0] + spread,
            y + h + offset[1] + spread,
        ];
        (cast[2] > cast[0] && cast[3] > cast[1]).then_some(cast)
    }

    /// The canvas pixels it may touch.
    fn bounds(&self) -> Rect {
        let around =
            |e: [f64; 4], by: f64| Rect::around(e[0] - by, e[1] - by, e[2] + by, e[3] + by);
        let shows = |c: Option<[f32; 4]>| c.is_some_and(|c| c[3] > 0.0);
        let [x, y, w, h] = self.rect;
        let mut bounds = Rect::new(0, 0, 0, 0);
        if (shows(self.fill) || shows(self.border.map(|b| b.colour))) && w > 0.0 && h > 0.0 {
            bounds = around([x, y, x + w, y + h], 0.0);
        }
        if let (Some(s), Some(cast)) = (self.shadow, self.cast())
            && s.colour[3] > 0.0
        {
            bounds = bounds.union(around(cast, SHADOW_SIGMAS * s.sigma));
        }
        bounds
    }
}

impl Placed {
    fn of(b: &BoxShape) -> Placed {
        let bounds = b.bounds();
        let [x, y, w, h] = b.rect;
        let edges = [x, y, x + w, y + h];
        let outer = shrunk(edges, b.radii);
        let fill = b.fill.unwrap_or([0.0; 4]);
        let (widths, border) = b
            .border
            .map_or(([0.0; 4], [0.0; 4]), |v| (v.widths, v.colour));
        let [top, right, bottom, left] = widths;
        let [tl, tr, br, bl] = outer.radii.map(|r| r[0]);
        let less = |r: f64, w: f64| (r - w).max(0.0);
        let inner = Rounded {
            edges: [x + left, y + top, x + w - right, y + h - bottom],
            radii: [
                [less(tl, left), less(tl, top)],
                [less(tr, right), less(tr, top)],
                [less(br, right), less(br, bottom)],
                [less(bl, left), less(bl, bottom)],
            ],
        };
        let (sigma, spread, mut shade) = b
            .shadow
            .map_or((0.0, 0.0, [0.0; 4]), |s| (s.sigma, s.spread, s.colour));
        let cast = match b.cast() {
            Some(cast) => cast,
            None => {
                shade = [0.0; 4];
                edges
            }
        };
        let grown = b.radii.map(|r| {
            let eased = if spread > 0.0 && r < spread {
                1.0 + (r / spread - 1.0).powi(3)
            } else {
                1.0
            };
            (r + spread * eased).max(0.0)
        });
        Placed {
            bounds,
            outer,
            fill,
            inner,
            border,
            shadow: shrunk(cast, grown),
            sigma,
            shade,
        }
    }

    /// The box laid on the pixel at canvas `(x, y)`.
    fn lay(&self, x: i64, y: i64, below: &mut [f32; 4]) {
        let (x, y) = (x as f64, y as f64);
        let cover = self.outer.area(x, y);
        if self.shade[3] > 0.0 && cover < 1.0 {
            let cast = self.shadow.shadow(self.sigma, x, y);
            let s = f64::from(self.shade[3]) * cast * (1.0 - cover);
            over(below, self.shade, s as f32);
        }
        let ring = match self.border[3] > 0.0 {
            true => (cover - self.inner.area(x, y)).max(0.0) as f32,
            false => 0.0,
        };
        let cover = cover as f32;
        if ring == 0.0 {
            return over(below, self.fill, self.fill[3] * cover);
        }
        // The ring, the border over the fill, and what is inside it lie side
        // by side in the pixel: one colour by their shares, so that no fill
        // shows round a border's outer edge.
        let under = (1.0 - self.border[3]) * self.fill[3];
        let inside = (cover - ring) * self.fill[3] + ring * under;
        let border = ring * self.border[3];
        let share = inside + border;
        let mixed = std::array::from_fn(|c| match c {
            3 => share,
            _ => (inside * self.fill[c] + border * self.border[c]) / share,
        });
        over(below, mixed, share);
    }

    /// Its record (`ops/boxes.wgsl`): the pixels it touches of `out`, the
    /// whole pixel its lengths count from, then its layers.
    fn record(&self, out: Rect, words: &mut Vec<u32>) {
        let seen = self.bounds.intersect(out);
        let whole = |v: i64| v.clamp(i32::MIN.into(), i32::MAX.into()) as i32;
        words.extend([seen.x, seen.y, seen.right(), seen.bottom()].map(|v| whole(v) as u32));
        let origin = [self.outer.edges[0], self.outer.edges[1]].map(|v| whole(v.floor() as i64));
        words.extend(origin.map(|v| v as u32));
        let from = origin.map(f64::from);
        let edges =
            |r: &Rounded| [0, 1, 2, 3].map(|k| ((r.edges[k] - from[k % 2]) as f32).to_bits());
        let radii = |r: &Rounded, axis: usize| r.radii.map(|v| (v[axis] as f32).to_bits());
        words.extend(edges(&self.outer));
        words.extend(radii(&self.outer, 0));
        words.extend(self.fill.map(f32::to_bits));
        words.extend(edges(&self.inner));
        words.extend(radii(&self.inner, 0));
        words.extend(radii(&self.inner, 1));
        words.extend(self.border.map(f32::to_bits));
        words.extend(edges(&self.shadow));
        words.extend(radii(&self.shadow, 0));
        words.push((self.sigma as f32).to_bits());
        words.extend(self.shade.map(f32::to_bits));
    }
}

/// Which boxes touch each tile of `out`, row by row of tiles, in their order:
/// where each tile's entries start (one more than the tiles), and the entries.
fn binned(
    boxes: &[Placed],
    out: Rect,
    [tw, th]: [u32; 2],
) -> Result<(Vec<u32>, Vec<u32>), PixlError> {
    let across = out.width.div_ceil(tw) as usize;
    let tiles = across * out.height.div_ceil(th) as usize;
    // The tiles `b` touches, as ranges across and down.
    let span = |b: &Placed| {
        let seen = b.bounds.intersect(out);
        let range = |from: i64, len: u32, side: u32| {
            let from = from as u32;
            match seen.is_empty() {
                true => 0..0,
                false => from / side..(from + len).div_ceil(side),
            }
        };
        (
            range(seen.x - out.x, seen.width, tw),
            range(seen.y - out.y, seen.height, th),
        )
    };
    let total: u64 = boxes
        .iter()
        .map(|b| {
            let (x, y) = span(b);
            x.len() as u64 * y.len() as u64
        })
        .sum();
    if total > MAX_ENTRIES {
        return Err(PixlError::invalid(
            "boxes",
            format!("the boxes touch {total} tiles between them, past {MAX_ENTRIES}; draw fewer"),
        ));
    }
    let each = |b: &Placed| {
        let (x, y) = span(b);
        y.flat_map(move |y| x.clone().map(move |x| y as usize * across + x as usize))
    };
    let mut starts = vec![0u32; tiles + 1];
    for b in boxes {
        for t in each(b) {
            starts[t + 1] += 1;
        }
    }
    for t in 0..tiles {
        starts[t + 1] += starts[t];
    }
    let mut next = starts.clone();
    let mut entries = vec![0u32; total as usize];
    for (k, b) in boxes.iter().enumerate() {
        for t in each(b) {
            entries[next[t] as usize] = k as u32;
            next[t] += 1;
        }
    }
    Ok((starts, entries))
}

impl Boxes {
    /// Those that may touch `out`.
    fn placed(&self, out: Rect) -> Vec<Placed> {
        let seen = |b: &&BoxShape| !b.bounds().intersect(out).is_empty();
        self.boxes.iter().filter(seen).map(Placed::of).collect()
    }

    /// The device's words for `out` (`ops/boxes.wgsl`, `tpl_tiles.wgsl`): the
    /// records' count, the tiles' count, the records, every tile of `out`,
    /// where each one's entries start, and the entries.
    pub(crate) fn table(&self, out: Rect) -> Result<Vec<u32>, PixlError> {
        let placed = self.placed(out);
        let (starts, entries) = binned(&placed, out, [TILE, TILE])?;
        let tiles = starts.len() as u32 - 1;
        let mut words =
            Vec::with_capacity(2 + placed.len() * RECORD_WORDS + 2 * starts.len() + entries.len());
        words.extend([placed.len() as u32, tiles]);
        for b in &placed {
            b.record(out, &mut words);
        }
        words.extend(0..tiles);
        words.extend(starts);
        words.extend(entries);
        Ok(words)
    }
}

/// A colour's channels finite and its alpha in `0..=1`.
fn check_colour(c: [f32; 4], field: impl Fn() -> String) -> Result<(), PixlError> {
    if !c.iter().all(|v| v.is_finite()) || !(0.0..=1.0).contains(&c[3]) {
        return Err(PixlError::invalid(
            &field(),
            "must be finite, with alpha in 0..=1",
        ));
    }
    Ok(())
}

impl Op for Boxes {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("under", ValueType::Image, Arity::Optional)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        (scale.num != scale.den).then(|| {
            let s = scale.to_f64();
            let canvas = Rect::new(0, 0, self.width, self.height).scaled(scale);
            let boxes = self.boxes.iter().map(|b| BoxShape {
                rect: b.rect.map(|v| v * s),
                radii: b.radii.map(|v| v * s),
                fill: b.fill,
                border: b.border.map(|v| Border {
                    widths: v.widths.map(|w| w * s),
                    colour: v.colour,
                }),
                shadow: b.shadow.map(|v| Shadow {
                    offset: v.offset.map(|o| o * s),
                    sigma: v.sigma * s,
                    spread: v.spread * s,
                    colour: v.colour,
                }),
            });
            NodeKind::Boxes(Boxes {
                width: canvas.width,
                height: canvas.height,
                boxes: boxes.collect(),
            })
        })
    }

    fn validate(&self) -> Result<(), PixlError> {
        for (field, side) in [("width", self.width), ("height", self.height)] {
            if side == 0 {
                return Err(PixlError::invalid(field, "must be at least 1"));
            }
        }
        let length = |v: &f64| v.is_finite() && *v >= 0.0;
        for (i, b) in self.boxes.iter().enumerate() {
            let at = |leaf: &str| format!("boxes[{i}].{leaf}");
            if !b.rect.iter().all(|v| v.is_finite()) || !b.rect[2..].iter().all(length) {
                return Err(PixlError::invalid(
                    &at("rect"),
                    "must be finite, with width and height at least 0",
                ));
            }
            if !b.radii.iter().all(length) {
                return Err(PixlError::invalid(
                    &at("radii"),
                    "must be finite and at least 0",
                ));
            }
            if let Some(fill) = b.fill {
                check_colour(fill, || at("fill"))?;
            }
            if let Some(border) = b.border {
                if !border.widths.iter().all(length) {
                    return Err(PixlError::invalid(
                        &at("border.widths"),
                        "must be finite and at least 0",
                    ));
                }
                check_colour(border.colour, || at("border.colour"))?;
            }
            if let Some(shadow) = b.shadow {
                if !shadow.offset.iter().all(|v| v.is_finite()) {
                    return Err(PixlError::invalid(&at("shadow.offset"), "must be finite"));
                }
                if !(0.0..=f64::from(MAX_SIGMA)).contains(&shadow.sigma) {
                    return Err(PixlError::invalid(
                        &at("shadow.sigma"),
                        format!("must be in 0..={MAX_SIGMA} pixels at the render's scale"),
                    ));
                }
                if !shadow.spread.is_finite() {
                    return Err(PixlError::invalid(&at("shadow.spread"), "must be finite"));
                }
                check_colour(shadow.colour, || at("shadow.colour"))?;
            }
        }
        Ok(())
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Rect::new(0, 0, self.width, self.height)))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn differs(&self, earlier: &NodeKind, _cx: &PlanCx) -> Option<Rect> {
        let NodeKind::Boxes(e) = earlier else {
            return None;
        };
        ((self.width, self.height) == (e.width, e.height))
            .then(|| unlike(&self.boxes, &e.boxes, BoxShape::bounds))
    }

    fn ink(&self) -> Option<Ink> {
        let bounds = self
            .boxes
            .iter()
            .map(BoxShape::bounds)
            .fold(Rect::new(0, 0, 0, 0), Rect::union);
        Some(Ink::Over(UNDER, bounds))
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(out) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle to draw"));
        };
        let under = inputs.image(UNDER);
        if under.is_some_and(|u| u.channels != 3) {
            return Err(PixlError::invalid(
                "inputs",
                "the picture under the boxes is grey; give an RGB one",
            ));
        }
        let colour = joined_colour(under.map(|u| u.colour), DOCUMENT_COLOUR)?;
        let under = under
            .map(|u| ImageValue::cut_on(u, out, &cx.threads))
            .transpose()?;
        let mut pixels: Vec<[f32; 4]> = match &under {
            Some(u) => {
                let alpha = u.alpha.as_ref().map(Pixels::cpu).transpose()?;
                let rgb = u.rgb.cpu()?.as_chunks::<3>().0.iter().enumerate();
                rgb.map(|(k, c)| [c[0], c[1], c[2], alpha.map_or(1.0, |a| a[k])])
                    .collect()
            }
            None => vec![[0.0; 4]; out.pixels()],
        };
        let placed = self.placed(out);
        let row = (out.width as usize).max(1);
        let (starts, entries) = binned(&placed, out, [out.width.max(1), TILE])?;
        let band_len = row * TILE as usize;
        let (cancel, field) = (cx.cancel, cx.field.as_str());
        let drawn = par::map_runs_min(&mut pixels, band_len, 1, &cx.threads, |first, run| {
            for (k, band) in run.chunks_mut(band_len).enumerate() {
                cancel.check(field)?;
                let t = first + k;
                let top = out.y + (t * TILE as usize) as i64;
                let here = Rect::new(out.x, top, out.width, (band.len() / row) as u32);
                for &e in &entries[starts[t] as usize..starts[t + 1] as usize] {
                    let b = &placed[e as usize];
                    let seen = b.bounds.intersect(here);
                    for y in seen.y..seen.bottom() {
                        let line = (y - top) as usize * row;
                        for x in seen.x..seen.right() {
                            b.lay(x, y, &mut band[line + (x - out.x) as usize]);
                        }
                    }
                }
            }
            Ok::<(), PixlError>(())
        });
        drawn.into_iter().collect::<Result<(), _>>()?;
        let rgb = pixels.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let alpha = pixels.iter().map(|p| p[3]).collect();
        Ok(Value::Image(Arc::new(ImageValue::new(
            out,
            3,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            colour,
        ))))
    }
}
