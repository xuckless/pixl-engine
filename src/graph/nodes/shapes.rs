//! `Shapes`: many filled and stroked paths drawn by one node, what a
//! `PathLiteral`, a `VectorFill` or `VectorStroke` and a `Composite` (Normal in
//! linear light, the shape's opacity) of each in turn makes, sample for sample.
//! Their coverage, their paint and the source-over are used, not copied.
//!
//! The processor outlines and files the shapes that can mark what is asked,
//! bins them to rows of tiles once, and each row lays its own in order, so no
//! pixel sees them out of order ([`file`], [`lay`]; the plan lays its chains of
//! layers by them too, `plan::folded`). The device lays them as one
//! run of paths (`gpu::kernels::shapes`).
//!
//! On the processor coverage is read a run of a row at a time
//! ([`vector_tiles::Fill::run`]), and a solid paint that nothing but its
//! coverage and opacity weighs is laid a run at a time too: where the run has
//! one coverage, one weight, and where that is 1 over alphas of 0 and 1, the
//! colour itself; whether what was written is a number is noted once.
//!
//! Every other layer goes a span of a row at a time: the weights first (its
//! clips' coverage, its mask's row, its opacity), nothing more where they are
//! all 0; then its paint from the first pixel they let through to the last;
//! then the source-over of the span ([`lay_over_run`]). A paint whose samples
//! could be no number is read everywhere, as what reports it.

use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use super::composite::{dissolved, joined_colour, lay_over, lay_over_run};
use super::document::ramp_fill::{Painter, RampFill};
use super::document::{DOCUMENT_COLOUR, Proxy, path_ink, run_ctx};
use crate::cancel::Cancel;
use crate::color::grade_run::{self, BlendPlan};
use crate::document::{
    Bounds, FillRule, Flat, NOWHERE, ResolvedPaint, RunCtx, VectorPaint, VectorPath, VectorStroke,
    flatten, union, validate_paint, validate_path, validate_stroke,
};
use crate::error::PixlError;
use crate::gpu::kernels::LEAF_KNOTS;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Kept, NodeKind, Op, Pixels, PlanCx, PlaneValue,
    PortSpec, Reach, Rect, Value, ValueType, unlike,
};
use crate::par;
use crate::time::Rational;
use crate::vector_tiles::{self, Fill, RUN, Scratch};

/// Paths drawn in order on `under` or on clear.
///
/// Lengths are canvas pixels and follow the render's scale. The picture is a
/// document's (SDR, display-referred), and a scene-referred or grey `under` is
/// refused by `inputs`. `under` is cut to the canvas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Shapes {
    /// Canvas pixels, at least 1.
    pub width: u32,
    /// Canvas pixels, at least 1.
    pub height: u32,
    /// Drawn in order; an edit of one names and copies that one alone.
    pub shapes: Vec<Kept<Shape>>,
}

/// One path: its fill, then its stroke over it, each Normal on what lies below.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "schema", schemars(rename = "PathShape"))]
#[serde(deny_unknown_fields)]
pub struct Shape {
    /// In canvas pixels, as `PathLiteral`'s.
    pub path: VectorPath,
    /// What fills the interior, as `VectorFill`'s paint; `None` fills nothing.
    /// A `Pattern` is refused.
    pub fill: Option<VectorPaint>,
    /// As `VectorStroke`'s; `None` strokes nothing. A `Pattern` paint is
    /// refused.
    pub stroke: Option<VectorStroke>,
    /// `0..=1`, of the fill and of the stroke each; at 0 the shape is not
    /// drawn.
    pub opacity: f32,
}

pub(crate) const UNDER: usize = 0;

/// The rows of a tile: the unit of the processor's work.
const TILE: usize = 32;

/// The most pixels of a row weighed and painted at once.
const SPAN: usize = 256;

/// One layer of a shape.
#[derive(Clone, Copy)]
pub(crate) enum ShapeLayer<'a> {
    Fill(&'a VectorPaint),
    Stroke(&'a VectorStroke),
}

impl Shape {
    /// What of it is laid, in order.
    pub(crate) fn layers(&self) -> impl Iterator<Item = ShapeLayer<'_>> {
        let fill = self.fill.as_ref().map(ShapeLayer::Fill);
        let stroke = self.stroke.as_ref().map(ShapeLayer::Stroke);
        let shows = self.opacity > 0.0;
        fill.into_iter().chain(stroke).filter(move |_| shows)
    }

    /// The box of its knots and handles, which holds its outline.
    fn hull(&self) -> Bounds {
        let knots = self.path.subpaths.iter().flat_map(|s| &s.knots);
        let points = knots.flat_map(|k| [k.anchor, k.in_ctrl, k.out_ctrl]);
        points.map(|q| [q.map(f64::from); 2]).fold(NOWHERE, union)
    }

    /// The pixels of `canvas` at `scale` that `layer` of it can mark, `boxes`
    /// holding its path: its vector node's ink.
    pub(crate) fn mark(
        &self,
        layer: ShapeLayer<'_>,
        boxes: impl Iterator<Item = Bounds>,
        canvas: [u32; 2],
        scale: Rational,
    ) -> Rect {
        let (grow, inverts) = match layer {
            ShapeLayer::Fill(_) => (1.0, true),
            ShapeLayer::Stroke(s) => (vector_tiles::widest(s) + 1.0, false),
        };
        path_ink(boxes, self.path.inverted, (canvas, grow, inverts), scale)
            .unwrap_or_else(|| Proxy::of(canvas, scale).rect())
    }

    /// The pixels its layers can mark, as its knots say: nothing is outlined.
    fn reaches(&self, canvas: [u32; 2], scale: Rational) -> impl Iterator<Item = Rect> + '_ {
        let hull = self.hull();
        self.layers()
            .map(move |l| self.mark(l, std::iter::once(hull), canvas, scale))
    }

    /// Whether it can mark `out`.
    pub(crate) fn in_view(&self, canvas: [u32; 2], scale: Rational, out: Rect) -> bool {
        self.reaches(canvas, scale)
            .any(|r| !r.intersect(out).is_empty())
    }

    pub(crate) fn knots(&self) -> usize {
        self.path.subpaths.iter().map(|s| s.knots.len()).sum()
    }
}

/// A path a layer is covered by or clipped to, on the processor.
pub(crate) struct Traced<'a> {
    pub(crate) flats: &'a [Flat],
    pub(crate) rule: FillRule,
    pub(crate) inverted: bool,
    pub(crate) stroke: Option<&'a VectorStroke>,
    pub(crate) proxy: Proxy,
    /// The pixels it is filed for; outside them it covers nothing.
    pub(crate) view: Rect,
    /// The node a refusal of it names.
    pub(crate) field: &'a str,
    pub(crate) cover: OnceLock<Cover<'a>>,
}

/// A path's coverage, filed.
pub(crate) enum Cover<'a> {
    Fill(Fill),
    Stroke(vector_tiles::Stroke<'a>, f32),
}

impl Cover<'_> {
    /// The coverage of row `y`'s pixels from `x.start`, as [`Fill::run`] gives
    /// it.
    fn run(&self, x: Range<i64>, y: i64, out: &mut [f32; RUN]) -> (usize, Option<f32>) {
        match self {
            Cover::Fill(fill) => fill.run(x, y, out),
            Cover::Stroke(stroke, opacity) => stroke.run(x, y, *opacity, out),
        }
    }
}

/// The coverage of the pixels of row `y` from `x` on, one a place of `out`.
fn covered(cover: &Cover, x: i64, y: i64, out: &mut [f32]) {
    let mut each = [0.0; RUN];
    let (end, mut done) = (x + out.len() as i64, 0);
    while done < out.len() {
        let (n, even) = cover.run(x + done as i64..end, y, &mut each);
        let part = &mut out[done..done + n];
        match even {
            Some(v) => part.fill(v),
            None => part.copy_from_slice(&each[..n]),
        }
        done += n;
    }
}

/// From the first place of `0..n` that `live` holds for to the last.
fn lively(n: usize, live: impl Fn(usize) -> bool) -> Option<Range<usize>> {
    let first = (0..n).find(|&i| live(i))?;
    let last = (first..n).rev().find(|&i| live(i))?;
    Some(first..last + 1)
}

/// A layer's paint as it is read along a row.
enum Source<'s> {
    Path {
        cover: &'s Cover<'s>,
        paint: &'s ResolvedPaint,
        proxy: Proxy,
    },
    Ramp {
        painter: Painter<'s>,
        /// [`RampFill::sound`].
        sound: bool,
        proxy: Proxy,
    },
    Picture {
        rgb: &'s [f32],
        alpha: Option<&'s [f32]>,
        rect: Rect,
        channels: u8,
    },
}

/// One paint laid over the planes: its samples' alpha times `opacity`, times
/// the coverage of each path of `clips`, multiplied in their order, times
/// `mask`.
pub(crate) struct Layer<'a> {
    pub(crate) paint: Paint<'a>,
    /// The places of the paths that clip it.
    pub(crate) clips: Vec<usize>,
    /// A coverage plane, which holds `area`.
    pub(crate) mask: Option<&'a PlaneValue>,
    pub(crate) opacity: f32,
    /// The pixels it is laid on, within what its paint and `mask` hold.
    pub(crate) area: Rect,
    /// `None`: Normal in linear light.
    pub(crate) blend: Option<&'a BlendPlan>,
    /// The frame a `Dissolve` counts its pixels in.
    pub(crate) dissolve: Option<Rect>,
    /// The step of the chain it is of.
    pub(crate) step: usize,
    /// The node whose picture it is, which a refusal of its own sample names:
    /// `None` where no node makes that picture.
    pub(crate) own: Option<usize>,
}

/// Where a [`Layer`]'s samples come from.
pub(crate) enum Paint<'a> {
    /// A path's coverage times a paint, the path by its place among the
    /// [`Traced`].
    Path { path: usize, paint: ResolvedPaint },
    /// A `RampFill`'s samples, by the rows of its map.
    Ramp {
        ramp: &'a RampFill,
        rows: [[f64; 3]; 2],
        proxy: Proxy,
    },
    /// A picture that is there: `channels` (1 or 3) a pixel on `rect`.
    Picture {
        rgb: &'a [f32],
        alpha: Option<&'a [f32]>,
        rect: Rect,
        channels: u8,
    },
}

/// What [`lay`] saw of what it laid.
#[derive(Default)]
pub(crate) struct Saw {
    /// A [`Layer::own`] whose own sample is not a number or whose alpha lies
    /// outside `0..=1`.
    pub(crate) own: Option<usize>,
    /// The first step that wrote a sample that is not a number, or an alpha
    /// outside `0..=1`.
    pub(crate) made: Option<usize>,
    /// The samples written, each looked at as it was.
    pub(crate) samples: usize,
}

/// The planes layers are laid on: `under` on `out` (its channels checked by
/// the caller), or clear RGB. Nothing else holding what is cut to `out`, its
/// buffers are the planes, not copied.
pub(crate) fn planes(
    under: Option<Arc<ImageValue>>,
    out: Rect,
    threads: &par::Threads,
    field: &str,
) -> Result<(Vec<f32>, Vec<f32>), PixlError> {
    let n = out.pixels();
    let Some(under) = under else {
        return Ok((vec![0.0; n * 3], vec![0.0; n]));
    };
    let cut = ImageValue::cut_on(&under, out, threads)?;
    drop(under);
    Ok(match Arc::try_unwrap(cut) {
        Ok(own) => {
            let host = |p: Pixels| match p {
                Pixels::Cpu(v) => Ok(v),
                Pixels::Gpu(_) => Err(PixlError::invariant(field, "a canvas on a device")),
            };
            let alpha = own.alpha.map(host).transpose()?;
            (host(own.rgb)?, alpha.unwrap_or_else(|| vec![1.0; n]))
        }
        Err(held) => {
            let alpha = match &held.alpha {
                Some(a) => copy_on(a.cpu()?, threads),
                None => vec![1.0; n],
            };
            (copy_on(held.rgb.cpu()?, threads), alpha)
        }
    })
}

/// File every path's coverage, side by side.
pub(crate) fn file(
    paths: &[Traced],
    threads: &par::Threads,
    cancel: Cancel,
) -> Result<(), PixlError> {
    let points = paths
        .iter()
        .flat_map(|t| t.flats)
        .map(|f| f.pts.len())
        .sum();
    let filed = par::map_shared(
        paths,
        points,
        LEAF_KNOTS,
        threads,
        |t, scratch: &mut Scratch, within| {
            if t.view.is_empty() {
                return Ok(());
            }
            let threads = par::Threads::Scoped(within as u32);
            let view = (t.view, t.proxy.per_canvas);
            let cover = match t.stroke {
                None => Cover::Fill(Fill::new(
                    t.flats, t.rule, t.inverted, view, &threads, cancel, t.field, scratch,
                )?),
                Some(s) => Cover::Stroke(
                    vector_tiles::Stroke::new(
                        t.flats, s, view, &threads, cancel, t.field, scratch,
                    )?,
                    s.opacity,
                ),
            };
            // Each path is given to one run once.
            t.cover.get_or_init(|| cover);
            Ok::<(), PixlError>(())
        },
    );
    filed.into_iter().collect()
}

/// Lay `layers` in order on the planes of `out`, their paths [`file`]d. The
/// layers are binned to rows of tiles once; each row is a thread's, which lays
/// its own in order into its part of the planes and looks at each sample as it
/// writes it.
pub(crate) fn lay(
    paths: &[Traced],
    layers: &[Layer],
    out: Rect,
    (rgb, alpha): (&mut [f32], &mut [f32]),
    threads: &par::Threads,
    cancel: Cancel,
    field: &str,
) -> Result<Saw, PixlError> {
    let width = out.width as usize;
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); (out.height as usize).div_ceil(TILE)];
    for (k, l) in layers.iter().enumerate() {
        if l.area.is_empty() {
            continue;
        }
        let (y0, y1) = (l.area.y - out.y, l.area.bottom() - out.y);
        for bin in &mut bins[y0 as usize / TILE..(y1 as usize).div_ceil(TILE)] {
            bin.push(k);
        }
    }
    let rows: Vec<_> = rgb
        .chunks_mut((width * TILE * 3).max(1))
        .zip(alpha.chunks_mut((width * TILE).max(1)))
        .map(Mutex::new)
        .enumerate()
        .collect();
    let work = layers.iter().map(|l| l.area.pixels()).sum();
    let no_cover = || PixlError::invariant(field, "a path with no coverage");
    let drawn = par::map_shared(
        &rows,
        work,
        par::MIN_UNITS_PER_RUN,
        threads,
        |(band, held), _: &mut (), _| {
            cancel.check(field)?;
            let mut held = held.lock().unwrap_or_else(|e| e.into_inner());
            let (rgb, alpha) = &mut *held;
            let row = Rect::new(
                out.x,
                out.y + (band * TILE) as i64,
                out.width,
                (alpha.len() / width) as u32,
            );
            let mut saw = Saw::default();
            for &k in &bins[*band] {
                let layer = &layers[k];
                let clips = layer
                    .clips
                    .iter()
                    .map(|&m| {
                        let cover = paths[m].cover.get().ok_or_else(no_cover)?;
                        Ok::<_, PixlError>((&paths[m], cover))
                    })
                    .collect::<Result<Vec<_>, PixlError>>()?;
                let mut tile = Tile {
                    layer,
                    clips,
                    row,
                    at: layer.area.intersect(row),
                    rgb,
                    alpha,
                    saw: &mut saw,
                };
                let source = match &layer.paint {
                    Paint::Path { path, paint } => {
                        let t = &paths[*path];
                        let cover = t.cover.get().ok_or_else(no_cover)?;
                        // A finite colour that its coverage and its opacity
                        // alone weigh is laid by runs.
                        if let ResolvedPaint::Solid(colour) = paint
                            && paint.sound()
                            && layer.blend.is_none()
                            && layer.clips.is_empty()
                            && layer.mask.is_none()
                            && layer.dissolve.is_none()
                        {
                            tile.solid(cover, *colour);
                            continue;
                        }
                        Source::Path {
                            cover,
                            paint,
                            proxy: t.proxy,
                        }
                    }
                    Paint::Ramp { ramp, rows, proxy } => Source::Ramp {
                        painter: ramp.painter(*rows),
                        sound: ramp.sound(),
                        proxy: *proxy,
                    },
                    Paint::Picture {
                        rgb,
                        alpha,
                        rect,
                        channels,
                    } => Source::Picture {
                        rgb,
                        alpha: *alpha,
                        rect: *rect,
                        channels: *channels,
                    },
                };
                tile.lay(source)?;
            }
            Ok::<Saw, PixlError>(saw)
        },
    );
    let mut all = Saw::default();
    for saw in drawn {
        let saw = saw?;
        all.own = all.own.or(saw.own);
        all.made = all.made.into_iter().chain(saw.made).min();
        all.samples += saw.samples;
    }
    Ok(all)
}

/// A layer on one row of tiles.
struct Tile<'t, 'p, 'a> {
    layer: &'t Layer<'a>,
    clips: Vec<(&'t Traced<'p>, &'t Cover<'p>)>,
    /// The row's pixels, which `rgb` and `alpha` are the planes of.
    row: Rect,
    /// The layer's among them.
    at: Rect,
    rgb: &'t mut [f32],
    alpha: &'t mut [f32],
    saw: &'t mut Saw,
}

impl Tile<'_, '_, '_> {
    /// Lay the layer, a span of a row at a time.
    fn lay(&mut self, mut source: Source<'_>) -> Result<(), PixlError> {
        let (layer, at) = (self.layer, self.at);
        if at.is_empty() {
            return Ok(());
        }
        let (mut cs, mut s) = ([[0.0f32; 3]; SPAN], [0.0f32; SPAN]);
        // A blend takes the tile whole: what lies under and over, then each
        // pixel is laid.
        let (n, w) = (at.pixels(), at.width as usize);
        let mut held = layer
            .blend
            .map(|plan| (plan, vec![0.0; n * 3], vec![0.0; n * 3], vec![0.0; n]));
        let mut any = false;
        for (j, y) in (at.y..at.bottom()).enumerate() {
            if let Some((_, under, ..)) = &mut held {
                let from = self.place(at.x, y) * 3;
                under[j * w * 3..(j + 1) * w * 3].copy_from_slice(&self.rgb[from..from + w * 3]);
            }
            for x in (at.x..at.right()).step_by(SPAN) {
                let len = SPAN.min((at.right() - x) as usize);
                let Some((run, over)) = self.span(&mut source, (x, y), len, &mut cs, &mut s) else {
                    continue;
                };
                any = true;
                match &mut held {
                    Some((_, _, all, by)) => {
                        let k = j * w + (x - at.x) as usize;
                        let to = k + run.start..k + run.end;
                        all[to.start * 3..to.end * 3].copy_from_slice(over.as_flattened());
                        by[to].copy_from_slice(&s[run]);
                    }
                    None => {
                        let from = self.place(x + run.start as i64, y);
                        let to = from + run.len();
                        let (laid, sound) = lay_over_run(
                            self.rgb[from * 3..to * 3].as_chunks_mut::<3>().0,
                            &mut self.alpha[from..to],
                            over,
                            &s[run],
                        );
                        self.saw.samples += 4 * laid;
                        if !sound {
                            self.wrote_no_number();
                        }
                    }
                }
            }
        }
        let Some((plan, under, over, by)) = held.filter(|_| any) else {
            return Ok(());
        };
        let blended = grade_run::blended(plan, &under, &over, 3, 1)?;
        for (j, y) in (at.y..at.bottom()).enumerate() {
            for (i, x) in (at.x..at.right()).enumerate() {
                let k = j * w + i;
                self.put(
                    x,
                    y,
                    &over[k * 3..k * 3 + 3],
                    &blended[k * 3..k * 3 + 3],
                    by[k],
                );
            }
        }
        Ok(())
    }

    /// The `len <= SPAN` pixels of a row from `(x, y)`: the places among them
    /// that may be laid, their straight colours, and at those places of `s`
    /// what each is laid by. `None` where nothing is laid.
    fn span<'s: 'c, 'c>(
        &mut self,
        source: &mut Source<'s>,
        (x, y): (i64, i64),
        len: usize,
        cs: &'c mut [[f32; 3]; SPAN],
        s: &mut [f32; SPAN],
    ) -> Option<(Range<usize>, &'c [[f32; 3]])> {
        let layer = self.layer;
        // The clips' coverage, multiplied in their order.
        let (mut clipped, mut each) = ([0.0f32; SPAN], [0.0f32; SPAN]);
        for (k, (clip, cover)) in self.clips.iter().enumerate() {
            let view = clip.view;
            each[..len].fill(0.0);
            let (lo, hi) = (view.x.max(x), view.right().min(x + len as i64));
            if y >= view.y && y < view.bottom() && lo < hi {
                covered(
                    cover,
                    lo,
                    y,
                    &mut each[(lo - x) as usize..(hi - x) as usize],
                );
            }
            for (held, &v) in clipped[..len].iter_mut().zip(&each) {
                let v = if v <= 0.0 { 0.0 } else { v };
                *held = if k == 0 { v } else { *held * v };
            }
        }
        let clipped = (!self.clips.is_empty()).then_some(&clipped[..len]);
        let mask = layer.mask.map(|m| {
            let from = (y - m.rect.y) as usize * m.rect.width as usize + (x - m.rect.x) as usize;
            &m.data[from..from + len]
        });
        // What a sample of alpha `a` at place `i` is laid by.
        let weigh = |i: usize, a: f32| {
            let mut s = layer.opacity * a;
            if let Some(c) = clipped {
                s *= c[i];
            }
            if let Some(m) = mask {
                s *= m[i];
            }
            match layer.dissolve {
                Some(frame) => dissolved(s, frame, x + i as i64, y),
                None => s,
            }
        };
        // Whether a sample at place `i` can be laid at all.
        let open = |i: usize| {
            layer.opacity != 0.0
                && clipped.is_none_or(|c| c[i] != 0.0)
                && mask.is_none_or(|m| m[i] != 0.0)
        };
        // A layer's own sample is looked at as it is read.
        let own = layer.own;
        let looked = |saw: &mut Saw, c: [f32; 3], a: f32| {
            if own.is_some() && !(c.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&a)) {
                saw.own = own;
            }
        };
        let centre = |i: usize| [(x + i as i64) as f64 + 0.5, y as f64 + 0.5];
        match source {
            Source::Path {
                cover,
                paint,
                proxy,
            } => {
                let mut cov = [0.0f32; SPAN];
                covered(cover, x, y, &mut cov[..len]);
                let sound = paint.sound();
                let run = lively(len, |i| cov[i] > 0.0 && (!sound || open(i)))?;
                for i in run.clone() {
                    s[i] = 0.0;
                    if cov[i] > 0.0 {
                        let c = paint.at(proxy.point(centre(i)));
                        let (c, a) = ([c[0], c[1], c[2]], cov[i] * c[3]);
                        looked(self.saw, c, a);
                        (cs[i], s[i]) = (c, weigh(i, a));
                    }
                }
                Some((run.clone(), &cs[run]))
            }
            Source::Ramp {
                painter,
                sound,
                proxy,
            } => {
                let run = match sound {
                    true => lively(len, open)?,
                    false => 0..len,
                };
                for i in run.clone() {
                    let [r, g, b, a] = painter.at(proxy.point(centre(i)));
                    looked(self.saw, [r, g, b], a);
                    (cs[i], s[i]) = ([r, g, b], weigh(i, a));
                }
                Some((run.clone(), &cs[run]))
            }
            Source::Picture {
                rgb,
                alpha,
                rect,
                channels,
            } => {
                let rgb: &'s [f32] = rgb;
                let from = (y - rect.y) as usize * rect.width as usize + (x - rect.x) as usize;
                match alpha {
                    Some(alpha) => {
                        let alpha = &alpha[from..from + len];
                        for (i, (s, &a)) in s.iter_mut().zip(alpha).enumerate() {
                            *s = weigh(i, a);
                        }
                    }
                    None => {
                        for (i, s) in s[..len].iter_mut().enumerate() {
                            *s = weigh(i, 1.0);
                        }
                    }
                }
                // A `s` that is no number is not 0: it is laid and reported.
                let run = lively(len, |i| s[i] != 0.0)?;
                let over = match channels {
                    1 => {
                        let grey = &rgb[from + run.start..from + run.end];
                        for (c, &v) in cs[run.clone()].iter_mut().zip(grey) {
                            *c = [v; 3];
                        }
                        &cs[run.clone()]
                    }
                    _ => &rgb[from * 3..(from + len) * 3].as_chunks::<3>().0[run.clone()],
                };
                Some((run, over))
            }
        }
    }

    /// Lay a solid paint that its coverage and the layer's opacity alone
    /// weigh: what [`Tile::lay`] writes, a run of a row at a time. `colour` is
    /// finite.
    fn solid(&mut self, cover: &Cover, colour: [f32; 3]) {
        let (opacity, at) = (self.layer.opacity, self.at);
        // Over an alpha of 0 or 1, opaque, the source-over is the colour to the
        // bit, but for a -0.0.
        let plain = colour.iter().all(|v| v.to_bits() != (-0.0f32).to_bits());
        let over = |px: &mut [f32; 3], alpha: &mut f32, s: f32| {
            *alpha = lay_over(px, &colour, &colour, s, *alpha);
            px.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(alpha)
        };
        let mut each = [0.0; RUN];
        let mut sound = true;
        for y in at.y..at.bottom() {
            let mut x = at.x;
            while x < at.right() {
                let (n, even) = cover.run(x..at.right(), y, &mut each);
                let from = self.place(x, y);
                let rgb = self.rgb[from * 3..(from + n) * 3].as_chunks_mut::<3>().0;
                let alpha = &mut self.alpha[from..from + n];
                match even {
                    Some(cov) => {
                        let s = opacity * cov;
                        if s > 0.0 {
                            self.saw.samples += 4 * n;
                            let whole = s == 1.0 && plain;
                            if whole && alpha.iter().all(|&a| a == 0.0 || a == 1.0) {
                                rgb.fill(colour);
                                alpha.fill(1.0);
                            } else {
                                for (px, alpha) in rgb.iter_mut().zip(alpha) {
                                    sound &= over(px, alpha, s);
                                }
                            }
                        }
                    }
                    None => {
                        for ((px, alpha), &cov) in rgb.iter_mut().zip(alpha).zip(&each) {
                            let s = opacity * cov;
                            if s > 0.0 {
                                self.saw.samples += 4;
                                sound &= over(px, alpha, s);
                            }
                        }
                    }
                }
                x += n as i64;
            }
        }
        if !sound {
            self.wrote_no_number();
        }
    }

    /// Note that the layer wrote a sample that is not a number, or an alpha
    /// outside `0..=1`.
    fn wrote_no_number(&mut self) {
        let step = self.layer.step;
        self.saw.made = Some(self.saw.made.map_or(step, |held| held.min(step)));
    }

    /// Where pixel `(x, y)` lies in the row's planes.
    fn place(&self, x: i64, y: i64) -> usize {
        (y - self.row.y) as usize * self.row.width as usize + (x - self.row.x) as usize
    }

    #[inline]
    fn put(&mut self, x: i64, y: i64, cs: &[f32], bl: &[f32], s: f32) {
        // Where `s` is 0 nothing is written.
        if s <= 0.0 {
            return;
        }
        let i = self.place(x, y);
        let px = &mut self.rgb[i * 3..i * 3 + 3];
        self.alpha[i] = lay_over(px, cs, bl, s, self.alpha[i]);
        self.saw.samples += 4;
        if !(px.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&self.alpha[i])) {
            self.wrote_no_number();
        }
    }
}

impl Shapes {
    /// The shapes that can mark `out`, outlined side by side.
    pub(crate) fn outlined(
        &self,
        out: Rect,
        scale: Rational,
        threads: &par::Threads,
    ) -> Vec<(&Shape, Vec<Flat>)> {
        let canvas = [self.width, self.height];
        let seen: Vec<&Shape> = self
            .shapes
            .iter()
            .filter(|s| s.in_view(canvas, scale, out))
            .map(|s| &**s)
            .collect();
        let knots = seen.iter().map(|s| s.knots()).sum();
        let flats = par::map_shared(&seen, knots, LEAF_KNOTS, threads, |s, _: &mut (), _| {
            flatten(&s.path)
        });
        seen.into_iter().zip(flats).collect()
    }

    /// Append what `seen` ([`Shapes::outlined`]) lays on `out`: the paths, and
    /// a layer for each in order, as step `step` of a chain.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn layers<'a>(
        &self,
        seen: &'a [(&'a Shape, Vec<Flat>)],
        out: Rect,
        scale: Rational,
        run: &RunCtx,
        (step, field): (usize, &'a str),
        paths: &mut Vec<Traced<'a>>,
        layers: &mut Vec<Layer<'a>>,
    ) -> Result<(), PixlError> {
        let canvas = [self.width, self.height];
        let proxy = Proxy::of(canvas, scale);
        for (shape, flats) in seen {
            for layer in shape.layers() {
                let boxes = flats.iter().map(|f| f.bounds);
                let area = shape.mark(layer, boxes, canvas, scale).intersect(out);
                if area.is_empty() {
                    continue;
                }
                let (paint, stroke) = match layer {
                    ShapeLayer::Fill(paint) => (paint, None),
                    ShapeLayer::Stroke(stroke) => (&stroke.paint, Some(stroke)),
                };
                layers.push(Layer {
                    paint: Paint::Path {
                        path: paths.len(),
                        // No `Pattern`, so no field is ever named.
                        paint: ResolvedPaint::resolve(paint, "shapes", run)?,
                    },
                    clips: Vec::new(),
                    mask: None,
                    opacity: shape.opacity,
                    area,
                    blend: None,
                    dissolve: None,
                    step,
                    own: None,
                });
                paths.push(Traced {
                    flats,
                    rule: shape.path.fill_rule,
                    inverted: shape.path.inverted,
                    stroke,
                    proxy,
                    view: area,
                    field,
                    cover: OnceLock::new(),
                });
            }
        }
        Ok(())
    }
}

impl Op for Shapes {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("under", ValueType::Image, Arity::Optional)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        for (field, side) in [("width", self.width), ("height", self.height)] {
            if side == 0 {
                return Err(PixlError::invalid(field, "must be at least 1"));
            }
        }
        let solid = |paint: &VectorPaint, field: std::fmt::Arguments<'_>| match paint {
            VectorPaint::Pattern { .. } => Err(PixlError::invalid(
                &field.to_string(),
                "a pattern reads a tile of its own; draw it with a VectorFill or VectorStroke node",
            )),
            VectorPaint::Solid(_)
            | VectorPaint::LinearGradient { .. }
            | VectorPaint::RadialGradient { .. } => Ok(()),
        };
        for (i, s) in self.shapes.iter().enumerate() {
            validate_path(&s.path, format_args!("shapes[{i}].path"))?;
            if let Some(fill) = &s.fill {
                validate_paint(fill, format_args!("shapes[{i}].fill"))?;
                solid(fill, format_args!("shapes[{i}].fill"))?;
            }
            if let Some(stroke) = &s.stroke {
                validate_stroke(stroke, format_args!("shapes[{i}].stroke"))?;
                solid(&stroke.paint, format_args!("shapes[{i}].stroke.paint"))?;
            }
            if !(0.0..=1.0).contains(&s.opacity) {
                return Err(PixlError::invalid(
                    &format!("shapes[{i}].opacity"),
                    "must be in 0..=1",
                ));
            }
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Proxy::of([self.width, self.height], cx.scale).rect()))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn differs(&self, earlier: &NodeKind, cx: &PlanCx) -> Option<Rect> {
        let NodeKind::Shapes(e) = earlier else {
            return None;
        };
        let canvas = [self.width, self.height];
        ([e.width, e.height] == canvas).then(|| {
            unlike(&self.shapes, &e.shapes, |s| {
                let marks = s.reaches(canvas, cx.scale);
                marks.fold(Rect::new(0, 0, 0, 0), Rect::union)
            })
        })
    }

    fn ink(&self) -> Option<Ink> {
        Some(Ink::Drawn(UNDER))
    }

    /// Where `under` lies and the shapes can mark.
    fn moved(&self, under: Rect, cx: &PlanCx) -> Option<Rect> {
        let canvas = [self.width, self.height];
        let marks = self.shapes.iter().flat_map(|s| s.reaches(canvas, cx.scale));
        Some(marks.fold(under, Rect::union))
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(out) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle to draw"));
        };
        let under = inputs.image(UNDER);
        if under.is_some_and(|u| u.channels != 3) {
            return Err(PixlError::invalid(
                "inputs",
                "the picture under the shapes is grey; give an RGB one",
            ));
        }
        let colour = joined_colour(under.map(|u| u.colour), DOCUMENT_COLOUR)?;
        let (mut rgb, mut alpha) = planes(under.cloned(), out, &cx.threads, &cx.field)?;

        let scale = cx.plan.scale;
        let (cancel, field) = (cx.cancel, cx.field.as_str());
        let seen = self.outlined(out, scale, &cx.threads);
        let run = run_ctx(cx, [self.width, self.height]);
        let (mut paths, mut layers) = (Vec::new(), Vec::new());
        self.layers(&seen, out, scale, &run, (0, field), &mut paths, &mut layers)?;
        file(&paths, &cx.threads, cancel)?;
        // The plan checks the whole output after the node.
        lay(
            &paths,
            &layers,
            out,
            (&mut rgb, &mut alpha),
            &cx.threads,
            cancel,
            field,
        )?;
        Ok(Value::Image(Arc::new(ImageValue::new(
            out,
            3,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            colour,
        ))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::grade::{Blend, BlendMode, GradeSpace};
    use crate::document::{
        GradientStopPaint, Knot, LineCap, LineJoin, PathOp, StrokeAlign, Subpath,
    };
    use crate::graph::PlaneRole;
    use crate::graph::nodes::document::ramp_fill::{RampShape, RampSpread, RampStop};

    const CANVAS: [u32; 2] = [300, 80];
    /// Wider than a span.
    const OUT: Rect = Rect {
        x: 3,
        y: 5,
        width: 290,
        height: 70,
    };

    /// The planes are the picture cut to `out` and padded with clear, whether
    /// they are its own buffers or copies of them.
    #[test]
    fn planes_are_the_picture_cut_or_padded() {
        let image = || {
            let rect = Rect::new(2, 1, 5, 4);
            let rgb = (0..rect.pixels() * 3).map(|i| i as f32).collect();
            Arc::new(ImageValue::new(
                rect,
                3,
                Pixels::Cpu(rgb),
                None,
                DOCUMENT_COLOUR,
            ))
        };
        let threads = par::Threads::Scoped(2);
        for out in [
            Rect::new(2, 1, 5, 4),
            Rect::new(0, 0, 9, 7),
            Rect::new(3, 2, 2, 2),
        ] {
            let want = ImageValue::cut(&image(), out).expect("cut");
            let held = image();
            for under in [image(), held.clone()] {
                let (rgb, alpha) = planes(Some(under), out, &threads, "shapes").expect("planes");
                assert_eq!(rgb, want.rgb.cpu().expect("host"), "{out:?}");
                let there = match &want.alpha {
                    Some(a) => a.cpu().expect("host").to_vec(),
                    None => vec![1.0; out.pixels()],
                };
                assert_eq!(alpha, there, "{out:?}");
            }
        }
    }

    /// Numbers in `0..1`, the same every run.
    fn dice(mut state: u64) -> impl FnMut() -> f32 {
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u32 << 24) as f32
        }
    }

    /// One layer to be: a path, how it is covered and what lies on it.
    struct Case {
        flats: Vec<Flat>,
        rule: FillRule,
        inverted: bool,
        stroke: Option<VectorStroke>,
        paint: [f32; 3],
        ramped: bool,
        opacity: f32,
        masked: bool,
        clipped: bool,
        blended: bool,
    }

    fn case(next: &mut impl FnMut() -> f32, k: usize) -> Case {
        let knots = (0..3 + k % 5)
            .map(|_| {
                let anchor = [next() * 320.0 - 10.0, next() * 100.0 - 10.0];
                let bulge = next() * 12.0;
                Knot {
                    anchor,
                    in_ctrl: [anchor[0] - bulge, anchor[1]],
                    out_ctrl: [anchor[0] + bulge, anchor[1]],
                }
            })
            .collect();
        let rule = [FillRule::NonZero, FillRule::EvenOdd][k % 2];
        let path = VectorPath {
            subpaths: vec![Subpath {
                closed: k % 4 != 3,
                knots,
                op: PathOp::Combine,
            }],
            fill_rule: rule,
            inverted: k % 7 == 5,
        };
        let stroke = (k % 3 == 2).then(|| VectorStroke {
            width: 0.5 + next() * 9.0,
            paint: VectorPaint::Solid([1.0; 3]),
            opacity: [1.0, 0.6][k % 2],
            align: [
                StrokeAlign::Centre,
                StrokeAlign::Inside,
                StrokeAlign::Outside,
            ][k / 3 % 3],
            cap: [LineCap::Butt, LineCap::Round, LineCap::Square][k / 2 % 3],
            join: [LineJoin::Miter, LineJoin::Round, LineJoin::Bevel][k % 3],
            miter_limit: 4.0,
            dashes: if k % 2 == 0 {
                vec![3.0, 2.0]
            } else {
                Vec::new()
            },
            dash_offset: 0.25,
            width_profile: None,
        });
        Case {
            flats: flatten(&path),
            rule,
            inverted: path.inverted,
            stroke,
            paint: [next(), next(), if k % 5 == 0 { 0.0 } else { next() }],
            ramped: k % 6 == 4,
            opacity: if k % 2 == 0 { 1.0 } else { next() },
            masked: k % 11 == 7,
            clipped: k % 13 == 9,
            blended: k % 9 == 8,
        }
    }

    /// `cover` of the canvas point `p`, one pixel at a time.
    fn one(cover: &Cover, p: [f64; 2]) -> f32 {
        match cover {
            Cover::Fill(fill) => fill.coverage(p),
            Cover::Stroke(stroke, opacity) => stroke.coverage(p) * opacity,
        }
    }

    /// Layers laid by runs and spans (paths, ramps and pictures, under clips
    /// and masks, blended or not) are each pixel covered, weighed and laid by
    /// itself.
    #[test]
    fn runs_lay_what_pixels_lay() {
        let mut next = dice(0x2545_f491_4f6c_dd1d);
        // Stretches of 0, of 1 and of anything.
        let mut stretched = |i: usize, run: usize| match (i / run) % 4 {
            0 => 0.0,
            1 | 2 => 1.0,
            _ => next(),
        };
        let mask = PlaneValue {
            rect: OUT,
            data: (0..OUT.pixels()).map(|i| stretched(i, 23)).collect(),
            role: PlaneRole::Coverage,
        };
        // A picture larger than what is laid, and one channel of it.
        let whole = Rect::new(0, 0, CANVAS[0], CANVAS[1]);
        let picture_alpha: Vec<f32> = (0..whole.pixels()).map(|i| stretched(i, 37)).collect();
        let picture: Vec<f32> = (0..whole.pixels() * 3).map(|_| next()).collect();
        let ramp = RampFill {
            canvas: CANVAS,
            to_ramp: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            shape: RampShape::Linear {
                from: [40.0, 10.0],
                to: [220.0, 60.0],
            },
            spread: RampSpread::Pad,
            stops: [(0.0, 0.0), (0.4, 1.0), (1.0, 0.6)]
                .map(|(position, alpha)| RampStop {
                    position,
                    colour: [position, 0.3, 1.0 - position],
                    alpha,
                })
                .to_vec(),
        };
        let multiply = Blend {
            mode: BlendMode::Multiply,
            space: GradeSpace::LinearWorking,
        };
        let plan = grade_run::plan_blend(&multiply, "blend", false, None).expect("a plan");
        let threads = par::Threads::Scoped(3);
        for (trial, scale) in (0..12).zip(
            [Rational { num: 1, den: 1 }, Rational { num: 3, den: 2 }]
                .into_iter()
                .cycle(),
        ) {
            let proxy = Proxy::of(CANVAS, scale);
            let cases: Vec<Case> = (0..14).map(|k| case(&mut next, k + trial * 5)).collect();
            // The path each clipped layer is clipped to, after them all.
            let clip = case(&mut next, 0);
            let paths: Vec<Traced> = cases
                .iter()
                .chain(std::iter::once(&clip))
                .map(|c| Traced {
                    flats: &c.flats,
                    rule: c.rule,
                    inverted: c.inverted,
                    stroke: c.stroke.as_ref(),
                    proxy,
                    view: OUT,
                    field: "shapes",
                    cover: OnceLock::new(),
                })
                .collect();
            file(&paths, &threads, Cancel::NONE).expect("filed");
            let layers: Vec<Layer> = cases
                .iter()
                .enumerate()
                .map(|(k, c)| Layer {
                    paint: match (k + trial) % 10 {
                        2 => Paint::Picture {
                            rgb: &picture[..whole.pixels() * if k % 4 < 2 { 3 } else { 1 }],
                            alpha: (trial % 3 != 0).then_some(&picture_alpha[..]),
                            rect: whole,
                            channels: if k % 4 < 2 { 3 } else { 1 },
                        },
                        6 => Paint::Ramp {
                            ramp: &ramp,
                            rows: [[1.0, 0.1, -3.0], [0.0, 1.0, 0.0]],
                            proxy,
                        },
                        _ => Paint::Path {
                            path: k,
                            paint: if c.ramped {
                                ResolvedPaint::Linear {
                                    stops: vec![
                                        GradientStopPaint {
                                            position: 0.0,
                                            colour: c.paint,
                                        },
                                        GradientStopPaint {
                                            position: 1.0,
                                            colour: [0.1, 0.5, 0.9],
                                        },
                                    ],
                                    start: [0.0, 0.0],
                                    end: [90.0, 60.0],
                                }
                            } else {
                                ResolvedPaint::Solid(c.paint)
                            },
                        },
                    },
                    clips: if c.clipped {
                        vec![cases.len()]
                    } else {
                        Vec::new()
                    },
                    mask: c.masked.then_some(&mask),
                    opacity: c.opacity,
                    area: OUT,
                    blend: c.blended.then_some(&plan),
                    dissolve: None,
                    step: k,
                    own: None,
                })
                .collect();

            // Clear, opaque and part-clear pixels under.
            let mut rgb: Vec<f32> = (0..OUT.pixels() * 3).map(|_| next()).collect();
            let mut alpha: Vec<f32> = (0..OUT.pixels())
                .map(|i| match (i / 40 + trial) % 3 {
                    0 => 0.0,
                    1 => 1.0,
                    _ => next(),
                })
                .collect();
            let (mut want_rgb, mut want_alpha) = (rgb.clone(), alpha.clone());
            let mut written = 0;
            for layer in &layers {
                for (i, (px, ab)) in want_rgb
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(&mut want_alpha)
                    .enumerate()
                {
                    let x = OUT.x + (i % OUT.width as usize) as i64;
                    let y = OUT.y + (i / OUT.width as usize) as i64;
                    let centre = [x as f64 + 0.5, y as f64 + 0.5];
                    let p = proxy.point(centre);
                    let (over, a) = match &layer.paint {
                        Paint::Path { path, paint } => {
                            let cov = one(paths[*path].cover.get().expect("filed"), p);
                            if cov <= 0.0 {
                                continue;
                            }
                            let c = paint.at(p);
                            ([c[0], c[1], c[2]], cov * c[3])
                        }
                        Paint::Ramp { ramp, rows, proxy } => {
                            let [r, g, b, a] = ramp.painter(*rows).at(proxy.point(centre));
                            ([r, g, b], a)
                        }
                        Paint::Picture {
                            rgb,
                            alpha,
                            rect,
                            channels,
                        } => {
                            let k =
                                (y - rect.y) as usize * rect.width as usize + (x - rect.x) as usize;
                            let c = match channels {
                                1 => [rgb[k]; 3],
                                _ => [rgb[k * 3], rgb[k * 3 + 1], rgb[k * 3 + 2]],
                            };
                            (c, alpha.map_or(1.0, |a| a[k]))
                        }
                    };
                    let mut s = layer.opacity * a;
                    for &m in &layer.clips {
                        s *= one(paths[m].cover.get().expect("filed"), p).max(0.0);
                    }
                    if let Some(m) = layer.mask {
                        s *= m.data[i];
                    }
                    if s <= 0.0 {
                        continue;
                    }
                    let bl = match layer.blend {
                        Some(plan) => grade_run::blended(plan, px, &over, 3, 1)
                            .expect("blended")
                            .into_owned(),
                        None => over.to_vec(),
                    };
                    *ab = lay_over(px, &over, &bl, s, *ab);
                    written += 4;
                }
            }

            let saw = lay(
                &paths,
                &layers,
                OUT,
                (&mut rgb, &mut alpha),
                &threads,
                Cancel::NONE,
                "shapes",
            )
            .expect("laid");
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&rgb), bits(&want_rgb), "trial {trial}");
            assert_eq!(bits(&alpha), bits(&want_alpha), "trial {trial}");
            assert_eq!((saw.samples, saw.made), (written, None), "trial {trial}");
        }
    }
}
