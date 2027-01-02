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

use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use super::composite::{dissolved, joined_colour, lay_over};
use super::document::ramp_fill::RampFill;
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
use crate::vector_tiles::{self, Fill, Scratch};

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
    fn at(&self, p: [f64; 2], tile: &mut Option<(usize, Option<f32>)>) -> f32 {
        match self {
            Cover::Fill(fill) => fill.coverage_held(p, tile),
            Cover::Stroke(stroke, opacity) => stroke.coverage(p) * opacity,
        }
    }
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

/// The planes layers are laid on: `under` on `out` (RGB, checked by the
/// caller), or clear.
pub(crate) fn planes(
    under: Option<&Arc<ImageValue>>,
    out: Rect,
    threads: &par::Threads,
) -> Result<(Vec<f32>, Vec<f32>), PixlError> {
    let n = out.pixels();
    Ok(match under {
        Some(u) => {
            let u = ImageValue::cut_on(u, out, threads)?;
            let alpha = match &u.alpha {
                Some(a) => copy_on(a.cpu()?, threads),
                None => vec![1.0; n],
            };
            (copy_on(u.rgb.cpu()?, threads), alpha)
        }
        None => (vec![0.0; n * 3], vec![0.0; n]),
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
                    .map(|&m| Ok((&paths[m], paths[m].cover.get().ok_or_else(no_cover)?)))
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
                match &layer.paint {
                    Paint::Path { path, paint } => {
                        let t = &paths[*path];
                        let cover = t.cover.get().ok_or_else(no_cover)?;
                        let mut held = None;
                        tile.lay(|x, y| {
                            let p = t.proxy.point([x as f64 + 0.5, y as f64 + 0.5]);
                            let cov = cover.at(p, &mut held);
                            (cov > 0.0).then(|| {
                                let c = paint.at(p);
                                ([c[0], c[1], c[2]], cov * c[3])
                            })
                        })?;
                    }
                    Paint::Ramp { ramp, rows, proxy } => tile.lay(|x, y| {
                        let p = proxy.point([x as f64 + 0.5, y as f64 + 0.5]);
                        let c = ramp.at(ramp.along(rows.map(|r| r[0] * p[0] + r[1] * p[1] + r[2])));
                        Some(([c[0], c[1], c[2]], c[3]))
                    })?,
                    Paint::Picture {
                        rgb,
                        alpha,
                        rect,
                        channels,
                    } => tile.lay(|x, y| {
                        let k = (y - rect.y) as usize * rect.width as usize + (x - rect.x) as usize;
                        let c = match channels {
                            1 => [rgb[k]; 3],
                            _ => [rgb[k * 3], rgb[k * 3 + 1], rgb[k * 3 + 2]],
                        };
                        Some((c, alpha.map_or(1.0, |a| a[k])))
                    })?,
                }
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
    /// Lay the layer, `sample` giving the straight colour and alpha of a
    /// pixel, `None` where there is nothing.
    fn lay(
        &mut self,
        mut sample: impl FnMut(i64, i64) -> Option<([f32; 3], f32)>,
    ) -> Result<(), PixlError> {
        let (layer, at) = (self.layer, self.at);
        if at.is_empty() {
            return Ok(());
        }
        let Some(plan) = layer.blend else {
            for y in at.y..at.bottom() {
                for x in at.x..at.right() {
                    if let Some((c, s)) = self.weigh(x, y, &mut sample) {
                        self.put(x, y, &c, &c, s);
                    }
                }
            }
            return Ok(());
        };
        // The blend takes the tile whole: what lies under and over, then each
        // pixel is laid.
        let (n, w) = (at.pixels(), at.width as usize);
        let (mut under, mut over, mut by) = (vec![0.0; n * 3], vec![0.0; n * 3], vec![0.0; n]);
        for (j, y) in (at.y..at.bottom()).enumerate() {
            let from = self.place(at.x, y) * 3;
            under[j * w * 3..(j + 1) * w * 3].copy_from_slice(&self.rgb[from..from + w * 3]);
            for (i, x) in (at.x..at.right()).enumerate() {
                if let Some((c, s)) = self.weigh(x, y, &mut sample) {
                    let k = j * w + i;
                    over[k * 3..k * 3 + 3].copy_from_slice(&c);
                    by[k] = s;
                }
            }
        }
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

    /// Where pixel `(x, y)` lies in the row's planes.
    fn place(&self, x: i64, y: i64) -> usize {
        (y - self.row.y) as usize * self.row.width as usize + (x - self.row.x) as usize
    }

    /// The colour the layer has at a pixel, and the `s` it is laid by.
    #[inline]
    fn weigh(
        &mut self,
        x: i64,
        y: i64,
        sample: &mut impl FnMut(i64, i64) -> Option<([f32; 3], f32)>,
    ) -> Option<([f32; 3], f32)> {
        let layer = self.layer;
        let (c, a) = sample(x, y)?;
        if layer.own.is_some() && !(c.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&a)) {
            self.saw.own = layer.own;
        }
        let mut s = layer.opacity * a;
        let mut clipped = None;
        for &(clip, cover) in &self.clips {
            let here = clip.view.intersect(Rect::new(x, y, 1, 1));
            let v = match here.is_empty() {
                true => 0.0,
                false => cover.at(
                    clip.proxy.point([x as f64 + 0.5, y as f64 + 0.5]),
                    &mut None,
                ),
            };
            let v = if v <= 0.0 { 0.0 } else { v };
            clipped = Some(clipped.map_or(v, |held: f32| held * v));
        }
        if let Some(clipped) = clipped {
            s *= clipped;
        }
        if let Some(m) = layer.mask {
            let k = (y - m.rect.y) as usize * m.rect.width as usize + (x - m.rect.x) as usize;
            s *= m.data[k];
        }
        if let Some(frame) = layer.dissolve {
            s = dissolved(s, frame, x, y);
        }
        Some((c, s))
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
            let step = self.layer.step;
            self.saw.made = Some(self.saw.made.map_or(step, |held| held.min(step)));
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
        let (mut rgb, mut alpha) = planes(under, out, &cx.threads)?;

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
