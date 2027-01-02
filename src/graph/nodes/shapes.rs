//! `Shapes`: many filled and stroked paths drawn by one node, what a
//! `PathLiteral`, a `VectorFill` or `VectorStroke` and a `Composite` (Normal in
//! linear light, the shape's opacity) of each in turn makes, sample for sample.
//! Their coverage, their paint and the source-over are used, not copied.
//!
//! The processor outlines and files the shapes that can mark what is asked,
//! bins them to rows of tiles once, and each row lays its own in order, so no
//! pixel sees them out of order. The device lays them as one run of paths
//! (`gpu::kernels::shapes`).

use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use super::composite::{joined_colour, lay_over};
use super::document::{DOCUMENT_COLOUR, Proxy, path_ink, run_ctx};
use crate::document::{
    Bounds, Flat, NOWHERE, ResolvedPaint, VectorPaint, VectorPath, VectorStroke, flatten, union,
    validate_paint, validate_path, validate_stroke,
};
use crate::error::PixlError;
use crate::gpu::kernels::LEAF_KNOTS;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Kept, NodeKind, Op, Pixels, PlanCx, PortSpec, Reach,
    Rect, Value, ValueType, unlike,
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

/// A layer of a shape in view, on the processor.
struct Laid<'a> {
    shape: &'a Shape,
    layer: ShapeLayer<'a>,
    flats: &'a [Flat],
    /// The pixels of the rectangle made that it may touch; never empty.
    area: Rect,
    paint: ResolvedPaint,
    cover: OnceLock<Cover<'a>>,
}

/// A layer's coverage, filed.
enum Cover<'a> {
    Fill(Fill),
    Stroke(vector_tiles::Stroke<'a>, f32),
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
        let n = out.pixels();
        let (mut rgb, mut alpha) = match under {
            Some(u) => {
                let u = ImageValue::cut_on(u, out, &cx.threads)?;
                let alpha = match &u.alpha {
                    Some(a) => copy_on(a.cpu()?, &cx.threads),
                    None => vec![1.0; n],
                };
                (copy_on(u.rgb.cpu()?, &cx.threads), alpha)
            }
            None => (vec![0.0; n * 3], vec![0.0; n]),
        };

        let canvas = [self.width, self.height];
        let scale = cx.plan.scale;
        let proxy = Proxy::of(canvas, scale);
        let (cancel, field) = (cx.cancel, cx.field.as_str());
        let seen: Vec<&Shape> = self
            .shapes
            .iter()
            .filter(|s| s.in_view(canvas, scale, out))
            .map(|s| &**s)
            .collect();
        let knots = seen.iter().map(|s| s.knots()).sum();
        let flats = par::map_shared(&seen, knots, LEAF_KNOTS, &cx.threads, |s, _: &mut (), _| {
            flatten(&s.path)
        });

        let run = run_ctx(cx, canvas);
        let mut laid = Vec::new();
        for (&shape, flats) in seen.iter().zip(&flats) {
            for layer in shape.layers() {
                let boxes = flats.iter().map(|f| f.bounds);
                let area = shape.mark(layer, boxes, canvas, scale).intersect(out);
                if area.is_empty() {
                    continue;
                }
                let paint = match layer {
                    ShapeLayer::Fill(paint) => paint,
                    ShapeLayer::Stroke(stroke) => &stroke.paint,
                };
                laid.push(Laid {
                    shape,
                    layer,
                    flats,
                    area,
                    // No `Pattern`, so no field is ever named.
                    paint: ResolvedPaint::resolve(paint, "shapes", &run)?,
                    cover: OnceLock::new(),
                });
            }
        }
        let points = laid.iter().flat_map(|l| l.flats).map(|f| f.pts.len()).sum();
        let filed = par::map_shared(
            &laid,
            points,
            LEAF_KNOTS,
            &cx.threads,
            |l, scratch: &mut Scratch, within| {
                let threads = par::Threads::Scoped(within as u32);
                let view = (l.area, proxy.per_canvas);
                let cover = match l.layer {
                    ShapeLayer::Fill(_) => Cover::Fill(Fill::new(
                        l.flats,
                        l.shape.path.fill_rule,
                        l.shape.path.inverted,
                        view,
                        &threads,
                        cancel,
                        field,
                        scratch,
                    )?),
                    ShapeLayer::Stroke(s) => Cover::Stroke(
                        vector_tiles::Stroke::new(
                            l.flats, s, view, &threads, cancel, field, scratch,
                        )?,
                        s.opacity,
                    ),
                };
                // Each layer is given to one run once.
                l.cover.get_or_init(|| cover);
                Ok::<(), PixlError>(())
            },
        );
        filed.into_iter().collect::<Result<(), _>>()?;

        let width = out.width as usize;
        let mut bins: Vec<Vec<usize>> = vec![Vec::new(); (out.height as usize).div_ceil(TILE)];
        for (k, l) in laid.iter().enumerate() {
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
        let work = laid.iter().map(|l| l.area.pixels()).sum();
        let drawn = par::map_shared(
            &rows,
            work,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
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
                for &k in &bins[*band] {
                    let l = &laid[k];
                    let Some(cover) = l.cover.get() else {
                        return Err(PixlError::invariant(field, "a shape with no coverage"));
                    };
                    let at = l.area.intersect(row);
                    let mut tile = None;
                    for y in at.y..at.bottom() {
                        let line = (y - row.y) as usize * width;
                        for x in at.x..at.right() {
                            let p = proxy.point([x as f64 + 0.5, y as f64 + 0.5]);
                            let cov = match cover {
                                Cover::Fill(fill) => fill.coverage_held(p, &mut tile),
                                Cover::Stroke(stroke, opacity) => stroke.coverage(p) * opacity,
                            };
                            if cov <= 0.0 {
                                continue;
                            }
                            let c = l.paint.at(p);
                            let i = line + (x - row.x) as usize;
                            alpha[i] = lay_over(
                                &mut rgb[i * 3..i * 3 + 3],
                                &c[..3],
                                &c[..3],
                                l.shape.opacity * (cov * c[3]),
                                alpha[i],
                            );
                        }
                    }
                }
                Ok::<(), PixlError>(())
            },
        );
        drawn.into_iter().collect::<Result<(), _>>()?;
        drop(rows);
        Ok(Value::Image(Arc::new(ImageValue::new(
            out,
            3,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            colour,
        ))))
    }
}
