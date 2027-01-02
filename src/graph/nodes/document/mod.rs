//! Document layer content as nodes: every kind `DocumentLayerKind` rasterises
//! (gradients, vector fills and strokes, text outlines, the paint family,
//! pictures), the path operations on `Geometry`, the layer styles' building
//! blocks, liquify and warp grids, seam carving and the adjustment. A
//! document is these nodes under `Composite`s: see
//! `graph::lower::document::graph_from_document`.
//!
//! **Layer space is the canvas grid.** A content node states the `canvas`
//! (the document's `[width, height]`) it paints on: its extent is
//! `(0, 0, width, height)` and its geometry is in canvas pixels. A
//! `Geometry` value is evaluated, never planned (only Scalar, Vector,
//! Transform and Camera are plan-time parameters), so a node that paints a
//! path cannot take its extent from it; the canvas is stated instead, and a
//! fill or stroke that only `Composite`s read is made around its path alone
//! (`Op::ink`). Pixel quantities
//! (widths, radii, offsets) are canvas pixels. **A proxy render's `scale`**
//! (`PlanCx::scale`) is applied three ways. The nodes that paint from
//! formulas (`LinearGradientFill`, `RadialGradientFill`, `RampFill`, `VectorFill`,
//! `VectorStroke`, `PaintFill`) state the canvas scaled (each side rounded,
//! at least 1) as their extent and sample the formula at the canvas point a
//! device pixel stands for ([`Proxy`]), so every width, radius and offset
//! scales by itself. A `Solid`'s and a `Crop`'s rectangle scale, and a
//! `Place` moves by scaled pixels. The plane operations that carry a pixel quantity
//! (`PlaneBlur.sigma`, `PlaneOffset.offset`, `PlaneStrokeBand.width`,
//! `PlaneBevel.size`) multiply it by the scale. The nodes that rasterise on
//! the canvas grid itself (`PaintStrokes`, `EraseStrokes`, `PatternPaint`,
//! `Smudge`, `Mixer`, `TileImage`, `Liquify`, `WarpGrid`, `SeamCarve`)
//! refuse any scale but 1/1 by `scale` ([`unit_scale`]): a proxy of a
//! brush stroke is a different stroke, so render those at full size.
//!
//! Colours are linear PixlRGB triples, as the document states them; images
//! out are `ColourState { headroom_nits: None, referred: Display }`.

use std::borrow::Cow;
use std::sync::Arc;

use crate::color::mask::BrushStrokes;
use crate::document::{Bounds, Content, NOWHERE, ResolvedPaint, RunCtx, strokes_window, union};
use crate::error::PixlError;
use crate::graph::{
    ColourState, EvalCx, Geometry, ImageValue, Ink, Pixels, PlaneRole, PlaneValue, Rect, Referred,
    Value,
};
use crate::limits::Cap;
use crate::par;
use crate::time::Rational;

/// What every document image is: SDR, display-referred.
pub(crate) const DOCUMENT_COLOUR: ColourState = ColourState {
    headroom_nits: None,
    referred: Referred::Display,
    unbounded: false,
};

/// The part of `canvas` at `scale` that a path lying within `boxes` (its
/// flattened outline's, or its knots' and handles'), drawn with a reach of
/// `grow` canvas pixels, can mark; `None` when it may mark any of it (an
/// `inverted` path the node fills outside of, a point that is no number).
pub(crate) fn path_ink(
    boxes: impl Iterator<Item = Bounds>,
    inverted: bool,
    (canvas, grow, inverts): ([u32; 2], f64, bool),
    scale: Rational,
) -> Option<Rect> {
    if inverts && inverted {
        return None;
    }
    let [[x0, y0], [x1, y1]] = boxes.fold(NOWHERE, union);
    if x0 > x1 {
        return Some(Rect::new(0, 0, 0, 0));
    }
    if ![x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
        return None;
    }
    let proxy = Proxy::of(canvas, scale);
    let [px, py] = proxy.per_canvas;
    let (w, h) = (f64::from(proxy.rect.width), f64::from(proxy.rect.height));
    let device = |v: f64, per: f64, side: f64| (v * per).clamp(0.0, side);
    Some(Rect::around(
        device(x0 - grow, px, w),
        device(y0 - grow, py, h),
        device(x1 + grow, px, w),
        device(y1 + grow, py, h),
    ))
}

/// The canvas as the extent of a content node.
pub(crate) fn canvas_rect(canvas: [u32; 2]) -> Rect {
    Rect::new(0, 0, canvas[0], canvas[1])
}

/// A proxy render's view of a canvas: the canvas scaled by the render's
/// `scale` (each side rounded, at least 1), and the map from a device pixel
/// to the canvas point it stands for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Proxy {
    rect: Rect,
    /// Device pixels per canvas pixel on each axis (the rounded side over
    /// the canvas side).
    pub(crate) per_canvas: [f64; 2],
}

impl Proxy {
    pub(crate) fn of(canvas: [u32; 2], scale: Rational) -> Proxy {
        let side = |n: u32| ((f64::from(n) * scale.to_f64()).round() as u32).max(1);
        let (w, h) = (side(canvas[0]), side(canvas[1]));
        Proxy {
            rect: Rect::new(0, 0, w, h),
            per_canvas: [
                f64::from(w) / f64::from(canvas[0]),
                f64::from(h) / f64::from(canvas[1]),
            ],
        }
    }

    /// The canvas at this scale: the node's extent.
    pub(crate) fn rect(&self) -> Rect {
        self.rect
    }

    /// Half the sides of one device pixel, in canvas pixels.
    pub(crate) fn half(&self) -> [f64; 2] {
        self.per_canvas.map(|v| 0.5 / v)
    }

    /// The device pixels whose squares can meet the canvas box `[x0, y0, x1,
    /// y1]`, with one to spare on every side; none for an empty box.
    pub(crate) fn pixels(&self, [x0, y0, x1, y1]: [f64; 4]) -> Rect {
        let [px, py] = self.per_canvas;
        let held = |v: f64| v.clamp(-1e9, 1e9);
        Rect::around(
            held(x0 * px) - 1.0,
            held(y0 * py) - 1.0,
            held(x1 * px) + 1.0,
            held(y1 * py) + 1.0,
        )
    }

    /// The canvas point a device point stands for.
    pub(crate) fn point(&self, p: [f64; 2]) -> [f64; 2] {
        [p[0] / self.per_canvas[0], p[1] / self.per_canvas[1]]
    }
}

/// Refuse a proxy scale other than 1/1, by `scale`: `node` rasterises on the
/// canvas grid and has no honest proxy.
pub(crate) fn unit_scale(scale: Rational, node: &str) -> Result<(), PixlError> {
    if scale != Rational::raw(1, 1) {
        return Err(PixlError::invalid(
            "scale",
            format!(
                "{node} rasterises on the canvas grid and has no proxy: render it at scale 1/1"
            ),
        ));
    }
    Ok(())
}

/// Refuse a canvas with no pixels.
pub(crate) fn check_canvas(canvas: [u32; 2]) -> Result<(), PixlError> {
    if canvas[0] == 0 || canvas[1] == 0 {
        return Err(PixlError::invalid("canvas", "must be at least 1 × 1"));
    }
    Ok(())
}

/// The document executor's run context for a node on `canvas`.
pub(crate) fn run_ctx<'a>(cx: &'a EvalCx, canvas: [u32; 2]) -> RunCtx<'a> {
    RunCtx {
        threads: cx.threads.workers(),
        cap: Cap::new(cx.limits, &cx.field),
        width: canvas[0],
        height: canvas[1],
        rect: cx.rect,
        cache: cx.cache,
    }
}

/// The [`Ink`] of brush strokes on a `canvas`: the pixels within `extent`
/// radii of a dab ([`strokes_window`]).
pub(crate) fn strokes_ink(strokes: &BrushStrokes, [w, h]: [u32; 2], grow: [f64; 2]) -> Ink {
    let b = strokes_window(strokes, w, h, grow);
    Ink::Within(b.map_or(Rect::new(0, 0, 0, 0), |b| {
        Rect::new(b.x.into(), b.y.into(), b.width, b.height)
    }))
}

/// Straight colour and alpha planes on `rect` as an image (no alpha plane
/// when every alpha is exactly 1).
fn straight_image(rect: Rect, rgb: Vec<f32>, alpha: Vec<f32>) -> ImageValue {
    let opaque = alpha.iter().all(|&a| a == 1.0);
    ImageValue::new(
        rect,
        3,
        Pixels::Cpu(rgb),
        (!opaque).then_some(Pixels::Cpu(alpha)),
        DOCUMENT_COLOUR,
    )
}

/// Straight RGBA samples on `rect` as an image ([`straight_image`]), split on
/// the caller's threads.
pub(crate) fn image_of_rgba(rgba: &[f32], rect: Rect, threads: &par::Threads) -> ImageValue {
    let n = rect.pixels();
    let from = rgba.as_chunks::<4>().0;
    let mut rgb = vec![0.0f32; n * 3];
    par::for_each_run_min(
        &mut rgb,
        3,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            for (to, px) in run.as_chunks_mut::<3>().0.iter_mut().zip(&from[first..]) {
                to.copy_from_slice(&px[..3]);
            }
        },
    );
    let mut alpha = vec![0.0f32; n];
    par::for_each_run_min(
        &mut alpha,
        1,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            for (to, px) in run.iter_mut().zip(&from[first..]) {
                *to = px[3];
            }
        },
    );
    straight_image(rect, rgb, alpha)
}

/// A rasterised `Content` (layer space, origin integral) as an image on
/// `rect`: transparent outside the content.
pub(crate) fn image_of_content(c: &Content, rect: Rect, threads: &par::Threads) -> Value {
    let have = Rect::new(
        c.origin[0].round() as i64,
        c.origin[1].round() as i64,
        c.width,
        c.height,
    );
    // Content on the very rectangle asked is read where it lies.
    let rgba = if have == rect {
        Cow::Borrowed(c.data.as_slice())
    } else {
        let mut cut = vec![0.0f32; rect.pixels() * 4];
        if !have.is_empty() {
            crate::graph::copy_overlap(&c.data, have, &mut cut, rect, 4);
        }
        Cow::Owned(cut)
    };
    Value::Image(Arc::new(image_of_rgba(&rgba, rect, threads)))
}

/// The paint sampled over `rect`, times `coverage` (one value per pixel of
/// `rect`; `None` is 1), as an image: the paint's own alpha (a pattern
/// texel's) multiplies the coverage. Rows run on the caller's threads. A
/// solid paint is opaque, so an owned `coverage` becomes the alpha plane as it
/// stands.
pub(crate) fn paint_image(
    paint: &ResolvedPaint,
    coverage: Option<Cow<'_, [f32]>>,
    rect: Rect,
    proxy: &Proxy,
    threads: &par::Threads,
) -> Value {
    match (paint, coverage) {
        (ResolvedPaint::Solid(colour), Some(cover)) => {
            let mut rgb = vec![0.0f32; rect.pixels() * 3];
            par::for_each_run_min(
                &mut rgb,
                3,
                par::MIN_UNITS_PER_RUN,
                threads,
                |first, run| {
                    for (to, &c) in run.as_chunks_mut::<3>().0.iter_mut().zip(&cover[first..]) {
                        if c > 0.0 {
                            to.copy_from_slice(colour);
                        }
                    }
                },
            );
            let mut alpha = cover.into_owned();
            for a in &mut alpha {
                if *a <= 0.0 {
                    *a = 0.0;
                }
            }
            Value::Image(Arc::new(straight_image(rect, rgb, alpha)))
        }
        (paint, coverage) => colour_image(coverage.as_deref(), rect, proxy, threads, || {
            |p| paint.at(p)
        }),
    }
}

/// The straight colour and alpha `at` gives each canvas point, times
/// `coverage` (as [`paint_image`]), as an image.
pub(crate) fn colour_image<F: FnMut([f64; 2]) -> [f32; 4]>(
    coverage: Option<&[f32]>,
    rect: Rect,
    proxy: &Proxy,
    threads: &par::Threads,
    // Makes what one run of rows paints with.
    paint: impl Fn() -> F + Sync,
) -> Value {
    let w = rect.width as usize;
    let mut rgba = vec![0.0f32; rect.pixels() * 4];
    if w > 0 {
        par::for_each_run_min(
            &mut rgba,
            w * 4,
            par::min_rows(w),
            threads,
            |first, rows| {
                let mut at = paint();
                for (r, row) in rows.chunks_exact_mut(w * 4).enumerate() {
                    let y = rect.y as f64 + (first + r) as f64 + 0.5;
                    for (i, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let k = (first + r) * w + i;
                        let cov = coverage.map_or(1.0, |c| c[k]);
                        if cov <= 0.0 {
                            continue;
                        }
                        let c = at(proxy.point([rect.x as f64 + i as f64 + 0.5, y]));
                        px.copy_from_slice(&[c[0], c[1], c[2], cov * c[3]]);
                    }
                }
            },
        );
    }
    Value::Image(Arc::new(image_of_rgba(&rgba, rect, threads)))
}

/// A coverage plane from a per-pixel function of the pixel centre. `S` is what
/// a run of rows keeps from one pixel to the next.
pub(crate) fn coverage_from<S: Default>(
    rect: Rect,
    proxy: &Proxy,
    threads: &par::Threads,
    f: impl Fn(&mut S, [f64; 2]) -> f32 + Sync,
) -> Vec<f32> {
    let w = rect.width as usize;
    let mut out = vec![0.0f32; rect.pixels()];
    if w > 0 {
        par::for_each_run_min(&mut out, w, par::min_rows(w), threads, |first, rows| {
            let mut held = S::default();
            for (r, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = rect.y as f64 + (first + r) as f64 + 0.5;
                for (i, v) in row.iter_mut().enumerate() {
                    *v = f(&mut held, proxy.point([rect.x as f64 + i as f64 + 0.5, y]));
                }
            }
        });
    }
    out
}

/// A Coverage plane value.
pub(crate) fn plane_value(rect: Rect, data: Vec<f32>) -> Value {
    Value::Plane(Arc::new(PlaneValue {
        rect,
        data,
        role: PlaneRole::Coverage,
    }))
}

/// One step of path geometry: `Geometry` ports in (named by `ports`), one
/// `Geometry` out; used through [`path_op!`].
pub(crate) trait PathStep {
    /// The input port names, in order (one `Geometry` each).
    fn ports(&self) -> &'static [&'static str] {
        &["geometry"]
    }
    /// The result for `paths` (one per port). Errors name a payload field;
    /// `cx` carries the render's threads, cancel and limits.
    fn run(
        &self,
        paths: &[&Geometry],
        cx: &crate::graph::EvalCx<'_>,
    ) -> Result<crate::document::VectorPath, PixlError>;
}

/// The `Op` of a [`PathStep`] payload.
macro_rules! path_op {
    ($t:ty) => {
        impl crate::graph::Op for $t {
            fn ports(&self) -> Vec<crate::graph::PortSpec> {
                super::PathStep::ports(self)
                    .iter()
                    .map(|n| {
                        crate::graph::PortSpec::new(
                            n,
                            crate::graph::ValueType::Geometry,
                            crate::graph::Arity::Required,
                        )
                    })
                    .collect()
            }
            fn output(&self) -> crate::graph::ValueType {
                crate::graph::ValueType::Geometry
            }
            fn extent(
                &self,
                _cx: &crate::graph::PlanCx,
            ) -> Result<Option<crate::graph::Rect>, crate::error::PixlError> {
                Ok(None)
            }
            fn reach(
                &self,
                _out: crate::graph::Rect,
                _port: usize,
                _cx: &crate::graph::PlanCx,
            ) -> crate::graph::Reach {
                crate::graph::Reach::Whole
            }
            fn eval(
                &self,
                cx: &mut crate::graph::EvalCx,
                inputs: &crate::graph::Inputs,
            ) -> Result<crate::graph::Value, crate::error::PixlError> {
                let mut paths = Vec::new();
                for port in 0..super::PathStep::ports(self).len() {
                    match inputs.one(port) {
                        Some(crate::graph::Value::Geometry(p)) => paths.push(&**p),
                        Some(_) | None => {
                            return Err(crate::error::PixlError::invariant(
                                &cx.field,
                                "a path operation has no geometry",
                            ));
                        }
                    }
                }
                cx.cancel.check(&cx.field)?;
                let out = super::PathStep::run(self, &paths, cx)?;
                cx.cancel.check(&cx.field)?;
                Ok(out.into())
            }
        }
    };
}

pub mod adjustment;
pub mod erase_strokes;
pub mod linear_gradient_fill;
pub mod liquify;
pub mod mixer;
pub mod paint_fill;
pub mod paint_strokes;
pub mod path_arrowhead;
pub mod path_boolean;
pub mod path_group;
pub mod path_literal;
pub mod path_live_shape;
pub mod path_offset;
pub mod path_outline_stroke;
pub mod path_rounded_corners;
pub mod path_simplify;
pub mod pattern_paint;
pub mod plane_bevel;
pub mod plane_blur;
pub mod plane_offset;
pub mod plane_stroke_band;
pub mod radial_gradient_fill;
pub mod ramp_fill;
pub mod raster_image;
pub mod seam_carve;
pub mod smudge;
pub mod tile_image;
pub mod vector_fill;
pub mod vector_network_paths;
pub mod vector_stroke;
pub mod warp_grid;

#[cfg(test)]
mod tests {
    use super::*;

    /// A solid paint's alpha is its coverage and its colour lies where that
    /// is above 0; with every alpha 1 there is no alpha plane.
    #[test]
    fn a_solid_paint_takes_its_coverage_as_alpha() {
        let rect = Rect::new(0, 0, 100, 90);
        let proxy = Proxy::of([100, 90], Rational::raw(1, 1));
        let paint = ResolvedPaint::Solid([0.25, 0.5, 0.75]);
        let cases: [(&str, fn(usize) -> f32); 3] = [
            ("empty, part and whole", |k| (k % 5) as f32 / 4.0),
            ("all covered", |_| 1.0),
            ("none covered", |_| 0.0),
        ];
        for (name, cover) in cases {
            let cov: Vec<f32> = (0..rect.pixels()).map(cover).collect();
            let value = paint_image(
                &paint,
                Some(cov.as_slice().into()),
                rect,
                &proxy,
                &par::Threads::Scoped(3),
            );
            let Value::Image(image) = value else {
                panic!("{name}: no image");
            };
            let rgb: Vec<f32> = cov
                .iter()
                .flat_map(|&c| if c > 0.0 { [0.25, 0.5, 0.75] } else { [0.0; 3] })
                .collect();
            assert_eq!(image.rgb.cpu().unwrap(), rgb, "{name}");
            let alpha = image.alpha.as_ref().map(|a| a.cpu().unwrap());
            let opaque = cov.iter().all(|&c| c == 1.0);
            assert_eq!(alpha, (!opaque).then_some(cov.as_slice()), "{name}");
        }
    }
}
