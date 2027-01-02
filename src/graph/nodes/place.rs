//! `Place`: an image placed through a Transform (and an optional camera)
//! into the canvas, resampled by `crate::warp::warp` — the one sampler.
//!
//! The image is a plane at `z = 0` in its own canvas coordinates; the
//! `transform` input maps its points `(u, v, 0, 1)` into the canvas frame
//! (x right, y down, z into the screen: every 2D layer's pose). With no
//! `camera` the canvas frame's `(x, y)` is the output pixel (orthographic,
//! depth ignored). With a `camera` (a `Camera` node's value, the one camera
//! type `SceneRender` also draws through) the canvas frame is carried into
//! the world (`CANVAS_TO_WORLD`) and projected onto the camera's frame.
//! Under all of it a plane is a homography `H` from `(u, v, 1)` to the
//! output; each output pixel's centre is mapped back through `H⁻¹` and
//! sampled there, with the warp's taps widened where `H⁻¹` minifies.
//! Outside the image is transparent (a one-pixel transparent border is
//! added so the warp's edge clamp reads alpha 0), and so is any pixel whose
//! point of the plane lies outside the camera's near and far planes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::still::Coded;
use super::transform3::{IDENTITY, inv3};
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::graph::value::{CANVAS_TO_WORLD, CameraValue, DepthOfField};
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Ink, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect,
    Value, ValueType,
};
use crate::par;
use crate::request::{Depth, Resampler};
use crate::time::Rational;
use crate::warp::{self, Axes, RowAlpha, RowSource, Sample, WarpSource};

/// A picture moved by a Transform into the canvas, seen through an optional camera.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Place {
    /// Nearest, Bilinear, CatmullRom or Lanczos3.
    pub resampler: Resampler,
}

pub(crate) const IMAGE: usize = 0;
const TRANSFORM: usize = 1;
const CAMERA: usize = 2;

/// The camera value on `port`, if one is connected.
pub(crate) fn camera_on<'a>(cx: &PlanCx<'a>, port: usize) -> Option<&'a Arc<CameraValue>> {
    match cx.value(port) {
        Some(Value::Camera(c)) => Some(c),
        _ => None,
    }
}

/// A plane's map onto the output: `h` (row-major 3×3) from the plane's
/// canvas `(u, v, 1)` to output pixels, homogeneous; `depth` the view depth
/// at `(u, v)` as `depth · (u, v, 1)`; `clip` the depths drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PlaneMap {
    pub h: [f64; 9],
    pub depth: [f64; 3],
    pub clip: (f64, f64),
}

impl PlaneMap {
    /// No camera: the canvas frame's `(x, y)` under `model`, every depth drawn.
    pub(crate) fn canvas(model: &[f64; 16]) -> PlaneMap {
        let row = |r: usize| [model[r], model[4 + r], model[12 + r]];
        let (x, y) = (row(0), row(1));
        PlaneMap {
            h: [x[0], x[1], x[2], y[0], y[1], y[2], 0.0, 0.0, 1.0],
            depth: [0.0; 3],
            clip: (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// Through `camera` (pinhole), for a plane whose canvas points map to
    /// the world by `plane_to_world`.
    pub(crate) fn through(
        camera: &CameraValue,
        plane_to_world: &[f64; 16],
    ) -> Result<PlaneMap, PixlError> {
        let (h, depth) = camera.plane_homography(plane_to_world, [0.0, 0.0])?;
        Ok(PlaneMap {
            h,
            depth,
            clip: camera.depth_range(),
        })
    }

    /// This map between a proxy render's pictures, `scale` device pixels to
    /// a canvas pixel on the input and the output.
    pub(crate) fn scaled(self, scale: Rational) -> PlaneMap {
        let s = scale.to_f64();
        let by = [s, s, 1.0];
        PlaneMap {
            h: std::array::from_fn(|k| self.h[k] * by[k / 3] / by[k % 3]),
            depth: std::array::from_fn(|k| self.depth[k] / by[k]),
            clip: self.clip,
        }
    }

    /// The output is the input, sample for sample.
    pub(crate) fn is_identity(&self) -> bool {
        self.h == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            && self.depth[0] == 0.0
            && self.depth[1] == 0.0
            && self.clip.0 <= self.depth[2]
            && self.depth[2] <= self.clip.1
    }

    /// The output rectangle the plane `src` covers; refused when a corner
    /// lies at or behind the eye.
    pub(crate) fn extent(&self, src: Rect) -> Result<Rect, PixlError> {
        let b = mapped_box(&self.h, src)
            .ok_or_else(|| PixlError::invalid("inputs", "the image reaches behind the camera"))?;
        Ok(Rect::around(b[0], b[1], b[2], b[3]))
    }

    /// `img` placed onto `out`; at the identity, its own samples cut.
    pub(crate) fn place(
        &self,
        img: &Arc<ImageValue>,
        out: Rect,
        resampler: Resampler,
        threads: &crate::par::Threads,
    ) -> Result<Arc<ImageValue>, PixlError> {
        if self.is_identity() {
            return ImageValue::cut(img, out);
        }
        let back = self.inverse()?;
        match (back.axes(), warp::support_of(resampler)) {
            (Some(axes), Some(support)) => {
                let (window, ch) = (img.rect, usize::from(img.channels));
                let (w, h) = (window.width as usize, window.height as usize);
                let rgb = img.rgb.cpu()?;
                let a = match &img.alpha {
                    Some(a) => Some(a.cpu()?),
                    None => None,
                };
                let source = RowSource {
                    size: (w, h),
                    ch,
                    alpha: a.map_or(RowAlpha::Opaque, |_| RowAlpha::Premultiplied),
                    row: |(x, y): (usize, usize), colour: &mut [f32], alpha: &mut [f32]| {
                        let first = y * w + x;
                        let rgb = &rgb[first * ch..][..colour.len()];
                        let Some(a) = a else {
                            colour.copy_from_slice(rgb);
                            return;
                        };
                        alpha.copy_from_slice(&a[first..][..alpha.len()]);
                        let of = rgb.chunks_exact(ch).zip(alpha.iter());
                        for (to, (from, &a)) in colour.chunks_exact_mut(ch).zip(of) {
                            for (to, &v) in to.iter_mut().zip(from) {
                                *to = v * a;
                            }
                        }
                    },
                };
                let way = (axes, resampler, support);
                let placed = back.rows(&source, window, out, way, img.colour, threads);
                Ok(Arc::new(
                    placed.on_planes(img.planes).on_primaries(img.primaries),
                ))
            }
            (None, _) | (_, None) => {
                warp_image(img, out, resampler, threads, move |x, y| back.at(x, y))
            }
        }
    }

    /// The map turned round, as [`Self::place`] samples through it.
    pub(crate) fn inverse(&self) -> Result<Inverse, PixlError> {
        let inv = inv3(&self.h)
            .ok_or_else(|| PixlError::invalid("inputs", "the placement is singular"))?;
        // An affine map minifies alike everywhere. Where that is not at all,
        // the sampler widens nothing (with room for each pixel's rounding
        // under its 1 + 10⁻⁶), so the picture's one scale serves.
        let unit = source_at(&inv, 0.0, 0.0)
            .map(|s| s.1)
            .filter(|s| inv[6] == 0.0 && inv[7] == 0.0 && s.0.max(s.1) <= 1.0 + 0.5e-6);
        Ok(Inverse {
            inv,
            unit,
            depth: self.depth,
            clip: self.clip,
        })
    }
}

/// From an output pixel's centre back to the point of the plane it shows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Inverse {
    inv: [f64; 9],
    /// The minification everywhere, where it is one and widens nothing.
    unit: Option<(f64, f64)>,
    depth: [f64; 3],
    clip: (f64, f64),
}

impl Inverse {
    /// The source point output point `(x, y)` shows and the map's
    /// minification per source axis there; far outside where it shows none.
    pub(crate) fn at(&self, x: f64, y: f64) -> ((f64, f64), (f64, f64)) {
        let far_point = ((-1e9, -1e9), (1.0, 1.0));
        let at = match self.unit {
            Some(scale) => apply(&self.inv, x, y).map(|p| (p, scale)),
            None => source_at(&self.inv, x, y),
        };
        match at {
            Some(s) => {
                let d = self.depth[0] * s.0.0 + self.depth[1] * s.0.1 + self.depth[2];
                if (self.clip.0..=self.clip.1).contains(&d) {
                    s
                } else {
                    far_point
                }
            }
            None => far_point,
        }
    }

    /// Where each source axis moves along one output axis alone, which. Only
    /// exact zeros say so: then a source coordinate and its minification are
    /// the same numbers all along the other output axis (a zero times a
    /// coordinate adds nothing), so one of each stands for a column or a row.
    pub(crate) fn axes(&self) -> Option<Axes> {
        let m = &self.inv;
        let affine = m[6] == 0.0 && m[7] == 0.0 && m.iter().all(|v| v.is_finite());
        let level = self.depth[0] == 0.0
            && self.depth[1] == 0.0
            && (self.clip.0..=self.clip.1).contains(&self.depth[2]);
        if !(affine && level) {
            None
        } else if m[1] == 0.0 && m[3] == 0.0 {
            Some(Axes::Straight)
        } else if m[0] == 0.0 && m[4] == 0.0 {
            Some(Axes::Crossed)
        } else {
            None
        }
    }

    /// [`warp::warp_axes`] of `source`, which holds the canvas's `window`,
    /// onto `out`, as a picture in `colour`.
    fn rows<F>(
        &self,
        source: &RowSource<F>,
        window: Rect,
        out: Rect,
        (axes, resampler, support): (Axes, Resampler, usize),
        colour: ColourState,
        threads: &crate::par::Threads,
    ) -> ImageValue
    where
        F: Fn((usize, usize), &mut [f32], &mut [f32]) + Sync,
    {
        // Its border begins a pixel left of and above the window.
        let from = ((window.x - 1) as f64, (window.y - 1) as f64);
        let (xs, ys) = self.tables(axes, out, from);
        let (rgb, alpha) =
            warp::warp_axes(source, (resampler, support), threads, axes, &xs, &ys);
        let alpha = Some(Pixels::Cpu(alpha));
        ImageValue::new(out, source.ch as u8, Pixels::Cpu(rgb), alpha, colour)
    }

    /// [`warp::warp_axes`]'s two tables for `out`: each source axis's point,
    /// from `from`, and minification, at each pixel of the output axis it
    /// moves along — [`Self::at`]'s own numbers.
    fn tables(
        &self,
        axes: Axes,
        out: Rect,
        from: (f64, f64),
    ) -> (Vec<(f64, f64)>, Vec<(f64, f64)>) {
        let first = (out.x as f64 + 0.5, out.y as f64 + 0.5);
        let across = (0..out.width).map(|i| self.at(out.x as f64 + f64::from(i) + 0.5, first.1));
        let down = (0..out.height).map(|j| self.at(first.0, out.y as f64 + f64::from(j) + 0.5));
        let x = |(p, scale): ((f64, f64), (f64, f64))| (p.0 - from.0, scale.0);
        let y = |(p, scale): ((f64, f64), (f64, f64))| (p.1 - from.1, scale.1);
        match axes {
            Axes::Straight => (across.map(x).collect(), down.map(y).collect()),
            Axes::Crossed => (down.map(x).collect(), across.map(y).collect()),
        }
    }
}

impl Place {
    /// The plane's map from the plan's transform and camera, whose pixels are
    /// the canvas's: scaled to a proxy render's.
    pub(crate) fn map(&self, cx: &PlanCx) -> Result<PlaneMap, PixlError> {
        let model = cx.transform(TRANSFORM).unwrap_or(IDENTITY);
        let map = match camera_on(cx, CAMERA) {
            None => PlaneMap::canvas(&model),
            Some(cam) => {
                match cam.depth_of_field {
                    DepthOfField::Off => {}
                    DepthOfField::ThinLens { .. } => {
                        return Err(PixlError::invalid(
                            "inputs",
                            "Place draws through a pinhole; a camera with DepthOfField::ThinLens draws through SceneRender",
                        ));
                    }
                }
                PlaneMap::through(cam, &super::transform3::mul(&CANVAS_TO_WORLD, &model))?
            }
        };
        Ok(map.scaled(cx.scale))
    }

    /// The map turned round and its way through [`warp::warp_axes`], where
    /// this place reads its picture a row at a time.
    pub(crate) fn by_rows(&self, cx: &PlanCx) -> Option<(Inverse, Axes, usize)> {
        let map = self.map(cx).ok().filter(|m| !m.is_identity())?;
        let back = map.inverse().ok()?;
        Some((back, back.axes()?, warp::support_of(self.resampler)?))
    }

    /// [`Op::eval`] of a picture left as its codes ([`Coded`]), each row
    /// converted as it is summed and looked at there.
    pub(crate) fn read_rows(&self, cx: &EvalCx, src: &Coded) -> Result<Value, PixlError> {
        let (Some(out), Some((back, axes, support))) = (cx.rect, self.by_rows(&cx.plan)) else {
            return Err(PixlError::invariant(&cx.field, "no rows to place"));
        };
        let (window, ch) = (src.window, usize::from(src.image.channels));
        let size = (window.width as usize, window.height as usize);
        let stride = src.image.width as usize * ch;
        let first = window.y as usize * stride + window.x as usize * ch;
        let bad = AtomicBool::new(false);
        let source = RowSource {
            size,
            ch,
            alpha: RowAlpha::Opaque,
            row: |(x, y): (usize, usize), colour: &mut [f32], _: &mut [f32]| {
                let codes = &src.image.data[first + y * stride + x * ch..][..colour.len()];
                src.tables.ingest(codes, Depth::Eight, colour, 1);
                if !colour.iter().all(|v| v.is_finite()) {
                    bad.store(true, Ordering::Relaxed);
                }
            },
        };
        let way = (axes, self.resampler, support);
        let placed = back.rows(&source, window, out, way, src.colour, &cx.threads);
        if bad.load(Ordering::Relaxed) {
            return Err(PixlError::invariant(
                &src.field,
                "the picture holds a sample that is not a number",
            ));
        }
        let samples = size.0 * size.1 * ch;
        cx.checks.record(&src.field, None, samples, Duration::ZERO);
        Ok(Value::Image(Arc::new(
            placed.on_planes(src.planes).on_primaries(src.primaries),
        )))
    }
}

/// `m · (x, y, 1)` divided through, or `None` at or behind the eye.
fn apply(m: &[f64; 9], x: f64, y: f64) -> Option<(f64, f64)> {
    let w = m[6] * x + m[7] * y + m[8];
    (w > 1e-12).then(|| {
        (
            (m[0] * x + m[1] * y + m[2]) / w,
            (m[3] * x + m[4] * y + m[5]) / w,
        )
    })
}

/// The box `m` maps `r`'s corners into, `None` when one is behind the eye.
/// (A homography maps a rectangle in front of the eye to a convex
/// quadrilateral, so its corners bound it.)
pub(crate) fn mapped_box(m: &[f64; 9], r: Rect) -> Option<[f64; 4]> {
    let (x0, y0, x1, y1) = (r.x as f64, r.y as f64, r.right() as f64, r.bottom() as f64);
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
        let (u, v) = apply(m, x, y)?;
        b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
    }
    Some(b)
}

/// The source point for output point `(x, y)` and the map's minification
/// per source axis (`‖∇u‖`, `‖∇v‖` over one output pixel).
fn source_at(inv: &[f64; 9], x: f64, y: f64) -> Option<((f64, f64), (f64, f64))> {
    let p = apply(inv, x, y)?;
    let px = apply(inv, x + 1.0, y)?;
    let py = apply(inv, x, y + 1.0)?;
    let f = |a: f64, b: f64| (a * a + b * b).sqrt();
    Some((p, (f(px.0 - p.0, py.0 - p.0), f(px.1 - p.1, py.1 - p.1))))
}

/// A picture as the sampler reads it: premultiplied, inside a one-pixel
/// transparent border, so that the warp's edge clamp reads alpha 0.
pub(crate) struct Bordered {
    colour: Vec<f32>,
    alpha: Vec<f32>,
    ch: usize,
    /// With the border.
    width: usize,
    height: usize,
}

impl Bordered {
    /// `window` of `img`, which holds it.
    pub(crate) fn new(
        img: &ImageValue,
        window: Rect,
        threads: &crate::par::Threads,
    ) -> Result<Bordered, PixlError> {
        let ch = img.channels as usize;
        let (w, h) = (window.width as usize + 2, window.height as usize + 2);
        let mut colour = vec![0f32; w * h * ch];
        let mut alpha = vec![0f32; w * h];
        let rgb = img.rgb.cpu()?;
        let a = match &img.alpha {
            Some(a) => Some(a.cpu()?),
            None => None,
        };
        // The rows inside the border, each written inside it.
        let (inner_w, inner_h) = (window.width as usize, window.height as usize);
        let stride = img.rect.width as usize;
        let first_of = (window.y - img.rect.y) as usize * stride + (window.x - img.rect.x) as usize;
        par::for_each_run_min(
            &mut colour,
            w * ch,
            par::min_rows(w),
            threads,
            |first, run| {
                for (k, row) in run.chunks_exact_mut(w * ch).enumerate() {
                    let Some(y) = (first + k).checked_sub(1).filter(|&y| y < inner_h) else {
                        continue;
                    };
                    for x in 0..inner_w {
                        let (s, d) = (first_of + y * stride + x, x + 1);
                        let av = a.map_or(1.0, |a| a[s]);
                        for c in 0..ch {
                            row[d * ch + c] = rgb[s * ch + c] * av;
                        }
                    }
                }
            },
        );
        par::for_each_run_min(&mut alpha, w, par::min_rows(w), threads, |first, run| {
            for (k, row) in run.chunks_exact_mut(w).enumerate() {
                let Some(y) = (first + k).checked_sub(1).filter(|&y| y < inner_h) else {
                    continue;
                };
                let inner = &mut row[1..=inner_w];
                match a {
                    Some(a) => {
                        let from = first_of + y * stride;
                        inner.copy_from_slice(&a[from..from + inner_w]);
                    }
                    None => inner.fill(1.0),
                }
            }
        });
        Ok(Bordered {
            colour,
            alpha,
            ch,
            width: w,
            height: h,
        })
    }

    /// It as the sampler takes it: its first sample is a pixel left of and
    /// above the window.
    pub(crate) fn source(&self) -> WarpSource<'_> {
        WarpSource {
            colour: &self.colour,
            alpha: Some(&self.alpha),
            ch: self.ch,
            rect: MaskBounds {
                x: 0,
                y: 0,
                width: self.width as u32,
                height: self.height as u32,
            },
            canvas: (self.width as u32, self.height as u32),
        }
    }
}

/// `img` resampled onto `out` through an inverse map: `map(x, y)` takes an
/// output pixel centre (canvas pixels) to the source point it shows and the
/// map's minification per source axis (see `crate::warp`). The source is
/// premultiplied inside a one-pixel transparent border (so the warp's edge
/// clamp reads alpha 0): outside the image is transparent. The one image
/// sampler `Place` and the document's liquify and warp grids share.
pub(crate) fn warp_image(
    img: &Arc<ImageValue>,
    out: Rect,
    resampler: Resampler,
    threads: &crate::par::Threads,
    map: impl Fn(f64, f64) -> ((f64, f64), (f64, f64)) + Sync,
) -> Result<Arc<ImageValue>, PixlError> {
    let map = &map;
    let r = img.rect;
    let bordered = Bordered::new(img, r, threads)?;
    let (ox, oy) = ((r.x - 1) as f64, (r.y - 1) as f64);
    let size = (out.width, out.height);
    let (rgb, alpha) = warp::warp(&bordered.source(), size, resampler, threads, || {
        move |i: u32, j: u32| {
            let (x, y) = (
                out.x as f64 + f64::from(i) + 0.5,
                out.y as f64 + f64::from(j) + 0.5,
            );
            let ((u, v), scale) = map(x, y);
            let at = (u - ox, v - oy);
            Sample {
                at: [at; 3],
                scale: [scale; 3],
            }
        }
    });
    Ok(Arc::new(
        ImageValue::new(
            out,
            img.channels,
            Pixels::Cpu(rgb),
            alpha.map(Pixels::Cpu),
            img.colour,
        )
        .on_planes(img.planes)
        .on_primaries(img.primaries),
    ))
}

impl Op for Place {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("transform", ValueType::Transform, Arity::Required),
            PortSpec::new("camera", ValueType::Camera, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if warp::support_of(self.resampler).is_none() && self.resampler != Resampler::Nearest {
            return Err(PixlError::invalid(
                "resampler",
                "Ai is a model; state Nearest, Bilinear, CatmullRom or Lanczos3",
            ));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let Some(src) = cx.input_extent(IMAGE) else {
            return Ok(None);
        };
        Ok(Some(self.map(cx)?.extent(src)?))
    }

    /// The source box under `out`'s corners, grown by the kernel's
    /// support times the largest minification there.
    fn reach(&self, out: Rect, port: usize, cx: &PlanCx) -> Reach {
        if port != IMAGE {
            return Reach::Whole;
        }
        let Some(inv) = self.map(cx).ok().and_then(|m| inv3(&m.h)) else {
            return Reach::Whole;
        };
        let Some(b) = mapped_box(&inv, out) else {
            return Reach::Whole;
        };
        let (x0, y0, x1, y1) = (
            out.x as f64,
            out.y as f64,
            out.right() as f64,
            out.bottom() as f64,
        );
        let mut f = 1f64;
        for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
            match source_at(&inv, x, y) {
                Some((_, (fx, fy))) => f = f.max(fx).max(fy),
                None => return Reach::Whole,
            }
        }
        let support = warp::support_of(self.resampler).unwrap_or(1) as f64;
        Reach::Rect(Rect::around(b[0], b[1], b[2], b[3]).grow((support * f).ceil() as usize + 1))
    }

    fn ink(&self) -> Option<Ink> {
        Some(Ink::Moved(IMAGE))
    }

    /// Its taps reach a kernel's support past a pixel, in source pixels where
    /// it enlarges and in output ones where it does not; twice over, for a
    /// turned axis.
    fn moved(&self, from: Rect, cx: &PlanCx) -> Option<Rect> {
        let taps = warp::support_of(self.resampler).unwrap_or(1) + 1;
        let marked = self.map(cx).ok()?.extent(from.grow(taps)).ok()?;
        Some(marked.grow(2 * taps))
    }

    fn takes_short(&self, port: usize) -> Option<usize> {
        (port == IMAGE).then_some(0)
    }

    fn identity(&self, cx: &PlanCx) -> Option<usize> {
        self.map(cx)
            .ok()
            .filter(PlaneMap::is_identity)
            .map(|_| IMAGE)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(out)) = (inputs.image(IMAGE), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image to place"));
        };
        Ok(Value::Image(self.map(&cx.plan)?.place(
            img,
            out,
            self.resampler,
            &cx.threads,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Referred;
    use crate::par::Threads;

    /// Scales, flips, shifts and quarter turns take the tables a column and a
    /// row, and give the bits of the sampler that places its taps a pixel:
    /// every kernel, grey and RGB, whole and a region, on 1 and 7 threads.
    #[test]
    fn a_map_that_keeps_its_axes_is_the_general_sampler() {
        let colour = ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        };
        let mut seed = 0x2545_F491_u32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            f64::from(seed % 100_000) / 100_000.0
        };
        let bits = |p: &Pixels| -> Vec<u32> {
            let samples = p.cpu().unwrap().iter();
            samples.map(|v| v.to_bits()).collect()
        };
        let src = Rect::new(3, -2, 61, 47);
        for case in 0..48 {
            let channels = if case % 2 == 0 { 3u8 } else { 1 };
            let rgb = (0..src.pixels() * usize::from(channels))
                .map(|_| random() as f32)
                .collect();
            let alpha = (0..src.pixels()).map(|_| random() as f32).collect();
            // A third of them opaque, whose rows are their colour alone.
            let alpha = (case % 3 != 0).then_some(Pixels::Cpu(alpha));
            let img = Arc::new(ImageValue::new(
                src,
                channels,
                Pixels::Cpu(rgb),
                alpha,
                colour,
            ));
            let mut side = || {
                let flip = if random() < 0.5 { -1.0 } else { 1.0 };
                flip * (0.15 + random() * 3.0)
            };
            let (a, b) = (side(), side());
            let mut model = IDENTITY;
            if case % 4 < 2 {
                (model[0], model[5]) = (a, b);
            } else {
                (model[0], model[1], model[4], model[5]) = (0.0, a, b, 0.0);
            }
            (model[12], model[13]) = (random() * 40.0 - 20.0, random() * 40.0 - 20.0);
            let map = PlaneMap::canvas(&model);
            let back = map.inverse().unwrap();
            assert!(back.axes().is_some(), "{model:?}");
            let whole = map.extent(src).unwrap();
            let region = Rect::new(
                whole.x + i64::from(whole.width / 3),
                whole.y + i64::from(whole.height / 4),
                (whole.width / 2).max(1),
                (whole.height / 2).max(1),
            );
            for resampler in [
                Resampler::Nearest,
                Resampler::Bilinear,
                Resampler::CatmullRom,
                Resampler::Lanczos3,
            ] {
                for out in [whole, region] {
                    let want = warp_image(&img, out, resampler, &Threads::Scoped(1), |x, y| {
                        back.at(x, y)
                    })
                    .unwrap();
                    for threads in [1, 7] {
                        let got = map
                            .place(&img, out, resampler, &Threads::Scoped(threads))
                            .unwrap();
                        assert_eq!(bits(&got.rgb), bits(&want.rgb), "{model:?} {resampler:?}");
                        assert_eq!(
                            bits(got.alpha.as_ref().unwrap()),
                            bits(want.alpha.as_ref().unwrap()),
                            "{model:?} {resampler:?}"
                        );
                    }
                }
            }
        }
    }

    /// A turned and moved picture, placed on several threads, is bit for bit
    /// what each pixel's own source point and scale give on one.
    #[test]
    fn a_turned_place_is_every_pixels_own_map() {
        let colour = ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        };
        let src = Rect::new(2, -3, 180, 140);
        let rgb = (0..src.pixels() * 3)
            .map(|i| (i % 251) as f32 / 251.0)
            .collect();
        let alpha = (0..src.pixels()).map(|i| (i % 7) as f32 / 6.0).collect();
        let img = Arc::new(ImageValue::new(
            src,
            3,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            colour,
        ));
        let (sin, cos) = 0.3f64.sin_cos();
        let mut model = IDENTITY;
        (model[0], model[1], model[4], model[5]) = (cos, sin, -sin, cos);
        (model[12], model[13]) = (40.25, 7.5);
        let map = PlaneMap::canvas(&model);
        let out = map.extent(src).unwrap();
        let placed = map
            .place(&img, out, Resampler::Lanczos3, &Threads::Scoped(7))
            .unwrap();
        let inv = inv3(&map.h).unwrap();
        let plain = warp_image(
            &img,
            out,
            Resampler::Lanczos3,
            &Threads::Scoped(1),
            |x, y| source_at(&inv, x, y).unwrap(),
        )
        .unwrap();
        let bits = |p: &Pixels| -> Vec<u32> {
            let samples = p.cpu().unwrap().iter();
            samples.map(|v| v.to_bits()).collect()
        };
        assert_eq!(bits(&placed.rgb), bits(&plain.rgb));
        assert_eq!(
            bits(placed.alpha.as_ref().unwrap()),
            bits(plain.alpha.as_ref().unwrap())
        );
    }
}
