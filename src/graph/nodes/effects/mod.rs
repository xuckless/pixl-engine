//! The frame effects as nodes: image in, image out. Each is a pixel painter
//! over the input's samples, run over rows with `crate::par` (the thread
//! count never changes a sample), and states the reach it really has: a blur
//! asks `⌈3σ⌉` more pixels, a displacement its largest shift, a generator
//! none. Coordinates that are fractions of the frame (a flare's centre, a
//! mesh's control points) read the input's extent, so a region is exactly the
//! full render cut. The input is linear PixlRGB; luminance-driven effects use
//! PixlRGB's luma. Edges clamp to the picture. Echo is `FrameBlend`; the
//! `Plugin` node kind is the interface for anything else.

pub mod displacement;
pub mod fractal_noise;
pub mod glitch;
pub mod glow;
pub mod lens_flare;
pub mod light_rays;
pub mod mesh_warp;

use std::sync::Arc;

use crate::error::PixlError;
use crate::graph::{EvalCx, ImageValue, Pixels, Rect, Value};
use crate::par;
use crate::time::Rational;

/// An image's samples as straight RGBA (grey replicated, alpha 1 where
/// absent), four per pixel.
pub(crate) fn rgba_samples(img: &ImageValue) -> Result<Vec<f32>, PixlError> {
    let rgb = img.rgb.cpu()?;
    let alpha = img.alpha.as_ref().map(Pixels::cpu).transpose()?;
    let ch = img.channels as usize;
    let mut data = Vec::with_capacity(img.rect.pixels() * 4);
    for k in 0..img.rect.pixels() {
        for c in 0..3 {
            data.push(rgb[k * ch + if ch == 1 { 0 } else { c }]);
        }
        data.push(alpha.map_or(1.0, |a| a[k]));
    }
    Ok(data)
}

/// An image's samples as straight RGBA over its rectangle, with the reads
/// every painter needs: the pixel at canvas `(x, y)` or a bilinear tap at a
/// fractional position, both clamped to the rectangle (the picture's edge, as
/// the effect's reach guarantees the rectangle covers every read).
pub(crate) struct Rgba {
    pub rect: Rect,
    pub px: Vec<f32>,
}

impl Rgba {
    pub fn new(img: &ImageValue) -> Result<Rgba, PixlError> {
        Ok(Rgba {
            rect: img.rect,
            px: rgba_samples(img)?,
        })
    }

    /// The pixel at canvas `(x, y)`, edge-clamped.
    pub fn at(&self, x: i64, y: i64) -> [f32; 4] {
        let r = self.rect;
        let (x, y) = (
            x.max(r.x).min(r.right() - 1),
            y.max(r.y).min(r.bottom() - 1),
        );
        let i = ((y - r.y) as usize * r.width as usize + (x - r.x) as usize) * 4;
        [self.px[i], self.px[i + 1], self.px[i + 2], self.px[i + 3]]
    }

    /// A bilinear tap at canvas `(x, y)` (pixel indices, not centres),
    /// edge-clamped.
    pub fn bilinear(&self, x: f64, y: f64) -> [f32; 4] {
        let r = self.rect;
        let xf = x.max(r.x as f64).min((r.right() - 1) as f64);
        let yf = y.max(r.y as f64).min((r.bottom() - 1) as f64);
        let (x0, y0) = (xf.floor() as i64, yf.floor() as i64);
        let (u, v) = ((xf - x0 as f64) as f32, (yf - y0 as f64) as f32);
        let (c00, c10) = (self.at(x0, y0), self.at(x0 + 1, y0));
        let (c01, c11) = (self.at(x0, y0 + 1), self.at(x0 + 1, y0 + 1));
        let mut out = [0.0f32; 4];
        for k in 0..4 {
            let top = c00[k] + (c10[k] - c00[k]) * u;
            let bot = c01[k] + (c11[k] - c01[k]) * u;
            out[k] = top + (bot - top) * v;
        }
        out
    }
}

/// The light `y` screened over the sample `x` in scene-linear light:
/// `1 − (1 − x)(1 − y)` while neither passes 1, the larger of the two above
/// it, where the product would darken. A negative `y` is no light, and no
/// light leaves `x` exactly as it is, negative or not.
pub(crate) fn screen(x: f32, y: f32) -> f32 {
    let y = y.max(0.0);
    if y == 0.0 {
        x
    } else if x > 1.0 || y > 1.0 {
        x.max(y)
    } else {
        1.0 - (1.0 - x) * (1.0 - y)
    }
}

/// PixlRGB's own luma of linear colour.
pub(crate) fn luminance(r: f32, g: f32, b: f32) -> f32 {
    let w = crate::color::pixlrgb::luma();
    w[0] * r + w[1] * g + w[2] * b
}

/// `r` grown by `dx` columns and `dy` rows on each side.
pub(crate) fn grown(r: Rect, dx: usize, dy: usize) -> Rect {
    let (dx, dy) = (dx.min(1 << 40) as i64, dy.min(1 << 40) as i64);
    Rect::span(r.x - dx, r.y - dy, r.right() + dx, r.bottom() + dy)
}

/// Refuse `value` (named `field`) unless finite and at least `min`.
pub(crate) fn at_least(value: f32, min: f32, field: &str) -> Result<(), PixlError> {
    if value.is_finite() && value >= min {
        Ok(())
    } else {
        Err(PixlError::invalid(
            field,
            format!("must be finite and at least {min}, got {value}"),
        ))
    }
}

/// Refuse `value` (named `field`) above `max`: a parameter that sizes an
/// allocation or a loop is bounded before either.
pub(crate) fn at_most<T: PartialOrd + std::fmt::Display>(
    value: T,
    max: T,
    field: &str,
) -> Result<(), PixlError> {
    if value <= max {
        Ok(())
    } else {
        Err(PixlError::invalid(
            field,
            format!("must be at most {max}, got {value}"),
        ))
    }
}

/// One pixel of a frame effect's output: canvas `(x, y)` to straight RGBA.
pub(crate) type Painter<'a> = Box<dyn Fn(i64, i64) -> [f32; 4] + Sync + 'a>;

/// A frame effect: a painter over the input's samples. `frame` is the
/// input's whole extent, which fixes the coordinates the effect states as
/// fractions of the picture.
pub(crate) trait FrameEffect: Clone + Send + Sync {
    /// Refuse a bad payload, fields relative to it.
    fn check(&self) -> Result<(), PixlError>;
    /// The payload of a proxy render: its pixel lengths by `scale`. An effect
    /// that states none is the same payload.
    fn at(&self, _scale: Rational) -> Self {
        self.clone()
    }
    /// The payload at which the node is a wire.
    fn is_identity(&self) -> bool;
    /// Whether the picture depends on the render's time.
    fn time_varying(&self) -> bool;
    /// The input rectangle the painter reads to make `out`.
    fn reach(&self, out: Rect, frame: Rect) -> Rect;
    /// The painter for `cx.rect`.
    fn painter<'a>(
        &'a self,
        cx: &EvalCx,
        src: &'a Rgba,
        frame: Rect,
    ) -> Result<Painter<'a>, PixlError>;
}

/// Paint `cx.rect` row by row through `paint`; the output has `like`'s
/// colour state and an alpha plane only when `like` has one.
pub(crate) fn render(
    cx: &EvalCx,
    like: &ImageValue,
    paint: &(dyn Fn(i64, i64) -> [f32; 4] + Sync),
) -> Result<Value, PixlError> {
    let Some(out) = cx.rect else {
        return Err(PixlError::invariant(&cx.field, "no rectangle to make"));
    };
    let (w, h) = (out.width as usize, out.height as usize);
    let cancel = cx.cancel;
    let field = cx.field.as_str();
    cancel.check(field)?;
    let mut rgba = vec![0f32; w * h * 4];
    if w > 0 {
        par::for_each_run_min(
            &mut rgba,
            w * 4,
            par::min_rows(w * 4),
            &cx.threads,
            |y0, rows| {
                for (r, row) in rows.chunks_exact_mut(w * 4).enumerate() {
                    if cancel.requested() {
                        return;
                    }
                    let y = out.y + (y0 + r) as i64;
                    for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        px.copy_from_slice(&paint(out.x + x as i64, y));
                    }
                }
            },
        );
    }
    cancel.check(field)?;
    let mut rgb = vec![0f32; w * h * 3];
    if w > 0 {
        par::for_each_run_min(
            &mut rgb,
            w * 3,
            par::min_rows(w * 3),
            &cx.threads,
            |y0, rows| {
                if cancel.requested() {
                    return;
                }
                for (i, px) in rows.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let k = (y0 * w + i) * 4;
                    px.copy_from_slice(&rgba[k..k + 3]);
                }
            },
        );
    }
    cancel.check(field)?;
    let alpha = like.alpha.as_ref().map(|_| {
        let mut a = vec![0f32; w * h];
        if w > 0 {
            par::for_each_run_min(&mut a, w, par::min_rows(w), &cx.threads, |y0, rows| {
                if cancel.requested() {
                    return;
                }
                for (i, v) in rows.iter_mut().enumerate() {
                    *v = rgba[(y0 * w + i) * 4 + 3];
                }
            });
        }
        Pixels::Cpu(a)
    });
    cancel.check(field)?;
    Ok(Value::Image(Arc::new(ImageValue::new(
        out,
        3,
        Pixels::Cpu(rgb),
        alpha,
        like.colour,
    ))))
}

/// The ports, extent, reach, identity and eval every [`FrameEffect`] node
/// shares (one `image` port).
macro_rules! frame_effect {
    ($ty:ty) => {
        impl crate::graph::Op for $ty {
            fn ports(&self) -> Vec<crate::graph::PortSpec> {
                vec![crate::graph::PortSpec::new(
                    "image",
                    crate::graph::ValueType::Image,
                    crate::graph::Arity::Required,
                )]
            }
            fn output(&self) -> crate::graph::ValueType {
                crate::graph::ValueType::Image
            }
            fn validate(&self) -> Result<(), crate::error::PixlError> {
                super::FrameEffect::check(self)
            }
            fn time_varying(&self) -> bool {
                super::FrameEffect::time_varying(self)
            }
            fn extent(
                &self,
                cx: &crate::graph::PlanCx,
            ) -> Result<Option<crate::graph::Rect>, crate::error::PixlError> {
                // A scale above 1 widens a length past what validate saw.
                super::FrameEffect::check(&super::FrameEffect::at(self, cx.scale))?;
                Ok(cx.input_extent(0))
            }
            fn reach(
                &self,
                out: crate::graph::Rect,
                _port: usize,
                cx: &crate::graph::PlanCx,
            ) -> crate::graph::Reach {
                match cx.input_extent(0) {
                    Some(frame) => {
                        let me = super::FrameEffect::at(self, cx.scale);
                        crate::graph::Reach::Rect(super::FrameEffect::reach(&me, out, frame))
                    }
                    None => crate::graph::Reach::Whole,
                }
            }
            fn identity(&self, _cx: &crate::graph::PlanCx) -> Option<usize> {
                super::FrameEffect::is_identity(self).then_some(0)
            }
            fn eval(
                &self,
                cx: &mut crate::graph::EvalCx,
                inputs: &crate::graph::Inputs,
            ) -> Result<crate::graph::Value, crate::error::PixlError> {
                let (Some(img), Some(frame)) = (inputs.image(0), cx.plan.input_extent(0)) else {
                    return Err(crate::error::PixlError::invariant(&cx.field, "no image"));
                };
                let src = super::Rgba::new(img)?;
                let me = super::FrameEffect::at(self, cx.plan.scale);
                let paint = super::FrameEffect::painter(&me, cx, &src, frame)?;
                super::render(cx, img, &*paint)
            }
        }
    };
}
pub(crate) use frame_effect;

#[cfg(test)]
mod tests {
    use super::fractal_noise::{FractalNoise, NoiseAnimation};
    use super::glow::Glow;
    use super::lens_flare::LensFlare;
    use super::light_rays::LightRays;
    use super::{FrameEffect, screen};
    use crate::error::PixlError;
    use crate::graph::nodes::motion::check_flow;

    #[test]
    fn a_parameter_that_sizes_work_is_refused_past_its_bound() {
        let glow = Glow {
            radius: 1e12,
            strength: 1.0,
            colour: None,
        };
        let rays = LightRays {
            direction: [1.0, 0.0],
            length: 1e9,
            strength: 1.0,
        };
        let flare = LensFlare {
            centre: [0.5, 0.5],
            strength: 1.0,
            ghosts: u32::MAX,
        };
        let noise = FractalNoise {
            seed: 0,
            octaves: u32::MAX,
            scale: 8.0,
            gain: 0.5,
            animation: NoiseAnimation::Still,
        };
        for (refused, named) in [
            (glow.check(), "radius"),
            (rays.check(), "length"),
            (flare.check(), "ghosts"),
            (noise.check(), "octaves"),
            (check_flow("flow_block", 16, 2_000_000_000), "search"),
        ] {
            assert!(
                matches!(&refused, Err(PixlError::InvalidRequest { field, .. }) if field == named),
                "{named}: {refused:?}"
            );
        }
    }

    #[test]
    fn screen_never_darkens_a_highlight_and_keeps_a_negative() {
        for (x, y, out) in [
            (0.5, 0.5, 0.75),
            (0.25, 0.5, 0.625),
            (1.0, 0.5, 1.0),
            (2.0, 2.0, 2.0),
            (4.0, 0.5, 4.0),
            (0.5, 2.0, 2.0),
            (-0.25, 0.0, -0.25),
            (-0.25, -1.0, -0.25),
            (-0.25, 0.5, 0.375),
        ] {
            assert_eq!(screen(x, y), out, "screen({x}, {y})");
        }
    }
}
