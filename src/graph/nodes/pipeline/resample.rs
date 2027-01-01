//! `Resample`: the image resized to a stated size by a stated kernel, in
//! linear light, alpha premultiplied for the resize. `Resampler::Ai` is a
//! model's (`ModelUpscale`) and refused here. Replaces `PixelSpec`'s
//! resize in `apply::float_tail`.
//!
//! Its reach is the source rows and columns every tap of the asked
//! rectangle can read (`ResizeWindow::serving`); the horizontal pass runs
//! on those rows only and the vertical pass on the asked columns only, so a
//! region's pixels are the whole resize's, to the bit
//! (`resize::resize_f32_window`).

use serde::{Deserialize, Serialize};

use super::{image_in, reframed, samples_on};
use crate::error::PixlError;
use crate::graph::nodes::document::Proxy;
use crate::graph::{
    Arity, EvalCx, Inputs, NodeKind, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::request::Resampler;
use crate::resize::ResizeWindow;
use crate::time::Rational;

/// The image resized to `width × height` by `resampler`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Resample {
    /// Output width in pixels, at least 1; 0 is refused by `width`.
    pub width: u32,
    /// Output height in pixels, at least 1.
    pub height: u32,
    /// The resampling kernel; `Ai` is refused by `resampler` (`ModelUpscale`).
    pub resampler: Resampler,
}

impl Resample {
    /// The window serving `out` (a non-empty rectangle of the output) from
    /// a source `canvas` at the origin, and the source rectangle it reads.
    fn window(&self, out: Rect, canvas: Rect) -> (ResizeWindow, Rect) {
        let (w, cols) = ResizeWindow::serving(
            (out.x as u32, out.y as u32, out.width, out.height),
            (canvas.width, canvas.height),
            (self.width, self.height),
            self.resampler,
        );
        let read = Rect::new(i64::from(cols.0), i64::from(w.rows.0), cols.1, w.rows.1);
        (w, read)
    }
}

impl Op for Resample {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        let to = Proxy::of([self.width, self.height], scale).rect();
        Some(NodeKind::Resample(Resample {
            width: to.width,
            height: to.height,
            ..self.clone()
        }))
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.width == 0 || self.height == 0 {
            return Err(PixlError::invalid("width", "a size of at least 1 × 1"));
        }
        if self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                "resampler",
                "an upscaling model is ModelUpscale's — pick a kernel",
            ));
        }
        Ok(())
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Rect::new(0, 0, self.width, self.height)))
    }

    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        match (super::canvas_at_origin(cx), out.is_empty()) {
            (Ok(_), true) => Reach::Rect(Rect::new(0, 0, 0, 0)),
            (Ok(canvas), false) => Reach::Rect(self.window(out, canvas).1),
            // Refused again, by field, at evaluation.
            (Err(_), _) => Reach::Whole,
        }
    }

    fn identity(&self, cx: &PlanCx) -> Option<usize> {
        let e = cx.input_extent(0)?;
        (e == Rect::new(0, 0, self.width, self.height)).then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        let canvas = super::canvas_at_origin(&cx.plan)?;
        let extent = Rect::new(0, 0, self.width, self.height);
        let want = cx.rect.map_or(extent, |r| r.intersect(extent));
        let want = if want.is_empty() { extent } else { want };
        let (window, _) = self.window(want, canvas);
        // Every source column (the reach's own, zeros elsewhere), the
        // window's rows.
        let rows = Rect::new(0, i64::from(window.rows.0), canvas.width, window.rows.1);
        let (rgb, alpha) = samples_on(img, rows)?;
        let (rgb, alpha) = crate::resize::resize_f32_with_alpha(
            rgb,
            alpha,
            (canvas.width, canvas.height),
            img.channels,
            (self.width, self.height),
            window,
            self.resampler,
            cx.threads.workers(),
        )?;
        reframed(
            img,
            (rgb, alpha, window.cols.1, self.height),
            (want.x, 0),
            img.planes,
            cx,
        )
    }
}
