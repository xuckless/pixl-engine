//! `LinearGradientFill`: a straight colour ramp over the canvas.

use serde::{Deserialize, Serialize};

use super::{Proxy, check_canvas, paint_image};
use crate::document::{GradientStopPaint, ResolvedPaint, VectorPaint, validate_stops};
use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A ramp through `stops` between `start` and `end` (canvas pixels), clamped
/// past the ends, alpha 1, linear PixlRGB. Coincident ends paint the first
/// stop. Stops are strictly increasing in position `0.0..=1.0`, at least one
/// (refused by `stops[i]`). A `Gradient` layer is two stops at 0 and 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LinearGradientFill {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// At least one stop, positions strictly increasing.
    pub stops: Vec<GradientStopPaint>,
    /// Position 0 of the ramp, in canvas pixels.
    pub start: [f32; 2],
    /// Position 1 of the ramp, in canvas pixels.
    pub end: [f32; 2],
}

impl LinearGradientFill {
    pub(crate) fn vector_paint(&self) -> VectorPaint {
        VectorPaint::LinearGradient {
            stops: self.stops.clone(),
            start: self.start,
            end: self.end,
        }
    }
}

impl Op for LinearGradientFill {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        validate_stops(&self.stops, "stops")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Proxy::of(self.canvas, cx.scale).rect()))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let rect = cx
            .rect
            .ok_or_else(|| PixlError::invariant(&cx.field, "no rectangle"))?;
        let p = |v: [f32; 2]| [f64::from(v[0]), f64::from(v[1])];
        let paint = ResolvedPaint::Linear {
            stops: self.stops.clone(),
            start: p(self.start),
            end: p(self.end),
        };
        Ok(paint_image(
            &paint,
            None,
            rect,
            &Proxy::of(self.canvas, cx.plan.scale),
            &cx.threads,
        ))
    }
}
