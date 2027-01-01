//! `RadialGradientFill`: a colour ramp out from a centre over the canvas.

use serde::{Deserialize, Serialize};

use super::{Proxy, check_canvas, paint_image};
use crate::document::{GradientStopPaint, ResolvedPaint, VectorPaint, validate_stops};
use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A ramp through `stops` from `centre` out to `radius` canvas pixels
/// (clamped past it), alpha 1, linear PixlRGB. Stops as on
/// `LinearGradientFill`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RadialGradientFill {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// At least one stop, positions strictly increasing.
    pub stops: Vec<GradientStopPaint>,
    /// Position 0 of the ramp, in canvas pixels.
    pub centre: [f32; 2],
    /// Pixels, finite and above 0.
    pub radius: f32,
}

impl RadialGradientFill {
    pub(crate) fn vector_paint(&self) -> VectorPaint {
        VectorPaint::RadialGradient {
            stops: self.stops.clone(),
            centre: self.centre,
            radius: self.radius,
        }
    }
}

impl Op for RadialGradientFill {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(PixlError::invalid("radius", "must be finite and above 0"));
        }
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
        let paint = ResolvedPaint::Radial {
            stops: self.stops.clone(),
            centre: [f64::from(self.centre[0]), f64::from(self.centre[1])],
            radius: f64::from(self.radius),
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
