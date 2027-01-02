//! `PaintFill`: a coverage plane painted with a solid, gradient or pattern.

use serde::{Deserialize, Serialize};

use super::{Proxy, check_canvas, paint_image, run_ctx};
use crate::document::{ResolvedPaint, VectorPaint, validate_paint};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PlaneValue, PortSpec, Reach, Rect, Value, ValueType,
};

/// The image on the canvas, and wherever the coverage reaches past it, whose
/// colour is `paint` (sampled at canvas coordinates) and
/// whose alpha is the `coverage` plane times the paint's own alpha (a
/// pattern texel's). It is the one way a coverage becomes a coloured layer:
/// vector fills, stroke bands, glows and overlays all end here. A pattern's
/// picture is read when the node is evaluated (see `VectorPaint::Pattern`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PaintFill {
    /// The document's `[width, height]`.
    pub canvas: [u32; 2],
    /// What colours the coverage.
    pub paint: VectorPaint,
}

impl Op for PaintFill {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("coverage", ValueType::Plane, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        validate_paint(&self.paint, "paint")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let canvas = Proxy::of(self.canvas, cx.scale).rect();
        Ok(Some(cx.input_extent(0).map_or(canvas, |e| canvas.union(e))))
    }
    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), Some(cov)) = (cx.rect, inputs.plane(0)) else {
            return Err(PixlError::invariant(&cx.field, "no coverage to paint"));
        };
        let paint = ResolvedPaint::resolve(&self.paint, "paint", &run_ctx(cx, self.canvas))?;
        let cov = PlaneValue::cut(cov, rect);
        Ok(paint_image(
            &paint,
            Some(cov.data.as_slice().into()),
            rect,
            &Proxy::of(self.canvas, cx.plan.scale),
            &cx.threads,
        ))
    }
}
