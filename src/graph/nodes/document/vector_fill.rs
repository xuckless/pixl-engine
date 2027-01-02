//! `VectorFill`: a `Geometry` filled with a paint.

use serde::{Deserialize, Serialize};

use super::{Proxy, check_canvas, coverage_from, paint_image, run_ctx};
use crate::document::{ResolvedPaint, VectorPaint, validate_paint};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::vector_tiles::{Fill, Scratch};

/// The path's interior (its own fill rule, `inverted` honoured), painted with
/// `paint` (a solid, a linear or radial ramp, or a tiled pattern, in canvas
/// pixels). Alpha is the coverage times the paint's alpha, the coverage the
/// area of the output pixel's square the flattened outline fills. Several fills
/// (a `VectorStack`) are several of these under `Composite`s, first at the
/// bottom.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VectorFill {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// What fills the path's interior.
    pub paint: VectorPaint,
}

impl Op for VectorFill {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new(
            "geometry",
            ValueType::Geometry,
            Arity::Required,
        )]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        validate_paint(&self.paint, "paint")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Proxy::of(self.canvas, cx.scale).rect()))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn ink(&self) -> Option<Ink> {
        // The ink's rectangle is rounded out to whole pixels, which holds every
        // pixel whose square meets the outline; one more leaves the devices
        // room.
        Some(Ink::Path {
            canvas: self.canvas,
            grow: 1.0,
            inverts: true,
        })
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), Some(Value::Geometry(path))) = (cx.rect, inputs.one(0)) else {
            return Err(PixlError::invariant(&cx.field, "no geometry to fill"));
        };
        let paint = ResolvedPaint::resolve(&self.paint, "paint", &run_ctx(cx, self.canvas))?;
        let proxy = Proxy::of(self.canvas, cx.plan.scale);
        let fill = Fill::new(
            path.outline(),
            path.fill_rule,
            path.inverted,
            (rect, proxy.per_canvas),
            &cx.threads,
            cx.cancel,
            &cx.field,
            &mut Scratch::default(),
        )?;
        let cov = coverage_from(rect, &proxy, &cx.threads, |held, p| {
            fill.coverage_held(p, held)
        });
        Ok(paint_image(
            &paint,
            Some(cov.into()),
            rect,
            &proxy,
            &cx.threads,
        ))
    }
}
