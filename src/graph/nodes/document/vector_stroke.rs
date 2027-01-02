//! `VectorStroke`: a `Geometry` stroked.

use serde::{Deserialize, Serialize};

use super::{Proxy, check_canvas, coverage_from, paint_image, run_ctx};
use crate::document::VectorStroke as Stroke;
use crate::document::{ResolvedPaint, validate_stroke};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::vector_tiles;

/// The path's stroke band (`stroke.align` against the flattened outline,
/// `stroke.width` pixels, dashes in widths, caps, an optional variable-width
/// profile; joins render round) painted with `stroke.paint` at
/// `stroke.opacity`, each pixel covered by the box of the band across it. Refused by `stroke.…` as the document model does. A
/// stack of strokes is several of these under `Composite`s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VectorStroke {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// The stroke's look, in canvas pixels.
    pub stroke: Stroke,
}

impl Op for VectorStroke {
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
        validate_stroke(&self.stroke, "stroke")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Proxy::of(self.canvas, cx.scale).rect()))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn ink(&self) -> Option<Ink> {
        // The widest width bounds every cap, join and aligned band
        // (`vector_tiles::Stroke::new`'s reach), a pixel past it.
        Some(Ink::Path {
            canvas: self.canvas,
            grow: vector_tiles::widest(&self.stroke) + 1.0,
            inverts: false,
        })
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), Some(Value::Geometry(path))) = (cx.rect, inputs.one(0)) else {
            return Err(PixlError::invariant(&cx.field, "no geometry to stroke"));
        };
        let paint = ResolvedPaint::resolve(
            &self.stroke.paint,
            "stroke.paint",
            &run_ctx(cx, self.canvas),
        )?;
        let (opacity, s) = (self.stroke.opacity, &self.stroke);
        let proxy = Proxy::of(self.canvas, cx.plan.scale);
        let view = (rect, proxy.per_canvas);
        let tiled = vector_tiles::Stroke::new(
            path.outline(),
            s,
            view,
            &cx.threads,
            cx.cancel,
            &cx.field,
            &mut vector_tiles::Scratch::default(),
        )?;
        let cov = coverage_from(rect, &proxy, &cx.threads, |_: &mut (), p| {
            tiled.coverage(p) * opacity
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
