//! `PatternPaint`: a tiled picture painted along brush strokes.

use serde::{Deserialize, Serialize};

use super::{canvas_rect, check_canvas, image_of_content, run_ctx, strokes_ink};
use crate::color::mask::{BrushStrokes, RasterRef};
use crate::document::{pattern_paint_content, validate_strokes};
use crate::error::PixlError;
use crate::graph::{EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// The tile `source` (read and linearised as a `RasterImage` is) repeated at
/// `scale` times its pixel size, sampled nearest at canvas coordinates
/// (wrap), clipped by the round-tip coverage of `strokes`: colour is the
/// texel's, alpha is coverage × the texel's alpha. Strokes a tile-period
/// apart stamp the same texel. The file is read when the node is evaluated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PatternPaint {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// The tile picture.
    pub source: RasterRef,
    /// Where the tile shows, in fractions of the canvas.
    pub strokes: BrushStrokes,
    /// Finite and above 0.
    pub scale: f32,
}

impl Op for PatternPaint {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(PixlError::invalid("scale", "must be finite and above 0"));
        }
        validate_strokes(&self.strokes, "strokes")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        super::unit_scale(cx.scale, "PatternPaint")?;
        Ok(Some(canvas_rect(self.canvas)))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn ink(&self) -> Option<Ink> {
        Some(strokes_ink(&self.strokes, self.canvas, [1.0, 0.0]))
    }
    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let rect = cx
            .rect
            .ok_or_else(|| PixlError::invariant(&cx.field, "no rectangle"))?;
        let content = pattern_paint_content(
            &self.source,
            &self.strokes,
            self.scale,
            "pattern",
            &run_ctx(cx, self.canvas),
        )?;
        Ok(image_of_content(&content, rect, &cx.threads))
    }
}
