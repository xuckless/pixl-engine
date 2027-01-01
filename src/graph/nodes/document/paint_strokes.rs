//! `PaintStrokes`: brush strokes painted in a colour.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{DOCUMENT_COLOUR, canvas_rect, check_canvas, run_ctx, strokes_ink};
use crate::color::mask::BrushStrokes;
use crate::color::mask_stroke::Stamp;
use crate::document::{PaintDynamics, PaintTip, Pen};
use crate::document::{
    paint_coverage, validate_dynamics, validate_pen, validate_strokes, validate_tip,
};
use crate::error::PixlError;
use crate::graph::{
    EvalCx, ImageValue, Ink, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// The `BrushStrokes` coverage (dabs in fractions of the canvas, flow per
/// stroke, strokes combined by screen) painted at `colour`, alpha =
/// coverage (0 where nothing is painted, under the same colour). `pen` turns,
/// sizes and presses each dab as the stylus said, then `dynamics` jitters and
/// scatters it by a keyed hash of its index (`seed`), so the same strokes make
/// the same dabs at any thread count; `tip` shapes the dab. Reads no picture
/// but the tip's. Refused by `strokes`, `pen`, `dynamics`, `tip` as the
/// document model does. `graph::live::LiveStroke` makes the same picture dab
/// by dab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PaintStrokes {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// Linear PixlRGB.
    pub colour: [f32; 3],
    /// The strokes, in fractions of the canvas.
    pub strokes: BrushStrokes,
    /// What the stylus reported.
    pub pen: Pen,
    /// Per-dab jitter and scatter.
    pub dynamics: PaintDynamics,
    /// The shape of every dab.
    pub tip: PaintTip,
}

impl Op for PaintStrokes {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        validate_strokes(&self.strokes, "strokes")?;
        validate_pen(&self.pen, &self.strokes, "pen")?;
        validate_dynamics(&self.dynamics, "dynamics")?;
        validate_tip(&self.tip, &self.strokes, "tip")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        super::unit_scale(cx.scale, "PaintStrokes")?;
        Ok(Some(canvas_rect(self.canvas)))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    // Where the dabs lie once the pen and the dynamics have moved them.
    fn ink(&self) -> Option<Ink> {
        let stamp = match self.tip {
            PaintTip::Round => Stamp::Round,
            // A turned square's corner, and a bitmap's, is past its radius.
            PaintTip::Square { .. } | PaintTip::Flat { .. } | PaintTip::Bitmap(_) => Stamp::Square,
        };
        // The most a pen widens a dab (its tilt and speed run to 1), then the
        // most a dab is widened and thrown by chance.
        let pen = match &self.pen {
            Pen::Unstated => 1.0,
            Pen::Stated { response: r, .. } => [r.tilt_size, r.speed_size]
                .map(|by| 1.0 + f64::from(by).max(0.0))
                .iter()
                .product(),
        };
        let widest = stamp.extent() * pen * (1.0 + f64::from(self.dynamics.size_jitter));
        // Past each rounding of a dab's place.
        let past = f64::from(self.dynamics.scatter) + 1e-4;
        Some(strokes_ink(&self.strokes, self.canvas, [widest, past]))
    }
    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let rect = cx
            .rect
            .ok_or_else(|| PixlError::invariant(&cx.field, "no rectangle"))?;
        let cover = paint_coverage(
            &self.strokes,
            &self.pen,
            &self.dynamics,
            &self.tip,
            &run_ctx(cx, self.canvas),
        )?;
        Ok(Value::Image(Arc::new(painted(self.colour, cover, rect))))
    }
}

/// `colour` under `cover` (one sample a pixel of `rect`).
pub(crate) fn painted(colour: [f32; 3], cover: Vec<f32>, rect: Rect) -> ImageValue {
    ImageValue::new(
        rect,
        3,
        Pixels::Cpu(colour.repeat(rect.pixels())),
        Some(Pixels::Cpu(cover)),
        DOCUMENT_COLOUR,
    )
}
