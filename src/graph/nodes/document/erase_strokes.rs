//! `EraseStrokes`: destination-out along brush strokes.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{check_canvas, run_ctx};
use crate::color::mask::BrushStrokes;
use crate::document::{round_coverage, validate_strokes};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Op, Pixels, PlanCx, PlaneValue, PortSpec, Reach, Rect,
    Value, ValueType,
};

/// The backdrop's alpha multiplied by `1 − coverage × opacity × mask` under
/// `strokes` (round tips, flow and pressure included); colour is left
/// exactly as it was (straight alpha: the colour of a pixel whose alpha fell
/// is kept). `mask` (optional, Coverage) and `opacity` scale the erasure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EraseStrokes {
    /// The document's `[width, height]`.
    pub canvas: [u32; 2],
    /// Where to erase, in fractions of the canvas.
    pub strokes: BrushStrokes,
    /// `0.0..=1.0`.
    pub opacity: f32,
}

impl Op for EraseStrokes {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("backdrop", ValueType::Image, Arity::Required),
            PortSpec::new("mask", ValueType::Plane, Arity::Optional),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(PixlError::invalid("opacity", "must be in 0..=1"));
        }
        validate_strokes(&self.strokes, "strokes")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        super::unit_scale(cx.scale, "EraseStrokes")?;
        Ok(cx.input_extent(0))
    }
    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }
    // The alpha is the backdrop's, lowered.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }
    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn shows_hidden(&self) -> bool {
        true
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), Some(back)) = (cx.rect, inputs.image(0)) else {
            return Err(PixlError::invariant(&cx.field, "no backdrop to erase"));
        };
        let mut full = vec![0.0f32; rect.pixels()];
        if let Some((bounds, cover)) =
            round_coverage(&self.strokes, "strokes", &run_ctx(cx, self.canvas))?
        {
            let have = Rect::new(
                i64::from(bounds.x),
                i64::from(bounds.y),
                bounds.width,
                bounds.height,
            );
            crate::graph::copy_overlap(&cover, have, &mut full, rect, 1);
        }
        let erased = erased(back, &full, self.opacity, inputs.plane(1), rect)?;
        Ok(Value::Image(Arc::new(erased)))
    }
}

/// `back` on `rect`, its alpha times `1 − cover × opacity × mask` (`cover`
/// holds one sample a pixel of `rect`).
pub(crate) fn erased(
    back: &Arc<ImageValue>,
    cover: &[f32],
    opacity: f32,
    mask: Option<&Arc<PlaneValue>>,
    rect: Rect,
) -> Result<ImageValue, PixlError> {
    let back = ImageValue::cut(back, rect)?;
    let mut alpha = match &back.alpha {
        Some(a) => a.cpu()?.to_vec(),
        None => vec![1.0; rect.pixels()],
    };
    let mask = mask.map(|m| PlaneValue::cut(m, rect));
    for (i, (a, c)) in alpha.iter_mut().zip(cover).enumerate() {
        let m = mask.as_ref().map_or(1.0, |m| m.data[i]);
        *a *= 1.0 - c * opacity * m;
    }
    Ok(ImageValue::new(
        rect,
        back.channels,
        back.rgb.clone(),
        Some(Pixels::Cpu(alpha)),
        back.colour,
    ))
}
