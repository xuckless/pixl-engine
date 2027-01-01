//! `Solid`: one colour over a stated rectangle.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    ColourState, EvalCx, ImageValue, Ink, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Stated,
    Value, ValueType,
};

/// One colour over a stated rectangle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Solid {
    /// The canvas pixels covered.
    pub rect: Rect,
    /// Linear PixlRGB.
    pub rgb: [f32; 3],
    /// `0..=1`; 1 makes no alpha plane.
    pub alpha: f32,
    /// What the numbers mean beyond linear PixlRGB.
    pub colour: ColourState,
}

impl Op for Solid {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if let Some(c) = self.rgb.iter().position(|v| !v.is_finite()) {
            return Err(PixlError::invalid(&format!("rgb[{c}]"), "must be finite"));
        }
        if !(0.0..=1.0).contains(&self.alpha) {
            return Err(PixlError::invalid("alpha", "must be in 0..=1"));
        }
        Ok(())
    }

    /// The rectangle at the render's scale: a canvas-sized one is the canvas
    /// every document node makes.
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(self.rect.scaled(cx.scale)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn ink(&self) -> Option<Ink> {
        (self.alpha == 0.0).then_some(Ink::Nowhere)
    }

    fn states(&self, cx: &PlanCx, _inputs: &[Option<Stated>]) -> Option<Stated> {
        let opaque = if self.alpha == 1.0 {
            cx.extent?
        } else if self.alpha == 0.0 {
            Rect::new(0, 0, 0, 0)
        } else {
            return None;
        };
        Some(Stated {
            channels: 3,
            colour: self.colour,
            opaque,
        })
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let rect = cx.rect.unwrap_or(self.rect);
        let n = rect.pixels();
        Ok(Value::Image(Arc::new(ImageValue::new(
            rect,
            3,
            Pixels::Cpu(self.rgb.repeat(n)),
            (self.alpha != 1.0).then(|| Pixels::Cpu(vec![self.alpha; n])),
            self.colour,
        ))))
    }
}
