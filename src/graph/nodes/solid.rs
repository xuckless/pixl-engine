//! `Solid`: one colour over a stated rectangle.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    ColourState, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value,
    ValueType,
};

/// One colour over a stated rectangle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Solid {
    pub rect: Rect,
    /// Linear PixlRGB.
    pub rgb: [f32; 3],
    /// `0..=1`; 1 makes no alpha plane.
    pub alpha: f32,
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
        let scale = cx.scale.to_f64();
        let edge = |v: i64| (v as f64 * scale).round() as i64;
        let side = |start: i64, len: u32| {
            let end = edge(start + i64::from(len));
            (end - edge(start)).clamp(i64::from(len.min(1)), i64::from(u32::MAX)) as u32
        };
        let r = self.rect;
        Ok(Some(Rect::new(
            edge(r.x),
            edge(r.y),
            side(r.x, r.width),
            side(r.y, r.height),
        )))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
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
