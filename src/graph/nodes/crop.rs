//! `Crop`: an image cut to a rectangle.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// The input's pixels inside `rect` (canvas pixels, may be anywhere; the part
/// outside the input is not made). At a proxy `scale` the rectangle scales as
/// a `Solid`'s does: each edge rounded, a side with pixels keeping one. Extent
/// is that rectangle intersected with the input's; a rectangle with no area is
/// an empty picture. The cut is exact:
/// a region of a crop reads exactly that region of the input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Crop {
    /// The rectangle kept, in canvas pixels.
    pub rect: Rect,
}

impl Op for Crop {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let rect = self.rect.scaled(cx.scale);
        Ok(cx.input_extent(0).map(|e| e.intersect(rect)))
    }
    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        Reach::Rect(out.intersect(self.rect.scaled(cx.scale)))
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(out)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image to crop"));
        };
        Ok(Value::Image(ImageValue::cut(
            img,
            out.intersect(self.rect.scaled(cx.plan.scale)),
        )?))
    }
}
