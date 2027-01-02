//! `AlphaToPlane`: a picture's alpha as a Coverage plane (1 where it has
//! no alpha plane).

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach,
    Rect, Value, ValueType,
};
use std::sync::Arc;

/// The alpha matte of an image. No parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AlphaToPlane {}

impl Op for AlphaToPlane {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // The matte of a clear pixel is 0.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        cx.cancel.check(&cx.field)?;
        let img = ImageValue::cut_on(img, rect, &cx.threads)?;
        let data = match &img.alpha {
            Some(a) => a.cpu()?.to_vec(),
            None => vec![1.0; rect.pixels()],
        };
        cx.cancel.check(&cx.field)?;
        Ok(Value::Plane(Arc::new(PlaneValue {
            rect,
            data,
            role: PlaneRole::Coverage,
        })))
    }
}
