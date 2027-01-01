//! `SetAlpha`: a picture with another alpha.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Op, Pixels, PlanCx, PlaneValue, PortSpec, Reach, Rect,
    Value, ValueType,
};

/// The `image`'s straight colour with the `plane` for its alpha (0 where the
/// plane does not reach), or opaque where no plane is connected. Its own alpha
/// is not used: read it first with `AlphaToPlane`. No parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SetAlpha {}

impl Op for SetAlpha {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("plane", ValueType::Plane, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // The alpha is the plane's; the picture's own does not bound it.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[1]))
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        cx.cancel.check(&cx.field)?;
        let img = ImageValue::cut(img, rect)?;
        let alpha = inputs
            .plane(1)
            .map(|p| Pixels::Cpu(PlaneValue::cut(p, rect).data.clone()));
        Ok(Value::Image(Arc::new(ImageValue {
            alpha,
            ..(*img).clone()
        })))
    }
}
