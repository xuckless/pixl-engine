//! `SetAlpha`: a picture with another alpha.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::value::copy_on;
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

    // The alpha is the plane's alone: the picture's own is not used.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[1]))
    }

    // The picture's colour under its own clear pixels is shown by the plane,
    // so only the plane may be short.
    fn takes_short(&self, port: usize) -> Option<usize> {
        (port == 1).then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        cx.cancel.check(&cx.field)?;
        let img = ImageValue::cut_on(img, rect, &cx.threads)?;
        let alpha = inputs
            .plane(1)
            .map(|p| Pixels::Cpu(copy_on(&PlaneValue::cut(p, rect).data, &cx.threads)));
        Ok(Value::Image(Arc::new(ImageValue {
            rect: img.rect,
            channels: img.channels,
            rgb: img.rgb.copied(&cx.threads),
            alpha,
            colour: img.colour,
            planes: img.planes,
            primaries: img.primaries,
        })))
    }
}
