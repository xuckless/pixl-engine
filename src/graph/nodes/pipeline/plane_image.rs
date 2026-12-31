//! `PlaneImage`: a plane as a one-channel image, its values the grey
//! samples, opaque, SDR display-referred: how a mask or key travels
//! through the picture's geometry (`Framing`, `Resample`) beside it.
//! Per pixel.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Referred,
    Value, ValueType,
};

/// The plane on the input as a grey image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneImage {}

impl Op for PlaneImage {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("plane", ValueType::Plane, Arity::Required)]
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

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(Value::Plane(p)) = inputs.one(0) else {
            return Err(PixlError::invariant(&cx.field, "no plane to show"));
        };
        let colour = ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        };
        let whole = Arc::new(ImageValue::new(
            p.rect,
            1,
            crate::graph::Pixels::Cpu(p.data.clone()),
            None,
            colour,
        ));
        let rect = cx.rect.unwrap_or(p.rect);
        Ok(Value::Image(ImageValue::cut(&whole, rect)?))
    }
}
