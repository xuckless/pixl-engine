//! `EncodePlates`: plates as the planar `PXPL` byte layout.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Write plates (`CmykSeparations`, `PlateTrap`) as `Value::Encoded`, planar,
/// little endian, no padding: `b"PXPL"`, then `width`, `height` and the plate
/// count as `u32`, then each plate as `width × height` bytes row-major (`0` no
/// ink, `255` full ink), C, M, Y, K, then the spots. No parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EncodePlates {}

impl Op for EncodePlates {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("plates", ValueType::Plates, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Encoded
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(plates) = inputs.plates(0) else {
            return Err(PixlError::invariant(&cx.field, "no plates"));
        };
        Ok(Value::Encoded(std::sync::Arc::new(plates.encode())))
    }
}
