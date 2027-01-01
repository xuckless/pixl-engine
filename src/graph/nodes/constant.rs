//! `Constant`: a Scalar (animate it with a curve on `/value`).

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A number, animated by a curve on `/value`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Constant {
    /// The number, finite (refused by `value`), in the unit of what reads it.
    pub value: f64,
}

impl Op for Constant {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Scalar
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.value.is_finite() {
            Ok(())
        } else {
            Err(PixlError::invalid("value", "must be finite"))
        }
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        Ok(Value::Scalar(self.value))
    }
}
