//! `Matrix4`: a stored 4×4 transform (column-major, element `(row r,
//! column c)` at `c·4 + r`), under an optional parent: `parent · matrix`.
//! The matrix must be affine (m[3], m[7], m[11] zero; m[15] is not read); a projective one is
//! refused by `matrix`.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::nodes::transform3::mul;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A constant Transform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Matrix4 {
    /// Column-major, finite, affine.
    pub matrix: [f64; 16],
}

impl Op for Matrix4 {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new(
            "parent",
            ValueType::Transform,
            Arity::Optional,
        )]
    }

    fn output(&self) -> ValueType {
        ValueType::Transform
    }

    fn validate(&self) -> Result<(), PixlError> {
        if let Some(i) = self.matrix.iter().position(|v| !v.is_finite()) {
            return Err(PixlError::invalid(
                &format!("matrix[{i}]"),
                "must be finite",
            ));
        }
        let last = [self.matrix[3], self.matrix[7], self.matrix[11]];
        if last.iter().any(|v| v.abs() > 1e-6) {
            return Err(PixlError::invalid(
                "matrix",
                "perspective terms (m[3], m[7], m[11] must be 0); a camera's Place makes perspective",
            ));
        }
        Ok(())
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, _cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        Ok(Value::Transform(match inputs.transform(0) {
            Some(parent) => mul(&parent, &self.matrix),
            None => self.matrix,
        }))
    }
}
