//! `PathLiteral`: a path as a source of `Geometry`.

use serde::{Deserialize, Serialize};

use crate::document::{VectorPath, validate_path};
use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A Bézier path (subpaths of knots, its fill rule, `inverted`) in canvas
/// pixels. Refused by `path.…` as the document model refuses a vector
/// layer's path (finite knots, at least one subpath).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathLiteral {
    /// The path, in canvas pixels.
    pub path: VectorPath,
}

impl Op for PathLiteral {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Geometry
    }
    fn validate(&self) -> Result<(), PixlError> {
        validate_path(&self.path, "path")
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        Ok(Value::Geometry(std::sync::Arc::new(self.path.clone())))
    }
}
