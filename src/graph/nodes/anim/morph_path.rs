//! `MorphPath`: knot-by-knot interpolation from path `a` (`t = 0`) to `b`
//! (`t = 1`) (`anim::morph_paths`); the two must match structurally (same
//! subpaths, closed flags and knot counts), refused otherwise.
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::anim::morph_paths;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A path between two others of the same structure, by `t` from 0 to 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MorphPath {
    /// 0..=1.
    pub t: f32,
}

impl Op for MorphPath {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("a", ValueType::Geometry, Arity::Required),
            PortSpec::new("b", ValueType::Geometry, Arity::Required),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Geometry
    }
    fn validate(&self) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.t) {
            return Err(PixlError::invalid("t", "must be in 0..=1"));
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(super::no_extent(cx))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(Value::Geometry(a)), Some(Value::Geometry(b))) = (inputs.one(0), inputs.one(1))
        else {
            return Err(PixlError::invariant(&cx.field, "two paths needed"));
        };
        Ok(Value::Geometry(Arc::new(morph_paths(a, b, self.t)?)))
    }
}
