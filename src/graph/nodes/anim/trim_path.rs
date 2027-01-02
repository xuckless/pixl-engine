//! `TrimPath`: the part of a path between two fractions of its arc length
//! (`anim::trim_path`: flattened, cut, an open subpath stays open, a closed
//! one opens unless the window is the whole `0..=1`).

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use crate::anim::trim_outline;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// The part of a path between two fractions of its length: animate them to draw it on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TrimPath {
    /// 0..=1, not above `end`.
    pub start: f32,
    /// 0..=1.
    pub end: f32,
}

impl Op for TrimPath {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("path", ValueType::Geometry, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Geometry
    }
    fn validate(&self) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.start) || !(self.start..=1.0).contains(&self.end) {
            return Err(PixlError::invalid("start", "need 0 <= start <= end <= 1"));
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
        let Some(Value::Geometry(g)) = inputs.one(0) else {
            return Err(PixlError::invariant(&cx.field, "no path"));
        };
        let outline = || Cow::Borrowed(g.outline());
        Ok(trim_outline(g, self.start, self.end, outline)?.into())
    }
}
