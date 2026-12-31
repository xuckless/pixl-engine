//! `TextMetrics`: what a layout says of itself.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::text::layout::metrics;

/// The laid `glyphs` as a `Measurement` holding a
/// `crate::text::layout::TextMetricsReport`: every line (its text bytes,
/// bounds, baseline, ascent, descent, visible width, direction), the text
/// byte ranges that overflowed, and the union of the line bounds. This is
/// what auto-layout reads to size a text layer, instead of assuming an
/// advance per character. Refused by `glyphs` when they are not laid out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextMetrics {}

impl Op for TextMetrics {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("glyphs", ValueType::Glyphs, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Measurement
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(Value::Glyphs(g)) = inputs.one(0) else {
            return Err(PixlError::invariant(&cx.field, "no glyphs to measure"));
        };
        Ok(Value::Measurement(Arc::new(metrics(g)?)))
    }
}
