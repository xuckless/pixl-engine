//! `Switch`: one of `inputs` images, chosen by `selector` (a number
//! rounded to the nearest index). Only the chosen input is planned and
//! made. Key `selector` with `Step` interpolation (`/selector`) to change
//! the graph's structure over time.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::time::Time;

/// Picks one input by index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Switch {
    /// How many input ports (`input0 …`) the node has (1..=64).
    pub inputs: u32,
    /// The chosen index, `0..inputs` after rounding.
    pub selector: f64,
}

impl Switch {
    pub(crate) fn chosen(&self) -> usize {
        self.selector.round().max(0.0) as usize
    }
}

impl Op for Switch {
    fn ports(&self) -> Vec<PortSpec> {
        (0..self.inputs)
            .map(|i| PortSpec::new(&format!("input{i}"), ValueType::Image, Arity::Optional))
            .collect()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(1..=64).contains(&self.inputs) {
            return Err(PixlError::invalid("inputs", "must be 1..=64"));
        }
        if !self.selector.is_finite() || self.selector.round() < 0.0 {
            return Err(PixlError::invalid(
                "selector",
                "must be finite and at least 0",
            ));
        }
        if self.chosen() >= self.inputs as usize {
            return Err(PixlError::invalid(
                "selector",
                format!(
                    "{} selects no port of {} inputs",
                    self.selector, self.inputs
                ),
            ));
        }
        Ok(())
    }

    fn times(&self, _at: Time, port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        if port == self.chosen() {
            None
        } else {
            Some(Vec::new())
        }
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        Some(self.chosen())
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(self.chosen()), cx.rect) else {
            return Err(PixlError::invalid(
                "selector",
                "the chosen port has no edge; connect it",
            ));
        };
        Ok(Value::Image(ImageValue::cut(img, rect)?))
    }
}
