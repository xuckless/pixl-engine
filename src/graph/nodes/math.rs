//! `Math`: a Scalar expression (`crate::expr`) over named Scalar inputs,
//! one port per name in `vars`, plus `time` in seconds.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::curve::eval_expr;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A number worked out from other numbers by an expression, one port per name in `vars`, plus `time` in seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Math {
    /// The expression (`crate::expr`); refused by `expr` when it does not parse.
    pub expr: String,
    /// The input ports, each a variable of the expression.
    pub vars: Vec<String>,
    /// Keys the expression's randomness.
    pub seed: u32,
}

impl Op for Math {
    fn ports(&self) -> Vec<PortSpec> {
        self.vars
            .iter()
            .map(|v| PortSpec::new(v, ValueType::Scalar, Arity::Required))
            .collect()
    }

    fn output(&self) -> ValueType {
        ValueType::Scalar
    }

    fn validate(&self) -> Result<(), PixlError> {
        crate::expr::validate(&self.expr)?;
        for (i, v) in self.vars.iter().enumerate() {
            if v.is_empty() || v == "time" || self.vars[..i].contains(v) {
                return Err(PixlError::invalid(
                    &format!("vars[{i}]"),
                    format!("{v:?} is empty, `time`, or named twice"),
                ));
            }
        }
        Ok(())
    }

    fn time_varying(&self) -> bool {
        true
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let vars = self
            .vars
            .iter()
            .enumerate()
            .map(|(p, v)| (v.clone(), inputs.scalar(p).unwrap_or(f64::NAN)))
            .collect();
        eval_expr(&self.expr, self.seed, cx.plan.at, vars, "expr").map(Value::Scalar)
    }
}
