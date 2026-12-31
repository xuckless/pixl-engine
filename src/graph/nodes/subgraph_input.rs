//! `SubgraphInput`: a named hole in a [`Subgraph`](super::subgraph::Subgraph)'s
//! inner graph. The outer node's input port of the same `name` is what this
//! node outputs. It makes nothing by itself: rendered outside a subgraph it
//! is refused.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Marks an inner node that receives the outer `Subgraph` node's input port
/// called `name`, of type `value_type`. Names are unique within one inner
/// graph (refused by the `Subgraph`'s `graph`); the outer ports are these
/// names in node order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SubgraphInput {
    /// The outer port's name; not empty.
    pub name: String,
    /// What the port carries.
    pub value_type: ValueType,
}

impl SubgraphInput {
    fn unbound(&self) -> PixlError {
        PixlError::invalid(
            "name",
            format!(
                "the SubgraphInput {:?} is rendered outside a Subgraph; it stands for an outer node's input",
                self.name
            ),
        )
    }
}

impl Op for SubgraphInput {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        self.value_type
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.name.is_empty() {
            return Err(PixlError::invalid("name", "must not be empty"));
        }
        Ok(())
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Err(self.unbound())
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        Err(self.unbound())
    }
}
