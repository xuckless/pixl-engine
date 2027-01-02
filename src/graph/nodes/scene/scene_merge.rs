//! `SceneMerge`: scenes side by side → one scene (their nodes in edge
//! order, materials renumbered).

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::value::{SceneContent, SceneNode, SceneValue};
use crate::graph::{
    Arity, EvalCx, Inputs, Op, Pictures, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// Port `scenes` (variadic, in order). No parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneMerge {}

impl Op for SceneMerge {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("scenes", ValueType::Scene, Arity::Variadic)]
    }

    fn pictures(&self, _port: usize) -> Pictures {
        Pictures::Carried
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn identity(&self, cx: &PlanCx) -> Option<usize> {
        (cx.inputs.len() == 1).then_some(0)
    }

    fn eval(&self, _cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let mut out = SceneValue {
            materials: Vec::new(),
            nodes: Vec::new(),
        };
        for v in inputs.many(0) {
            let Value::Scene(s) = v else {
                continue;
            };
            let base = out.materials.len();
            out.materials.extend(s.materials.iter().cloned());
            out.nodes.extend(s.nodes.iter().map(|n| SceneNode {
                world: n.world,
                shadow: n.shadow,
                content: match &n.content {
                    SceneContent::Mesh { geometry, material } => SceneContent::Mesh {
                        geometry: geometry.clone(),
                        material: base + material,
                    },
                    other @ (SceneContent::ImagePlane(_)
                    | SceneContent::Light(_)
                    | SceneContent::Environment { .. }) => other.clone(),
                },
            }));
        }
        Ok(Value::Scene(Arc::new(out)))
    }
}
