//! `SceneTransform`: a whole scene moved by a Transform (every node's world
//! becomes `transform · world`): a parent for imported or merged scenes.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::super::transform3::{IDENTITY, mul};
use super::scene_on;
use crate::error::PixlError;
use crate::graph::value::{SceneNode, SceneValue};
use crate::graph::{
    Arity, EvalCx, Inputs, Op, Pictures, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// Ports `scene`, `transform`. No parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneTransform {}

const SCENE: usize = 0;
const TRANSFORM: usize = 1;

impl Op for SceneTransform {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("scene", ValueType::Scene, Arity::Required),
            PortSpec::new("transform", ValueType::Transform, Arity::Required),
        ]
    }

    fn pictures(&self, port: usize) -> Pictures {
        match port {
            SCENE => Pictures::Carried,
            _ => Pictures::Host,
        }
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
        (cx.transform(TRANSFORM) == Some(IDENTITY)).then_some(SCENE)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(scene), Some(t)) = (scene_on(inputs, SCENE), inputs.transform(TRANSFORM)) else {
            return Err(PixlError::invariant(&cx.field, "no scene or no transform"));
        };
        Ok(Value::Scene(Arc::new(SceneValue {
            materials: scene.materials.clone(),
            nodes: scene
                .nodes
                .iter()
                .map(|n| SceneNode {
                    world: mul(&t, &n.world),
                    content: n.content.clone(),
                    shadow: n.shadow,
                })
                .collect(),
        })))
    }
}
