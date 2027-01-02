//! `SceneShadow`: how the surfaces of a scene stand to shadows → the same
//! scene with that stated on every node.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::scene_on;
use crate::error::PixlError;
use crate::graph::value::{AlphaMode, SceneNode, SceneValue};
use crate::graph::{
    Arity, EvalCx, Inputs, Op, Pictures, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// What a surface throws on the shadow maps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ShadowCast {
    /// As its material's alpha mode says: `Opaque` and `Mask` block, `Blend`
    /// (every image plane) does not.
    AsMaterial,
    /// Nothing.
    Nothing,
    /// Where its alpha is at least `cutoff`, `0..=1`, whatever its material
    /// draws: how a flat layer casts the shadow of its picture.
    Where {
        /// The least alpha that blocks.
        cutoff: f32,
    },
}

impl ShadowCast {
    /// The alpha mode a shadow map draws a surface of mode `own` by: what is
    /// `Blend` is not drawn.
    pub(crate) fn mode(self, own: AlphaMode) -> AlphaMode {
        match self {
            ShadowCast::AsMaterial => own,
            ShadowCast::Nothing => AlphaMode::Blend,
            ShadowCast::Where { cutoff } => AlphaMode::Mask { cutoff },
        }
    }
}

/// How a scene node's surfaces stand to shadows (`SceneRender`'s `shadows`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ShadowRole {
    /// What they block.
    pub casts: ShadowCast,
    /// Whether the lights' shadows fall on them.
    pub receives: bool,
}

impl ShadowRole {
    /// What a node that states nothing does.
    pub(crate) const AS_MATERIAL: ShadowRole = ShadowRole {
        casts: ShadowCast::AsMaterial,
        receives: true,
    };
}

/// Port `scene`. Lights and environments are unchanged by it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneShadow {
    /// What every node of the scene is given.
    pub shadow: ShadowRole,
}

impl Op for SceneShadow {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("scene", ValueType::Scene, Arity::Required)]
    }

    fn pictures(&self, _port: usize) -> Pictures {
        Pictures::Carried
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn validate(&self) -> Result<(), PixlError> {
        if let ShadowCast::Where { cutoff } = self.shadow.casts
            && !(0.0..=1.0).contains(&cutoff)
        {
            return Err(PixlError::invalid(
                "shadow.casts.Where.cutoff",
                "must be in 0..=1",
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

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.shadow == ShadowRole::AS_MATERIAL).then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(scene) = scene_on(inputs, 0) else {
            return Err(PixlError::invariant(&cx.field, "no scene"));
        };
        Ok(Value::Scene(Arc::new(SceneValue {
            materials: scene.materials.clone(),
            nodes: scene
                .nodes
                .iter()
                .map(|n| SceneNode {
                    shadow: self.shadow,
                    ..n.clone()
                })
                .collect(),
        })))
    }
}
