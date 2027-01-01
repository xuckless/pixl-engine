//! `SceneEnvironment`: a panorama that lights a scene from all round.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::environment::Environment;
use super::{one_node, placement};
use crate::error::PixlError;
use crate::graph::value::SceneContent;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Whether an environment's panorama is seen.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum EnvironmentBackground {
    /// It only lights the scene.
    Hidden,
    /// It also lies behind everything, alpha 1: every coverage sample reads
    /// the panorama along its own ray. Several shown ones add, as their light
    /// does.
    Shown,
}

/// Ports `image` (an equirectangular panorama of light, linear PixlRGB: its
/// middle toward −Z, its top +Y), `transform` (optional: only its turn
/// counts). It lights `MetallicRoughness` surfaces, diffuse and mirrored; it
/// throws no shadow. `background` states whether it is drawn too
/// (`SceneDepth` sees nothing of it).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneEnvironment {
    /// Multiplies the picture's light, at least 0: at 1 a white patch of it
    /// shines like SDR white.
    pub brightness: f32,
    /// Whether the camera also sees the panorama behind everything.
    pub background: EnvironmentBackground,
}

const IMAGE: usize = 0;
const TRANSFORM: usize = 1;

impl Op for SceneEnvironment {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("transform", ValueType::Transform, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(self.brightness.is_finite() && self.brightness >= 0.0) {
            return Err(PixlError::invalid(
                "brightness",
                "must be finite and at least 0",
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

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(image) = inputs.image(IMAGE) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        let environment =
            Environment::new(image, self.brightness, &cx.threads, (cx.cancel, &cx.field))?;
        Ok(one_node(
            placement(inputs, TRANSFORM),
            SceneContent::Environment {
                light: Arc::new(environment),
                background: self.background,
            },
            Vec::new(),
        ))
    }
}
