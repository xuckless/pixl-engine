//! `SceneDeep`: a scene seen through a camera → a Deep picture, by
//! `SceneRender`'s rasteriser and shading.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::super::scene::raster::{self, SamplePattern, Stands};
use super::super::scene::reflections::Reflections;
use super::super::scene::shadow::Shadows;
use super::super::scene::{camera_at, scene_on};
use super::DeepValue;
use crate::color::grade::Blend;
use crate::error::PixlError;
use crate::graph::value::DepthOfField;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Ports `scene`, `camera`. Its extent is the camera's `frame`. A sample
/// keeps what it sees up to the first solid surface. A thin lens is refused by
/// `camera`: its views see from different places, so no one depth holds them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneDeep {
    /// Where a pixel's coverage samples sit.
    pub antialiasing: SamplePattern,
    /// How the lights cast shadows.
    pub shadows: Shadows,
    /// What surfaces mirror.
    pub reflections: Reflections,
}

const SCENE: usize = 0;
const CAMERA: usize = 1;

impl Op for SceneDeep {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("scene", ValueType::Scene, Arity::Required),
            PortSpec::new("camera", ValueType::Camera, Arity::Required),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Deep
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.antialiasing.validate("antialiasing")?;
        self.shadows.validate("shadows")?;
        self.reflections.validate("reflections")
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let camera = camera_at(cx, CAMERA)?;
        if camera.depth_of_field != DepthOfField::Off {
            return Err(PixlError::invalid(
                "camera",
                "a deep picture is a pinhole's: state DepthOfField::Off",
            ));
        }
        Ok(Some(camera.frame))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(scene), Some(rect)) = (scene_on(inputs, SCENE), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no scene"));
        };
        let camera = camera_at(&cx.plan, CAMERA)?;
        let samples = raster::deep(
            scene,
            &camera,
            rect,
            self.antialiasing,
            self.shadows,
            self.reflections,
            Stands::of(cx.cache.zip(cx.under), &cx.plan),
            &cx.threads,
            cx.cancel,
            cx.limits,
            &cx.field,
        )?;
        Ok(Value::Deep(Arc::new(DeepValue {
            rect,
            pattern: self.antialiasing,
            blends: vec![Blend::NORMAL],
            samples,
        })))
    }
}
