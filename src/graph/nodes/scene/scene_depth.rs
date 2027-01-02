//! `SceneDepth`: the depth of the nearest opaque surface (`Opaque` and
//! `Mask` materials; blended surfaces write none) at each pixel's centre,
//! seen through the camera's pinhole (its lens centre), along the view's
//! −Z in world units → a Plane(Depth). It runs the visibility half of
//! `SceneRender`'s rasteriser (no shading, no textures but a mask's alpha),
//! the cheap part, so the two share their maths, not a buffer.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::raster::{self, Output, SamplePattern};
use super::reflections::Reflections;
use super::shadow::Shadows;
use super::{camera_at, scene_on};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Inputs, Op, Pictures, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach, Rect,
    Value, ValueType,
};

/// Ports `scene`, `camera`. Its extent is the camera's `frame`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneDepth {
    /// The depth written where no surface is (finite; the caller's choice,
    /// e.g. the far plane).
    pub empty_depth: f32,
}

const SCENE: usize = 0;
const CAMERA: usize = 1;

impl Op for SceneDepth {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("scene", ValueType::Scene, Arity::Required),
            PortSpec::new("camera", ValueType::Camera, Arity::Required),
        ]
    }

    fn pictures(&self, port: usize) -> Pictures {
        match port {
            SCENE => Pictures::Kernel,
            _ => Pictures::Host,
        }
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !self.empty_depth.is_finite() {
            return Err(PixlError::invalid("empty_depth", "must be finite"));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(camera_at(cx, CAMERA)?.frame))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(scene), Some(out)) = (scene_on(inputs, SCENE), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no scene"));
        };
        let camera = camera_at(&cx.plan, CAMERA)?;
        let (data, _) = raster::render(
            scene,
            &camera,
            out,
            SamplePattern::Centre,
            Shadows::None,
            Reflections::None,
            Output::Depth {
                empty: self.empty_depth,
            },
            // No shadow map or tree to keep.
            None,
            &cx.threads,
            cx.cancel,
            cx.limits,
            &cx.field,
        )?;
        Ok(Value::Plane(Arc::new(PlaneValue {
            rect: out,
            data,
            role: PlaneRole::Depth,
        })))
    }
}
