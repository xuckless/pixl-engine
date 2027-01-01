//! `SceneImagePlane`: a picture as a flat rectangle in a scene, posed by a
//! Transform in the canvas frame — how a 2D layer enters a scene. Its pixel
//! `(u, v)` is the canvas-frame point `(u, v, 0)` under `transform`, carried
//! into the world by `CANVAS_TO_WORLD`, exactly as `Place` poses it; seen
//! through the camera that frames the canvas at the identity transform it
//! is the picture itself (`SceneRender` states the rule).

use serde::{Deserialize, Serialize};

use super::super::transform3::{IDENTITY, mul};
use super::{one_node, validate_resampler, validate_shading};
use crate::error::PixlError;
use crate::graph::value::{CANVAS_TO_WORLD, ImagePlane, SceneContent, Shading};
use crate::graph::{
    Arity, EvalCx, Inputs, Op, Pictures, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::request::Resampler;

/// Ports: `image`, `transform` (the layer's pose in the canvas frame).
/// The plane is drawn from both sides and composites by its alpha
/// (`AlphaMode::Blend`, sorted per sample by depth).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneImagePlane {
    /// Nearest, Bilinear, CatmullRom or Lanczos3.
    pub resampler: Resampler,
    /// Multiplies the picture's alpha, `0..=1`.
    pub opacity: f32,
    /// `Unlit` for a 2D layer; `MetallicRoughness` lights it.
    pub shading: Shading,
}

const IMAGE: usize = 0;
const TRANSFORM: usize = 1;

impl Op for SceneImagePlane {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("transform", ValueType::Transform, Arity::Required),
        ]
    }

    /// The plane drawn is the picture's rectangle, whose edge texels its taps
    /// repeat: they must be clear, as far as the widest reach.
    fn takes_short(&self, port: usize) -> Option<usize> {
        let support = crate::warp::support_of(self.resampler).unwrap_or(1);
        let widest = support * crate::warp::MAX_MINIFICATION as usize;
        (port == IMAGE).then_some(widest + 1)
    }

    fn pictures(&self, port: usize) -> Pictures {
        match port {
            IMAGE => Pictures::Carried,
            _ => Pictures::Host,
        }
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn validate(&self) -> Result<(), PixlError> {
        validate_resampler(self.resampler, "resampler")?;
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(PixlError::invalid("opacity", "must be in 0..=1"));
        }
        validate_shading(&self.shading, "shading")
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(image), Some(pose)) = (inputs.image(IMAGE), inputs.transform(TRANSFORM)) else {
            return Err(PixlError::invariant(&cx.field, "no image or no transform"));
        };
        // A proxy's picture has fewer pixels, each as much of the canvas wider.
        let wide = 1.0 / cx.plan.scale.to_f64();
        let mut pixels = IDENTITY;
        (pixels[0], pixels[5]) = (wide, wide);
        Ok(one_node(
            mul(&mul(&CANVAS_TO_WORLD, &pose), &pixels),
            SceneContent::ImagePlane(ImagePlane {
                image: image.clone(),
                resampler: self.resampler,
                opacity: self.opacity,
                shading: self.shading,
            }),
            Vec::new(),
        ))
    }
}
