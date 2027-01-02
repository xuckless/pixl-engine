//! `SceneRender`: a scene seen through a camera → an Image (linear
//! PixlRGB, straight alpha, 1.0 = SDR white), drawn by the rasteriser in
//! `raster` (deterministic, tile-parallel, the same at any thread count; a
//! region is the full render cut).
//!
//! **The 2D identity.** A scene that is one unlit image plane, seen through
//! a pinhole, *is* `Place`: the same homography, the same sampler, the same
//! edge — so a 2D layer is the `z = 0` case of the 3D path, sample for
//! sample, and through the camera that frames the canvas (orthographic,
//! `height` = the canvas height, `frame` = the canvas, at
//! `(w/2, −h/2, 0)` looking down −Z) at the identity pose it is the
//! picture's own samples, cut. The scene is not a plan-time value, so this
//! is decided when the scene arrives, not by the plan.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::super::place::PlaneMap;
use super::raster::{self, Output, SamplePattern, Stands};
use super::reflections::Reflections;
use super::shadow::Shadows;
use super::{camera_at, scene_on};
use crate::error::PixlError;
use crate::graph::value::{
    CameraValue, DepthOfField, ImagePlane, SceneContent, SceneValue, Shading,
};
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Inputs, Op, Pictures, Pixels, PlanCx, PortSpec, Reach,
    Rect, Value, ValueType,
};
use crate::par;

/// Ports `scene`, `camera`. Its extent is the camera's `frame`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneRender {
    /// Where a pixel's coverage samples sit.
    pub antialiasing: SamplePattern,
    /// How the lights cast shadows.
    pub shadows: Shadows,
    /// What surfaces mirror.
    pub reflections: Reflections,
    /// Every output value times `2^exposure_stops` (lights, emission and
    /// unlit colour alike); finite.
    pub exposure_stops: f64,
    /// What the output's numbers mean. A value past the stated headroom
    /// (past 1.0 when `headroom_nits` is `None`) is refused by
    /// `colour.headroom_nits`, naming the peak the render reached.
    pub colour: ColourState,
}

const SCENE: usize = 0;
const CAMERA: usize = 1;

/// `values` past `colour`'s headroom, refused by field.
pub(crate) fn hold_headroom(
    values: &[f32],
    colour: &ColourState,
    threads: &crate::par::Threads,
) -> Result<(), PixlError> {
    let peak = par::map_ranges_min(
        values.len(),
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, count| {
            values[first..first + count]
                .iter()
                .fold(0f32, |m, v| m.max(*v))
        },
    )
    .into_iter()
    .fold(0f32, f32::max);
    hold_peak(peak, colour)
}

/// A render's brightest value past `colour`'s headroom, refused by field.
pub(crate) fn hold_peak(peak: f32, colour: &ColourState) -> Result<(), PixlError> {
    let limit = colour
        .headroom_nits
        .map_or(1.0, |n| n / crate::color::master::WHITE_NITS);
    if peak > limit {
        return Err(PixlError::invalid(
            "colour.headroom_nits",
            format!(
                "the render reaches {:.1} cd/m² ({peak} × SDR white), past the stated headroom; state at least that, or lower exposure_stops",
                peak * crate::color::master::WHITE_NITS
            ),
        ));
    }
    Ok(())
}

/// Premultiplied `rgb` divided by its `alpha`, times `gain`.
pub(crate) fn straight(rgb: &mut [f32], alpha: &[f32], gain: f32, threads: &crate::par::Threads) {
    par::for_each_run_min(rgb, 3, par::MIN_UNITS_PER_RUN, threads, |first, run| {
        for (i, px) in run.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let a = alpha[first + i];
            for v in px {
                *v = if a >= crate::resize::UNPREMULTIPLY_FLOOR {
                    *v / a * gain
                } else {
                    0.0
                };
            }
        }
    });
}

/// What a placed plane's report says.
pub(crate) const PLACED: &str = "one unlit image plane: placed (Place's sampler)";

impl SceneRender {
    /// The 2D identity: one unlit image plane through a pinhole is Place.
    pub(crate) fn placed<'a>(
        &self,
        scene: &'a SceneValue,
        camera: &CameraValue,
    ) -> Result<Option<(&'a ImagePlane, PlaneMap)>, PixlError> {
        Ok(match (scene.nodes.as_slice(), camera.depth_of_field) {
            ([node], DepthOfField::Off) => match &node.content {
                SceneContent::ImagePlane(p) if p.shading == Shading::Unlit => {
                    Some((p, PlaneMap::through(camera, &node.world)?))
                }
                SceneContent::ImagePlane(_)
                | SceneContent::Mesh { .. }
                | SceneContent::Light(_)
                | SceneContent::Environment { .. } => None,
            },
            _ => None,
        })
    }

    /// What a drawn scene's report says.
    pub(crate) fn line(scene: &SceneValue, views: usize) -> String {
        format!("{} scene nodes, {views} lens samples", scene.nodes.len())
    }
}

impl Op for SceneRender {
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
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.antialiasing.validate("antialiasing")?;
        self.shadows.validate("shadows")?;
        self.reflections.validate("reflections")?;
        if !self.exposure_stops.is_finite() {
            return Err(PixlError::invalid("exposure_stops", "must be finite"));
        }
        if self
            .colour
            .headroom_nits
            .is_some_and(|n| !(n.is_finite() && n > 0.0))
        {
            return Err(PixlError::invalid(
                "colour.headroom_nits",
                "must be finite and above 0",
            ));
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
        let gain = self.exposure_stops.exp2() as f32;
        if let Some((p, map)) = self.placed(scene, &camera)? {
            let placed = map.place(&p.image, out, p.resampler, &cx.threads)?;
            // The placed picture is its own here, or the scene's at the
            // identity, which is copied.
            let placed = Arc::unwrap_or_clone(placed);
            let own = |samples: Pixels| match samples {
                Pixels::Cpu(v) => Ok(v),
                on @ Pixels::Gpu(_) => on.cpu().map(<[f32]>::to_vec),
            };
            let mut rgb = own(placed.rgb)?;
            if gain != 1.0 {
                rgb.iter_mut().for_each(|v| *v *= gain);
            }
            let alpha = match placed.alpha {
                Some(a) => {
                    let mut a = own(a)?;
                    if p.opacity != 1.0 {
                        a.iter_mut().for_each(|v| *v *= p.opacity);
                    }
                    Some(Pixels::Cpu(a))
                }
                None if p.opacity != 1.0 => Some(Pixels::Cpu(vec![p.opacity; out.pixels()])),
                None => None,
            };
            hold_headroom(&rgb, &self.colour, &cx.threads)?;
            cx.detail = Some(PLACED.to_string());
            return Ok(Value::Image(Arc::new(
                ImageValue::new(out, placed.channels, Pixels::Cpu(rgb), alpha, self.colour)
                    .on_planes(placed.planes),
            )));
        }
        let (mut rgb, alpha) = raster::render(
            scene,
            &camera,
            out,
            self.antialiasing,
            self.shadows,
            self.reflections,
            Output::Colour,
            Stands::of(cx.cache.zip(cx.under), &cx.plan),
            &cx.threads,
            cx.cancel,
            cx.limits,
            &cx.field,
        )?;
        straight(&mut rgb, &alpha, gain, &cx.threads);
        hold_headroom(&rgb, &self.colour, &cx.threads)?;
        cx.detail = Some(SceneRender::line(scene, camera.lens_points().len()));
        Ok(Value::Image(Arc::new(ImageValue::new(
            out,
            3,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(
                alpha.into_iter().map(|a| a.clamp(0.0, 1.0)).collect(),
            )),
            self.colour,
        ))))
    }
}
