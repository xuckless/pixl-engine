//! `Enhance`: the enhance chain's model steps — `Model` (×1: denoise,
//! deblur, artefacts; `strength`-blended) and `Upscale` (×s, alpha as the
//! step says) — in order, each tiled as stated, conditioned as stated (a
//! measured noise level on the frame it is shown), its session from
//! `Resources::model_sessions` or loaded. A step shown `ModelSpace::Srgb`
//! sees the image encoded as sRGB, clipped to `0..=1`; one shown
//! `ModelSpace::PixlRgb` sees linear PixlRGB through its stated curve, so
//! light above white goes in. An image with headroom is refused before any
//! step that is not `PixlRgb`. `Upscale` is `Resampler::Ai`. Replaces
//! `enhance::run_models` in `convert` and `ConvertRequest::upscaler`.

use serde::{Deserialize, Serialize};

use super::{image_in, reframed};
use crate::color::apply::{FloatFrame, Pixels};
use crate::color::cms;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::request::{Depth, EnhanceStep};

/// Model steps on a picture, in order: denoise, deblur, restore, upscale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Enhance {
    /// `Model` and `Upscale` steps (a `JpegReconstruct` is a source node).
    pub steps: Vec<EnhanceStep>,
}

impl Op for Enhance {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        for (i, step) in self.steps.iter().enumerate() {
            match step {
                EnhanceStep::JpegReconstruct(_) => {
                    return Err(PixlError::invalid(
                        &format!("steps[{i}]"),
                        "a JPEG reconstruction is the JpegReconstruct source node",
                    ));
                }
                EnhanceStep::Model(_) | EnhanceStep::Upscale(_) => {}
            }
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0).map(|e| {
            let (w, h) = crate::enhance::size_after(&self.steps, (e.width, e.height));
            Rect::new(0, 0, w, h)
        }))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        self.steps.is_empty().then_some(0)
    }

    fn exact(&self) -> bool {
        false
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        if (img.rect.x, img.rect.y) != (0, 0) {
            return Err(PixlError::invalid(
                "inputs",
                "the chain runs on a frame at the canvas origin — Place it after",
            ));
        }
        if img.colour.unbounded
            || img.colour.headroom_nits.is_some()
            || img.colour.referred == crate::graph::Referred::Scene
        {
            crate::enhance::float_source_steps(&self.steps, 0)
                .map_err(|e| super::renamed(e, "enhance", "steps"))?;
        }
        let meta = crate::metadata::Meta {
            icc: Some(cms::pixlrgb_icc(true)?),
            ..crate::metadata::Meta::default()
        };
        let plan = crate::color::apply::plan_working(&meta, img.channels)?;
        let frame = FloatFrame {
            width: img.rect.width,
            height: img.rect.height,
            colour_ch: img.channels,
            colour: img.rgb.cpu()?.to_vec(),
            alpha: match &img.alpha {
                Some(a) => Some(a.cpu()?.to_vec()),
                None => None,
            },
            source_depth: Depth::F32,
            meta,
        };
        let (out, reports) = crate::enhance::run_models(
            Pixels::Float(frame),
            &self.steps,
            0,
            &plan,
            cx.threads.workers(),
            cx.cancel,
            crate::ai::session::Sessions::of(&cx.plan.resources.model_sessions),
            None,
        )
        .map_err(|e| super::renamed(e, "enhance", "steps"))?;
        cx.detail = Some(format!("{reports:?}"));
        match out {
            Pixels::Float(f) => reframed(
                img,
                (f.colour, f.alpha, f.width, f.height),
                (0, 0),
                crate::graph::ImagePlanes::Frame,
                cx,
            ),
            Pixels::Int(_) => Err(PixlError::invariant(
                &cx.field,
                "the chain hands a float frame back",
            )),
        }
    }
}
