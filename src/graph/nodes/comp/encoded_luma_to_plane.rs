//! `EncodedLumaToPlane`: a picture's luminosity as SVG's `mask` and PDF's
//! soft masks measure it: on sRGB code values, not on light.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::color::cms::SpaceMove;
use crate::color::{ColourSpaceRef, RenderingIntent};
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach,
    Rect, Value, ValueType,
};
use crate::par;

/// Port `image`, RGB: the weighted sum of its sRGB-encoded channels, times its
/// alpha, held to `0..=1`, as a Coverage plane. [`LumaToPlane`] weighs light
/// instead.
///
/// [`LumaToPlane`]: super::luma_to_plane::LumaToPlane
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EncodedLumaToPlane {
    /// What each of red, green and blue counts for, each finite and at least 0:
    /// SVG states 0.2125, 0.7154, 0.0721 and PDF 0.3, 0.59, 0.11.
    pub weights: [f32; 3],
}

impl EncodedLumaToPlane {
    /// Linear PixlRGB into encoded sRGB.
    pub(crate) fn encode(&self) -> Result<SpaceMove, PixlError> {
        SpaceMove::into_named(
            &ColourSpaceRef::Srgb,
            3,
            RenderingIntent::RelativeColorimetric,
            true,
        )
    }
}

impl Op for EncodedLumaToPlane {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.weights.iter().all(|w| w.is_finite() && *w >= 0.0) {
            Ok(())
        } else {
            Err(PixlError::invalid(
                "weights",
                "must be finite and at least 0",
            ))
        }
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // The weighted sum is times the alpha.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        if img.channels != 3 {
            return Err(PixlError::invalid("inputs", "the image must be RGB"));
        }
        cx.cancel.check(&cx.field)?;
        let img = ImageValue::cut_on(img, rect, &cx.threads)?;
        let mut encoded = copy_on(img.rgb.cpu()?, &cx.threads);
        self.encode()?.apply(&mut encoded, cx.threads.workers())?;
        let alpha = img.alpha.as_ref().map(|a| a.cpu()).transpose()?;
        let w = self.weights;
        let mut data = vec![0f32; rect.pixels()];
        par::for_each_run_min(
            &mut data,
            1,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first, run| {
                for (i, v) in run.iter_mut().enumerate() {
                    let k = first + i;
                    let c = &encoded[k * 3..k * 3 + 3];
                    let y = w[0] * c[0] + w[1] * c[1] + w[2] * c[2];
                    *v = (y * alpha.map_or(1.0, |a| a[k])).clamp(0.0, 1.0);
                }
            },
        );
        cx.cancel.check(&cx.field)?;
        Ok(Value::Plane(Arc::new(PlaneValue {
            rect,
            data,
            role: PlaneRole::Coverage,
        })))
    }
}
