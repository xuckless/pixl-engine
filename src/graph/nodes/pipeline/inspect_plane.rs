//! `InspectPlane`: one grey plane read off the image beside the render —
//! where it sits above SDR white (`Headroom`: 0 at white and below, 1.0 at
//! `stops` above, luminance in Rec.2020), or how far each colour lies from
//! an output space's gamut (`GamutWarning`: ΔE2000 to its proof, 1.0 at
//! `scale`). Per pixel; a `Weight` plane, not clamped. Replaces
//! `Inspect::Headroom` and `Inspect::GamutWarning`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{cut_to, image_in};
use crate::color::master::WHITE_NITS;
use crate::color::{ColourSpaceRef, RenderingIntent, cms, hdr, pixlrgb};
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach, Rect, Value,
    ValueType,
};

/// Which plane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum InspectKind {
    /// The image's light above SDR white, 1.0 at `stops` above it (> 0).
    Headroom {
        /// How many stops above SDR white read as 1.0; above 0.
        stops: f32,
    },
    /// ΔE2000 from `to`'s gamut through `intent`, 1.0 at `scale` (> 0). An
    /// image with headroom is refused: proof an SDR image.
    GamutWarning {
        /// The output space proofed against.
        to: ColourSpaceRef,
        /// The intent of the proof.
        intent: RenderingIntent,
        /// Map black to black in the proof.
        black_point_compensation: bool,
        /// The ΔE2000 that reads as 1.0; above 0.
        scale: f32,
    },
}

/// A grey plane that shows where a picture is above SDR white, or outside an output's gamut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct InspectPlane {
    /// What the grey plane shows.
    pub inspect: InspectKind,
}

impl Op for InspectPlane {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn validate(&self) -> Result<(), PixlError> {
        let (field, v) = match &self.inspect {
            InspectKind::Headroom { stops } => ("inspect.stops", *stops),
            InspectKind::GamutWarning { scale, .. } => ("inspect.scale", *scale),
        };
        match v > 0.0 && v.is_finite() {
            true => Ok(()),
            false => Err(PixlError::invalid(field, "must be above 0")),
        }
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = &cut_to(image_in(inputs, 0, cx)?, cx)?;
        let ch = img.channels;
        let mut rgb = copy_on(img.rgb.cpu()?, &cx.threads);
        let data = match &self.inspect {
            InspectKind::Headroom { stops } => {
                let to_2020 = pixlrgb::to_rec2020();
                crate::par::for_each_run_min(
                    &mut rgb,
                    ch as usize,
                    crate::par::MIN_UNITS_PER_RUN,
                    &cx.threads,
                    |_, run| {
                        pixlrgb::apply(run, ch as usize, &to_2020);
                        for v in run.iter_mut() {
                            *v *= WHITE_NITS;
                        }
                    },
                );
                hdr::headroom_plane(&rgb, ch, WHITE_NITS, *stops)
            }
            InspectKind::GamutWarning {
                to,
                intent,
                black_point_compensation,
                scale,
            } => {
                if img.colour.headroom_nits.is_some() {
                    return Err(PixlError::invalid(
                        "inputs",
                        "a gamut warning proofs an SDR image — tone map it first",
                    ));
                }
                cms::gamut_distance(
                    &rgb,
                    ch,
                    to,
                    *intent,
                    *black_point_compensation,
                    cx.threads.workers(),
                )?
                .into_iter()
                .map(|d| d / scale)
                .collect()
            }
        };
        Ok(Value::Plane(Arc::new(PlaneValue {
            rect: img.rect,
            data,
            role: PlaneRole::Weight,
        })))
    }
}
