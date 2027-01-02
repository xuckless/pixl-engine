//! `ToneMap`: an image with headroom brought into SDR by a stated operator:
//! moved into Rec.2020, in cd/m² (1.0 = 203), through `operator` and
//! `mode` from `source_peak_nits` to `target_peak_nits`, which becomes
//! SDR white; back in PixlRGB with no headroom. Per pixel. Replaces
//! `ColourPolicy::ToneMap`'s operator (`apply::tone_map_tail`).

use serde::{Deserialize, Serialize};

use super::{image_in, recoloured};
use crate::color::master::WHITE_NITS;
use crate::color::{ToneMapMode, ToneMapOperator, hdr, pixlrgb};
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, ColourState, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Referred, Value,
    ValueType,
};

/// An HDR picture brought into SDR by a stated operator, from one peak in nits to another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ToneMap {
    /// The curve that rolls highlights off.
    pub operator: ToneMapOperator,
    /// What the curve is applied to.
    pub mode: ToneMapMode,
    /// The luminance the operator treats as the source's brightest, cd/m².
    pub source_peak_nits: f32,
    /// The luminance that becomes SDR white, cd/m².
    pub target_peak_nits: f32,
}

impl Op for ToneMap {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        for (field, v) in [
            ("source_peak_nits", self.source_peak_nits),
            ("target_peak_nits", self.target_peak_nits),
        ] {
            if !(v > 0.0 && v <= hdr::PQ_PEAK_NITS) {
                return Err(PixlError::invalid(
                    field,
                    "must be above 0 and at most 10 000 cd/m²",
                ));
            }
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // Colour alone: the alpha is the input's.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn shows_hidden(&self) -> bool {
        true
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        let (ch, c) = (img.channels, img.channels as usize);
        let mut rgb = copy_on(img.rgb.cpu()?, &cx.threads);
        let (to_2020, from_2020) = (pixlrgb::to_rec2020(), pixlrgb::from_rec2020());
        crate::par::for_each_run_min(
            &mut rgb,
            c,
            crate::par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |_, run| {
                pixlrgb::apply(run, c, &to_2020);
                for v in run.iter_mut() {
                    *v *= WHITE_NITS;
                }
                hdr::tone_map(
                    run,
                    ch,
                    self.operator,
                    self.mode,
                    self.source_peak_nits,
                    self.target_peak_nits,
                );
                pixlrgb::apply(run, c, &from_2020);
            },
        );
        let colour = ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        };
        recoloured(img, rgb, colour, cx)
    }
}
