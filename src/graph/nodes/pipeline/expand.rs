//! `Expand`: an SDR image given headroom by a stated operator (BT.2446
//! Method A, or a linear scale of SDR white to stated nits) on Rec.2020's
//! channels. The image's headroom becomes `peak_nits`; nothing is held to it
//! here, so a grade and a resize after it work on the whole range, and a
//! `PeakLimit` after them holds the final pixels. Per pixel. With it,
//! `ColourPolicy::Expand`.

use serde::{Deserialize, Serialize};

use super::{image_in, recoloured};
use crate::color::master::WHITE_NITS;
use crate::color::{ExpandOperator, hdr, pixlrgb};
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, ColourState, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Referred, Value,
    ValueType,
};

/// An SDR picture given HDR headroom by a stated operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Expand {
    /// How SDR values are placed on the HDR scale.
    pub operator: ExpandOperator,
    /// The headroom the image is given, cd/m²: what the ops after it read as
    /// its peak. Refused by `peak_nits` unless above 203 and at most 10 000.
    pub peak_nits: f32,
}

/// An HDR peak, above SDR white and in PQ's range.
pub(super) fn check_peak(nits: f32) -> Result<(), PixlError> {
    if nits > WHITE_NITS && nits <= hdr::PQ_PEAK_NITS {
        return Ok(());
    }
    Err(PixlError::invalid(
        "peak_nits",
        "must be above SDR white (203 cd/m²) and at most 10 000",
    ))
}

impl Op for Expand {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        check_peak(self.peak_nits)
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
        if img.colour.headroom_nits.is_some() {
            return Err(PixlError::invalid(
                "inputs",
                "the image already holds light above SDR white — Expand takes an SDR image",
            ));
        }
        let (ch, c) = (img.channels, img.channels as usize);
        let mut rgb = copy_on(img.rgb.cpu()?, &cx.threads);
        let (to_2020, from_2020) = (pixlrgb::to_rec2020(), pixlrgb::from_rec2020());
        crate::par::map_runs_min(
            &mut rgb,
            c,
            crate::par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |_, run| match self.operator {
                // A scale commutes with the primaries move, so it is done
                // where the samples are: exactly 1 at 203, an identity.
                ExpandOperator::Linear { sdr_white_nits } => {
                    let scale = sdr_white_nits / WHITE_NITS;
                    run.iter_mut().for_each(|v| *v *= scale);
                }
                // Defined on Rec.2020's channels.
                ExpandOperator::Bt2446A => {
                    pixlrgb::apply(run, c, &to_2020);
                    hdr::bt2446a(run, ch);
                    run.iter_mut().for_each(|v| *v /= WHITE_NITS);
                    pixlrgb::apply(run, c, &from_2020);
                }
            },
        );
        let colour = ColourState {
            headroom_nits: Some(self.peak_nits),
            referred: Referred::Display,
            unbounded: true,
        };
        recoloured(img, rgb, colour, cx)
    }
}
