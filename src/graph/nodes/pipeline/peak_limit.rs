//! `PeakLimit`: an image's light held to a stated peak, cd/m², each of
//! Rec.2020's channels by itself, as a PQ or HLG output holds it. It belongs
//! on the final pixels, after any resize and overlay: a resample's overshoot
//! and a grade's lift are held with the rest. A pixel with nothing over the
//! limit keeps its samples.

use serde::{Deserialize, Serialize};

use super::{image_in, recoloured};
use crate::color::master::WHITE_NITS;
use crate::color::{HdrLimit, hdr, pixlrgb};
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, ColourState, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// A picture's light held to a peak in nits, for the final pixels of an HDR output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PeakLimit {
    /// The brightest a channel may be, cd/m²; the image's headroom after.
    /// Refused by `peak_nits` unless above 203 and at most 10 000.
    pub peak_nits: f32,
    /// How light past `peak_nits` is held.
    pub limit: HdrLimit,
}

impl Op for PeakLimit {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        super::expand::check_peak(self.peak_nits)?;
        self.limit.check("limit", self.peak_nits)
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
        let c = img.channels as usize;
        let mut rgb = copy_on(img.rgb.cpu()?, &cx.threads);
        let limit = hdr::Limit::new(self.limit, self.peak_nits);
        let (to_2020, from_2020) = (pixlrgb::to_rec2020(), pixlrgb::from_rec2020());
        let limited: u64 = crate::par::map_runs_min(
            &mut rgb,
            c,
            crate::par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |_, run| {
                let mut held = 0u64;
                let mut nits = [0.0f32; 3];
                for px in run.chunks_exact_mut(c) {
                    let nits = &mut nits[..c];
                    nits.copy_from_slice(px);
                    pixlrgb::apply(nits, c, &to_2020);
                    nits.iter_mut().for_each(|v| *v *= WHITE_NITS);
                    let hits = limit.apply_all(nits);
                    if hits > 0 {
                        nits.iter_mut().for_each(|v| *v /= WHITE_NITS);
                        pixlrgb::apply(nits, c, &from_2020);
                        px.copy_from_slice(nits);
                        held += hits;
                    }
                }
                held
            },
        )
        .into_iter()
        .sum();
        cx.detail = Some(format!("{limited} samples held to the peak"));
        let colour = ColourState {
            headroom_nits: Some(self.peak_nits),
            ..img.colour
        };
        recoloured(img, rgb, colour, cx)
    }
}
