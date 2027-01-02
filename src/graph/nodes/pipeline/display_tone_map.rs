//! `DisplayToneMap`: the master's display tone map — light above SDR white
//! rolled off from the peak to white, colours toward white in the SDR
//! space's primaries (BT.2390's knee), nothing below the knee moved — so
//! the image has no headroom. Non-finite and negative samples are guarded
//! first. Replaces `apply::display_tone_map_to_white` (the master's SDR,
//! base and companion outputs).

use serde::{Deserialize, Serialize};

use super::{image_in, peak_nits, recoloured};
use crate::color::master::{self, MasterPeak};
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, ColourState, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Referred, Value,
    ValueType,
};

/// Light above SDR white rolled off to white, everything below a knee untouched.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DisplayToneMap {
    /// The luminance rolled off to white.
    pub peak: MasterPeak,
}

impl Op for DisplayToneMap {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        match self.peak {
            MasterPeak::Nits(n) if !(n > 0.0 && n <= master::MAX_NITS) => Err(PixlError::invalid(
                "peak",
                "must be above 0 and at most 10 000 cd/m²",
            )),
            MasterPeak::Nits(_) | MasterPeak::Measured => Ok(()),
        }
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        match self.peak {
            MasterPeak::Nits(_) => Reach::Rect(out),
            MasterPeak::Measured => Reach::Whole,
        }
    }

    fn exact(&self) -> bool {
        matches!(self.peak, MasterPeak::Nits(_))
    }

    // Colour alone: the alpha is the input's.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }

    // Measured, it reads the whole picture it is given.
    fn takes_short(&self, _port: usize) -> Option<usize> {
        self.exact().then_some(0)
    }

    fn shows_hidden(&self) -> bool {
        true
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        let c = img.channels as usize;
        let mut rgb = copy_on(img.rgb.cpu()?, &cx.threads);
        let guarded = master::final_guard(&mut rgb, c, cx.threads.workers());
        let peak = peak_nits(self.peak, img, cx.threads.workers())?;
        let rolled = match master::display_tone_map(peak) {
            Some(limit) => master::hold_to_white(&mut rgb, c, &limit, cx.threads.workers()),
            None => 0,
        };
        // Printed so the peak reads back as the same `f32`.
        cx.detail = Some(format!(
            "from {peak} cd/m²: {rolled} rolled off, {guarded} guarded"
        ));
        let colour = ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        };
        recoloured(img, rgb, colour, cx)
    }
}
