//! `HeadroomCeiling`: an image's light held to a ceiling (`Ceiling::Peak`,
//! stated nits, or a display's white and peak) by the master's roll-off,
//! which moves only what it holds down, colours toward white in Rec.2020;
//! the image's headroom becomes the ceiling. Non-finite and negative
//! samples are guarded first (the master's final guard). Replaces the
//! ceiling step of `ColourPolicy::Master`'s egress.

use serde::{Deserialize, Serialize};

use super::{image_in, peak_nits, recoloured};
use crate::color::master::{self, Ceiling, MasterPeak, WHITE_NITS};
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, ColourState, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// A picture's light rolled off to a ceiling, only what lies above it moved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HeadroomCeiling {
    /// The picture's highlight peak, measured here or stated: the light the
    /// roll-off brings down to the ceiling.
    pub peak: MasterPeak,
    /// The light level the picture is held to.
    pub ceiling: Ceiling,
}

impl Op for HeadroomCeiling {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        // The peak as the display tone map takes it: one range for both.
        super::display_tone_map::DisplayToneMap { peak: self.peak }.validate()?;
        match self.ceiling {
            Ceiling::Nits(n) if !(WHITE_NITS..=master::MAX_NITS).contains(&n) => Err(
                PixlError::invalid("ceiling", "must be at least 203 and at most 10 000 cd/m²"),
            ),
            Ceiling::Display {
                white_nits,
                peak_nits,
            } if !(white_nits > 0.0 && peak_nits >= white_nits && peak_nits.is_finite()) => {
                Err(PixlError::invalid(
                    "ceiling",
                    "a display's peak is finite and at least its white, and its white above 0",
                ))
            }
            // The resolved ceiling: a huge headroom passes the top (or is
            // infinite).
            Ceiling::Display { .. }
                if master::ceiling_nits(self.ceiling, WHITE_NITS) > master::MAX_NITS =>
            {
                Err(PixlError::invalid(
                    "ceiling",
                    "a display's ceiling (203 × peak / white) is at most 10 000 cd/m²",
                ))
            }
            Ceiling::Peak | Ceiling::Nits(_) | Ceiling::Display { .. } => Ok(()),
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
        let ceiling = master::ceiling_nits(self.ceiling, peak);
        let limit = master::ceiling_limit(peak, ceiling);
        let held = master::hold_to_ceiling(&mut rgb, c, &limit, cx.threads.workers());
        // Printed so the figures read back as the same `f32`: a preview's
        // stated peak renders as the whole did.
        cx.detail = Some(format!(
            "peak {peak} cd/m², ceiling {ceiling}; {held} held, {guarded} guarded"
        ));
        let colour = ColourState {
            headroom_nits: Some(ceiling),
            ..img.colour
        };
        recoloured(img, rgb, colour, cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Out-of-range peaks and ceilings are refused by field: a non-finite
    /// display made the ceiling NaN, which `f32::clamp` panics on.
    #[test]
    fn a_peak_or_ceiling_out_of_range_is_refused() {
        let inf = f32::INFINITY;
        let display = |white_nits, peak_nits| Ceiling::Display {
            white_nits,
            peak_nits,
        };
        for (peak, ceiling, field) in [
            (MasterPeak::Measured, display(inf, inf), "ceiling"),
            (MasterPeak::Measured, display(203.0, inf), "ceiling"),
            (MasterPeak::Measured, display(1.0, 1000.0), "ceiling"),
            (MasterPeak::Nits(inf), Ceiling::Peak, "peak"),
            (MasterPeak::Nits(1e9), Ceiling::Peak, "peak"),
            (MasterPeak::Nits(-5.0), Ceiling::Peak, "peak"),
        ] {
            match (HeadroomCeiling { peak, ceiling }).validate() {
                Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field),
                other => panic!("{peak:?} {ceiling:?}: {other:?}"),
            }
        }
        let held = HeadroomCeiling {
            peak: MasterPeak::Nits(1000.0),
            ceiling: display(100.0, 1600.0),
        };
        assert!(held.validate().is_ok());
    }
}
