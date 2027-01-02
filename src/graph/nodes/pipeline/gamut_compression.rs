//! `GamutCompression`: colours past a target gamut eased in along ICtCp's
//! hue lines, luminance kept (the master's gamut compression v2), from a
//! knee set by the picture's reach so a picture that fits moves nothing.
//! The target's top is the image's headroom (1.0 without). Replaces the
//! master egress's gamut step, and is `ConvertTo`'s `Compress`.

use serde::{Deserialize, Serialize};

use super::{image_in, recoloured};
use crate::color::master::{self, GamutTarget, MasterReach, WHITE_NITS};
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// The gamut eased into.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum GamutCompressionTarget {
    /// Display P3, the SDR output's and a gain map base's primaries.
    DisplayP3,
    /// Rec.2020, a PQ output's.
    Rec2020,
    /// A stated output's primaries (`ConvertTo`'s target). Its input is
    /// any working-space picture, not the master's guarded one, so the
    /// final guard runs first.
    Stated {
        /// The red, green and blue primaries as CIE `(x, y)` chromaticities.
        primaries: [[f64; 2]; 3],
    },
}

/// Colours past an output's gamut eased inside it, hue and luminance kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GamutCompression {
    /// The gamut colours are eased into.
    pub target: GamutCompressionTarget,
    /// How far past the target the picture reaches: measured on the whole
    /// image, or stated (1–64) as a preview's report gave it.
    pub reach: MasterReach,
}

impl Op for GamutCompression {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        match self.reach {
            MasterReach::Stated(r) if !(1.0..=64.0).contains(&r) => {
                Err(PixlError::invalid("reach", "must be 1–64"))
            }
            MasterReach::Stated(_) | MasterReach::Measured => Ok(()),
        }
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        match self.reach {
            MasterReach::Stated(_) => Reach::Rect(out),
            MasterReach::Measured => Reach::Whole,
        }
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        // A stated target runs the final guard at any reach, as the measured
        // run that reported it did.
        match self.target {
            GamutCompressionTarget::DisplayP3 | GamutCompressionTarget::Rec2020 => {
                matches!(self.reach, MasterReach::Stated(r) if r <= 1.0).then_some(0)
            }
            GamutCompressionTarget::Stated { .. } => None,
        }
    }

    fn exact(&self) -> bool {
        matches!(self.reach, MasterReach::Stated(_))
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
        let top = img.colour.headroom_nits.map_or(1.0, |n| n / WHITE_NITS);
        let mut rgb = copy_on(img.rgb.cpu()?, &cx.threads);
        let (target, guarded) = match self.target {
            GamutCompressionTarget::DisplayP3 => (GamutTarget::display_p3(top), None),
            GamutCompressionTarget::Rec2020 => (GamutTarget::pq(top * WHITE_NITS), None),
            GamutCompressionTarget::Stated { primaries } => (
                GamutTarget { primaries, top },
                Some(master::final_guard(&mut rgb, c, cx.threads.workers())),
            ),
        };
        // The measured reach rounds through `f32`, so the figure the
        // detail line states is the figure a stated reach renders with.
        let reach = match self.reach {
            MasterReach::Stated(r) => r,
            MasterReach::Measured => {
                let alpha = match &img.alpha {
                    Some(a) => Some(a.cpu()?),
                    None => None,
                };
                master::measure_reach(&rgb, c, alpha, target, cx.threads.workers()).unwrap_or(1.0)
                    as f32
            }
        };
        let moved = match master::Compression::new(f64::from(reach), master::GAMUT_ZONE_WIDTH) {
            Some(comp) => master::compress_gamut(&mut rgb, c, target, &comp, cx.threads.workers()),
            None => 0,
        };
        cx.detail = Some(match guarded {
            None => format!("reach {reach}, {moved} pixels moved"),
            Some(g) => format!("reach {reach}, {moved} pixels moved, {g} guarded"),
        });
        recoloured(img, rgb, img.colour, cx)
    }
}
