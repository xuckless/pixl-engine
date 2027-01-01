//! `PlaneContrast`: Select and Mask's Contrast.

use serde::{Deserialize, Serialize};

use super::Shaper;
use crate::color::mask_raster;
use crate::error::PixlError;
use crate::framing::Window;

/// Harden a soft edge around its middle: `c' = clamp(½ + (c − ½)/(1 − t))`
/// (a hard step at `t = 1`). Reads no neighbour (reach 0); 0 is a wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneContrast {
    /// `0.0..=1.0`.
    pub contrast: f32,
}

impl Shaper for PlaneContrast {
    fn check(&self) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.contrast) {
            return Err(PixlError::invalid("contrast", "must be in 0.0..=1.0"));
        }
        Ok(())
    }
    fn is_identity(&self) -> bool {
        self.contrast == 0.0
    }
    fn keeps_clear(&self) -> bool {
        true
    }
    fn reach_px(&self, _frame: (u32, u32)) -> super::ReadReach {
        super::ReadReach::Within(0)
    }
    fn apply(&self, plane: &mut [f32], _window: &Window, threads: usize) {
        mask_raster::contrast(plane, self.contrast, threads);
    }
}

shaper_op!(PlaneContrast);
