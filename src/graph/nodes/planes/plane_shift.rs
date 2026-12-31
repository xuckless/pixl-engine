//! `PlaneShift`: Select and Mask's Shift Edge.

use serde::{Deserialize, Serialize};

use super::Shaper;
use crate::color::mask_raster;
use crate::error::PixlError;
use crate::framing::Window;

/// Move the edge out (`shift > 0`) or in by `d = |shift| × shorter side`
/// pixels (to 1/256 of a pixel), round and continuously: with `n = ⌊d⌋`,
/// `f = d − n`, `c' = A + f(B − A)` where `A`, `B` are the max (grow) or min
/// (shrink) of the plane over the flat discs of radius `n` and `n + 1`. Reach
/// `n + 1` (`n` when `f = 0`); 0 is a wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneShift {
    /// `-0.05..=0.05` of the frame's shorter side, positive outward.
    pub shift: f32,
}

impl PlaneShift {
    /// The whole pixels `n` and the fraction `f` of `d`.
    pub(crate) fn nf(&self, frame: (u32, u32)) -> (usize, f32) {
        let d =
            (f64::from(self.shift.abs()) * f64::from(frame.0.min(frame.1)) * 256.0).round() / 256.0;
        (d.floor() as usize, (d - d.floor()) as f32)
    }
}

impl Shaper for PlaneShift {
    fn check(&self) -> Result<(), PixlError> {
        if !(-0.05..=0.05).contains(&self.shift) {
            return Err(PixlError::invalid("shift", "must be in -0.05..=0.05"));
        }
        Ok(())
    }
    fn is_identity(&self) -> bool {
        self.shift == 0.0
    }
    fn reach_px(&self, frame: (u32, u32)) -> super::ReadReach {
        let (n, f) = self.nf(frame);
        super::ReadReach::Within(n + usize::from(f > 0.0))
    }
    fn apply(&self, plane: &mut [f32], window: &Window, threads: usize) {
        let (n, f) = self.nf((window.frame_width, window.frame_height));
        mask_raster::shift(
            plane,
            window.width as usize,
            window.height as usize,
            n,
            f,
            self.shift > 0.0,
            threads,
        );
    }
}

shaper_op!(PlaneShift);
