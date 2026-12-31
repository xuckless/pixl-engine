//! `PlaneSmooth`: Select and Mask's Smooth.

use serde::{Deserialize, Serialize};

use super::Shaper;
use crate::color::mask_raster;
use crate::error::PixlError;
use crate::framing::Window;

/// Take the jaggies and noise out of a contour without softening it: three
/// box passes of radius `s = round(smooth × shorter side)` re-hardened about
/// the half level (`c' = clamp(½ + (g − ½)·σ√(2π))`, `σ² = s(s+1)`). A corner
/// rounds by about `s`; a speck narrower than about `s` drops out. Reach
/// `3s`; `smooth = 0` is a wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneSmooth {
    /// `0.0..=0.05` of the frame's shorter side.
    pub smooth: f32,
}

impl PlaneSmooth {
    pub(crate) fn px(&self, frame: (u32, u32)) -> usize {
        (f64::from(self.smooth) * f64::from(frame.0.min(frame.1))).round() as usize
    }
}

impl Shaper for PlaneSmooth {
    fn check(&self) -> Result<(), PixlError> {
        if !(0.0..=0.05).contains(&self.smooth) {
            return Err(PixlError::invalid("smooth", "must be in 0.0..=0.05"));
        }
        Ok(())
    }
    fn is_identity(&self) -> bool {
        self.smooth == 0.0
    }
    fn reach_px(&self, frame: (u32, u32)) -> super::ReadReach {
        super::ReadReach::Within(self.px(frame) * 3)
    }
    fn apply(&self, plane: &mut [f32], window: &Window, threads: usize) {
        mask_raster::smooth(
            plane,
            window.width as usize,
            window.height as usize,
            self.px((window.frame_width, window.frame_height)),
            threads,
        );
    }
}

shaper_op!(PlaneSmooth);
