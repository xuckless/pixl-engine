//! `PlaneGrow`: Select and Mask's Expand / Contract.

use serde::{Deserialize, Serialize};

use super::Shaper;
use crate::color::mask::FeatherEdge;
use crate::color::mask_raster::{self, Edges};
use crate::error::PixlError;
use crate::framing::Window;

/// Dilate (`grow > 0`) or erode (`grow < 0`) the plane by a square of
/// half-side `r = round(|grow| × shorter side)` pixels: the exact result of
/// `r` repeated 3×3 max (or min) passes, in one horizontal and one vertical
/// sliding-window pass. Outside the frame counts as unselected (shrinking a
/// full-frame selection opens a border of `r` pixels). Reach `r`; `grow = 0`
/// is a wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneGrow {
    /// `-0.5..=0.5` of the frame's shorter side.
    pub grow: f32,
}

impl PlaneGrow {
    pub(crate) fn px(&self, frame: (u32, u32)) -> usize {
        (f64::from(self.grow.abs()) * f64::from(frame.0.min(frame.1))).round() as usize
    }
}

impl Shaper for PlaneGrow {
    fn check(&self) -> Result<(), PixlError> {
        if !(-0.5..=0.5).contains(&self.grow) {
            return Err(PixlError::invalid("grow", "must be in -0.5..=0.5"));
        }
        Ok(())
    }
    fn is_identity(&self) -> bool {
        self.grow == 0.0
    }
    fn reach_px(&self, frame: (u32, u32)) -> super::ReadReach {
        super::ReadReach::Within(self.px(frame))
    }
    fn apply(&self, plane: &mut [f32], window: &Window, threads: usize) {
        mask_raster::grow(
            plane,
            window.width as usize,
            window.height as usize,
            self.px((window.frame_width, window.frame_height)),
            self.grow > 0.0,
            Edges::of(window, FeatherEdge::Zero),
            threads,
        );
    }
}

shaper_op!(PlaneGrow);
