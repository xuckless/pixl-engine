//! `PlaneFeather`: a three-pass box blur of the plane's edge.

use serde::{Deserialize, Serialize};

use super::Shaper;
use crate::color::mask::Feather;
use crate::color::mask_raster::{self, Edges};
use crate::error::PixlError;
use crate::framing::Window;

/// Soften the edge by a blur of `round(radius × shorter side)` pixels (three
/// box passes, within a few percent of a Gaussian of σ ≈ r). `edge` says what
/// the frame's border is: `Zero` fades a shape that runs off the picture,
/// `Extend` keeps it solid. Reach `3r`; radius 0 is a wire. Refused by
/// `feather.radius` when `r` is over half the frame's shorter side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneFeather {
    /// The blur radius and edge behaviour.
    pub feather: Feather,
}

impl Shaper for PlaneFeather {
    fn check(&self) -> Result<(), PixlError> {
        self.feather.validate("feather")
    }
    fn is_identity(&self) -> bool {
        self.feather.radius == 0.0
    }
    fn reach_px(&self, frame: (u32, u32)) -> super::ReadReach {
        super::ReadReach::Within(self.feather.pixels(frame.0, frame.1) * 3)
    }
    fn check_frame(&self, frame: (u32, u32)) -> Result<(), PixlError> {
        let px = self.feather.pixels(frame.0, frame.1);
        if px > frame.0.min(frame.1) as usize / 2 {
            return Err(PixlError::invalid(
                "feather.radius",
                format!(
                    "{} of the shorter side is {px} px on a {}x{} frame, more than half of it — lower it",
                    self.feather.radius, frame.0, frame.1
                ),
            ));
        }
        Ok(())
    }
    fn apply(&self, plane: &mut [f32], window: &Window, threads: usize) {
        let px = self.feather.pixels(window.frame_width, window.frame_height);
        if px > 0 {
            mask_raster::feather(
                plane,
                window.width as usize,
                window.height as usize,
                px,
                Edges::of(window, self.feather.edge),
                threads,
            );
        }
    }
}

shaper_op!(PlaneFeather);
