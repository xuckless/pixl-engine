//! `MaskDepthRange`: where a depth map holds a range of depths.
//!
//! A generator, like `MaskRaster`: the `frame` port's extent is the mask's
//! frame and no picture sample is read. The map named in the payload is
//! keyed on its own pixels first and the coverage brought to the frame
//! after (`mask_run`'s plan for the shape, called, not copied) — keying a
//! resampled map would trace every depth between near and far across a
//! hard edge and select a band that is in neither.

use serde::{Deserialize, Serialize};

use crate::color::mask::{DepthRange, MaskShape};

/// Coverage 1 where the map's sample lies in `near..=far` (in the map's own
/// units, which `quantity` says the direction of), falling to 0 over
/// `softness` past either edge (smoothstep). The map must have the frame's
/// aspect; it is read and keyed at its own geometry, then its coverage is
/// brought to the frame by `resampler`. Refused by the shape's own fields
/// (`…shape.DepthRange.depth.Raster…`) as the mask model does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskDepthRange {
    /// The depth map and the band of it covered.
    pub depth: DepthRange,
}

impl super::Generator for MaskDepthRange {
    fn shape(&self) -> MaskShape {
        MaskShape::DepthRange(self.depth.clone())
    }
}

generator_op!(MaskDepthRange);
