//! `MaskEdges`: where the picture has edges, as a coverage plane.

use serde::{Deserialize, Serialize};

use crate::color::grade::GradeSpace;
use crate::color::mask::{EdgeKey, MaskShape};

/// The luminance's gradient at scale `key.sigma` (a fraction of the shorter
/// side), read from the frame's pixels in `space`; reach `⌈3σ⌉ + 1` pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskEdges {
    /// The scale and thresholds of the edge key.
    pub key: EdgeKey,
    /// The space whose luminance is read.
    pub space: GradeSpace,
}

impl super::Generator for MaskEdges {
    fn shape(&self) -> MaskShape {
        MaskShape::Edges(self.key)
    }
    fn space(&self) -> Option<&GradeSpace> {
        Some(&self.space)
    }
    fn reads(&self, shorter: u32) -> super::ReadReach {
        super::ReadReach::of_px(crate::color::detail::edge_reach(self.key.sigma_px(shorter)))
    }
}

generator_op!(MaskEdges);
