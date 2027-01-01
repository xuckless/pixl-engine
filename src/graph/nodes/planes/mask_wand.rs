//! `MaskWand`: Photoshop's magic wand as a coverage plane.

use serde::{Deserialize, Serialize};

use crate::color::grade::GradeSpace;
use crate::color::mask::{MaskShape, WandKey};

/// The seed pixel's colour, in `space`, and the 4-connected region (or every
/// pixel) within the RMS `tolerance` of it. The seed colour and the flood
/// are the frame's, so the node asks for the whole frame and a region of it
/// is the full render cut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskWand {
    /// The seed and tolerance.
    pub key: WandKey,
    /// The space colours are compared in.
    pub space: GradeSpace,
}

impl super::Generator for MaskWand {
    fn shape(&self) -> MaskShape {
        MaskShape::Wand(self.key)
    }
    fn space(&self) -> Option<&GradeSpace> {
        Some(&self.space)
    }
    fn reads(&self, _shorter: u32) -> super::ReadReach {
        super::ReadReach::Whole
    }
}

generator_op!(MaskWand);
