//! `MaskRange`: a hue / saturation / luma key of the frame as coverage.

use serde::{Deserialize, Serialize};

use crate::color::grade::{GradeSpace, HslKey};
use crate::color::mask::MaskShape;

/// The qualifier's key read from the `frame` port's pixels in `space`
/// (hue, saturation and luma mean different numbers in different spaces, so
/// it is stated). `key.blur_radius` must be 0 and `key.invert` false: soften
/// with `PlaneFeather`, invert with `PlaneInvert`. Reads only the pixel it
/// makes (reach 0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskRange {
    /// Which hue, saturation and luma are covered.
    pub key: HslKey,
    /// The space the key reads the pixels in.
    pub space: GradeSpace,
}

impl super::Generator for MaskRange {
    fn shape(&self) -> MaskShape {
        MaskShape::Range(self.key)
    }
    fn space(&self) -> Option<&GradeSpace> {
        Some(&self.space)
    }
    fn reads(&self, _shorter: u32) -> super::ReadReach {
        super::ReadReach::Within(0)
    }
}

generator_op!(MaskRange);
