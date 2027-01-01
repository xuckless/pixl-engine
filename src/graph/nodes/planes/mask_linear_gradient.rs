//! `MaskLinearGradient`: Lightroom's linear gradient as a coverage plane.

use serde::{Deserialize, Serialize};

use crate::color::mask::{LinearGradient, MaskShape};

/// Full coverage on `from`'s side, none past `to`, the ramp between; both
/// lines perpendicular to `from → to` in pixels (see `LinearGradient`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskLinearGradient {
    /// The gradient's two lines and ramp.
    pub gradient: LinearGradient,
}

impl super::Generator for MaskLinearGradient {
    fn shape(&self) -> MaskShape {
        MaskShape::LinearGradient(self.gradient)
    }
}

generator_op!(MaskLinearGradient);
