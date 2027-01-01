//! `MaskRadialGradient`: an elliptical gradient as a coverage plane.

use serde::{Deserialize, Serialize};

use crate::color::mask::{MaskShape, RadialGradient};

/// Coverage 1 inside the ellipse scaled by `1 − feather`, 0 outside the
/// drawn ellipse, the ramp between (see `RadialGradient`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskRadialGradient {
    /// The ellipse and its falloff.
    pub gradient: RadialGradient,
}

impl super::Generator for MaskRadialGradient {
    fn shape(&self) -> MaskShape {
        MaskShape::RadialGradient(self.gradient)
    }
}

generator_op!(MaskRadialGradient);
