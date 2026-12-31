//! `MaskEllipse`: an ellipse, hard-edged, as a coverage plane.

use serde::{Deserialize, Serialize};

use crate::color::mask::{MaskShape, Point, RadialGradient, Radii, Ramp};

/// A hard-edged ellipse, round on screen (the radial gradient with feather
/// 0): covered where `d ≤ 1`, sampled at pixel centres.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskEllipse {
    /// Centre, fractions of the frame, `-1.0..=2.0` each.
    pub centre: Point,
    /// Half-axes as fractions of the frame's shorter side (equal radii are a
    /// circle on any frame).
    pub radii: Radii,
    /// Degrees, clockwise on screen.
    pub rotation: f32,
}

impl super::Generator for MaskEllipse {
    fn shape(&self) -> MaskShape {
        MaskShape::RadialGradient(RadialGradient {
            centre: self.centre,
            radii: self.radii,
            rotation: self.rotation,
            feather: 0.0,
            ramp: Ramp::Linear,
        })
    }
}

generator_op!(MaskEllipse);
