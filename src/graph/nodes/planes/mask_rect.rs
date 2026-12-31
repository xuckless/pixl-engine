//! `MaskRect`: a rectangle, hard-edged, as a coverage plane.

use serde::{Deserialize, Serialize};

use crate::color::mask::{Contour, FillRule, MaskShape, Point, Polygon};

/// A rectangle in fractions of the frame (`frame` port's extent): coverage 1
/// inside, exact fractions at pixel edges (the polygon rasteriser's, 16
/// sub-scanlines). Soften it with `PlaneFeather`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskRect {
    /// Left edge, `0.0..=1.0` of the frame's width.
    pub x0: f32,
    /// Top edge, `0.0..=1.0` of the frame's height.
    pub y0: f32,
    /// Right edge, `0.0..=1.0`; must be above `x0`.
    pub x1: f32,
    /// Bottom edge, `0.0..=1.0`; must be above `y0`.
    pub y1: f32,
}

impl super::Generator for MaskRect {
    fn shape(&self) -> MaskShape {
        let p = |x, y| Point { x, y };
        MaskShape::Polygon(Polygon {
            contours: vec![Contour {
                points: vec![
                    p(self.x0, self.y0),
                    p(self.x1, self.y0),
                    p(self.x1, self.y1),
                    p(self.x0, self.y1),
                ],
            }],
            fill_rule: FillRule::NonZero,
        })
    }
}

generator_op!(MaskRect);
