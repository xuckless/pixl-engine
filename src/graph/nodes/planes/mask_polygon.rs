//! `MaskPolygon`: a filled path (lasso, pen) as a coverage plane.

use serde::{Deserialize, Serialize};

use crate::color::mask::{MaskShape, Polygon};

/// Contours in fractions of the frame, filled by `fill_rule` (the polygon
/// rasteriser: exact in x, 1/16 in y). Refused by `polygon.…` as the mask
/// model does (point counts, coordinates inside the frame).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskPolygon {
    /// The contours and fill rule.
    pub polygon: Polygon,
}

impl super::Generator for MaskPolygon {
    fn shape(&self) -> MaskShape {
        MaskShape::Polygon(self.polygon.clone())
    }
}

generator_op!(MaskPolygon);
