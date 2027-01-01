//! `MaskStrokes`: brush strokes as vectors, as a coverage plane (E36).

use serde::{Deserialize, Serialize};

use crate::color::mask::{BrushStrokes, MaskShape};

/// Dabs in frame fractions, rasterised at the frame's own size: flow per
/// stroke, strokes combined by screen, pressure scaling flow (see
/// `BrushStrokes`). Reads no pixel and nothing outside its own; a pixel's
/// value depends on its position alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskStrokes {
    /// The brush strokes.
    pub strokes: BrushStrokes,
}

impl super::Generator for MaskStrokes {
    fn shape(&self) -> MaskShape {
        MaskShape::Strokes(self.strokes.clone())
    }
}

generator_op!(MaskStrokes);
