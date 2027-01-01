//! `MaskRaster`: a greyscale file as a coverage plane.

use serde::{Deserialize, Serialize};

use crate::color::mask::{MaskShape, RasterMask};

/// A PNG, TIFF or JPEG XL (8/16-bit integer, grey) read, aspect-checked
/// against the frame and brought to the frame's geometry by the stated
/// resampler, closed to `0..=1`. Refused by `raster.source` when the file is
/// not the named format and by `raster.resampler` for `Ai`. The file is read
/// when the node is evaluated; the render cache holds the plane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskRaster {
    /// The plane's file and resampler.
    pub raster: RasterMask,
}

impl super::Generator for MaskRaster {
    fn shape(&self) -> MaskShape {
        MaskShape::Raster(self.raster.clone())
    }
}

generator_op!(MaskRaster);
