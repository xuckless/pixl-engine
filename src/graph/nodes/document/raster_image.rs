//! `RasterImage`: a picture file as a document image layer's content.

use serde::{Deserialize, Serialize};

use super::{image_of_content, run_ctx};
use crate::color::mask::RasterRef;
use crate::document::image_content;
use crate::error::PixlError;
use crate::graph::{Brings, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A PNG, TIFF or JPEG XL (8/16-bit integer) read, its colour resolved and
/// linearised exactly as an overlay's is (an HDR picture is refused), at its
/// own pixels with its top-left at the canvas origin. `size` is the
/// picture's pixel size, stated because the plan needs the extent before the
/// file is read; a file of another size is refused by `size`. The file is
/// read when the node is evaluated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RasterImage {
    /// The picture file.
    pub source: RasterRef,
    /// `[width, height]` of the picture.
    pub size: [u32; 2],
}

impl Op for RasterImage {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        if self.size[0] == 0 || self.size[1] == 0 {
            return Err(PixlError::invalid("size", "must be at least 1 × 1"));
        }
        Ok(())
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Rect::new(0, 0, self.size[0], self.size[1])))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let rect = cx
            .rect
            .ok_or_else(|| PixlError::invariant(&cx.field, "no rectangle"))?;
        let content = image_content(&self.source, "source", &run_ctx(cx, self.size))?;
        if [content.width, content.height] != self.size {
            return Err(PixlError::invalid(
                "size",
                format!(
                    "the picture is {}x{}, not the stated {}x{}",
                    content.width, content.height, self.size[0], self.size[1]
                ),
            ));
        }
        Ok(image_of_content(&content, rect))
    }

    fn brings(&self) -> Brings {
        Brings::Whole
    }
}
