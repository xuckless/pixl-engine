//! `SeamCarve`: content-aware shrink by removing lowest-energy seams.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::document::carve_image;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::image::Image;
use crate::request::Depth;

/// Remove vertical seams to `target_width`, then horizontal seams to
/// `target_height` (shrink only: an enlarging target is refused by the field).
/// Energy is the luma gradient (central differences, replicated edges); each
/// seam is the dynamic-programming minimum, ties to the smaller index, so the
/// result is the same at any thread count. Colour and alpha lose the same
/// seams. The seams depend on the whole picture: the whole input is asked
/// (`Reach::Whole`) and the node is not region-exact in the sense a local op
/// is. The output's top-left is the input's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SeamCarve {
    /// Width in pixels to shrink to, at least 1 and at most the input's.
    pub target_width: u32,
    /// Height in pixels to shrink to, at least 1 and at most the input's.
    pub target_height: u32,
}

impl Op for SeamCarve {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        for (field, target) in [
            ("target_width", self.target_width),
            ("target_height", self.target_height),
        ] {
            if target == 0 {
                return Err(PixlError::invalid(field, "must be at least 1"));
            }
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        super::unit_scale(cx.scale, "SeamCarve")?;
        Ok(cx
            .input_extent(0)
            .map(|e| Rect::new(e.x, e.y, self.target_width, self.target_height)))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn exact(&self) -> bool {
        false
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(out)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image to carve"));
        };
        let (w, h, ch) = (img.rect.width, img.rect.height, img.channels as usize);
        let rgb = img.rgb.cpu()?;
        let a = match &img.alpha {
            Some(a) => Some(a.cpu()?),
            None => None,
        };
        let mut data = Vec::with_capacity(w as usize * h as usize * 4 * 4);
        for i in 0..w as usize * h as usize {
            for c in 0..3 {
                data.extend_from_slice(&rgb[i * ch + c.min(ch - 1)].to_ne_bytes());
            }
            data.extend_from_slice(&a.map_or(1.0, |a| a[i]).to_ne_bytes());
        }
        let source = Image {
            width: w,
            height: h,
            channels: 4,
            depth: Depth::F32,
            data,
            meta: crate::metadata::Meta::default(),
        };
        let carved = carve_image(
            &source,
            self.target_width,
            self.target_height,
            cx.threads.workers() as u32,
        )
        .map_err(|e| match e {
            PixlError::InvalidRequest { field, detail } => PixlError::InvalidRequest {
                field: field.replace("image.", ""),
                detail,
            },
            o => o,
        })?;
        let n = carved.width as usize * carved.height as usize;
        let f = |i: usize| {
            f32::from_ne_bytes([
                carved.data[i * 4],
                carved.data[i * 4 + 1],
                carved.data[i * 4 + 2],
                carved.data[i * 4 + 3],
            ])
        };
        let (mut rgb_o, mut alpha_o) = (Vec::with_capacity(n * ch), Vec::with_capacity(n));
        for p in 0..n {
            for c in 0..ch {
                rgb_o.push(f(p * 4 + c));
            }
            alpha_o.push(f(p * 4 + 3));
        }
        let opaque = img.alpha.is_none();
        // The whole carved picture, then the rectangle asked of it.
        let full = Arc::new(ImageValue::new(
            Rect::new(img.rect.x, img.rect.y, carved.width, carved.height),
            img.channels,
            Pixels::Cpu(rgb_o),
            (!opaque).then_some(Pixels::Cpu(alpha_o)),
            img.colour,
        ));
        Ok(Value::Image(ImageValue::cut(&full, out)?))
    }
}
