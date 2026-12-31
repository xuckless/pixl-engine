//! `CornerPin`: the content quad `src` of the input warped onto `dst` by
//! the dst→src homography (`tracking::corner_pin`, bilinear; outside the
//! source transparent), over the input's own rectangle. Corners are pixels
//! of that rectangle. The input is linear PixlRGB, alpha straight.
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::proxy_quad;
use crate::error::PixlError;
use crate::graph::nodes::effects::rgba_samples;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, NodeKind, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value,
    ValueType,
};
use crate::time::Rational;
use crate::tracking::corner_pin;

/// The four corners of a picture pinned to four others, in perspective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CornerPin {
    /// The quad in the input, corner order shared with `dst`.
    pub src: [[f32; 2]; 4],
    /// Where those corners land.
    pub dst: [[f32; 2]; 4],
}

impl Op for CornerPin {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::CornerPin(CornerPin {
            src: proxy_quad(self.src, scale),
            dst: proxy_quad(self.dst, scale),
        }))
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        let out = corner_pin(
            &rgba_samples(img)?,
            img.rect.width,
            img.rect.height,
            self.src,
            self.dst,
            cx.threads.workers(),
            cx.cancel,
        )?;
        let (mut rgb, mut alpha) = (Vec::new(), Vec::new());
        for p in out.as_chunks::<4>().0 {
            rgb.extend_from_slice(&p[..3]);
            alpha.push(p[3]);
        }
        let whole = Arc::new(ImageValue::new(
            img.rect,
            3,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            img.colour,
        ));
        Ok(Value::Image(ImageValue::cut(&whole, rect)?))
    }
}
