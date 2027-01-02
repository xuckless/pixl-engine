//! `MasterGuard`: the master's guard ([`crate::color::pixlrgb::Guard`]) as a
//! step of the graph. A pixel of `image` that was a colour in `before` and is
//! not one now is pulled back to the visible range's edge, luminance kept;
//! every other pixel keeps its bits, so a camera's own non-colours stay.
//!
//! The `Master` lowering runs it after every grade stage and every layer's
//! composite, `before` being what that step was given.

use serde::{Deserialize, Serialize};

use super::{image_in, recoloured};
use crate::color::pixlrgb;
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// The guard over one step. Grey has no chromaticity: `image` as it is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MasterGuard {}

pub(crate) const BEFORE: usize = 0;
pub(crate) const IMAGE: usize = 1;

impl Op for MasterGuard {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("before", ValueType::Image, Arity::Required),
            PortSpec::new("image", ValueType::Image, Arity::Required),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(IMAGE))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let before = image_in(inputs, BEFORE, cx)?;
        let img = image_in(inputs, IMAGE, cx)?;
        let out = cx.rect.unwrap_or(img.rect);
        if before.channels != img.channels {
            return Err(PixlError::invalid(
                "inputs",
                "before and image have different channel counts",
            ));
        }
        let before = ImageValue::cut(before, out)?;
        let img = ImageValue::cut(img, out)?;
        if img.channels != 3 {
            return Ok(Value::Image(img));
        }
        let guard = pixlrgb::Guard::new();
        let threads = cx.threads.workers();
        let colours = guard.colours(before.rgb.cpu()?, threads);
        let mut rgb = copy_on(img.rgb.cpu()?, &cx.threads);
        let pulled = guard.after(&mut rgb, &colours, threads).1;
        cx.detail = Some(format!("{pulled} pulled back"));
        recoloured(&img, rgb, img.colour, cx)
    }
}
