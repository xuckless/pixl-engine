//! `ChromaKey`: alpha from the RGB distance to `key` (smoothstep between
//! `tolerance` and `tolerance + softness`) and the key's dominant channel
//! pulled toward the larger of the other two (`clipfx::chroma_key`). The
//! picture is linear PixlRGB; the output image carries the key as its alpha
//! (the input's alpha is ignored).
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::clipfx::{check_key, chroma_key};
use crate::error::PixlError;
use crate::graph::nodes::effects::rgba_samples;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// A green or blue screen keyed out by its distance from a colour, with its spill pulled back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ChromaKey {
    /// The colour removed, linear PixlRGB.
    pub key: [f32; 3],
    /// At least 0: distance at or below which alpha is 0.
    pub tolerance: f32,
    /// Above 0: the distance over which alpha rises to 1.
    pub softness: f32,
}

impl Op for ChromaKey {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_key(self.key, self.tolerance, self.softness)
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
        let (alpha, rgb) = chroma_key(
            &rgba_samples(img)?,
            img.rect.width,
            img.rect.height,
            self.key,
            self.tolerance,
            self.softness,
            cx.threads.workers(),
            cx.cancel,
        )
        .map_err(|e| match e {
            PixlError::InvalidRequest { field, detail } => {
                PixlError::invalid(field.trim_start_matches("clipfx."), detail)
            }
            o => o,
        })?;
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
