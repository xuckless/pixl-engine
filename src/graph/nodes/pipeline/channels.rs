//! `Channels`: the picture's colour channels made the stated count — a
//! grey picture expanded to three equal channels. The reverse (a colour
//! picture reduced to grey) is a conversion the graph does not guess at
//! and is refused by the lowering that builds this node, never silently
//! taken here. Alpha rides its own plane, untouched. Per pixel.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::image_in;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// A grey picture as three equal channels, or a picture as it stands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Channels {
    /// Colour channels: 1 or 3.
    pub channels: u8,
}

impl Op for Channels {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !matches!(self.channels, 1 | 3) {
            return Err(PixlError::invalid("channels", "1 or 3"));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // Colour alone: the alpha is the input's.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn shows_hidden(&self) -> bool {
        true
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        let out = cx.rect.unwrap_or(img.rect);
        if img.channels == self.channels {
            return Ok(Value::Image(ImageValue::cut(img, out)?));
        }
        if !(img.channels == 1 && self.channels == 3) {
            return Err(PixlError::invalid(
                "inputs",
                "a colour picture reduced to grey is a conversion — state pixel.channels for the picture's own colour channels",
            ));
        }
        let grey = img.rgb.cpu()?;
        let mut rgb = Vec::with_capacity(grey.len() * 3);
        for &v in grey {
            rgb.extend_from_slice(&[v, v, v]);
        }
        let whole = Arc::new(
            ImageValue::new(
                img.rect,
                3,
                crate::graph::Pixels::Cpu(rgb),
                img.alpha.clone(),
                img.colour,
            )
            .on_planes(img.planes)
            .on_primaries(img.primaries),
        );
        Ok(Value::Image(ImageValue::cut(&whole, out)?))
    }
}
