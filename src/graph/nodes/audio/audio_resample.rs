//! `AudioResample`: the block at another frame rate, by a windowed sinc
//! (`super::at_rate`, which says what happens at the block's ends).

use serde::{Deserialize, Serialize};

use super::{at_rate, audio_in, from_buffer, no_extent};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A sound at another sample rate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioResample {
    /// The new frames a second (at least 1).
    pub rate: u32,
}

impl Op for AudioResample {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("audio", ValueType::Audio, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Audio
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.rate == 0 {
            return Err(PixlError::invalid("rate", "must be at least 1"));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        no_extent(cx)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        None
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        cx.cancel.check(&cx.field)?;
        let a = audio_in(inputs, 0, "audio")?;
        let out = at_rate(a, self.rate)?;
        cx.cancel.check(&cx.field)?;
        Ok(from_buffer(out, a.start))
    }
}
