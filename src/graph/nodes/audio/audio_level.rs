//! `AudioLevel`: the RMS of the block's mono downmix (mean of the
//! channels; non-finite samples skipped) as a Scalar, over the window
//! `[at − window/2, at + window/2)` — the node asks its audio for the block
//! starting at `at − window/2`, so render it with `RenderSpan::Interval {
//! duration: window }`. What a layer expression's `audio` variable reads.
//! The sum-of-squares fold stays serial, in frame order: a parallel
//! reduction would reassociate the `f64` additions and could change the
//! last bit, so only cancellation is threaded through here (an entry
//! check, before the fold).

use serde::{Deserialize, Serialize};

use super::{audio_in, no_extent};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::time::Time;

/// A sound's level (RMS) around the render's time, as a number that can drive an animation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioLevel {
    /// The window in seconds (above 0).
    pub window: f64,
}

impl Op for AudioLevel {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("audio", ValueType::Audio, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Scalar
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(self.window.is_finite() && self.window > 0.0) {
            return Err(PixlError::invalid("window", "must be finite and above 0"));
        }
        Ok(())
    }

    fn times(&self, at: Time, _port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        Some(vec![at - Time::from_seconds_f64(self.window / 2.0)])
    }

    fn time_varying(&self) -> bool {
        true
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        no_extent(cx)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        cx.cancel.check(&cx.field)?;
        let a = audio_in(inputs, 0, "audio")?;
        let ch = a.channels.max(1) as usize;
        let (sum, n) = a
            .samples
            .chunks_exact(ch)
            .fold((0f64, 0usize), |(s, n), f| {
                let mono: f64 = f
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|v| f64::from(*v))
                    .sum::<f64>()
                    / ch as f64;
                (s + mono * mono, n + 1)
            });
        Ok(Value::Scalar(if n == 0 {
            0.0
        } else {
            (sum / n as f64).sqrt()
        }))
    }
}
