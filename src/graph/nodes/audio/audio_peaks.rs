//! `AudioPeaks`: min and max per bucket of the block's mono downmix, for a
//! waveform (`clipfx::waveform_peaks`). The Measurement holds a
//! `Vec<(f32, f32)>`, `buckets` long.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{audio_in, no_extent, to_buffer};
use crate::clipfx;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A sound's lowest and highest sample in each of `buckets` slices, for a waveform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioPeaks {
    /// How many equal parts of the block (1..=65536).
    pub buckets: usize,
}

impl Op for AudioPeaks {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("audio", ValueType::Audio, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Measurement
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(1..=65536).contains(&self.buckets) {
            return Err(PixlError::invalid("buckets", "must be 1..=65536"));
        }
        Ok(())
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
        Ok(Value::Measurement(Arc::new(clipfx::waveform_peaks(
            &to_buffer(a),
            self.buckets,
            cx.threads.workers(),
            cx.cancel,
        )?)))
    }
}
