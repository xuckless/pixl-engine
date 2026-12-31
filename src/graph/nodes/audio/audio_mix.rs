//! `AudioMix`: the sum of any number of audio blocks at a stated rate and
//! channel count, each scaled by its gain (`out[c] = src[min(c, src_ch − 1)]`,
//! no clamp). A block at another rate is resampled first, by a windowed sinc.

use serde::{Deserialize, Serialize};

use super::{at_rate, block_frames, from_buffer, no_extent};
use crate::clipfx;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::time::Time;

/// The sum of sounds, each by its gain, at a stated rate and channel count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioMix {
    /// Output channels (at least 1).
    pub channels: u16,
    /// Output frames a second (at least 1).
    pub rate: u32,
    /// One gain per `inputs` edge, in edge order (finite, at least 0).
    pub gains: Vec<f32>,
}

impl Op for AudioMix {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("inputs", ValueType::Audio, Arity::Variadic)]
    }

    fn output(&self) -> ValueType {
        ValueType::Audio
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.channels == 0 || self.rate == 0 {
            return Err(PixlError::invalid(
                "channels",
                "channels and rate must be at least 1",
            ));
        }
        if let Some(i) = self.gains.iter().position(|g| !g.is_finite() || *g < 0.0) {
            return Err(PixlError::invalid(
                &format!("gains[{i}]"),
                "must be finite and at least 0",
            ));
        }
        Ok(())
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
        let blocks: Vec<_> = inputs.audios(0).collect();
        if blocks.len() != self.gains.len() {
            return Err(PixlError::invalid(
                "gains",
                format!("{} gains for {} inputs", self.gains.len(), blocks.len()),
            ));
        }
        let start = blocks.first().map_or(Time::ZERO, |a| a.start);
        let mut buffers = Vec::with_capacity(blocks.len());
        for a in &blocks {
            cx.cancel.check(&cx.field)?;
            buffers.push(at_rate(a, self.rate)?);
        }
        if buffers.is_empty() {
            return Err(PixlError::invalid("inputs", "nothing to mix"));
        }
        let longest = buffers.iter().map(|b| b.frame_count()).max().unwrap_or(0);
        block_frames(longest as f64, usize::from(self.channels), "channels")?;
        let out = clipfx::mix(
            &buffers,
            &self.gains,
            self.channels,
            self.rate,
            &mut clipfx::MixPhase::default(),
            cx.threads.workers(),
            cx.cancel,
        )?;
        cx.cancel.check(&cx.field)?;
        Ok(from_buffer(out, start))
    }
}
