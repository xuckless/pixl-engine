//! `AudioGain`: the block times a gain that changes over the block. The
//! `gain` port is a Scalar asked at `at + k·step` for `k = 0 ..= ⌈duration /
//! step⌉` (`duration` is the render's `RenderSpan::Interval`; an `Instant`
//! render is refused by field `span`) (give it a `Constant` with a keyed curve: a clip's gain, a fade,
//! an automation); the gain between two asked times is linear, past the
//! last it is held. A fade is a gain curve (`transition::fade_curve`).

use serde::{Deserialize, Serialize};

use super::{audio_in, block_length, no_extent};
use crate::clipfx::check_output_finite;
use crate::error::PixlError;
use crate::graph::{
    Arity, AudioValue, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, RenderSpan, Value,
    ValueType,
};
use crate::par;
use crate::time::{Rational, Time, scaled};
use std::sync::Arc;

/// A sound times a gain that may change over it: a level, a fade, an automation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioGain {
    /// The gap between asked gain times in seconds (above 0; 10 ms is a
    /// smooth fade).
    pub step: Time,
}

const AUDIO: usize = 0;
const GAIN: usize = 1;

impl AudioGain {
    /// How many steps the block spans (the gain is asked at that many + 1
    /// times). Refused by `span` for an `Instant` render, by `step` past a
    /// million.
    fn points(&self, span: RenderSpan) -> Result<i64, PixlError> {
        let n = (block_length(span)?.to_f64() / self.step.to_f64()).ceil() as i64;
        if n > 1_000_000 {
            return Err(PixlError::invalid(
                "step",
                "makes over a million gain points",
            ));
        }
        Ok(n)
    }
}

impl Op for AudioGain {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("audio", ValueType::Audio, Arity::Required),
            PortSpec::new("gain", ValueType::Scalar, Arity::Required),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Audio
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.step.validate("step")?;
        if self.step.to_rational().num <= 0 {
            return Err(PixlError::invalid("step", "must be above 0"));
        }
        Ok(())
    }

    /// An `Instant` render asks no gain times; `eval` then refuses it by
    /// `span` (the one place that names the error).
    fn times(&self, at: Time, port: usize, span: RenderSpan) -> Option<Vec<Time>> {
        if port == GAIN {
            Some(match self.points(span) {
                Ok(n) => (0..=n)
                    .map(|k| at + scaled(self.step, Rational { num: k, den: 1 }))
                    .collect(),
                Err(_) => Vec::new(),
            })
        } else {
            None
        }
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
        self.points(cx.plan.span)?;
        let a = audio_in(inputs, AUDIO, "audio")?;
        let gains: Vec<f64> = inputs.scalars(GAIN).collect();
        if let Some(g) = gains.iter().find(|g| !(**g as f32).is_finite()) {
            return Err(PixlError::invalid(
                "gain",
                format!("must be finite as an f32, got {g}"),
            ));
        }
        let (step, rate, ch) = (self.step.to_f64(), f64::from(a.rate), a.channels as usize);
        let unit = ch.max(1);
        let cancel = cx.cancel;
        let stage = cx.field.clone();
        let mut samples = a.samples.clone();
        // Each frame's gain depends only on its own index, so frames run
        // in parallel whole-frame runs; the per-frame arithmetic is the
        // serial loop's, bit for bit.
        let parts = par::map_runs(&mut samples, unit, cx.threads.workers(), |first, run| {
            cancel.check(&stage)?;
            for (i, frame) in run.chunks_exact_mut(unit).enumerate() {
                let f = first + i;
                let x = f as f64 / rate / step;
                let gi = (x.floor() as usize).min(gains.len().saturating_sub(1));
                let g = match (gains.get(gi), gains.get(gi + 1)) {
                    (Some(a), Some(b)) => a + (b - a) * (x - gi as f64).clamp(0.0, 1.0),
                    (Some(a), None) => *a,
                    _ => 1.0,
                } as f32;
                for s in frame {
                    *s *= g;
                }
            }
            Ok::<(), PixlError>(())
        });
        for part in parts {
            part?;
        }
        check_output_finite(&samples, &stage)?;
        cx.cancel.check(&cx.field)?;
        Ok(Value::Audio(Arc::new(AudioValue {
            samples,
            rate: a.rate,
            channels: a.channels,
            start: a.start,
        })))
    }
}
