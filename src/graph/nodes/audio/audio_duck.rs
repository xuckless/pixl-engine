//! `AudioDuck`: the `mix` block lowered where the `sidechain` block is
//! loud (`clipfx::duck_with_state`: 10 ms RMS window, static target by threshold and
//! ratio, one-pole attack and release).

use serde::{Deserialize, Serialize};

use super::{audio_in, from_buffer, no_extent, to_buffer};
use crate::clipfx::{self, DuckState};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// One sound lowered where another is loud: music under a voice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioDuck {
    /// The sidechain level (dB) above which the mix is lowered.
    pub threshold_db: f32,
    /// At least 1: dB of sidechain over the threshold per dB of reduction.
    pub ratio: f32,
    /// Seconds (at least 0) for the gain to fall.
    pub attack: f64,
    /// Seconds (at least 0) for the gain to rise back.
    pub release: f64,
}

impl Op for AudioDuck {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("mix", ValueType::Audio, Arity::Required),
            PortSpec::new("sidechain", ValueType::Audio, Arity::Required),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Audio
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        no_extent(cx)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        cx.cancel.check(&cx.field)?;
        let (mix, side) = (
            audio_in(inputs, 0, "mix")?,
            audio_in(inputs, 1, "sidechain")?,
        );
        let out = clipfx::duck_with_state(
            &to_buffer(mix),
            &to_buffer(side),
            self.threshold_db,
            self.ratio,
            self.attack,
            self.release,
            &mut DuckState::default(),
            cx.threads.workers(),
            cx.cancel,
        )?;
        cx.cancel.check(&cx.field)?;
        Ok(from_buffer(out, mix.start))
    }
}
