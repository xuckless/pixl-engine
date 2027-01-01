//! `AudioEq`: RBJ biquad sections run in order, per channel, from zero
//! state at the block's start (`clipfx::biquad`). The state-carrying
//! `clipfx::biquad_with_state` exists for chunked rendering and for
//! cross-render persistence (S12); this node keeps the zero-state
//! wrapper until that state has a graph home.

use serde::{Deserialize, Serialize};

use super::{audio_in, from_buffer, no_extent, to_buffer};
use crate::clipfx::{self, BiquadKind, BiquadParams};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// One section: corner or centre `fc_hz` in `(0, rate / 2)`, `q` and the
/// shelf slope `s` above 0 (RBJ's `S`: 1 is the steepest with no overshoot;
/// one too steep for `gain_db` is refused), `gain_db` finite.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum EqBand {
    LowPass {
        /// Corner frequency in Hz.
        fc_hz: f32,
        /// Resonance, above 0.
        q: f32,
    },
    HighPass {
        /// Corner frequency in Hz.
        fc_hz: f32,
        /// Resonance, above 0.
        q: f32,
    },
    Peaking {
        /// Centre frequency in Hz.
        fc_hz: f32,
        /// Boost (or cut, when negative) at the centre, in dB.
        gain_db: f32,
        /// Sharpness, above 0: higher is narrower.
        q: f32,
    },
    LowShelf {
        /// Corner frequency in Hz.
        fc_hz: f32,
        /// Boost (or cut, when negative) of the shelf, in dB.
        gain_db: f32,
        /// RBJ's shelf slope, above 0.
        s: f32,
    },
    HighShelf {
        /// Corner frequency in Hz.
        fc_hz: f32,
        /// Boost (or cut, when negative) of the shelf, in dB.
        gain_db: f32,
        /// RBJ's shelf slope, above 0.
        s: f32,
    },
}

impl EqBand {
    fn kind(self) -> BiquadKind {
        match self {
            EqBand::LowPass { fc_hz, q } => BiquadKind::LowPass { fc_hz, q },
            EqBand::HighPass { fc_hz, q } => BiquadKind::HighPass { fc_hz, q },
            EqBand::Peaking { fc_hz, gain_db, q } => BiquadKind::Peaking { fc_hz, gain_db, q },
            EqBand::LowShelf { fc_hz, gain_db, s } => BiquadKind::LowShelf { fc_hz, gain_db, s },
            EqBand::HighShelf { fc_hz, gain_db, s } => BiquadKind::HighShelf { fc_hz, gain_db, s },
        }
    }
}

/// Equaliser bands on a sound, in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioEq {
    /// The sections, applied first to last; none is a wire.
    pub bands: Vec<EqBand>,
}

impl Op for AudioEq {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("audio", ValueType::Audio, Arity::Required)]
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

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        self.bands.is_empty().then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        cx.cancel.check(&cx.field)?;
        let a = audio_in(inputs, 0, "audio")?;
        let mut buf = to_buffer(a);
        for (i, band) in self.bands.iter().enumerate() {
            cx.cancel.check(&cx.field)?;
            clipfx::biquad(&mut buf, BiquadParams { kind: band.kind() }).map_err(|e| match e {
                PixlError::InvalidRequest { detail, .. } => {
                    PixlError::invalid(&format!("bands[{i}]"), detail)
                }
                other => other,
            })?;
        }
        cx.cancel.check(&cx.field)?;
        Ok(from_buffer(buf, a.start))
    }
}
