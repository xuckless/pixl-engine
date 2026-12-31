//! PIXL's audio. A [`Patch`] (units with ids, edges and automation) is
//! compiled once, off the audio thread, into a [`Program`]; a [`Runtime`]
//! plays it block by block with no allocation and no lock, keeping every
//! unit's state between blocks. Beside it: FLAC in and out ([`flac`]),
//! windowed-sinc resampling ([`resample`]) and time-stretching
//! ([`stretch`]).
//!
//! It opens no device and no MIDI port, starts no thread and loads no
//! plug-in format: those are the host's. Samples are `f32` with 1.0 at full
//! scale; nothing here clips unless a unit that says so is in the patch.

pub mod dsp;
pub mod flac;
mod instrument;
mod kernel;
pub mod notes;
pub mod program;
pub mod resample;
pub mod speed;
pub mod stretch;
pub mod tempo;
pub mod unit;

pub use kernel::{AudioPlugin, PluginBlock, SLICE};
pub use notes::{Event, EventKind, Note, NoteInput, Pattern, PatternKind, Placement, StepRow};
pub use program::{
    Automation, Config, Edge, Lane, LanePoint, Patch, PatchNode, Processed, Program, Runtime,
    SwapRefusal, SwapRefused,
};
pub use speed::{Speed, SpeedPoint};
pub use tempo::{LoopRange, TempoChange, TempoMap};
pub use unit::Unit;

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// Why something was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioError {
    /// A stated value: `field` is the one to change.
    Invalid { field: String, detail: String },
    /// Bytes that are not the format they were said to be.
    Format {
        format: &'static str,
        detail: String,
    },
    /// The caller's `stop` said to.
    Stopped,
}

impl AudioError {
    pub(crate) fn invalid(field: impl fmt::Display, detail: impl fmt::Display) -> AudioError {
        AudioError::Invalid {
            field: field.to_string(),
            detail: detail.to_string(),
        }
    }
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AudioError::Invalid { field, detail } => write!(f, "invalid field `{field}`: {detail}"),
            AudioError::Format { format, detail } => {
                write!(f, "not readable as {format}: {detail}")
            }
            AudioError::Stopped => write!(f, "stopped by the caller"),
        }
    }
}

impl std::error::Error for AudioError {}

/// Decoded audio: `samples` interleaved by `channels`, `rate` frames a
/// second.
#[derive(Debug, Clone, PartialEq)]
pub struct Pcm {
    pub rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl Pcm {
    /// Whole frames held.
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }

    /// Refuse a buffer with no rate, no channels, a partial frame or a sample
    /// that is not a number, under `field`.
    pub fn validate(&self, field: &str) -> Result<(), AudioError> {
        if self.rate == 0 {
            return Err(AudioError::invalid(
                format!("{field}.rate"),
                "must be at least 1",
            ));
        }
        if self.channels == 0 {
            return Err(AudioError::invalid(
                format!("{field}.channels"),
                "must be at least 1",
            ));
        }
        if !self
            .samples
            .len()
            .is_multiple_of(usize::from(self.channels))
        {
            return Err(AudioError::invalid(
                format!("{field}.samples"),
                "holds a partial frame",
            ));
        }
        match self.samples.iter().position(|s| !s.is_finite()) {
            Some(i) => Err(AudioError::invalid(
                format!("{field}.samples[{i}]"),
                "is not a number",
            )),
            None => Ok(()),
        }
    }
}

/// The audio a patch's clips and samplers name, by key.
pub type Samples = HashMap<String, Arc<Pcm>>;

/// Refuse `v` outside `range` (a NaN is outside every range), by `field`.
pub(crate) fn within(
    field: impl fmt::Display,
    v: f64,
    range: std::ops::RangeInclusive<f64>,
) -> Result<(), AudioError> {
    // At `f32`: most fields are, and 0.1 as one is past the `f64` 0.1.
    let (low, high) = (*range.start() as f32, *range.end() as f32);
    if (low..=high).contains(&(v as f32)) {
        return Ok(());
    }
    Err(AudioError::invalid(
        field,
        format!(
            "must be within {}..={}, got {v}",
            range.start(),
            range.end()
        ),
    ))
}
