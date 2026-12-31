//! Musical time: beats, seconds and sample frames.

use serde::{Deserialize, Serialize};

use crate::{AudioError, within};

/// From `beat` on, `bpm` beats a minute.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TempoChange {
    pub beat: f64,
    /// `1..=1000`.
    pub bpm: f64,
}

/// The tempo along a timeline: constant between changes. The first change is
/// at beat 0 and the beats rise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TempoMap {
    pub changes: Vec<TempoChange>,
}

impl TempoMap {
    pub fn validate(&self, field: &str) -> Result<(), AudioError> {
        if self.changes.first().map(|c| c.beat) != Some(0.0) {
            return Err(AudioError::invalid(
                format!("{field}.changes[0].beat"),
                "the first change must be at beat 0",
            ));
        }
        for (i, c) in self.changes.iter().enumerate() {
            within(format!("{field}.changes[{i}].bpm"), c.bpm, 1.0..=1000.0)?;
        }
        match self
            .changes
            .array_windows()
            .position(|[a, b]| b.beat.is_nan() || b.beat <= a.beat)
        {
            Some(i) => Err(AudioError::invalid(
                format!("{field}.changes[{}].beat", i + 1),
                "must be past the change before",
            )),
            None => Ok(()),
        }
    }

    /// The seconds from beat 0 to `beat` (negative before it, at the first
    /// tempo).
    pub fn seconds_at(&self, beat: f64) -> f64 {
        let mut seconds = 0.0;
        for (i, c) in self.changes.iter().enumerate() {
            let end = self.changes.get(i + 1).map_or(f64::INFINITY, |n| n.beat);
            seconds += (beat.min(end) - c.beat) * 60.0 / c.bpm;
            if beat < end {
                break;
            }
        }
        seconds
    }

    /// The beat `seconds` after beat 0: the inverse of [`Self::seconds_at`].
    pub fn beat_at(&self, seconds: f64) -> f64 {
        let mut left = seconds;
        let mut beat = 0.0;
        for (i, c) in self.changes.iter().enumerate() {
            let length = self
                .changes
                .get(i + 1)
                .map_or(f64::INFINITY, |n| (n.beat - c.beat) * 60.0 / c.bpm);
            beat = c.beat + left.min(length) * c.bpm / 60.0;
            if left < length {
                break;
            }
            left -= length;
        }
        beat
    }

    /// The sample frame nearest `beat` at `rate` frames a second.
    pub fn frame_at(&self, beat: f64, rate: u32) -> i64 {
        (self.seconds_at(beat) * f64::from(rate)).round() as i64
    }
}

/// The timeline frames `start..end` played over and over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LoopRange {
    pub start: i64,
    pub end: i64,
}
