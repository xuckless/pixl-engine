//! Notes: what an instrument plays, from the arrangement and from the host.

use serde::{Deserialize, Serialize};

use crate::tempo::TempoMap;
use crate::{AudioError, within};

/// One note of a piano roll, in beats from its pattern's start.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Note {
    pub beat: f64,
    /// Beats, above 0.
    pub length: f64,
    /// A MIDI key, `0..=127`; 69 is A at 440 Hz.
    pub key: u8,
    /// Above 0, at most 1.
    pub velocity: f32,
}

/// One row of a step sequencer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StepRow {
    pub key: u8,
    /// One velocity a step, `0..=1`; 0 is a step that does not sound.
    pub velocities: Vec<f32>,
}

/// How a pattern states its notes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum PatternKind {
    Roll {
        notes: Vec<Note>,
    },
    /// Step `k` starts at `k × step` beats and sounds for `gate` of a step
    /// (above 0, at most 1).
    Steps {
        step: f64,
        gate: f64,
        rows: Vec<StepRow>,
    },
}

/// Notes over `length` beats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Pattern {
    /// Beats, above 0: what one repeat takes.
    pub length: f64,
    pub kind: PatternKind,
}

/// A pattern in the arrangement: from beat `at`, repeated until `length`
/// beats have passed. A note still sounding at the end is cut there.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Placement {
    /// An index into [`NoteInput::patterns`].
    pub pattern: usize,
    pub at: f64,
    pub length: f64,
}

/// Where an instrument's notes come from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NoteInput {
    /// The channel of the host's [`Event`]s it plays; `None` plays only the
    /// arrangement.
    pub channel: Option<u8>,
    pub patterns: Vec<Pattern>,
    pub placements: Vec<Placement>,
}

/// Something the host's player or controller did.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Event {
    /// Frames into the block it is given with.
    pub at: u32,
    pub channel: u8,
    pub kind: EventKind,
}

impl Event {
    /// Whether a unit can play its values: a `NoteOn` velocity above 0 and at
    /// most 1, a finite bend. [`Runtime::process`](crate::Runtime::process)
    /// does not look; whoever takes a live event from outside refuses it.
    pub fn playable(&self) -> bool {
        match self.kind {
            EventKind::NoteOn { velocity, .. } => velocity > 0.0 && velocity <= 1.0,
            EventKind::Bend { semitones } => semitones.is_finite(),
            EventKind::NoteOff { .. } | EventKind::AllOff => true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum EventKind {
    /// `velocity` above 0, at most 1.
    NoteOn {
        key: u8,
        velocity: f32,
    },
    NoteOff {
        key: u8,
    },
    /// Semitones every note of the channel is moved by.
    Bend {
        semitones: f32,
    },
    /// Every note of the channel released.
    AllOff,
}

/// A note of the arrangement, in timeline frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Scheduled {
    pub(crate) on: i64,
    pub(crate) off: i64,
    pub(crate) key: u8,
    pub(crate) velocity: f32,
}

/// The most notes one instrument's arrangement may unroll to.
pub const MAX_SCHEDULED: usize = 1_000_000;

impl PatternKind {
    fn notes(&self) -> Vec<Note> {
        match self {
            PatternKind::Roll { notes } => notes.clone(),
            PatternKind::Steps { step, gate, rows } => rows
                .iter()
                .flat_map(|row| {
                    row.velocities
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| **v > 0.0)
                        .map(move |(k, v)| Note {
                            beat: k as f64 * step,
                            length: step * gate,
                            key: row.key,
                            velocity: *v,
                        })
                })
                .collect(),
        }
    }
}

impl NoteInput {
    pub(crate) fn validate(&self, field: &str) -> Result<(), AudioError> {
        const BEATS: f64 = 1e9;
        for (i, p) in self.patterns.iter().enumerate() {
            let at = format!("{field}.patterns[{i}]");
            within(format!("{at}.length"), p.length, 1e-3..=BEATS)?;
            match &p.kind {
                PatternKind::Roll { notes } => {
                    for (k, n) in notes.iter().enumerate() {
                        let at = format!("{at}.kind.Roll.notes[{k}]");
                        within(format!("{at}.beat"), n.beat, 0.0..=BEATS)?;
                        within(format!("{at}.length"), n.length, 1e-6..=BEATS)?;
                        within(format!("{at}.key"), f64::from(n.key), 0.0..=127.0)?;
                        within(format!("{at}.velocity"), f64::from(n.velocity), 1e-6..=1.0)?;
                    }
                }
                PatternKind::Steps { step, gate, rows } => {
                    let at = format!("{at}.kind.Steps");
                    within(format!("{at}.step"), *step, 1e-3..=BEATS)?;
                    within(format!("{at}.gate"), *gate, 1e-3..=1.0)?;
                    for (r, row) in rows.iter().enumerate() {
                        let at = format!("{at}.rows[{r}]");
                        within(format!("{at}.key"), f64::from(row.key), 0.0..=127.0)?;
                        for (k, v) in row.velocities.iter().enumerate() {
                            within(format!("{at}.velocities[{k}]"), f64::from(*v), 0.0..=1.0)?;
                        }
                    }
                }
            }
        }
        for (i, p) in self.placements.iter().enumerate() {
            let at = format!("{field}.placements[{i}]");
            if p.pattern >= self.patterns.len() {
                return Err(AudioError::invalid(
                    format!("{at}.pattern"),
                    format!("there are {} patterns", self.patterns.len()),
                ));
            }
            within(format!("{at}.at"), p.at, 0.0..=BEATS)?;
            within(format!("{at}.length"), p.length, 1e-3..=BEATS)?;
        }
        Ok(())
    }

    /// The arrangement in frames, by its start. Refused by
    /// `field.placements` past [`MAX_SCHEDULED`] notes.
    pub(crate) fn schedule(
        &self,
        tempo: &TempoMap,
        rate: u32,
        field: &str,
    ) -> Result<Vec<Scheduled>, AudioError> {
        let mut out = Vec::new();
        for place in &self.placements {
            let pattern = &self.patterns[place.pattern];
            // Only what sounds: the loop below runs `repeats` times for no
            // notes, past any bound on what it makes.
            let mut notes = pattern.kind.notes();
            notes.retain(|n| n.beat < pattern.length);
            if notes.is_empty() {
                continue;
            }
            let repeats = (place.length / pattern.length).ceil();
            if out.len() as f64 + repeats * notes.len() as f64 > MAX_SCHEDULED as f64 {
                return Err(AudioError::invalid(
                    format!("{field}.placements"),
                    format!("the arrangement holds over {MAX_SCHEDULED} notes"),
                ));
            }
            let end = place.at + place.length;
            for r in 0..repeats as usize {
                let start = place.at + r as f64 * pattern.length;
                for n in &notes {
                    let on = start + n.beat;
                    if on >= end {
                        continue;
                    }
                    let on_frame = tempo.frame_at(on, rate);
                    out.push(Scheduled {
                        on: on_frame,
                        off: tempo
                            .frame_at((on + n.length).min(end), rate)
                            .max(on_frame + 1),
                        key: n.key,
                        velocity: n.velocity,
                    });
                }
            }
        }
        out.sort_by_key(|n| (n.on, n.key));
        Ok(out)
    }
}
