//! `AudioSource`: a block of the caller's PCM (`Resources::audio_sources`
//! by `key`) for the render's interval `[at, at + duration)` (the render's
//! `RenderSpan`; an `Instant` render is refused by field `span`), optionally placed as a timeline
//! clip. The buffer's own first frame is at its `start`; outside the buffer
//! (and outside the clip window) the block is silent. Between
//! frames the buffer is read by a windowed sinc. Under `ClipPitch::Kept` the
//! clip is time-stretched instead (`pixl_audio::stretch`): each piece lines
//! up with the one before it, so a block is made from the clip's start and
//! cut, and a late block of a long clip costs more than an early one.

use serde::{Deserialize, Serialize};

use super::{block_frames, block_length, no_extent};
use crate::error::PixlError;
use crate::graph::{
    AudioValue, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Resources, Value, ValueType,
};
use crate::time::{Rational, Speed, Time};
use pixl_audio::resample::read_at;
use pixl_audio::stretch::stretch_to;
use pixl_audio::unit::ClipPitch;
use std::sync::Arc;

/// Where a clip sits on the timeline and what part of its source it plays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioWindow {
    /// The timeline time the clip starts.
    pub start: Time,
    /// How long the clip plays on the timeline (above 0).
    pub duration: Time,
    /// The source time played at `start`.
    pub source_offset: Time,
    /// Source seconds per timeline second (above 0), keys timed from
    /// `start`.
    pub speed: Speed,
    /// Whether the pitch follows the speed or is kept.
    pub pitch: ClipPitch,
}

/// A sound the caller holds, by its key, played in place or as a clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioSource {
    /// The buffer's key in `Resources::audio_sources`.
    pub key: String,
    /// `None` plays the buffer in place (source time = timeline time).
    pub window: Option<AudioWindow>,
}

impl AudioSource {
    fn buffer<'a>(&self, res: &'a Resources) -> Result<&'a Arc<AudioValue>, PixlError> {
        res.audio_sources.get(&self.key).ok_or_else(|| {
            PixlError::invalid(
                "key",
                format!("no audio source {:?} in the request's resources", self.key),
            )
        })
    }
}

impl Op for AudioSource {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Audio
    }

    fn validate(&self) -> Result<(), PixlError> {
        if let Some(w) = &self.window {
            w.start.validate("window.start")?;
            w.duration.validate("window.duration")?;
            w.source_offset.validate("window.source_offset")?;
            w.speed.validate_forward("window.speed")?;
            if w.duration.to_rational().num <= 0 {
                return Err(PixlError::invalid("window.duration", "must be above 0"));
            }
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

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        cx.cancel.check(&cx.field)?;
        let buf = self.buffer(cx.plan.resources)?;
        if buf.channels == 0 || buf.rate == 0 {
            return Err(PixlError::invalid(
                "key",
                "the buffer has no channels or no rate",
            ));
        }
        if !buf.samples.len().is_multiple_of(usize::from(buf.channels)) {
            return Err(PixlError::invalid(
                "key",
                "the buffer ends inside a frame: its samples are not a whole number of frames",
            ));
        }
        buf.start.validate("key")?;
        let at = cx.plan.at;
        let (rate, ch) = (f64::from(buf.rate), usize::from(buf.channels));
        let frames = block_frames(
            (block_length(cx.plan.span)?.to_f64() * rate).round(),
            ch,
            "span.duration",
        )?;
        // Frames of the buffer's rate between two instants: whole where they
        // are, so a frame that lies on a sample is that sample.
        let between = |from: Time, to: Time| {
            ((to - from).to_rational() * Rational::raw(i64::from(buf.rate), 1)).to_f64()
        };
        let out = match &self.window {
            None => {
                let first = between(buf.start, at);
                read_at(&buf.samples, ch, frames, |i| Some((first + i as f64, 1.0)))
            }
            Some(w) => {
                let (first, end) = (between(w.start, at), between(Time::ZERO, w.duration));
                let from = between(buf.start, w.source_offset);
                let speed = w.speed.for_sound();
                match w.pitch {
                    ClipPitch::Follows => read_at(&buf.samples, ch, frames, |i| {
                        let i = first + i as f64;
                        (0.0..end)
                            .contains(&i)
                            .then(|| (from + speed.frames(i, rate), speed.at(i / rate)))
                    }),
                    ClipPitch::Kept => {
                        let first = first.round() as i64;
                        let last = first.saturating_add(frames as i64).min(end.ceil() as i64);
                        // The clip is stretched from its start to the block's end.
                        let long = block_frames(last.max(0) as f64, ch, "window.duration")?;
                        let made = stretch_to(
                            &buf.samples,
                            ch,
                            buf.rate,
                            long,
                            |o| from + speed.frames(o, rate),
                            &|| cx.cancel.requested(),
                        )
                        .ok_or_else(|| PixlError::Cancelled {
                            stage: cx.field.clone(),
                        })?;
                        let mut out = vec![0f32; frames * ch];
                        for (i, frame) in out.chunks_exact_mut(ch).enumerate() {
                            let kept = usize::try_from(first + i as i64)
                                .ok()
                                .and_then(|k| made.chunks_exact(ch).nth(k));
                            if let Some(kept) = kept {
                                frame.copy_from_slice(kept);
                            }
                        }
                        out
                    }
                }
            }
        };
        cx.cancel.check(&cx.field)?;
        Ok(Value::Audio(Arc::new(AudioValue {
            samples: out,
            rate: buf.rate,
            channels: buf.channels,
            start: at,
        })))
    }
}
