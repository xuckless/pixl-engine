//! Audio nodes. A render of `RenderSpan::Interval { duration }` at `at`
//! makes the audio block of `[at, at + duration)`; the nodes that make or
//! shape a block over time (`AudioSource`, `AudioGain`) read the span and
//! refuse `Instant` by field `span`, and every other audio node keeps its
//! input's length. The maths is `crate::clipfx`'s, called on [`AudioBuffer`]s.

pub mod audio_duck;
pub mod audio_eq;
pub mod audio_gain;
pub mod audio_level;
pub mod audio_mix;
pub mod audio_peaks;
pub mod audio_resample;
pub mod audio_source;
pub mod audio_unit;

use std::sync::Arc;

use crate::clipfx::AudioBuffer;
use crate::error::PixlError;
use crate::graph::{AudioValue, Inputs, PlanCx, Rect, RenderSpan, Value};
use crate::time::Time;

/// The most samples (frames × channels) a block sized by a stated rate,
/// channel count or duration may hold: 4 GiB of `f32`, about three hours of
/// stereo at 48 kHz. Past it the allocation would end the process.
pub const MAX_BLOCK_SAMPLES: usize = 1 << 30;

/// `frames` as a count, when that many of `channels` are within
/// [`MAX_BLOCK_SAMPLES`]; refused by `field` otherwise. `frames` is a float so
/// that no product wraps before it is checked.
pub(crate) fn block_frames(frames: f64, channels: usize, field: &str) -> Result<usize, PixlError> {
    let samples = frames * channels as f64;
    if samples <= MAX_BLOCK_SAMPLES as f64 {
        Ok(frames as usize)
    } else {
        Err(PixlError::invalid(
            field,
            format!("makes a block of {samples} samples, over {MAX_BLOCK_SAMPLES}"),
        ))
    }
}

/// An audio value as the buffer `clipfx` works on.
pub(crate) fn to_buffer(a: &AudioValue) -> AudioBuffer {
    AudioBuffer {
        samples: a.samples.clone(),
        channels: a.channels,
        sample_rate: a.rate,
    }
}

/// A buffer as an audio value whose first frame is at `start`.
pub(crate) fn from_buffer(b: AudioBuffer, start: Time) -> Value {
    Value::Audio(Arc::new(AudioValue {
        samples: b.samples,
        rate: b.sample_rate,
        channels: b.channels,
        start,
    }))
}

/// `a` at `rate` frames a second, through a windowed sinc
/// (`pixl_audio::resample`). A block knows nothing past its ends: its first
/// and last frames are held there, so two blocks resampled apart meet only
/// nearly. For an exact seam read the source at the rate wanted, or render
/// the whole at once. A block past [`MAX_BLOCK_SAMPLES`] is refused by `rate`.
pub(crate) fn at_rate(a: &AudioValue, rate: u32) -> Result<AudioBuffer, PixlError> {
    let mut out = to_buffer(a);
    let ch = usize::from(a.channels);
    if a.rate == rate || ch == 0 || a.samples.len() < ch {
        out.sample_rate = rate;
        return Ok(out);
    }
    let step = f64::from(a.rate) / f64::from(rate);
    let held = pixl_audio::resample::reach(step);
    let frames = ((a.samples.len() / ch) as f64 / step).round().max(1.0);
    // The padding below is allocated too.
    block_frames(frames + 2.0 * held as f64, ch, "rate")?;
    let frames = frames as usize;
    let (first, last) = (&a.samples[..ch], &a.samples[a.samples.len() - ch..]);
    let padded = [first.repeat(held), a.samples.clone(), last.repeat(held)].concat();
    out.samples = pixl_audio::resample::read_at(&padded, ch, frames, |i| {
        Some((held as f64 + i as f64 * step, step))
    });
    out.sample_rate = rate;
    Ok(out)
}

/// The audio on `port`, or a refusal naming the port.
pub(crate) fn audio_in<'a>(
    inputs: &Inputs<'a>,
    port: usize,
    name: &str,
) -> Result<&'a Arc<AudioValue>, PixlError> {
    match inputs.one(port) {
        Some(Value::Audio(a)) => Ok(a),
        _ => Err(PixlError::invalid("inputs", format!("{name} has no audio"))),
    }
}

/// The length of the block a render makes; an `Instant` render has none, which
/// is refused by field `span`.
pub(crate) fn block_length(span: RenderSpan) -> Result<Time, PixlError> {
    match span {
        RenderSpan::Interval { duration } => Ok(duration),
        RenderSpan::Instant => Err(PixlError::invalid(
            "span",
            "an audio node makes a block of samples: state RenderSpan::Interval { duration }",
        )),
    }
}

/// No raster extent (every audio node).
pub(crate) fn no_extent(_cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
    Ok(None)
}
