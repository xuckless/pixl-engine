//! Time without pitch and pitch without time: waveform-similarity
//! overlap-add (Verhelst and Hejda 1991, "Waveform similarity based
//! overlap-add (WSOLA) for time-scale modification of speech"). Good for
//! voices and single instruments within about half to twice the speed; dense
//! mixes and long stretches of transients smear or double.

use std::f64::consts::PI;

use crate::resample::resample;
use crate::{AudioError, Pcm, within};

/// Seconds between the pieces laid down; each is twice as long.
const HOP: f64 = 0.02;
/// Seconds a piece may move to line up with the one before.
const SEARCH: f64 = 0.01;

/// `frames` frames made of `samples` (interleaved by `channels`, `rate`
/// frames a second) at their own pitch: output frame `o` sounds as source
/// frame `at(o)` does, to within the search. `at` must not fall. Each piece
/// lines up with the one before, so a later part is only the same when it is
/// made from the start. `stop` is asked before each piece; `None` once it says
/// to.
pub fn stretch_to(
    samples: &[f32],
    channels: usize,
    rate: u32,
    frames: usize,
    at: impl Fn(f64) -> f64,
    stop: &dyn Fn() -> bool,
) -> Option<Vec<f32>> {
    let channels = channels.max(1);
    let held = (samples.len() / channels) as i64;
    let rate = f64::from(rate);
    let hop = ((HOP * rate).round() as usize).max(2);
    let search = (SEARCH * rate).round() as i64;
    // The channels' mean, with a hop of silence before and after it.
    let mut mono = vec![0.0f32; hop];
    mono.extend(
        samples
            .chunks_exact(channels)
            .map(|f| f.iter().sum::<f32>() / channels as f32),
    );
    mono.resize(mono.len() + hop, 0.0);
    // The hop of it that ends before source frame `end`.
    let before = |end: i64| {
        let from = end.clamp(0, held + hop as i64) as usize;
        &mono[from..from + hop]
    };
    // Two of these a hop apart add to 1.
    let window: Vec<f64> = (0..2 * hop)
        .map(|i| 0.5 - 0.5 * (PI * i as f64 / hop as f64).cos())
        .collect();
    let mut out = vec![0.0f64; frames * channels];
    // The source frame the last piece's middle came from.
    let mut last: Option<i64> = None;
    for m in 0..=frames.div_ceil(hop) {
        if stop() {
            return None;
        }
        let middle = m * hop;
        let ideal = at(middle as f64).round() as i64;
        let from = match last {
            None => ideal,
            Some(last) => {
                // What would follow the last piece, and where near the ideal
                // place the source is most like it.
                let next = last + hop as i64;
                let likeness = |shift: i64| {
                    let (mut dot, mut energy) = (0.0f64, 1e-9f64);
                    for (a, b) in before(next).iter().zip(before(ideal + shift)) {
                        let (a, b) = (f64::from(*a), f64::from(*b));
                        dot += a * b;
                        energy += b * b;
                    }
                    dot / energy.sqrt()
                };
                // The least shift wins a tie, so silence and a speed of 1
                // stay where they are.
                let mut best = (likeness(0), 0);
                for d in 1..=search {
                    for shift in [-d, d] {
                        let l = likeness(shift);
                        if l > best.0 {
                            best = (l, shift);
                        }
                    }
                }
                ideal + best.1
            }
        };
        for (i, w) in window.iter().enumerate() {
            let (o, s) = (
                (middle + i) as i64 - hop as i64,
                from + i as i64 - hop as i64,
            );
            if !(0..frames as i64).contains(&o) || !(0..held).contains(&s) {
                continue;
            }
            for c in 0..channels {
                out[o as usize * channels + c] += w * f64::from(samples[s as usize * channels + c]);
            }
        }
        last = Some(from);
    }
    Some(out.iter().map(|v| *v as f32).collect())
}

/// `pcm` lasting `factor` times as long (`0.01..=100`, refused by
/// `factor`), at the same pitch. At 1 it is returned as it is. `Stopped` once
/// `stop`, asked every 20 ms of sound, says to.
pub fn stretch(pcm: &Pcm, factor: f64, stop: &dyn Fn() -> bool) -> Result<Pcm, AudioError> {
    pcm.validate("audio")?;
    within("factor", factor, 0.01..=100.0)?;
    if factor == 1.0 {
        return Ok(pcm.clone());
    }
    let frames = (pcm.frames() as f64 * factor).round() as usize;
    Ok(Pcm {
        rate: pcm.rate,
        channels: pcm.channels,
        samples: stretch_to(
            &pcm.samples,
            usize::from(pcm.channels),
            pcm.rate,
            frames,
            |o| o / factor,
            stop,
        )
        .ok_or(AudioError::Stopped)?,
    })
}

/// `pcm` moved by `semitones` (`-48..=48`, refused by `semitones`), as
/// long as it was. At 0 it is returned as it is. `stop` as in [`stretch`].
pub fn pitch_shift(pcm: &Pcm, semitones: f64, stop: &dyn Fn() -> bool) -> Result<Pcm, AudioError> {
    within("semitones", semitones, -48.0..=48.0)?;
    let factor = (semitones / 12.0).exp2();
    let long = stretch(pcm, factor, stop)?;
    if factor == 1.0 {
        return Ok(long);
    }
    Ok(Pcm {
        rate: pcm.rate,
        channels: pcm.channels,
        samples: resample(
            &long.samples,
            usize::from(pcm.channels),
            factor,
            pcm.frames(),
        ),
    })
}
