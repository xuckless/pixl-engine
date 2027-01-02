//! Reading audio between its samples: a windowed sinc (Kaiser, β 10, 32 zero
//! crossings a side), its cutoff lowered where the reading is faster than the
//! source, so nothing folds back.

use std::f64::consts::PI;
use std::sync::LazyLock;

use crate::{AudioError, Pcm};

/// Zero crossings the kernel runs to on each side.
const CROSSINGS: usize = 32;
/// Its samples between two crossings; the table is read by a line.
const STEPS: usize = 512;
const BETA: f64 = 10.0;

/// The modified Bessel function of order 0, by its series.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-17 * sum {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

/// The kernel's right half, made once.
static KERNEL: LazyLock<Vec<f64>> = LazyLock::new(|| {
    let n = CROSSINGS * STEPS;
    let peak = bessel_i0(BETA);
    (0..=n + 1)
        .map(|i| {
            let t = i as f64 / STEPS as f64;
            let u = t / CROSSINGS as f64;
            if i == 0 {
                1.0
            } else if u >= 1.0 {
                0.0
            } else {
                (PI * t).sin() / (PI * t) * bessel_i0(BETA * (1.0 - u * u).sqrt()) / peak
            }
        })
        .collect()
});

/// The source frames read on each side of a place, reading `speed` source
/// frames a frame.
pub fn reach(speed: f64) -> usize {
    (CROSSINGS as f64 * speed.abs().max(1.0)).ceil() as usize + 1
}

/// `frames` frames read from `samples` (interleaved by `channels`, as the
/// result is): output frame `i` is read at source frame `at(i).0`, where the
/// reading moves by `at(i).1` source frames a frame; `None` is silence, as
/// both ends of the source are.
pub fn read_at(
    samples: &[f32],
    channels: usize,
    frames: usize,
    at: impl Fn(usize) -> Option<(f64, f64)>,
) -> Vec<f32> {
    let channels = channels.max(1);
    let held = (samples.len() / channels) as i64;
    let kernel: &[f64] = &KERNEL;
    let mut out = vec![0.0f32; frames * channels];
    let mut sums = vec![0.0f64; channels];
    for (i, frame) in out.chunks_exact_mut(channels).enumerate() {
        let Some((at, speed)) = at(i) else { continue };
        let speed = speed.abs();
        // On a sample, at the source's own speed: that sample.
        if speed == 1.0 && at.fract() == 0.0 {
            if at >= 0.0 && (at as i64) < held {
                let k = at as usize * channels;
                frame.copy_from_slice(&samples[k..k + channels]);
            }
            continue;
        }
        let cutoff = if speed > 1.0 { 1.0 / speed } else { 1.0 };
        let reach = CROSSINGS as f64 / cutoff;
        let (first, last) = ((at - reach).ceil() as i64, (at + reach).floor() as i64);
        sums.fill(0.0);
        let mut whole = 0.0;
        for k in first..=last {
            let t = (at - k as f64).abs() * cutoff * STEPS as f64;
            let j = t as usize;
            if j > CROSSINGS * STEPS {
                continue;
            }
            let w = kernel[j] + (kernel[j + 1] - kernel[j]) * (t - j as f64);
            whole += w;
            if (0..held).contains(&k) {
                let k = k as usize * channels;
                for (sum, x) in sums.iter_mut().zip(&samples[k..k + channels]) {
                    *sum += w * f64::from(*x);
                }
            }
        }
        for (y, sum) in frame.iter_mut().zip(&sums) {
            *y = (sum / whole) as f32;
        }
    }
    out
}

/// `frames` frames of `samples` read `ratio` source frames apart.
pub fn resample(samples: &[f32], channels: usize, ratio: f64, frames: usize) -> Vec<f32> {
    read_at(samples, channels, frames, |i| {
        Some((i as f64 * ratio, ratio))
    })
}

/// `pcm` at `rate` frames a second, the same length to the nearest frame.
/// Refused by `rate` when it is 0, and by `audio` when `pcm` is not sound.
pub fn to_rate(pcm: &Pcm, rate: u32) -> Result<Pcm, AudioError> {
    pcm.validate("audio")?;
    if rate == 0 {
        return Err(AudioError::invalid("rate", "must be at least 1"));
    }
    let frames =
        (pcm.frames() as u128 * u128::from(rate) + u128::from(pcm.rate) / 2) / u128::from(pcm.rate);
    Ok(Pcm {
        rate,
        channels: pcm.channels,
        samples: resample(
            &pcm.samples,
            usize::from(pcm.channels),
            f64::from(pcm.rate) / f64::from(rate),
            frames as usize,
        ),
    })
}
