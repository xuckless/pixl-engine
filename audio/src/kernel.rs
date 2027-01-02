//! What each unit does to a slice of samples, and the state it keeps between
//! slices. Everything here runs on the audio thread: no allocation, no lock,
//! no input or output.

use crate::dsp::{
    Band, Biquad, Coefficients, DelayLine, FilterKind, Svf, flushed, from_db, one_pole, to_db,
};
use crate::instrument::{SamplerState, SynthState};
use crate::notes::Event;
use crate::unit::{FadeShape, Shape};

/// The most frames a unit is run for at once. A program's slices end at the
/// multiples of it, so automation moves on a fixed grid.
pub const SLICE: usize = 32;

/// A parameter over a slice: a line from its first frame to one past its
/// last.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Ramp {
    pub(crate) from: f32,
    pub(crate) to: f32,
}

impl Ramp {
    #[inline]
    pub(crate) fn at(&self, i: usize, len: usize) -> f32 {
        self.from + (self.to - self.from) * (i as f32 / len as f32)
    }
}

/// What every unit knows of the slice it is run for.
pub(crate) struct Slice<'a> {
    pub(crate) rate: f32,
    pub(crate) channels: usize,
    /// `1..=SLICE`.
    pub(crate) len: usize,
    /// The timeline frame at the unit's output.
    pub(crate) at: i64,
    pub(crate) playing: bool,
    /// The timeline did not run on from the slice before.
    pub(crate) jumped: bool,
    /// The host block's, whole.
    pub(crate) events: &'a [Event],
    /// Where the slice starts in the host block.
    pub(crate) offset: usize,
    /// The host's input, interleaved.
    pub(crate) input: &'a [f32],
    pub(crate) input_channels: usize,
}

/// An edge's samples for the slice: channel `c` at `c × SLICE`.
pub(crate) struct Feed {
    pub(crate) port: usize,
    pub(crate) samples: Vec<f32>,
}

/// The host's own unit. It runs on the audio thread, so what it may not do
/// there (allocate, lock, wait) is its writer's to keep.
pub trait AudioPlugin: Send {
    /// Frames between a sample going in and coming out; read once, when the
    /// patch is compiled, and made up for on every parallel path.
    fn latency(&self) -> usize;

    /// The names of its parameters with their values and ranges
    /// `(name, value, low, high)`, read once. Automation moves
    /// `/Plugin/<name>`.
    fn parameters(&self) -> Vec<(String, f32, f32, f32)>;

    /// Make one block in place.
    fn process(&mut self, block: &mut PluginBlock);
}

/// What an [`AudioPlugin`] is run on.
pub struct PluginBlock<'a> {
    pub rate: u32,
    pub channels: usize,
    pub frames: usize,
    /// In: the sum of its inputs. Out: what it made. Channel `c` starts at
    /// `c × stride`.
    pub samples: &'a mut [f32],
    pub stride: usize,
    /// The timeline frame of the first sample.
    pub at: i64,
    pub playing: bool,
    /// The events of the host block; those of this one have their `at` in
    /// `offset .. offset + frames`.
    pub events: &'a [Event],
    pub offset: usize,
    /// Each parameter at the block's first frame, in the order it named them.
    pub parameters: &'a [f32],
}

/// A clip made ready: at the program's rate and speed.
pub(crate) struct Track {
    /// Timeline frame.
    pub(crate) start: i64,
    /// Channel after channel, `frames` each.
    pub(crate) samples: Vec<f32>,
    pub(crate) frames: usize,
    pub(crate) gain: f32,
    pub(crate) fade_in: f32,
    pub(crate) fade_out: f32,
    pub(crate) fade_shape: FadeShape,
}

/// The least of the last `n` values, in constant time a value (Lemire,
/// 2006).
pub(crate) struct SlidingLeast {
    /// Rising values with the count each came at, from `head`.
    ring: Vec<(u64, f32)>,
    head: usize,
    len: usize,
    count: u64,
}

impl SlidingLeast {
    pub(crate) fn new(n: usize) -> SlidingLeast {
        SlidingLeast {
            ring: vec![(0, 0.0); n.max(1)],
            head: 0,
            len: 0,
            count: 0,
        }
    }

    fn next(&mut self, v: f32) -> f32 {
        let n = self.ring.len();
        if self.len > 0 && self.ring[self.head].0 + n as u64 <= self.count {
            self.head = (self.head + 1) % n;
            self.len -= 1;
        }
        while self.len > 0 && self.ring[(self.head + self.len - 1) % n].1 >= v {
            self.len -= 1;
        }
        self.ring[(self.head + self.len) % n] = (self.count, v);
        self.len += 1;
        self.count += 1;
        self.ring[self.head].1
    }

    fn adopt(&mut self, old: &SlidingLeast) {
        if self.ring.len() == old.ring.len() {
            self.ring.copy_from_slice(&old.ring);
            (self.head, self.len, self.count) = (old.head, old.len, old.count);
        }
    }
}

/// The mean of the last `n` values.
pub(crate) struct RunningMean {
    ring: Vec<f32>,
    at: usize,
    sum: f64,
}

impl RunningMean {
    pub(crate) fn new(n: usize, filled: f32) -> RunningMean {
        let n = n.max(1);
        RunningMean {
            ring: vec![filled; n],
            at: 0,
            sum: f64::from(filled) * n as f64,
        }
    }

    fn next(&mut self, v: f32) -> f32 {
        self.sum += f64::from(v) - f64::from(self.ring[self.at]);
        self.ring[self.at] = v;
        self.at = (self.at + 1) % self.ring.len();
        (self.sum / self.ring.len() as f64) as f32
    }

    fn adopt(&mut self, old: &RunningMean) {
        if self.ring.len() == old.ring.len() {
            self.ring.copy_from_slice(&old.ring);
            (self.at, self.sum) = (old.at, old.sum);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum GateState {
    Open,
    /// Under the threshold; frames until it closes.
    Holding(f32),
    Closed,
}

/// The delay lines of a reverb.
pub(crate) const LINES: usize = 8;

/// A unit's kernel and what it remembers. Built by the compile (program.rs),
/// where its lengths are fixed.
pub(crate) enum State {
    Synth(Box<SynthState>),
    Sampler(Box<SamplerState>),
    Clips(Vec<Track>),
    Input {
        first: usize,
    },
    Mix,
    Gain,
    Pan,
    /// By band, then channel.
    Eq {
        bands: Vec<Band>,
        made: Vec<(Band, Coefficients)>,
        sections: Vec<Biquad>,
    },
    Filter {
        kind: FilterKind,
        channels: Vec<Svf>,
    },
    Compressor {
        /// `None` reads the peak.
        power: Option<RunningMean>,
        /// The reduction now, dB at most 0.
        gain_db: f32,
    },
    Limiter {
        least: SlidingLeast,
        mean: RunningMean,
        held: f32,
        lines: Vec<DelayLine>,
        lookahead: usize,
    },
    Gate {
        state: GateState,
        gain: f32,
    },
    Delay {
        lines: Vec<DelayLine>,
        damped: Vec<f32>,
        frames: usize,
    },
    Reverb {
        predelay: Vec<DelayLine>,
        predelay_frames: usize,
        lines: Vec<DelayLine>,
        frames: [usize; LINES],
        damped: [f32; LINES],
    },
    Chorus {
        voices: usize,
        lines: Vec<DelayLine>,
        phase: f32,
    },
    Distortion {
        shape: Shape,
        before: Vec<f64>,
    },
    /// The last block, channel after channel.
    Feedback {
        ring: Vec<f32>,
        at: usize,
    },
    Plugin {
        plugin: Box<dyn AudioPlugin>,
        parameters: Vec<f32>,
    },
}

fn adopt_all<T: Copy>(new: &mut [T], old: &[T]) {
    if new.len() == old.len() {
        new.copy_from_slice(old);
    }
}

fn adopt_lines(new: &mut [DelayLine], old: &[DelayLine]) {
    for (n, o) in new.iter_mut().zip(old) {
        n.adopt(o);
    }
}

/// Channel `c` of a slice's samples.
fn channel(samples: &[f32], c: usize, len: usize) -> &[f32] {
    &samples[c * SLICE..c * SLICE + len]
}

impl State {
    /// Take over what `old` remembers where both hold the same thing; the
    /// rest starts empty. Copies between buffers already made.
    pub(crate) fn adopt(&mut self, old: &State) {
        match (self, old) {
            (State::Synth(n), State::Synth(o)) => n.adopt(o),
            (State::Sampler(n), State::Sampler(o)) => n.adopt(o),
            (State::Eq { sections: n, .. }, State::Eq { sections: o, .. }) => adopt_all(n, o),
            (State::Filter { channels: n, .. }, State::Filter { channels: o, .. }) => {
                adopt_all(n, o)
            }
            (
                State::Compressor { power, gain_db },
                State::Compressor {
                    power: old_power,
                    gain_db: old_gain,
                },
            ) => {
                if let (Some(n), Some(o)) = (power, old_power) {
                    n.adopt(o);
                }
                *gain_db = *old_gain;
            }
            (
                State::Limiter {
                    least,
                    mean,
                    held,
                    lines,
                    ..
                },
                State::Limiter {
                    least: old_least,
                    mean: old_mean,
                    held: old_held,
                    lines: old_lines,
                    ..
                },
            ) => {
                least.adopt(old_least);
                mean.adopt(old_mean);
                *held = *old_held;
                adopt_lines(lines, old_lines);
            }
            (
                State::Gate { state, gain },
                State::Gate {
                    state: old_state,
                    gain: old_gain,
                },
            ) => (*state, *gain) = (*old_state, *old_gain),
            (
                State::Delay { lines, damped, .. },
                State::Delay {
                    lines: old_lines,
                    damped: old_damped,
                    ..
                },
            ) => {
                adopt_lines(lines, old_lines);
                adopt_all(damped, old_damped);
            }
            (
                State::Reverb {
                    predelay,
                    lines,
                    damped,
                    ..
                },
                State::Reverb {
                    predelay: old_predelay,
                    lines: old_lines,
                    damped: old_damped,
                    ..
                },
            ) => {
                adopt_lines(predelay, old_predelay);
                adopt_lines(lines, old_lines);
                *damped = *old_damped;
            }
            (
                State::Chorus { lines, phase, .. },
                State::Chorus {
                    lines: old_lines,
                    phase: old_phase,
                    ..
                },
            ) => {
                adopt_lines(lines, old_lines);
                *phase = *old_phase;
            }
            (State::Distortion { before: n, .. }, State::Distortion { before: o, .. }) => {
                adopt_all(n, o)
            }
            (
                State::Feedback { ring, at },
                State::Feedback {
                    ring: old_ring,
                    at: old_at,
                },
            ) if ring.len() == old_ring.len() => {
                ring.copy_from_slice(old_ring);
                *at = *old_at;
            }
            // Another unit now, or one that remembers nothing the host has
            // not given the new one.
            (_, _) => {}
        }
    }

    /// After the slice, a feedback takes in what the rest of the patch made
    /// of its output.
    pub(crate) fn store(&mut self, slice: &Slice, feeds: &[Feed]) {
        let (State::Feedback { ring, at }, Some(feed)) = (self, feeds.first()) else {
            return;
        };
        let frames = ring.len() / slice.channels;
        for c in 0..slice.channels {
            for (i, x) in channel(&feed.samples, c, slice.len).iter().enumerate() {
                ring[c * frames + (*at + i) % frames] = flushed(*x);
            }
        }
        *at = (*at + slice.len) % frames;
    }

    /// Make `out` (cleared) for the slice from the `feeds`. `knobs` are in
    /// the order of `Unit::knobs`.
    pub(crate) fn run(&mut self, slice: &Slice, knobs: &[Ramp], feeds: &[Feed], out: &mut [f32]) {
        let (len, rate) = (slice.len, slice.rate);
        let input = feeds.iter().find(|f| f.port == 0).map(|f| &f.samples[..]);
        match self {
            State::Synth(s) => s.run(slice, knobs, out),
            State::Sampler(s) => s.run(slice, knobs, out),
            State::Clips(tracks) => {
                if !slice.playing {
                    return;
                }
                for t in tracks {
                    for i in 0..len {
                        let k = slice.at + i as i64 - t.start;
                        if k < 0 || k >= t.frames as i64 {
                            continue;
                        }
                        let k = k as usize;
                        let up = ((k as f32 + 0.5) / t.fade_in.max(1.0)).min(1.0);
                        let down = (((t.frames - k) as f32 - 0.5) / t.fade_out.max(1.0)).min(1.0);
                        let level = t.gain
                            * if t.fade_in > 0.0 {
                                t.fade_shape.gain(up)
                            } else {
                                1.0
                            }
                            * if t.fade_out > 0.0 {
                                t.fade_shape.gain(down)
                            } else {
                                1.0
                            };
                        for c in 0..slice.channels {
                            out[c * SLICE + i] += level * t.samples[c * t.frames + k];
                        }
                    }
                }
            }
            State::Input { first } => {
                for c in 0..slice.channels {
                    let from = *first + c;
                    if from >= slice.input_channels {
                        continue;
                    }
                    for i in 0..len {
                        // Input shorter than the output is silence.
                        let k = (slice.offset + i) * slice.input_channels + from;
                        out[c * SLICE + i] = slice.input.get(k).copied().unwrap_or(0.0);
                    }
                }
            }
            State::Mix => {
                for (feed, gain) in feeds.iter().zip(knobs) {
                    for c in 0..slice.channels {
                        for (i, x) in channel(&feed.samples, c, len).iter().enumerate() {
                            out[c * SLICE + i] += x * gain.at(i, len);
                        }
                    }
                }
            }
            State::Gain => {
                let (Some(input), [gain]) = (input, knobs) else {
                    return;
                };
                for c in 0..slice.channels {
                    for (i, x) in channel(input, c, len).iter().enumerate() {
                        out[c * SLICE + i] = x * gain.at(i, len);
                    }
                }
            }
            State::Pan => {
                let (Some(input), [pan]) = (input, knobs) else {
                    return;
                };
                for i in 0..len {
                    let angle = (pan.at(i, len) + 1.0) * std::f32::consts::FRAC_PI_4;
                    let (right, left) = angle.sin_cos();
                    out[i] = input[i] * left * std::f32::consts::SQRT_2;
                    out[SLICE + i] = input[SLICE + i] * right * std::f32::consts::SQRT_2;
                }
            }
            State::Eq {
                bands,
                made,
                sections,
            } => {
                let Some(input) = input else { return };
                out.copy_from_slice(input);
                for (b, knob) in knobs.as_chunks::<3>().0.iter().enumerate() {
                    let (fc_hz, gain_db, q) = (knob[0].to, knob[1].to, knob[2].to);
                    let band = match bands[b] {
                        Band::LowPass { .. } => Band::LowPass { fc_hz, q },
                        Band::HighPass { .. } => Band::HighPass { fc_hz, q },
                        Band::Peaking { .. } => Band::Peaking { fc_hz, gain_db, q },
                        Band::LowShelf { .. } => Band::LowShelf { fc_hz, gain_db, q },
                        Band::HighShelf { .. } => Band::HighShelf { fc_hz, gain_db, q },
                    };
                    if made[b].0 != band {
                        made[b] = (band, band.coefficients(rate));
                    }
                    for c in 0..slice.channels {
                        let section = &mut sections[b * slice.channels + c];
                        for y in &mut out[c * SLICE..c * SLICE + len] {
                            *y = section.next(&made[b].1, *y);
                        }
                    }
                }
            }
            State::Filter { kind, channels } => {
                let (Some(input), [cutoff, resonance]) = (input, knobs) else {
                    return;
                };
                // A corner that does not move is worked once.
                let still = (cutoff.from == cutoff.to).then(|| Svf::gain(cutoff.to, rate));
                for (c, svf) in channels.iter_mut().enumerate() {
                    for (i, x) in channel(input, c, len).iter().enumerate() {
                        let g = still.unwrap_or_else(|| Svf::gain(cutoff.at(i, len), rate));
                        out[c * SLICE + i] = svf.next(*kind, g, resonance.at(i, len), *x);
                    }
                }
            }
            State::Compressor { power, gain_db } => {
                let (Some(input), [threshold, ratio, knee, attack, release, makeup]) =
                    (input, knobs)
                else {
                    return;
                };
                let key = feeds
                    .iter()
                    .find(|f| f.port == 1)
                    .map_or(input, |f| &f.samples[..]);
                let (attack, release) = (one_pole(attack.to, rate), one_pole(release.to, rate));
                for i in 0..len {
                    let peak = (0..slice.channels)
                        .map(|c| key[c * SLICE + i].abs())
                        .fold(0.0, f32::max);
                    let level = match power {
                        // A square past `f32` would stay in the sum.
                        Some(mean) => mean.next(flushed(peak * peak)).max(0.0).sqrt(),
                        None => peak,
                    };
                    let over = to_db(level) - threshold.at(i, len);
                    let slope = 1.0 / ratio.at(i, len) - 1.0;
                    let width = knee.at(i, len);
                    // Giannoulis, Massberg and Reiss, 2012.
                    let target = if 2.0 * over <= -width {
                        0.0
                    } else if 2.0 * over < width {
                        slope * (over + width / 2.0).powi(2) / (2.0 * width)
                    } else {
                        slope * over
                    };
                    let step = if target < *gain_db { attack } else { release };
                    *gain_db = flushed(*gain_db + step * (target - *gain_db));
                    let g = from_db(*gain_db + makeup.at(i, len));
                    for c in 0..slice.channels {
                        out[c * SLICE + i] = input[c * SLICE + i] * g;
                    }
                }
            }
            State::Limiter {
                least,
                mean,
                held,
                lines,
                lookahead,
            } => {
                let (Some(input), [ceiling, release]) = (input, knobs) else {
                    return;
                };
                let release = one_pole(release.to, rate);
                for i in 0..len {
                    let ceiling = from_db(ceiling.at(i, len));
                    let peak = (0..slice.channels)
                        .map(|c| input[c * SLICE + i].abs())
                        .fold(0.0, f32::max);
                    // The least gain any sample still in the line needs, held
                    // down on the way back up, then averaged over the line:
                    // each average is at most what the sample leaving needs.
                    let needed = least.next(if peak > ceiling { ceiling / peak } else { 1.0 });
                    *held = needed.min(*held + release * (1.0 - *held));
                    let g = mean.next(*held);
                    for (c, line) in lines.iter_mut().enumerate() {
                        line.push(input[c * SLICE + i]);
                        // The clamp is for rounding, and for a ceiling that
                        // moved while the sample was in the line.
                        out[c * SLICE + i] = (line.tap(*lookahead) * g).clamp(-ceiling, ceiling);
                    }
                }
            }
            State::Gate { state, gain } => {
                let (Some(input), [threshold, hysteresis, attack, hold, release]) = (input, knobs)
                else {
                    return;
                };
                let (attack, release) = (one_pole(attack.to, rate), one_pole(release.to, rate));
                for i in 0..len {
                    let level = to_db(
                        (0..slice.channels)
                            .map(|c| input[c * SLICE + i].abs())
                            .fold(0.0, f32::max),
                    );
                    let opens = threshold.at(i, len);
                    let stays = level >= opens - hysteresis.at(i, len);
                    *state = match *state {
                        _ if level >= opens => GateState::Open,
                        GateState::Open | GateState::Holding(_) if stays => GateState::Open,
                        GateState::Open => GateState::Holding(hold.at(i, len) * rate),
                        GateState::Holding(left) if left > 1.0 => GateState::Holding(left - 1.0),
                        GateState::Holding(_) | GateState::Closed => GateState::Closed,
                    };
                    let (target, step) = match state {
                        GateState::Open | GateState::Holding(_) => (1.0, attack),
                        GateState::Closed => (0.0, release),
                    };
                    *gain = flushed(*gain + step * (target - *gain));
                    for c in 0..slice.channels {
                        out[c * SLICE + i] = input[c * SLICE + i] * *gain;
                    }
                }
            }
            State::Delay {
                lines,
                damped,
                frames,
            } => {
                let (Some(input), [feedback, damping, mix]) = (input, knobs) else {
                    return;
                };
                for (c, (line, damped)) in lines.iter_mut().zip(damped).enumerate() {
                    for (i, x) in channel(input, c, len).iter().enumerate() {
                        let wet = line.tap(*frames - 1);
                        *damped =
                            flushed(*damped + (1.0 - 0.95 * damping.at(i, len)) * (wet - *damped));
                        line.push(x + feedback.at(i, len) * *damped);
                        out[c * SLICE + i] = x + mix.at(i, len) * (wet - x);
                    }
                }
            }
            State::Reverb {
                predelay,
                predelay_frames,
                lines,
                frames,
                damped,
            } => {
                let (Some(input), [decay, damping, mix]) = (input, knobs) else {
                    return;
                };
                let gains = frames.map(|n| 10f32.powf(-3.0 * n as f32 / (decay.to * rate)));
                let open = 1.0 - 0.95 * damping.to;
                for i in 0..len {
                    let mut wet = [0.0f32; LINES];
                    for k in 0..LINES {
                        let echo = lines[k].tap(frames[k] - 1) * gains[k];
                        damped[k] = flushed(damped[k] + open * (echo - damped[k]));
                        wet[k] = damped[k];
                    }
                    let mut back = wet;
                    for span in [1, 2, 4] {
                        for k in 0..LINES {
                            if k & span == 0 {
                                let (a, b) = (back[k], back[k + span]);
                                back[k] = a + b;
                                back[k + span] = a - b;
                            }
                        }
                    }
                    for (c, line) in predelay.iter_mut().enumerate() {
                        line.push(input[c * SLICE + i]);
                    }
                    for (k, line) in lines.iter_mut().enumerate() {
                        let into = predelay[k % slice.channels].tap(*predelay_frames);
                        // 1/√8: the matrix keeps the energy.
                        line.push(into + back[k] * 0.353_553_4);
                    }
                    let mix = mix.at(i, len);
                    for c in 0..slice.channels {
                        let echo: f32 = (0..LINES)
                            .map(|k| {
                                if (k & (c + 1)).count_ones().is_multiple_of(2) {
                                    wet[k]
                                } else {
                                    -wet[k]
                                }
                            })
                            .sum();
                        let x = input[c * SLICE + i];
                        out[c * SLICE + i] = x + mix * (echo * 0.5 - x);
                    }
                }
            }
            State::Chorus {
                voices,
                lines,
                phase,
            } => {
                let (Some(input), [speed, depth, delay, mix]) = (input, knobs) else {
                    return;
                };
                for i in 0..len {
                    for (c, line) in lines.iter_mut().enumerate() {
                        let x = input[c * SLICE + i];
                        line.push(x);
                        let side = c as f32 / (2 * slice.channels) as f32;
                        let wet: f32 = (0..*voices)
                            .map(|v| {
                                let turn = *phase + v as f32 / *voices as f32 + side;
                                let sweep = 0.5 * (2.0 * std::f32::consts::PI * turn).sin();
                                line.read(
                                    (delay.at(i, len) + depth.at(i, len) * sweep).max(0.0) * rate,
                                )
                            })
                            .sum();
                        out[c * SLICE + i] = x + mix.at(i, len) * (wet / *voices as f32 - x);
                    }
                    *phase = (*phase + speed.at(i, len) / rate).fract();
                }
            }
            State::Distortion { shape, before } => {
                let (Some(input), [drive, output, mix]) = (input, knobs) else {
                    return;
                };
                let curve = |x: f64| match shape {
                    Shape::Soft => x.tanh(),
                    Shape::Hard => x.clamp(-1.0, 1.0),
                };
                let integral = |x: f64| match shape {
                    // ln cosh x, without its overflow.
                    Shape::Soft => {
                        x.abs() + (-2.0 * x.abs()).exp().ln_1p() - std::f64::consts::LN_2
                    }
                    Shape::Hard if x.abs() <= 1.0 => 0.5 * x * x,
                    Shape::Hard => x.abs() - 0.5,
                };
                for (c, before) in before.iter_mut().enumerate() {
                    for (i, dry) in channel(input, c, len).iter().enumerate() {
                        let x = f64::from(dry * from_db(drive.at(i, len)));
                        let y = if (x - *before).abs() < 1e-5 {
                            curve(0.5 * (x + *before))
                        } else {
                            (integral(x) - integral(*before)) / (x - *before)
                        };
                        *before = x;
                        let wet = y as f32 * from_db(output.at(i, len));
                        out[c * SLICE + i] = dry + mix.at(i, len) * (wet - dry);
                    }
                }
            }
            State::Feedback { ring, at } => {
                let frames = ring.len() / slice.channels;
                for c in 0..slice.channels {
                    for i in 0..len {
                        out[c * SLICE + i] = ring[c * frames + (*at + i) % frames];
                    }
                }
            }
            State::Plugin { plugin, parameters } => {
                for feed in feeds {
                    for c in 0..slice.channels {
                        for (i, x) in channel(&feed.samples, c, len).iter().enumerate() {
                            out[c * SLICE + i] += x;
                        }
                    }
                }
                for (p, knob) in parameters.iter_mut().zip(knobs) {
                    *p = knob.from;
                }
                plugin.process(&mut PluginBlock {
                    rate: rate as u32,
                    channels: slice.channels,
                    frames: len,
                    samples: out,
                    stride: SLICE,
                    at: slice.at,
                    playing: slice.playing,
                    events: slice.events,
                    offset: slice.offset,
                    parameters,
                });
            }
        }
    }
}
