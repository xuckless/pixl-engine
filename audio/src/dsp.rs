//! The pieces units are made of. Each is a plain struct whose `next` or
//! `tick` makes one sample; none allocates after it is built.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

/// Decibels as a factor.
pub fn from_db(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// A factor as decibels, held at −120.
pub fn to_db(v: f32) -> f32 {
    20.0 * v.max(1e-6).log10()
}

/// How much of the way a one-pole follower goes in one sample to be
/// `1 − 1/e` of it after `seconds` (all of it for 0).
pub fn one_pole(seconds: f32, rate: f32) -> f32 {
    if seconds <= 0.0 {
        1.0
    } else {
        1.0 - (-1.0 / (seconds * rate)).exp()
    }
}

/// What a unit may keep: a value too small to hear is made 0 (a decaying loop
/// must not reach the denormals, which are slow), and so is one that is no
/// number (kept, it would silence the unit for good).
pub fn flushed(v: f32) -> f32 {
    if v.abs() < 1e-20 || !v.is_finite() {
        0.0
    } else {
        v
    }
}

/// One equaliser section, after Robert Bristow-Johnson's Audio EQ Cookbook.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Band {
    LowPass { fc_hz: f32, q: f32 },
    HighPass { fc_hz: f32, q: f32 },
    Peaking { fc_hz: f32, gain_db: f32, q: f32 },
    LowShelf { fc_hz: f32, gain_db: f32, q: f32 },
    HighShelf { fc_hz: f32, gain_db: f32, q: f32 },
}

/// A biquad's coefficients over `a0`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Coefficients {
    b: [f32; 3],
    a: [f32; 2],
}

impl Band {
    /// The section at `rate`, its corner held under 0.49 of it.
    pub fn coefficients(self, rate: f32) -> Coefficients {
        let (fc, gain_db, q) = match self {
            Band::LowPass { fc_hz, q } | Band::HighPass { fc_hz, q } => (fc_hz, 0.0, q),
            Band::Peaking { fc_hz, gain_db, q }
            | Band::LowShelf { fc_hz, gain_db, q }
            | Band::HighShelf { fc_hz, gain_db, q } => (fc_hz, gain_db, q),
        };
        let w = 2.0 * PI * f64::from(fc.clamp(1.0, 0.49 * rate)) / f64::from(rate);
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * f64::from(q.max(1e-3)));
        let g = 10f64.powf(f64::from(gain_db) / 40.0);
        let (b, a) = match self {
            Band::LowPass { .. } => (
                [(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0],
                [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
            ),
            Band::HighPass { .. } => (
                [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0],
                [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
            ),
            Band::Peaking { .. } => (
                [1.0 + alpha * g, -2.0 * cos, 1.0 - alpha * g],
                [1.0 + alpha / g, -2.0 * cos, 1.0 - alpha / g],
            ),
            Band::LowShelf { .. } | Band::HighShelf { .. } => {
                let k = 2.0 * g.sqrt() * alpha;
                // The high shelf is the low one with the cosine's sign turned.
                let s = if matches!(self, Band::LowShelf { .. }) {
                    1.0
                } else {
                    -1.0
                };
                let c = s * cos;
                (
                    [
                        g * ((g + 1.0) - (g - 1.0) * c + k),
                        s * 2.0 * g * ((g - 1.0) - (g + 1.0) * c),
                        g * ((g + 1.0) - (g - 1.0) * c - k),
                    ],
                    [
                        (g + 1.0) + (g - 1.0) * c + k,
                        s * -2.0 * ((g - 1.0) + (g + 1.0) * c),
                        (g + 1.0) + (g - 1.0) * c - k,
                    ],
                )
            }
        };
        Coefficients {
            b: b.map(|v| (v / a[0]) as f32),
            a: [a[1], a[2]].map(|v| (v / a[0]) as f32),
        }
    }
}

/// One channel of one section, transposed direct form II.
#[derive(Debug, Clone, Copy, Default)]
pub struct Biquad {
    z: [f32; 2],
}

impl Biquad {
    #[inline]
    pub fn next(&mut self, c: &Coefficients, x: f32) -> f32 {
        let y = c.b[0] * x + self.z[0];
        self.z[0] = flushed(c.b[1] * x - c.a[0] * y + self.z[1]);
        self.z[1] = flushed(c.b[2] * x - c.a[1] * y);
        y
    }
}

/// What a state-variable filter keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FilterKind {
    LowPass,
    BandPass,
    HighPass,
    Notch,
}

/// A two-pole state-variable filter by trapezoidal integration (Simper,
/// "Solving the continuous SVF equations using trapezoidal integration",
/// 2013): stable while its corner moves every sample.
#[derive(Debug, Clone, Copy, Default)]
pub struct Svf {
    ic: [f32; 2],
}

impl Svf {
    /// The corner's gain `g` for [`Self::next`] at `rate` samples a second,
    /// `cutoff_hz` held in `10 .. 0.49 × rate`.
    #[inline]
    pub fn gain(cutoff_hz: f32, rate: f32) -> f32 {
        (std::f32::consts::PI * cutoff_hz.clamp(10.0, 0.49 * rate) / rate).tan()
    }

    /// `g` from [`Self::gain`]; `resonance` `0..1` runs from no peak to the
    /// edge of ringing.
    #[inline]
    pub fn next(&mut self, kind: FilterKind, g: f32, resonance: f32, x: f32) -> f32 {
        let k = 2.0 * (1.0 - resonance.clamp(0.0, 0.99));
        let a1 = 1.0 / (1.0 + g * (g + k));
        let v3 = x - self.ic[1];
        let v1 = a1 * (self.ic[0] + g * v3);
        let v2 = self.ic[1] + g * v1;
        self.ic = [
            flushed(2.0 * v1 - self.ic[0]),
            flushed(2.0 * v2 - self.ic[1]),
        ];
        match kind {
            FilterKind::LowPass => v2,
            FilterKind::BandPass => k * v1,
            FilterKind::HighPass => x - k * v1 - v2,
            FilterKind::Notch => x - k * v1,
        }
    }
}

/// A delay of whole or fractional samples over a fixed ring.
#[derive(Debug, Clone)]
pub struct DelayLine {
    ring: Vec<f32>,
    at: usize,
}

impl DelayLine {
    /// Holds the last `longest + 2` samples.
    pub fn new(longest: usize) -> DelayLine {
        DelayLine {
            ring: vec![0.0; longest + 2],
            at: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, x: f32) {
        // A compare and a step back, not a division a sample.
        self.at += 1;
        if self.at == self.ring.len() {
            self.at = 0;
        }
        self.ring[self.at] = x;
    }

    /// Hold what `old` holds, when it is as long.
    pub(crate) fn adopt(&mut self, old: &DelayLine) {
        if self.ring.len() == old.ring.len() {
            self.ring.copy_from_slice(&old.ring);
            self.at = old.at;
        }
    }

    /// The sample pushed `back` pushes before the last one (0 is the last),
    /// `back` held to what the ring holds.
    #[inline]
    pub fn tap(&self, back: usize) -> f32 {
        let n = self.ring.len();
        let i = self.at + n - back.min(n - 1);
        self.ring[if i < n { i } else { i - n }]
    }

    /// As [`Self::tap`], between samples by a line.
    #[inline]
    pub fn read(&self, back: f32) -> f32 {
        let back = back.clamp(0.0, (self.ring.len() - 2) as f32);
        let whole = back.floor();
        let (a, b) = (self.tap(whole as usize), self.tap(whole as usize + 1));
        a + (b - a) * (back - whole)
    }
}

/// Seconds to rise and fall, and the level held between.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    /// Seconds from 0 to 1, by a line.
    pub attack: f32,
    /// Seconds, the time constant of the fall to `sustain`.
    pub decay: f32,
    /// `0..=1`.
    pub sustain: f32,
    /// Seconds, the time constant of the fall to 0 after the release.
    pub release: f32,
}

/// An [`Envelope`]'s moves a sample at one rate.
#[derive(Debug, Clone, Copy)]
pub struct EnvelopeSteps {
    /// The level added while rising.
    attack: f32,
    /// [`one_pole`] of the decay and of the release.
    decay: f32,
    sustain: f32,
    release: f32,
}

impl Envelope {
    /// The envelope at `rate` samples a second.
    pub fn steps(&self, rate: f32) -> EnvelopeSteps {
        EnvelopeSteps {
            attack: 1.0 / (self.attack * rate).max(1.0),
            decay: one_pole(self.decay, rate),
            sustain: self.sustain,
            release: one_pole(self.release, rate),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Idle,
    Attack,
    Decay,
    Release,
}

/// An [`Envelope`] being played.
#[derive(Debug, Clone, Copy)]
pub struct EnvelopeState {
    stage: Stage,
    level: f32,
}

impl Default for EnvelopeState {
    fn default() -> Self {
        EnvelopeState {
            stage: Stage::Idle,
            level: 0.0,
        }
    }
}

impl EnvelopeState {
    /// Rise from the level it is at, so a voice taken over does not click.
    pub fn start(&mut self) {
        self.stage = Stage::Attack;
    }

    pub fn release(&mut self) {
        match self.stage {
            Stage::Idle | Stage::Release => {}
            Stage::Attack | Stage::Decay => self.stage = Stage::Release,
        }
    }

    pub fn is_idle(&self) -> bool {
        self.stage == Stage::Idle
    }

    pub fn is_released(&self) -> bool {
        matches!(self.stage, Stage::Idle | Stage::Release)
    }

    pub fn level(&self) -> f32 {
        self.level
    }

    #[inline]
    pub fn next(&mut self, e: &EnvelopeSteps) -> f32 {
        match self.stage {
            Stage::Idle => self.level = 0.0,
            Stage::Attack => {
                self.level += e.attack;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = Stage::Decay;
                }
            }
            Stage::Decay => {
                self.level = flushed(self.level + e.decay * (e.sustain - self.level))
            }
            Stage::Release => {
                self.level -= e.release * self.level;
                // −100 dB: silent.
                if self.level < 1e-5 {
                    self.level = 0.0;
                    self.stage = Stage::Idle;
                }
            }
        }
        self.level
    }
}

/// A repeating wave, −1 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Wave {
    Sine,
    Triangle,
    /// Rising.
    Saw,
    /// High for `width` (`0.01..=0.99`) of the period.
    Square {
        width: f32,
    },
    /// White noise, from the unit's seed.
    Noise,
}

/// What a polynomial takes out of a step at phase 0 so a wave with one has
/// little above half the rate (Välimäki and Huovilainen 2007, "Antialiasing
/// Oscillators in Subtractive Synthesis").
#[inline]
fn blep(phase: f32, step: f32) -> f32 {
    if phase < step {
        let t = phase / step;
        t + t - t * t - 1.0
    } else if phase > 1.0 - step {
        let t = (phase - 1.0) / step;
        t * t + t + t + 1.0
    } else {
        0.0
    }
}

/// A 32-bit xorshift: the seed and the count of calls say every value.
#[derive(Debug, Clone, Copy)]
pub struct Noise(u32);

impl Noise {
    pub fn new(seed: u32) -> Noise {
        // Its one fixed point is 0.
        Noise(seed ^ 0x9E37_79B9 | 1)
    }

    /// `−1..1`.
    #[inline]
    pub fn draw(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as i32 as f32 / 2_147_483_648.0
    }
}

impl Wave {
    /// The wave at `phase` (`0..1`), `step` periods a sample, its steps
    /// smoothed for that rate.
    #[inline]
    pub fn at(self, phase: f32, step: f32, noise: &mut Noise) -> f32 {
        match self {
            Wave::Sine => (2.0 * std::f32::consts::PI * phase).sin(),
            Wave::Triangle => 4.0 * ((phase + 0.75).fract() - 0.5).abs() - 1.0,
            Wave::Saw => 2.0 * phase - 1.0 - blep(phase, step),
            Wave::Square { width } => {
                let edge = (phase + 1.0 - width).fract();
                let level = if phase < width { 1.0 } else { -1.0 };
                level + blep(phase, step) - blep(edge, step)
            }
            Wave::Noise => noise.draw(),
        }
    }
}
