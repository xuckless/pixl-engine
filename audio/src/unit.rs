//! What a node of a patch is: its stated parameters, their ranges, its input
//! ports and which of its numbers automation can move.

use serde::{Deserialize, Serialize};

use crate::dsp::{Band, Envelope, FilterKind, Wave};
use crate::notes::NoteInput;
use crate::speed::Speed;
use crate::{AudioError, within};

/// One oscillator of a [`Synth`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Oscillator {
    pub wave: Wave,
    /// From the key's pitch, `-60..=60`.
    pub semitones: f32,
    /// `0..=1`.
    pub level: f32,
}

/// The filter each voice runs through.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VoiceFilter {
    pub kind: FilterKind,
    /// `10..=24000`; past 0.49 of the rate it is held there.
    pub cutoff_hz: f32,
    /// `0..=0.99`.
    pub resonance: f32,
    /// Octaves the filter's envelope opens it by at its peak, `-10..=10`.
    pub envelope_octaves: f32,
    /// Octaves the corner moves for each octave of the key past 69,
    /// `0..=1`.
    pub key_track: f32,
}

/// A slow wave, free-running, and how far it moves each thing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Lfo {
    pub wave: Wave,
    /// `0..=100`.
    pub rate_hz: f32,
    /// `-24..=24`.
    pub pitch_semitones: f32,
    /// `-10..=10`.
    pub filter_octaves: f32,
    /// The gain is `1 + level × wave`; `-1..=1`.
    pub level: f32,
}

/// Oscillators through a filter and two envelopes, one set a voice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Synth {
    pub notes: NoteInput,
    /// `1..=128`. A note past them takes the voice released longest ago, or
    /// the oldest.
    pub voices: u8,
    /// `1..=8`, summed.
    pub oscillators: Vec<Oscillator>,
    pub filter: VoiceFilter,
    pub amplitude: Envelope,
    pub filter_envelope: Envelope,
    pub lfo: Lfo,
    /// `0..=4`.
    pub gain: f32,
    /// Keys the noise.
    pub seed: u32,
}

/// How a zone's sample plays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ZonePlay {
    /// To the end, whatever the key does.
    OneShot,
    /// To the end, released with the key.
    Held,
    /// Round `start..end` (frames of the sample) until released.
    Loop { start: u32, end: u32 },
}

/// The keys and velocities one sample plays for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Zone {
    /// A key of [`crate::Samples`].
    pub sample: String,
    /// The key it plays at its own pitch.
    pub root_key: u8,
    pub low_key: u8,
    pub high_key: u8,
    /// `0..=1` each.
    pub low_velocity: f32,
    pub high_velocity: f32,
    pub play: ZonePlay,
    /// `0..=4`.
    pub gain: f32,
}

/// Recorded samples played by key: the first zone that takes the note.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Sampler {
    pub notes: NoteInput,
    /// As [`Synth::voices`].
    pub voices: u8,
    pub zones: Vec<Zone>,
    pub amplitude: Envelope,
    /// `0..=4`.
    pub gain: f32,
}

/// What a clip's speed does to its pitch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ClipPitch {
    /// It rises with the speed, as a tape's does.
    Follows,
    /// It is kept ([`crate::stretch`]).
    Kept,
}

/// How a fade runs, over `u` from 0 (silent) to 1 (full).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FadeShape {
    /// The gain is `u`.
    Linear,
    /// The gain is `sin(u·π/2)`, so fading out it is a cosine: one sound out
    /// and another in over the same frames keep the squares of their gains
    /// at 1, and unrelated sounds their power.
    EqualPower,
}

impl FadeShape {
    /// The gain at `u`, 0..=1.
    pub fn gain(self, u: f32) -> f32 {
        match self {
            FadeShape::Linear => u,
            FadeShape::EqualPower => (u * std::f32::consts::FRAC_PI_2).sin(),
        }
    }

    /// `old` fading out and `new` fading in, `t` (0..=1) of the way.
    pub(crate) fn mix(self, old: f32, new: f32, t: f32) -> f32 {
        match self {
            FadeShape::Linear => old + t * (new - old),
            FadeShape::EqualPower => old * self.gain(1.0 - t) + new * self.gain(t),
        }
    }
}

/// A piece of audio on the timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Clip {
    /// A key of [`crate::Samples`].
    pub sample: String,
    /// Timeline seconds.
    pub start: f64,
    /// Timeline seconds it plays, above 0.
    pub duration: f64,
    /// Seconds into the sample it starts at.
    pub offset: f64,
    /// Its points are timed from `start`.
    pub speed: Speed,
    pub pitch: ClipPitch,
    /// `0..=16`.
    pub gain: f32,
    /// Seconds from silence at the start and to it at the end.
    pub fade_in: f64,
    pub fade_out: f64,
    /// How both fades run.
    pub fade_shape: FadeShape,
}

/// How long a delay is.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DelayTime {
    /// `0..=20`.
    Seconds(f32),
    /// Beats at the timeline's first tempo, `0..=64` and at most 20 seconds.
    Beats(f32),
}

/// What a distortion does to the signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Shape {
    /// `tanh`.
    Soft,
    /// Cut at ±1.
    Hard,
}

/// A node of a patch. Its input ports, by name, are in [`Unit::ports`];
/// every signal has the patch's channels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Unit {
    Synth(Synth),
    Sampler(Sampler),
    /// Audio clips on the timeline.
    Clips {
        clips: Vec<Clip>,
    },
    /// The host's input, from its channel `first` on; a channel the host does
    /// not give is silent.
    Input {
        first: u16,
    },
    /// The sum of its `inputs`, each times its gain (`0..=16`, one an edge).
    Mix {
        gains: Vec<f32>,
    },
    /// `0..=16`.
    Gain {
        gain: f32,
    },
    /// Constant power, `-1..=1`: left to right. Two channels only.
    Pan {
        pan: f32,
    },
    /// Sections in order.
    Eq {
        bands: Vec<Band>,
    },
    Filter {
        kind: FilterKind,
        /// `10..=24000`.
        cutoff_hz: f32,
        /// `0..=0.99`.
        resonance: f32,
    },
    /// Levels over the threshold lowered to `1/ratio` of their excess in dB.
    /// Keyed by `sidechain` when it is connected, else by the input itself.
    Compressor {
        /// `-120..=24`.
        threshold_db: f32,
        /// `1..=1000`.
        ratio: f32,
        /// The width in dB the bend at the threshold is rounded over,
        /// `0..=48`.
        knee_db: f32,
        /// Seconds, `0..=10`.
        attack: f32,
        /// Seconds, `0..=10`.
        release: f32,
        /// `-48..=48`.
        makeup_db: f32,
        /// Seconds the key's power is averaged over, `0..=1`; 0 reads its
        /// peak. Structure: automation cannot move it.
        window: f32,
    },
    /// No sample leaves above the ceiling: the gain falls ahead of a peak by
    /// `lookahead`, which is the unit's delay.
    Limiter {
        /// `-60..=0`.
        ceiling_db: f32,
        /// Seconds, `0..=0.1`. Structure.
        lookahead: f32,
        /// Seconds, `0..=10`.
        release: f32,
    },
    /// Silent below the threshold: opens at it, closes `hysteresis_db` under
    /// it once `hold` seconds have passed.
    Gate {
        /// `-120..=24`.
        threshold_db: f32,
        /// `0..=48`.
        hysteresis_db: f32,
        /// Seconds, `0..=10` each.
        attack: f32,
        hold: f32,
        release: f32,
    },
    Delay {
        /// Structure.
        time: DelayTime,
        /// `0..=0.999`.
        feedback: f32,
        /// How much of the highs each repeat loses, `0..=1`.
        damping: f32,
        /// `0..=1`: from all dry to all delayed.
        mix: f32,
    },
    /// Eight delay lines fed back through a Hadamard matrix (Jot and
    /// Chaigne, 1991).
    Reverb {
        /// Scales the lines, `0.1..=4`. Structure.
        size: f32,
        /// Seconds to fall by 60 dB, `0.05..=60`.
        decay: f32,
        /// `0..=1`: how much faster the highs fall.
        damping: f32,
        /// Seconds before the first echo, `0..=1`. Structure.
        predelay: f32,
        /// `0..=1`.
        mix: f32,
    },
    /// Delays swept by a sine, each voice and channel at its own phase.
    Chorus {
        /// `1..=8`. Structure.
        voices: u8,
        /// `0..=20`.
        rate_hz: f32,
        /// Seconds the sweep covers, `0..=0.05`.
        depth: f32,
        /// Seconds at its middle, `0..=0.05`.
        delay: f32,
        /// `0..=1`.
        mix: f32,
    },
    /// The signal driven into a shape, smoothed by its first antiderivative
    /// (Parker, Zavalishin and Le Bivic, 2016) to hold back aliases; that
    /// delays it by half a sample, which is not compensated.
    Distortion {
        shape: Shape,
        /// `-24..=60`.
        drive_db: f32,
        /// `-60..=24`.
        output_db: f32,
        /// `0..=1`.
        mix: f32,
    },
    /// What closes a loop: its input, one block ([`crate::Config::block`]
    /// frames) later.
    Feedback,
    /// The host's own unit, a key of the plug-ins given to the compile.
    Plugin {
        id: String,
    },
}

/// An input port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Port {
    pub name: &'static str,
    pub edges: PortEdges,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortEdges {
    One,
    AtMostOne,
    Any,
}

const AUDIO: Port = Port {
    name: "audio",
    edges: PortEdges::One,
};

/// A parameter automation can move: its JSON pointer into the unit and the
/// range it is held to.
pub(crate) struct Knob {
    pub(crate) path: String,
    pub(crate) value: f32,
    pub(crate) range: (f32, f32),
}

const HZ: (f32, f32) = (10.0, 24_000.0);
const GAIN: (f32, f32) = (0.0, 16.0);
const TO_ONE: (f32, f32) = (0.0, 1.0);
const SECONDS: (f32, f32) = (0.0, 10.0);

impl Unit {
    /// The unit's name (errors, reports).
    pub fn name(&self) -> &'static str {
        match self {
            Unit::Synth(_) => "Synth",
            Unit::Sampler(_) => "Sampler",
            Unit::Clips { .. } => "Clips",
            Unit::Input { .. } => "Input",
            Unit::Mix { .. } => "Mix",
            Unit::Gain { .. } => "Gain",
            Unit::Pan { .. } => "Pan",
            Unit::Eq { .. } => "Eq",
            Unit::Filter { .. } => "Filter",
            Unit::Compressor { .. } => "Compressor",
            Unit::Limiter { .. } => "Limiter",
            Unit::Gate { .. } => "Gate",
            Unit::Delay { .. } => "Delay",
            Unit::Reverb { .. } => "Reverb",
            Unit::Chorus { .. } => "Chorus",
            Unit::Distortion { .. } => "Distortion",
            Unit::Feedback => "Feedback",
            Unit::Plugin { .. } => "Plugin",
        }
    }

    pub fn ports(&self) -> &'static [Port] {
        match self {
            Unit::Synth(_) | Unit::Sampler(_) | Unit::Clips { .. } | Unit::Input { .. } => &[],
            Unit::Mix { .. } => &[Port {
                name: "inputs",
                edges: PortEdges::Any,
            }],
            Unit::Compressor { .. } => &[
                AUDIO,
                Port {
                    name: "sidechain",
                    edges: PortEdges::AtMostOne,
                },
            ],
            Unit::Plugin { .. } => &[Port {
                name: "audio",
                edges: PortEdges::Any,
            }],
            Unit::Gain { .. }
            | Unit::Pan { .. }
            | Unit::Eq { .. }
            | Unit::Filter { .. }
            | Unit::Limiter { .. }
            | Unit::Gate { .. }
            | Unit::Delay { .. }
            | Unit::Reverb { .. }
            | Unit::Chorus { .. }
            | Unit::Distortion { .. }
            | Unit::Feedback => &[AUDIO],
        }
    }

    /// Every parameter automation can move. The kernels read them by their
    /// place in this list, so its order is theirs (kernel.rs). A plug-in's
    /// come from the plug-in.
    pub(crate) fn knobs(&self) -> Vec<Knob> {
        let knob = |path: &str, value: f32, range: (f32, f32)| Knob {
            path: path.to_string(),
            value,
            range,
        };
        let inside = |variant: &str, rows: Vec<(&str, f32, (f32, f32))>| {
            rows.into_iter()
                .map(|(name, value, range)| Knob {
                    path: format!("/{variant}/{name}"),
                    value,
                    range,
                })
                .collect::<Vec<_>>()
        };
        match self {
            Unit::Synth(s) => vec![
                knob("/Synth/gain", s.gain, (0.0, 4.0)),
                knob("/Synth/filter/cutoff_hz", s.filter.cutoff_hz, HZ),
                knob("/Synth/filter/resonance", s.filter.resonance, (0.0, 0.99)),
                knob(
                    "/Synth/filter/envelope_octaves",
                    s.filter.envelope_octaves,
                    (-10.0, 10.0),
                ),
                knob("/Synth/lfo/rate_hz", s.lfo.rate_hz, (0.0, 100.0)),
                knob(
                    "/Synth/lfo/pitch_semitones",
                    s.lfo.pitch_semitones,
                    (-24.0, 24.0),
                ),
                knob(
                    "/Synth/lfo/filter_octaves",
                    s.lfo.filter_octaves,
                    (-10.0, 10.0),
                ),
                knob("/Synth/lfo/level", s.lfo.level, (-1.0, 1.0)),
            ],
            Unit::Sampler(s) => vec![knob("/Sampler/gain", s.gain, (0.0, 4.0))],
            Unit::Clips { .. } | Unit::Input { .. } | Unit::Feedback | Unit::Plugin { .. } => {
                Vec::new()
            }
            Unit::Mix { gains } => gains
                .iter()
                .enumerate()
                .map(|(i, g)| knob(&format!("/Mix/gains/{i}"), *g, GAIN))
                .collect(),
            Unit::Gain { gain } => inside("Gain", vec![("gain", *gain, GAIN)]),
            Unit::Pan { pan } => inside("Pan", vec![("pan", *pan, (-1.0, 1.0))]),
            Unit::Eq { bands } => bands
                .iter()
                .enumerate()
                .flat_map(|(i, b)| {
                    let (name, fc_hz, gain_db, q) = match *b {
                        Band::LowPass { fc_hz, q } => ("LowPass", fc_hz, None, q),
                        Band::HighPass { fc_hz, q } => ("HighPass", fc_hz, None, q),
                        Band::Peaking { fc_hz, gain_db, q } => ("Peaking", fc_hz, Some(gain_db), q),
                        Band::LowShelf { fc_hz, gain_db, q } => {
                            ("LowShelf", fc_hz, Some(gain_db), q)
                        }
                        Band::HighShelf { fc_hz, gain_db, q } => {
                            ("HighShelf", fc_hz, Some(gain_db), q)
                        }
                    };
                    let at = move |leaf: &str| format!("/Eq/bands/{i}/{name}/{leaf}");
                    // Always three a band, so a band's place is 3 × its index;
                    // a section with no gain has a knob no path names.
                    [
                        Knob {
                            path: at("fc_hz"),
                            value: fc_hz,
                            range: HZ,
                        },
                        Knob {
                            path: gain_db.map_or(String::new(), |_| at("gain_db")),
                            value: gain_db.unwrap_or(0.0),
                            range: (-48.0, 48.0),
                        },
                        Knob {
                            path: at("q"),
                            value: q,
                            range: (0.05, 100.0),
                        },
                    ]
                })
                .collect(),
            Unit::Filter {
                kind: _,
                cutoff_hz,
                resonance,
            } => inside(
                "Filter",
                vec![
                    ("cutoff_hz", *cutoff_hz, HZ),
                    ("resonance", *resonance, (0.0, 0.99)),
                ],
            ),
            Unit::Compressor {
                threshold_db,
                ratio,
                knee_db,
                attack,
                release,
                makeup_db,
                window: _,
            } => inside(
                "Compressor",
                vec![
                    ("threshold_db", *threshold_db, (-120.0, 24.0)),
                    ("ratio", *ratio, (1.0, 1000.0)),
                    ("knee_db", *knee_db, (0.0, 48.0)),
                    ("attack", *attack, SECONDS),
                    ("release", *release, SECONDS),
                    ("makeup_db", *makeup_db, (-48.0, 48.0)),
                ],
            ),
            Unit::Limiter {
                ceiling_db,
                lookahead: _,
                release,
            } => inside(
                "Limiter",
                vec![
                    ("ceiling_db", *ceiling_db, (-60.0, 0.0)),
                    ("release", *release, SECONDS),
                ],
            ),
            Unit::Gate {
                threshold_db,
                hysteresis_db,
                attack,
                hold,
                release,
            } => inside(
                "Gate",
                vec![
                    ("threshold_db", *threshold_db, (-120.0, 24.0)),
                    ("hysteresis_db", *hysteresis_db, (0.0, 48.0)),
                    ("attack", *attack, SECONDS),
                    ("hold", *hold, SECONDS),
                    ("release", *release, SECONDS),
                ],
            ),
            Unit::Delay {
                time: _,
                feedback,
                damping,
                mix,
            } => inside(
                "Delay",
                vec![
                    ("feedback", *feedback, (0.0, 0.999)),
                    ("damping", *damping, TO_ONE),
                    ("mix", *mix, TO_ONE),
                ],
            ),
            Unit::Reverb {
                size: _,
                decay,
                damping,
                predelay: _,
                mix,
            } => inside(
                "Reverb",
                vec![
                    ("decay", *decay, (0.05, 60.0)),
                    ("damping", *damping, TO_ONE),
                    ("mix", *mix, TO_ONE),
                ],
            ),
            Unit::Chorus {
                voices: _,
                rate_hz,
                depth,
                delay,
                mix,
            } => inside(
                "Chorus",
                vec![
                    ("rate_hz", *rate_hz, (0.0, 20.0)),
                    ("depth", *depth, (0.0, 0.05)),
                    ("delay", *delay, (0.0, 0.05)),
                    ("mix", *mix, TO_ONE),
                ],
            ),
            Unit::Distortion {
                shape: _,
                drive_db,
                output_db,
                mix,
            } => inside(
                "Distortion",
                vec![
                    ("drive_db", *drive_db, (-24.0, 60.0)),
                    ("output_db", *output_db, (-60.0, 24.0)),
                    ("mix", *mix, TO_ONE),
                ],
            ),
        }
    }

    /// Refuse a number outside its range by its place in the unit, written
    /// as a field path (`Synth.filter.cutoff_hz`).
    pub fn validate(&self) -> Result<(), AudioError> {
        for k in self.knobs() {
            let field = k.path.trim_start_matches('/').replace('/', ".");
            within(
                field,
                f64::from(k.value),
                f64::from(k.range.0)..=f64::from(k.range.1),
            )?;
        }
        match self {
            Unit::Synth(s) => {
                s.notes.validate("Synth.notes")?;
                within("Synth.voices", f64::from(s.voices), 1.0..=128.0)?;
                within("Synth.oscillators", s.oscillators.len() as f64, 1.0..=8.0)?;
                for (i, o) in s.oscillators.iter().enumerate() {
                    let at = format!("Synth.oscillators[{i}]");
                    wave(o.wave, &format!("{at}.wave"))?;
                    within(
                        format!("{at}.semitones"),
                        f64::from(o.semitones),
                        -60.0..=60.0,
                    )?;
                    within(format!("{at}.level"), f64::from(o.level), 0.0..=1.0)?;
                }
                within(
                    "Synth.filter.key_track",
                    f64::from(s.filter.key_track),
                    0.0..=1.0,
                )?;
                wave(s.lfo.wave, "Synth.lfo.wave")?;
                envelope(&s.amplitude, "Synth.amplitude")?;
                envelope(&s.filter_envelope, "Synth.filter_envelope")
            }
            Unit::Sampler(s) => {
                s.notes.validate("Sampler.notes")?;
                within("Sampler.voices", f64::from(s.voices), 1.0..=128.0)?;
                for (i, z) in s.zones.iter().enumerate() {
                    let at = format!("Sampler.zones[{i}]");
                    for (name, key) in [
                        ("root_key", z.root_key),
                        ("low_key", z.low_key),
                        ("high_key", z.high_key),
                    ] {
                        within(format!("{at}.{name}"), f64::from(key), 0.0..=127.0)?;
                    }
                    within(
                        format!("{at}.low_velocity"),
                        f64::from(z.low_velocity),
                        0.0..=1.0,
                    )?;
                    within(
                        format!("{at}.high_velocity"),
                        f64::from(z.high_velocity),
                        0.0..=1.0,
                    )?;
                    within(format!("{at}.gain"), f64::from(z.gain), 0.0..=4.0)?;
                }
                envelope(&s.amplitude, "Sampler.amplitude")
            }
            Unit::Clips { clips } => {
                for (i, c) in clips.iter().enumerate() {
                    let at = format!("Clips.clips[{i}]");
                    for (name, v, range) in [
                        ("start", c.start, -1e9..=1e9),
                        ("duration", c.duration, 1e-6..=1e9),
                        ("offset", c.offset, 0.0..=1e9),
                        ("gain", f64::from(c.gain), 0.0..=16.0),
                        ("fade_in", c.fade_in, 0.0..=1e9),
                        ("fade_out", c.fade_out, 0.0..=1e9),
                    ] {
                        within(format!("{at}.{name}"), v, range)?;
                    }
                    c.speed.validate(&format!("{at}.speed"))?;
                }
                Ok(())
            }
            Unit::Compressor { window, .. } => {
                within("Compressor.window", f64::from(*window), 0.0..=1.0)
            }
            Unit::Limiter { lookahead, .. } => {
                within("Limiter.lookahead", f64::from(*lookahead), 0.0..=0.1)
            }
            Unit::Delay { time, .. } => match time {
                DelayTime::Seconds(s) => within("Delay.time.Seconds", f64::from(*s), 0.0..=20.0),
                DelayTime::Beats(b) => within("Delay.time.Beats", f64::from(*b), 0.0..=64.0),
            },
            Unit::Reverb { size, predelay, .. } => {
                within("Reverb.size", f64::from(*size), 0.1..=4.0)?;
                within("Reverb.predelay", f64::from(*predelay), 0.0..=1.0)
            }
            Unit::Chorus { voices, .. } => within("Chorus.voices", f64::from(*voices), 1.0..=8.0),
            Unit::Input { .. }
            | Unit::Mix { .. }
            | Unit::Gain { .. }
            | Unit::Pan { .. }
            | Unit::Eq { .. }
            | Unit::Filter { .. }
            | Unit::Gate { .. }
            | Unit::Distortion { .. }
            | Unit::Feedback
            | Unit::Plugin { .. } => Ok(()),
        }
    }
}

fn wave(w: Wave, field: &str) -> Result<(), AudioError> {
    match w {
        Wave::Square { width } => within(
            format!("{field}.Square.width"),
            f64::from(width),
            0.01..=0.99,
        ),
        Wave::Sine | Wave::Triangle | Wave::Saw | Wave::Noise => Ok(()),
    }
}

fn envelope(e: &Envelope, field: &str) -> Result<(), AudioError> {
    for (name, v, range) in [
        ("attack", e.attack, 0.0..=60.0),
        ("decay", e.decay, 0.0..=60.0),
        ("sustain", e.sustain, 0.0..=1.0),
        ("release", e.release, 0.0..=60.0),
    ] {
        within(format!("{field}.{name}"), f64::from(v), range)?;
    }
    Ok(())
}
