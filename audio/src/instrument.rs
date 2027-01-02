//! What plays notes: the voices an instrument holds, and the two sounds a
//! voice can make (oscillators, recorded samples).

use std::ops::Range;
use std::sync::Arc;

use crate::Pcm;
use crate::dsp::{EnvelopeState, Noise, Svf};
use crate::kernel::{Ramp, SLICE, Slice};
use crate::notes::{EventKind, Scheduled};
use crate::unit::{Sampler, Synth, ZonePlay};

/// What a voice is waiting for.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Hold {
    /// The host's note-off.
    Live,
    /// This timeline frame.
    Until(i64),
    /// Nothing: its key is up.
    Released,
}

/// What a voice's sound makes of a note.
enum Begun {
    /// There is none to make.
    Nothing,
    /// It ends with the key.
    Keyed,
    /// It ends by itself.
    Free,
}

/// One note sounding, or silent (its envelope is idle).
#[derive(Clone, Copy)]
struct Voice<T> {
    key: u8,
    velocity: f32,
    hold: Hold,
    /// Its key going up releases it.
    keyed: bool,
    /// The count of notes before it: the lowest is the oldest.
    order: u64,
    amplitude: EnvelopeState,
    tone: T,
}

/// The voices and the notes of one instrument.
struct Player<T> {
    voices: Vec<Voice<T>>,
    /// By `on`.
    arrangement: Vec<Scheduled>,
    channel: Option<u8>,
    /// Semitones.
    bend: f32,
    started: u64,
}

impl<T: Copy> Player<T> {
    fn new(voices: u8, tone: T, arrangement: Vec<Scheduled>, channel: Option<u8>) -> Player<T> {
        let silent = Voice {
            key: 0,
            velocity: 0.0,
            hold: Hold::Released,
            keyed: true,
            order: 0,
            amplitude: EnvelopeState::default(),
            tone,
        };
        Player {
            voices: vec![silent; usize::from(voices)],
            arrangement,
            channel,
            bend: 0.0,
            started: 0,
        }
    }

    /// The notes `old` was sounding, as many as there are voices for.
    fn adopt(&mut self, old: &Player<T>) {
        for (v, o) in self.voices.iter_mut().zip(&old.voices) {
            *v = *o;
        }
        self.bend = old.bend;
        self.started = old.started;
    }

    /// Give `key` the voice silent, else released, else held the longest.
    fn start(
        &mut self,
        key: u8,
        velocity: f32,
        hold: Hold,
        begin: &mut impl FnMut(&mut T, u8, f32) -> Begun,
    ) {
        let free = self.voices.iter_mut().min_by_key(|v| {
            let rank = match (v.amplitude.is_idle(), v.amplitude.is_released()) {
                (true, _) => 0,
                (false, true) => 1,
                (false, false) => 2,
            };
            (rank, v.order)
        });
        let Some(v) = free else { return };
        v.keyed = match begin(&mut v.tone, key, velocity) {
            Begun::Nothing => return,
            Begun::Keyed => true,
            Begun::Free => false,
        };
        v.key = key;
        v.velocity = velocity;
        v.hold = hold;
        v.order = self.started;
        v.amplitude.start();
        self.started += 1;
    }

    fn release(&mut self, which: impl Fn(&Voice<T>) -> bool) {
        for v in self.voices.iter_mut().filter(|v| which(v)) {
            v.hold = Hold::Released;
            if v.keyed {
                v.amplitude.release();
            }
        }
    }

    /// Play the slice: each note starts and ends on its own frame. `begin`
    /// readies a voice's sound for a key and velocity; `render` adds a voice's sound over a range of frames, at the
    /// bend.
    fn run(
        &mut self,
        slice: &Slice,
        mut begin: impl FnMut(&mut T, u8, f32) -> Begun,
        mut render: impl FnMut(&mut Voice<T>, f32, Range<usize>),
    ) {
        if slice.jumped || !slice.playing {
            self.release(|v| matches!(v.hold, Hold::Until(_)));
        }
        let mut i = 0;
        while i < slice.len {
            let now = slice.at + i as i64;
            let mut next = slice.len;
            self.release(|v| matches!(v.hold, Hold::Until(off) if off <= now));
            if slice.playing {
                let first = self.arrangement.partition_point(|n| n.on < now);
                let mut k = first;
                while let Some(note) = self.arrangement.get(k).copied() {
                    if note.on > now {
                        next = next.min(i + (note.on - now).min(SLICE as i64) as usize);
                        break;
                    }
                    self.start(note.key, note.velocity, Hold::Until(note.off), &mut begin);
                    k += 1;
                }
            }
            if let Some(channel) = self.channel {
                for e in slice.events.iter().filter(|e| e.channel == channel) {
                    let at = (e.at as usize).wrapping_sub(slice.offset);
                    if at > i && at < next {
                        next = at;
                    }
                    if at != i {
                        continue;
                    }
                    // A velocity or a bend out of range is not played: the
                    // audio thread cannot refuse it, and it would stay in the
                    // voices.
                    match e.kind {
                        EventKind::NoteOn { key, velocity }
                            if velocity > 0.0 && velocity <= 1.0 =>
                        {
                            self.start(key, velocity, Hold::Live, &mut begin)
                        }
                        EventKind::NoteOff { key } => {
                            self.release(|v| v.hold == Hold::Live && v.key == key)
                        }
                        EventKind::Bend { semitones } if semitones.is_finite() => {
                            self.bend = semitones
                        }
                        EventKind::NoteOn { .. } | EventKind::Bend { .. } => {}
                        EventKind::AllOff => self.release(|v| v.hold == Hold::Live),
                    }
                }
            }
            for v in &self.voices {
                if let Hold::Until(off) = v.hold
                    && off > now
                {
                    next = next.min(i + (off - now).min(SLICE as i64) as usize);
                }
            }
            let bend = self.bend;
            for v in self.voices.iter_mut().filter(|v| !v.amplitude.is_idle()) {
                render(v, bend, i..next);
            }
            i = next;
        }
    }
}

/// The most oscillators a voice runs.
const OSCILLATORS: usize = 8;

#[derive(Clone, Copy)]
struct SynthTone {
    phases: [f32; OSCILLATORS],
    filter: Svf,
    envelope: EnvelopeState,
    noise: Noise,
}

pub(crate) struct SynthState {
    unit: Synth,
    player: Player<SynthTone>,
    lfo_phase: f32,
    lfo_noise: Noise,
}

impl SynthState {
    pub(crate) fn new(unit: Synth, arrangement: Vec<Scheduled>) -> SynthState {
        let tone = SynthTone {
            phases: [0.0; OSCILLATORS],
            filter: Svf::default(),
            envelope: EnvelopeState::default(),
            noise: Noise::new(unit.seed),
        };
        let mut player = Player::new(unit.voices, tone, arrangement, unit.notes.channel);
        for (k, v) in player.voices.iter_mut().enumerate() {
            v.tone.noise = Noise::new(unit.seed.wrapping_add((k as u32 + 1) * 2));
        }
        SynthState {
            lfo_noise: Noise::new(unit.seed),
            player,
            unit,
            lfo_phase: 0.0,
        }
    }

    pub(crate) fn adopt(&mut self, old: &SynthState) {
        self.player.adopt(&old.player);
        self.lfo_phase = old.lfo_phase;
        self.lfo_noise = old.lfo_noise;
    }

    /// `knobs` in the order [`crate::Unit::knobs`] gives a synth's.
    pub(crate) fn run(&mut self, slice: &Slice, knobs: &[Ramp], out: &mut [f32]) {
        let [
            gain,
            cutoff,
            resonance,
            opening,
            lfo_rate,
            lfo_pitch,
            lfo_filter,
            lfo_level,
        ] = knobs
        else {
            return;
        };
        let (unit, rate) = (&self.unit, slice.rate);
        let mut lfo = [0.0f32; SLICE];
        for (i, v) in lfo[..slice.len].iter_mut().enumerate() {
            let step = lfo_rate.at(i, slice.len) / rate;
            *v = unit.lfo.wave.at(self.lfo_phase, step, &mut self.lfo_noise);
            self.lfo_phase = (self.lfo_phase + step).fract();
        }
        let amplitude_steps = unit.amplitude.steps(rate);
        let filter_steps = unit.filter_envelope.steps(rate);
        self.player.run(
            slice,
            |tone, _, _| {
                // The phases run on, so a voice taken over does not click.
                tone.envelope.start();
                Begun::Keyed
            },
            |v, bend, frames| {
                let key = f32::from(v.key) - 69.0;
                let tracked = key / 12.0 * unit.filter.key_track;
                for i in frames {
                    if v.amplitude.is_released() {
                        v.tone.envelope.release();
                    }
                    let amplitude = v.amplitude.next(&amplitude_steps) * v.velocity;
                    let open = v.tone.envelope.next(&filter_steps);
                    let pitch = key + bend + lfo[i] * lfo_pitch.at(i, slice.len);
                    let mut x = 0.0;
                    for (o, phase) in unit.oscillators.iter().zip(&mut v.tone.phases) {
                        let hz = 440.0 * ((pitch + o.semitones) / 12.0).exp2();
                        let step = (hz / rate).min(0.49);
                        x += o.level * o.wave.at(*phase, step, &mut v.tone.noise);
                        *phase = (*phase + step).fract();
                    }
                    let octaves = tracked
                        + open * opening.at(i, slice.len)
                        + lfo[i] * lfo_filter.at(i, slice.len);
                    let y = v.tone.filter.next(
                        unit.filter.kind,
                        cutoff.at(i, slice.len) * octaves.exp2(),
                        resonance.at(i, slice.len),
                        rate,
                        x,
                    );
                    let level = 1.0 + lfo[i] * lfo_level.at(i, slice.len);
                    let y = y * amplitude * level * gain.at(i, slice.len);
                    for c in 0..slice.channels {
                        out[c * SLICE + i] += y;
                    }
                }
            },
        );
    }
}

/// Where a voice is in its sample.
#[derive(Clone, Copy)]
struct SampleTone {
    zone: usize,
    /// Frames of the sample.
    at: f64,
}

pub(crate) struct SamplerState {
    unit: Sampler,
    /// One a zone.
    samples: Vec<Arc<Pcm>>,
    player: Player<SampleTone>,
}

/// The cubic through four samples a frame apart, `t` past the second
/// (Catmull and Rom, 1974).
#[inline]
fn cubic(s: [f32; 4], t: f32) -> f32 {
    let a = 0.5 * (s[3] - s[0]) + 1.5 * (s[1] - s[2]);
    let b = s[0] - 2.5 * s[1] + 2.0 * s[2] - 0.5 * s[3];
    let c = 0.5 * (s[2] - s[0]);
    ((a * t + b) * t + c) * t + s[1]
}

impl SamplerState {
    pub(crate) fn new(
        unit: Sampler,
        samples: Vec<Arc<Pcm>>,
        arrangement: Vec<Scheduled>,
    ) -> SamplerState {
        let tone = SampleTone { zone: 0, at: 0.0 };
        SamplerState {
            player: Player::new(unit.voices, tone, arrangement, unit.notes.channel),
            samples,
            unit,
        }
    }

    /// The voices of `old`; they are not taken when its zones are others.
    pub(crate) fn adopt(&mut self, old: &SamplerState) {
        if self.unit.zones == old.unit.zones {
            self.player.adopt(&old.player);
        }
    }

    pub(crate) fn run(&mut self, slice: &Slice, knobs: &[Ramp], out: &mut [f32]) {
        let [gain] = knobs else { return };
        let (unit, samples) = (&self.unit, &self.samples);
        let steps = unit.amplitude.steps(slice.rate);
        self.player.run(
            slice,
            |tone, key, velocity| {
                let zone = unit.zones.iter().position(|z| {
                    (z.low_key..=z.high_key).contains(&key)
                        && (z.low_velocity..=z.high_velocity).contains(&velocity)
                });
                let Some(zone) = zone else {
                    return Begun::Nothing;
                };
                *tone = SampleTone { zone, at: 0.0 };
                match unit.zones[zone].play {
                    ZonePlay::OneShot => Begun::Free,
                    ZonePlay::Held | ZonePlay::Loop { .. } => Begun::Keyed,
                }
            },
            |v, bend, frames| {
                let zone = &unit.zones[v.tone.zone];
                let pcm = &samples[v.tone.zone];
                let (held, channels) = (pcm.frames() as i64, usize::from(pcm.channels));
                let semitones = f64::from(f32::from(v.key) - f32::from(zone.root_key) + bend);
                let step = f64::from(pcm.rate) / f64::from(slice.rate) * (semitones / 12.0).exp2();
                for i in frames {
                    let level = v.amplitude.next(&steps);
                    let whole = v.tone.at.floor();
                    if whole as i64 >= held {
                        v.amplitude = EnvelopeState::default();
                        return;
                    }
                    let frame = |back: i64| match zone.play {
                        ZonePlay::OneShot | ZonePlay::Held => back,
                        ZonePlay::Loop { start, end } if back >= i64::from(end) => {
                            back - i64::from(end - start)
                        }
                        ZonePlay::Loop { .. } => back,
                    };
                    let level = level * v.velocity * zone.gain * gain.at(i, slice.len);
                    let t = (v.tone.at - whole) as f32;
                    for c in 0..slice.channels {
                        let c_in = c.min(channels - 1);
                        let near = [-1, 0, 1, 2].map(|d| {
                            let f = frame(whole as i64 + d);
                            if (0..held).contains(&f) {
                                pcm.samples[f as usize * channels + c_in]
                            } else {
                                0.0
                            }
                        });
                        out[c * SLICE + i] += level * cubic(near, t);
                    }
                    v.tone.at += step;
                    if let ZonePlay::Loop { start, end } = zone.play {
                        let length = f64::from(end - start);
                        if v.tone.at >= f64::from(end) {
                            v.tone.at -=
                                length * ((v.tone.at - f64::from(end)) / length).floor() + length;
                        }
                    }
                }
            },
        );
    }
}
