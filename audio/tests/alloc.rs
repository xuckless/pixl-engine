//! The audio thread's calls allocate nothing and free nothing. A binary of its
//! own: the allocator it counts with is the whole process's.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pixl_audio::dsp::{Band, Envelope, FilterKind, Wave};
use pixl_audio::unit::{
    Clip, ClipPitch, DelayTime, FadeShape, Lfo, Oscillator, Sampler, Shape, Synth, VoiceFilter,
    Zone, ZonePlay,
};
use pixl_audio::*;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
}
static CALLS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

impl Counting {
    fn count() {
        if ARMED.try_with(Cell::get).unwrap_or(false) {
            CALLS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

// SAFETY: every call is passed to the system's allocator as it came; counting
// touches an atomic and a const thread local, neither of which allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Counting::count();
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        Counting::count();
        // SAFETY: `at` came from `System` with this layout.
        unsafe { System.dealloc(at, layout) }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        Counting::count();
        // SAFETY: as `dealloc`, and the size is the caller's to hold.
        unsafe { System.realloc(at, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// A plug-in that does nothing.
struct Wire;

impl AudioPlugin for Wire {
    fn latency(&self) -> usize {
        16
    }

    fn parameters(&self) -> Vec<(String, f32, f32, f32)> {
        vec![("amount".into(), 0.5, 0.0, 1.0)]
    }

    fn process(&mut self, _block: &mut PluginBlock) {}
}

/// Every kind of unit, one after another, with a loop.
fn patch() -> Patch {
    let notes = NoteInput {
        channel: Some(0),
        patterns: vec![Pattern {
            length: 1.0,
            kind: PatternKind::Steps {
                step: 0.25,
                gate: 0.5,
                rows: vec![StepRow {
                    key: 57,
                    velocities: vec![1.0, 0.0, 0.6, 0.0],
                }],
            },
        }],
        placements: vec![Placement {
            pattern: 0,
            at: 0.0,
            length: 4.0,
        }],
    };
    let envelope = Envelope {
        attack: 0.002,
        decay: 0.1,
        sustain: 0.7,
        release: 0.05,
    };
    let synth = Unit::Synth(Synth {
        notes: notes.clone(),
        voices: 2,
        oscillators: vec![Oscillator {
            wave: Wave::Saw,
            semitones: 0.0,
            level: 0.5,
        }],
        filter: VoiceFilter {
            kind: FilterKind::LowPass,
            cutoff_hz: 2000.0,
            resonance: 0.3,
            envelope_octaves: 1.0,
            key_track: 0.0,
        },
        amplitude: envelope,
        filter_envelope: envelope,
        lfo: Lfo {
            wave: Wave::Sine,
            rate_hz: 3.0,
            pitch_semitones: 0.1,
            filter_octaves: 0.2,
            level: 0.1,
        },
        gain: 0.8,
        seed: 9,
    });
    let sampler = Unit::Sampler(Sampler {
        notes,
        voices: 2,
        zones: vec![Zone {
            sample: "x".into(),
            root_key: 57,
            low_key: 0,
            high_key: 127,
            low_velocity: 0.0,
            high_velocity: 1.0,
            play: ZonePlay::Loop {
                start: 10,
                end: 900,
            },
            gain: 1.0,
        }],
        amplitude: envelope,
        gain: 0.5,
    });
    let clips = Unit::Clips {
        clips: vec![Clip {
            sample: "x".into(),
            start: 0.0,
            duration: 0.1,
            offset: 0.0,
            speed: Speed::Constant(1.0),
            pitch: ClipPitch::Follows,
            gain: 0.5,
            fade_in: 0.01,
            fade_out: 0.01,
            fade_shape: FadeShape::EqualPower,
        }],
    };
    let chain = [
        Unit::Filter {
            kind: FilterKind::HighPass,
            cutoff_hz: 100.0,
            resonance: 0.2,
        },
        Unit::Eq {
            bands: vec![Band::Peaking {
                fc_hz: 800.0,
                gain_db: 4.0,
                q: 1.0,
            }],
        },
        Unit::Distortion {
            shape: Shape::Soft,
            drive_db: 6.0,
            output_db: -3.0,
            mix: 0.8,
        },
        Unit::Chorus {
            voices: 3,
            rate_hz: 0.8,
            depth: 0.004,
            delay: 0.012,
            mix: 0.4,
        },
        Unit::Delay {
            time: DelayTime::Beats(0.75),
            feedback: 0.4,
            damping: 0.3,
            mix: 0.3,
        },
        Unit::Reverb {
            size: 1.0,
            decay: 1.2,
            damping: 0.4,
            predelay: 0.01,
            mix: 0.25,
        },
        Unit::Compressor {
            threshold_db: -20.0,
            ratio: 4.0,
            knee_db: 6.0,
            attack: 0.005,
            release: 0.1,
            makeup_db: 3.0,
            window: 0.01,
        },
        Unit::Gate {
            threshold_db: -80.0,
            hysteresis_db: 6.0,
            attack: 0.001,
            hold: 0.05,
            release: 0.1,
        },
        Unit::Gain { gain: 0.9 },
        Unit::Pan { pan: -0.3 },
        Unit::Limiter {
            ceiling_db: -1.0,
            lookahead: 0.002,
            release: 0.1,
        },
        Unit::Plugin { id: "wire".into() },
    ];
    let node = |id, unit, inputs: &[(&str, u128)]| PatchNode {
        id,
        unit,
        inputs: inputs
            .iter()
            .map(|(port, from)| Edge {
                port: (*port).into(),
                from: *from,
            })
            .collect(),
        automation: Vec::new(),
    };
    let mut nodes = vec![
        node(1, synth, &[]),
        node(2, sampler, &[]),
        node(3, clips, &[]),
        node(4, Unit::Input { first: 0 }, &[]),
        node(5, Unit::Feedback, &[("audio", 6)]),
        node(
            6,
            Unit::Mix {
                gains: vec![1.0, 1.0, 1.0, 1.0, 0.3],
            },
            &[
                ("inputs", 1),
                ("inputs", 2),
                ("inputs", 3),
                ("inputs", 4),
                ("inputs", 5),
            ],
        ),
    ];
    for unit in chain {
        let last = nodes.len() as u128;
        let port = unit.ports()[0].name;
        nodes.push(node(last + 1, unit, &[(port, last)]));
    }
    Patch {
        output: nodes.len() as u128,
        nodes,
        tempo: TempoMap {
            changes: vec![TempoChange {
                beat: 0.0,
                bpm: 120.0,
            }],
        },
    }
}

#[test]
fn playing_allocates_nothing() {
    let config = Config {
        rate: 48_000,
        channels: 2,
        block: 64,
        max_samples: 1 << 22,
    };
    let samples = HashMap::from([(
        "x".to_string(),
        Arc::new(Pcm {
            rate: 48_000,
            channels: 1,
            samples: vec![0.25; 1000],
        }),
    )]);
    let compile = || {
        let plugin = &mut |_: &str| Some(Box::new(Wire) as Box<dyn AudioPlugin>);
        Box::new(Program::compile(&patch(), config, &samples, plugin, &|| false).unwrap())
    };
    let mut r = Runtime::new(compile());
    let next = compile();
    let event = |at, kind| Event {
        at,
        channel: 0,
        kind,
    };
    let events = [
        event(
            0,
            EventKind::NoteOn {
                key: 64,
                velocity: 0.8,
            },
        ),
        event(100, EventKind::Bend { semitones: 1.0 }),
        event(200, EventKind::NoteOff { key: 64 }),
        event(300, EventKind::AllOff),
    ];
    let input = vec![0.1f32; 1024];
    let mut output = vec![0.0f32; 1024];

    ARMED.with(|a| a.set(true));
    r.play();
    r.process(&input, 2, &events, &mut output);
    let looped = r.set_loop(Some(LoopRange { start: 0, end: 700 }));
    r.process(&input, 2, &[], &mut output);
    r.process(&input, 2, &[], &mut output);
    r.seek(100);
    r.stop();
    r.process(&input, 2, &[], &mut output);
    r.play();
    let swapped = r.swap(next, 256, FadeShape::EqualPower).is_ok();
    r.process(&input, 2, &[], &mut output);
    let retired = r.retired();
    ARMED.with(|a| a.set(false));

    assert!(looped && swapped && retired.is_some());
    assert_eq!(CALLS.load(Ordering::Relaxed), 0);
}
