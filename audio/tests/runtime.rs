//! The runtime against closed forms: what a patch must sound like, that the
//! host's block length changes nothing, and that nothing clicks.

use std::collections::HashMap;
use std::sync::Arc;

use pixl_audio::dsp::{Band, Envelope, FilterKind, Noise, Wave};
use pixl_audio::unit::{
    Clip, ClipPitch, DelayTime, FadeShape, Lfo, Oscillator, Shape, Synth, VoiceFilter,
};
use pixl_audio::*;

const RATE: u32 = 48_000;

const CONFIG: Config = Config {
    rate: RATE,
    channels: 2,
    block: 64,
    max_samples: 1 << 24,
};

fn tempo() -> TempoMap {
    TempoMap {
        changes: vec![TempoChange {
            beat: 0.0,
            bpm: 120.0,
        }],
    }
}

fn node(id: u128, unit: Unit, inputs: &[(&str, u128)]) -> PatchNode {
    PatchNode {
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
    }
}

/// `nodes`, the last one heard.
fn patch(nodes: Vec<PatchNode>) -> Patch {
    Patch {
        output: nodes.last().unwrap().id,
        nodes,
        tempo: tempo(),
    }
}

/// A mono source "step": 1 from its first frame on.
fn samples() -> Samples {
    let step = Pcm {
        rate: RATE,
        channels: 1,
        samples: vec![1.0; 4800],
    };
    HashMap::from([("step".to_string(), Arc::new(step))])
}

fn compile(p: &Patch) -> Result<Box<Program>, AudioError> {
    Program::compile(p, CONFIG, &samples(), &mut |_| None, &|| false).map(Box::new)
}

/// The left channel of the first `frames`.
fn left(p: &Patch, frames: u64) -> Vec<f32> {
    let pcm = Runtime::bounce(compile(p).unwrap(), 0, frames, || false)
        .unwrap()
        .unwrap();
    pcm.samples.iter().step_by(2).copied().collect()
}

fn step_clip() -> PatchNode {
    node(
        1,
        Unit::Clips {
            clips: vec![Clip {
                sample: "step".into(),
                start: 0.0,
                duration: 0.1,
                offset: 0.0,
                speed: Speed::Constant(1.0),
                pitch: ClipPitch::Follows,
                gain: 0.5,
                fade_in: 0.0,
                fade_out: 0.0,
                fade_shape: FadeShape::Linear,
            }],
        },
        &[],
    )
}

fn synth(channel: Option<u8>) -> Unit {
    let envelope = Envelope {
        attack: 0.002,
        decay: 0.1,
        sustain: 0.7,
        release: 0.05,
    };
    Unit::Synth(Synth {
        notes: NoteInput {
            channel,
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
        },
        voices: 4,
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
    })
}

/// Every effect in one chain, with a loop round a delay.
fn rack() -> Patch {
    let audio = |from| [("audio", from)];
    patch(vec![
        node(1, synth(Some(0)), &[]),
        node(2, Unit::Feedback, &audio(4)),
        node(
            3,
            Unit::Mix {
                gains: vec![1.0, 0.3],
            },
            &[("inputs", 1), ("inputs", 2)],
        ),
        node(
            4,
            Unit::Filter {
                kind: FilterKind::HighPass,
                cutoff_hz: 100.0,
                resonance: 0.2,
            },
            &audio(3),
        ),
        node(
            5,
            Unit::Eq {
                bands: vec![Band::Peaking {
                    fc_hz: 800.0,
                    gain_db: 4.0,
                    q: 1.0,
                }],
            },
            &audio(4),
        ),
        node(
            6,
            Unit::Distortion {
                shape: Shape::Soft,
                drive_db: 6.0,
                output_db: -3.0,
                mix: 0.8,
            },
            &audio(5),
        ),
        node(
            7,
            Unit::Chorus {
                voices: 3,
                rate_hz: 0.8,
                depth: 0.004,
                delay: 0.012,
                mix: 0.4,
            },
            &audio(6),
        ),
        node(
            8,
            Unit::Delay {
                time: DelayTime::Beats(0.75),
                feedback: 0.4,
                damping: 0.3,
                mix: 0.3,
            },
            &audio(7),
        ),
        node(
            9,
            Unit::Reverb {
                size: 1.0,
                decay: 1.2,
                damping: 0.4,
                predelay: 0.01,
                mix: 0.25,
            },
            &audio(8),
        ),
        node(
            10,
            Unit::Compressor {
                threshold_db: -20.0,
                ratio: 4.0,
                knee_db: 6.0,
                attack: 0.005,
                release: 0.1,
                makeup_db: 3.0,
                window: 0.01,
            },
            &[("audio", 9), ("sidechain", 1)],
        ),
        node(
            11,
            Unit::Gate {
                threshold_db: -80.0,
                hysteresis_db: 6.0,
                attack: 0.001,
                hold: 0.05,
                release: 0.1,
            },
            &audio(10),
        ),
        node(12, Unit::Pan { pan: -0.3 }, &audio(11)),
        node(
            13,
            Unit::Limiter {
                ceiling_db: -1.0,
                lookahead: 0.002,
                release: 0.1,
            },
            &audio(12),
        ),
    ])
}

#[test]
fn a_clip_through_a_gain_line_is_the_line() {
    let mut gain = node(2, Unit::Gain { gain: 1.0 }, &[("audio", 1)]);
    // 0 to 2 over a hundredth of a second, a jump to 0.25, held.
    gain.automation.push(Automation {
        path: "/Gain/gain".into(),
        lane: Lane {
            points: [(0.0, 0.0, false), (0.01, 2.0, true), (0.02, 0.25, true)]
                .map(|(at, value, hold)| LanePoint { at, value, hold })
                .to_vec(),
        },
    });
    let y = left(&patch(vec![step_clip(), gain]), 4900);
    for (i, y) in y.iter().enumerate() {
        let gain = match i {
            0..480 => 2.0 * i as f32 / 480.0,
            480..960 => 2.0,
            960..4800 => 0.25,
            _ => 0.0,
        };
        assert!((y - 0.5 * gain).abs() < 1e-6, "frame {i}: {y}");
    }
}

/// A path through a look-ahead limiter meets one that has none: the sum is
/// twice the clip on every frame, from the first.
#[test]
fn parallel_paths_are_held_back_to_meet() {
    let limiter = Unit::Limiter {
        ceiling_db: 0.0,
        lookahead: 0.003,
        release: 0.1,
    };
    let p = patch(vec![
        step_clip(),
        node(2, limiter, &[("audio", 1)]),
        node(
            3,
            Unit::Mix {
                gains: vec![1.0, 1.0],
            },
            &[("inputs", 1), ("inputs", 2)],
        ),
    ]);
    assert_eq!(compile(&p).unwrap().latency(), 144);
    let y = left(&p, 4800);
    assert!(y.iter().all(|y| *y == 1.0));
}

#[test]
fn a_feedback_loop_comes_back_one_block_later() {
    let p = patch(vec![
        step_clip(),
        node(2, Unit::Feedback, &[("audio", 3)]),
        node(
            3,
            Unit::Mix {
                gains: vec![1.0, 0.5],
            },
            &[("inputs", 1), ("inputs", 2)],
        ),
    ]);
    // 0.5 (1 + 1/2 + 1/4 …), a term a block of 64.
    for (i, y) in left(&p, 640).iter().enumerate() {
        let terms = i as i32 / 64 + 1;
        assert!(
            (y - (1.0 - 0.5f32.powi(terms))).abs() < 1e-6,
            "frame {i}: {y}"
        );
    }
}

#[test]
fn a_limiter_lets_nothing_past_its_ceiling() {
    let mut loud = step_clip();
    if let Unit::Clips { clips } = &mut loud.unit {
        clips[0].gain = 4.0;
        clips[0].start = 0.02;
    }
    let limiter = Unit::Limiter {
        ceiling_db: -6.0,
        lookahead: 0.005,
        release: 0.05,
    };
    let y = left(&patch(vec![loud, node(2, limiter, &[("audio", 1)])]), 9600);
    let ceiling = 10f32.powf(-6.0 / 20.0);
    assert!(y.iter().all(|y| *y <= ceiling));
    assert!((y[2000] - ceiling).abs() < 1e-4);
}

/// The whole rack, played in blocks of several lengths with a live note, a
/// loop and a seek at the same places, sounds the same bit for bit.
#[test]
fn the_hosts_block_length_changes_no_sample() {
    let play = |block: usize| {
        let mut r = Runtime::new(compile(&rack()).unwrap());
        assert!(r.set_loop(Some(LoopRange {
            start: 0,
            end: 9000,
        })));
        r.play();
        let mut out = Vec::new();
        for first in (0..19_200).step_by(block) {
            let events: Vec<Event> = [
                (
                    1000,
                    EventKind::NoteOn {
                        key: 64,
                        velocity: 0.8,
                    },
                ),
                (1000, EventKind::Bend { semitones: 1.5 }),
                (7000, EventKind::NoteOff { key: 64 }),
            ]
            .into_iter()
            .filter(|(at, _)| (first..first + block).contains(at))
            .map(|(at, kind)| Event {
                at: (at - first) as u32,
                channel: 0,
                kind,
            })
            .collect();
            let mut y = vec![0.0f32; block * 2];
            assert_eq!(r.process(&[], 0, &events, &mut y).replaced, 0);
            out.extend(y.iter().map(|y| y.to_bits()));
        }
        out
    };
    let whole = play(19_200);
    assert!(whole.iter().any(|y| *y != 0));
    for block in [32, 64, 480, 960] {
        assert!(play(block) == whole, "blocks of {block}");
    }
}

/// Swapping a program for its equal leaves the sound as it was; for one with
/// another gain, the level moves by a line and never jumps.
#[test]
fn a_swap_keeps_the_state_and_fades() {
    let mut quiet = rack();
    if let Unit::Pan { pan } = &mut quiet.nodes[11].unit {
        *pan = 1.0;
    }
    let run = |next: Option<&Patch>| {
        let mut r = Runtime::new(compile(&rack()).unwrap());
        r.play();
        let mut y = vec![0.0f32; 9600];
        r.process(&[], 0, &[], &mut y[..4800]);
        if let Some(next) = next {
            let mut swap = || r.swap(compile(next).unwrap(), 1024, FadeShape::Linear);
            assert!(swap().is_ok());
            assert!(swap().is_err(), "still busy");
        }
        r.process(&[], 0, &[], &mut y[4800..]);
        assert_eq!(r.retired().is_some(), next.is_some());
        y
    };
    let plain = run(None);
    let same = run(Some(&rack()));
    let most = |a: &[f32]| a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let apart: Vec<f32> = plain.iter().zip(&same).map(|(a, b)| a - b).collect();
    assert!(most(&apart) < 1e-6, "{}", most(&apart));
    let moved = run(Some(&quiet));
    let steepest = |y: &[f32]| {
        y.as_chunks::<2>()
            .0
            .iter()
            .zip(y.as_chunks::<2>().0.iter().skip(1))
            .fold(0.0f32, |m, (a, b)| m.max((a[0] - b[0]).abs()))
    };
    assert!(steepest(&moved) <= steepest(&plain) * 1.5);
}

#[test]
fn a_patch_is_refused_by_the_field_to_change() {
    let gain = |inputs: &[(&str, u128)]| node(2, Unit::Gain { gain: 1.0 }, inputs);
    let mut moved = gain(&[("audio", 1)]);
    moved.automation.push(Automation {
        path: "/Gain/speed".into(),
        lane: Lane {
            points: vec![LanePoint {
                at: 0.0,
                value: 1.0,
                hold: true,
            }],
        },
    });
    let loops = |a, b| {
        vec![
            node(1, Unit::Gain { gain: 0.5 }, &[("audio", a)]),
            node(2, Unit::Gain { gain: 0.5 }, &[("audio", b)]),
        ]
    };
    let cases = [
        (
            "no such node",
            vec![gain(&[("audio", 7)])],
            "nodes[0].inputs[0].from",
        ),
        (
            "no such port",
            vec![step_clip(), gain(&[("in", 1)])],
            "nodes[1].inputs[0].port",
        ),
        ("nothing in", vec![gain(&[])], "nodes[0].inputs"),
        ("a loop", loops(2, 1), "nodes[0].inputs"),
        (
            "no such lane",
            vec![step_clip(), moved],
            "nodes[1].automation[0].path",
        ),
        (
            "too loud",
            vec![
                step_clip(),
                node(2, Unit::Gain { gain: 99.0 }, &[("audio", 1)]),
            ],
            "nodes[1].unit.Gain.gain",
        ),
        (
            "no plug-in",
            vec![node(1, Unit::Plugin { id: "x".into() }, &[])],
            "nodes[0].unit.Plugin.id",
        ),
    ];
    for (name, nodes, expected) in cases {
        match compile(&patch(nodes)) {
            Err(AudioError::Invalid { field, .. }) => assert_eq!(field, expected, "{name}"),
            Err(e) => panic!("{name}: {e}"),
            Ok(_) => panic!("{name}: compiled"),
        }
    }
}

/// A sine keeps its frequency when it is stretched, and moves by the interval
/// when it is shifted: zero crossings counted over the middle.
#[test]
fn time_and_pitch_move_apart() {
    let hz = 300.0;
    let sine = Pcm {
        rate: RATE,
        channels: 1,
        samples: (0..48_000)
            .map(|i| (std::f64::consts::TAU * hz * i as f64 / 48_000.0).sin() as f32)
            .collect(),
    };
    let measured = |pcm: &Pcm| {
        let n = pcm.samples.len();
        let middle = &pcm.samples[n / 4..3 * n / 4];
        let crossings = middle
            .array_windows()
            .filter(|&&[a, b]| a < 0.0 && b >= 0.0)
            .count();
        crossings as f64 * 48_000.0 / middle.len() as f64
    };
    for factor in [0.6, 1.0, 1.7] {
        let long = stretch::stretch(&sine, factor, &|| false).unwrap();
        assert_eq!(long.frames(), (48_000.0 * factor).round() as usize);
        assert!((measured(&long) - hz).abs() < 5.0, "× {factor}");
    }
    assert!(matches!(
        stretch::stretch(&sine, 1.7, &|| true),
        Err(AudioError::Stopped)
    ));
    let up = stretch::pitch_shift(&sine, 12.0, &|| false).unwrap();
    assert_eq!(up.frames(), 48_000);
    assert!((measured(&up) - 2.0 * hz).abs() < 8.0);
    let slow = resample::to_rate(&sine, 24_000).unwrap();
    assert_eq!(slow.frames(), 24_000);
    for i in 100..23_900 {
        let exact = (std::f64::consts::TAU * hz * i as f64 / 24_000.0).sin();
        assert!(
            (f64::from(slow.samples[i]) - exact).abs() < 1e-4,
            "frame {i}"
        );
    }
}

/// The same overlap-add written out plainly, a sample at a time with silence
/// outside the source: the windows at its ends are made as those inside it.
#[test]
fn a_stretch_reads_silence_past_both_ends_of_its_source() {
    let (rate, frames, hop, search) = (1000u32, 400usize, 20i64, 10i64);
    let mut noise = Noise::new(7);
    let source: Vec<f32> = (0..400).map(|_| noise.draw()).collect();
    let held = source.len() as i64 / 2;
    let sample = |k: i64, c: i64| {
        if (0..held).contains(&k) {
            source[(2 * k + c) as usize]
        } else {
            0.0
        }
    };
    let mono = |k: i64| f64::from((sample(k, 0) + sample(k, 1)) / 2.0);
    // Starts before the source and ends past it.
    let at = |o: f64| o * 0.8 - 50.0;
    let mut out = vec![0.0f64; frames * 2];
    let mut last: Option<i64> = None;
    for m in 0..=frames.div_ceil(hop as usize) {
        let middle = m as i64 * hop;
        let ideal = at(middle as f64).round() as i64;
        let from = last.map_or(ideal, |last| {
            let likeness = |shift: i64| {
                let (mut dot, mut energy) = (0.0f64, 1e-9f64);
                for i in -hop..0 {
                    let (a, b) = (mono(last + hop + i), mono(ideal + shift + i));
                    dot += a * b;
                    energy += b * b;
                }
                dot / energy.sqrt()
            };
            let mut best = (likeness(0), 0);
            for shift in (1..=search).flat_map(|d| [-d, d]) {
                let l = likeness(shift);
                if l > best.0 {
                    best = (l, shift);
                }
            }
            ideal + best.1
        });
        for i in 0..2 * hop {
            let o = middle + i - hop;
            if (0..frames as i64).contains(&o) {
                let w = 0.5 - 0.5 * (std::f64::consts::PI * i as f64 / hop as f64).cos();
                for c in 0..2 {
                    let s = from + i - hop;
                    if (0..held).contains(&s) {
                        out[(2 * o + c) as usize] += w * f64::from(sample(s, c));
                    }
                }
            }
        }
        last = Some(from);
    }
    let made = stretch::stretch_to(&source, 2, rate, frames, at, &|| false).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let plain: Vec<f32> = out.iter().map(|v| *v as f32).collect();
    assert_eq!(bits(&made), bits(&plain));
}
