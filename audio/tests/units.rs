//! Each unit's values against a closed form, and what it does with a sample,
//! a note or a tempo that is out of the ordinary.

use std::collections::HashMap;
use std::sync::Arc;

use pixl_audio::dsp::{Band, Envelope, EnvelopeState, FilterKind, Wave};
use pixl_audio::unit::{
    Clip, ClipPitch, DelayTime, FadeShape, Lfo, Oscillator, Sampler, Shape, Synth, VoiceFilter,
    Zone, ZonePlay,
};
use pixl_audio::*;

const RATE: u32 = 48_000;

const CONFIG: Config = Config {
    rate: RATE,
    channels: 2,
    block: 64,
    max_samples: 1 << 22,
};

fn node(id: u128, unit: Unit, from: Option<u128>) -> PatchNode {
    PatchNode {
        id,
        inputs: from
            .map(|from| Edge {
                port: unit.ports()[0].name.into(),
                from,
            })
            .into_iter()
            .collect(),
        unit,
        automation: Vec::new(),
    }
}

/// `source` through `unit`, at 120 bpm.
fn chain(source: Unit, unit: Unit) -> Patch {
    Patch {
        nodes: vec![node(1, source, None), node(2, unit, Some(1))],
        output: 2,
        tempo: TempoMap {
            changes: vec![TempoChange {
                beat: 0.0,
                bpm: 120.0,
            }],
        },
    }
}

fn pcm(samples: Vec<f32>) -> Arc<Pcm> {
    Arc::new(Pcm {
        rate: RATE,
        channels: 1,
        samples,
    })
}

fn runtime(p: &Patch, samples: &Samples) -> Runtime {
    let program = Program::compile(p, CONFIG, samples, &mut |_| None, &|| false).unwrap();
    let mut r = Runtime::new(Box::new(program));
    r.play();
    r
}

/// The next `frames`, both channels.
fn play(r: &mut Runtime, events: &[Event], frames: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; frames * 2];
    assert_eq!(r.process(&[], 0, events, &mut y).replaced, 0);
    y
}

/// The sample "x", `frames` of it from frame 0, faded over `fade` frames at
/// each end by `shape`.
fn clips(frames: usize, fade: usize, shape: FadeShape) -> Unit {
    Unit::Clips {
        clips: vec![Clip {
            sample: "x".into(),
            start: 0.0,
            duration: frames as f64 / f64::from(RATE),
            offset: 0.0,
            speed: Speed::Constant(1.0),
            pitch: ClipPitch::Follows,
            gain: 1.0,
            fade_in: fade as f64 / f64::from(RATE),
            fade_out: fade as f64 / f64::from(RATE),
            fade_shape: shape,
        }],
    }
}

/// `signal`, a mono clip from frame 0, through `unit`: the left channel.
fn through(signal: Vec<f32>, unit: Unit) -> Vec<f32> {
    let frames = signal.len();
    let clips = clips(frames, 0, FadeShape::Linear);
    let samples = HashMap::from([("x".to_string(), pcm(signal))]);
    let y = play(&mut runtime(&chain(clips, unit), &samples), &[], frames);
    y.iter().step_by(2).copied().collect()
}

#[test]
fn a_constant_comes_out_of_each_unit_at_its_closed_form() {
    let db = |v: f64| 10f64.powf(v / 20.0);
    let compressor = Unit::Compressor {
        threshold_db: -20.0,
        ratio: 4.0,
        knee_db: 6.0,
        attack: 0.0,
        release: 0.0,
        makeup_db: 0.0,
        window: 0.0,
    };
    let shape = |shape| Unit::Distortion {
        shape,
        drive_db: 6.0,
        output_db: 0.0,
        mix: 1.0,
    };
    let angle = 0.25 * std::f64::consts::FRAC_PI_4 * 3.0;
    let cases = [
        // Under the knee, on the threshold (slope · (width/2)² / 2 width),
        // and 20 dB over it.
        ("compressor, under", compressor.clone(), 0.05, 0.05),
        (
            "compressor, knee",
            compressor.clone(),
            0.1,
            0.1 * db(-0.75 * 9.0 / 12.0),
        ),
        ("compressor, over", compressor, 1.0, db(-15.0)),
        ("soft", shape(Shape::Soft), 0.5, (0.5 * db(6.0)).tanh()),
        ("hard", shape(Shape::Hard), 0.75, 1.0),
        // Constant power at -0.25: √2 cos((p + 1)π/4) on the left.
        (
            "pan",
            Unit::Pan { pan: -0.25 },
            1.0,
            std::f64::consts::SQRT_2 * angle.cos(),
        ),
    ];
    for (name, unit, x, want) in cases {
        let y = through(vec![x; 256], unit);
        // The first frame is the distortion's start.
        for y in &y[1..] {
            assert!(
                (f64::from(*y) - want).abs() < 1e-5,
                "{name}: {y} for {want}"
            );
        }
    }
}

#[test]
fn a_filter_holds_its_analytic_gain_at_its_corner() {
    const HZ: f64 = 1000.0;
    let eq = |band| Unit::Eq { bands: vec![band] };
    // Resonance 0.75 is a damping of 2 (1 − r) = 0.5.
    let svf = |kind| Unit::Filter {
        kind,
        cutoff_hz: HZ as f32,
        resonance: 0.75,
    };
    let fc_hz = HZ as f32;
    let cases = [
        (
            "peak",
            eq(Band::Peaking {
                fc_hz,
                gain_db: 6.0,
                q: 1.0,
            }),
            10f64.powf(0.3),
        ),
        ("low-pass Q", eq(Band::LowPass { fc_hz, q: 2.0 }), 2.0),
        ("high-pass Q", eq(Band::HighPass { fc_hz, q: 2.0 }), 2.0),
        ("svf low", svf(FilterKind::LowPass), 2.0),
        ("svf high", svf(FilterKind::HighPass), 2.0),
        ("svf band", svf(FilterKind::BandPass), 1.0),
        ("svf notch", svf(FilterKind::Notch), 0.0),
    ];
    let sine: Vec<f32> = (0..4800)
        .map(|i| (0.25 * (std::f64::consts::TAU * HZ * i as f64 / 48_000.0).sin()) as f32)
        .collect();
    for (name, unit, want) in cases {
        let y = through(sine.clone(), unit);
        // Whole periods, long past the start.
        let power: f64 = y[2400..].iter().map(|v| f64::from(*v).powi(2)).sum();
        let gain = (2.0 * power / 2400.0).sqrt() / 0.25;
        assert!((gain - want).abs() < 2e-3, "{name}: {gain} for {want}");
    }
}

#[test]
fn delays_echo_on_their_frame() {
    let mut impulse = vec![0.0f32; 2000];
    impulse[0] = 1.0;
    let delay = Unit::Delay {
        time: DelayTime::Seconds(0.01),
        feedback: 0.5,
        damping: 0.0,
        mix: 1.0,
    };
    let y = through(impulse, delay);
    for (i, y) in y.iter().enumerate() {
        let want = match i {
            480 => 1.0,
            960 => 0.5,
            1440 => 0.25,
            1920 => 0.125,
            _ => 0.0,
        };
        assert!((y - want).abs() < 1e-6, "frame {i}: {y}");
    }

    let ramp: Vec<f32> = (0..2000).map(|i| i as f32 / 2000.0).collect();
    let chorus = Unit::Chorus {
        voices: 3,
        rate_hz: 1.0,
        depth: 0.0,
        delay: 0.01,
        mix: 1.0,
    };
    let y = through(ramp.clone(), chorus);
    for i in 481..2000 {
        assert!((y[i] - ramp[i - 480]).abs() < 1e-5, "frame {i}: {}", y[i]);
    }
}

#[test]
fn a_gate_opens_holds_through_its_hysteresis_and_closes() {
    let levels = [(100, 0.5), (100, 0.07), (200, 0.01)];
    let signal: Vec<f32> = levels
        .iter()
        .flat_map(|(n, v)| std::iter::repeat_n(*v, *n))
        .collect();
    let gate = Unit::Gate {
        threshold_db: -20.0,
        hysteresis_db: 6.0,
        attack: 0.0,
        // 48 frames.
        hold: 0.001,
        release: 0.0,
    };
    let y = through(signal.clone(), gate);
    assert_eq!(y[..240], signal[..240], "open, then held");
    assert!(y[260..].iter().all(|y| *y == 0.0), "closed");
}

/// A delay in beats is of the first tempo, whatever follows.
#[test]
fn a_delay_in_beats_keeps_the_first_tempo() {
    let delay = Unit::Delay {
        time: DelayTime::Beats(0.1),
        feedback: 0.0,
        damping: 0.0,
        mix: 1.0,
    };
    let mut p = chain(Unit::Input { first: 0 }, delay);
    p.tempo.changes = vec![
        TempoChange {
            beat: 0.0,
            bpm: 600.0,
        },
        TempoChange {
            beat: 0.01,
            bpm: 60.0,
        },
    ];
    let mut r = runtime(&p, &Samples::new());
    let mut x = vec![0.0f32; 1000];
    x[0] = 1.0;
    let mut y = vec![0.0f32; 2000];
    r.process(&x, 1, &[], &mut y);
    // 0.1 beats at 600 bpm: 0.01 s.
    let first = y.as_chunks::<2>().0.iter().position(|f| f[0] != 0.0);
    assert_eq!(first, Some(480));
}

#[test]
fn time_and_speed_are_their_integrals() {
    let tempo = TempoMap {
        changes: vec![
            TempoChange {
                beat: 0.0,
                bpm: 120.0,
            },
            TempoChange {
                beat: 4.0,
                bpm: 60.0,
            },
        ],
    };
    assert_eq!(tempo.seconds_at(6.0), 4.0);
    assert_eq!(tempo.beat_at(4.0), 6.0);
    assert_eq!(tempo.frame_at(6.0, RATE), 192_000);
    let ramp = Speed::Ramp(vec![
        SpeedPoint {
            at: 0.0,
            speed: 1.0,
        },
        SpeedPoint {
            at: 2.0,
            speed: 3.0,
        },
    ]);
    assert_eq!(ramp.passed(2.0), 4.0);
    assert_eq!(ramp.passed(3.0), 7.0);
}

#[test]
fn an_envelope_follows_its_times_and_ends_at_zero() {
    let shape = Envelope {
        attack: 0.01,
        decay: 0.01,
        sustain: 0.5,
        release: 0.01,
    };
    let rate = RATE as f32;
    let mut e = EnvelopeState::default();
    e.start();
    let after = |e: &mut EnvelopeState, shape: &Envelope, n: usize| {
        let steps = shape.steps(rate);
        (0..n).fold(e.level(), |_, _| e.next(&steps))
    };
    assert!((after(&mut e, &shape, 240) - 0.5).abs() < 1e-3);
    // The rest of the attack, then one time constant of the decay.
    let decayed = f64::from(after(&mut e, &shape, 240 + 480));
    assert!((decayed - (0.5 + 0.5 * (-1f64).exp())).abs() < 2e-3);
    let held = e.level();
    e.release();
    let released = after(&mut e, &shape, 480);
    assert!((released - held * (-1f32).exp()).abs() < 1e-4);

    // A decay to silence does not stop among the denormals.
    let pluck = Envelope {
        attack: 0.0,
        sustain: 0.0,
        ..shape
    };
    let mut e = EnvelopeState::default();
    e.start();
    assert_eq!(after(&mut e, &pluck, 48_000), 0.0);
}

fn held() -> Envelope {
    Envelope {
        attack: 0.0,
        decay: 0.0,
        sustain: 1.0,
        release: 0.0,
    }
}

#[test]
fn a_sampler_reads_its_sample_by_the_key() {
    let ramp: Vec<f32> = (0..1000).map(|i| i as f32 / 1000.0).collect();
    let samples = HashMap::from([("x".to_string(), pcm(ramp.clone()))]);
    type Case = (&'static str, u8, ZonePlay, fn(usize) -> usize);
    let cases: [Case; 3] = [
        ("at its root", 60, ZonePlay::Held, |i| i),
        ("an octave up", 72, ZonePlay::Held, |i| 2 * i),
        (
            "round its loop",
            60,
            ZonePlay::Loop {
                start: 100,
                end: 200,
            },
            |i| if i < 200 { i } else { 100 + (i - 100) % 100 },
        ),
    ];
    for (name, key, mode, read) in cases {
        let sampler = Unit::Sampler(Sampler {
            notes: NoteInput {
                channel: Some(0),
                patterns: Vec::new(),
                placements: Vec::new(),
            },
            voices: 1,
            zones: vec![Zone {
                sample: "x".into(),
                root_key: 60,
                low_key: 0,
                high_key: 127,
                low_velocity: 0.0,
                high_velocity: 1.0,
                play: mode,
                gain: 1.0,
            }],
            amplitude: held(),
            gain: 1.0,
        });
        let p = chain(sampler, Unit::Gain { gain: 1.0 });
        let on = Event {
            at: 0,
            channel: 0,
            kind: EventKind::NoteOn { key, velocity: 1.0 },
        };
        let y = play(&mut runtime(&p, &samples), &[on], 450);
        for (i, frame) in y.as_chunks::<2>().0.iter().enumerate() {
            assert!((frame[0] - ramp[read(i)]).abs() < 1e-6, "{name}, frame {i}");
        }
    }
}

/// One NaN and one infinity from the host are silence where they came in, and
/// no unit keeps them.
#[test]
fn a_sample_that_is_no_number_poisons_nothing() {
    // (unit, the least and the most its loudest sample may be afterwards)
    let cases = [
        (
            Unit::Delay {
                time: DelayTime::Seconds(0.01),
                feedback: 0.5,
                damping: 0.0,
                mix: 0.5,
            },
            0.1,
            2.0,
        ),
        (
            Unit::Eq {
                bands: vec![Band::Peaking {
                    fc_hz: 800.0,
                    gain_db: 4.0,
                    q: 1.0,
                }],
            },
            0.1,
            2.0,
        ),
        (
            Unit::Filter {
                kind: FilterKind::LowPass,
                cutoff_hz: 2000.0,
                resonance: 0.0,
            },
            0.1,
            2.0,
        ),
        (
            Unit::Reverb {
                size: 1.0,
                decay: 1.0,
                damping: 0.3,
                predelay: 0.0,
                mix: 0.5,
            },
            0.1,
            10.0,
        ),
        // Still compressing: its mean is a number.
        (
            Unit::Compressor {
                threshold_db: -40.0,
                ratio: 1000.0,
                knee_db: 0.0,
                attack: 0.0,
                release: 0.0,
                makeup_db: 0.0,
                window: 0.001,
            },
            0.001,
            0.1,
        ),
    ];
    for (unit, least, most) in cases {
        let name = unit.name();
        let mut r = runtime(&chain(Unit::Input { first: 0 }, unit), &Samples::new());
        let mut x = vec![0.5f32; 128];
        (x[10], x[12]) = (f32::NAN, f32::INFINITY);
        let mut y = vec![0.0f32; 128];
        assert_eq!(r.process(&x, 2, &[], &mut y).replaced, 2, "{name}");
        let x = vec![0.5f32; 9600];
        let mut y = vec![0.0f32; 9600];
        assert_eq!(r.process(&x, 2, &[], &mut y).replaced, 0, "{name}");
        let loudest = y[4800..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((least..most).contains(&loudest), "{name}: {loudest}");
    }
}

fn synth(patterns: Vec<Pattern>, placements: Vec<Placement>) -> Unit {
    Unit::Synth(Synth {
        notes: NoteInput {
            channel: Some(0),
            patterns,
            placements,
        },
        voices: 2,
        oscillators: vec![Oscillator {
            wave: Wave::Sine,
            semitones: 0.0,
            level: 0.5,
        }],
        filter: VoiceFilter {
            kind: FilterKind::LowPass,
            cutoff_hz: 8000.0,
            resonance: 0.0,
            envelope_octaves: 0.0,
            key_track: 0.0,
        },
        amplitude: held(),
        filter_envelope: held(),
        lfo: Lfo {
            wave: Wave::Sine,
            rate_hz: 0.0,
            pitch_semitones: 0.0,
            filter_octaves: 0.0,
            level: 0.0,
        },
        gain: 1.0,
        seed: 1,
    })
}

#[test]
fn an_event_that_is_no_number_is_not_played() {
    let event = |kind| Event {
        at: 0,
        channel: 0,
        kind,
    };
    let on = |velocity| event(EventKind::NoteOn { key: 69, velocity });
    let bend = |semitones| event(EventKind::Bend { semitones });
    let p = chain(synth(Vec::new(), Vec::new()), Unit::Gain { gain: 1.0 });
    let plain = play(&mut runtime(&p, &Samples::new()), &[on(1.0)], 256);
    assert!(plain.iter().any(|y| *y != 0.0));
    let cases = [
        ("velocity NaN", on(f32::NAN)),
        ("velocity past 1", on(2.0)),
        ("velocity 0", on(0.0)),
        ("bend NaN", bend(f32::NAN)),
        ("bend infinite", bend(f32::INFINITY)),
    ];
    for (name, bad) in cases {
        let y = play(&mut runtime(&p, &Samples::new()), &[bad, on(1.0)], 256);
        assert!(y == plain, "{name}");
    }
}

/// An arrangement that sounds nothing compiles at once however long it is
/// placed for.
#[test]
fn a_pattern_with_nothing_to_play_is_not_unrolled() {
    let placed = |kind| {
        let pattern = Pattern {
            length: 0.001,
            kind,
        };
        let placement = Placement {
            pattern: 0,
            at: 0.0,
            length: 1e9,
        };
        chain(
            synth(vec![pattern], vec![placement]),
            Unit::Gain { gain: 1.0 },
        )
    };
    let late = Note {
        beat: 1.0,
        length: 1.0,
        key: 60,
        velocity: 1.0,
    };
    let cases = [
        ("an empty roll", PatternKind::Roll { notes: Vec::new() }),
        (
            "silent steps",
            PatternKind::Steps {
                step: 0.001,
                gate: 1.0,
                rows: vec![StepRow {
                    key: 60,
                    velocities: vec![0.0; 4],
                }],
            },
        ),
        (
            "a note past the pattern's end",
            PatternKind::Roll { notes: vec![late] },
        ),
    ];
    for (name, kind) in cases {
        let y = play(&mut runtime(&placed(kind), &Samples::new()), &[], 64);
        assert!(y.iter().all(|y| *y == 0.0), "{name}");
    }
}

/// A clip's fades run as a line or as a quarter sine from each end, and a
/// swap fades one program into the next by the same two shapes.
#[test]
fn fades_and_swaps_run_by_their_stated_shape() {
    use std::f32::consts::FRAC_PI_2;
    const FRAMES: usize = 640;
    const FADE: usize = 160;
    const SWAP: usize = 256;
    let samples = HashMap::from([("x".to_string(), pcm(vec![1.0; FRAMES]))]);
    type Shape = fn(f32) -> f32;
    let shapes: [(FadeShape, Shape); 2] = [
        (FadeShape::Linear, |u| u),
        (FadeShape::EqualPower, |u| (u * FRAC_PI_2).sin()),
    ];
    for (shape, want) in shapes {
        let p = chain(clips(FRAMES, FADE, shape), Unit::Gain { gain: 1.0 });
        let y = play(&mut runtime(&p, &samples), &[], FRAMES);
        for (i, frame) in y.as_chunks::<2>().0.iter().enumerate() {
            // Each end's ramp is read at its frames' middles.
            let up = ((i as f32 + 0.5) / FADE as f32).min(1.0);
            let down = (((FRAMES - i) as f32 - 0.5) / FADE as f32).min(1.0);
            let level = want(up) * want(down);
            assert!((frame[0] - level).abs() < 1e-6, "{shape:?} frame {i}");
        }

        let at = |gain| chain(clips(FRAMES, 0, shape), Unit::Gain { gain });
        let mut r = runtime(&at(1.0), &samples);
        play(&mut r, &[], 64);
        let next = Program::compile(&at(0.5), CONFIG, &samples, &mut |_| None, &|| false).unwrap();
        assert!(r.swap(Box::new(next), SWAP as u32, shape).is_ok());
        let y = play(&mut r, &[], SWAP);
        for (i, frame) in y.as_chunks::<2>().0.iter().enumerate() {
            let t = i as f32 / SWAP as f32;
            let level = want(1.0 - t) * 1.0 + want(t) * 0.5;
            // A line's two weights are 1 − t and t; a sine's, cosine and sine.
            assert!((frame[0] - level).abs() < 1e-6, "{shape:?} swap frame {i}");
        }
    }
}
