//! Audio nodes through the public graph API: a whole block equals its
//! two halves concatenated, sample for sample, for `AudioSource` alone
//! and for `AudioSource -> AudioGain` over a constant gain; and a token
//! cancelled before the render stops every audio node kind with
//! `Cancelled` (after `tests/cancel.rs`'s style).

use pixl_engine::graph::nodes::audio::audio_duck::AudioDuck;
use pixl_engine::graph::nodes::audio::audio_eq::{AudioEq, EqBand};
use pixl_engine::graph::nodes::audio::audio_gain::AudioGain;
use pixl_engine::graph::nodes::audio::audio_level::AudioLevel;
use pixl_engine::graph::nodes::audio::audio_mix::AudioMix;
use pixl_engine::graph::nodes::audio::audio_peaks::AudioPeaks;
use pixl_engine::graph::nodes::audio::audio_resample::AudioResample;
use pixl_engine::graph::nodes::audio::audio_source::AudioSource;
use pixl_engine::graph::nodes::constant::Constant;
use pixl_engine::graph::{
    AudioValue, Graph, Input, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan,
    Resources, Uid, Value, render,
};
use pixl_engine::{CancelToken, PixlError, Rational, Time};
use std::collections::HashMap;
use std::sync::Arc;

const RATE: u32 = 48_000;
const FRAMES: usize = 960;

/// A deterministic stereo signal at `RATE`, no randomness, no clock.
fn signal(frames: usize) -> Vec<f32> {
    let mut samples = Vec::with_capacity(frames * 2);
    for f in 0..frames {
        for ci in 0..2usize {
            let v = ((f * 37 + ci * 17) % 89) as f32;
            samples.push((v - 44.0) / 44.0 * 0.75);
        }
    }
    samples
}

fn resources() -> Resources {
    let mut audio_sources: HashMap<String, Arc<AudioValue>> = HashMap::new();
    audio_sources.insert(
        "src".into(),
        Arc::new(AudioValue {
            samples: signal(FRAMES),
            rate: RATE,
            channels: 2,
            start: Time::ZERO,
        }),
    );
    audio_sources.insert(
        "side".into(),
        Arc::new(AudioValue {
            samples: vec![0.25; FRAMES * 2],
            rate: RATE,
            channels: 2,
            start: Time::ZERO,
        }),
    );
    Resources {
        stills: Default::default(),
        plugins: Default::default(),
        frame_sources: Default::default(),
        audio_sources,
        files: Default::default(),
        model_sessions: Vec::new(),
        fonts: Default::default(),
        gpu_frames: Default::default(),
        meshes: Default::default(),
        pixels: Default::default(),
    }
}

fn node(uid: u64, name: &str, kind: NodeKind, inputs: Vec<(&str, u64)>) -> Node {
    Node {
        uid: Uid(uid.into()),
        name: name.into(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: inputs
            .into_iter()
            .map(|(port, from)| Input {
                port: port.into(),
                from: Uid(from.into()),
            })
            .collect(),
    }
}

fn source(uid: u64) -> Node {
    node(
        uid,
        "source",
        NodeKind::AudioSource(AudioSource {
            key: "src".into(),
            window: None,
        }),
        Vec::new(),
    )
}

/// `AudioGain` (constant 0.5) over a source; `audio` is the source's uid.
fn gain_chain(audio: u64, gain: u64, out: u64) -> Vec<Node> {
    vec![
        node(
            gain,
            "gain-value",
            NodeKind::Constant(Constant { value: 0.5 }),
            Vec::new(),
        ),
        node(
            out,
            "gain",
            NodeKind::AudioGain(AudioGain {
                step: Time::seconds(Rational { num: 1, den: 100 }),
            }),
            vec![("audio", audio), ("gain", gain)],
        ),
    ]
}

fn graph(nodes: Vec<Node>, out: u64) -> Graph {
    Graph {
        nodes,
        outputs: vec![Output {
            name: "out".into(),
            from: Uid(out.into()),
        }],
    }
}

fn seconds(num: i64, den: i64) -> Time {
    Time::seconds(Rational { num, den })
}

fn render_value(
    graph: Graph,
    at: Time,
    duration: Time,
    resources: Resources,
    cancel: Option<Arc<CancelToken>>,
) -> Result<Value, PixlError> {
    let mut report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["out".into()],
        at,
        span: RenderSpan::Interval { duration },
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel,
        cache: None,
        resources,
    })?;
    assert_eq!(report.outputs.len(), 1);
    Ok(report.outputs.remove(0).1)
}

fn samples_of(value: Value) -> Vec<f32> {
    match value {
        Value::Audio(a) => a.samples.clone(),
        other => panic!("expected an audio output, got {other:?}"),
    }
}

fn render_audio(
    graph: Graph,
    at: Time,
    frames: usize,
    cancel: Option<Arc<CancelToken>>,
) -> Result<Vec<f32>, PixlError> {
    let duration = seconds(frames as i64, i64::from(RATE));
    render_value(graph, at, duration, resources(), cancel).map(samples_of)
}

/// `graph`'s "out" compiled for the runtime: stereo at `RATE`, 120 bpm.
fn compile_out(
    graph: &Graph,
    resources: &Resources,
) -> Result<pixl_engine::pixl_audio::Program, PixlError> {
    use pixl_engine::pixl_audio::{Config, TempoChange, TempoMap};
    pixl_engine::graph::audio::compile(
        graph,
        "out",
        TempoMap {
            changes: vec![TempoChange {
                beat: 0.0,
                bpm: 120.0,
            }],
        },
        Config {
            rate: RATE,
            channels: 2,
            block: 64,
            max_samples: 1 << 20,
        },
        &resources.audio_sources,
        &mut |_| None,
        None,
    )
}

fn bits(samples: &[f32]) -> Vec<u32> {
    samples.iter().map(|s| s.to_bits()).collect()
}

#[test]
fn a_whole_block_equals_its_two_halves_for_source_and_gain() {
    let half = FRAMES / 2;
    let second_at = Time::seconds(Rational {
        num: half as i64,
        den: i64::from(RATE),
    });

    // AudioSource alone: absolute addressing makes the second half's
    // frames land exactly where the whole block puts them.
    let whole = render_audio(graph(vec![source(1)], 1), Time::ZERO, FRAMES, None).unwrap();
    let first = render_audio(graph(vec![source(1)], 1), Time::ZERO, half, None).unwrap();
    let second = render_audio(graph(vec![source(1)], 1), second_at, FRAMES - half, None).unwrap();
    let mut joined = first;
    joined.extend_from_slice(&second);
    assert_eq!(bits(&joined), bits(&whole), "AudioSource whole vs halves");

    // AudioSource -> AudioGain(Constant): every asked gain is 0.5, so
    // the interpolation between asked times lands on 0.5 in both the
    // whole block and each half.
    let mut nodes = vec![source(1)];
    nodes.extend(gain_chain(1, 2, 3));
    let whole_gain = render_audio(graph(nodes.clone(), 3), Time::ZERO, FRAMES, None).unwrap();
    let mut nodes = vec![source(1)];
    nodes.extend(gain_chain(1, 2, 3));
    let first = render_audio(graph(nodes.clone(), 3), Time::ZERO, half, None).unwrap();
    let second = render_audio(graph(nodes, 3), second_at, FRAMES - half, None).unwrap();
    let mut joined = first;
    joined.extend_from_slice(&second);
    assert_eq!(
        bits(&joined),
        bits(&whole_gain),
        "AudioGain whole vs halves"
    );
}

#[test]
fn a_pre_cancelled_token_stops_every_audio_node_kind() {
    let side = || {
        node(
            90,
            "sidechain",
            NodeKind::AudioSource(AudioSource {
                key: "side".into(),
                window: None,
            }),
            Vec::new(),
        )
    };
    let cases: Vec<(&str, Graph)> = vec![
        ("AudioSource", graph(vec![source(1)], 1)),
        ("AudioGain", {
            let mut nodes = vec![source(1)];
            nodes.extend(gain_chain(1, 2, 3));
            graph(nodes, 3)
        }),
        (
            "AudioEq",
            graph(
                vec![
                    source(1),
                    node(
                        2,
                        "eq",
                        NodeKind::AudioEq(AudioEq {
                            bands: vec![EqBand::LowPass {
                                fc_hz: 1000.0,
                                q: 0.707,
                            }],
                        }),
                        vec![("audio", 1)],
                    ),
                ],
                2,
            ),
        ),
        (
            "AudioDuck",
            graph(
                vec![
                    source(1),
                    side(),
                    node(
                        2,
                        "duck",
                        NodeKind::AudioDuck(AudioDuck {
                            threshold_db: -20.0,
                            ratio: 4.0,
                            attack: 0.01,
                            release: 0.05,
                        }),
                        vec![("mix", 1), ("sidechain", 90)],
                    ),
                ],
                2,
            ),
        ),
        (
            "AudioMix",
            graph(
                vec![
                    source(1),
                    node(
                        2,
                        "mix",
                        NodeKind::AudioMix(AudioMix {
                            channels: 2,
                            rate: RATE,
                            gains: vec![1.0],
                        }),
                        vec![("inputs", 1)],
                    ),
                ],
                2,
            ),
        ),
        (
            "AudioResample",
            graph(
                vec![
                    source(1),
                    node(
                        2,
                        "resample",
                        NodeKind::AudioResample(AudioResample { rate: 44_100 }),
                        vec![("audio", 1)],
                    ),
                ],
                2,
            ),
        ),
        (
            "AudioPeaks",
            graph(
                vec![
                    source(1),
                    node(
                        2,
                        "peaks",
                        NodeKind::AudioPeaks(AudioPeaks { buckets: 16 }),
                        vec![("audio", 1)],
                    ),
                ],
                2,
            ),
        ),
        (
            "AudioLevel",
            graph(
                vec![
                    source(1),
                    node(
                        2,
                        "level",
                        NodeKind::AudioLevel(AudioLevel { window: 0.02 }),
                        vec![("audio", 1)],
                    ),
                ],
                2,
            ),
        ),
    ];

    for (kind, g) in cases {
        let token = CancelToken::new();
        token.cancel();
        let result = render(RenderRequest {
            graph: g.into(),
            outputs: vec!["out".into()],
            at: Time::ZERO,
            span: RenderSpan::Interval {
                duration: Time::seconds(Rational {
                    num: FRAMES as i64,
                    den: i64::from(RATE),
                }),
            },
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: pixl_engine::Threads::Scoped(4),
            limits: None,
            cancel: Some(token),
            cache: None,
            resources: resources(),
        });
        assert!(
            matches!(result, Err(PixlError::Cancelled { .. })),
            "{kind}: expected Cancelled, got {result:?}"
        );
    }
}

/// The same graph rendered offline and compiled for the runtime sounds the
/// same: a clip through a keyed gain, and at double speed. A unit with state
/// is the runtime's alone.
#[test]
fn the_runtime_plays_the_shared_graph() {
    use pixl_engine::Speed;
    use pixl_engine::graph::curve::{Curve, Interp, Key, ParamCurve};
    use pixl_engine::graph::nodes::audio::audio_source::AudioWindow;
    use pixl_engine::pixl_audio::unit::ClipPitch;
    use pixl_engine::pixl_audio::{Runtime, Unit};

    let mut nodes = vec![source(1)];
    nodes.extend(gain_chain(1, 2, 3));
    nodes[1].curves.push(ParamCurve {
        path: "/value".into(),
        curve: Curve::Keys(vec![Key {
            at: Time::ZERO,
            value: 0.25,
            interp: Interp::Step,
        }]),
    });
    let fast = node(
        4,
        "fast",
        NodeKind::AudioSource(AudioSource {
            key: "src".into(),
            window: Some(AudioWindow {
                start: Time::ZERO,
                duration: seconds(1, 100),
                source_offset: seconds(1, 1000),
                speed: Speed::Constant(Rational { num: 2, den: 1 }),
                pitch: ClipPitch::Follows,
            }),
        }),
        Vec::new(),
    );
    for g in [graph(nodes, 3), graph(vec![fast], 4)] {
        let program = compile_out(&g, &resources()).unwrap();
        let live = Runtime::bounce(Box::new(program), 0, FRAMES as u64, || false)
            .unwrap()
            .unwrap();
        let offline = render_audio(g, Time::ZERO, FRAMES, None).unwrap();
        for (i, (a, b)) in live.samples.iter().zip(&offline).enumerate() {
            assert!((a - b).abs() < 1e-5, "sample {i}: {a} live, {b} offline");
        }
    }

    let unit = node(
        1,
        "feedback",
        NodeKind::AudioUnit(Unit::Input { first: 0 }),
        Vec::new(),
    );
    let refused = render_audio(graph(vec![unit], 1), Time::ZERO, FRAMES, None);
    assert!(
        matches!(&refused, Err(PixlError::InvalidRequest { field, .. }) if field.ends_with("kind")),
        "{refused:?}"
    );
}

/// `resources()` with a mono buffer under `key`.
fn holding(key: &str, samples: Vec<f32>) -> Resources {
    let mut r = resources();
    r.audio_sources.insert(
        key.into(),
        Arc::new(AudioValue {
            samples,
            rate: RATE,
            channels: 1,
            start: Time::ZERO,
        }),
    );
    r
}

fn sine(hz: f64, rate: u32, frames: usize, peak: f64) -> Vec<f32> {
    (0..frames)
        .map(|i| (peak * (std::f64::consts::TAU * hz * i as f64 / f64::from(rate)).sin()) as f32)
        .collect()
}

/// `kind` as node 2 over the source.
fn over_source(kind: NodeKind) -> Graph {
    graph(
        vec![source(1), node(2, "under test", kind, vec![("audio", 1)])],
        2,
    )
}

fn field_of<T>(result: Result<T, PixlError>, name: &str) -> String {
    match result {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(other) => panic!("{name}: {other}"),
        Ok(_) => panic!("{name}: accepted"),
    }
}

/// The cookbook's shelf is its analog prototype through the bilinear
/// transform, warped to hold the corner: `1/Q² = (A + 1/A)(1/S − 1) + 2`,
/// low shelf `A (s² + √A/Q s + A) / (A s² + √A/Q s + 1)`.
#[test]
fn a_shelf_is_the_cookbooks_offline_and_live() {
    use pixl_engine::pixl_audio::Runtime;
    const FC: f64 = 1000.0;
    const GAIN_DB: f64 = 12.0;
    let cases = [
        ("low, slope 1", true, 1.0f32, 500.0),
        ("low, just past 1", true, 1.001, 500.0),
        ("low, gentle", true, 0.5, 2000.0),
        ("low at the corner", true, 1.0, 1000.0),
        ("high, slope 1", false, 1.0, 2000.0),
    ];
    for (name, low, s, hz) in cases {
        let a = 10f64.powf(GAIN_DB / 40.0);
        let damping = (a + 1.0 / a) * (1.0 / f64::from(s) - 1.0) + 2.0;
        let warped = |f: f64| (std::f64::consts::PI * f / f64::from(RATE)).tan();
        let w2 = (warped(hz) / warped(FC)).powi(2);
        let cross = a * w2 * damping;
        let (flat, raised) = ((a - w2).powi(2) + cross, (1.0 - a * w2).powi(2) + cross);
        let want = a * if low {
            (flat / raised).sqrt()
        } else {
            (raised / flat).sqrt()
        };
        let (fc_hz, gain_db) = (FC as f32, GAIN_DB as f32);
        let band = if low {
            EqBand::LowShelf { fc_hz, gain_db, s }
        } else {
            EqBand::HighShelf { fc_hz, gain_db, s }
        };
        let g = || over_source(NodeKind::AudioEq(AudioEq { bands: vec![band] }));
        let r = || holding("src", sine(hz, RATE, 4800, 0.25));
        // The last 2400 frames are whole periods, long past the start.
        let measured = |y: &[f32]| {
            let power: f64 = y[2400..].iter().map(|v| f64::from(*v).powi(2)).sum();
            (2.0 * power / 2400.0).sqrt() / 0.25
        };
        let offline = samples_of(render_value(g(), Time::ZERO, seconds(1, 10), r(), None).unwrap());
        let program = compile_out(&g(), &r()).unwrap();
        let live = Runtime::bounce(Box::new(program), 0, 4800, || false)
            .unwrap()
            .unwrap();
        let left: Vec<f32> = live.samples.iter().step_by(2).copied().collect();
        for (path, got) in [("render", measured(&offline)), ("runtime", measured(&left))] {
            assert!(
                (got / want - 1.0).abs() < 1e-3,
                "{name}, {path}: {got} for {want}"
            );
        }
    }
}

#[test]
fn what_render_refuses_the_runtime_refuses() {
    use pixl_engine::graph::curve::{Curve, ParamCurve};
    let duck = |ratio| {
        graph(
            vec![
                source(1),
                node(
                    2,
                    "duck",
                    NodeKind::AudioDuck(AudioDuck {
                        threshold_db: -20.0,
                        ratio,
                        attack: 0.01,
                        release: 0.05,
                    }),
                    vec![("mix", 1), ("sidechain", 1)],
                ),
            ],
            2,
        )
    };
    let shelf = |s| {
        over_source(NodeKind::AudioEq(AudioEq {
            bands: vec![EqBand::LowShelf {
                fc_hz: 1000.0,
                gain_db: 12.0,
                s,
            }],
        }))
    };
    let mut nodes = vec![source(1)];
    nodes.extend(gain_chain(1, 2, 3));
    nodes[1].curves.push(ParamCurve {
        path: "/nope".into(),
        curve: Curve::Constant(1.0),
    });
    let cases = [
        ("a ratio under 1", duck(0.2), ".ratio"),
        ("a negative ratio", duck(-5.0), ".ratio"),
        ("a ratio that is no number", duck(f32::NAN), ".ratio"),
        ("no slope", shelf(0.0), ".bands[0].s"),
        ("too steep for 12 dB", shelf(10.0), ".bands[0].s"),
        (
            "a curve on no parameter",
            graph(nodes, 3),
            ".curves[0].path",
        ),
    ];
    for (name, g, expected) in cases {
        let field = field_of(compile_out(&g, &resources()), name);
        assert!(field.ends_with(expected), "{name}: {field}");
    }
}

#[test]
fn a_block_too_large_or_a_gain_past_f32_is_refused_by_field() {
    let mix = |rate, channels| {
        graph(
            vec![
                source(1),
                node(
                    2,
                    "mix",
                    NodeKind::AudioMix(AudioMix {
                        channels,
                        rate,
                        gains: vec![1.0],
                    }),
                    vec![("inputs", 1)],
                ),
            ],
            2,
        )
    };
    let mut loud = vec![source(1)];
    loud.extend(gain_chain(1, 2, 3));
    loud[1].kind = NodeKind::Constant(Constant { value: 1e39 }).into();
    let second = seconds(1, 1);
    let cases = [
        (
            "a source over hours",
            graph(vec![source(1)], 1),
            seconds(1_000_000_000_000, 1),
            "span.duration",
        ),
        (
            "resampled far up",
            over_source(NodeKind::AudioResample(AudioResample { rate: u32::MAX })),
            second,
            "rate",
        ),
        ("mixed far up", mix(u32::MAX, 2), second, "rate"),
        ("mixed far wide", mix(RATE, u16::MAX), second, "channels"),
        ("a gain past f32", graph(loud, 3), second, "gain"),
    ];
    for (name, g, duration, expected) in cases {
        let result = render_value(g, Time::ZERO, duration, resources(), None);
        let field = field_of(result, name);
        assert!(field.ends_with(expected), "{name}: {field}");
    }
}

#[test]
fn level_peaks_mix_duck_and_resample_have_their_values() {
    let run = |g: Graph, at: Time, r: Resources| {
        render_value(g, at, seconds(960, i64::from(RATE)), r, None).unwrap()
    };

    // The RMS of a sine over whole periods is its peak over √2. The window
    // of 480 frames is centred on the render's time.
    let level = over_source(NodeKind::AudioLevel(AudioLevel { window: 0.01 }));
    let report = render_value(
        level,
        seconds(1, 200),
        seconds(1, 100),
        holding("src", sine(1000.0, RATE, FRAMES, 0.5)),
        None,
    )
    .unwrap();
    match report {
        Value::Scalar(v) => assert!((v - 0.5 / 2f64.sqrt()).abs() < 1e-6, "level {v}"),
        other => panic!("level: {other:?}"),
    }

    let ramp: Vec<f32> = (0..FRAMES).map(|i| i as f32 / FRAMES as f32).collect();
    let peaks = over_source(NodeKind::AudioPeaks(AudioPeaks { buckets: 4 }));
    match run(peaks, Time::ZERO, holding("src", ramp)) {
        Value::Measurement(m) => {
            let want: Vec<(f32, f32)> = (0..4)
                .map(|b| {
                    let at = |i: usize| i as f32 / FRAMES as f32;
                    (at(b * 240), at(b * 240 + 239))
                })
                .collect();
            assert_eq!(m.downcast_ref::<Vec<(f32, f32)>>(), Some(&want));
        }
        other => panic!("peaks: {other:?}"),
    }

    // A mono source repeats into the second channel.
    let mono = node(
        3,
        "mono",
        NodeKind::AudioSource(AudioSource {
            key: "mono".into(),
            window: None,
        }),
        Vec::new(),
    );
    let mixed = node(
        2,
        "mix",
        NodeKind::AudioMix(AudioMix {
            channels: 2,
            rate: RATE,
            gains: vec![2.0, 0.5],
        }),
        vec![("inputs", 1), ("inputs", 3)],
    );
    let y = samples_of(run(
        graph(vec![source(1), mono, mixed], 2),
        Time::ZERO,
        holding("mono", vec![0.25; FRAMES]),
    ));
    for (i, (y, x)) in y.iter().zip(signal(FRAMES)).enumerate() {
        assert!((y - (2.0 * x + 0.125)).abs() < 1e-6, "mix sample {i}: {y}");
    }

    // Down to one channel the first is kept; the rest are dropped.
    let narrowed = node(
        2,
        "mix",
        NodeKind::AudioMix(AudioMix {
            channels: 1,
            rate: RATE,
            gains: vec![1.0],
        }),
        vec![("inputs", 1)],
    );
    let y = samples_of(run(
        graph(vec![source(1), narrowed], 2),
        Time::ZERO,
        resources(),
    ));
    let left: Vec<f32> = signal(FRAMES).into_iter().step_by(2).collect();
    assert_eq!(y, left);

    // A steady sidechain over the threshold lowers by its excess over the
    // ratio.
    let duck = node(
        2,
        "duck",
        NodeKind::AudioDuck(AudioDuck {
            threshold_db: -20.0,
            ratio: 4.0,
            attack: 0.0,
            release: 0.0,
        }),
        vec![("mix", 1), ("sidechain", 3)],
    );
    let side = node(
        3,
        "side",
        NodeKind::AudioSource(AudioSource {
            key: "side".into(),
            window: None,
        }),
        Vec::new(),
    );
    let y = samples_of(run(
        graph(vec![source(1), side, duck], 2),
        Time::ZERO,
        holding("src", vec![0.5; FRAMES]),
    ));
    let excess = 20.0 * 0.25f64.log10() + 20.0;
    let want = 0.5 * 10f64.powf(-excess / 4.0 / 20.0);
    assert!(y.iter().all(|y| (f64::from(*y) - want).abs() < 1e-6));

    // Under the threshold the mix is untouched.
    let quiet = graph(
        vec![
            source(1),
            node(
                3,
                "quiet",
                NodeKind::AudioSource(AudioSource {
                    key: "quiet".into(),
                    window: None,
                }),
                Vec::new(),
            ),
            node(
                2,
                "duck",
                NodeKind::AudioDuck(AudioDuck {
                    threshold_db: -20.0,
                    ratio: 4.0,
                    attack: 0.001,
                    release: 0.05,
                }),
                vec![("mix", 1), ("sidechain", 3)],
            ),
        ],
        2,
    );
    let y = samples_of(run(quiet, Time::ZERO, holding("quiet", vec![0.01; FRAMES])));
    assert_eq!(y, signal(FRAMES));

    // Peaks are of the channels' mean; a bucket with no frame reads (0, 0).
    // A bucket's lowest and highest may lie anywhere inside it.
    for (samples, channels, buckets, want) in [
        (
            vec![0.1, -0.7, 0.9, 0.2, -0.3, 0.6, -0.8, 0.4],
            1,
            2,
            vec![(-0.7, 0.9), (-0.8, 0.6)],
        ),
        // The means are 0.125, −0.75, 0.5 and 0.
        (
            vec![0.5, -0.25, -1.0, -0.5, 0.75, 0.25, 0.0, 0.0],
            2,
            1,
            vec![(-0.75, 0.5)],
        ),
        (
            vec![1.0, -1.0, 0.5, 0.5],
            2,
            2,
            vec![(0.0, 0.0), (0.5, 0.5)],
        ),
        (vec![2.0], 1, 3, vec![(0.0, 0.0), (0.0, 0.0), (2.0, 2.0)]),
    ] {
        let mut r = resources();
        let frames = samples.len() / usize::from(channels);
        r.audio_sources.insert(
            "src".into(),
            Arc::new(AudioValue {
                samples,
                rate: RATE,
                channels,
                start: Time::ZERO,
            }),
        );
        let g = over_source(NodeKind::AudioPeaks(AudioPeaks { buckets }));
        let span = seconds(frames as i64, i64::from(RATE));
        match render_value(g, Time::ZERO, span, r, None).unwrap() {
            Value::Measurement(m) => {
                assert_eq!(m.downcast_ref::<Vec<(f32, f32)>>(), Some(&want))
            }
            other => panic!("peaks: {other:?}"),
        }
    }

    // Up and down, a tone stays itself; above the new Nyquist it goes.
    for (name, hz, rate, kept) in [
        ("up", 1000.0, 96_000, true),
        ("down", 1000.0, 24_000, true),
        ("past Nyquist", 18_000.0, 24_000, false),
    ] {
        let g = over_source(NodeKind::AudioResample(AudioResample { rate }));
        let y = samples_of(run(
            g,
            Time::ZERO,
            holding("src", sine(hz, RATE, FRAMES, 0.5)),
        ));
        let frames = FRAMES * rate as usize / RATE as usize;
        assert_eq!(y.len(), frames, "{name}");
        let exact = sine(hz, rate, frames, if kept { 0.5 } else { 0.0 });
        // Past the kernel's reach of either end.
        for i in 100..frames - 100 {
            assert!((y[i] - exact[i]).abs() < 1e-3, "{name} frame {i}: {}", y[i]);
        }
    }
}

/// A clip's fades as the gain curve `fade_curve` makes: linear from each
/// end, the lower of the two where they overlap.
#[test]
fn a_fade_ramps_the_gain_from_each_end() {
    use pixl_engine::graph::curve::ParamCurve;
    use pixl_engine::graph::nodes::time::transition::fade_curve;
    // Ramps in frames of the 960: (in, out).
    for (rise, fall) in [(240, 480), (720, 720)] {
        let span = |frames: i64| seconds(frames, i64::from(RATE));
        let mut value = node(
            3,
            "fade",
            NodeKind::Constant(Constant { value: 1.0 }),
            Vec::new(),
        );
        value.curves.push(ParamCurve {
            path: "/value".into(),
            curve: fade_curve(
                Time::ZERO,
                span(FRAMES as i64),
                Some(span(rise)),
                Some(span(fall)),
            ),
        });
        let gain = node(
            2,
            "gain",
            NodeKind::AudioGain(AudioGain {
                step: seconds(1, 800),
            }),
            vec![("audio", 1), ("gain", 3)],
        );
        let g = graph(vec![source(1), value, gain], 2);
        let ones = holding("src", vec![1.0; FRAMES]);
        let y = samples_of(render_value(g, Time::ZERO, span(FRAMES as i64), ones, None).unwrap());
        for (i, got) in y.iter().enumerate() {
            let up = i as f64 / rise as f64;
            let down = (FRAMES - i) as f64 / fall as f64;
            let want = up.min(down).min(1.0);
            assert!(
                (f64::from(*got) - want).abs() < 1e-6,
                "{rise}/{fall} frame {i}: {got}, want {want}"
            );
        }
    }
}

/// A low pass keeps a constant and stops Nyquist; a high pass stops the
/// constant.
#[test]
fn a_low_pass_and_a_high_pass_keep_their_own_band() {
    let (fc_hz, q) = (6000.0, std::f32::consts::FRAC_1_SQRT_2);
    let nyquist: Vec<f32> = (0..4000)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let run = |band, samples: Vec<f32>| {
        let g = over_source(NodeKind::AudioEq(AudioEq { bands: vec![band] }));
        let span = seconds(4000, i64::from(RATE));
        render_value(g, Time::ZERO, span, holding("src", samples), None).map(samples_of)
    };
    let low = EqBand::LowPass { fc_hz, q };
    let high = EqBand::HighPass { fc_hz, q };
    let y = run(low, nyquist).unwrap();
    let rms = (y[2000..].iter().map(|v| v * v).sum::<f32>() / 2000.0).sqrt();
    assert!(rms < 0.2, "low pass at Nyquist: {rms}");
    let y = run(low, vec![1.0; 4000]).unwrap();
    assert!(y[3999] > 0.99, "low pass at DC: {}", y[3999]);
    let y = run(high, vec![1.0; 4000]).unwrap();
    assert!(y[3999].abs() < 0.01, "high pass at DC: {}", y[3999]);
    let past = EqBand::LowPass {
        fc_hz: RATE as f32 / 2.0,
        q,
    };
    let field = field_of(run(past, vec![0.0; 4000]), "fc at Nyquist");
    assert!(field.ends_with("bands[0]"), "{field}");
}

#[test]
fn what_a_mix_or_a_duck_cannot_do_is_refused() {
    let mix = |gains: Vec<f32>| {
        let node = node(
            2,
            "mix",
            NodeKind::AudioMix(AudioMix {
                channels: 2,
                rate: RATE,
                gains,
            }),
            vec![("inputs", 1)],
        );
        graph(vec![source(1), node], 2)
    };
    let second = seconds(1, 100);
    let result = render_value(mix(vec![1.0, 1.0]), Time::ZERO, second, resources(), None);
    assert!(field_of(result, "two gains").ends_with("gains"));
    // A finite gain on a finite sample past f32 is the engine's invariant.
    let loud = holding("src", vec![10.0; FRAMES]);
    let result = render_value(mix(vec![1e38]), Time::ZERO, second, loud, None);
    assert!(
        matches!(result, Err(PixlError::Invariant { .. })),
        "{result:?}"
    );
    let gentle = node(
        2,
        "duck",
        NodeKind::AudioDuck(AudioDuck {
            threshold_db: -20.0,
            ratio: 0.5,
            attack: 0.0,
            release: 0.0,
        }),
        vec![("mix", 1), ("sidechain", 1)],
    );
    let g = graph(vec![source(1), gentle], 2);
    let result = render_value(g, Time::ZERO, second, resources(), None);
    assert!(field_of(result, "ratio 0.5").ends_with("ratio"));
}

/// Every sample that leaves the engine is a number, a sound's as a picture's,
/// and a buffer is a whole number of frames.
#[test]
fn a_buffer_that_is_not_sound_never_leaves_the_engine() {
    let play = |samples: Vec<f32>, channels: u16| {
        let mut r = resources();
        let buffer = AudioValue {
            samples,
            rate: RATE,
            channels,
            start: Time::ZERO,
        };
        r.audio_sources.insert("src".into(), Arc::new(buffer));
        let duration = seconds(4, i64::from(RATE));
        render_value(graph(vec![source(1)], 1), Time::ZERO, duration, r, None)
    };
    assert_eq!(samples_of(play(vec![0.5; 4], 1).unwrap()), [0.5; 4]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let got = play(vec![0.5, bad, 0.5, 0.5], 1);
        assert!(
            matches!(got, Err(PixlError::Invariant { .. })),
            "{bad}: {got:?}"
        );
    }
    let field = field_of(play(vec![0.5; 7], 2), "half a frame");
    assert!(field.ends_with("key"), "{field}");
}
