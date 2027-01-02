//! Video editing through the public graph API: closed forms.

#[path = "common/font.rs"]
mod font;

#[path = "common/graph.rs"]
mod graph;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use pixl_engine::frame::{FrameFields, FrameLayout, FrameSample, MemoryFrame, PlaneAt, RgbOrder};
use pixl_engine::graph::curve::{Curve, Interp, Key, ParamCurve};
use pixl_engine::graph::lower::comp::graph_from_comp;
use pixl_engine::graph::lower::timeline::{
    TimelineAudio, export_manifest, frame_source_key, frame_times, graph_from_timeline,
    graph_from_timeline_with, still_key,
};
use pixl_engine::graph::nodes::composite::Composite;
use pixl_engine::graph::nodes::motion::flow_frames::FlowFrames;
use pixl_engine::graph::nodes::motion::optical_flow::{FlowComponent, OpticalFlow};
use pixl_engine::graph::nodes::pixel_source::{PixelAlpha, PixelColour, SignalRange};
use pixl_engine::graph::nodes::place::Place;
use pixl_engine::graph::nodes::retime::Retime;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::nodes::time::frame_source_read::FrameSourceRead;
use pixl_engine::graph::nodes::time::sequence::{EdgeTransition, Sequence, SequenceClip};
use pixl_engine::graph::nodes::time::sequence_edits::{roll_edit, split_clip, trim_clip};
use pixl_engine::graph::nodes::time::temporal_denoise::TemporalDenoise;
use pixl_engine::graph::nodes::time::time_remap::TimeRemap;
use pixl_engine::graph::nodes::transform3::Transform3;
use pixl_engine::graph::query::GraphView;
use pixl_engine::graph::{
    ColourState, Edit, Frame, FrameProvider, Graph, ImageValue, Input, Node, NodeKind, Op, Output,
    Placement, Rect, Referred, RenderRequest, RenderSpan, Resources, Uid, Value, apply_edits,
    render,
};
use pixl_engine::pixl_audio::unit::FadeShape;
use pixl_engine::{
    AnimLayer, AudioClip, AudioTrack, Between, Blend, Cicp, Clip, ClipSource, ColourSpaceRef, Comp,
    CompKind, CompLayer, CompLibrary, Depth, Easing, FontData, FontFormat, FrameRate, FrameSource,
    Image, Keyframe, LayerOrdering, MatteMode, MatteRef, Meta, Param, PixlError, RasterRef,
    Rational, Resampler, Shutter, Side, Speed, SpeedKey, TextFont, Threads, Time, Timeline, Track,
    Transition, TransitionKind, VideoTrack, read_timecode, timecode,
};

const COLOUR: ColourState = ColourState {
    headroom_nits: None,
    referred: Referred::Display,
    unbounded: false,
};
const FRAME: Rect = Rect {
    x: 0,
    y: 0,
    width: 64,
    height: 32,
};

fn seconds(num: i64, den: i64) -> Time {
    Time::seconds(Rational::new(num, den).unwrap())
}

fn node(uid: u128, kind: NodeKind, inputs: &[(&str, u128)], curves: Vec<ParamCurve>) -> Node {
    Node {
        uid: Uid(uid),
        name: String::new(),
        kind: kind.into(),
        curves,
        inputs: inputs
            .iter()
            .map(|(port, from)| Input {
                port: (*port).into(),
                from: Uid(*from),
            })
            .collect(),
    }
}

fn solid(uid: u128, rect: Rect, grey: f32) -> Node {
    let kind = NodeKind::Solid(Solid {
        rect,
        rgb: [grey; 3],
        alpha: 1.0,
        colour: COLOUR,
    });
    node(uid, kind, &[], Vec::new())
}

/// The last node's picture on `roi`: its red and its alpha, a sample a pixel.
fn picture(nodes: Vec<Node>, at: Time, roi: Rect, threads: u32) -> (Vec<f32>, Vec<f32>) {
    let Value::Image(image) = value(nodes, at, roi, threads) else {
        panic!("expected an image");
    };
    let rgb = image.rgb.cpu().unwrap();
    let red = rgb.chunks_exact(image.channels as usize).map(|p| p[0]);
    let alpha = match &image.alpha {
        Some(a) => a.cpu().unwrap().to_vec(),
        None => vec![1.0; image.rect.pixels()],
    };
    (red.collect(), alpha)
}

/// The last node's value on `roi`.
fn value(nodes: Vec<Node>, at: Time, roi: Rect, threads: u32) -> Value {
    let from = nodes[nodes.len() - 1].uid;
    let report = render(RenderRequest {
        graph: Arc::new(Graph {
            nodes,
            outputs: vec![Output {
                name: "image".into(),
                from,
            }],
        }),
        outputs: vec!["image".into()],
        at,
        span: RenderSpan::Instant,
        roi: Some(roi),
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources::empty(),
    })
    .unwrap();
    report.outputs[0].1.clone()
}

/// The first row's pixels brighter than one half.
fn lit(samples: &[f32], width: usize) -> Vec<usize> {
    (0..width).filter(|x| samples[*x] > 0.5).collect()
}

/// `cur + (prev − cur)·strength·exp(−((cur − prev)/σ)²)`, the current
/// frame's alpha.
#[test]
fn temporal_denoise_pulls_a_small_change_toward_the_previous_frame() {
    let node_of = |strength: f32, sigma: f32| TemporalDenoise {
        strength,
        sigma,
        step: seconds(1, 24),
    };
    let run = |cur: f32, prev: f32, strength: f32, sigma: f32, threads: u32| {
        let nodes = vec![
            solid(1, FRAME, cur),
            solid(2, FRAME, prev),
            node(
                3,
                NodeKind::TemporalDenoise(node_of(strength, sigma)),
                &[("current", 1), ("previous", 2)],
                Vec::new(),
            ),
        ];
        picture(nodes, seconds(1, 1), FRAME, threads)
    };
    for (cur, prev, strength, sigma) in [
        (0.5f32, 0.55f32, 1.0f32, 0.1f32),
        (0.5, 0.4, 0.5, 0.2),
        (0.2, 0.9, 1.0, 0.05),
        (0.5, 0.55, 0.0, 0.1),
        (0.3, 0.3, 0.7, 0.1),
    ] {
        let d = f64::from(cur - prev) / f64::from(sigma);
        let want = f64::from(cur) + f64::from(prev - cur) * f64::from(strength) * (-d * d).exp();
        let (red, alpha) = run(cur, prev, strength, sigma, 1);
        for &v in &red {
            assert!((f64::from(v) - want).abs() <= 1e-6, "{v} against {want}");
            if strength == 0.0 || cur == prev {
                assert_eq!(v.to_bits(), cur.to_bits());
            }
        }
        assert!(alpha.iter().all(|&a| a == 1.0));
        assert_eq!(run(cur, prev, strength, sigma, 7), (red, alpha));
    }
    let mut no_step = node_of(0.5, 0.1);
    no_step.step = seconds(0, 1);
    for (refused, field) in [
        (node_of(1.5, 0.1), "strength"),
        (node_of(0.5, 0.0), "sigma"),
        (node_of(0.5, 1e-30), "sigma"),
        (node_of(0.5, f32::NAN), "sigma"),
        (no_step, "step"),
    ] {
        match refused.validate() {
            Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field),
            other => panic!("{field}: {other:?}"),
        }
    }
}

#[test]
fn a_ramp_reads_the_area_under_it() {
    let key = |at: i64, speed: i64| SpeedKey {
        at: seconds(at, 1),
        speed: Rational::new(speed, 1).unwrap(),
    };
    let ramp = Speed::Ramp(vec![key(0, 0), key(2, 2)]);
    let read = [1, 2, 3].map(|t| ramp.passed(seconds(t, 1)));
    assert_eq!(read, [seconds(1, 2), seconds(2, 1), seconds(4, 1)]);
}

/// A bar 8 wide goes from 24 to 28 between two frames. Half-way it is whole at
/// 26, where a mix of the two frames would show half of each.
#[test]
fn a_frame_between_two_moves_what_moved() {
    let bar = Rect {
        x: 24,
        width: 8,
        ..FRAME
    };
    let key = |at: i64, value: f64| Key {
        at: seconds(at, 1),
        value,
        interp: Interp::Linear,
    };
    let nodes = vec![
        solid(1, FRAME, 0.0),
        solid(2, bar, 1.0),
        node(
            3,
            NodeKind::Transform3(Transform3 {
                translate: [0.0; 3],
                rotate: [0.0; 3],
                scale: [1.0; 3],
                anchor: [0.0; 3],
            }),
            &[],
            vec![ParamCurve {
                path: "/translate/0".into(),
                curve: Curve::Keys(vec![key(0, 0.0), key(1, 4.0)]),
            }],
        ),
        node(
            4,
            NodeKind::Place(Place {
                resampler: Resampler::Nearest,
            }),
            &[("image", 2), ("transform", 3)],
            Vec::new(),
        ),
        node(
            5,
            NodeKind::Composite(Composite {
                blend: Blend::NORMAL,
                opacity: 1.0,
            }),
            &[("under", 1), ("over", 4)],
            Vec::new(),
        ),
        node(
            6,
            NodeKind::FlowFrames(FlowFrames {
                rate: FrameRate::new(1, 1).expect("a rate"),
                last: seconds(1, 1),
                block: 8,
                search: 8,
            }),
            &[("source", 5)],
            Vec::new(),
        ),
    ];
    let half = seconds(1, 2);
    let (whole, _) = picture(nodes.clone(), half, FRAME, 1);
    // Beside the bar the motion fades to none over a block's width; from
    // pixel 28 on it is the bar's own.
    assert!(whole[28..34].iter().all(|v| (v - 1.0).abs() < 1e-6));
    assert!(whole[34..64].iter().all(|v| v.abs() < 1e-6));
    let part = Rect {
        x: 20,
        y: 5,
        width: 20,
        height: 9,
    };
    let (cut, _) = picture(nodes.clone(), half, part, 5);
    for (i, v) in cut.iter().enumerate() {
        let (x, y) = (20 + i % 20, 5 + i / 20);
        assert_eq!(v.to_bits(), whole[y * 64 + x].to_bits());
    }
    let (last, _) = picture(nodes, seconds(5, 1), FRAME, 1);
    assert_eq!(lit(&last, 64), (28..36).collect::<Vec<_>>());
}

#[test]
fn a_wipe_and_a_slide_show_half_the_frame_half_way() {
    let duration = seconds(1, 1);
    let left_half: Vec<usize> = (0..32).collect();
    for transition in [
        EdgeTransition::Wipe {
            duration,
            degrees: 0.0,
            softness: 0.0,
        },
        EdgeTransition::Slide {
            duration,
            side: Side::Left,
        },
    ] {
        let track = NodeKind::Sequence(Sequence {
            canvas: [64, 32],
            colour: COLOUR,
            clips: vec![SequenceClip {
                start: Time::ZERO,
                duration: seconds(4, 1),
                opacity: 1.0,
                transition_in: transition,
                transition_out: transition,
            }],
        });
        let nodes = vec![
            solid(1, FRAME, 1.0),
            node(2, track, &[("clip0", 1)], Vec::new()),
        ];
        for at in [seconds(1, 2), seconds(7, 2)] {
            let (_, alpha) = picture(nodes.clone(), at, FRAME, 1);
            assert_eq!(lit(&alpha, 64), left_half, "{transition:?}");
        }
        let (_, alpha) = picture(nodes, seconds(2, 1), FRAME, 1);
        assert!(alpha.iter().all(|a| *a == 1.0));
    }
}

/// A bar moves 2 to the right on a picture 10 high, which holds one row of
/// block centres for blocks of 8: the rows under it take that row's motion.
#[test]
fn flow_past_the_last_block_centre_is_the_nearest_blocks() {
    let square = Rect {
        x: 0,
        y: 0,
        width: 10,
        height: 10,
    };
    let bar = Rect {
        x: 2,
        width: 2,
        ..square
    };
    let key = |at: i64, value: f64| Key {
        at: seconds(at, 1),
        value,
        interp: Interp::Linear,
    };
    let nodes = vec![
        solid(1, square, 0.0),
        solid(2, bar, 1.0),
        node(
            3,
            NodeKind::Transform3(Transform3 {
                translate: [0.0; 3],
                rotate: [0.0; 3],
                scale: [1.0; 3],
                anchor: [0.0; 3],
            }),
            &[],
            vec![ParamCurve {
                path: "/translate/0".into(),
                curve: Curve::Keys(vec![key(0, 0.0), key(1, 2.0)]),
            }],
        ),
        node(
            4,
            NodeKind::Place(Place {
                resampler: Resampler::Nearest,
            }),
            &[("image", 2), ("transform", 3)],
            Vec::new(),
        ),
        node(
            5,
            NodeKind::Composite(Composite {
                blend: Blend::NORMAL,
                opacity: 1.0,
            }),
            &[("under", 1), ("over", 4)],
            Vec::new(),
        ),
        node(
            6,
            NodeKind::OpticalFlow(OpticalFlow {
                component: FlowComponent::X,
                block: 8,
                search: 4,
                step: seconds(1, 1),
            }),
            &[("frames", 5)],
            Vec::new(),
        ),
    ];
    let Value::Plane(plane) = value(nodes, seconds(1, 1), square, 1) else {
        panic!("expected a plane");
    };
    assert_eq!(plane.data, vec![2.0; 100]);
}

fn null(name: &str, kind: CompKind) -> CompLayer {
    CompLayer {
        name: name.into(),
        kind,
        parent: None,
        matte: None,
        depth: None,
        transform4: None,
        animation: AnimLayer {
            opacity: None,
            offset: None,
            scale: None,
            rotation_degrees: None,
        },
        expressions: Vec::new(),
        motion_blur: None,
        enabled: true,
        space: None,
    }
}

fn comp(name: &str, layers: Vec<CompLayer>) -> Comp {
    Comp {
        name: name.into(),
        width: 8,
        height: 8,
        layers,
        ordering: LayerOrdering::Painter,
    }
}

#[test]
fn a_comp_is_validated_before_it_is_lowered() {
    let matted = |name: &str, by: &str| CompLayer {
        matte: Some(MatteRef {
            source: by.into(),
            mode: MatteMode::Alpha,
        }),
        ..null(name, CompKind::Null)
    };
    let shut = CompLayer {
        motion_blur: Some(Shutter {
            span_secs: 0.5,
            samples: 0,
        }),
        ..null("a", CompKind::Null)
    };
    // Two references a level: 16 levels are 2^18 layers lowered.
    let mut library = CompLibrary::empty();
    for level in 1..=16 {
        let inner = |name: &str| match level {
            16 => null(name, CompKind::Null),
            _ => null(name, CompKind::CompRef(format!("c{}", level + 1))),
        };
        library
            .add(comp(&format!("c{level}"), vec![inner("a"), inner("b")]))
            .unwrap();
    }
    let fan = |name: &str| null(name, CompKind::CompRef("c1".into()));
    for (layers, want) in [
        (vec![matted("a", "a")], "layers[0].matte.source"),
        (vec![matted("a", "b"), matted("b", "a")], "graph"),
        (vec![shut], "layers[0].motion_blur.samples"),
        (vec![fan("a"), fan("b")], "graph"),
    ] {
        match graph_from_comp(&comp("root", layers), &library, Uid(0)) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
            other => panic!("{want}: {:?}", other.map(|g| g.nodes.len())),
        }
    }
}

/// Split, move the pieces, split again at the same track time: the second
/// split's edits apply.
#[test]
fn a_clip_splits_again_at_a_time_already_split() {
    let retime = NodeKind::Retime(Retime {
        offset: Time::ZERO,
        speed: Speed::Constant(Rational::new(1, 1).unwrap()),
        clamp: None,
    });
    let track = NodeKind::Sequence(Sequence {
        canvas: [64, 32],
        colour: COLOUR,
        clips: vec![SequenceClip {
            start: Time::ZERO,
            duration: seconds(4, 1),
            opacity: 1.0,
            transition_in: EdgeTransition::Cut,
            transition_out: EdgeTransition::Cut,
        }],
    });
    let graph = Graph {
        nodes: vec![
            solid(1, FRAME, 1.0),
            node(2, retime, &[("source", 1)], Vec::new()),
            node(3, track, &[("clip0", 2)], Vec::new()),
        ],
        outputs: vec![Output {
            name: "image".into(),
            from: Uid(3),
        }],
    };
    let (graph, _) = apply_edits(
        &graph,
        &split_clip(&graph, Uid(3), 0, seconds(2, 1)).unwrap(),
    )
    .unwrap();
    // The first piece loses its last second, bringing the other to 1 s.
    let trim = trim_clip(&graph, Uid(3), 0, Time::ZERO, seconds(-1, 1), true).unwrap();
    let (graph, _) = apply_edits(&graph, &trim).unwrap();
    let again = split_clip(&graph, Uid(3), 1, seconds(2, 1)).unwrap();
    assert!(apply_edits(&graph, &again).is_ok());
}

#[test]
fn a_range_wider_than_i64_frames_is_refused_by_to() {
    let timeline = Timeline {
        width: 8,
        height: 8,
        fps: FrameRate::FPS_24,
        video_tracks: vec![VideoTrack {
            name: "v".into(),
            disabled: false,
            grade: None,
            clips: Vec::new(),
        }],
        audio_tracks: Vec::new(),
    };
    let far = seconds(400_000_000_000_000_000, 1);
    let back = seconds(-400_000_000_000_000_000, 1);
    match frame_times(&timeline, back, far) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "to"),
        other => panic!("{:?}", other.map(|t| t.len())),
    }
}

// ── Time ───────────────────────────────────────────────────────────────────

fn rat(num: i64, den: i64) -> Rational {
    Rational::new(num, den).unwrap()
}

#[test]
fn rational_is_normalised_and_compares_by_value() {
    assert_eq!(rat(6, -8), rat(-3, 4));
    assert_eq!(rat(0, 99), rat(0, 1));
    assert!(Rational::new(1, 0).is_none());
    assert_eq!(rat(1, 2) + rat(1, 3), rat(5, 6));
    assert_eq!(rat(2, 3) - rat(1, 6), rat(1, 2));
    assert_eq!(rat(2, 3) * rat(3, 4), rat(1, 2));
    assert_eq!(rat(1, 2) / rat(3, 4), rat(2, 3));
    // An unnormalised literal (the fields are public) still compares by value.
    assert_eq!(Rational { num: 2, den: 4 }, rat(1, 2));
    assert!(rat(1, 3) < rat(1, 2));
}

#[test]
fn a_frame_rate_is_reduced_and_above_zero() {
    for (num, den, want) in [
        (60, 2, Some(rat(30, 1))),
        (-24, -1, Some(rat(24, 1))),
        (24, 0, None),
        (0, 1, None),
        (-24, 1, None),
    ] {
        assert_eq!(FrameRate::new(num, den).map(|r| r.fps), want, "{num}/{den}");
    }
}

#[test]
fn frame_index_rounds_to_nearest_ties_away_from_zero() {
    let r = FrameRate::FPS_24;
    for (at, rate, want) in [
        (seconds(1, 48), r, 1),
        (seconds(-1, 48), r, -1),
        (seconds(7, 48), r, 4),
        (seconds(3, 24), r, 3),
        (seconds(1, 100), FrameRate::FPS_30000_1001, 0),
    ] {
        assert_eq!(at.frame_index(rate), want, "{at:?}");
    }
}

/// Drop-frame labels skip numbers at each minute's head but every tenth.
#[test]
fn drop_frame_numbering_skips_minute_heads_except_every_tenth() {
    for (rate, frame, want) in [
        (FrameRate::FPS_30000_1001, 0, "00:00:00;00"),
        (FrameRate::FPS_30000_1001, 1799, "00:00:59;29"),
        (FrameRate::FPS_30000_1001, 1800, "00:01:00;02"),
        (FrameRate::FPS_30000_1001, 17982, "00:10:00;00"),
        (FrameRate::FPS_30000_1001, 17983, "00:10:00;01"),
        (FrameRate::FPS_5994, 3600, "00:01:00;04"),
    ] {
        let at = |f: i64| seconds(f * rate.fps.den, rate.fps.num);
        let empty = timeline_at(rate, vec![video_track("v1", Vec::new())]);
        let manifest = export_manifest(&empty, at(frame), at(frame + 1), 0).unwrap();
        assert_eq!(manifest.entries[0].frame, frame);
        assert_eq!(manifest.entries[0].timecode, want, "frame {frame}");
    }
}

#[test]
fn track_sampling_clamps_and_eases_with_the_left_key() {
    let two = |a: f32, b: f32, easing| Track {
        keys: vec![
            Keyframe {
                at: seconds(0, 1),
                value: a,
                easing,
            },
            Keyframe {
                at: seconds(2, 1),
                value: b,
                easing: Easing::Linear,
            },
        ],
    };
    for (easing, last, at, want) in [
        (Easing::Linear, 10.0, -1, 0.0),
        (Easing::Linear, 10.0, 1, 5.0),
        (Easing::Linear, 10.0, 9, 10.0),
        // smoothstep(0.5) = 0.5, easeOutCubic(0.5) = 0.875.
        (Easing::Smoothstep, 8.0, 1, 4.0),
        (Easing::EaseOutCubic, 8.0, 1, 7.0),
    ] {
        let got = two(0.0, last, easing).sample(seconds(at, 1)).unwrap();
        assert!((got - want).abs() < 0.02, "{easing:?} at {at}: {got}");
    }
    let pair = Track {
        keys: [(0, [0.0f32, 10.0]), (2, [4.0, 20.0])]
            .map(|(at, value)| Keyframe {
                at: seconds(at, 1),
                value,
                easing: Easing::Linear,
            })
            .to_vec(),
    };
    assert_eq!(pair.sample(seconds(1, 1)), Some([2.0, 15.0]));
    let empty: Track<f32> = Track { keys: Vec::new() };
    assert_eq!(empty.sample(seconds(0, 1)), None);
}

// ── Timelines ──────────────────────────────────────────────────────────────

/// An 8×8 grey-red picture of one code, stating sRGB.
fn coded(rgba: [u8; 4]) -> Image {
    Image {
        width: 8,
        height: 8,
        channels: 4,
        depth: Depth::Eight,
        data: rgba.repeat(64),
        meta: Meta {
            cicp: Some(Cicp::SRGB),
            ..Meta::default()
        },
    }
}

/// Records the source times asked and answers the time's whole second as
/// the grey code.
struct Recording {
    length: Time,
    seen: Mutex<Vec<Time>>,
}

impl Recording {
    fn new(seconds_long: i64) -> Arc<Recording> {
        Arc::new(Recording {
            length: seconds(seconds_long, 1),
            seen: Mutex::new(Vec::new()),
        })
    }
    fn times(&self) -> Vec<Time> {
        self.seen.lock().unwrap().clone()
    }
    fn picture(&self, at: Time) -> Image {
        self.seen.lock().unwrap().push(at);
        let code = at.to_f64().round() as u8;
        coded([code, code, code, 255])
    }
}

impl FrameSource for Recording {
    fn frame(&self, at: Time) -> Result<Image, PixlError> {
        Ok(self.picture(at))
    }
    fn duration(&self) -> Time {
        self.length
    }
}

impl FrameProvider for Recording {
    fn frame(&self, at: Time) -> Result<Frame, PixlError> {
        Ok(Frame::Picture(self.picture(at)))
    }
    fn duration(&self) -> Time {
        self.length
    }
    fn size(&self) -> (u32, u32) {
        (8, 8)
    }
    fn describes(&self) -> Option<MemoryFrame> {
        None
    }
}

fn clip(source: ClipSource, start: Time, duration: Time) -> Clip {
    Clip {
        name: String::new(),
        source,
        start,
        duration,
        trim_start: seconds(0, 1),
        speed: Speed::Constant(rat(1, 1)),
        between: Between::Asked,
        reverse: false,
        freeze_at: None,
        opacity: Param::Constant(1.0),
        offset: Param::Constant([0.0, 0.0]),
        transition_in: None,
        transition_out: None,
    }
}

/// A still clip: its picture is the resources', under `still_key`.
fn still_clip(start: Time, duration: Time) -> Clip {
    let source = ClipSource::Still(RasterRef::PngBytes(Vec::new()));
    clip(source, start, duration)
}

fn video_track(name: &str, clips: Vec<Clip>) -> VideoTrack {
    VideoTrack {
        name: name.into(),
        disabled: false,
        grade: None,
        clips,
    }
}

fn timeline_at(fps: FrameRate, video_tracks: Vec<VideoTrack>) -> Timeline {
    Timeline {
        width: 8,
        height: 8,
        fps,
        video_tracks,
        audio_tracks: Vec::new(),
    }
}

fn timeline(video_tracks: Vec<VideoTrack>) -> Timeline {
    timeline_at(FrameRate::FPS_24, video_tracks)
}

/// The picture of `graph` at `at`: white stills, `frames` behind every
/// moving clip, the made font as `"title-font"`.
fn shown(
    timeline: &Timeline,
    graph: &Graph,
    at: Time,
    frames: Option<&Arc<Recording>>,
) -> Arc<ImageValue> {
    let font = FontData::parse(font::colour_font(), FontFormat::OpenType, 0).unwrap();
    let mut resources = Resources {
        stills: HashMap::new(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files: HashMap::new(),
        model_sessions: Vec::new(),
        fonts: HashMap::from([("title-font".to_string(), Arc::new(font))]),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    };
    for (t, track) in timeline.video_tracks.iter().enumerate() {
        for (c, clip) in track.clips.iter().enumerate() {
            match (&clip.source, frames) {
                (ClipSource::Still(_), _) => {
                    let white = Arc::new(coded([255; 4]));
                    resources.stills.insert(still_key(t, c), white);
                }
                (ClipSource::Frames(_), Some(f)) => {
                    let provider: Arc<dyn FrameProvider> = f.clone();
                    resources
                        .frame_sources
                        .insert(frame_source_key(t, c), provider);
                }
                (ClipSource::Frames(_), None) | (ClipSource::Title { .. }, _) => {}
            }
        }
    }
    let report = render(RenderRequest {
        graph: graph.clone().into(),
        outputs: vec!["image".into()],
        at,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Image(image) => image.clone(),
        other => panic!("expected an image, got {other:?}"),
    }
}

/// Linear red, green, blue and alpha at `(x, y)`.
fn px(image: &ImageValue, x: usize, y: usize) -> [f32; 4] {
    let i = y * image.rect.width as usize + x;
    let c = usize::from(image.channels);
    let rgb = image.rgb.cpu().unwrap();
    let alpha = image.alpha.as_ref().map_or(1.0, |a| a.cpu().unwrap()[i]);
    [rgb[i * c], rgb[i * c + 1], rgb[i * c + 2], alpha]
}

/// The first 8×8 picture of `timeline` at `at`.
fn frame_of(timeline: &Timeline, at: Time, frames: Option<&Arc<Recording>>) -> Arc<ImageValue> {
    let graph = graph_from_timeline(timeline, Uid(0)).unwrap();
    shown(timeline, &graph, at, frames)
}

#[test]
fn still_clip_opacity_keyframes_render_transparent_half_full() {
    let mut fading = still_clip(seconds(0, 1), seconds(4, 1));
    fading.opacity = Param::Animated(Track {
        keys: [(0, 0.0), (4, 1.0)]
            .map(|(at, value)| Keyframe {
                at: seconds(at, 1),
                value,
                easing: Easing::Linear,
            })
            .to_vec(),
    });
    let tl = timeline(vec![video_track("v1", vec![fading])]);
    assert_eq!(px(&frame_of(&tl, seconds(0, 1), None), 4, 4)[3], 0.0);
    let mid = px(&frame_of(&tl, seconds(2, 1), None), 4, 4);
    assert!((mid[3] - 0.5).abs() < 0.02, "{mid:?}");
    assert!((mid[0] - 1.0).abs() < 0.02 && (mid[1] - 1.0).abs() < 0.02);
    assert!(px(&frame_of(&tl, seconds(39, 10), None), 4, 4)[3] > 0.97);
    let manifest = export_manifest(&tl, seconds(2, 1), seconds(49, 24), 0).unwrap();
    assert_eq!(manifest.entries[0].frame, 48);
    assert_eq!(manifest.entries[0].timecode, "00:00:02:00");
    assert_eq!(manifest.entries[0].active_clips, ["v1/clips[0]"]);
}

#[test]
fn two_tracks_picture_in_picture_by_offset() {
    let provider = Recording::new(10);
    let source = ClipSource::Frames(provider.clone());
    let mut pip = clip(source, seconds(0, 1), seconds(4, 1));
    pip.offset = Param::Constant([4.0, 4.0]);
    let base = still_clip(seconds(0, 1), seconds(4, 1));
    let tl = timeline(vec![
        video_track("base", vec![base]),
        video_track("pip", vec![pip]),
    ]);
    let picture = frame_of(&tl, seconds(1, 1), Some(&provider));
    let under = px(&picture, 0, 0);
    let over = px(&picture, 5, 5);
    assert!((under[0] - 1.0).abs() < 0.02 && (under[3] - 1.0).abs() < 0.02);
    assert!(over[0] < 0.2 && (over[3] - 1.0).abs() < 0.02, "{over:?}");
    let manifest = export_manifest(&tl, seconds(1, 1), seconds(25, 24), 0).unwrap();
    assert_eq!(manifest.entries[0].active_clips.len(), 2);
}

#[test]
fn transition_in_ramps_opacity_and_dip_paints_its_colour_under() {
    for (kind, at, want) in [
        // Red, green, blue, alpha; `None` is not looked at.
        (
            TransitionKind::Crossfade,
            seconds(1, 1),
            [None, None, None, Some(0.5)],
        ),
        (
            TransitionKind::DipToColour([1.0, 0.0, 0.0]),
            seconds(0, 1),
            [Some(1.0), Some(0.0), None, Some(1.0)],
        ),
    ] {
        let mut ramped = still_clip(seconds(0, 1), seconds(4, 1));
        ramped.transition_in = Some(Transition {
            kind,
            duration: seconds(2, 1),
        });
        let tl = timeline(vec![video_track("v1", vec![ramped])]);
        let got = px(&frame_of(&tl, at, None), 4, 4);
        for (g, w) in got.iter().zip(want) {
            assert!(
                w.is_none_or(|w: f32| (g - w).abs() < 0.02),
                "{kind:?} {got:?}"
            );
        }
    }
}

/// Frame `k` of the source is the sRGB grey code `k`, whose linear value is
/// `k / 255 / 12.92` (IEC 61966-2-1, the straight segment, `k ≤ 10`); a
/// neutral stays neutral in PixlRGB. What is shown is the frame at the read
/// time: `offset` plus the area under the speed (a ramp from 0 to 2 over 2 s
/// has 2 s under it, then 2 a second), held in `clamp`; or the remap's
/// `seconds`, here a line from 8 at 0 s to 0 at 4 s.
#[test]
fn a_source_read_through_a_time_map_shows_that_frames_colour() {
    let retime = |offset: i64, speed: Speed, clamp: Option<[Time; 2]>| {
        Some(NodeKind::Retime(Retime {
            offset: seconds(offset, 1),
            speed,
            clamp,
        }))
    };
    let constant = |v: i64| Speed::Constant(rat(v, 1));
    let ramp = Speed::Ramp(
        [(0, 0), (2, 2)]
            .map(|(at, speed)| SpeedKey {
                at: seconds(at, 1),
                speed: rat(speed, 1),
            })
            .to_vec(),
    );
    let held = Some([seconds(2, 1), seconds(6, 1)]);
    let remap = |seconds: f64| Some(NodeKind::TimeRemap(TimeRemap { seconds }));
    let line = [(0, 8.0), (4, 0.0)].map(|(at, value)| Key {
        at: seconds(at, 1),
        value,
        interp: Interp::Linear,
    });
    let keyed = vec![ParamCurve {
        path: "/seconds".into(),
        curve: Curve::Keys(line.to_vec()),
    }];
    let cases = [
        ("the read itself", None, Vec::new(), 3, 3),
        ("speed 2", retime(1, constant(2), None), Vec::new(), 2, 5),
        ("freeze", retime(4, constant(0), None), Vec::new(), 3, 4),
        ("backwards", retime(9, constant(-3), None), Vec::new(), 2, 3),
        ("held high", retime(0, constant(1), held), Vec::new(), 9, 6),
        ("held low", retime(0, constant(1), held), Vec::new(), 1, 2),
        ("ramp", retime(1, ramp.clone(), None), Vec::new(), 2, 3),
        ("past the ramp", retime(1, ramp, None), Vec::new(), 4, 7),
        ("remapped", remap(6.0), Vec::new(), 1, 6),
        ("remap curve", remap(0.0), keyed.clone(), 1, 6),
        ("remap curve, later", remap(0.0), keyed, 3, 2),
    ];
    for (name, map, curves, at, frame) in cases {
        let provider = Recording::new(20);
        let read = NodeKind::FrameSourceRead(FrameSourceRead { key: "f".into() });
        let mut nodes = vec![node(1, read, &[], Vec::new())];
        nodes.extend(map.map(|kind| node(2, kind, &[("source", 1)], curves)));
        let last = nodes[nodes.len() - 1].uid;
        let mut res = Resources::empty();
        res.frame_sources.insert("f".into(), provider.clone());
        let graph = Graph {
            nodes,
            outputs: Vec::new(),
        };
        let shown = GraphView::new(&graph, &res)
            .value(last, seconds(at, 1))
            .unwrap();
        let Value::Image(image) = shown else {
            panic!("{name}: no picture");
        };
        assert_eq!(provider.times(), [seconds(frame, 1)], "{name}");
        let want = frame as f32 / 255.0 / 12.92;
        for c in &px(&image, 4, 4)[..3] {
            assert!((c - want).abs() < 2e-6, "{name}: {c} against {want}");
        }
    }
}

#[test]
fn frames_provider_is_asked_at_the_computed_source_times() {
    let forward = |c: &mut Clip| {
        c.trim_start = seconds(1, 1);
        c.speed = Speed::Constant(rat(2, 1));
    };
    let reverse = |c: &mut Clip| {
        c.trim_start = seconds(1, 1);
        c.reverse = true;
    };
    let freeze = |c: &mut Clip| c.freeze_at = Some(seconds(2, 1));
    let cases: [(&str, &dyn Fn(&mut Clip), &[i64], &[i64]); 3] = [
        ("speed 2 and a trim", &forward, &[1], &[3]),
        ("reverse", &reverse, &[0, 1, 2], &[5, 4, 3]),
        ("freeze", &freeze, &[1, 3], &[1, 2]),
    ];
    for (name, set, at, want) in cases {
        let provider = Recording::new(20);
        let source = ClipSource::Frames(provider.clone());
        let mut moving = clip(source, seconds(0, 1), seconds(4, 1));
        set(&mut moving);
        let tl = timeline(vec![video_track("v1", vec![moving])]);
        for &t in at {
            frame_of(&tl, seconds(t, 1), Some(&provider));
        }
        let want: Vec<Time> = want.iter().map(|&t| seconds(t, 1)).collect();
        assert_eq!(provider.times(), want, "{name}");
    }
}

#[test]
fn a_title_clip_renders_its_text_in_the_stated_font() {
    let title = ClipSource::Title {
        text: "A".into(),
        at: [1.0, 2.0],
        size_px: 3.0,
        colour: [1.0, 1.0, 1.0],
        font: TextFont::Resource {
            key: "title-font".into(),
            fallback_fonts: Vec::new(),
        },
    };
    let tl = timeline(vec![video_track(
        "titles",
        vec![clip(title, seconds(0, 1), seconds(4, 1))],
    )]);
    let picture = frame_of(&tl, seconds(1, 1), None);
    let lit = (0..64)
        .filter(|i| px(&picture, i % 8, i / 8)[3] > 0.1)
        .count();
    assert!(lit > 0, "the glyph paints some pixels");
}

/// Two moving clips that meet: A on [0, 2), B on [2, 5), over one provider.
fn two_clips(provider: &Arc<Recording>) -> Timeline {
    let part = |start, duration| {
        let source = ClipSource::Frames(provider.clone());
        clip(source, seconds(start, 1), seconds(duration, 1))
    };
    timeline(vec![video_track("v1", vec![part(0, 2), part(2, 3)])])
}

fn sequence_of(graph: &Graph) -> (Uid, Vec<SequenceClip>) {
    graph
        .nodes
        .iter()
        .find_map(|n| match &*n.kind {
            NodeKind::Sequence(s) => Some((n.uid, s.clips.clone())),
            _ => None,
        })
        .unwrap()
}

/// `graph` edited, and the source time it asks for at `at`.
fn asked(tl: &Timeline, graph: &Graph, edits: &[Edit], at: Time) -> (Vec<SequenceClip>, Time) {
    let provider = Recording::new(30);
    let (graph, _) = apply_edits(graph, edits).unwrap();
    shown(tl, &graph, at, Some(&provider));
    (sequence_of(&graph).1, *provider.times().last().unwrap())
}

#[test]
fn split_conserves_duration_and_moves_the_trim_forward() {
    let provider = Recording::new(30);
    let mut tl = two_clips(&provider);
    tl.video_tracks[0].clips[0].trim_start = seconds(10, 1);
    tl.video_tracks[0].clips[0].speed = Speed::Constant(rat(2, 1));
    let graph = graph_from_timeline(&tl, Uid(0)).unwrap();
    let (seq, _) = sequence_of(&graph);
    let edits = split_clip(&graph, seq, 0, seconds(3, 2)).unwrap();
    // The right piece's source follows its head at speed 2: 10 + 1.5·2.
    let (rows, source) = asked(&tl, &graph, &edits, seconds(3, 2));
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].duration + rows[1].duration, seconds(2, 1));
    assert_eq!(rows[1].start, seconds(3, 2));
    assert_eq!(source, seconds(13, 1));
    for (clip, at) in [(0, 0), (0, 2), (9, 1)] {
        assert!(split_clip(&graph, seq, clip, seconds(at, 1)).is_err());
    }
}

#[test]
fn ripple_trim_shifts_successors_by_the_end_delta() {
    let provider = Recording::new(30);
    let tl = two_clips(&provider);
    let graph = graph_from_timeline(&tl, Uid(0)).unwrap();
    let (seq, _) = sequence_of(&graph);
    let zero = seconds(0, 1);
    for (ripple, next) in [(true, 1), (false, 2)] {
        let edits = trim_clip(&graph, seq, 0, zero, seconds(-1, 1), ripple).unwrap();
        let (graph, _) = apply_edits(&graph, &edits).unwrap();
        let rows = sequence_of(&graph).1;
        assert_eq!(rows[0].duration, seconds(1, 1));
        assert_eq!(rows[1].start, seconds(next, 1), "ripple {ripple}");
    }
    // Shrinking the head moves its source time with it.
    let edits = trim_clip(&graph, seq, 1, seconds(1, 2), zero, false).unwrap();
    let (rows, source) = asked(&tl, &graph, &edits, seconds(5, 2));
    assert_eq!(rows[1].duration, seconds(5, 2));
    assert_eq!(source, seconds(1, 2));
}

#[test]
fn roll_moves_the_boundary_keeping_the_total() {
    let provider = Recording::new(30);
    let mut tl = two_clips(&provider);
    let graph = graph_from_timeline(&tl, Uid(0)).unwrap();
    let (seq, _) = sequence_of(&graph);
    let edits = roll_edit(&graph, seq, 0, seconds(1, 2)).unwrap();
    let (rows, source) = asked(&tl, &graph, &edits, seconds(5, 2));
    assert_eq!(rows[0].start + rows[0].duration, seconds(5, 2));
    assert_eq!(rows[1].start, seconds(5, 2));
    assert_eq!(rows[0].duration + rows[1].duration, seconds(5, 1));
    assert_eq!(source, seconds(1, 2), "the later clip's head follows");
    assert!(roll_edit(&graph, seq, 0, seconds(3, 1)).is_err());
    tl.video_tracks[0].clips[1].start = seconds(4, 1);
    let gapped = graph_from_timeline(&tl, Uid(0)).unwrap();
    let (seq, _) = sequence_of(&gapped);
    assert!(roll_edit(&gapped, seq, 0, seconds(1, 2)).is_err());
}

#[test]
fn a_timeline_is_refused_by_the_field_to_change() {
    let provider = Recording::new(3);
    let still = timeline(vec![video_track(
        "v1",
        vec![
            still_clip(seconds(0, 1), seconds(2, 1)),
            still_clip(seconds(2, 1), seconds(3, 1)),
        ],
    )]);
    assert!(still.validate().is_ok());
    type Break<'a> = &'a dyn Fn(&mut Timeline);
    let cases: [(&str, Break); 8] = [
        ("clips[1].start", &|t| {
            t.video_tracks[0].clips[1].start = seconds(1, 1)
        }),
        ("clips[0].opacity", &|t| {
            t.video_tracks[0].clips[0].opacity = Param::Constant(1.5)
        }),
        ("clips[0].opacity", &|t| {
            t.video_tracks[0].clips[0].opacity = Param::Animated(Track { keys: Vec::new() })
        }),
        ("clips[0].speed", &|t| {
            t.video_tracks[0].clips[0].speed = Speed::Constant(rat(0, 1))
        }),
        ("transition_in.duration", &|t| {
            t.video_tracks[0].clips[0].transition_in = Some(Transition {
                kind: TransitionKind::Crossfade,
                duration: seconds(99, 1),
            })
        }),
        // The segment [1, 5] over a 3 s source.
        ("clips[0].trim_start", &|t| {
            let source = ClipSource::Frames(provider.clone());
            let mut long = clip(source, seconds(0, 1), seconds(4, 1));
            long.trim_start = seconds(1, 1);
            t.video_tracks[0].clips = vec![long];
        }),
        ("clips[0].fade_in", &|t| {
            t.audio_tracks = vec![AudioTrack {
                name: "a".into(),
                disabled: false,
                clips: vec![AudioClip {
                    id: "a".into(),
                    start: seconds(0, 1),
                    duration: seconds(1, 1),
                    trim_start: seconds(0, 1),
                    speed: Speed::Constant(rat(1, 1)),
                    pitch: pixl_engine::pixl_audio::unit::ClipPitch::Follows,
                    gain: Param::Constant(1.0),
                    fade_in: Some(seconds(2, 1)),
                    fade_out: None,
                    fade_shape: FadeShape::Linear,
                }],
            }]
        }),
        // Equal-power ramps that would cross.
        ("clips[0].fade_out", &|t| {
            t.audio_tracks = vec![AudioTrack {
                name: "a".into(),
                disabled: false,
                clips: vec![faded(seconds(3, 5), seconds(3, 5))],
            }]
        }),
    ];
    for (want, break_it) in cases {
        let mut bad = still.clone();
        break_it(&mut bad);
        match bad.validate() {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert!(field.ends_with(want), "{field} for {want}")
            }
            other => panic!("{want}: {other:?}"),
        }
    }
}

#[test]
fn an_export_is_one_frame_a_time_and_its_manifest() {
    let tl = timeline(vec![video_track(
        "v1",
        vec![still_clip(seconds(0, 1), seconds(2, 1))],
    )]);
    let times = frame_times(&tl, seconds(0, 1), seconds(1, 1)).unwrap();
    assert_eq!(times.len(), 24, "[from, to)");
    let manifest = export_manifest(&tl, seconds(0, 1), seconds(1, 1), 256).unwrap();
    assert_eq!(manifest.entries.len(), 24);
    assert_eq!(manifest.entries[0].frame, 0);
    assert_eq!(manifest.entries[23].frame, 23);
    assert_eq!(manifest.entries[23].timecode, "00:00:00:23");
    assert_eq!(manifest.entries[23].bytes, 256);
    assert_eq!(manifest.fps, FrameRate::FPS_24);
    let last = frame_of(&tl, times[23], None);
    assert_eq!((last.rect.width, last.rect.height), (8, 8));
}

#[test]
fn an_empty_moment_renders_transparent_not_an_error() {
    let tl = timeline(vec![video_track(
        "v1",
        vec![still_clip(seconds(0, 1), seconds(2, 1))],
    )]);
    assert_eq!(px(&frame_of(&tl, seconds(30, 1), None), 4, 4), [0.0; 4]);
    let manifest = export_manifest(&tl, seconds(30, 1), seconds(721, 24), 0).unwrap();
    assert!(manifest.entries[0].active_clips.is_empty());
}

// ── Covered tracks ─────────────────────────────────────────────────────────

/// A source of one 8×8 sRGB-coded frame of `code` in memory, which says so
/// beforehand if `describes`, and counts the frames asked of it.
struct Decoder {
    code: u8,
    describes: bool,
    asked: AtomicUsize,
}

impl Decoder {
    fn frame_of(&self) -> MemoryFrame {
        MemoryFrame {
            width: 8,
            height: 8,
            layout: FrameLayout::Rgb {
                order: RgbOrder::Rgb,
                sample: FrameSample::U8,
                range: SignalRange::Full,
                alpha: PixelAlpha::None,
            },
            planes: vec![PlaneAt {
                offset: 0,
                stride: 24,
            }],
            fields: FrameFields::Progressive,
            colour: PixelColour::Space {
                space: ColourSpaceRef::Srgb,
            },
        }
    }
}

impl FrameProvider for Decoder {
    fn frame(&self, _at: Time) -> Result<Frame, PixlError> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        Ok(Frame::Memory {
            frame: self.frame_of(),
            bytes: Arc::new(vec![self.code; 8 * 8 * 3]),
        })
    }
    fn duration(&self) -> Time {
        seconds(10, 1)
    }
    fn size(&self) -> (u32, u32) {
        (8, 8)
    }
    fn describes(&self) -> Option<MemoryFrame> {
        self.describes.then(|| self.frame_of())
    }
}

/// The timeline's own type asks for a source; the graph reads the frames
/// through [`FrameProvider`].
impl FrameSource for Decoder {
    fn frame(&self, _at: Time) -> Result<Image, PixlError> {
        Err(PixlError::invalid("frame", "read through frame_sources"))
    }
    fn duration(&self) -> Time {
        seconds(10, 1)
    }
}

/// Of two tracks of frames, the lower is asked for none while the upper one
/// hides it: at full size, unmoved, unfaded, and saying its frames are opaque.
/// The picture is the one of sources that say nothing.
#[test]
fn a_track_under_an_opaque_one_is_not_decoded() {
    let decoder = |code, describes| {
        Arc::new(Decoder {
            code,
            describes,
            asked: AtomicUsize::new(0),
        })
    };
    let crossfade = Some(Transition {
        kind: TransitionKind::Crossfade,
        duration: seconds(1, 1),
    });
    // The name; the upper clip's opacity, offset and head; the time; and
    // whether the lower source is asked.
    let cases = [
        ("covered", 1.0, [0.0, 0.0], None, seconds(1, 1), false),
        (
            "after the fade",
            1.0,
            [0.0, 0.0],
            crossfade,
            seconds(2, 1),
            false,
        ),
        (
            "in the fade",
            1.0,
            [0.0, 0.0],
            crossfade,
            seconds(1, 2),
            true,
        ),
        ("moved", 1.0, [1.0, 0.0], None, seconds(1, 1), true),
        ("faded", 0.9, [0.0, 0.0], None, seconds(1, 1), true),
    ];
    for (name, opacity, offset, head, at, asked) in cases {
        let drawn = |describes| {
            let (low, high) = (decoder(40, describes), decoder(200, describes));
            let mut resources = Resources::empty();
            let tracks = [&low, &high].into_iter().enumerate().map(|(t, source)| {
                let shown = ClipSource::Frames(source.clone());
                let mut of = clip(shown, seconds(0, 1), seconds(4, 1));
                if t == 1 {
                    of.opacity = Param::Constant(opacity);
                    of.offset = Param::Constant(offset);
                    of.transition_in = head;
                }
                let provider: Arc<dyn FrameProvider> = source.clone();
                resources
                    .frame_sources
                    .insert(frame_source_key(t, 0), provider);
                video_track("v", vec![of])
            });
            let tl = timeline(tracks.collect());
            let report = render(RenderRequest {
                graph: graph_from_timeline(&tl, Uid(0)).unwrap().into(),
                outputs: vec!["image".into()],
                at,
                span: RenderSpan::Instant,
                roi: None,
                scale: Rational { num: 1, den: 1 },
                placement: Placement::Cpu,
                threads: Threads::Scoped(2),
                limits: None,
                cancel: None,
                cache: None,
                resources,
            })
            .unwrap();
            let Value::Image(image) = &report.outputs[0].1 else {
                panic!("an image");
            };
            let pixels: Vec<[u32; 4]> = (0..64)
                .map(|i| px(image, i % 8, i / 8).map(f32::to_bits))
                .collect();
            (pixels, low.asked.load(Ordering::SeqCst))
        };
        let (pixels, reads) = drawn(true);
        let (said_nothing, all_reads) = drawn(false);
        assert_eq!(reads, usize::from(asked), "{name}");
        assert_eq!(all_reads, 1, "{name}");
        assert_eq!(pixels, said_nothing, "{name}");
    }
}

/// SMPTE 12M's frame counts: drop-frame keeps to the clock by skipping two
/// numbers (four at 59.94) a minute, but each tenth.
#[test]
fn a_timecode_reads_back_as_its_frame() {
    let (ndf, df) = (FrameRate::FPS_30000_1001, FrameRate::FPS_5994);
    for (rate, text, frame) in [
        (FrameRate::FPS_24, "01:00:00:00", 86_400),
        (FrameRate::FPS_25, "00:00:01:24", 49),
        (ndf, "01:00:00:00", 108_000),
        (ndf, "00:00:59;29", 1_799),
        (ndf, "00:01:00;02", 1_800),
        (ndf, "00:10:00;00", 17_982),
        (ndf, "01:00:00;00", 107_892),
        (ndf, "23:59:59;29", 2_589_407),
        (df, "00:01:00;04", 3_600),
        (df, "01:00:00;00", 215_784),
        (FrameRate::FPS_30, "-00:00:02:01", -61),
    ] {
        let at = read_timecode(text, rate).unwrap();
        assert_eq!(at, seconds(frame * rate.fps.den, rate.fps.num), "{text}");
        assert_eq!(timecode(at, rate, text.contains(';')), text);
    }
    for (rate, text, field) in [
        (ndf, "00:01:00;00", "text"),
        (ndf, "00:01:00;01", "text"),
        (df, "00:01:00;03", "text"),
        (FrameRate::FPS_25, "00:00:00;00", "text"),
        (FrameRate::FPS_30, "00:00:00:30", "text"),
        (FrameRate::FPS_30, "00:60:00:00", "text"),
        (FrameRate::FPS_30, "0:00:00:00", "text"),
        (FrameRate::FPS_30, "00:00:00", "text"),
        (FrameRate::FPS_30, "00:00:00:+1", "text"),
    ] {
        match read_timecode(text, rate) {
            Err(PixlError::InvalidRequest { field: got, .. }) => assert_eq!(got, field, "{text}"),
            other => panic!("{text}: {other:?}"),
        }
    }
}

/// A second of sound "a" with equal-power fades of `up` and `down`.
fn faded(up: Time, down: Time) -> AudioClip {
    AudioClip {
        id: "a".into(),
        start: seconds(0, 1),
        duration: seconds(1, 1),
        trim_start: seconds(0, 1),
        speed: Speed::Constant(rat(1, 1)),
        pitch: pixl_engine::pixl_audio::unit::ClipPitch::Follows,
        gain: Param::Constant(1.0),
        fade_in: Some(up),
        fade_out: Some(down),
        fade_shape: FadeShape::EqualPower,
    }
}

/// An `EqualPower` clip's gain curve is a quarter sine in and a cosine out.
#[test]
fn equal_power_fades_lower_to_quarter_sines() {
    let mut tl = timeline(vec![video_track("v1", Vec::new())]);
    tl.audio_tracks = vec![AudioTrack {
        name: "a".into(),
        disabled: false,
        clips: vec![faded(seconds(1, 4), seconds(1, 2))],
    }];
    let format = TimelineAudio {
        rate: 48_000,
        channels: 2,
    };
    let graph = graph_from_timeline_with(&tl, Uid(7), Some(format), None).unwrap();
    let curve = graph
        .nodes
        .iter()
        .find(|n| n.name.ends_with("fade/value"))
        .map(|n| n.curves[0].curve.clone())
        .unwrap();
    let eighth = std::f64::consts::FRAC_PI_8;
    for (at, want) in [
        (seconds(0, 1), 0.0),
        (seconds(1, 8), (2.0 * eighth).sin()),
        (seconds(3, 8), 1.0),
        // A quarter and three quarters of the way out.
        (seconds(5, 8), eighth.cos()),
        (seconds(7, 8), (3.0 * eighth).cos()),
    ] {
        let got = curve.sample(at, "gain", &mut |_| Ok(0.0)).unwrap();
        assert!((got - want).abs() < 1e-12, "{at:?}: {got}, want {want}");
    }
}
