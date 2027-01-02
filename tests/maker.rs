//! A client's generative model (port C, `docs/engine/model-ports.md`): an
//! answer's layers land where they state, the edits undo exactly, what they
//! were laid under still reads them, and each refusal names its field.

use pixl_engine::graph::nodes::audio::audio_source::AudioSource;
use pixl_engine::graph::nodes::crop::Crop;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    AudioValue, ColourState, Edit, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred,
    RenderRequest, RenderSpan, Resources, Uid, Value, apply_edits, render,
};
use pixl_engine::maker::*;
use pixl_engine::{
    Blend, CancelToken, Cicp, Depth, Image, Meta, PixlError, Rational, Resampler, Threads, Time,
};
use std::sync::Arc;

const CANVAS: Uid = Uid(1);
const TRACK: Uid = Uid(2);
const READER: Uid = Uid(3);
const NAMESPACE: Uid = Uid(99);

fn node(uid: Uid, kind: NodeKind, inputs: Vec<Input>) -> Node {
    Node {
        uid,
        name: String::new(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs,
    }
}

/// A grey canvas of 6 × 4 and a silent track, each an output, and a node
/// that reads the canvas.
fn graph() -> Graph {
    let output = |name: &str, from| Output {
        name: name.into(),
        from,
    };
    Graph {
        nodes: vec![
            node(
                CANVAS,
                NodeKind::Solid(Solid {
                    rect: Rect::new(0, 0, 6, 4),
                    rgb: [0.25; 3],
                    alpha: 1.0,
                    colour: ColourState {
                        headroom_nits: None,
                        referred: Referred::Display,
                        unbounded: false,
                    },
                }),
                Vec::new(),
            ),
            node(
                TRACK,
                NodeKind::AudioSource(AudioSource {
                    key: "track".into(),
                    window: None,
                }),
                Vec::new(),
            ),
            node(
                READER,
                NodeKind::Crop(Crop {
                    rect: Rect::new(1, 1, 3, 2),
                }),
                vec![Input {
                    port: "image".into(),
                    from: CANVAS,
                }],
            ),
        ],
        outputs: vec![
            output("picture", CANVAS),
            output("cut", READER),
            output("sound", TRACK),
        ],
    }
}

fn resources() -> Resources {
    let sound = |v: f32| AudioValue {
        samples: vec![v; 8],
        rate: 8,
        channels: 1,
        start: Time::ZERO,
    };
    Resources {
        stills: Default::default(),
        plugins: Default::default(),
        frame_sources: Default::default(),
        audio_sources: [("track".to_string(), Arc::new(sound(0.25)))].into(),
        files: Default::default(),
        model_sessions: Vec::new(),
        fonts: Default::default(),
        gpu_frames: Default::default(),
        meshes: Default::default(),
        pixels: Default::default(),
    }
}

fn made(graph: Graph, output: &str, span: RenderSpan, resources: Resources) -> Value {
    render(RenderRequest {
        graph: graph.into(),
        outputs: vec![output.into()],
        at: Time::ZERO,
        span,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .unwrap()
    .outputs
    .remove(0)
    .1
}

/// The first channel of a picture output.
fn red(graph: Graph, output: &str, resources: Resources) -> Vec<f32> {
    match made(graph, output, RenderSpan::Instant, resources) {
        Value::Image(i) => i.rgb.cpu().unwrap().iter().step_by(3).copied().collect(),
        other => panic!("not a picture: {other:?}"),
    }
}

/// A 2 × 2 sRGB picture of one 8-bit code.
fn flat(code: u8) -> Image {
    Image {
        width: 2,
        height: 2,
        channels: 3,
        depth: Depth::Eight,
        data: vec![code; 12],
        meta: Meta {
            cicp: Some(Cicp {
                primaries: 1,
                transfer: 13,
                matrix: 0,
                full_range: true,
            }),
            ..Meta::default()
        },
    }
}

fn picture(name: &str, code: u8, at: [f64; 2], opacity: f32) -> Part {
    Part {
        name: name.into(),
        content: Content::Picture {
            image: Arc::new(flat(code)),
            cover: Cover {
                at,
                size: [2.0, 2.0],
                resampler: Resampler::Bilinear,
                blend: Blend::NORMAL,
                opacity,
            },
        },
    }
}

fn sound(v: f32, gain: f32) -> Part {
    Part {
        name: "voice".into(),
        content: Content::Sound {
            sound: Arc::new(AudioValue {
                samples: vec![v; 8],
                rate: 8,
                channels: 1,
                start: Time::ZERO,
            }),
            gain,
        },
    }
}

/// Answers the parts it holds; one named "cancel" has the call cancelled
/// while it works.
struct Holds(Vec<Part>);

impl Maker for Holds {
    fn id(&self) -> &str {
        "holds"
    }
    fn version(&self) -> &str {
        "1"
    }
    fn accepts(&self, ask: &Ask) -> Result<(), PixlError> {
        if ask.words.is_empty() {
            return Err(PixlError::invalid("words", "none"));
        }
        Ok(())
    }
    fn make(&self, _: &Ask, cancel: &CancelToken) -> Result<Vec<Part>, PixlError> {
        if self.0.iter().any(|p| p.name == "cancel") {
            cancel.cancel();
        }
        Ok(self.0.clone())
    }
}

fn ask(task: Task) -> Ask {
    Ask {
        task,
        words: vec![Words {
            role: WordsRole::Make,
            text: "a square".into(),
        }],
        references: Vec::new(),
        seed: Some(7),
        settings: serde_json::json!({ "steps": 4 }),
    }
}

const PICTURE: Task = Task::Picture {
    size: (6, 4),
    form: Form::Layers,
};

fn answer(parts: Vec<Part>) -> Answer {
    make(&Holds(parts), &ask(PICTURE), &CancelToken::new()).unwrap()
}

fn over() -> Over {
    Over {
        picture: Some(CANVAS),
        sound: Some(MixOver {
            uid: TRACK,
            channels: 1,
            rate: 8,
        }),
    }
}

#[test]
fn layers_land_where_they_state_and_the_edits_undo() {
    // White over the grey at half weight, then black over part of it.
    let answer = answer(vec![
        picture("white", 255, [1.0, 1.0], 0.5),
        picture("black", 0, [2.0, 2.0], 1.0),
    ]);
    assert_eq!(
        (answer.by.maker.as_str(), answer.by.seed),
        ("holds", Some(7))
    );
    let before = graph();
    let placed = place(&answer, &before, &over(), NAMESPACE).unwrap();
    let names: Vec<_> = placed.layers.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["white", "black"]);

    let (after, undo) = apply_edits(&before, &placed.edits).unwrap();
    let mut res = resources();
    placed.supply(&mut res);
    let (g, w) = (0.25, 0.625);
    #[rustfmt::skip]
    let want = [
        g, g,   g,   g,   g, g,
        g, w,   w,   g,   g, g,
        g, w,   0.0, 0.0, g, g,
        g, g,   0.0, 0.0, g, g,
    ];
    let near = |got: &[f32], want: &[f32]| {
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!((a - b).abs() < 1e-5, "sample {i}: {a}, want {b}");
        }
    };
    near(&red(after.clone(), "picture", res.clone()), &want);
    // The node that read the canvas reads the layers over it.
    near(&red(after.clone(), "cut", res), &[w, w, g, w, 0.0, 0.0]);
    assert_eq!(apply_edits(&after, &undo).unwrap().0, before);
}

#[test]
fn a_sound_joins_the_mix_at_its_gain() {
    let mut answer = answer(vec![picture("unused", 0, [0.0; 2], 1.0)]);
    answer.parts = vec![sound(0.5, 0.5)];
    let placed = place(&answer, &graph(), &over(), NAMESPACE).unwrap();
    let (after, _) = apply_edits(&graph(), &placed.edits).unwrap();
    let mut res = resources();
    placed.supply(&mut res);
    let span = RenderSpan::Interval {
        duration: Time::seconds(Rational { num: 1, den: 1 }),
    };
    match made(after, "sound", span, res) {
        Value::Audio(a) => assert_eq!(a.samples, vec![0.5; 8]),
        other => panic!("not a sound: {other:?}"),
    }
}

#[test]
fn edits_apply_over_the_parts_below_them() {
    let mut answer = answer(vec![picture("white", 255, [0.0; 2], 1.0)]);
    let top = place(&answer, &graph(), &over(), NAMESPACE).unwrap().layers[0].1;
    answer.parts.push(Part {
        name: "fade".into(),
        content: Content::Edits(vec![Edit::SetParam {
            uid: top,
            path: "/opacity".into(),
            value: serde_json::json!(0.0),
        }]),
    });
    let placed = place(&answer, &graph(), &over(), NAMESPACE).unwrap();
    let (after, _) = apply_edits(&graph(), &placed.edits).unwrap();
    let mut res = resources();
    placed.supply(&mut res);
    assert_eq!(red(after, "picture", res), vec![0.25; 24]);
}

#[test]
fn a_placement_is_refused_by_field() {
    let untagged = || {
        let mut image = flat(0);
        image.meta = Meta::default();
        image
    };
    let short = || {
        let mut image = flat(0);
        image.data.pop();
        image
    };
    let with = |image: Image| {
        let mut p = picture("p", 0, [0.0; 2], 1.0);
        if let Content::Picture { image: i, .. } = &mut p.content {
            *i = Arc::new(image);
        }
        p
    };
    let sized = |size: [f64; 2]| {
        let mut p = picture("p", 0, [0.0; 2], 1.0);
        if let Content::Picture { cover, .. } = &mut p.content {
            cover.size = size;
        }
        p
    };
    let nowhere = Over {
        picture: None,
        sound: None,
    };
    let absent = Over {
        picture: Some(Uid(1234)),
        sound: None,
    };
    let plain = || picture("p", 0, [0.0; 2], 1.0);
    let missing = Part {
        name: "e".into(),
        content: Content::Edits(vec![Edit::Rename {
            uid: Uid(1234),
            name: String::new(),
        }]),
    };
    for (part, over, field) in [
        (with(untagged()), over(), "parts[0].image"),
        (with(short()), over(), "parts[0].image"),
        (sized([0.0, 2.0]), over(), "parts[0].cover.size"),
        (
            picture("p", 0, [f64::NAN, 0.0], 1.0),
            over(),
            "parts[0].cover.at",
        ),
        (
            picture("p", 0, [0.0; 2], 1.5),
            over(),
            "parts[0].cover.opacity",
        ),
        (sound(f32::NAN, 1.0), over(), "parts[0].sound"),
        (sound(0.0, -1.0), over(), "parts[0].gains[1]"),
        (missing, over(), "parts[0].edits[0].uid"),
        (plain(), nowhere.clone(), "parts[0].content"),
        (sound(0.0, 1.0), nowhere, "parts[0].content"),
        (plain(), absent, "over.picture"),
    ] {
        let mut a = answer(vec![plain()]);
        a.parts = vec![part];
        match place(&a, &graph(), &over, NAMESPACE).map(|_| ()) {
            Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field),
            other => panic!("{field}: {other:?}"),
        }
    }
    // A second answer under the same namespace would take the first's ids.
    let a = answer(vec![plain()]);
    let once = place(&a, &graph(), &over(), NAMESPACE).unwrap();
    let (after, _) = apply_edits(&graph(), &once.edits).unwrap();
    assert!(place(&a, &after, &over(), NAMESPACE).is_err());
}

#[test]
fn an_answer_of_another_kind_is_refused_and_a_cancel_leaves_nothing() {
    let flat_picture = Task::Picture {
        size: (6, 4),
        form: Form::Flat,
    };
    let part = |name: &str| picture(name, 0, [0.0; 2], 1.0);
    for (parts, task) in [
        (Vec::new(), PICTURE),
        (vec![part("a"), part("b")], flat_picture),
        (vec![sound(0.0, 1.0)], PICTURE),
        (vec![part("a")], Task::Edits),
    ] {
        let got = make(&Holds(parts), &ask(task), &CancelToken::new());
        assert!(matches!(got, Err(PixlError::Model { stage, .. }) if stage == "make"));
    }
    let mut wordless = ask(PICTURE);
    wordless.words.clear();
    let got = make(&Holds(vec![part("a")]), &wordless, &CancelToken::new());
    assert!(matches!(got, Err(PixlError::InvalidRequest { field, .. }) if field == "words"));
    let got = make(
        &Holds(vec![part("cancel")]),
        &ask(PICTURE),
        &CancelToken::new(),
    );
    assert!(matches!(got, Err(PixlError::Cancelled { .. })));
}
