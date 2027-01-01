//! Port C of `docs/engine/model-ports.md`: a generative model, called
//! *between* renders, whose answer becomes layers of a [`Graph`].
//!
//! A client implements [`Maker`] over its own model or service, [`make`]
//! asks it, and [`place`] turns the [`Answer`] into [`Edit`]s and the
//! resources they read. A render never calls a maker, so it stays
//! repeatable, offline and free. The engine opens no socket, keeps nothing
//! and applies nothing: the caller applies the edits and stores the
//! [`Provenance`]. A client whose model answers later skips the trait,
//! builds the `Answer` itself and calls [`place`].

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::cancel::{Cancel, CancelToken};
use crate::color::grade::Blend;
use crate::error::PixlError;
use crate::graph::nodes::audio::{audio_mix::AudioMix, audio_source::AudioSource};
use crate::graph::nodes::composite::Composite;
use crate::graph::nodes::place::Place;
use crate::graph::nodes::still::Still;
use crate::graph::nodes::time::frame_source_read::FrameSourceRead;
use crate::graph::nodes::transform3::Transform3;
use crate::graph::{
    AudioValue, Edit, FrameProvider, Graph, Input, Node, NodeKind, Op, Resources, Uid, apply_edits,
    under,
};
use crate::image::Image;
use crate::request::Resampler;
use crate::time::{FrameRate, Time};

/// What is wanted. A maker's parts state their own place and size; these are
/// the frame they are made for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Task {
    /// A picture for a `(width, height)` canvas, in pixels.
    Picture {
        /// The canvas, `(width, height)` in pixels.
        size: (u32, u32),
        /// One part, or the maker's layers.
        form: Form,
    },
    /// Moving pictures, and their sound when the maker makes it.
    Video {
        /// The canvas, `(width, height)` in pixels.
        size: (u32, u32),
        /// How long the moving pictures last.
        duration: Time,
        /// Frames per second.
        rate: FrameRate,
        /// One part, or the maker's layers.
        form: Form,
    },
    /// Sound: speech, music, effects, or the stems of a reference.
    Sound {
        /// How long the sound lasts.
        duration: Time,
        /// Frames a second.
        rate: u32,
        /// Number of audio channels.
        channels: u16,
        /// One part, or the maker's layers.
        form: Form,
    },
    /// Changes to the graph itself: curves, paths, text, notes, parameters.
    Edits,
}

/// Whether one part is wanted or the maker's own layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Form {
    /// Exactly one part.
    Flat,
    /// As many parts as the maker makes, bottom first.
    Layers,
}

/// What a text is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WordsRole {
    /// What to make.
    Make,
    /// What to keep out.
    Avoid,
    /// Words to be spoken, sung or set, as they stand.
    Verbatim,
}

/// One text given to a maker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Words {
    /// What the text is for.
    pub role: WordsRole,
    /// The text itself.
    pub text: String,
}

/// What a reference is for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReferenceRole {
    /// The material to change, extend or take apart.
    Source,
    /// Where to change it: white is remade, black is kept.
    Mask,
    /// A guide, in the client's own words ("style", "pose", "voice").
    Guide(String),
}

/// What a reference holds. A picture states its colour (ICC or CICP).
#[derive(Clone)]
pub enum Material {
    /// A still picture.
    Picture(Arc<Image>),
    /// Moving pictures, frame by frame.
    Video(Arc<dyn FrameProvider>),
    /// Audio samples.
    Sound(Arc<AudioValue>),
}

/// One piece of material handed to a maker.
#[derive(Clone)]
pub struct Reference {
    /// What the maker is to do with it.
    pub role: ReferenceRole,
    /// The picture, video or sound itself.
    pub material: Material,
}

/// One question to a [`Maker`].
#[derive(Clone)]
pub struct Ask {
    /// What is wanted, and its size or length.
    pub task: Task,
    /// The texts, each with its role.
    pub words: Vec<Words>,
    /// Material to work from; may be empty.
    pub references: Vec<Reference>,
    /// Passed on; no promise is made of the answer. `None` states no seed.
    pub seed: Option<u64>,
    /// The client's own settings, never read by PIXL.
    pub settings: serde_json::Value,
}

/// A client's generative model.
pub trait Maker: Send + Sync {
    /// The model's name, stated in the [`Provenance`].
    fn id(&self) -> &str;
    /// Its version: a new version is a new result.
    fn version(&self) -> &str;
    /// Refuses, by field, an ask it cannot answer (`task`,
    /// `references[1].role`); called before [`Maker::make`].
    fn accepts(&self, ask: &Ask) -> Result<(), PixlError>;
    /// The answer's parts, bottom first. Looks at `cancel` between steps and
    /// returns `PixlError::Cancelled` when it is set.
    fn make(&self, ask: &Ask, cancel: &CancelToken) -> Result<Vec<Part>, PixlError>;
}

/// Where a part came from: enough to make it again, or to label it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// The maker's `id`.
    pub maker: String,
    /// The maker's `version`.
    pub version: String,
    /// The task it was asked.
    pub task: Task,
    /// The texts it was given.
    pub words: Vec<Words>,
    /// The seed it was given; `None` when none was stated.
    pub seed: Option<u64>,
    /// The settings it was given.
    pub settings: serde_json::Value,
}

/// Where a picture lies on the canvas, and how it covers what is under it.
#[derive(Debug, Clone, PartialEq)]
pub struct Cover {
    /// Its top left corner, in canvas pixels.
    pub at: [f64; 2],
    /// The size it is drawn at, in canvas pixels, above 0.
    pub size: [f64; 2],
    /// Read only when the size it is drawn at is not its own, or `at` is not
    /// whole.
    pub resampler: Resampler,
    /// How its colour mixes with what is under it.
    pub blend: Blend,
    /// `0..=1`, times the picture's own alpha.
    pub opacity: f32,
}

/// What one part of an answer holds.
#[derive(Clone)]
pub enum Content {
    /// Its colour stated by ICC or CICP, its alpha straight.
    Picture {
        /// The picture itself.
        image: Arc<Image>,
        /// Where it lies and how it covers.
        cover: Cover,
    },
    /// Its first frame plays at time 0 of the graph, and a render past its
    /// last is refused: retime it, or window it with a `Switch`.
    Video {
        /// The frames, read as the graph is rendered.
        frames: Arc<dyn FrameProvider>,
        /// Where they lie and how they cover.
        cover: Cover,
    },
    /// Its place in time is the sound's own `start`; `gain` is a factor.
    Sound {
        /// The samples, with their own start time.
        sound: Arc<AudioValue>,
        /// Multiplies the samples; 1.0 leaves them as they are.
        gain: f32,
    },
    /// Changes to the graph as the parts below this one left it.
    Edits(Vec<Edit>),
}

/// One layer of an answer.
#[derive(Clone)]
pub struct Part {
    /// The layer's name, given to its node.
    pub name: String,
    /// The picture, video, sound or edits.
    pub content: Content,
}

/// What a maker made, bottom first.
#[derive(Clone)]
pub struct Answer {
    /// What made the parts.
    pub by: Provenance,
    /// The layers, bottom first.
    pub parts: Vec<Part>,
}

/// Ask `maker`, and check that what it answers is of the kind asked for.
pub fn make(maker: &dyn Maker, ask: &Ask, cancel: &Arc<CancelToken>) -> Result<Answer, PixlError> {
    maker.accepts(ask)?;
    let watch = Cancel::of(Some(cancel));
    watch.check("make")?;
    let parts = maker.make(ask, cancel)?;
    watch.check("make")?;
    let form = match &ask.task {
        Task::Picture { form, .. } | Task::Video { form, .. } | Task::Sound { form, .. } => *form,
        Task::Edits => Form::Layers,
    };
    if parts.is_empty() || (form == Form::Flat && parts.len() != 1) {
        return Err(refused(
            maker,
            format!("{} parts, asked for {form:?}", parts.len()),
        ));
    }
    if let Some(p) = parts.iter().find(|p| {
        !matches!(
            (&ask.task, &p.content),
            (Task::Picture { .. }, Content::Picture { .. })
                | (
                    Task::Video { .. },
                    Content::Picture { .. } | Content::Video { .. } | Content::Sound { .. }
                )
                | (Task::Sound { .. }, Content::Sound { .. })
                | (Task::Edits, Content::Edits(_))
        )
    }) {
        return Err(refused(
            maker,
            format!("the part {:?} is not what the task asks for", p.name),
        ));
    }
    Ok(Answer {
        by: Provenance {
            maker: maker.id().to_string(),
            version: maker.version().to_string(),
            task: ask.task.clone(),
            words: ask.words.clone(),
            seed: ask.seed,
            settings: ask.settings.clone(),
        },
        parts,
    })
}

fn refused(maker: &dyn Maker, detail: String) -> PixlError {
    PixlError::Model {
        stage: "make".into(),
        detail: format!("{} {}: {detail}", maker.id(), maker.version()),
    }
}

/// The nodes an answer is laid over. Whatever reads one of them (an edge or
/// an output) reads the topmost part instead.
#[derive(Debug, Clone, PartialEq)]
pub struct Over {
    /// An Image node; needed by a picture or a video.
    pub picture: Option<Uid>,
    /// An Audio node; needed by a sound.
    pub sound: Option<MixOver>,
}

/// An Audio node and the mix a sound joins it in.
#[derive(Debug, Clone, PartialEq)]
pub struct MixOver {
    /// The Audio node a sound is laid over.
    pub uid: Uid,
    /// The mix's channel count.
    pub channels: u16,
    /// Frames a second.
    pub rate: u32,
}

/// Something a placed node reads by key.
#[derive(Clone)]
pub enum Supply {
    /// A still picture.
    Still(Arc<Image>),
    /// A source of video frames.
    Frames(Arc<dyn FrameProvider>),
    /// A sound's samples.
    Sound(Arc<AudioValue>),
}

/// An answer as changes to a graph. Undo is what `apply_edits` returns.
#[derive(Clone)]
pub struct Placed {
    /// The changes to apply to the graph, in order.
    pub edits: Vec<Edit>,
    /// What the new nodes read, by key.
    pub supplies: Vec<(String, Supply)>,
    /// Each picture, video and sound part's top node, bottom first.
    pub layers: Vec<(String, Uid)>,
    /// What made the answer.
    pub by: Provenance,
}

impl Placed {
    /// Hand the new nodes what they read.
    pub fn supply(&self, to: &mut Resources) {
        for (key, s) in &self.supplies {
            let key = key.clone();
            match s {
                Supply::Still(x) => drop(to.stills.insert(key, x.clone())),
                Supply::Frames(x) => drop(to.frame_sources.insert(key, x.clone())),
                Supply::Sound(x) => drop(to.audio_sources.insert(key, x.clone())),
            }
        }
    }
}

/// A copy of the graph and the edits that led to it.
struct Draft {
    graph: Graph,
    edits: Vec<Edit>,
}

impl Draft {
    fn apply(&mut self, edits: Vec<Edit>) -> Result<(), PixlError> {
        self.graph = apply_edits(&self.graph, &edits)?.0;
        self.edits.extend(edits);
        Ok(())
    }

    fn add(
        &mut self,
        uid: Uid,
        name: &str,
        kind: NodeKind,
        inputs: &[(&str, Uid)],
    ) -> Result<Uid, PixlError> {
        let inputs = inputs
            .iter()
            .map(|(port, from)| Input {
                port: (*port).to_string(),
                from: *from,
            })
            .collect();
        self.apply(vec![Edit::AddNode {
            index: self.graph.nodes.len(),
            node: Node {
                uid,
                name: name.to_string(),
                kind: kind.into(),
                curves: Vec::new(),
                inputs,
            },
        }])?;
        Ok(uid)
    }

    /// Everything that reads `from` reads `to`, which itself still reads
    /// `from`.
    fn lift(&mut self, from: Uid, to: Uid) -> Result<(), PixlError> {
        let readers = self
            .graph
            .nodes
            .iter()
            .filter(|n| n.uid != to && n.inputs.iter().any(|i| i.from == from))
            .map(|n| {
                let mut node = n.clone();
                for i in node.inputs.iter_mut().filter(|i| i.from == from) {
                    i.from = to;
                }
                Edit::ReplaceNode {
                    uid: node.uid,
                    node,
                }
            });
        let outputs = self
            .graph
            .outputs
            .iter()
            .filter(|o| o.from == from)
            .map(|o| Edit::SetOutput {
                name: o.name.clone(),
                from: Some(to),
            });
        let edits = readers.chain(outputs).collect();
        self.apply(edits)
    }
}

/// The edits that lay `answer` over the nodes `over` names, part on part,
/// and the resources they read. The new nodes' ids and keys are derived from
/// `namespace`: state a new one for each answer. Refused by field
/// (`parts[2].cover.opacity`), with nothing made.
pub fn place(
    answer: &Answer,
    graph: &Graph,
    over: &Over,
    namespace: Uid,
) -> Result<Placed, PixlError> {
    let mut draft = Draft {
        graph: graph.clone(),
        edits: Vec::new(),
    };
    for (field, uid) in [
        ("over.picture", over.picture),
        ("over.sound.uid", over.sound.as_ref().map(|s| s.uid)),
    ] {
        if let Some(uid) = uid
            && !graph.nodes.iter().any(|n| n.uid == uid)
        {
            return Err(PixlError::invalid(field, format!("no node has uid {uid}")));
        }
    }
    let mut below = over.clone();
    let mut supplies = Vec::new();
    let mut layers = Vec::new();
    for (i, part) in answer.parts.iter().enumerate() {
        let top = place_part(part, i, &mut draft, &mut below, namespace, &mut supplies)
            .map_err(|e| under(e, &format!("parts[{i}]")))?;
        layers.extend(top.map(|uid| (part.name.clone(), uid)));
    }
    Ok(Placed {
        edits: draft.edits,
        supplies,
        layers,
        by: answer.by.clone(),
    })
}

/// One part, over `below`, which it becomes; its top node, when it has one.
fn place_part(
    part: &Part,
    index: usize,
    draft: &mut Draft,
    below: &mut Over,
    namespace: Uid,
    supplies: &mut Vec<(String, Supply)>,
) -> Result<Option<Uid>, PixlError> {
    let uid = |what: &str| Uid::derive(namespace, &format!("parts/{index}/{what}"));
    let (source, key) = (uid("source"), uid("source").to_string());
    let (read, supply, (width, height), cover) = match &part.content {
        Content::Edits(edits) => {
            draft.apply(edits.clone())?;
            return Ok(None);
        }
        Content::Sound { sound, gain } => {
            let mix = below.sound.as_mut().ok_or_else(|| {
                PixlError::invalid("content", "a sound needs over.sound, the node it joins")
            })?;
            if sound.rate == 0
                || sound.channels == 0
                || !sound
                    .samples
                    .len()
                    .is_multiple_of(usize::from(sound.channels))
                || sound.samples.iter().any(|s| !s.is_finite())
            {
                return Err(PixlError::invalid(
                    "sound",
                    "whole frames of finite samples at a rate and channel count above 0",
                ));
            }
            let kind = AudioMix {
                channels: mix.channels,
                rate: mix.rate,
                gains: vec![1.0, *gain],
            };
            kind.validate()?;
            draft.add(
                source,
                &part.name,
                NodeKind::AudioSource(AudioSource {
                    key: key.clone(),
                    window: None,
                }),
                &[],
            )?;
            let top = draft.add(
                uid("mix"),
                &part.name,
                NodeKind::AudioMix(kind),
                &[("inputs", mix.uid), ("inputs", source)],
            )?;
            draft.lift(mix.uid, top)?;
            mix.uid = top;
            supplies.push((key, Supply::Sound(sound.clone())));
            return Ok(Some(top));
        }
        Content::Picture { image, cover } => {
            if image.data.len() != image.expected_len() || image.data.is_empty() {
                return Err(PixlError::invalid(
                    "image",
                    format!(
                        "holds {} bytes, where {} × {} × {} {:?} is {}",
                        image.data.len(),
                        image.width,
                        image.height,
                        image.channels,
                        image.depth,
                        image.expected_len()
                    ),
                ));
            }
            if image.meta.icc.is_none() && image.meta.cicp.is_none() {
                return Err(PixlError::invalid(
                    "image",
                    "states no colour — set meta.icc or meta.cicp",
                ));
            }
            (
                NodeKind::Still(Still { key: key.clone() }),
                Supply::Still(image.clone()),
                (image.width, image.height),
                cover,
            )
        }
        Content::Video { frames, cover } => (
            NodeKind::FrameSourceRead(FrameSourceRead { key: key.clone() }),
            Supply::Frames(frames.clone()),
            frames.size(),
            cover,
        ),
    };
    let under_it = below.picture.ok_or_else(|| {
        PixlError::invalid(
            "content",
            "a picture needs over.picture, the node it covers",
        )
    })?;
    let above_0 = |v: f64| v.is_finite() && v > 0.0;
    if width == 0 || height == 0 || !cover.size.iter().all(|&v| above_0(v)) {
        return Err(PixlError::invalid(
            "cover.size",
            "must be above 0, of a picture that has pixels",
        ));
    }
    if !cover.at.iter().all(|v| v.is_finite()) {
        return Err(PixlError::invalid("cover.at", "must be finite"));
    }
    let place = Place {
        resampler: cover.resampler,
    };
    let composite = Composite {
        blend: cover.blend.clone(),
        opacity: cover.opacity,
    };
    place
        .validate()
        .and_then(|()| composite.validate())
        .map_err(|e| under(e, "cover"))?;
    draft.add(source, &part.name, read, &[])?;
    let pose = draft.add(
        uid("pose"),
        &part.name,
        NodeKind::Transform3(Transform3 {
            translate: [cover.at[0], cover.at[1], 0.0],
            rotate: [0.0; 3],
            scale: [
                cover.size[0] / f64::from(width),
                cover.size[1] / f64::from(height),
                1.0,
            ],
            anchor: [0.0; 3],
        }),
        &[],
    )?;
    let placed = draft.add(
        uid("place"),
        &part.name,
        NodeKind::Place(place),
        &[("image", source), ("transform", pose)],
    )?;
    let top = draft.add(
        uid("composite"),
        &part.name,
        NodeKind::Composite(composite),
        &[("under", under_it), ("over", placed)],
    )?;
    draft.lift(under_it, top)?;
    below.picture = Some(top);
    supplies.push((key, supply));
    Ok(Some(top))
}
