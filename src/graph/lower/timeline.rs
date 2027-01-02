//! A [`Timeline`] as a [`Graph`] (replaces `video::render_at`'s document
//! building) and the pure export plan (replaces `render_range`).
//!
//! Per video track (bottom first; a disabled one is left out), under
//! `video_tracks/<t>/`: one `Sequence` whose rows are the clips, composited
//! over the tracks below by a `Composite`. Per clip `clips/<c>/`:
//!
//! - **Source**: `Still { key }` or `FrameSourceRead { key }` (the keys are
//!   [`still_key`] and [`frame_source_key`]; the caller puts the pictures
//!   in `Resources::stills` / `frame_sources`), or a title: a document `Text`
//!   layer's content (`document::layer_content_to_nodes`).
//! - **Time**: a `Retime` for a moving clip — forward from `trim_start` at
//!   the clip's speed (a ramp's keys moved to track time), backward from the
//!   segment's high end, held by `clamp` at a freeze point; under it a
//!   `FlowFrames` when the clip asks for frames between its source's.
//! - **Geometry**: the clip's `offset` as a `Transform3` + `Place`
//!   (`Orthographic`, `Bilinear`); keyframes are curves on its translation.
//! - **Row**: the clip's `opacity` (a curve when animated) and a transition
//!   at each end (crossfade, dip, wipe, slide or zoom, each at its own end only).
//!
//! A track's grade is a `GradeOps` per stage over everything composited up
//! to and including the track, chosen by a `Switch` only where a clip of the
//! track is playing (a plain `Normal`, opacity-1, unmasked layer; anything
//! else is refused by `video_tracks[t].grade`). Audio clips become
//! `AudioSource → AudioGain (gain) → AudioGain (fades)` into one
//! `AudioMix`, output `"audio"`, when the audio format is stated
//! ([`TimelineAudio`]).
//!
//! Outputs: `"image"` (and `"audio"`). An export is the caller rendering
//! each of [`frame_times`] and keeping the pictures beside
//! [`export_manifest`].

use super::document::layer_content_to_nodes;
use super::master::{GraphMaster, graph_with_master};
use super::{LowerBuilder, leaf, param_curve};
use crate::color::grade::Blend;
use crate::document::{DocumentLayer, DocumentLayerKind};
use crate::error::PixlError;
use crate::graph::curve::{Curve, Interp, Key};
use crate::graph::nodes::{
    audio::{
        audio_gain::AudioGain,
        audio_mix::AudioMix,
        audio_source::{AudioSource, AudioWindow},
    },
    composite::Composite,
    constant::Constant,
    crop::Crop,
    grade_ops::GradeOps,
    motion::flow_frames::FlowFrames,
    place::Place,
    retime::Retime,
    solid::Solid,
    still::Still,
    time::{
        frame_source_read::FrameSourceRead,
        sequence::{EdgeTransition, Sequence, SequenceClip},
        switch::Switch,
        transition::fade_curve,
    },
    transform3::Transform3,
};
use crate::graph::{ColourState, Graph, NodeKind, Rect, Referred, Uid};
use crate::request::Resampler;
use crate::time::{FrameRate, Rational, Time};
use crate::video::{
    Between, Clip, ClipSource, ExportManifest, MAX_RANGE_FRAMES, ManifestEntry, Param, Timeline,
    Transition, TransitionKind, clip_at, identity_transform,
};
use pixl_audio::unit::FadeShape;

const DISPLAY: ColourState = ColourState {
    headroom_nits: None,
    referred: Referred::Display,
    unbounded: false,
};

/// The audio the graph makes: PCM at `rate` frames a second in `channels`
/// channels. The block's length is the render's `RenderSpan::Interval`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimelineAudio {
    /// Frames per second (Hz).
    pub rate: u32,
    /// Channels in each frame.
    pub channels: u16,
}

/// The `Resources::frame_sources` key of a `Frames` clip.
pub fn frame_source_key(track: usize, clip: usize) -> String {
    format!("video_tracks[{track}].clips[{clip}]")
}

/// The `Resources::stills` key of a `Still` clip.
pub fn still_key(track: usize, clip: usize) -> String {
    frame_source_key(track, clip)
}

/// [`graph_from_timeline_with`] for a timeline with no audio tracks.
pub fn graph_from_timeline(timeline: &Timeline, namespace: Uid) -> Result<Graph, PixlError> {
    graph_from_timeline_with(timeline, namespace, None, None)
}

/// `timeline` as a graph. Audio clips need `audio` (their rate, channels
/// are the caller's to state; render with `RenderSpan::Interval`): a timeline with audio
/// clips and `audio = None` is refused by `audio_tracks`. `master` takes
/// the `"image"` output through a master
/// ([`super::master::graph_with_master`]): one curve for every frame.
pub fn graph_from_timeline_with(
    timeline: &Timeline,
    namespace: Uid,
    audio: Option<TimelineAudio>,
    master: Option<&GraphMaster>,
) -> Result<Graph, PixlError> {
    timeline.validate()?;
    let has_audio = timeline
        .audio_tracks
        .iter()
        .any(|t| !t.disabled && !t.clips.is_empty());
    if has_audio && audio.is_none() {
        return Err(PixlError::invalid(
            "audio_tracks",
            "the timeline has audio clips; state their format with graph_from_timeline_with",
        ));
    }
    let mut b = LowerBuilder::new(namespace);
    let canvas = Rect::new(0, 0, timeline.width, timeline.height);
    let mut acc = b.add(
        "canvas",
        NodeKind::Solid(Solid {
            rect: canvas,
            rgb: [0.0; 3],
            alpha: 0.0,
            colour: DISPLAY,
        }),
        &[],
        Vec::new(),
    );
    for (ti, track) in timeline.video_tracks.iter().enumerate() {
        if track.disabled || track.clips.is_empty() {
            continue;
        }
        let p = format!("video_tracks/{ti}");
        let mut rows = Vec::new();
        let mut curves = Vec::new();
        let mut ports: Vec<(String, Uid)> = Vec::new();
        for (ci, clip) in track.clips.iter().enumerate() {
            let (row, row_curves, picture) =
                lower_clip(&mut b, &p, ti, ci, clip, (timeline.width, timeline.height))?;
            curves.extend(
                row_curves
                    .into_iter()
                    .map(|(leaf_name, c)| leaf(&format!("/clips/{ci}/{leaf_name}"), c)),
            );
            rows.push(row);
            ports.push((format!("clip{ci}"), picture));
        }
        let inputs: Vec<(&str, Uid)> = ports.iter().map(|(n, u)| (n.as_str(), *u)).collect();
        let seq = b.add(
            &format!("{p}/sequence"),
            NodeKind::Sequence(Sequence {
                canvas: [timeline.width, timeline.height],
                colour: DISPLAY,
                clips: rows,
            }),
            &inputs,
            curves,
        );
        acc = b.add(
            &format!("{p}/composite"),
            NodeKind::Composite(Composite {
                blend: Blend::NORMAL,
                opacity: 1.0,
            }),
            &[("under", acc), ("over", seq)],
            Vec::new(),
        );
        if let Some(grade) = &track.grade {
            let mut graded = acc;
            for (li, gl) in grade.layers.iter().enumerate().filter(|(_, l)| l.enabled) {
                if gl.mask.is_some() || gl.blend != Blend::NORMAL || gl.opacity != 1.0 {
                    return Err(PixlError::invalid(
                        &format!("video_tracks[{ti}].grade.layers[{li}]"),
                        "a track grade layer lowers as plain stages: Normal blend, opacity 1, no mask",
                    ));
                }
                for (si, stage) in gl.stages.iter().enumerate() {
                    graded = b.add(
                        &format!("{p}/grade/{li}/{si}"),
                        NodeKind::GradeOps(GradeOps {
                            space: stage.space.clone(),
                            ops: stage.ops.clone(),
                        }),
                        &[("image", graded)],
                        Vec::new(),
                    );
                }
            }
            if graded != acc {
                acc = b.add(
                    &format!("{p}/graded"),
                    NodeKind::Switch(Switch {
                        inputs: 2,
                        selector: 0.0,
                    }),
                    &[("input0", acc), ("input1", graded)],
                    vec![leaf("/selector", playing(track.clips.iter()))],
                );
            }
        }
    }
    // Clips may hang over the edge; the timeline's picture is its canvas.
    let framed = b.add(
        "frame",
        NodeKind::Crop(Crop { rect: canvas }),
        &[("image", acc)],
        Vec::new(),
    );
    let mut outputs = vec![("image", framed)];
    if let Some(format) = audio.filter(|_| has_audio) {
        outputs.push(("audio", lower_audio(&mut b, timeline, format)?));
    }
    let graph = b.finish(&outputs);
    match master {
        Some(master) => graph_with_master(graph, "image", namespace, master),
        None => Ok(graph),
    }
}

/// The row, its animated leaves and the picture node of one clip.
#[allow(clippy::type_complexity)]
fn lower_clip(
    b: &mut LowerBuilder,
    track_path: &str,
    ti: usize,
    ci: usize,
    clip: &Clip,
    canvas: (u32, u32),
) -> Result<(SequenceClip, Vec<(&'static str, Curve)>, Uid), PixlError> {
    let p = format!("{track_path}/clips/{ci}");
    let field = |what: &str| format!("video_tracks[{ti}].clips[{ci}].{what}");
    let (source, moving) = match &clip.source {
        ClipSource::Still(_) => (
            b.add(
                &format!("{p}/source"),
                NodeKind::Still(Still {
                    key: still_key(ti, ci),
                }),
                &[],
                Vec::new(),
            ),
            false,
        ),
        ClipSource::Frames(_) => (
            b.add(
                &format!("{p}/source"),
                NodeKind::FrameSourceRead(FrameSourceRead {
                    key: frame_source_key(ti, ci),
                }),
                &[],
                Vec::new(),
            ),
            true,
        ),
        ClipSource::Title {
            text,
            at,
            size_px,
            colour,
            font,
        } => (
            layer_content_to_nodes(
                &DocumentLayer {
                    name: clip.name.clone(),
                    enabled: true,
                    opacity: 1.0,
                    blend: Blend::NORMAL,
                    mask: None,
                    transform: identity_transform([0.0, 0.0]),
                    kind: DocumentLayerKind::Text {
                        text: text.clone(),
                        at: *at,
                        size_px: *size_px,
                        colour: *colour,
                        font: font.clone(),
                        frames: Vec::new(),
                    },
                    styles: Vec::new(),
                    liquify: Vec::new(),
                },
                (canvas.0, canvas.1),
                None,
                &format!("{p}/source"),
                None,
                b,
            )?,
            false,
        ),
    };
    let mut picture = source;
    if let (
        Between::Flow {
            rate,
            block,
            search,
        },
        ClipSource::Frames(frames),
    ) = (clip.between, &clip.source)
    {
        picture = b.add(
            &format!("{p}/between"),
            NodeKind::FlowFrames(FlowFrames {
                rate,
                last: last_frame(frames.duration(), rate),
                block,
                search,
            }),
            &[("source", picture)],
            Vec::new(),
        );
    }
    if moving {
        // From the segment's low end on, or from its high end back. The clip's
        // speed runs from its start, the Retime's from 0: what it reads up to
        // the start is taken off the offset.
        let high = clip.trim_start + clip.speed.passed(clip.duration);
        let (from, speed, clamp) = if clip.reverse {
            let clamp = clip.freeze_at.map(|f| [f, high]);
            (high, clip.speed.reversed(), clamp)
        } else {
            let clamp = clip.freeze_at.map(|f| [clip.trim_start, f]);
            (clip.trim_start, clip.speed.clone(), clamp)
        };
        let offset = from + speed.passed(Time::ZERO - clip.start);
        let speed = speed.later(clip.start);
        picture = b.add(
            &format!("{p}/retime"),
            NodeKind::Retime(Retime {
                offset,
                speed,
                clamp,
            }),
            &[("source", picture)],
            Vec::new(),
        );
    }
    if !matches!(&clip.offset, Param::Constant([0.0, 0.0])) {
        let (base, curves) = match &clip.offset {
            Param::Constant(v) => ([f64::from(v[0]), f64::from(v[1]), 0.0], Vec::new()),
            animated => (
                [0.0; 3],
                (0..2)
                    .map(|c| {
                        Ok(leaf(
                            &format!("/translate/{c}"),
                            param_curve(animated, |v| f64::from(v[c]), &field("offset"))?,
                        ))
                    })
                    .collect::<Result<Vec<_>, PixlError>>()?,
            ),
        };
        let at = b.add(
            &format!("{p}/offset"),
            NodeKind::Transform3(Transform3 {
                translate: base,
                rotate: [0.0; 3],
                scale: [1.0; 3],
                anchor: [0.0; 3],
            }),
            &[],
            curves,
        );
        picture = b.add(
            &format!("{p}/place"),
            NodeKind::Place(Place {
                resampler: Resampler::Bilinear,
            }),
            &[("image", picture), ("transform", at)],
            Vec::new(),
        );
    }
    let mut animated = Vec::new();
    let opacity = match &clip.opacity {
        Param::Constant(v) => *v,
        p @ Param::Animated(_) => {
            animated.push((
                "opacity",
                param_curve(p, |v| f64::from(*v), &field("opacity"))?,
            ));
            1.0
        }
    };
    let edge = |t: Option<Transition>| match t {
        None => EdgeTransition::Cut,
        Some(Transition {
            kind: TransitionKind::Crossfade,
            duration,
        }) => EdgeTransition::Crossfade { duration },
        Some(Transition {
            kind: TransitionKind::DipToColour(colour),
            duration,
        }) => EdgeTransition::DipToColour { duration, colour },
        Some(Transition {
            kind: TransitionKind::Wipe { degrees, softness },
            duration,
        }) => EdgeTransition::Wipe {
            duration,
            degrees,
            softness,
        },
        Some(Transition {
            kind: TransitionKind::Slide { side },
            duration,
        }) => EdgeTransition::Slide { duration, side },
        Some(Transition {
            kind: TransitionKind::Zoom { scale, resampler },
            duration,
        }) => EdgeTransition::Zoom {
            duration,
            scale,
            resampler,
        },
    };
    Ok((
        SequenceClip {
            start: clip.start,
            duration: clip.duration,
            opacity,
            transition_in: edge(clip.transition_in),
            transition_out: edge(clip.transition_out),
        },
        animated,
        picture,
    ))
}

/// When the last frame of a source of `duration` at `rate` is.
fn last_frame(duration: Time, rate: FrameRate) -> Time {
    let frames = duration.to_rational() * rate.fps;
    let last = (frames.num + frames.den - 1).div_euclid(frames.den.max(1)) - 1;
    Time::seconds(
        Rational {
            num: last.max(0),
            den: 1,
        } / rate.fps,
    )
}

/// 1 while a clip of `clips` is playing, 0 otherwise: a Step curve.
fn playing<'a>(clips: impl Iterator<Item = &'a Clip>) -> Curve {
    let mut spans: Vec<(Time, Time)> = Vec::new();
    for c in clips {
        match spans.last_mut() {
            Some(last) if last.1 == c.start => last.1 = c.end(),
            _ => spans.push((c.start, c.end())),
        }
    }
    let mut keys = Vec::new();
    if let Some((first, _)) = spans.first() {
        // Held before the first key: off before the first clip.
        keys.push(Key {
            at: *first - Time::from_seconds_f64(1.0),
            value: 0.0,
            interp: Interp::Step,
        });
    }
    for (a, z) in spans {
        keys.extend([
            Key {
                at: a,
                value: 1.0,
                interp: Interp::Step,
            },
            Key {
                at: z,
                value: 0.0,
                interp: Interp::Step,
            },
        ]);
    }
    Curve::Keys(keys)
}

/// The audio clips as sources, gains and fades into one mix.
fn lower_audio(
    b: &mut LowerBuilder,
    timeline: &Timeline,
    format: TimelineAudio,
) -> Result<Uid, PixlError> {
    let step = Time::from_seconds_f64(0.01);
    let mut mixed: Vec<Uid> = Vec::new();
    for (ti, track) in timeline.audio_tracks.iter().enumerate() {
        if track.disabled {
            continue;
        }
        for (ci, clip) in track.clips.iter().enumerate() {
            let p = format!("audio_tracks/{ti}/clips/{ci}");
            let mut cur = b.add(
                &format!("{p}/source"),
                NodeKind::AudioSource(AudioSource {
                    key: clip.id.clone(),
                    window: Some(AudioWindow {
                        start: clip.start,
                        duration: clip.duration,
                        source_offset: clip.trim_start,
                        speed: clip.speed.clone(),
                        pitch: clip.pitch,
                    }),
                }),
                &[],
                Vec::new(),
            );
            let gain_stage = |b: &mut LowerBuilder, name: &str, cur: Uid, curve: Curve| {
                let g = b.add(
                    &format!("{p}/{name}/value"),
                    NodeKind::Constant(Constant { value: 1.0 }),
                    &[],
                    vec![leaf("/value", curve)],
                );
                b.add(
                    &format!("{p}/{name}"),
                    NodeKind::AudioGain(AudioGain { step }),
                    &[("audio", cur), ("gain", g)],
                    Vec::new(),
                )
            };
            let field = format!("audio_tracks[{ti}].clips[{ci}].gain");
            if clip.gain != Param::Constant(1.0) {
                cur = gain_stage(
                    b,
                    "gain",
                    cur,
                    param_curve(&clip.gain, |v| f64::from(*v), &field)?,
                );
            }
            if clip.fade_in.is_some() || clip.fade_out.is_some() {
                let mut ramps =
                    fade_curve(clip.start, clip.duration, clip.fade_in, clip.fade_out);
                let shaped = match clip.fade_shape {
                    FadeShape::Linear => Interp::Linear,
                    FadeShape::EqualPower => Interp::EqualPower,
                };
                if let Curve::Keys(keys) = &mut ramps {
                    keys.iter_mut().for_each(|k| k.interp = shaped.clone());
                }
                cur = gain_stage(b, "fade", cur, ramps);
            }
            mixed.push(cur);
        }
    }
    let inputs: Vec<(&str, Uid)> = mixed.iter().map(|u| ("inputs", *u)).collect();
    Ok(b.add(
        "audio/mix",
        NodeKind::AudioMix(AudioMix {
            channels: format.channels,
            rate: format.rate,
            gains: vec![1.0; mixed.len()],
        }),
        &inputs,
        Vec::new(),
    ))
}

/// The instants a range `[from, to)` renders at: frame `k` is `k / fps`
/// seconds exactly, for `k` from `from.frame_index(fps)` to `to`'s,
/// exclusive. Refused by `to` when it precedes `from` or the range holds
/// more than `MAX_RANGE_FRAMES`.
pub fn frame_times(timeline: &Timeline, from: Time, to: Time) -> Result<Vec<Time>, PixlError> {
    timeline.validate()?;
    from.validate("from")?;
    to.validate("to")?;
    let fps = timeline.fps;
    let (first, last) = (from.frame_index(fps), to.frame_index(fps));
    if last < first {
        return Err(PixlError::invalid(
            "to",
            format!(
                "range end {}s precedes its start {}s",
                to.to_f64(),
                from.to_f64()
            ),
        ));
    }
    // Saturating: the two indices may be `i64`'s ends.
    let frames = last.saturating_sub(first);
    if frames > MAX_RANGE_FRAMES {
        return Err(PixlError::invalid(
            "to",
            format!(
                "the range is {frames} frames; at most {MAX_RANGE_FRAMES} in one export — split it"
            ),
        ));
    }
    Ok((first..last)
        .map(|k| {
            Time::seconds(Rational::reduced(
                i128::from(k) * i128::from(fps.fps.den),
                i128::from(fps.fps.num),
            ))
        })
        .collect())
}

/// The manifest of an export over [`frame_times`]: the rate, the canvas
/// and one entry per frame (index, timecode, the clips playing). The pixels
/// are the caller's; `bytes_per_frame` is the size of one rendered frame
/// as the caller keeps it.
pub fn export_manifest(
    timeline: &Timeline,
    from: Time,
    to: Time,
    bytes_per_frame: u64,
) -> Result<ExportManifest, PixlError> {
    let fps = timeline.fps;
    let entries = frame_times(timeline, from, to)?
        .into_iter()
        .map(|at| ManifestEntry {
            frame: at.frame_index(fps),
            timecode: crate::time::timecode(at, fps, fps.is_drop_frame_rate()),
            at,
            active_clips: active_clips(timeline, at),
            bytes: bytes_per_frame,
        })
        .collect();
    Ok(ExportManifest {
        fps,
        width: timeline.width,
        height: timeline.height,
        entries,
    })
}

/// The names of the clips playing at `at`, one per enabled track.
fn active_clips(timeline: &Timeline, at: Time) -> Vec<String> {
    timeline
        .video_tracks
        .iter()
        .enumerate()
        .filter(|(_, t)| !t.disabled)
        .filter_map(|(ti, t)| {
            let ci = clip_at(t, at)?.clip_index;
            let clip = &t.clips[ci];
            Some(if !clip.name.is_empty() {
                format!("{}/{}", t.name, clip.name)
            } else if !t.name.is_empty() {
                format!("{}/clips[{ci}]", t.name)
            } else {
                format!("video_tracks[{ti}]/clips[{ci}]")
            })
        })
        .collect()
}
