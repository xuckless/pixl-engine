//! The shared graph's audio on the real-time runtime (`pixl_audio`): the same
//! nodes, uids, curves and edits as everything else, compiled into a program
//! that keeps its state from block to block; and FLAC, the engine's audio
//! format, to and from an [`AudioValue`].

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use pixl_audio::flac::{self, Encoded, FlacEncode, StreamInfo, Tag};
use pixl_audio::unit::{Clip, ClipPitch, FadeShape};
use pixl_audio::{
    AudioError, AudioPlugin, Automation, Config, Edge, Lane, LanePoint, Patch, PatchNode, Pcm,
    Program, Speed, TempoMap, Unit, dsp::Band,
};

use super::curve::{Curve, Interp};
use super::nodes::audio::audio_eq::EqBand;
use super::nodes::audio::audio_source::AudioSource;
use super::{AudioValue, Graph, Node, NodeKind, Uid};
use crate::cancel::{Cancel, CancelToken};
use crate::clipfx;
use crate::error::PixlError;
use crate::time::Time;

/// The runtime's refusal as the engine's.
pub(crate) fn refused(e: AudioError) -> PixlError {
    match e {
        AudioError::Invalid { field, detail } => PixlError::invalid(&field, detail),
        AudioError::Format { format, detail } => PixlError::unsupported(format, detail),
        AudioError::Stopped => PixlError::Cancelled {
            stage: "audio".to_string(),
        },
    }
}

/// The straight pieces a Bezier or equal-power segment of a curve is played as.
const PIECES: i64 = 32;

/// `curve` as a lane of straight pieces. An expression and another node's
/// output are refused by `field`: neither can be known ahead of the audio
/// thread.
fn lane(curve: &Curve, field: &str) -> Result<Lane, PixlError> {
    curve.validate(field)?;
    let keys = match curve {
        Curve::Constant(v) => {
            return Ok(Lane {
                points: vec![LanePoint {
                    at: 0.0,
                    value: *v as f32,
                    hold: true,
                }],
            });
        }
        Curve::Keys(keys) => keys,
        Curve::Expr { .. } | Curve::Driven(_) => {
            return Err(PixlError::invalid(
                field,
                "the audio runtime plays constants and keys: bake this curve into keys",
            ));
        }
    };
    let mut points = Vec::with_capacity(keys.len());
    for (i, k) in keys.iter().enumerate() {
        points.push(LanePoint {
            at: k.at.to_f64(),
            value: k.value as f32,
            hold: matches!(k.interp, Interp::Step),
        });
        let (Interp::Bezier { .. } | Interp::EqualPower, Some(next)) = (&k.interp, keys.get(i + 1))
        else {
            continue;
        };
        let span = (next.at - k.at).to_f64();
        for p in 1..PIECES {
            let at = k.at.to_f64() + span * p as f64 / PIECES as f64;
            // Keys read no other node.
            let value = curve.sample(Time::from_seconds_f64(at), field, &mut |_| Ok(0.0))?;
            points.push(LanePoint {
                at,
                value: value as f32,
                hold: false,
            });
        }
    }
    Ok(Lane { points })
}

/// The node with `uid`, or a refusal naming who asked.
fn find<'a>(graph: &'a Graph, uid: Uid, asked: &str) -> Result<&'a Node, PixlError> {
    graph
        .nodes
        .iter()
        .find(|n| n.uid == uid)
        .ok_or_else(|| PixlError::invalid(asked, format!("no node {uid}")))
}

/// Refuse curves on a node whose parameters the runtime does not move.
fn still(n: &Node, field: &str) -> Result<(), PixlError> {
    if n.curves.is_empty() {
        return Ok(());
    }
    Err(PixlError::invalid(
        &format!("{field}.curves"),
        format!(
            "{} plays at its constants in the runtime: use an AudioUnit, whose parameters move",
            n.kind.name()
        ),
    ))
}

/// The cookbook section with a shelf's slope as a Q; a slope with no shelf is
/// refused by `field`.
fn band(b: &EqBand, field: &str) -> Result<Band, PixlError> {
    let q = |gain_db: f32, s: f32| {
        clipfx::shelf_damping(gain_db, s, field).map(|damping| (1.0 / damping) as f32)
    };
    Ok(match *b {
        EqBand::LowPass { fc_hz, q } => Band::LowPass { fc_hz, q },
        EqBand::HighPass { fc_hz, q } => Band::HighPass { fc_hz, q },
        EqBand::Peaking { fc_hz, gain_db, q } => Band::Peaking { fc_hz, gain_db, q },
        EqBand::LowShelf { fc_hz, gain_db, s } => Band::LowShelf {
            fc_hz,
            gain_db,
            q: q(gain_db, s)?,
        },
        EqBand::HighShelf { fc_hz, gain_db, s } => Band::HighShelf {
            fc_hz,
            gain_db,
            q: q(gain_db, s)?,
        },
    })
}

/// An `AudioSource` as a clip of its buffer.
fn clip(s: &AudioSource, buffer: &AudioValue) -> Clip {
    let length = buffer.samples.len() as f64
        / f64::from(buffer.channels.max(1))
        / f64::from(buffer.rate.max(1));
    let (start, duration, offset, speed, pitch) = match &s.window {
        None => (
            buffer.start.to_f64(),
            length,
            0.0,
            Speed::Constant(1.0),
            ClipPitch::Follows,
        ),
        Some(w) => (
            w.start.to_f64(),
            w.duration.to_f64(),
            (w.source_offset - buffer.start).to_f64(),
            w.speed.for_sound(),
            w.pitch,
        ),
    };
    Clip {
        sample: s.key.clone(),
        start,
        duration,
        offset,
        speed,
        pitch,
        gain: 1.0,
        fade_in: 0.0,
        fade_out: 0.0,
        fade_shape: FadeShape::Linear,
    }
}

/// One node of the graph as one of the patch: its unit, its edges and its
/// lanes.
fn patch_node(
    graph: &Graph,
    n: &Node,
    config: Config,
    sources: &HashMap<String, Arc<AudioValue>>,
) -> Result<PatchNode, PixlError> {
    let field = format!("nodes[{}]", n.uid);
    let edge = |port: &str, from: Uid| Edge {
        port: port.to_string(),
        from: from.0,
    };
    let mut inputs: Vec<Edge> = n.inputs.iter().map(|i| edge(&i.port, i.from)).collect();
    let mut automation = Vec::new();
    let unit = match &*n.kind {
        NodeKind::AudioUnit(unit) => {
            for (i, c) in n.curves.iter().enumerate() {
                automation.push(Automation {
                    path: c.path.clone(),
                    lane: lane(&c.curve, &format!("{field}.curves[{i}].curve"))?,
                });
            }
            unit.clone()
        }
        NodeKind::AudioSource(s) => {
            still(n, &field)?;
            let buffer = sources.get(&s.key).ok_or_else(|| {
                PixlError::invalid(
                    &format!("{field}.key"),
                    format!("no audio source {:?} was given", s.key),
                )
            })?;
            buffer.start.validate(&format!("{field}.key"))?;
            Unit::Clips {
                clips: vec![clip(s, buffer)],
            }
        }
        NodeKind::AudioMix(m) => {
            still(n, &field)?;
            for (name, stated, runs) in [
                ("rate", m.rate, config.rate),
                (
                    "channels",
                    u32::from(m.channels),
                    u32::from(config.channels),
                ),
            ] {
                if stated != runs {
                    return Err(PixlError::invalid(
                        &format!("{field}.{name}"),
                        format!("the program runs at {runs}, not {stated}"),
                    ));
                }
            }
            Unit::Mix {
                gains: m.gains.clone(),
            }
        }
        NodeKind::AudioGain(_) => {
            still(n, &field)?;
            inputs.retain(|i| i.port != "gain");
            let from = n
                .inputs
                .iter()
                .find(|i| i.port == "gain")
                .map(|i| i.from)
                .ok_or_else(|| PixlError::invalid(&format!("{field}.inputs"), "has no gain"))?;
            let gain = find(graph, from, &format!("{field}.inputs"))?;
            let at = format!("nodes[{from}]");
            let NodeKind::Constant(c) = &*gain.kind else {
                return Err(PixlError::invalid(
                    &format!("{at}.kind"),
                    format!(
                        "a gain the runtime plays is a Constant with a curve, not {}",
                        gain.kind.name()
                    ),
                ));
            };
            for (i, c) in gain.curves.iter().enumerate() {
                if c.path != "/value" {
                    return Err(PixlError::invalid(
                        &format!("{at}.curves[{i}].path"),
                        format!("a Constant has only \"/value\", not {:?}", c.path),
                    ));
                }
                automation.push(Automation {
                    path: "/Gain/gain".to_string(),
                    lane: lane(&c.curve, &format!("{at}.curves[{i}].curve"))?,
                });
            }
            Unit::Gain {
                gain: c.value as f32,
            }
        }
        NodeKind::AudioDuck(d) => {
            still(n, &field)?;
            if !(d.ratio.is_finite() && d.ratio >= 1.0) {
                return Err(PixlError::invalid(
                    &format!("{field}.ratio"),
                    format!("must be finite and at least 1, got {}", d.ratio),
                ));
            }
            for i in &mut inputs {
                if i.port == "mix" {
                    i.port = "audio".to_string();
                }
            }
            Unit::Compressor {
                threshold_db: d.threshold_db,
                // The duck lowers by excess/ratio; a compressor of ratio r
                // lowers by excess·(1 − 1/r).
                ratio: if d.ratio > 1.0 {
                    (d.ratio / (d.ratio - 1.0)).min(1000.0)
                } else {
                    1000.0
                },
                knee_db: 0.0,
                attack: d.attack as f32,
                release: d.release as f32,
                makeup_db: 0.0,
                window: 0.01,
            }
        }
        NodeKind::AudioEq(e) => {
            still(n, &field)?;
            Unit::Eq {
                bands: e
                    .bands
                    .iter()
                    .enumerate()
                    .map(|(i, b)| band(b, &format!("{field}.bands[{i}].s")))
                    .collect::<Result<_, _>>()?,
            }
        }
        // The clips are brought to the program's rate as it is compiled.
        NodeKind::AudioResample(r) if r.rate == config.rate => {
            still(n, &field)?;
            Unit::Gain { gain: 1.0 }
        }
        other => {
            return Err(PixlError::invalid(
                &format!("{field}.kind"),
                format!("{} is nothing the audio runtime plays", other.name()),
            ));
        }
    };
    Ok(PatchNode {
        id: n.uid.0,
        unit,
        inputs,
        automation,
    })
}

/// Compile the audio that reaches `output` (one of `graph.outputs`) for the
/// audio thread. `tempo` places the notes; `sources` are what `AudioSource`
/// nodes and the units' clips and samplers name; `plugin` makes a host's own
/// unit by id.
///
/// It plays `AudioUnit` nodes, their curves as sample-accurate automation,
/// and the graph's own `AudioSource`, `AudioMix` (at the program's rate and
/// channels), `AudioGain` (its gain a `Constant`), `AudioDuck`, `AudioEq` and
/// an `AudioResample` to the program's rate. A duck is a compressor here and
/// does not sound as `render`'s does: it keys on the loudest channel's
/// magnitude, not the channels' mean (a voice on one of two channels reads
/// 6 dB louder; an antiphase sidechain is not silent), over the 10 ms before a
/// sample, not around it, and it smooths the reduction in dB, not as a factor.
/// Anything else in the way is refused
/// by `nodes[<uid>].kind`. A loop is allowed through a `Feedback` unit.
///
/// It may take long (clips are resampled and stretched here): call it off the
/// audio thread, then hand the program to the `Runtime` there. `cancel` is read
/// between clips and while one is stretched.
pub fn compile(
    graph: &Graph,
    output: &str,
    tempo: TempoMap,
    config: Config,
    sources: &HashMap<String, Arc<AudioValue>>,
    plugin: &mut dyn FnMut(&str) -> Option<Box<dyn AudioPlugin>>,
    cancel: Option<&Arc<CancelToken>>,
) -> Result<Program, PixlError> {
    let cancel = Cancel::of(cancel);
    let heard = graph
        .outputs
        .iter()
        .find(|o| o.name == output)
        .ok_or_else(|| PixlError::invalid("output", format!("the graph has no {output:?}")))?;
    let mut nodes: Vec<PatchNode> = Vec::new();
    let mut waiting = vec![(heard.from, "output".to_string())];
    while let Some((uid, asked)) = waiting.pop() {
        if nodes.iter().any(|n| n.id == uid.0) {
            continue;
        }
        let made = patch_node(graph, find(graph, uid, &asked)?, config, sources)?;
        waiting.extend(
            made.inputs
                .iter()
                .map(|i| (Uid(i.from), format!("nodes[{uid}].inputs"))),
        );
        nodes.push(made);
    }
    let samples = sources
        .iter()
        .map(|(key, a)| {
            let pcm = Pcm {
                rate: a.rate,
                channels: a.channels,
                samples: a.samples.clone(),
            };
            (key.clone(), Arc::new(pcm))
        })
        .collect();
    let patch = Patch {
        output: heard.from.0,
        nodes,
        tempo,
    };
    let stop = || cancel.requested();
    Program::compile(&patch, config, &samples, plugin, &stop).map_err(|e| match refused(e) {
        PixlError::InvalidRequest { field, detail } => PixlError::InvalidRequest {
            field: named(&field, &patch),
            detail,
        },
        other => other,
    })
}

/// A patch's field (`nodes[3].unit.…`) with the node's uid in it, as the
/// graph's fields have.
fn named(field: &str, patch: &Patch) -> String {
    let parts = field
        .strip_prefix("nodes[")
        .and_then(|rest| rest.split_once(']'))
        .and_then(|(i, rest)| Some((patch.nodes.get(i.parse::<usize>().ok()?)?, rest)));
    match parts {
        Some((n, rest)) => format!("nodes[{}]{}", Uid(n.id), rest.replace(".unit.", ".")),
        None => field.to_string(),
    }
}

/// A FLAC file as sound for an `AudioSource`, with what the file says of
/// itself and its tags. `range` decodes only those frames (`None`: all of
/// them); the sound's `start` is the range's own time, so a part plays where
/// it lies in the whole. More samples than `max_samples` are refused by
/// `max_samples` before they are decoded.
pub fn read_flac(
    bytes: &[u8],
    range: Option<Range<u64>>,
    max_samples: u64,
) -> Result<(AudioValue, StreamInfo, Vec<Tag>), PixlError> {
    let first = range.as_ref().map_or(0, |r| r.start);
    let d = flac::decode(bytes, range, max_samples).map_err(refused)?;
    let start = i64::try_from(first)
        .ok()
        .and_then(|f| Time::new(f, d.pcm.rate))
        .ok_or_else(|| PixlError::invalid("range", "starts past what a Time holds"))?;
    Ok((
        AudioValue {
            samples: d.pcm.samples,
            rate: d.pcm.rate,
            channels: d.pcm.channels,
            start,
        },
        d.info,
        d.tags,
    ))
}

/// `audio` as a FLAC file, its `start` not kept. Every setting is stated
/// ([`FlacEncode`]); the bytes are the caller's to write.
pub fn write_flac(audio: &AudioValue, settings: &FlacEncode) -> Result<Encoded, PixlError> {
    let pcm = Pcm {
        rate: audio.rate,
        channels: audio.channels,
        samples: audio.samples.clone(),
    };
    flac::encode(&pcm, settings).map_err(refused)
}
