//! The edit algebra of a [`Sequence`]: split, trim (ripple or not) and roll,
//! as pure functions from a graph to the [`Edit`]s that do it. Each reads the
//! track's rows and each clip's `Retime` (found by walking the clip's `image`
//! / `source` ports from its `clip{i}` edge), computes the new rows first,
//! validates them as a whole, and refuses by field before returning anything.
//!
//! A clip's source mapping is its `Retime`: track time `t` shows the source
//! at `offset` plus what the speed reads from 0 to `t`. Trimming an edge reveals or hides frames without
//! changing what any remaining instant shows, so the mapping stays; only a
//! freeze's clamp is **widened** to the new head (never narrowed, so a node
//! another piece shares keeps working). A ripple moves later clips in time
//! with their content: their `offset` moves by `−delta·speed`, a ramp's keys by
//! `delta`. A split gives
//! the right piece a copy of the chain down to the `Retime`, so the two
//! pieces move independently; a split never changes a frame (a freeze stays
//! frozen on both sides).
//!
//! Keyframes and curves are absolute in track time and are not moved by an
//! edit (as in the old timeline's edits); a split copies a clip's curves to
//! the right piece. Transitions stay at their own end: a split makes the
//! left piece's tail and the right piece's head cuts.

use crate::error::PixlError;
use crate::graph::curve::ParamCurve;
use crate::graph::edit::Edit;
use crate::graph::nodes::retime::Retime;
use crate::graph::nodes::time::sequence::{EdgeTransition, Sequence, SequenceClip};
use crate::graph::{Graph, Input, Node, NodeKind, Op, Uid};
use crate::time::Time;

/// The track, its node and every clip's `Retime` node (where it has one).
struct Track<'a> {
    node: &'a Node,
    seq: &'a Sequence,
    retimes: Vec<Option<&'a Node>>,
}

fn port(i: usize) -> String {
    format!("clip{i}")
}

fn node_of(graph: &Graph, uid: Uid) -> Option<&Node> {
    graph.nodes.iter().find(|n| n.uid == uid)
}

/// The node a port's first edge comes from.
fn feeder<'a>(graph: &'a Graph, node: &Node, port: &str) -> Option<&'a Node> {
    node_of(graph, node.inputs.iter().find(|i| i.port == port)?.from)
}

/// The nodes from clip `i`'s edge down to and including its `Retime`, outermost
/// first; empty when its picture has none.
fn chain_of<'a>(graph: &'a Graph, node: &Node, i: usize) -> Vec<&'a Node> {
    let mut chain = Vec::new();
    let mut at = feeder(graph, node, &port(i));
    while let Some(n) = at.filter(|_| chain.len() <= graph.nodes.len()) {
        chain.push(n);
        if matches!(*n.kind, NodeKind::Retime(_)) {
            return chain;
        }
        at = ["image", "source"].iter().find_map(|p| feeder(graph, n, p));
    }
    Vec::new()
}

fn track(graph: &Graph, uid: Uid) -> Result<Track<'_>, PixlError> {
    let node = node_of(graph, uid)
        .ok_or_else(|| PixlError::invalid("sequence", format!("no node has uid {uid}")))?;
    let NodeKind::Sequence(seq) = &*node.kind else {
        return Err(PixlError::invalid("sequence", "the node is not a Sequence"));
    };
    let retimes: Vec<Option<&Node>> = (0..seq.clips.len())
        .map(|i| chain_of(graph, node, i).last().copied())
        .collect();
    for (i, a) in retimes.iter().enumerate() {
        let shared = a.and_then(|a| retimes[i + 1..].iter().flatten().find(|b| b.uid == a.uid));
        if shared.is_some() {
            return Err(PixlError::invalid(
                "sequence",
                format!(
                    "clip {i} shares its Retime with a later clip; give each its own before editing"
                ),
            ));
        }
    }
    Ok(Track { node, seq, retimes })
}

fn clip_of<'a>(t: &Track<'a>, clip: usize, field: &str) -> Result<&'a SequenceClip, PixlError> {
    t.seq.clips.get(clip).ok_or_else(|| {
        PixlError::invalid(
            field,
            format!("no clip {clip} (the track has {})", t.seq.clips.len()),
        )
    })
}

fn retime_payload(n: &Node) -> Result<&Retime, PixlError> {
    if let NodeKind::Retime(r) = &*n.kind
        && n.curves.is_empty()
    {
        return Ok(r);
    }
    Err(PixlError::invalid(
        "sequence",
        format!(
            "the node {} is no Retime, or is animated by curves; edit it by hand",
            n.uid
        ),
    ))
}

/// `r` for a clip that moved `delta` later in track time, its content with it.
fn moved(r: &Retime, delta: Time) -> Retime {
    Retime {
        offset: r.offset + r.speed.passed(Time::ZERO - delta),
        speed: r.speed.later(delta),
        clamp: r.clamp,
    }
}

/// `r` with its clamp widened to hold the source time shown at `head`.
fn widened(r: &Retime, head: Time) -> Retime {
    let shown = r.offset + r.speed.passed(head);
    let sign = r.speed.at(head).num.signum();
    Retime {
        clamp: r.clamp.map(|[lo, hi]| match sign {
            1 => [lo.min(shown), hi],
            -1 => [lo, hi.max(shown)],
            _ => [lo, hi],
        }),
        ..r.clone()
    }
}

/// The edits that make `rows` the track's rows and `retimes` (index, new
/// payload) the clips' mappings, after validating the track as a whole.
fn commit(
    t: &Track,
    rows: Vec<SequenceClip>,
    retimes: Vec<(usize, Retime)>,
    mut node: Node,
) -> Result<Vec<Edit>, PixlError> {
    let seq = Sequence {
        clips: rows,
        ..t.seq.clone()
    };
    Op::validate(&seq)?;
    for (i, c) in seq.clips.iter().enumerate() {
        if c.start < Time::ZERO {
            return Err(PixlError::invalid(
                &format!("clips[{i}].start"),
                "a clip may not start before 0",
            ));
        }
        if let Some(next) = seq.clips.get(i + 1).filter(|n| n.start < c.end()) {
            return Err(PixlError::invalid(
                &format!("clips[{}].start", i + 1),
                format!(
                    "clips on a track are sorted and non-overlapping: this clip starts at {}s inside the previous clip (ends {}s)",
                    next.start.to_f64(),
                    c.end().to_f64()
                ),
            ));
        }
    }
    let mut edits = Vec::new();
    for (i, r) in retimes {
        let (Some(n), Some(c)) = (t.retimes.get(i).copied().flatten(), seq.clips.get(i)) else {
            continue;
        };
        for (at, name) in [(c.start, "head"), (c.end(), "tail")] {
            if r.offset + r.speed.passed(at) < Time::ZERO {
                return Err(PixlError::invalid(
                    &format!("clips[{i}]"),
                    format!("its {name} would show source before 0"),
                ));
            }
        }
        let mut n = n.clone();
        n.kind = NodeKind::Retime(r).into();
        edits.push(Edit::ReplaceNode {
            uid: n.uid,
            node: n,
        });
    }
    node.kind = NodeKind::Sequence(seq).into();
    edits.push(Edit::ReplaceNode {
        uid: node.uid,
        node,
    });
    Ok(edits)
}

/// Split clip `clip` of the Sequence `sequence` at track time `at`, strictly
/// inside it. The right piece gets a copy of the clip's chain down to its
/// `Retime` (new ids derived from the Sequence's, `split/<at>/<k>`, with
/// `/<n>` after it where those are taken), the
/// clip's curves, and the next port number; later clips' ports and curve
/// paths move up one. Refused by `clip` / `at` / the field validation names.
pub fn split_clip(
    graph: &Graph,
    sequence: Uid,
    clip: usize,
    at: Time,
) -> Result<Vec<Edit>, PixlError> {
    at.validate("at")?;
    let t = track(graph, sequence)?;
    let c = clip_of(&t, clip, "clip")?;
    if !(c.start < at && at < c.end()) {
        return Err(PixlError::invalid(
            "at",
            format!(
                "a split point must lie strictly inside clip {clip} ({}s..{}s), got {}s",
                c.start.to_f64(),
                c.end().to_f64(),
                at.to_f64()
            ),
        ));
    }
    let mut left = c.clone();
    left.duration = at - c.start;
    left.transition_out = EdgeTransition::Cut;
    let mut right = c.clone();
    right.start = at;
    right.duration = c.end() - at;
    right.transition_in = EdgeTransition::Cut;
    let mut rows = t.seq.clips.clone();
    rows[clip] = left;
    rows.insert(clip + 1, right);

    // The right piece's own chain: clones with derived ids, wired to each other.
    let chain = chain_of(graph, t.node, clip);
    let r = at.to_rational();
    // Splitting again at a track time already split, after clips have moved,
    // must not name the nodes of the first split.
    let named = |again: usize, k: usize| {
        let again = match again {
            0 => String::new(),
            n => format!("/{n}"),
        };
        Uid::derive(sequence, &format!("split/{}/{}/{k}{again}", r.num, r.den))
    };
    // Each node of the graph takes at most one of these, so one is free.
    let again = (0..=graph.nodes.len())
        .find(|a| (0..chain.len()).all(|k| node_of(graph, named(*a, k)).is_none()))
        .unwrap_or(0);
    let derive = |k: usize| named(again, k);
    let mut edits = Vec::new();
    let mut from = feeder(graph, t.node, &port(clip)).map(|n| n.uid);
    if !chain.is_empty() {
        for (k, n) in chain.iter().enumerate() {
            let mut copy = (*n).clone();
            copy.uid = derive(k);
            copy.name = format!("{} (split)", n.name);
            for i in &mut copy.inputs {
                if let Some(next) = chain
                    .iter()
                    .position(|m| m.uid == i.from)
                    .filter(|_| matches!(i.port.as_str(), "image" | "source"))
                {
                    i.from = derive(next);
                }
            }
            edits.push(Edit::AddNode {
                node: copy,
                index: graph.nodes.len() + k,
            });
        }
        from = Some(derive(0));
    }

    let mut node = t.node.clone();
    let shift = |p: &str| -> Option<usize> { p.strip_prefix("clip")?.parse().ok() };
    let mut inputs = Vec::new();
    for i in &t.node.inputs {
        let mut i = i.clone();
        if let Some(j) = shift(&i.port).filter(|j| *j > clip) {
            i.port = port(j + 1);
        }
        inputs.push(i);
    }
    if let Some(from) = from {
        inputs.push(Input {
            port: port(clip + 1),
            from,
        });
    }
    node.inputs = inputs;
    let mut curves = Vec::new();
    for pc in &t.node.curves {
        let (head, tail) = pc
            .path
            .strip_prefix("/clips/")
            .and_then(|p| p.split_once('/'))
            .unzip();
        let j: Option<usize> = head.and_then(|h: &str| h.parse().ok());
        let path_of = |n: usize| format!("/clips/{n}/{}", tail.unwrap_or_default());
        match j {
            Some(j) if j > clip => curves.push(ParamCurve {
                path: path_of(j + 1),
                ..pc.clone()
            }),
            Some(j) if j == clip => {
                curves.push(pc.clone());
                curves.push(ParamCurve {
                    path: path_of(j + 1),
                    ..pc.clone()
                });
            }
            Some(_) | None => curves.push(pc.clone()),
        }
    }
    node.curves = curves;
    let mut done = commit(&t, rows, Vec::new(), node)?;
    // Nodes first, then the Sequence that points at them.
    edits.append(&mut done);
    Ok(edits)
}

/// Trim clip `clip`'s head by `delta_start` and its tail by `delta_end`
/// (positive shrinks that edge, negative extends it into the source). With
/// `ripple`, every later clip moves by `delta_end` with its content.
pub fn trim_clip(
    graph: &Graph,
    sequence: Uid,
    clip: usize,
    delta_start: Time,
    delta_end: Time,
    ripple: bool,
) -> Result<Vec<Edit>, PixlError> {
    delta_start.validate("delta_start")?;
    delta_end.validate("delta_end")?;
    let t = track(graph, sequence)?;
    let c = clip_of(&t, clip, "clip")?;
    let mut rows = t.seq.clips.clone();
    rows[clip].start = c.start + delta_start;
    rows[clip].duration = c.duration - delta_start + delta_end;
    let mut retimes = Vec::new();
    if let Some(n) = t.retimes[clip] {
        retimes.push((clip, widened(retime_payload(n)?, rows[clip].start)));
    }
    if ripple {
        for (i, row) in rows.iter_mut().enumerate().skip(clip + 1) {
            row.start = row.start + delta_end;
            if let Some(n) = t.retimes[i] {
                retimes.push((i, moved(retime_payload(n)?, delta_end)));
            }
        }
    }
    commit(&t, rows, retimes, t.node.clone())
}

/// Roll the boundary between clips `edit` and `edit + 1` by `delta`
/// (positive: later): the earlier clip gains what the later loses. The two
/// must meet exactly.
pub fn roll_edit(
    graph: &Graph,
    sequence: Uid,
    edit: usize,
    delta: Time,
) -> Result<Vec<Edit>, PixlError> {
    delta.validate("delta")?;
    let t = track(graph, sequence)?;
    let (a, b) = (clip_of(&t, edit, "edit")?, clip_of(&t, edit + 1, "edit")?);
    if a.end() != b.start {
        return Err(PixlError::invalid(
            &format!("clips[{}].start", edit + 1),
            format!(
                "a roll needs the two clips to meet: clip {edit} ends at {}s but clip {} starts at {}s",
                a.end().to_f64(),
                edit + 1,
                b.start.to_f64()
            ),
        ));
    }
    let mut rows = t.seq.clips.clone();
    rows[edit].duration = a.duration + delta;
    rows[edit + 1].start = b.start + delta;
    rows[edit + 1].duration = b.duration - delta;
    let mut retimes = Vec::new();
    if let Some(n) = t.retimes[edit + 1] {
        retimes.push((edit + 1, widened(retime_payload(n)?, rows[edit + 1].start)));
    }
    commit(&t, rows, retimes, t.node.clone())
}
