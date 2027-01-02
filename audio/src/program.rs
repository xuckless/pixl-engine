//! A patch compiled for the audio thread, and the runtime that plays it.
//!
//! Compiling allocates everything a program will ever need; playing it
//! allocates nothing, takes no lock and waits for nothing. Moving a compiled
//! program to the audio thread and a finished one back is the host's, by
//! whatever queue it already has.

use std::collections::HashMap;
use std::sync::Arc;

use crate::dsp::{DelayLine, Svf};
use crate::instrument::{SamplerState, SynthState};
use crate::kernel::{
    AudioPlugin, Feed, GateState, LINES, Ramp, RunningMean, SLICE, Slice, SlidingLeast, State,
    Track,
};
use crate::notes::Event;
use crate::resample::{read_at, resample};
use crate::stretch::stretch_to;
use crate::tempo::{LoopRange, TempoMap};
use crate::unit::{Clip, ClipPitch, DelayTime, FadeShape, PortEdges, Unit, ZonePlay};
use crate::{AudioError, Pcm, Samples};

/// What a program is compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Frames a second, `8000..=768000`.
    pub rate: u32,
    /// Of every signal and of the output, `1..=32`.
    pub channels: u16,
    /// Frames a [`Unit::Feedback`] delays its loop by, `32..=65536`. The
    /// host may ask for blocks of any length, whatever this is.
    pub block: u32,
    /// The most samples the program may hold in delay lines and clips.
    pub max_samples: u64,
}

/// Units and what joins them.
#[derive(Debug, Clone, PartialEq)]
pub struct Patch {
    pub nodes: Vec<PatchNode>,
    /// The id of the node that is heard.
    pub output: u128,
    pub tempo: TempoMap,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PatchNode {
    /// The caller's, the same from one compile to the next: a unit that keeps
    /// its id keeps its state through a [`Runtime::swap`].
    pub id: u128,
    pub unit: Unit,
    pub inputs: Vec<Edge>,
    pub automation: Vec<Automation>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    /// One of [`Unit::ports`].
    pub port: String,
    pub from: u128,
}

/// One parameter moved over time. `path` is the JSON pointer of the number
/// into the unit (`/Filter/cutoff_hz`); structure (a delay's time, a count)
/// is refused by it.
#[derive(Debug, Clone, PartialEq)]
pub struct Automation {
    pub path: String,
    pub lane: Lane,
}

/// A value along the timeline: held before its first point and after its
/// last.
#[derive(Debug, Clone, PartialEq)]
pub struct Lane {
    /// At least one, times rising; two at one time are a jump.
    pub points: Vec<LanePoint>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LanePoint {
    /// Timeline seconds.
    pub at: f64,
    pub value: f32,
    /// Whether the value holds until the next point; otherwise it runs
    /// straight to it.
    pub hold: bool,
}

/// A lane in timeline frames.
struct FrameLane {
    at: Vec<i64>,
    value: Vec<f32>,
    hold: Vec<bool>,
}

impl FrameLane {
    /// Over `at .. at + len`, which no point divides.
    fn ramp(&self, at: i64, len: usize) -> Ramp {
        let after = self.at.partition_point(|p| *p <= at);
        let still = |v: f32| Ramp { from: v, to: v };
        let Some(k) = after.checked_sub(1) else {
            return still(self.value[0]);
        };
        if after == self.at.len() || self.hold[k] {
            return still(self.value[k]);
        }
        let span = (self.at[after] - self.at[k]) as f64;
        let value = |frame: i64| {
            let t = (frame - self.at[k]) as f64 / span;
            (f64::from(self.value[k]) + t * f64::from(self.value[after] - self.value[k])) as f32
        };
        Ramp {
            from: value(at),
            to: value(at + len as i64),
        }
    }

    /// The first point past `at`.
    fn next(&self, at: i64) -> Option<i64> {
        self.at.get(self.at.partition_point(|p| *p <= at)).copied()
    }
}

struct Param {
    value: f32,
    lane: Option<FrameLane>,
}

/// One edge into a node, held back to meet the slowest one.
struct Source {
    from: usize,
    from_id: u128,
    delay: usize,
    lines: Vec<DelayLine>,
}

struct Running {
    id: u128,
    state: State,
    params: Vec<Param>,
    ramps: Vec<Ramp>,
    sources: Vec<Source>,
    feeds: Vec<Feed>,
    /// Frames its input is behind the timeline.
    behind: i64,
}

/// A compiled patch.
pub struct Program {
    config: Config,
    /// In the order they run.
    nodes: Vec<Running>,
    /// Each node's slice: channel `c` at `c × SLICE`.
    outputs: Vec<Vec<f32>>,
    output: usize,
    latency: usize,
}

/// What a compile may still take, and whether it goes on.
struct Budget<'a> {
    samples: u64,
    stop: &'a dyn Fn() -> bool,
}

impl Budget<'_> {
    fn take(&mut self, samples: usize, field: &str) -> Result<usize, AudioError> {
        if (self.stop)() {
            return Err(AudioError::Stopped);
        }
        match self.samples.checked_sub(samples as u64) {
            Some(left) => {
                self.samples = left;
                Ok(samples)
            }
            None => Err(AudioError::invalid(
                field,
                format!("needs {samples} samples held, more than config.max_samples has left"),
            )),
        }
    }

    fn lines(
        &mut self,
        count: usize,
        frames: usize,
        field: &str,
    ) -> Result<Vec<DelayLine>, AudioError> {
        self.take(count.saturating_mul(frames + 2), field)?;
        Ok(vec![DelayLine::new(frames); count])
    }
}

impl Program {
    /// Compile `patch`. `samples` hold what its clips and samplers name;
    /// `plugin` makes a fresh instance of a plug-in by its id (`None`: there
    /// is none, and the node is refused). Refused by the field of the patch
    /// (`nodes[i].unit.…`): a number out of its range, an edge to nothing, a
    /// loop with no [`Unit::Feedback`] in it, automation of something that
    /// cannot move, more samples held than `config.max_samples`. `Stopped` once
    /// `stop`, asked between clips and every 20 ms of a stretched one, says to.
    pub fn compile(
        patch: &Patch,
        config: Config,
        samples: &Samples,
        plugin: &mut dyn FnMut(&str) -> Option<Box<dyn AudioPlugin>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Program, AudioError> {
        crate::within("config.rate", f64::from(config.rate), 8000.0..=768_000.0)?;
        crate::within("config.channels", f64::from(config.channels), 1.0..=32.0)?;
        crate::within(
            "config.block",
            f64::from(config.block),
            SLICE as f64..=65_536.0,
        )?;
        patch.tempo.validate("tempo")?;
        let mut index: HashMap<u128, usize> = HashMap::new();
        for (i, n) in patch.nodes.iter().enumerate() {
            if index.insert(n.id, i).is_some() {
                return Err(AudioError::invalid(
                    format!("nodes[{i}].id"),
                    format!("{:032x} is taken by an earlier node", n.id),
                ));
            }
        }
        let find = |id: u128, field: String| {
            index
                .get(&id)
                .copied()
                .ok_or_else(|| AudioError::invalid(field, format!("no node {id:032x}")))
        };
        let output = find(patch.output, "output".to_string())?;
        // Each edge as (port, node).
        let mut edges: Vec<Vec<(usize, usize)>> = Vec::with_capacity(patch.nodes.len());
        for (i, n) in patch.nodes.iter().enumerate() {
            edges.push(check_node(i, n, config, &find)?);
        }
        let order = order(patch, &edges)?;
        let mut place = vec![0; order.len()];
        for (k, i) in order.iter().enumerate() {
            place[*i] = k;
        }
        let channels = usize::from(config.channels);
        let mut budget = Budget {
            samples: config.max_samples,
            stop,
        };
        let mut latency = vec![0usize; order.len()];
        let mut nodes = Vec::with_capacity(order.len());
        for i in &order {
            let n = &patch.nodes[*i];
            let field = format!("nodes[{i}].unit");
            let feedback = matches!(n.unit, Unit::Feedback);
            // A feedback's input is of the slice before it, whatever is
            // behind: nothing to meet.
            let behind = if feedback {
                0
            } else {
                edges[*i]
                    .iter()
                    .map(|(_, from)| latency[*from])
                    .max()
                    .unwrap_or(0)
            };
            let (state, own) = make_state(&n.unit, patch, config, samples, plugin, &mut budget)
                .map_err(|e| under(e, &field))?;
            latency[*i] = behind + own;
            let mut sources = Vec::new();
            let mut feeds = Vec::new();
            for (port, from) in &edges[*i] {
                let delay = if feedback { 0 } else { behind - latency[*from] };
                sources.push(Source {
                    from: place[*from],
                    from_id: patch.nodes[*from].id,
                    delay,
                    lines: match delay {
                        0 => Vec::new(),
                        _ => budget.lines(channels, delay, &field)?,
                    },
                });
                feeds.push(Feed {
                    port: *port,
                    samples: vec![0.0; channels * SLICE],
                });
            }
            let params = params(i, n, &state, config.rate)?;
            nodes.push(Running {
                id: n.id,
                state,
                ramps: vec![Ramp { from: 0.0, to: 0.0 }; params.len()],
                params,
                sources,
                feeds,
                behind: behind as i64,
            });
        }
        Ok(Program {
            config,
            outputs: vec![vec![0.0; channels * SLICE]; nodes.len()],
            nodes,
            output: place[output],
            latency: latency[output],
        })
    }

    pub fn config(&self) -> Config {
        self.config
    }

    /// Frames between a moment of the timeline and its sound: the longest
    /// path's look-ahead, which every shorter path is held back to meet.
    pub fn latency(&self) -> usize {
        self.latency
    }

    /// Take over the state of the units `old` shares with this program.
    fn adopt(&mut self, old: &Program) {
        for n in &mut self.nodes {
            let Some(o) = old.nodes.iter().find(|o| o.id == n.id) else {
                continue;
            };
            n.state.adopt(&o.state);
            for s in &mut n.sources {
                let same = o
                    .sources
                    .iter()
                    .find(|p| p.from_id == s.from_id && p.delay == s.delay);
                if let Some(p) = same {
                    for (line, old) in s.lines.iter_mut().zip(&p.lines) {
                        line.adopt(old);
                    }
                }
            }
        }
    }

    /// Frames from `at` to the next automation point, at most `len`.
    fn until_a_point(&self, at: i64, len: usize) -> usize {
        self.nodes
            .iter()
            .flat_map(|n| {
                n.params
                    .iter()
                    .filter_map(|p| p.lane.as_ref())
                    .filter_map(|l| l.next(at - n.behind).map(|p| p + n.behind - at))
            })
            .fold(len, |least, d| least.min(d.min(len as i64) as usize))
    }

    /// Run every unit for one slice; the output node's samples, and how many
    /// that were no number were made silence. Each unit's output is held to
    /// that before the next one reads it, so none reaches a unit's state.
    fn run(&mut self, slice: &Slice) -> (&[f32], u32) {
        let mut replaced = 0;
        for (k, n) in self.nodes.iter_mut().enumerate() {
            let slice = Slice {
                at: slice.at - n.behind,
                ..*slice
            };
            for (source, feed) in n.sources.iter_mut().zip(&mut n.feeds) {
                let from = &self.outputs[source.from];
                if source.lines.is_empty() {
                    feed.samples.copy_from_slice(from);
                    continue;
                }
                for (c, line) in source.lines.iter_mut().enumerate() {
                    let span = c * SLICE..c * SLICE + slice.len;
                    for (to, v) in feed.samples[span.clone()].iter_mut().zip(&from[span]) {
                        line.push(*v);
                        *to = line.tap(source.delay);
                    }
                }
            }
            for (ramp, p) in n.ramps.iter_mut().zip(&n.params) {
                *ramp = match &p.lane {
                    Some(lane) if slice.playing => lane.ramp(slice.at, slice.len),
                    Some(lane) => {
                        let now = lane.ramp(slice.at, 1).from;
                        Ramp { from: now, to: now }
                    }
                    None => Ramp {
                        from: p.value,
                        to: p.value,
                    },
                };
            }
            let out = &mut self.outputs[k];
            out.fill(0.0);
            n.state.run(&slice, &n.ramps, &n.feeds, out);
            for channel in out.as_chunks_mut::<SLICE>().0 {
                for y in channel[..slice.len].iter_mut().filter(|y| !y.is_finite()) {
                    *y = 0.0;
                    replaced += 1;
                }
            }
        }
        for n in &mut self.nodes {
            if let State::Feedback { .. } = n.state {
                for (source, feed) in n.sources.iter().zip(&mut n.feeds) {
                    feed.samples.copy_from_slice(&self.outputs[source.from]);
                }
                n.state.store(slice, &n.feeds);
            }
        }
        (&self.outputs[self.output][..], replaced)
    }
}

/// `e` with its field under `field`.
fn under(e: AudioError, field: &str) -> AudioError {
    match e {
        AudioError::Invalid { field: f, detail } if !f.starts_with("nodes[") => {
            AudioError::Invalid {
                field: format!("{field}.{f}"),
                detail,
            }
        }
        other => other,
    }
}

/// Node `i`'s own numbers and its edges, as (port, node).
fn check_node(
    i: usize,
    n: &PatchNode,
    config: Config,
    find: &impl Fn(u128, String) -> Result<usize, AudioError>,
) -> Result<Vec<(usize, usize)>, AudioError> {
    n.unit
        .validate()
        .map_err(|e| under(e, &format!("nodes[{i}].unit")))?;
    let ports = n.unit.ports();
    let mut edges = Vec::new();
    for (k, e) in n.inputs.iter().enumerate() {
        let port = ports.iter().position(|p| p.name == e.port).ok_or_else(|| {
            AudioError::invalid(
                format!("nodes[{i}].inputs[{k}].port"),
                format!("{} has no port {:?}", n.unit.name(), e.port),
            )
        })?;
        edges.push((port, find(e.from, format!("nodes[{i}].inputs[{k}].from"))?));
    }
    for (p, port) in ports.iter().enumerate() {
        let held = edges.iter().filter(|(q, _)| *q == p).count();
        let taken = match port.edges {
            PortEdges::One => held == 1,
            PortEdges::AtMostOne => held <= 1,
            PortEdges::Any => true,
        };
        if !taken {
            return Err(AudioError::invalid(
                format!("nodes[{i}].inputs"),
                format!("port {:?} has {held} edges", port.name),
            ));
        }
    }
    if let Unit::Mix { gains } = &n.unit
        && gains.len() != edges.len()
    {
        return Err(AudioError::invalid(
            format!("nodes[{i}].unit.Mix.gains"),
            format!("{} gains for {} edges", gains.len(), edges.len()),
        ));
    }
    if matches!(n.unit, Unit::Pan { .. }) && config.channels != 2 {
        return Err(AudioError::invalid(
            format!("nodes[{i}].unit.Pan"),
            format!("pans two channels; the program has {}", config.channels),
        ));
    }
    Ok(edges)
}

/// The nodes in an order each comes after what it reads; a feedback reads the
/// slice before, so nothing has to come before it.
fn order(patch: &Patch, edges: &[Vec<(usize, usize)>]) -> Result<Vec<usize>, AudioError> {
    let reads = |i: usize| {
        let waits = !matches!(patch.nodes[i].unit, Unit::Feedback);
        edges[i]
            .iter()
            .filter(move |_| waits)
            .map(|(_, from)| *from)
    };
    let n = patch.nodes.len();
    let mut waiting: Vec<usize> = (0..n).map(|i| reads(i).count()).collect();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for from in reads(i) {
            readers[from].push(i);
        }
    }
    let mut order: Vec<usize> = (0..n).filter(|i| waiting[*i] == 0).collect();
    let mut k = 0;
    while let Some(i) = order.get(k).copied() {
        for r in &readers[i] {
            waiting[*r] -= 1;
            if waiting[*r] == 0 {
                order.push(*r);
            }
        }
        k += 1;
    }
    match (0..n).find(|i| waiting[*i] > 0) {
        Some(i) => Err(AudioError::invalid(
            format!("nodes[{i}].inputs"),
            "is in a loop, or fed by one, that no Feedback unit closes",
        )),
        None => Ok(order),
    }
}

/// The parameters of node `i` with their lanes in frames.
fn params(i: &usize, n: &PatchNode, state: &State, rate: u32) -> Result<Vec<Param>, AudioError> {
    // (path, value, low, high)
    let knobs: Vec<(String, f32, f32, f32)> = if let State::Plugin { plugin, .. } = state {
        plugin
            .parameters()
            .into_iter()
            .map(|(name, value, low, high)| (format!("/Plugin/{name}"), value, low, high))
            .collect()
    } else {
        n.unit
            .knobs()
            .into_iter()
            .map(|k| (k.path, k.value, k.range.0, k.range.1))
            .collect()
    };
    let mut lanes: Vec<Option<FrameLane>> = knobs.iter().map(|_| None).collect();
    for (a, auto) in n.automation.iter().enumerate() {
        let field = format!("nodes[{i}].automation[{a}]");
        let k = knobs
            .iter()
            .position(|(path, ..)| !path.is_empty() && *path == auto.path)
            .ok_or_else(|| {
                AudioError::invalid(
                    format!("{field}.path"),
                    format!(
                        "{} has nothing at {:?} that automation moves",
                        n.unit.name(),
                        auto.path
                    ),
                )
            })?;
        if lanes[k].is_some() {
            return Err(AudioError::invalid(
                format!("{field}.path"),
                "is moved by an earlier lane",
            ));
        }
        let points = &auto.lane.points;
        if points.is_empty() {
            return Err(AudioError::invalid(
                format!("{field}.lane.points"),
                "needs at least one point",
            ));
        }
        let (_, _, low, high) = knobs[k];
        for (p, point) in points.iter().enumerate() {
            let at = format!("{field}.lane.points[{p}]");
            crate::within(format!("{at}.at"), point.at, -1e9..=1e9)?;
            crate::within(
                format!("{at}.value"),
                f64::from(point.value),
                f64::from(low)..=f64::from(high),
            )?;
            if p > 0 && point.at < points[p - 1].at {
                return Err(AudioError::invalid(
                    format!("{at}.at"),
                    "is before the point before it",
                ));
            }
        }
        lanes[k] = Some(FrameLane {
            at: points
                .iter()
                .map(|p| (p.at * f64::from(rate)).round() as i64)
                .collect(),
            value: points.iter().map(|p| p.value).collect(),
            hold: points.iter().map(|p| p.hold).collect(),
        });
    }
    Ok(knobs
        .into_iter()
        .zip(lanes)
        .map(|((_, value, ..), lane)| Param { value, lane })
        .collect())
}

fn sample<'a>(samples: &'a Samples, key: &str, field: &str) -> Result<&'a Arc<Pcm>, AudioError> {
    let pcm = samples
        .get(key)
        .ok_or_else(|| AudioError::invalid(field, format!("no sample {key:?}")))?;
    pcm.validate(field)?;
    Ok(pcm)
}

/// `c` at the program's rate and speed, silent past its sample's end.
fn make_track(
    c: &Clip,
    pcm: &Pcm,
    config: Config,
    budget: &mut Budget<'_>,
    field: &str,
) -> Result<Track, AudioError> {
    let (rate, source_rate) = (f64::from(config.rate), f64::from(pcm.rate));
    let start = (c.start * rate).round() as i64;
    let frames = (((c.start + c.duration) * rate).round() as i64 - start) as usize;
    let (channels, source) = (usize::from(config.channels), usize::from(pcm.channels));
    budget.take(frames.saturating_mul(channels), field)?;
    let step = source_rate / rate;
    let first = c.offset * source_rate;
    let made = match c.pitch {
        ClipPitch::Follows => read_at(&pcm.samples, source, frames, |i| {
            let i = i as f64;
            let at = first + c.speed.frames(i, rate) * step;
            Some((at, c.speed.at(i / rate) * step))
        }),
        ClipPitch::Kept => {
            let long = (frames as f64 * step).ceil() as usize;
            budget.take(long.saturating_mul(source), field)?;
            let at = |o: f64| first + c.speed.frames(o, source_rate);
            let kept = stretch_to(&pcm.samples, source, pcm.rate, long, at, budget.stop)
                .ok_or(AudioError::Stopped)?;
            resample(&kept, source, step, frames)
        }
    };
    let mut samples = Vec::with_capacity(frames * channels);
    for out in 0..channels {
        let from = out.min(source - 1);
        samples.extend(made.iter().skip(from).step_by(source));
    }
    Ok(Track {
        start,
        samples,
        frames,
        gain: c.gain,
        fade_in: (c.fade_in * rate) as f32,
        fade_out: (c.fade_out * rate) as f32,
        fade_shape: c.fade_shape,
    })
}

/// A unit's state, empty, and the frames it holds its input back.
fn make_state(
    unit: &Unit,
    patch: &Patch,
    config: Config,
    samples: &Samples,
    plugin: &mut dyn FnMut(&str) -> Option<Box<dyn AudioPlugin>>,
    budget: &mut Budget<'_>,
) -> Result<(State, usize), AudioError> {
    let channels = usize::from(config.channels);
    let rate = config.rate as f32;
    let frames = |seconds: f32| (seconds * rate).round() as usize;
    let state = match unit {
        Unit::Synth(s) => {
            let notes = s.notes.schedule(&patch.tempo, config.rate, "Synth.notes")?;
            State::Synth(Box::new(SynthState::new(s.clone(), notes)))
        }
        Unit::Sampler(s) => {
            let mut held = Vec::with_capacity(s.zones.len());
            for (i, z) in s.zones.iter().enumerate() {
                let at = format!("Sampler.zones[{i}]");
                let pcm = sample(samples, &z.sample, &format!("{at}.sample"))?;
                if let ZonePlay::Loop { start, end } = z.play
                    && (start >= end || end as usize > pcm.frames())
                {
                    return Err(AudioError::invalid(
                        format!("{at}.play.Loop"),
                        format!(
                            "must rise and end within the sample's {} frames",
                            pcm.frames()
                        ),
                    ));
                }
                held.push(pcm.clone());
            }
            let notes = s
                .notes
                .schedule(&patch.tempo, config.rate, "Sampler.notes")?;
            State::Sampler(Box::new(SamplerState::new(s.clone(), held, notes)))
        }
        Unit::Clips { clips } => {
            let mut tracks = Vec::with_capacity(clips.len());
            for (i, c) in clips.iter().enumerate() {
                let at = format!("Clips.clips[{i}]");
                let pcm = sample(samples, &c.sample, &format!("{at}.sample"))?;
                tracks.push(make_track(c, pcm, config, budget, &at)?);
            }
            State::Clips(tracks)
        }
        Unit::Input { first } => State::Input {
            first: usize::from(*first),
        },
        Unit::Mix { .. } => State::Mix,
        Unit::Gain { .. } => State::Gain,
        Unit::Pan { .. } => State::Pan,
        Unit::Eq { bands } => State::Eq {
            made: bands.iter().map(|b| (*b, b.coefficients(rate))).collect(),
            sections: vec![Default::default(); bands.len() * channels],
            bands: bands.clone(),
        },
        Unit::Filter { kind, .. } => State::Filter {
            kind: *kind,
            channels: vec![Svf::default(); channels],
        },
        Unit::Compressor { window, .. } => State::Compressor {
            power: match budget.take(frames(*window), "Compressor.window")? {
                0 => None,
                n => Some(RunningMean::new(n, 0.0)),
            },
            gain_db: 0.0,
        },
        Unit::Limiter { lookahead, .. } => {
            let n = frames(*lookahead);
            let lines = budget.lines(channels, n, "Limiter.lookahead")?;
            let state = State::Limiter {
                least: SlidingLeast::new(n + 1),
                mean: RunningMean::new(n + 1, 1.0),
                held: 1.0,
                lines,
                lookahead: n,
            };
            return Ok((state, n));
        }
        Unit::Gate { .. } => State::Gate {
            state: GateState::Closed,
            gain: 0.0,
        },
        Unit::Delay { time, .. } => {
            let seconds = match time {
                DelayTime::Seconds(s) => *s,
                DelayTime::Beats(b) => {
                    // At the first tempo, whatever changes follow; the
                    // compile has held the map to one at beat 0.
                    let seconds = f64::from(*b) * 60.0 / patch.tempo.changes[0].bpm;
                    crate::within("Delay.time.Beats", seconds, 0.0..=20.0)?;
                    seconds as f32
                }
            };
            let n = frames(seconds).max(1);
            State::Delay {
                lines: budget.lines(channels, n, "Delay.time")?,
                damped: vec![0.0; channels],
                frames: n,
            }
        }
        Unit::Reverb { size, predelay, .. } => {
            // Milliseconds with no common echo: near-primes a fifth apart at
            // most.
            const LENGTHS: [f32; LINES] = [29.7, 37.1, 41.1, 43.7, 53.0, 59.9, 67.7, 73.1];
            let lengths = LENGTHS.map(|ms| frames(ms * size / 1000.0).max(1));
            let mut lines = Vec::with_capacity(LINES);
            for n in lengths {
                lines.extend(budget.lines(1, n, "Reverb.size")?);
            }
            let n = frames(*predelay);
            State::Reverb {
                predelay: budget.lines(channels, n, "Reverb.predelay")?,
                predelay_frames: n,
                lines,
                frames: lengths,
                damped: [0.0; LINES],
            }
        }
        Unit::Chorus { voices, .. } => State::Chorus {
            voices: usize::from(*voices),
            // The longest delay and half the widest sweep.
            lines: budget.lines(channels, frames(0.075) + 1, "Chorus")?,
            phase: 0.0,
        },
        Unit::Distortion { shape, .. } => State::Distortion {
            shape: *shape,
            before: vec![0.0; channels],
        },
        Unit::Feedback => State::Feedback {
            ring: vec![0.0; budget.take(channels * config.block as usize, "Feedback")?],
            at: 0,
        },
        Unit::Plugin { id } => {
            let plugin = plugin(id)
                .ok_or_else(|| AudioError::invalid("Plugin.id", format!("no plug-in {id:?}")))?;
            let latency = plugin.latency();
            let state = State::Plugin {
                parameters: vec![0.0; plugin.parameters().len()],
                plugin,
            };
            return Ok((state, latency));
        }
    };
    Ok((state, 0))
}

/// Why a program was not taken; it is given back.
pub struct SwapRefused {
    pub program: Box<Program>,
    pub why: SwapRefusal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapRefusal {
    /// The last swap is still fading, or its program not yet taken by
    /// [`Runtime::retired`].
    Busy,
    /// The program is for another rate or other channels.
    OtherConfig,
}

/// What a block came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Processed {
    /// Samples that were no number (the host's input, a plug-in's, or an
    /// overflow) and were made silence where they appeared. 0 in a sound
    /// patch fed numbers.
    pub replaced: u32,
}

/// A program on its way out.
struct Leaving {
    program: Box<Program>,
    /// Frames faded, of `length`.
    done: u32,
    length: u32,
    shape: FadeShape,
}

enum Previous {
    None,
    Leaving(Leaving),
    /// Finished, until the host takes it.
    Retired(Box<Program>),
}

/// Plays a program: the transport, the live events and the swaps. One thread
/// at a time owns it (every method takes `&mut self`); none of its methods
/// allocates, frees, locks or waits, except [`Runtime::bounce`].
pub struct Runtime {
    program: Box<Program>,
    previous: Previous,
    playing: bool,
    at: i64,
    looped: Option<LoopRange>,
    jumped: bool,
    /// Frames made, for the slices' grid.
    made: u64,
}

impl Runtime {
    /// Stopped at frame 0.
    pub fn new(program: Box<Program>) -> Runtime {
        Runtime {
            program,
            previous: Previous::None,
            playing: false,
            at: 0,
            looped: None,
            jumped: true,
            made: 0,
        }
    }

    pub fn play(&mut self) {
        self.playing = true;
        self.jumped = true;
    }

    /// The arrangement's notes are released; live ones and tails go on.
    pub fn stop(&mut self) {
        self.playing = false;
    }

    /// Move to timeline frame `at`. A note that started before it is not
    /// heard.
    pub fn seek(&mut self, at: i64) {
        self.at = at;
        self.jumped = true;
    }

    /// Play `range` over and over once its end is reached; `None` runs on.
    /// Ignored, and `false`, when the range does not rise.
    pub fn set_loop(&mut self, range: Option<LoopRange>) -> bool {
        let rises = range.is_none_or(|r| r.end > r.start);
        if rises {
            self.looped = range;
        }
        rises
    }

    pub fn is_playing(&self) -> bool {
        self.playing
    }

    /// The timeline frame the next block starts at.
    pub fn position(&self) -> i64 {
        self.at
    }

    pub fn latency(&self) -> usize {
        self.program.latency
    }

    /// What the program playing was compiled for.
    pub fn config(&self) -> Config {
        self.program.config
    }

    /// Play `next` from the next block on. Units with the same id and shape
    /// keep their state, and the old program fades into the new one over
    /// `fade` frames by `shape`, so nothing clicks. `Linear` leaves a sound
    /// both play as it was; `EqualPower` keeps the power of two that are
    /// unrelated, and lifts one they share by up to 3 dB half way. Both run
    /// until then; take the old one with [`Runtime::retired`] and drop it on
    /// another thread.
    pub fn swap(
        &mut self,
        mut next: Box<Program>,
        fade: u32,
        shape: FadeShape,
    ) -> Result<(), SwapRefused> {
        let why = match &self.previous {
            Previous::Leaving(_) | Previous::Retired(_) => Some(SwapRefusal::Busy),
            Previous::None => {
                let (a, b) = (next.config, self.program.config);
                (a.rate != b.rate || a.channels != b.channels).then_some(SwapRefusal::OtherConfig)
            }
        };
        if let Some(why) = why {
            return Err(SwapRefused { program: next, why });
        }
        next.adopt(&self.program);
        let program = std::mem::replace(&mut self.program, next);
        self.previous = match fade {
            0 => Previous::Retired(program),
            length => Previous::Leaving(Leaving {
                program,
                done: 0,
                length,
                shape,
            }),
        };
        Ok(())
    }

    /// The program the last swap replaced, once it has faded out.
    pub fn retired(&mut self) -> Option<Box<Program>> {
        match std::mem::replace(&mut self.previous, Previous::None) {
            Previous::Retired(p) => Some(p),
            still => {
                self.previous = still;
                None
            }
        }
    }

    /// Make the next block: `output` interleaved, a whole number of frames of
    /// the program's channels (a partial frame at its end is silence).
    /// `input` is the host's, interleaved by `input_channels`; `events` have
    /// their `at` in frames of this block, and one past its end is not
    /// played. The same blocks cut otherwise make the same samples when every
    /// cut is at a multiple of [`SLICE`] frames.
    pub fn process(
        &mut self,
        input: &[f32],
        input_channels: u16,
        events: &[Event],
        output: &mut [f32],
    ) -> Processed {
        let config = self.program.config;
        let channels = usize::from(config.channels);
        let frames = output.len() / channels;
        output[frames * channels..].fill(0.0);
        let mut replaced = 0;
        let mut i = 0;
        while i < frames {
            let mut len = (SLICE - (self.made % SLICE as u64) as usize).min(frames - i);
            if self.playing {
                if let Some(r) = self.looped {
                    if self.at >= r.end {
                        self.at = r.start;
                        self.jumped = true;
                    }
                    len = len.min((r.end - self.at).min(SLICE as i64) as usize);
                }
                len = self.program.until_a_point(self.at, len);
                if let Previous::Leaving(l) = &self.previous {
                    len = l.program.until_a_point(self.at, len);
                }
            }
            let slice = Slice {
                rate: config.rate as f32,
                channels,
                len,
                at: self.at,
                playing: self.playing,
                jumped: self.jumped,
                events,
                offset: i,
                input,
                input_channels: usize::from(input_channels),
            };
            let block = &mut output[i * channels..(i + len) * channels];
            let (made, bad) = self.program.run(&slice);
            replaced += bad;
            for (k, frame) in block.chunks_exact_mut(channels).enumerate() {
                for (c, y) in frame.iter_mut().enumerate() {
                    *y = made[c * SLICE + k];
                }
            }
            let faded = if let Previous::Leaving(l) = &mut self.previous {
                let (old, bad) = l.program.run(&slice);
                replaced += bad;
                for (k, frame) in block.chunks_exact_mut(channels).enumerate() {
                    let t = ((l.done + k as u32) as f32 / l.length as f32).min(1.0);
                    for (c, y) in frame.iter_mut().enumerate() {
                        *y = l.shape.mix(old[c * SLICE + k], *y, t);
                    }
                }
                l.done += len as u32;
                l.done >= l.length
            } else {
                false
            };
            if faded {
                self.previous = match std::mem::replace(&mut self.previous, Previous::None) {
                    Previous::Leaving(l) => Previous::Retired(l.program),
                    other => other,
                };
            }
            for y in block.iter_mut().filter(|y| !y.is_finite()) {
                *y = 0.0;
                replaced += 1;
            }
            self.jumped = false;
            if self.playing {
                self.at += len as i64;
            }
            self.made += len as u64;
            i += len;
        }
        Processed { replaced }
    }

    /// Play `program` from frame `from` for `frames` frames, off the audio
    /// thread, with its latency taken off the front: the file a host exports.
    /// `cancelled` is asked between blocks; once it answers `true` there is
    /// no result. Refused by `frames` past the program's
    /// `config.max_samples`.
    pub fn bounce(
        program: Box<Program>,
        from: i64,
        frames: u64,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<Pcm>, AudioError> {
        let config = program.config;
        let channels = usize::from(config.channels);
        let latency = program.latency as u64;
        let asked = frames
            .saturating_add(latency)
            .saturating_mul(channels as u64);
        if asked > config.max_samples {
            return Err(AudioError::invalid(
                "frames",
                format!("makes {asked} samples, more than config.max_samples"),
            ));
        }
        let mut samples = vec![0.0; asked as usize];
        let mut runtime = Runtime::new(program);
        runtime.seek(from);
        runtime.play();
        for block in samples.chunks_mut(channels * 1024) {
            if cancelled() {
                return Ok(None);
            }
            runtime.process(&[], 0, &[], block);
        }
        samples.drain(..latency as usize * channels);
        Ok(Some(Pcm {
            rate: config.rate,
            channels: config.channels,
            samples,
        }))
    }
}
