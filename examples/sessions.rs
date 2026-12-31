//! The timed sessions of TODO.md M5, "Fast enough".
//!
//! ```sh
//! cargo run --release --features gpu --example sessions -- \
//!     [session…] [--device cpu|gpu|both] [--json path]
//! ```
//!
//! Sessions: `raw_drag`, `brush`, `comp_4k`, `timeline_4k`, `voices`,
//! `catalogue`; none named is all of them. `--device` is `both` in a `gpu`
//! build and `cpu` otherwise. `raw_drag` reads `tests/raws/`
//! (`sh tests/raws/fetch.sh`).
//!
//! **What is timed.** One frame is what an app does for it: the edit, the dab
//! or the step in time, then `render`, with the caller's cache and GPU session
//! kept. On the GPU every node is checked on the device and the checks are read
//! back before `render` returns, so the time holds the device's work. `gpu`
//! leaves the picture on the device; `gpu+read` reads it back. Warm-up frames
//! are run first and not counted. A frame answered wholly from the cache fails
//! its row.
//!
//! **What the other columns are.** `peak` is the largest resident memory seen
//! after a frame, of the whole process: run one session alone for its own.
//! `cache` is what the `RenderCache` holds at the end. `on the CPU` names the
//! kinds that ran there under a GPU placement. The costliest nodes are
//! `NodeReport::micros` a frame; on the GPU that is the time to record a node,
//! not the device's time to run it.

#[path = "../tests/common/font.rs"]
mod font;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Instant;

use pixl_engine::frame::{
    FrameChroma, FrameLayout, FrameSample, FrameSiting, MemoryFrame, YuvMatrix, YuvPlanes,
};
use pixl_engine::graph::live::{LiveBrush, LiveDevice, LiveStroke};
use pixl_engine::graph::lower::comp::graph_from_comp;
use pixl_engine::graph::lower::document::graph_from_document;
use pixl_engine::graph::lower::timeline::{frame_source_key, graph_from_timeline};
use pixl_engine::graph::nodes::pipeline::encode_file::write_encoded_file;
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, SignalRange,
};
use pixl_engine::graph::{
    Edit, Frame, FrameProvider, GpuTarget, Graph, Input, Node, NodeDevice, NodeKind, NodeReport,
    Output, Placement, Rect, RenderCache, RenderReport, RenderRequest, RenderSpan, Resources, Uid,
    Value, apply_edits, render,
};
use pixl_engine::pixl_audio::{
    Config, Edge, Event, EventKind, Patch, PatchNode, Program, Runtime, TempoChange, TempoMap, Unit,
};
use pixl_engine::{
    Between, Clip, ClipSource, ColorSpaceRef, Comp, CompLibrary, Dab, Document, FontData,
    FontFormat, FrameRate, FrameSource, GpuAdapter, GpuBackend, GpuSession, GpuSpec, Image, Param,
    PixlError, Rational, Speed, Threads, Time, Timeline, Transition, TransitionKind, VideoTrack,
};
use serde::Serialize;
use serde_json::{Value as Json, json};

type Res<T> = Result<T, PixlError>;

/// The cache an app keeps between frames, on whichever device.
const CACHE: usize = 2 << 30;
/// A warm-up frame slower than this makes its row count 8 frames, not 30.
const SLOW_MS: f64 = 200.0;
const FONT: &str = "made";

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Cpu,
    /// The picture stays on the device.
    Gpu,
    /// The picture is read back.
    Read,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Cpu => "cpu",
            Mode::Gpu => "gpu",
            Mode::Read => "gpu+read",
        }
    }
}

/// `--device`'s values and the modes each runs.
const DEVICES: [(&str, &[Mode]); 3] = [
    ("cpu", &[Mode::Cpu]),
    ("gpu", &[Mode::Gpu, Mode::Read]),
    ("both", &[Mode::Cpu, Mode::Gpu, Mode::Read]),
];

// ── Measuring ────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
enum Count {
    Fixed(usize),
    /// 30, or 8 when a frame takes over [`SLOW_MS`].
    BySpeed,
}

#[derive(Clone, Copy)]
struct Budget {
    ms: f64,
    /// The quantile held to it: 0.95 for a frame, 1.0 for a deadline.
    of: f64,
}

#[derive(Clone, Copy)]
struct Spec {
    warm: usize,
    count: Count,
    budget: Option<Budget>,
}

const fn budgeted(ms: f64) -> Spec {
    Spec {
        warm: 2,
        count: Count::BySpeed,
        budget: Some(Budget { ms, of: 0.95 }),
    }
}

const UNBUDGETED: Spec = Spec {
    warm: 2,
    count: Count::BySpeed,
    budget: None,
};

/// One frame of a session: what it reports of its nodes.
type Step = Box<dyn FnMut(usize) -> Res<Vec<NodeReport>>>;
/// A row made ready: its frame and the cache it keeps.
type Ready = (Step, Option<Arc<RenderCache>>);

#[derive(Serialize)]
struct Timing {
    frames: usize,
    warm_up: usize,
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    fps: f64,
    budget_ms: Option<f64>,
    met: Option<bool>,
    peak_resident_bytes: Option<usize>,
    cache_bytes: usize,
    on_cpu: BTreeSet<&'static str>,
    /// Kind and milliseconds a frame.
    costliest: Vec<(&'static str, f64)>,
}

#[derive(Serialize)]
#[serde(tag = "outcome")]
enum Outcome {
    Measured(Timing),
    Failed { error: String },
}

#[derive(Serialize)]
struct Record {
    session: &'static str,
    name: String,
    device: &'static str,
    #[serde(flatten)]
    outcome: Outcome,
}

fn elapsed_ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn measure(spec: Spec, mode: Mode, (mut step, cache): Ready) -> Res<Timing> {
    let mut last = 0.0;
    for i in 0..spec.warm {
        let started = Instant::now();
        step(i)?;
        last = elapsed_ms(started);
    }
    let frames = match spec.count {
        Count::Fixed(n) => n,
        Count::BySpeed if last > SLOW_MS => 8,
        Count::BySpeed => 30,
    };
    let mut times = Vec::with_capacity(frames);
    let mut peak: Option<usize> = None;
    let mut on_cpu = BTreeSet::new();
    let mut micros: BTreeMap<&'static str, u64> = BTreeMap::new();
    for i in spec.warm..spec.warm + frames {
        let started = Instant::now();
        let nodes = step(i)?;
        times.push(elapsed_ms(started));
        peak = peak.max(memory_stats::memory_stats().map(|m| m.physical_mem));
        for n in nodes.iter().filter(|n| !n.cache_hit) {
            *micros.entry(n.kind).or_default() += n.micros;
            if mode != Mode::Cpu && n.device == NodeDevice::Cpu {
                on_cpu.insert(n.kind);
            }
        }
    }
    times.sort_by(f64::total_cmp);
    // Nearest rank.
    let at = |q: f64| times[((q * frames as f64).ceil() as usize).clamp(1, frames) - 1];
    let mut costliest: Vec<(&'static str, f64)> = micros
        .into_iter()
        .map(|(kind, us)| (kind, us as f64 / 1e3 / frames as f64))
        .collect();
    costliest.sort_by(|a, b| b.1.total_cmp(&a.1));
    costliest.truncate(3);
    Ok(Timing {
        frames,
        warm_up: spec.warm,
        median_ms: at(0.5),
        p95_ms: at(0.95),
        p99_ms: at(0.99),
        max_ms: at(1.0),
        fps: 1e3 / at(0.5),
        budget_ms: spec.budget.map(|b| b.ms),
        met: spec.budget.map(|b| at(b.of) <= b.ms),
        peak_resident_bytes: peak,
        cache_bytes: cache.map_or(0, |c| c.used()),
        on_cpu,
        costliest,
    })
}

fn line(r: &Record) -> String {
    let head = format!("{:<12} {:<40} {:<8}", r.session, r.name, r.device);
    match &r.outcome {
        Outcome::Failed { error } => format!("{head} failed: {error}"),
        Outcome::Measured(t) => {
            let budget = match (t.budget_ms, t.met) {
                (Some(ms), Some(true)) => format!("{ms:.2} met"),
                (Some(ms), _) => format!("{ms:.2} MISSED"),
                (None, _) => "-".into(),
            };
            let mib = |b: usize| b >> 20;
            let costliest: Vec<String> = t
                .costliest
                .iter()
                .map(|(k, ms)| format!("{k} {ms:.1}"))
                .collect();
            let on_cpu: Vec<&str> = t.on_cpu.iter().copied().collect();
            format!(
                "{head} {:>3} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>8.1}  {:<15} {:>6} {:>6}  {} | on the CPU: {}",
                t.frames,
                t.median_ms,
                t.p95_ms,
                t.p99_ms,
                t.max_ms,
                t.fps,
                budget,
                t.peak_resident_bytes.map_or(0, mib),
                mib(t.cache_bytes),
                costliest.join(", "),
                on_cpu.join(" "),
            )
        }
    }
}

struct Bench {
    modes: &'static [Mode],
    session: Option<Arc<GpuSession>>,
    threads: u32,
    records: Vec<Record>,
}

impl Bench {
    /// Set a row up, measure it and print it. A failure is the row's.
    fn row(
        &mut self,
        session: &'static str,
        name: String,
        mode: Mode,
        spec: Spec,
        setup: impl FnOnce() -> Res<Ready>,
    ) {
        let outcome = match setup().and_then(|ready| measure(spec, mode, ready)) {
            Ok(timing) => Outcome::Measured(timing),
            Err(e) => Outcome::Failed {
                error: e.to_string(),
            },
        };
        let record = Record {
            session,
            name,
            device: mode.name(),
            outcome,
        };
        println!("{}", line(&record));
        self.records.push(record);
    }

    fn host(&self, mode: Mode, cache: usize, resources: Resources) -> Host {
        Host {
            mode,
            session: self.session.clone().filter(|_| mode != Mode::Cpu),
            threads: self.threads,
            cache: RenderCache::new(cache),
            resources,
            cpu_nodes: Vec::new(),
        }
    }
}

// ── Rendering as an app does ─────────────────────────────────────────────────

struct Host {
    mode: Mode,
    /// `None` renders on the CPU.
    session: Option<Arc<GpuSession>>,
    threads: u32,
    cache: Arc<RenderCache>,
    resources: Resources,
    /// Nodes the engine has refused to run on the device, named to it.
    cpu_nodes: Vec<Uid>,
}

/// The node a refusal for want of a GPU kernel names.
fn refused(field: &str) -> Option<Uid> {
    let hex = field.strip_prefix("nodes[")?.split(']').next()?;
    u128::from_str_radix(hex, 16).ok().map(Uid)
}

impl Host {
    /// Render `outputs`, those in `left` staying on the device.
    fn render(
        &mut self,
        graph: &Graph,
        outputs: &[String],
        at: Time,
        roi: Option<Rect>,
        left: &[String],
    ) -> Res<RenderReport> {
        loop {
            let placement = match &self.session {
                None => Placement::Cpu,
                Some(session) => Placement::PerNode {
                    gpu: GpuTarget {
                        session: session.clone(),
                        device_outputs: left.to_vec(),
                    },
                    cpu_nodes: self.cpu_nodes.clone(),
                },
            };
            let result = render(RenderRequest {
                graph: graph.clone(),
                outputs: outputs.to_vec(),
                at,
                span: RenderSpan::Instant,
                roi,
                scale: Rational { num: 1, den: 1 },
                placement,
                threads: Threads::Scoped(self.threads),
                limits: None,
                cancel: None,
                cache: Some(self.cache.clone()),
                resources: self.resources.clone(),
            });
            match result {
                Err(PixlError::InvalidRequest { field, detail })
                    if detail.contains("has no GPU kernel") =>
                {
                    match refused(&field) {
                        Some(uid) if !self.cpu_nodes.contains(&uid) => self.cpu_nodes.push(uid),
                        _ => return Err(PixlError::InvalidRequest { field, detail }),
                    }
                }
                other => return other,
            }
        }
    }

    /// The frame's output, `out`, left on the device or not as the mode says.
    fn frame(&mut self, graph: &Graph, at: Time, roi: Option<Rect>) -> Res<Vec<NodeReport>> {
        let out = ["out".to_string()];
        let left: &[String] = match self.mode {
            Mode::Gpu => &out,
            Mode::Cpu | Mode::Read => &[],
        };
        let nodes = self.render(graph, &out, at, roi, left)?.nodes;
        if !nodes.is_empty() && nodes.iter().all(|n| n.cache_hit) {
            return Err(PixlError::invalid_public(
                "frame",
                "answered wholly from the cache: nothing was timed",
            ));
        }
        Ok(nodes)
    }
}

/// What makes one frame differ from the last.
#[derive(Clone, Copy)]
enum Change {
    /// The decoded pictures are new, so everything over them is made again.
    Inputs,
    /// A slider: leaf `path` of node `uid` is `from + step × frame`.
    Slider {
        uid: Uid,
        path: &'static str,
        from: f64,
        step: f64,
    },
    /// Playback from frame `first` at `fps`.
    Play { first: i64, fps: u32 },
}

fn frames(mut host: Host, mut graph: Graph, change: Change) -> Res<Ready> {
    let cache = host.cache.clone();
    let step: Step = match change {
        Change::Inputs => {
            let read = |uid: Uid| {
                graph
                    .nodes
                    .iter()
                    .any(|n| n.inputs.iter().any(|i| i.from == uid))
            };
            let sources: Vec<Uid> = graph
                .nodes
                .iter()
                .filter(|n| matches!(n.kind, NodeKind::PixelSource(_)) && read(n.uid))
                .map(|n| n.uid)
                .collect();
            let mut made = Vec::new();
            if !sources.is_empty() {
                let names: Vec<String> = sources.iter().map(Uid::to_string).collect();
                let mut with = graph.clone();
                with.outputs
                    .extend(sources.iter().zip(&names).map(|(uid, name)| Output {
                        name: name.clone(),
                        from: *uid,
                    }));
                // Kept on the device, as an app keeps what it decoded.
                let report = host.render(&with, &names, Time::ZERO, None, &names)?;
                made = sources
                    .into_iter()
                    .zip(report.outputs)
                    .map(|(uid, (_, value))| (uid, value))
                    .collect();
            }
            Box::new(move |_| {
                for (uid, value) in &made {
                    host.cache.pin(*uid, value.clone());
                }
                host.frame(&graph, Time::ZERO, None)
            })
        }
        Change::Slider {
            uid,
            path,
            from,
            step,
        } => Box::new(move |i| {
            let edit = Edit::SetParam {
                uid,
                path: path.into(),
                value: json!(from + step * i as f64),
            };
            graph = apply_edits(&graph, &[edit])?.0;
            host.frame(&graph, Time::ZERO, None)
        }),
        Change::Play { first, fps } => Box::new(move |i| {
            let at = Time {
                ticks: first + i as i64,
                timescale: fps,
            };
            host.frame(&graph, at, None)
        }),
    };
    Ok((step, Some(cache)))
}

// ── What graphs are made of ──────────────────────────────────────────────────

fn stated<T: serde::de::DeserializeOwned>(value: Json) -> Res<T> {
    serde_json::from_value(value).map_err(|e| PixlError::invalid_public("row", e))
}

/// The pictures every catalogue graph may read, and the first of its own
/// nodes' uids.
const A: u64 = 1;
const B: u64 = 2;
const HDR: u64 = 3;
const FIRST: u64 = 10;
/// `(uid, key in Resources::pixels, peak in cd/m²)`.
const PICTURES: [(u64, &str, f32); 3] = [(A, "a", 203.0), (B, "b", 203.0), (HDR, "hdr", 1000.0)];

/// The pictures, then `rows` of `[kind, [[port, from]…]]` from uid
/// [`FIRST`] up; the last row is the output.
fn nodes(rows: Json) -> Res<Graph> {
    type Row = (Json, Vec<(String, u64)>);
    let pictures = PICTURES.map(|(uid, key, peak)| {
        let kind = json!({"PixelSource": {"key": key, "range": "Full", "alpha": "None",
            "colour": {"WorkingLinear": {"peak_nits": peak}}}});
        (uid, (kind, Vec::new()))
    });
    let rows: Vec<Row> = stated(rows)?;
    let last = FIRST + (rows.len() as u64).saturating_sub(1);
    let nodes = pictures
        .into_iter()
        .chain((FIRST..).zip(rows))
        .map(|(uid, (kind, inputs))| -> Res<Node> {
            Ok(Node {
                uid: Uid(uid.into()),
                name: String::new(),
                kind: stated(kind)?,
                curves: Vec::new(),
                inputs: inputs
                    .into_iter()
                    .map(|(port, from)| Input {
                        port,
                        from: Uid(from.into()),
                    })
                    .collect(),
            })
        })
        .collect::<Res<Vec<_>>>()?;
    Ok(Graph {
        nodes,
        outputs: vec![Output {
            name: "out".into(),
            from: Uid(last.into()),
        }],
    })
}

/// A lowered graph's output `name` as `out`, the others dropped.
fn out_of(mut graph: Graph, name: &str) -> Graph {
    graph.outputs.retain(|o| o.name == name);
    for o in &mut graph.outputs {
        o.name = "out".into();
    }
    graph
}

fn srgb() -> Json {
    json!({"Encoded": {"space": "Srgb", "intent": "RelativeColorimetric",
        "black_point_compensation": false}})
}

fn on_a(kind: Json) -> Res<Graph> {
    nodes(json!([[kind, [["image", A]]]]))
}

fn grade(ops: Json) -> Res<Graph> {
    on_a(json!({"GradeOps": {"space": srgb(), "ops": ops}}))
}

fn resources() -> Res<Resources> {
    let font = FontData::parse(font::spaced_font(), FontFormat::OpenType, 0)?;
    Ok(Resources {
        stills: HashMap::new(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files: HashMap::new(),
        model_sessions: Vec::new(),
        fonts: [(FONT.to_string(), Arc::new(font))].into(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    })
}

/// Waves under a fine hashed texture, a picture of its own for each key.
fn with_pictures(mut res: Resources, width: u32, height: u32) -> Resources {
    for (uid, key, peak) in PICTURES {
        let samples = (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| (0..3u32).map(move |c| (x, y, c))))
            .map(|(x, y, c)| {
                let wave = (x as f32 * 0.011 + y as f32 * 0.017 + (c + uid as u32) as f32).sin();
                let hash = (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ c)
                    .wrapping_mul(2_654_435_761)
                    >> 24;
                (0.45 + 0.35 * wave + 0.0004 * hash as f32) * (peak / 203.0)
            })
            .collect();
        let picture = CallerPixels {
            width,
            height,
            channels: 3,
            samples: PixelSamples::F32(samples),
        };
        res.pixels.insert(key.into(), Arc::new(picture));
    }
    res
}

/// A small PNG for the layers that place a picture.
fn png() -> Res<Vec<u8>> {
    let (w, h) = (480u32, 270u32);
    let samples: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            [(x / 2) as u8, (y % 256) as u8, ((x + y) / 3) as u8, 255]
        })
        .collect();
    let mut bytes = Vec::new();
    let failed = |e: png::EncodingError| PixlError::invalid_public("png", e);
    let mut encoder = png::Encoder::new(&mut bytes, w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(failed)?;
    writer.write_image_data(&samples).map_err(failed)?;
    writer.finish().map_err(failed)?;
    Ok(bytes)
}

/// A closed blob of four knots about `(x, y)`.
fn blob(x: f32, y: f32, r: f32) -> Json {
    let knot = |dx: f32, dy: f32, tx: f32, ty: f32| {
        let (ax, ay) = (x + r * dx, y + r * dy);
        json!({"anchor": [ax, ay], "in_ctrl": [ax - 0.5 * r * tx, ay - 0.5 * r * ty],
            "out_ctrl": [ax + 0.5 * r * tx, ay + 0.5 * r * ty]})
    };
    json!({"closed": true, "op": "Combine", "knots": [
        knot(1.0, 0.0, 0.0, 1.0), knot(0.0, 1.0, -1.0, 0.0),
        knot(-1.0, 0.0, 0.0, -1.0), knot(0.0, -1.0, 1.0, 0.0)]})
}

fn path(subpaths: Vec<Json>) -> Json {
    json!({"subpaths": subpaths, "fill_rule": "NonZero", "inverted": false})
}

/// 500 blobs over the canvas.
fn many_blobs(w: u32, h: u32) -> Json {
    let cell = [w as f32 / 25.0, h as f32 / 20.0];
    path(
        (0..500)
            .map(|i| {
                let (x, y) = ((i % 25) as f32 + 0.5, (i / 25) as f32 + 0.5);
                blob(x * cell[0], y * cell[1], 0.6 * cell[0].min(cell[1]))
            })
            .collect(),
    )
}

fn stroke(width: f32) -> Json {
    json!({"width": width, "paint": {"Solid": [0.9, 0.8, 0.2]}, "opacity": 0.9,
        "align": "Center", "cap": "Round", "join": "Round", "miter_limit": 4.0,
        "dashes": [], "dash_offset": 0.0, "width_profile": null})
}

fn stops() -> Json {
    json!([{"position": 0.0, "colour": [0.9, 0.2, 0.1]}, {"position": 0.5, "colour": [0.2, 0.8, 0.3]},
        {"position": 1.0, "colour": [0.1, 0.3, 0.9]}])
}

fn placed(offset: [f32; 2], scale: f32, turn: f32) -> Json {
    json!({"offset": offset, "scale": [scale, scale], "rotation_degrees": turn,
        "anchor": [0.0, 0.0], "warp": null})
}

/// A document layer: visible, whole, in place; `change` overrides its fields.
fn layer(kind: Json, change: Json) -> Json {
    let mut layer = json!({"name": "layer", "enabled": true, "opacity": 1.0,
        "blend": {"mode": "Normal", "space": "LinearWorking"}, "mask": null,
        "transform": placed([0.0, 0.0], 1.0, 0.0), "kind": kind, "styles": [], "liquify": []});
    if let (Some(into), Json::Object(change)) = (layer.as_object_mut(), change) {
        into.extend(change);
    }
    layer
}

fn blend(mode: &str) -> Json {
    json!({"blend": {"mode": mode, "space": srgb()}})
}

fn radial_mask() -> Json {
    json!({"edge": null, "invert": false, "components": [{"mode": "Add", "opacity": 1.0,
        "invert": false, "refine": null, "smooth": 0.0, "contrast": 0.0, "shift": 0.0,
        "feather": {"radius": 0.05, "edge": "Zero"},
        "shape": {"RadialGradient": {"centre": {"x": 0.5, "y": 0.5}, "radii": {"x": 0.7, "y": 0.4},
            "rotation": 15.0, "feather": 0.4, "ramp": "Smoothstep"}}}}]})
}

fn text_kind(text: String, at: [f32; 2], size: f32) -> Json {
    json!({"Text": {"text": text, "at": at, "size_px": size, "colour": [1.0, 1.0, 1.0],
        "font": {"Resource": {"key": FONT, "fallback_fonts": []}}, "frames": []}})
}

fn document(width: u32, height: u32, layers: Vec<Json>) -> Res<Graph> {
    let document: Document =
        stated(json!({"width": width, "height": height, "layers": layers}))?;
    Ok(out_of(
        graph_from_document(&document, Uid(0), None)?,
        "picture",
    ))
}

// ── 1. A slider dragged on a RAW ─────────────────────────────────────────────

const RAWS: [&str; 2] = ["canon_r5.CR3", "sony_a7r4.ARW"];
const SCREEN: [u32; 2] = [2560, 1440];

/// `(name, the op at its start, its leaf, from, step a frame)`.
fn sliders() -> [(&'static str, Json, &'static str, f64, f64); 2] {
    let none = json!({"r": 0.0, "g": 0.0, "b": 0.0});
    let one = json!({"r": 1.0, "g": 1.0, "b": 1.0});
    [
        (
            "exposure",
            json!({"Primary": {"exposure": 0.0, "lift": none, "gamma": one, "gain": one,
                "contrast": 1.0, "contrast_pivot": 0.435, "saturation": 1.0, "hue_shift": 0.0}}),
            "/ops/0/Primary/exposure",
            -0.5,
            0.02,
        ),
        (
            "clarity",
            json!({"LocalContrast": {"amount": 0.1, "radius": 0.02, "midtones": 0.5}}),
            "/ops/0/LocalContrast/amount",
            0.1,
            0.02,
        ),
    ]
}

/// The RAW developed once and kept, fitted to the screen, then the slider.
fn raw_frames(
    mut host: Host,
    file: &str,
    op: Json,
    path: &'static str,
    from: f64,
    step: f64,
) -> Res<Ready> {
    let at = format!("{}/tests/raws/{file}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(&at).map_err(|e| PixlError::invalid_public(&at, e))?;
    host.resources.files.insert("raw".into(), Arc::new(bytes));
    let node = |uid: u128, kind: Json, inputs: &[(&str, u128)]| {
        Ok::<_, PixlError>(Node {
            uid: Uid(uid),
            name: String::new(),
            kind: stated(kind)?,
            curves: Vec::new(),
            inputs: inputs
                .iter()
                .map(|(port, from)| Input {
                    port: (*port).into(),
                    from: Uid(*from),
                })
                .collect(),
        })
    };
    let out = |from: u128| {
        vec![Output {
            name: "out".into(),
            from: Uid(from),
        }]
    };
    let mut graph = Graph {
        nodes: vec![
            node(
                1,
                json!({"RawDecode": {"source": {"Key": "raw"},
                    "dng_opcodes": {"list1": "Apply", "list2": "Apply"},
                    "frame": {"crop": "Best", "resolution": "Full", "upright": true}}}),
                &[],
            )?,
            node(
                2,
                json!({"RawDevelop": {"colour": "Embedded", "mode": {"Scene": {
                    "white_balance": "AsShot", "highlights": "Clip", "denoise": null,
                    "colour": "Container", "demosaic": "Classic"}}}}),
                &[("mosaic", 1)],
            )?,
        ],
        outputs: out(2),
    };
    let names = ["out".to_string()];
    let developed = host.render(&graph, &names, Time::ZERO, None, &names)?;
    let Some((_, Value::Image(image))) = developed.outputs.first() else {
        return Err(PixlError::invalid_public("raw", "the develop made no picture"));
    };
    let (w, h) = (image.rect.width, image.rect.height);
    println!(
        "# {file} develops to {w}x{h}, {:.1} MP",
        f64::from(w) * f64::from(h) / 1e6
    );
    let fit = (f64::from(SCREEN[0]) / f64::from(w)).min(f64::from(SCREEN[1]) / f64::from(h));
    let side = |s: u32| (f64::from(s) * fit).round() as u32;
    graph.nodes.push(node(
        3,
        json!({"Resample": {"width": side(w), "height": side(h), "resampler": "Lanczos3"}}),
        &[("image", 2)],
    )?);
    graph.nodes.push(node(
        4,
        json!({"GradeOps": {"space": srgb(), "ops": [op]}}),
        &[("image", 3)],
    )?);
    graph.outputs = out(4);
    let change = Change::Slider {
        uid: Uid(4),
        path,
        from,
        step,
    };
    frames(host, graph, change)
}

fn raw_drag(b: &mut Bench) -> Res<()> {
    for file in RAWS {
        for (slider, op, path, from, step) in sliders() {
            for &mode in b.modes {
                let host = b.host(mode, CACHE, resources()?);
                let op = op.clone();
                b.row(
                    "raw_drag",
                    format!("{file} {slider}"),
                    mode,
                    budgeted(16.0),
                    move || raw_frames(host, file, op, path, from, step),
                );
            }
        }
    }
    Ok(())
}

// ── 2. A brush on a 50-layer document ────────────────────────────────────────

const PAGE: [u32; 2] = [3000, 2000];

/// 49 layers of fills, shapes and adjustments under one paint layer.
fn painted_document() -> Res<Graph> {
    let [w, h] = PAGE.map(|v| v as f32);
    let under = (0..49u32).map(|i| {
        let (x, y) = (
            (i % 7) as f32 / 7.0 * w + 200.0,
            (i / 7) as f32 / 7.0 * h + 150.0,
        );
        let shape = path(vec![blob(x, y, 260.0)]);
        match i % 5 {
            0 => layer(
                json!({"Gradient": {"from": [0.9, 0.7, 0.4], "to": [0.1, 0.2, 0.5],
                    "start": [0.0, 0.0], "end": [1.0, 1.0]}}),
                json!({"opacity": 0.3}),
            ),
            1 => layer(
                json!({"Vector": {"path": shape, "fill": {"Solid": [0.8, 0.1, 0.5]}, "stroke": null}}),
                blend("Multiply"),
            ),
            2 => layer(
                json!({"Vector": {"path": shape, "fill": null, "stroke": stroke(12.0)}}),
                json!({}),
            ),
            3 => layer(
                json!({"Adjustment": {"layer": {"name": "grade", "enabled": true, "mask": radial_mask(),
                    "opacity": 0.5, "blend": {"mode": "Normal", "space": "LinearWorking"},
                    "stages": [{"space": srgb(), "ops": [{"Tone": {"highlights": -0.2,
                        "shadows": 0.2, "whites": 0.0, "blacks": 0.0, "smoothing": null,
                        "base": null}}]}]}}}),
                json!({}),
            ),
            _ => layer(
                json!({"Solid": {"colour": [0.3, 0.5, 0.2]}}),
                json!({"opacity": 0.1}),
            ),
        }
    });
    let paint = layer(
        json!({"Paint": {"colour": [0.2, 0.7, 0.9], "pen": "Unstated", "tip": "Round",
            "dynamics": {"seed": 3, "size_jitter": 0.0, "opacity_jitter": 0.0, "scatter": 0.0},
            "strokes": {"strokes": [{"softness": 0.4, "flow": 0.8,
                "dabs": [{"x": 0.2, "y": 0.2, "radius": 0.05, "pressure": 1.0}]}]}}}),
        json!({}),
    );
    document(PAGE[0], PAGE[1], under.chain([paint]).collect())
}

/// One dab a frame on a live stroke, its picture pinned on the paint node
/// and the rectangle it changed rendered.
fn brush_frames(mut host: Host) -> Res<Ready> {
    let graph = painted_document()?;
    let Some((uid, paint)) = graph.nodes.iter().find_map(|n| {
        let NodeKind::PaintStrokes(p) = &n.kind else {
            return None;
        };
        Some((n.uid, p.clone()))
    }) else {
        return Err(PixlError::invalid_public("brush", "no paint node"));
    };
    let device = match &host.session {
        None => LiveDevice::Cpu,
        Some(session) => LiveDevice::Gpu(session.clone()),
    };
    let threads = Threads::Scoped(host.threads);
    let mut stroke = LiveStroke::begin(LiveBrush::Paint(paint), 0.4, 0.8, &device, None, &threads)?;
    let cache = host.cache.clone();
    let step: Step = Box::new(move |i| {
        let t = i as f32 * 0.02;
        let dab = Dab {
            x: 0.1 + 0.8 * (t % 1.0),
            y: 0.5 + 0.3 * (t * 7.0).sin(),
            radius: 0.02,
            pressure: 1.0,
        };
        let update = stroke.stamp(&[dab], &[], &threads, None)?;
        if update.dirty.is_empty() {
            return Ok(Vec::new());
        }
        host.cache.pin(uid, Value::Image(Arc::new(update.image)));
        host.frame(&graph, Time::ZERO, Some(update.dirty))
    });
    Ok((step, Some(cache)))
}

fn brush(b: &mut Bench) -> Res<()> {
    for &mode in b.modes {
        let host = b.host(mode, CACHE, resources()?);
        let spec = Spec {
            warm: 3,
            ..budgeted(8.3)
        };
        b.row("brush", "50 layers 3000x2000".into(), mode, spec, move || {
            brush_frames(host)
        });
    }
    Ok(())
}

// ── 3. A ten-layer 4K comp ───────────────────────────────────────────────────

const UHD: [u32; 2] = [3840, 2160];

/// From `from` to `to` over the first two seconds.
fn moving(from: Json, to: Json) -> Json {
    let key = |at: u32, value: &Json| {
        json!({"at": {"ticks": at, "timescale": 1}, "value": value, "easing": "Smoothstep"})
    };
    json!({"Animated": {"keys": [key(0, &from), key(2, &to)]}})
}

fn comp() -> Res<Graph> {
    let picture = json!({"Image": {"source": {"PngBytes": png()?}, "resampler": "Bilinear"}});
    let still = json!({"opacity": null, "offset": null, "scale": null, "rotation_degrees": null});
    let of = |name: &str, layer: Json, offset: Json, turn: Json| {
        let mut animation = still.clone();
        animation["offset"] = offset;
        animation["rotation_degrees"] = turn;
        json!({"name": name, "kind": {"Document": layer}, "parent": null, "matte": null,
            "depth": null, "transform4": null, "animation": animation, "expressions": [],
            "motion_blur": null, "enabled": true})
    };
    let shape = |x: f32, y: f32, colour: [f32; 3]| {
        json!({"Vector": {"path": path(vec![blob(x, y, 500.0)]), "fill": {"Solid": colour},
            "stroke": stroke(20.0)}})
    };
    let soft = json!({"Adjustment": {"layer": {"name": "blur", "enabled": true, "mask": radial_mask(),
        "opacity": 1.0, "blend": {"mode": "Normal", "space": "LinearWorking"},
        "stages": [{"space": "LinearWorking", "ops": [{"GaussianBlur": {"sigma": 12.0}}]}]}}});
    let gradient = json!({"Gradient": {"from": [0.1, 0.1, 0.2], "to": [0.4, 0.3, 0.2],
        "start": [0.0, 0.0], "end": [1.0, 1.0]}});
    let at_rest = |name: &str, layer: Json| of(name, layer, Json::Null, Json::Null);
    let move_of = |name: &str, layer: Json, from: [f32; 2], to: [f32; 2]| {
        of(name, layer, moving(json!(from), json!(to)), Json::Null)
    };
    let spin = |name: &str, layer: Json, from: [f32; 2], to: [f32; 2], degrees: f32| {
        of(
            name,
            layer,
            moving(json!(from), json!(to)),
            moving(json!(0.0), json!(degrees)),
        )
    };
    let photo = json!({"transform": placed([600.0, 300.0], 4.0, 0.0)});
    let inset = json!({"transform": placed([2400.0, 1400.0], 2.0, -8.0), "opacity": 0.8});
    let spot = json!({"mask": radial_mask(), "opacity": 0.4,
        "blend": {"mode": "Overlay", "space": srgb()}});
    let left = layer(shape(900.0, 800.0, [0.8, 0.1, 0.3]), json!({}));
    let right = layer(shape(2800.0, 1200.0, [0.1, 0.6, 0.8]), blend("Screen"));
    let front = layer(shape(1900.0, 1100.0, [0.9, 0.8, 0.1]), blend("Multiply"));
    let title = text_kind("AB BA AB".into(), [400.0, 500.0], 320.0);
    let caption = text_kind("BABA ABAB".into(), [300.0, 1900.0], 140.0);
    let warm = json!({"Solid": {"colour": [1.0, 0.8, 0.4]}});
    // Bottom first.
    let layers = vec![
        at_rest("ground", layer(gradient, json!({}))),
        move_of("left", left, [0.0, 0.0], [400.0, 200.0]),
        move_of("right", right, [0.0, 0.0], [-500.0, 0.0]),
        spin("photo", layer(picture.clone(), photo), [0.0, 0.0], [300.0, 100.0], 12.0),
        move_of("inset", layer(picture, inset), [0.0, 0.0], [-200.0, -300.0]),
        at_rest("blur", layer(soft, json!({}))),
        at_rest("spot", layer(warm, spot)),
        spin("front", front, [-300.0, 0.0], [300.0, 0.0], 45.0),
        move_of("title", layer(title, json!({})), [0.0, 0.0], [0.0, 900.0]),
        at_rest("caption", layer(caption, json!({}))),
    ];
    let comp: Comp = stated(json!({"name": "ten", "width": UHD[0], "height": UHD[1],
        "layers": layers, "ordering": "Painter"}))?;
    Ok(out_of(
        graph_from_comp(&comp, &CompLibrary::default(), Uid(0))?,
        "image",
    ))
}

fn comp_4k(b: &mut Bench) -> Res<()> {
    for &mode in b.modes {
        let host = b.host(mode, CACHE, resources()?);
        b.row("comp_4k", "ten layers 3840x2160".into(), mode, budgeted(41.0), move || {
            frames(host, comp()?, Change::Play { first: 0, fps: 24 })
        });
    }
    Ok(())
}

// ── 4. A three-track 4K timeline ─────────────────────────────────────────────

const FPS: u32 = 24;

/// Decoded frames held in memory, handed out in turn: no decode is timed.
struct Decoded {
    layout: MemoryFrame,
    frames: Vec<Arc<Vec<u8>>>,
}

/// Four 4:2:0 frames of `sample`, each plane a moving ramp.
fn decoded(sample: FrameSample) -> Decoded {
    let [width, height] = UHD;
    let layout = FrameLayout::Yuv {
        planes: YuvPlanes::CbCr {
            chroma: FrameChroma::Quarter {
                siting: FrameSiting::Left,
            },
        },
        sample,
        range: SignalRange::Limited,
        matrix: YuvMatrix::Bt709,
        alpha: PixelAlpha::None,
    };
    let (planes, len) = layout.packed(width, height);
    let sizes = layout.plane_sizes(width, height);
    // Bytes a sample: the code is its high byte, in 8 bits and in P010 alike.
    let bytes = (sizes[0].row_bytes / u64::from(width)) as usize;
    let frames = (0..4)
        .map(|n| {
            let mut data = vec![0u8; len as usize];
            for (p, (plane, size)) in planes.iter().zip(&sizes).enumerate() {
                for row in 0..size.rows as usize {
                    let at = plane.offset as usize + row * plane.stride as usize;
                    for k in 0..size.row_bytes as usize / bytes {
                        let code = if p == 0 {
                            16 + (k / 16 + row / 16 + n * 9) % 200
                        } else {
                            112 + (k / 64 + row / 64 + n) % 32
                        };
                        data[at + k * bytes + bytes - 1] = code as u8;
                    }
                }
            }
            Arc::new(data)
        })
        .collect();
    Decoded {
        layout: MemoryFrame {
            width,
            height,
            layout,
            planes,
            colour: PixelColour::Space {
                space: ColorSpaceRef::Rec709,
            },
        },
        frames,
    }
}

const LENGTH: Time = Time {
    ticks: 10,
    timescale: 1,
};

impl FrameProvider for Decoded {
    fn frame(&self, at: Time) -> Res<Frame> {
        let n = at.frame_index(FrameRate::new(i64::from(FPS), 1)) as usize;
        Ok(Frame::Memory {
            frame: self.layout.clone(),
            bytes: self.frames[n % self.frames.len()].clone(),
        })
    }
    fn duration(&self) -> Time {
        LENGTH
    }
    fn size(&self) -> (u32, u32) {
        (self.layout.width, self.layout.height)
    }
}

/// What the timeline's own type asks of a source; the graph reads frames
/// through [`FrameProvider`].
impl FrameSource for Decoded {
    fn frame(&self, _at: Time) -> Res<Image> {
        Err(PixlError::invalid_public(
            "frame",
            "read through Resources::frame_sources",
        ))
    }
    fn duration(&self) -> Time {
        LENGTH
    }
}

/// Two clips that fade out and in at 1 s on the middle track, over a whole
/// clip and under a half-clear offset one.
fn timeline_frames(mut host: Host) -> Res<Ready> {
    let eight = Arc::new(decoded(FrameSample::U8));
    let ten = Arc::new(decoded(FrameSample::High { bits: 10 }));
    let half = Time {
        ticks: 1,
        timescale: 2,
    };
    let fade = Transition {
        kind: TransitionKind::Crossfade,
        duration: half,
    };
    let second = |s: i64| Time {
        ticks: s,
        timescale: 1,
    };
    let clip = |source: &Arc<Decoded>, start: i64, long: i64| Clip {
        name: String::new(),
        source: ClipSource::Frames(source.clone()),
        start: second(start),
        duration: second(long),
        trim_start: second(0),
        speed: Speed::Constant(Rational { num: 1, den: 1 }),
        between: Between::Asked,
        reverse: false,
        freeze_at: None,
        opacity: Param::Constant(1.0),
        offset: Param::Constant([0.0, 0.0]),
        transition_in: None,
        transition_out: None,
    };
    let tracks = [
        vec![(clip(&eight, 0, 2), &eight)],
        vec![
            (
                Clip {
                    transition_out: Some(fade.clone()),
                    ..clip(&ten, 0, 1)
                },
                &ten,
            ),
            (
                Clip {
                    transition_in: Some(fade),
                    ..clip(&eight, 1, 1)
                },
                &eight,
            ),
        ],
        vec![(
            Clip {
                opacity: Param::Constant(0.6),
                offset: Param::Constant([320.0, 180.0]),
                ..clip(&ten, 0, 2)
            },
            &ten,
        )],
    ];
    let mut video_tracks = Vec::new();
    for (t, clips) in tracks.into_iter().enumerate() {
        for (c, (_, source)) in clips.iter().enumerate() {
            let source: Arc<dyn FrameProvider> = (*source).clone();
            host.resources
                .frame_sources
                .insert(frame_source_key(t, c), source);
        }
        video_tracks.push(VideoTrack {
            name: String::new(),
            disabled: false,
            grade: None,
            clips: clips.into_iter().map(|(clip, _)| clip).collect(),
        });
    }
    let timeline = Timeline {
        width: UHD[0],
        height: UHD[1],
        fps: FrameRate::new(i64::from(FPS), 1),
        video_tracks,
        audio_tracks: Vec::new(),
    };
    let graph = out_of(graph_from_timeline(&timeline, Uid(0))?, "image");
    // From 0.5 s, where the first fade begins.
    frames(host, graph, Change::Play { first: 12, fps: FPS })
}

fn timeline_4k(b: &mut Bench) -> Res<()> {
    for &mode in b.modes {
        let host = b.host(mode, CACHE, resources()?);
        b.row(
            "timeline_4k",
            "three tracks 3840x2160 NV12+P010".into(),
            mode,
            budgeted(41.0),
            move || timeline_frames(host),
        );
    }
    Ok(())
}

// ── 5. 32 voices in the live player ──────────────────────────────────────────

const RATE: u32 = 48_000;
const BLOCK: usize = 128;
const VOICES: usize = 32;

/// A synth through its effects, each unit reading the one before.
fn chain() -> [Json; 7] {
    let envelope = json!({"attack": 0.01, "decay": 0.2, "sustain": 0.7, "release": 0.3});
    [
        json!({"Synth": {"notes": {"channel": 0, "patterns": [], "placements": []},
            "voices": VOICES, "oscillators": [
                {"wave": "Saw", "semitones": 0.0, "level": 0.5},
                {"wave": {"Square": {"width": 0.4}}, "semitones": -12.0, "level": 0.3}],
            "filter": {"kind": "LowPass", "cutoff_hz": 2000.0, "resonance": 0.3,
                "envelope_octaves": 2.0, "key_track": 0.5},
            "amplitude": envelope, "filter_envelope": envelope,
            "lfo": {"wave": "Sine", "rate_hz": 5.0, "pitch_semitones": 0.1,
                "filter_octaves": 0.2, "level": 0.1},
            "gain": 0.1, "seed": 1}}),
        json!({"Eq": {"bands": [{"HighPass": {"fc_hz": 60.0, "q": 0.7}},
            {"Peaking": {"fc_hz": 1200.0, "gain_db": 3.0, "q": 1.0}},
            {"HighShelf": {"fc_hz": 8000.0, "gain_db": -2.0, "q": 0.7}}]}}),
        json!({"Chorus": {"voices": 3, "rate_hz": 0.8, "depth": 0.004, "delay": 0.012, "mix": 0.4}}),
        json!({"Delay": {"time": {"Beats": 0.75}, "feedback": 0.35, "damping": 0.3, "mix": 0.25}}),
        json!({"Reverb": {"size": 1.5, "decay": 2.5, "damping": 0.4, "predelay": 0.02, "mix": 0.25}}),
        json!({"Compressor": {"threshold_db": -18.0, "ratio": 3.0, "knee_db": 6.0, "attack": 0.01,
            "release": 0.1, "makeup_db": 3.0, "window": 0.01}}),
        json!({"Limiter": {"ceiling_db": -1.0, "lookahead": 0.005, "release": 0.05}}),
    ]
}

/// One block of the runtime a frame, every voice held and one struck again.
fn voice_frames() -> Res<Ready> {
    let nodes = chain()
        .into_iter()
        .zip(1u128..)
        .map(|(unit, id)| -> Res<PatchNode> {
            Ok(PatchNode {
                id,
                unit: stated::<Unit>(unit)?,
                inputs: (id > 1)
                    .then(|| Edge {
                        port: "audio".into(),
                        from: id - 1,
                    })
                    .into_iter()
                    .collect(),
                automation: Vec::new(),
            })
        })
        .collect::<Res<Vec<_>>>()?;
    let patch = Patch {
        output: nodes.len() as u128,
        nodes,
        tempo: TempoMap {
            changes: vec![TempoChange {
                beat: 0.0,
                bpm: 120.0,
            }],
        },
    };
    let config = Config {
        rate: RATE,
        channels: 2,
        block: BLOCK as u32,
        max_samples: 1 << 24,
    };
    let program = Program::compile(
        &patch,
        config,
        &HashMap::new(),
        &mut |_| None,
        &|| false,
    )
    .map_err(|e| PixlError::invalid_public("voices", format!("{e:?}")))?;
    let mut runtime = Runtime::new(Box::new(program));
    runtime.play();
    let mut out = vec![0.0f32; BLOCK * 2];
    let note = |voice: usize| {
        let key = 36 + voice as u8;
        let on = EventKind::NoteOn { key, velocity: 0.6 };
        [EventKind::NoteOff { key }, on].map(|kind| Event {
            at: 0,
            channel: 0,
            kind,
        })
    };
    let step: Step = Box::new(move |i| {
        let events: Vec<Event> = match i {
            0 => (0..VOICES).flat_map(note).collect(),
            _ => note(i % VOICES).to_vec(),
        };
        runtime.process(&[], 0, &events, &mut out);
        std::hint::black_box(&out);
        Ok(Vec::new())
    });
    Ok((step, None))
}

fn voices(b: &mut Bench) -> Res<()> {
    let spec = Spec {
        warm: 400,
        count: Count::Fixed(4000),
        // Under half of the block's own time, every block.
        budget: Some(Budget {
            ms: 0.5 * BLOCK as f64 / f64::from(RATE) * 1e3,
            of: 1.0,
        }),
    };
    let name = "32 voices, 128 frames at 48 kHz".into();
    b.row("voices", name, Mode::Cpu, spec, voice_frames);
    Ok(())
}

// ── The catalogue ────────────────────────────────────────────────────────────

const SIZES: [[u32; 2]; 2] = [[1920, 1080], UHD];
const STILL: Change = Change::Inputs;
const PLAYS: Change = Change::Play {
    first: 24,
    fps: FPS,
};

type Build = fn(u32, u32) -> Res<Graph>;

fn resample(w: u32, h: u32, kernel: &str) -> Res<Graph> {
    on_a(json!({"Resample": {"width": w / 2, "height": h / 2, "resampler": kernel}}))
}

fn still_transform(translate: [f64; 3], rotate: [f64; 3], scale: f64, anchor: [f64; 3]) -> Json {
    json!([{"Transform3": {"translate": translate, "rotate": rotate,
        "scale": [scale, scale, scale], "anchor": anchor}}, []])
}

fn camera(w: u32, h: u32) -> Json {
    json!([{"Camera": {"projection": {"Perspective": {"field_of_view":
        {"VerticalDegrees": {"degrees": 40.0}}, "near": 0.1, "far": "Infinite"}},
        "depth_of_field": "Off", "frame": {"x": 0, "y": 0, "width": w, "height": h}}},
        [["transform", FIRST]]])
}

fn material() -> Json {
    json!({"base_colour": [0.8, 0.6, 0.4], "alpha": 1.0, "base_colour_texture": "Untextured",
        "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
            "occlusion": "Untextured", "emissive": "Untextured"},
        "shading": {"MetallicRoughness": {"metallic": 0.1, "roughness": 0.5,
            "emissive": [0.0, 0.0, 0.0]}},
        "alpha_mode": "Opaque", "faces": "Both"})
}

fn mesh(shape: Json, transform: u64) -> Json {
    json!([{"SceneMesh": {"geometry": {"Primitive": shape}, "morph": [], "skin": "AsBound",
        "material": material()}}, [["transform", transform]]])
}

/// A camera, then `things` (the scene's rows, from uid `FIRST + 2`), two
/// lights, all merged and rendered. `merged` names the things that are
/// scenes.
fn scene(w: u32, h: u32, things: Vec<Json>, merged: &[u64], shadows: Json) -> Res<Graph> {
    let mut rows = vec![
        still_transform([0.0; 3], [0.0; 3], 1.0, [0.0; 3]),
        camera(w, h),
    ];
    rows.extend(things);
    let aim = FIRST + rows.len() as u64;
    let light = |kind: Json, inputs: Json| {
        json!([{"SceneLight": {"light": {"colour": [1.0, 0.95, 0.9], "kind": kind}}}, inputs])
    };
    rows.push(still_transform([0.0; 3], [-45.0, 30.0, 0.0], 1.0, [0.0; 3]));
    rows.push(light(
        json!({"Directional": {"illuminance_lux": 500.0}}),
        json!([["transform", aim]]),
    ));
    rows.push(light(json!({"Ambient": {"luminance_nits": 25.0}}), json!([])));
    let all: Vec<Json> = merged
        .iter()
        .copied()
        .chain([aim + 1, aim + 2])
        .map(|uid| json!(["scenes", uid]))
        .collect();
    rows.push(json!([{"SceneMerge": {}}, all]));
    rows.push(json!([{"SceneRender": {"antialiasing": "RotatedGrid4", "shadows": shadows,
        "exposure_stops": 0.0, "colour": {"headroom_nits": null, "referred": "Display",
        "unbounded": false}}}, [["scene", aim + 3], ["camera", FIRST + 1]]]));
    nodes(Json::Array(rows))
}

/// A sphere of about 100,000 triangles over a floor.
fn sphere_scene(w: u32, h: u32, shadows: Json) -> Res<Graph> {
    let sphere = json!({"Sphere": {"radius": 1.0, "segments": 320, "rings": 160}});
    let floor = json!({"Plane": {"width": 8.0, "height": 8.0}});
    let things = vec![
        still_transform([0.0, 0.0, -4.0], [0.0; 3], 1.0, [0.0; 3]),
        mesh(sphere, FIRST + 2),
        still_transform([0.0, -1.3, -4.0], [-90.0, 0.0, 0.0], 1.0, [0.0; 3]),
        mesh(floor, FIRST + 4),
    ];
    scene(w, h, things, &[FIRST + 3, FIRST + 5], shadows)
}

/// The one thing a simulation row draws, at three units from the camera.
fn simulated(w: u32, h: u32, kind: Json) -> Res<Graph> {
    let things = vec![
        still_transform([0.0, 0.0, -3.0], [0.0; 3], 1.0, [0.0; 3]),
        json!([kind, [["transform", FIRST + 2]]]),
    ];
    scene(w, h, things, &[FIRST + 3], json!("None"))
}

/// `(name, what changes, its graph at a size)`.
const CATALOGUE: &[(&str, Change, Build)] = &[
    ("grade stack", STILL, |_, _| {
        let none = json!({"r": 0.0, "g": 0.0, "b": 0.0});
        let one = json!({"r": 1.0, "g": 1.0, "b": 1.0});
        let primary = json!({"Primary": {"exposure": 0.2, "lift": none, "gamma": one, "gain": one,
            "contrast": 1.15, "contrast_pivot": 0.435, "saturation": 1.1, "hue_shift": 0.0}});
        let band = json!({"hue": 5.0, "saturation": 0.1, "luminance": 0.05});
        let bands = json!({"HslBands": {"red": band, "orange": band, "yellow": band, "green": band,
            "aqua": band, "blue": band, "purple": band, "magenta": band, "smoothing": null}});
        nodes(json!([
            [{"GradeOps": {"space": "LinearWorking", "ops": [
                {"WhiteBalance": {"temperature_kelvin": 7000.0, "tint": 0.0}}, primary]}},
                [["image", A]]],
            [{"GradeOps": {"space": srgb(), "ops": [
                {"Tone": {"highlights": -0.4, "shadows": 0.3, "whites": 0.0, "blacks": -0.1,
                    "smoothing": null, "base": null}},
                {"Vibrance": {"amount": 0.35, "skin_protection": 0.8, "smoothing": null}},
                bands]}}, [["image", FIRST]]],
        ]))
    }),
    ("gaussian blur", STILL, |_, _| {
        grade(json!([{"GaussianBlur": {"sigma": 20.0}}]))
    }),
    ("motion blur", STILL, |_, _| {
        grade(json!([{"MotionBlur": {"distance": 40.0, "angle_degrees": 30.0}}]))
    }),
    ("sharpen", STILL, |_, _| {
        grade(json!([{"Sharpen": {"amount": 1.0, "radius": 1.0, "detail": 0.5, "masking": 0.3}}]))
    }),
    ("clarity", STILL, |_, _| {
        grade(json!([{"LocalContrast": {"amount": 0.5, "radius": 0.02, "midtones": 0.5}}]))
    }),
    ("dehaze", STILL, |_, _| {
        grade(json!([{"Dehaze": {"amount": 0.4, "radius": 0.01, "smoothing": null}}]))
    }),
    ("bloom", STILL, |_, _| {
        grade(json!([{"Bloom": {"amount": 0.4, "radius": 0.02, "source": "All",
            "color": {"r": 1.0, "g": 1.0, "b": 1.0}, "space": "Srgb"}}]))
    }),
    ("halation", STILL, |_, _| {
        grade(json!([{"Halation": {"amount": 0.4, "threshold": 0.6, "softness": 0.2,
            "radius": 0.01, "color": {"r": 1.0, "g": 0.3, "b": 0.1}, "space": "Srgb"}}]))
    }),
    ("grain", STILL, |_, _| {
        grade(json!([{"Grain": {"amount": 0.3, "size": 0.001, "roughness": 0.5, "seed": 7,
            "response": "Midtones", "chroma": {"amount": 0.3, "size": 2.0}}}]))
    }),
    ("denoise", STILL, |_, _| {
        grade(json!([{"Denoise": {"luminance": 0.5, "luminance_detail": 0.5, "color": 0.5,
            "color_detail": 0.5, "reach": 0.01}}]))
    }),
    ("glow node", STILL, |_, _| {
        on_a(json!({"Glow": {"radius": 40.0, "strength": 0.5, "colour": null}}))
    }),
    ("light rays", STILL, |_, _| {
        on_a(json!({"LightRays": {"direction": [1.0, 0.5], "length": 80.0, "strength": 0.5}}))
    }),
    ("lens flare", STILL, |_, _| {
        on_a(json!({"LensFlare": {"centre": [0.3, 0.3], "strength": 0.6, "ghosts": 6}}))
    }),
    ("glitch", STILL, |_, _| {
        on_a(json!({"Glitch": {"amount": 0.3, "seed": 5}}))
    }),
    ("fractal noise", STILL, |_, _| {
        on_a(json!({"FractalNoise": {"seed": 3, "octaves": 6, "scale": 64.0, "gain": 0.5,
            "animation": "Still"}}))
    }),
    ("resize nearest", STILL, |w, h| resample(w, h, "Nearest")),
    ("resize bilinear", STILL, |w, h| resample(w, h, "Bilinear")),
    ("resize catmull-rom", STILL, |w, h| resample(w, h, "CatmullRom")),
    ("resize lanczos3", STILL, |w, h| resample(w, h, "Lanczos3")),
    ("place", STILL, |w, h| {
        let centre = [f64::from(w) / 2.0, f64::from(h) / 2.0, 0.0];
        nodes(json!([
            still_transform([40.0, 20.0, 0.0], [0.0, 0.0, 7.0], 0.8, centre),
            [{"Place": {"resampler": "CatmullRom"}}, [["image", A], ["transform", FIRST]]],
        ]))
    }),
    ("warp grid", STILL, |w, _| {
        let push = f64::from(w) / 40.0;
        let offsets: Vec<[f64; 2]> = (0..9).map(|i| [push * f64::from(i % 2), 0.0]).collect();
        on_a(json!({"WarpGrid": {"resampler": "Bilinear",
            "grid": {"cols": 3, "rows": 3, "offsets": offsets}}}))
    }),
    ("composite overlay", STILL, |_, _| {
        nodes(json!([[{"Composite": {"blend": {"mode": "Overlay", "space": srgb()}, "opacity": 0.8}},
            [["under", A], ["over", B]]]]))
    }),
    ("mask radial, feather, mix", STILL, |_, _| {
        nodes(json!([
            [{"MaskRadialGradient": {"gradient": {"centre": {"x": 0.5, "y": 0.5},
                "radii": {"x": 0.7, "y": 0.4}, "rotation": 15.0, "feather": 0.4,
                "ramp": "Smoothstep"}}}, [["frame", A]]],
            [{"PlaneFeather": {"feather": {"radius": 0.02, "edge": "Zero"}}}, [["plane", FIRST]]],
            [{"Mix": {"opacity": 1.0}}, [["under", A], ["over", B], ["mask", FIRST + 1]]],
        ]))
    }),
    ("mask guided refine", STILL, |_, _| {
        nodes(json!([
            [{"MaskRadialGradient": {"gradient": {"centre": {"x": 0.5, "y": 0.5},
                "radii": {"x": 0.7, "y": 0.4}, "rotation": 0.0, "feather": 0.1,
                "ramp": "Linear"}}}, [["frame", A]]],
            [{"PlaneRefine": {"refine": {"Guided": {"radius": 0.01, "epsilon": 0.001,
                "guide": "Colour"}}, "space": "LinearWorking"}},
                [["plane", FIRST], ["image", A]]],
        ]))
    }),
    ("tone map BT.2390", STILL, |_, _| {
        nodes(json!([[{"ToneMap": {"operator": "Bt2390", "mode": "MaxRgb",
            "source_peak_nits": 1000.0, "target_peak_nits": 203.0}}, [["image", HDR]]]]))
    }),
    ("vector fill 500 paths", STILL, |w, h| {
        nodes(json!([
            [{"PathLiteral": {"path": many_blobs(w, h)}}, []],
            [{"VectorFill": {"canvas": [w, h], "paint": {"Solid": [0.8, 0.2, 0.4]}}},
                [["geometry", FIRST]]],
        ]))
    }),
    ("vector stroke 500 paths", STILL, |w, h| {
        nodes(json!([
            [{"PathLiteral": {"path": many_blobs(w, h)}}, []],
            [{"VectorStroke": {"canvas": [w, h], "stroke": stroke(4.0)}}, [["geometry", FIRST]]],
        ]))
    }),
    ("text page", STILL, |w, h| {
        let size = h as f32 / 60.0;
        let page = vec!["ABBA BAAB ABAB BABA AABB BBAA ABBA BAAB"; 45].join("\n");
        document(w, h, vec![layer(text_kind(page, [size, 2.0 * size], size), json!({}))])
    }),
    ("linear gradient", STILL, |w, h| {
        nodes(json!([[{"LinearGradientFill": {"canvas": [w, h], "stops": stops(),
            "start": [0.0, 0.0], "end": [w, h]}}, []]]))
    }),
    ("radial gradient", STILL, |w, h| {
        nodes(json!([[{"RadialGradientFill": {"canvas": [w, h], "stops": stops(),
            "centre": [w / 2, h / 2], "radius": h}}, []]]))
    }),
    ("3D 100k triangles lit", STILL, |w, h| {
        sphere_scene(w, h, json!("None"))
    }),
    ("3D 100k triangles shadows", STILL, |w, h| {
        sphere_scene(w, h, json!({"Maps": {"size": 2048, "bias": 0.005, "softness": 1}}))
    }),
    ("particles", PLAYS, |w, h| {
        simulated(
            w,
            h,
            json!({"Particles": {"clock": {"start": {"ticks": 0, "timescale": 1},
                "step": {"ticks": 1, "timescale": FPS}, "keep_every": 1}, "seed": 5,
                "emitter": {"shape": {"Ball": {"radius": 0.3}}, "burst": 500, "rate": 4000.0,
                    "spread_degrees": 40.0, "speed": [0.5, 2.0], "lifetime": [0.5, 1.5]},
                "forces": [{"Gravity": {"acceleration": [0.0, -2.0, 0.0]}}], "colliders": [],
                "max_particles": 20000,
                "shape": {"Solid": {"geometry": {"Box": {"size": [1.0, 1.0, 1.0]}}}},
                "material": material(),
                "life": {"size": [0.04, 0.02], "colour": [[1.0, 1.0, 1.0], [1.0, 0.2, 0.0]],
                    "alpha": [1.0, 1.0]}}}),
        )
    }),
    ("fluid 48x64x48", PLAYS, |w, h| {
        simulated(
            w,
            h,
            json!({"Fluid": {"clock": {"start": {"ticks": 0, "timescale": 1},
                "step": {"ticks": 1, "timescale": FPS}, "keep_every": 1},
                "cells": [48, 64, 48], "cell": 0.03, "walls": "Open",
                "sources": [{"centre": [0.0, -0.7, 0.0], "radius": 0.25, "smoke": 5.0,
                    "heat": 10.0, "velocity": [0.0, 0.5, 0.0]}],
                "lift": 2.0, "weight": 0.1, "swirl": 1.0, "fade": 0.1, "cooling": 0.5,
                "iterations": 30, "look": {"colour": [0.5, 0.5, 0.5], "absorption": 3.0,
                    "flame": "Unseen", "resampler": "Bilinear"}}}),
        )
    }),
];

/// The picture the codecs write and read: 24 MP.
const PHOTO: [u32; 2] = [6000, 4000];

/// `(format, the decoder that reads it back, the encoder's parameters)`.
fn codecs(threads: u32) -> [(&'static str, &'static str, Json); 7] {
    [
        (
            "jpeg",
            "Jpeg",
            json!({"Jpeg": {"quality": 90, "subsampling": "Quarter", "optimize": false,
                "gain_map": null}}),
        ),
        (
            "png",
            "Png",
            json!({"Png": {"compression": "Fast", "filter": "Adaptive"}}),
        ),
        ("tiff", "Tiff", json!({"Tiff": {"compression": "None"}})),
        (
            "webp",
            "WebP",
            json!({"WebP": {"quality": 90, "lossless": false, "method": 4}}),
        ),
        (
            "jxl lossy",
            "Jxl",
            json!({"JxlLossy": {"distance": 1.0, "effort": 4, "threads": threads}}),
        ),
        (
            "jxl lossless",
            "Jxl",
            json!({"JxlLossless": {"effort": 3, "threads": threads}}),
        ),
        (
            "avif",
            "Heif",
            json!({"Avif": {"quality": 80, "lossless": false, "bit_depth": 8, "chroma": "Half",
                "speed": 8, "matrix": "Bt709", "gain_map": null, "threads": threads,
                "tune": "Ssim", "tiling": "Single"}}),
        ),
    ]
}

fn encoded(encode: Json) -> Res<Graph> {
    on_a(json!({"EncodeFile": {"encode": encode, "direct": null, "depth": "Eight",
        "dither": "None", "alpha": false, "reset_exif_orientation": false,
        "signal": {"Sdr": {"space": "Srgb", "intent": "RelativeColorimetric",
            "black_point_compensation": false, "gamut": "Clip"}},
        "metadata": {"exif": false, "icc": true, "xmp": false, "iptc": false}}}))
}

/// The file made once, then decoded each frame.
fn decode_frames(mut host: Host, input: &str, encode: Json) -> Res<Ready> {
    let names = ["out".to_string()];
    let report = host.render(&encoded(encode)?, &names, Time::ZERO, None, &[])?;
    let Some((_, Value::Encoded(file))) = report.outputs.into_iter().next() else {
        return Err(PixlError::invalid_public("encode", "no file was made"));
    };
    host.resources.files.insert("file".into(), file);
    let graph = nodes(json!([[{"DecodeFile": {"source": {"Key": "file"}, "input": input,
        "colour": "Embedded", "gain_map": null, "scale": "Full"}}, []]]))?;
    frames(host, graph, STILL)
}

fn catalogue(b: &mut Bench) -> Res<()> {
    for [w, h] in SIZES {
        let res = with_pictures(resources()?, w, h);
        for &(name, change, build) in CATALOGUE {
            for &mode in b.modes {
                let cache = match change {
                    Change::Inputs | Change::Slider { .. } => 0,
                    // A simulation keeps its states there.
                    Change::Play { .. } => CACHE,
                };
                let host = b.host(mode, cache, res.clone());
                b.row(
                    "catalogue",
                    format!("{name} {w}x{h}"),
                    mode,
                    UNBUDGETED,
                    move || frames(host, build(w, h)?, change),
                );
            }
        }
    }
    let res = with_pictures(resources()?, PHOTO[0], PHOTO[1]);
    let spec = Spec {
        warm: 1,
        ..UNBUDGETED
    };
    // Codecs run on the CPU whatever `--device` says.
    for (format, input, encode) in codecs(b.threads) {
        let (host, to_write) = (b.host(Mode::Cpu, 0, res.clone()), encode.clone());
        let name = |what: &str| format!("{what} {format} 24 MP");
        b.row("catalogue", name("encode"), Mode::Cpu, spec, move || {
            frames(host, encoded(to_write)?, STILL)
        });
        let host = b.host(Mode::Cpu, 0, res.clone());
        b.row("catalogue", name("decode"), Mode::Cpu, spec, move || {
            decode_frames(host, input, encode)
        });
    }
    Ok(())
}

// ── The run ──────────────────────────────────────────────────────────────────

type Session = fn(&mut Bench) -> Res<()>;

const SESSIONS: [(&str, Session); 6] = [
    ("raw_drag", raw_drag),
    ("brush", brush),
    ("comp_4k", comp_4k),
    ("timeline_4k", timeline_4k),
    ("voices", voices),
    ("catalogue", catalogue),
];

fn main() -> Res<()> {
    let mut chosen: Vec<Session> = Vec::new();
    let mut device = if cfg!(feature = "gpu") { "both" } else { "cpu" }.to_string();
    let mut json_path = None;
    let mut args = std::env::args().skip(1);
    let refuse = |field: &str, why: String| PixlError::invalid_public(field, why);
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| refuse(&arg, "takes a value".into()))
        };
        match arg.as_str() {
            "--device" => device = value()?,
            "--json" => json_path = Some(value()?),
            name => {
                let session = SESSIONS
                    .iter()
                    .find(|(s, _)| *s == name)
                    .map(|(_, session)| *session)
                    .ok_or_else(|| refuse("session", format!("no session {name:?}")))?;
                chosen.push(session);
            }
        }
    }
    if chosen.is_empty() {
        chosen = SESSIONS.map(|(_, session)| session).to_vec();
    }
    let modes = DEVICES
        .iter()
        .find(|(name, _)| *name == device)
        .map(|(_, modes)| *modes)
        .ok_or_else(|| refuse("--device", "is cpu, gpu or both".into()))?;
    let session = if modes.iter().any(|m| *m != Mode::Cpu) {
        let session = GpuSession::open(GpuSpec {
            backend: if cfg!(target_vendor = "apple") {
                GpuBackend::Metal
            } else {
                GpuBackend::Vulkan
            },
            adapter: GpuAdapter::HighPerformance,
        })?;
        println!("# GPU: {}", session.adapter());
        Some(session)
    } else {
        None
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(1024) as u32);
    println!("# {threads} CPU threads; times in ms, peak and cache in MiB");
    println!(
        "{:<12} {:<40} {:<8} {:>3} {:>9} {:>9} {:>9} {:>9} {:>8}  {:<15} {:>6} {:>6}  costliest nodes",
        "session",
        "row",
        "device",
        "n",
        "median",
        "p95",
        "p99",
        "max",
        "fps",
        "budget",
        "peak",
        "cache"
    );
    let mut bench = Bench {
        modes,
        session,
        threads,
        records: Vec::new(),
    };
    for session in chosen {
        session(&mut bench)?;
    }
    if let Some(path) = json_path {
        let bytes = serde_json::to_vec_pretty(&bench.records)
            .map_err(|e| PixlError::invalid_public("--json", e))?;
        write_encoded_file(&path, &bytes)?;
    }
    Ok(())
}
