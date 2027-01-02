//! The timed sessions of TODO.md M5, "Fast enough", and of what an app that
//! is time critical asks: frames a second **and** time to respond.
//!
//! ```sh
//! cargo run --release --features gpu --example sessions -- \
//!     [session…] [--device cpu|gpu|both] [--json path]
//! ```
//!
//! Sessions: `raw_drag`, `brush`, `comp_4k`, `timeline_4k`, `voices`,
//! `game_2d`, `game_3d`, `vector_live`, `photo_live`, `dj`, `mix`,
//! `catalogue`, `scrub`, `play_graded`, `play_one`, `play_ahead`, `decode_play`,
//! `mask_paint`, `layer_move`, `layer_opacity`, `layer_blend`, `liquify`,
//! `heal_brush`, `clone_brush`, `smudge`, `type_text`, `scene_build`,
//! `comp_3d`, `pdf_open`, `pdf_view`, `svg_open`, `svg_view`, `psd_open`,
//! `text_page`, `boxes`; none named is all of them. `--device` is `both` in a `gpu`
//! build and `cpu` otherwise. `raw_drag` reads `tests/raws/`
//! (`sh tests/raws/fetch.sh`).
//!
//! **What is timed.** One frame is what an app does for it: the edit, the dab,
//! the key or the step in time, then `render` (or a block of the audio
//! runtime), with the caller's cache and GPU session kept. **Response time**,
//! from that input to its result being ready, is the same clock as the frame
//! time: it is not timed twice. `render` returns with the picture made: the
//! GPU checks every node and the checks are read back before it returns, and
//! the engine holds no frame in flight. `gpu` is ready on the device;
//! `gpu+read` is ready in host memory, `gpu+8bit` too, as 8-bit sRGB made on the
//! device. Left out, and not added up: the host's
//! window system and compositor, display scan-out, and an audio driver's
//! buffers. A frame answered wholly from the cache fails its row. Opening the
//! GPU session compiles its kernels; that is printed once and is in no row.
//!
//! **Two verdicts a budget.** *FPS holds*: the sustained rate (frames over the
//! time they took) is at least one a budget. *Response holds*: the 99th
//! percentile is inside the budget (a sound block's: the worst one). A row is
//! time critical for a budget only when both hold. Pictures are judged at
//! 120 Hz (8.33 ms) and 60 Hz (16.67 ms), a RAW drag at 60 Hz, 4K playback at
//! 30 and 24 frames a second and smaller video at 60, a brush at 8.3 ms;
//! sound at half its block. `missed` counts the frames over 16.67 and
//! 8.33 ms (sound: over the block, a dropout, and over half of it).
//!
//! **Sound's response** is the block's length plus the program's stated
//! latency, printed beside the time to compute it and not judged against a
//! budget of its own. A live edit is a program swap: heard from the next
//! block, so compile, one block and the latency after it is asked for, and
//! whole after the fade.
//!
//! **First response.** `open` is what the row does before its first frame
//! (decoding, developing, compiling); `cold` is the first frame after it, with
//! the row's cache empty of what frames make; `idle` is one frame after a
//! second of nothing.
//!
//! **The second line.** `outside` is the median of a frame's time less the sum
//! of its `NodeReport::micros`: edits, planning, cache keys, and on the GPU
//! the wait for the device, since a node's micros there are the time to record
//! it. `peak` is the largest resident memory seen after a frame, of the whole
//! process: run one session alone for its own. `cache` is what the
//! `RenderCache` holds at the end. `on the CPU` names the kinds that ran there
//! under a GPU placement.

#[path = "../tests/common/font.rs"]
mod font;
#[path = "sessions/pages.rs"]
mod pages;
#[path = "sessions/photoshop.rs"]
mod photoshop;
#[path = "sessions/threed.rs"]
mod threed;
#[path = "sessions/video.rs"]
mod video;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use pixl_engine::frame::{
    FrameChroma, FrameFields, FrameLayout, FrameSample, FrameSiting, MemoryFrame, RgbOrder,
    YuvMatrix, YuvPlanes,
};
use pixl_engine::graph::live::{LiveBrush, LiveDevice, LiveStroke};
use pixl_engine::graph::lower::comp::graph_from_comp;
use pixl_engine::graph::lower::document::graph_from_document;
use pixl_engine::graph::lower::timeline::{frame_source_key, graph_from_timeline};
use pixl_engine::graph::nodes::memory_frame::EncodeFrame;
use pixl_engine::graph::nodes::pipeline::encode_file::write_encoded_file;
use pixl_engine::graph::nodes::pipeline::encode_file::{OutputSignal, SdrSignal, SdrSpace};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, SignalRange,
};
use pixl_engine::graph::nodes::sprites::{Sprite, Sprites};
use pixl_engine::graph::{
    Edit, FastPath, Frame, FrameProvider, GpuTarget, Graph, Input, Node, NodeDevice, NodeKind,
    NodeReport, Output, Placement, Rect, RenderCache, RenderReport, RenderRequest, RenderSpan,
    Resources, Uid, Value, apply_edits, edit_graph, render,
};
use pixl_engine::pixl_audio::{
    Config, Edge, Event, EventKind, LoopRange, Patch, PatchNode, Pcm, Program, Runtime, Samples,
    TempoChange, TempoMap, Unit,
};
use pixl_engine::{
    Between, CancelToken, Clip, ClipSource, ColourSpaceRef, Comp, CompLibrary, Dab, Dither,
    Document, FontData, FontFormat, FrameRate, FrameSource, GamutMap, GpuAdapter, GpuBackend,
    GpuSession, GpuSpec, Image, Param, PixlError, Rational, RenderingIntent, Resampler, Speed,
    Threads, Time, Timeline, Transition, TransitionKind, VideoTrack,
};
use serde::Serialize;
use serde_json::{Value as Json, json};

type Res<T> = Result<T, PixlError>;

/// The cache an app keeps between frames, on whichever device.
const CACHE: usize = 2 << 30;
/// `(a warm-up frame slower than, ms; the frames its row counts)`.
const COUNTS: [(f64, usize); 4] = [(2000.0, 3), (200.0, 8), (25.0, 60), (0.0, 300)];
const HZ120: f64 = 1000.0 / 120.0;
const HZ60: f64 = 1000.0 / 60.0;
const HZ30: f64 = 1000.0 / 30.0;
const FONT: &str = "made";

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Cpu,
    /// The picture stays on the device.
    Gpu,
    /// The picture is read back.
    Read,
    /// The picture is made into 8-bit sRGB on the device and that read back.
    Bytes,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Cpu => "cpu",
            Mode::Gpu => "gpu",
            Mode::Read => "gpu+read",
            Mode::Bytes => "gpu+8bit",
        }
    }
}

/// `--device`'s values and the modes each runs.
const DEVICES: [(&str, &[Mode]); 3] = [
    ("cpu", &[Mode::Cpu]),
    ("gpu", &[Mode::Gpu, Mode::Read, Mode::Bytes]),
    ("both", &[Mode::Cpu, Mode::Gpu, Mode::Read, Mode::Bytes]),
];

// ── Measuring ────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
enum Count {
    Fixed(usize),
    /// By [`COUNTS`].
    BySpeed,
}

#[derive(Clone, Copy)]
struct Spec {
    warm: usize,
    count: Count,
    /// The periods in ms the row is judged at.
    budgets: [Option<f64>; 2],
    /// The quantile of the response held to a budget.
    response_of: f64,
    /// The times in ms whose misses are counted.
    missed: [f64; 2],
}

const fn picture(budgets: [Option<f64>; 2]) -> Spec {
    Spec {
        warm: 2,
        count: Count::BySpeed,
        budgets,
        response_of: 0.99,
        missed: [HZ60, HZ120],
    }
}

const REALTIME: Spec = picture([Some(HZ120), Some(HZ60)]);

/// Playback: 4K at 30 and 24 frames a second, anything smaller at 60.
const fn playback([width, _]: [u32; 2]) -> Spec {
    picture(match width {
        0..=1920 => [Some(HZ60), None],
        _ => [Some(HZ30), Some(41.0)],
    })
}

const fn budgeted(ms: f64) -> Spec {
    picture([Some(ms), None])
}

fn block_ms(block: usize) -> f64 {
    block as f64 / f64::from(RATE) * 1e3
}

/// At least 22 s of blocks, each held to half its length, the worst one too.
fn sound(block: usize) -> Spec {
    Spec {
        warm: 200,
        count: Count::Fixed(22 * RATE as usize / block),
        budgets: [Some(0.5 * block_ms(block)), None],
        response_of: 1.0,
        missed: [block_ms(block), 0.5 * block_ms(block)],
    }
}

/// One frame of a session: what it reports of its nodes.
type Step = Box<dyn FnMut(usize) -> Res<Vec<NodeReport>>>;

/// A row made ready.
struct Ready {
    step: Step,
    /// The cache it keeps.
    cache: Option<Arc<RenderCache>>,
    /// A sound row's.
    heard: Option<Heard>,
}

/// When what an input to the audio runtime does is heard, in ms.
#[derive(Clone, Copy, Serialize)]
struct Heard {
    /// A block's length plus the program's latency.
    response_ms: f64,
    swap: Option<Swap>,
}

#[derive(Clone, Copy, Serialize)]
struct Swap {
    compile_ms: f64,
    /// From asking to the first block that has it.
    heard_ms: f64,
    /// The crossfade after that.
    fade_ms: f64,
}

#[derive(Serialize)]
struct Missed {
    over_ms: f64,
    frames: usize,
    share: f64,
}

#[derive(Serialize)]
struct Response {
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    p999_ms: f64,
    worst_ms: f64,
}

#[derive(Serialize)]
struct Verdict {
    budget_ms: f64,
    fps_holds: bool,
    response_holds: bool,
    time_critical: bool,
}

#[derive(Serialize)]
struct Timing {
    frames: usize,
    warm_up: usize,
    open_ms: f64,
    cold_ms: f64,
    idle_ms: f64,
    sustained_fps: f64,
    missed: [Missed; 2],
    response: Response,
    verdicts: Vec<Verdict>,
    heard: Option<Heard>,
    outside_nodes_ms: Option<f64>,
    peak_resident_bytes: Option<usize>,
    cache_bytes: usize,
    on_cpu: BTreeSet<&'static str>,
    /// Kind and milliseconds a frame.
    costliest: Vec<(&'static str, f64)>,
}

#[derive(Serialize)]
#[serde(tag = "outcome")]
enum Outcome {
    Measured(Box<Timing>),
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

/// `step`'s frame `i`: its time and its nodes.
fn timed(step: &mut Step, i: usize) -> Res<(f64, Vec<NodeReport>)> {
    let started = Instant::now();
    let nodes = step(i)?;
    Ok((elapsed_ms(started), nodes))
}

fn measure(spec: Spec, mode: Mode, open_ms: f64, ready: Ready) -> Res<Timing> {
    let Ready {
        mut step,
        cache,
        heard,
    } = ready;
    let cold_ms = timed(&mut step, 0)?.0;
    let mut last = cold_ms;
    for i in 1..spec.warm {
        last = timed(&mut step, i)?.0;
    }
    let frames = match spec.count {
        Count::Fixed(n) => n,
        Count::BySpeed => COUNTS
            .iter()
            .find(|(over, _)| last > *over)
            .map_or(300, |(_, n)| *n),
    };
    let mut times = Vec::with_capacity(frames);
    let mut outside = Vec::new();
    let mut peak: Option<usize> = None;
    let mut on_cpu = BTreeSet::new();
    let mut micros: BTreeMap<&'static str, u64> = BTreeMap::new();
    for i in spec.warm..spec.warm + frames {
        let (ms, nodes) = timed(&mut step, i)?;
        times.push(ms);
        if !nodes.is_empty() {
            let inside: u64 = nodes.iter().map(|n| n.micros).sum();
            outside.push(ms - inside as f64 / 1e3);
        }
        // Asking takes the system milliseconds, which frames made ahead would use.
        if i % 16 == 0 {
            peak = peak.max(memory_stats::memory_stats().map(|m| m.physical_mem));
        }
        for n in nodes.iter().filter(|n| !n.cache_hit) {
            *micros.entry(n.kind).or_default() += n.micros;
            if mode != Mode::Cpu && n.device == NodeDevice::Cpu {
                on_cpu.insert(n.kind);
            }
        }
    }
    std::thread::sleep(Duration::from_secs(1));
    let idle_ms = timed(&mut step, spec.warm + frames)?.0;
    let sustained_fps = 1e3 * frames as f64 / times.iter().sum::<f64>();
    let missed = spec.missed.map(|over_ms| {
        let over = times.iter().filter(|t| **t > over_ms).count();
        Missed {
            over_ms,
            frames: over,
            share: over as f64 / frames as f64,
        }
    });
    times.sort_by(f64::total_cmp);
    outside.sort_by(f64::total_cmp);
    // Nearest rank.
    let at = |q: f64| times[((q * frames as f64).ceil() as usize).clamp(1, frames) - 1];
    let verdicts = spec
        .budgets
        .into_iter()
        .flatten()
        .map(|budget_ms| {
            let fps_holds = sustained_fps >= 1e3 / budget_ms;
            let response_holds = at(spec.response_of) <= budget_ms;
            Verdict {
                budget_ms,
                fps_holds,
                response_holds,
                time_critical: fps_holds && response_holds,
            }
        })
        .collect();
    let mut costliest: Vec<(&'static str, f64)> = micros
        .into_iter()
        .map(|(kind, us)| (kind, us as f64 / 1e3 / frames as f64))
        .collect();
    costliest.sort_by(|a, b| b.1.total_cmp(&a.1));
    costliest.truncate(3);
    Ok(Timing {
        frames,
        warm_up: spec.warm,
        open_ms,
        cold_ms,
        idle_ms,
        sustained_fps,
        missed,
        response: Response {
            median_ms: at(0.5),
            p95_ms: at(0.95),
            p99_ms: at(0.99),
            p999_ms: at(0.999),
            worst_ms: at(1.0),
        },
        verdicts,
        heard,
        outside_nodes_ms: outside.get(outside.len() / 2).copied(),
        peak_resident_bytes: peak,
        cache_bytes: cache.map_or(0, |c| c.used()),
        on_cpu,
        costliest,
    })
}

/// A row's two lines: the verdicts, then what explains them.
fn line(r: &Record) -> String {
    let head = format!("{:<12} {:<40} {:<8}", r.session, r.name, r.device);
    let t = match &r.outcome {
        Outcome::Failed { error } => return format!("{head} failed: {error}"),
        Outcome::Measured(t) => t,
    };
    let held = |holds: fn(&Verdict) -> bool| {
        let each: Vec<String> = t
            .verdicts
            .iter()
            .map(|v| {
                let word = if holds(v) { "yes" } else { "NO" };
                format!("{:.2}:{word}", v.budget_ms)
            })
            .collect();
        if each.is_empty() {
            "-".into()
        } else {
            each.join(" ")
        }
    };
    let [slow, fast] = t
        .missed
        .each_ref()
        .map(|m| format!("{} ({:.0}%)", m.frames, 100.0 * m.share));
    let p = &t.response;
    let mib = |b: usize| b >> 20;
    let costliest: Vec<String> = t
        .costliest
        .iter()
        .map(|(k, ms)| format!("{k} {ms:.1}"))
        .collect();
    let on_cpu: Vec<&str> = t.on_cpu.iter().copied().collect();
    let outside = t
        .outside_nodes_ms
        .map_or(String::new(), |ms| format!("outside {ms:.2}; "));
    let heard = t.heard.map_or(String::new(), |h| {
        let swap = h.swap.map_or(String::new(), |s| {
            format!(
                ", a swap heard after {:.2} (compile {:.2}) and whole {:.2} later",
                s.heard_ms, s.compile_ms, s.fade_ms
            )
        });
        format!("an input heard after {:.2}{swap}; ", h.response_ms)
    });
    format!(
        "{head} {:>5} {:>8.1} {slow:>12} {fast:>12} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.2}  {:<22} {:<22} {}\n    open {:.1}; cold {:.2}; idle {:.2}; {outside}{heard}peak {}; cache {}; {} | on the CPU: {}",
        t.frames,
        t.sustained_fps,
        p.median_ms,
        p.p95_ms,
        p.p99_ms,
        p.p999_ms,
        p.worst_ms,
        held(|v| v.fps_holds),
        held(|v| v.response_holds),
        held(|v| v.time_critical),
        t.open_ms,
        t.cold_ms,
        t.idle_ms,
        t.peak_resident_bytes.map_or(0, mib),
        mib(t.cache_bytes),
        costliest.join(", "),
        on_cpu.join(" "),
    )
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
        let opened = Instant::now();
        let outcome = match setup().and_then(|ready| measure(spec, mode, elapsed_ms(opened), ready))
        {
            Ok(timing) => Outcome::Measured(Box::new(timing)),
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
            scale: Rational { num: 1, den: 1 },
            resources,
            cpu_nodes: Vec::new(),
            fast: Vec::new(),
            roi: None,
            cancel: None,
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
    /// The proxy scale every render states.
    scale: Rational,
    resources: Resources,
    /// Nodes the engine has refused to run on the device, named to it.
    cpu_nodes: Vec<Uid>,
    /// The fast paths its renders state.
    fast: Vec<FastPath>,
    /// What an edited graph is seen through; `None` for all of it.
    roi: Option<Rect>,
    /// What stops its renders.
    cancel: Option<Arc<CancelToken>>,
}

impl Host {
    /// Render `outputs`, those in `left` staying on the device.
    fn render(
        &mut self,
        graph: &Arc<Graph>,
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
                        fast: self.fast.clone(),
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
                scale: self.scale,
                placement,
                threads: Threads::Scoped(self.threads),
                limits: None,
                cancel: self.cancel.clone(),
                cache: Some(self.cache.clone()),
                resources: self.resources.clone(),
            });
            match result {
                Err(PixlError::InvalidRequest { field, detail })
                    if detail.contains("has no GPU kernel") =>
                {
                    let named = field
                        .strip_prefix("nodes[")
                        .and_then(|f| u128::from_str_radix(f.split(']').next()?, 16).ok())
                        .map(Uid);
                    match named {
                        Some(uid) if !self.cpu_nodes.contains(&uid) => self.cpu_nodes.push(uid),
                        _ => return Err(PixlError::InvalidRequest { field, detail }),
                    }
                }
                other => return other,
            }
        }
    }

    /// `graph` as every frame of a session is handed it, its output as a
    /// window's bytes where the mode asks for them.
    fn held(&self, graph: Graph) -> Arc<Graph> {
        Arc::new(match self.mode {
            Mode::Bytes => eight_bits(graph),
            Mode::Cpu | Mode::Gpu | Mode::Read => graph,
        })
    }

    /// The frame's output, `out`, left on the device or not as the mode says.
    fn frame(&mut self, graph: &Arc<Graph>, at: Time, roi: Option<Rect>) -> Res<Vec<NodeReport>> {
        let out = ["out".to_string()];
        let left: &[String] = match self.mode {
            Mode::Gpu => &out,
            Mode::Cpu | Mode::Read | Mode::Bytes => &[],
        };
        let nodes = self.render(graph, &out, at, roi, left)?.nodes;
        if !nodes.is_empty() && nodes.iter().all(|n| n.cache_hit) {
            return Err(PixlError::invalid(
                "frame",
                "answered wholly from the cache: nothing was timed",
            ));
        }
        Ok(nodes)
    }
}

/// `graph` with its output as a window's 8-bit sRGB pixels.
fn eight_bits(mut graph: Graph) -> Graph {
    const PACK: Uid = Uid(u128::MAX);
    for out in &mut graph.outputs {
        let from = std::mem::replace(&mut out.from, PACK);
        graph.nodes.push(Node {
            uid: PACK,
            name: "pack".into(),
            kind: NodeKind::EncodeFrame(EncodeFrame {
                layout: FrameLayout::Rgb {
                    order: RgbOrder::Bgra,
                    sample: FrameSample::U8,
                    range: SignalRange::Full,
                    alpha: PixelAlpha::Premultiplied,
                },
                signal: OutputSignal::Sdr(SdrSignal {
                    space: SdrSpace::Srgb,
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false,
                    gamut: GamutMap::Clip,
                }),
                dither: Dither::None,
            })
            .into(),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "image".into(),
                from,
            }],
        });
    }
    graph
}

/// What makes one frame differ from the last.
#[derive(Clone)]
enum Change {
    /// The decoded pictures are new, so everything over them is made again.
    Inputs,
    /// The edits an app makes for this frame.
    Edits(Arc<dyn Fn(usize) -> Vec<Edit>>),
    /// Playback from frame `first` at `fps`.
    Play { first: i64, fps: u32 },
    /// Pan and zoom: this frame's scale and viewport.
    View(fn(usize) -> (Rational, Rect)),
}

fn set(uid: Uid, path: &str, value: Json) -> Edit {
    Edit::SetParam {
        uid,
        path: path.into(),
        value,
    }
}

/// A place in `0..1` for frame `i`, never the same twice: a value seen before
/// would come from the cache.
fn place(i: usize) -> f64 {
    (i as f64 * 0.618_033_988_749_895).fract()
}

/// A slider: leaf `path` of node `uid` moves over `from..from + 40 steps`.
fn slider(uid: Uid, path: &'static str, from: f64, step: f64) -> Change {
    Change::Edits(Arc::new(move |i: usize| {
        vec![set(uid, path, json!(from + 40.0 * step * place(i)))]
    }))
}

fn frames(mut host: Host, graph: Graph, change: Change) -> Res<Ready> {
    let cache = host.cache.clone();
    let mut graph = host.held(graph);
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
                .filter(|n| matches!(*n.kind, NodeKind::PixelSource(_)) && read(n.uid))
                .map(|n| n.uid)
                .collect();
            let mut made = Vec::new();
            if !sources.is_empty() {
                let names: Vec<String> = sources.iter().map(Uid::to_string).collect();
                let mut with = graph.clone();
                Arc::make_mut(&mut with)
                    .outputs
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
        Change::Edits(edits) => Box::new(move |i| {
            edit_graph(Arc::make_mut(&mut graph), &edits(i))?;
            let roi = host.roi;
            host.frame(&graph, Time::ZERO, roi)
        }),
        Change::View(view) => Box::new(move |i| {
            let (scale, roi) = view(i);
            host.scale = scale;
            host.frame(&graph, Time::ZERO, Some(roi))
        }),
        Change::Play { first, fps } => Box::new(move |i| {
            let at = Time {
                ticks: first + i as i64,
                timescale: fps,
            };
            host.frame(&graph, at, None)
        }),
    };
    Ok(Ready {
        step,
        cache: Some(cache),
        heard: None,
    })
}

// ── What graphs are made of ──────────────────────────────────────────────────

fn stated<T: serde::de::DeserializeOwned>(value: Json) -> Res<T> {
    serde_json::from_value(value).map_err(|e| PixlError::invalid("row", e))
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
        fonts: [(FONT.to_string(), Arc::new(font))].into(),
        ..Resources::empty()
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
    let failed = |e: png::EncodingError| PixlError::invalid("png", e);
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
        "align": "Centre", "cap": "Round", "join": "Round", "miter_limit": 4.0,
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
            "rotation": 15.0, "feather": 0.4, "ramp": "Smoothstep"}}}]})
}

fn text_kind(text: String, at: [f32; 2], size: f32) -> Json {
    json!({"Text": {"text": text, "at": at, "size_px": size, "colour": [1.0, 1.0, 1.0],
        "font": {"Resource": {"key": FONT, "fallback_fonts": []}}, "frames": []}})
}

fn document(width: u32, height: u32, layers: Vec<Json>) -> Res<Graph> {
    let document: Document = stated(json!({"width": width, "height": height, "layers": layers}))?;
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
    let bytes = std::fs::read(&at).map_err(|e| PixlError::invalid(&at, e))?;
    host.resources.files.insert("raw".into(), Arc::new(bytes));
    let mut rows = vec![
        json!([{"RawDecode": {"source": {"Key": "raw"},
            "dng_opcodes": {"list1": "Apply", "list2": "Apply"},
            "frame": {"crop": "Best", "resolution": "Full", "upright": true}}}, []]),
        json!([{"RawDevelop": {"colour": "Embedded", "mode": {"Scene": {
            "white_balance": "AsShot", "highlights": "Clip", "denoise": null,
            "colour": "Container", "demosaic": "Classic"}}}}, [["mosaic", FIRST]]]),
    ];
    let graph = nodes(json!(rows))?;
    let names = ["out".to_string()];
    let developed = host.render(&Arc::new(graph), &names, Time::ZERO, None, &names)?;
    let Some((_, Value::Image(image))) = developed.outputs.first() else {
        return Err(PixlError::invalid("raw", "the develop made no picture"));
    };
    let (w, h) = (image.rect.width, image.rect.height);
    println!(
        "# {file} develops to {w}x{h}, {:.1} MP",
        f64::from(w) * f64::from(h) / 1e6
    );
    let fit = (f64::from(SCREEN[0]) / f64::from(w)).min(f64::from(SCREEN[1]) / f64::from(h));
    let side = |s: u32| (f64::from(s) * fit).round() as u32;
    rows.push(json!([{"Resample": {"width": side(w), "height": side(h),
        "resampler": "Lanczos3"}}, [["image", FIRST + 1]]]));
    rows.push(json!([{"GradeOps": {"space": srgb(), "ops": [op]}}, [["image", FIRST + 2]]]));
    let change = slider(Uid((FIRST + 3).into()), path, from, step);
    frames(host, nodes(json!(rows))?, change)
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
                    picture([Some(HZ60), None]),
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
        let NodeKind::PaintStrokes(p) = &*n.kind else {
            return None;
        };
        Some((n.uid, p.clone()))
    }) else {
        return Err(PixlError::invalid("brush", "no paint node"));
    };
    let device = match &host.session {
        None => LiveDevice::Cpu,
        Some(session) => LiveDevice::Gpu(session.clone()),
    };
    let threads = Threads::Scoped(host.threads);
    let graph = host.held(graph);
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
    Ok(Ready {
        step,
        cache: Some(cache),
        heard: None,
    })
}

fn brush(b: &mut Bench) -> Res<()> {
    for &mode in b.modes {
        let host = b.host(mode, CACHE, resources()?);
        let spec = Spec {
            warm: 3,
            ..budgeted(8.3)
        };
        b.row(
            "brush",
            "50 layers 3000x2000".into(),
            mode,
            spec,
            move || brush_frames(host),
        );
    }
    Ok(())
}

// ── 3. A ten-layer 4K comp ───────────────────────────────────────────────────

const UHD: [u32; 2] = [3840, 2160];

/// From `from` to `to` over the first two seconds.
fn moving(from: Json, to: Json) -> Json {
    let key = |at: u32, value: &Json| json!({"at": {"ticks": at, "timescale": 1}, "value": value, "easing": "Smoothstep"});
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
    let haze = json!({"Gradient": {"from": [0.8, 0.8, 0.9], "to": [0.2, 0.2, 0.3],
        "start": [0.0, 1.0], "end": [0.0, 0.0]}});
    let veil = json!({"mask": radial_mask(), "opacity": 0.3});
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
        spin(
            "photo",
            layer(picture.clone(), photo),
            [0.0, 0.0],
            [300.0, 100.0],
            12.0,
        ),
        move_of("inset", layer(picture, inset), [0.0, 0.0], [-200.0, -300.0]),
        at_rest("haze", layer(haze, veil)),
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
        b.row(
            "comp_4k",
            "ten layers 3840x2160".into(),
            mode,
            playback(UHD),
            move || frames(host, comp()?, Change::Play { first: 0, fps: 24 }),
        );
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
            chroma: FrameChroma::Yuv420 {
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
            fields: FrameFields::Progressive,
            colour: PixelColour::Space {
                space: ColourSpaceRef::Rec709,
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
        let n = at.frame_index(FrameRate::FPS_24) as usize;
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
    fn describes(&self) -> Option<MemoryFrame> {
        Some(self.layout.clone())
    }
}

/// What the timeline's own type asks of a source; the graph reads frames
/// through [`FrameProvider`].
impl FrameSource for Decoded {
    fn frame(&self, _at: Time) -> Res<Image> {
        Err(PixlError::invalid(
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
                    transition_out: Some(fade),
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
        fps: FrameRate::FPS_24,
        video_tracks,
        audio_tracks: Vec::new(),
    };
    let graph = out_of(graph_from_timeline(&timeline, Uid(0))?, "image");
    let graph = host.held(graph);
    // From 0.5 s, where the first fade begins, and round again at 2 s, where
    // the last clip ends.
    let cache = host.cache.clone();
    Ok(Ready {
        step: Box::new(move |i| {
            let at = Time {
                ticks: 12 + i as i64 % 36,
                timescale: FPS,
            };
            host.frame(&graph, at, None)
        }),
        cache: Some(cache),
        heard: None,
    })
}

fn timeline_4k(b: &mut Bench) -> Res<()> {
    for &mode in b.modes {
        let host = b.host(mode, CACHE, resources()?);
        b.row(
            "timeline_4k",
            "three tracks 3840x2160 NV12+P010".into(),
            mode,
            playback(UHD),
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

/// A unit of a patch and what its ports read: `(port, uid)`.
type UnitRow = (Json, Vec<(&'static str, u128)>);

/// `rows` from uid 1 up compiled for blocks of `block`; the last is heard.
fn program(rows: Vec<UnitRow>, samples: &Samples, block: usize) -> Res<Program> {
    let nodes = rows
        .into_iter()
        .zip(1u128..)
        .map(|((unit, inputs), id)| -> Res<PatchNode> {
            Ok(PatchNode {
                id,
                unit: stated::<Unit>(unit)?,
                inputs: inputs
                    .into_iter()
                    .map(|(port, from)| Edge {
                        port: port.into(),
                        from,
                    })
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
                bpm: BPM,
            }],
        },
    };
    let config = Config {
        rate: RATE,
        channels: 2,
        block: block as u32,
        max_samples: 1 << 28,
    };
    Program::compile(&patch, config, samples, &mut |_| None, &|| false)
        .map_err(|e| PixlError::invalid("patch", format!("{e:?}")))
}

/// What a sound row plays and what its player does to it.
struct Player {
    block: usize,
    samples: Samples,
    /// Frames the timeline goes round in.
    looped: i64,
    /// The events of a block.
    events: fn(usize) -> Vec<Event>,
}

const FADE: u32 = 256;

/// One block of the runtime a frame. `patch(turn)` is the patch as the app
/// has it after `turn` edits: with `edits`, one a second is swapped in, its
/// program compiled beforehand and off the clock.
fn play(player: Player, edits: bool, patch: impl Fn(usize) -> Vec<UnitRow>) -> Res<Ready> {
    let Player {
        block,
        samples,
        looped,
        events,
    } = player;
    let per_second = RATE as usize / block;
    let spec = sound(block);
    let Count::Fixed(blocks) = spec.count else {
        return Err(PixlError::invalid("sound", "a count of blocks"));
    };
    // The idle block is one more.
    let turns = if edits {
        (spec.warm + blocks) / per_second
    } else {
        0
    };
    let mut compiled = Vec::with_capacity(turns + 1);
    let mut compile_ms = Vec::with_capacity(turns + 1);
    for turn in 0..=turns {
        let started = Instant::now();
        compiled.push(Box::new(program(patch(turn), &samples, block)?));
        compile_ms.push(elapsed_ms(started));
    }
    compile_ms.sort_by(f64::total_cmp);
    let compile_ms = compile_ms[compile_ms.len() / 2];
    let mut next = compiled.into_iter();
    let first = next
        .next()
        .ok_or_else(|| PixlError::invalid("sound", "no program"))?;
    let mut runtime = Runtime::new(first);
    let response_ms = block_ms(block) + block_ms(runtime.latency());
    let heard = Heard {
        response_ms,
        swap: edits.then(|| Swap {
            compile_ms,
            heard_ms: compile_ms + response_ms,
            fade_ms: block_ms(FADE as usize),
        }),
    };
    runtime.set_loop(Some(LoopRange {
        start: 0,
        end: looped,
    }));
    runtime.play();
    let mut out = vec![0.0f32; block * 2];
    // Programs swapped out are dropped off the clock, with the row.
    let mut retired = Vec::with_capacity(turns);
    let step: Step = Box::new(move |i| {
        retired.extend(runtime.retired());
        if i > 0
            && i % per_second == 0
            && let Some(program) = next.next()
        {
            runtime
                .swap(
                    program,
                    FADE,
                    pixl_engine::pixl_audio::unit::FadeShape::Linear,
                )
                .map_err(|e| PixlError::invalid("swap", format!("{:?}", e.why)))?;
        }
        runtime.process(&[], 0, &events(i), &mut out);
        std::hint::black_box(&out);
        Ok(Vec::new())
    });
    Ok(Ready {
        step,
        cache: None,
        heard: Some(heard),
    })
}

/// A synth through its effects, each unit reading the one before.
fn synth_rows() -> Vec<UnitRow> {
    chain()
        .into_iter()
        .zip(0u128..)
        .map(|(unit, from)| {
            let inputs = (from > 0).then_some(("audio", from));
            (unit, inputs.into_iter().collect())
        })
        .collect()
}

/// A note struck again, as the host's keyboard sends it.
fn note(voice: usize) -> [Event; 2] {
    let key = 36 + voice as u8;
    let on = EventKind::NoteOn { key, velocity: 0.6 };
    [EventKind::NoteOff { key }, on].map(|kind| Event {
        at: 0,
        channel: 0,
        kind,
    })
}

fn voices(b: &mut Bench) -> Res<()> {
    let player = Player {
        block: BLOCK,
        samples: Samples::new(),
        // Notes are the host's: the timeline only runs on.
        looped: 60 * i64::from(RATE),
        // Every voice held, and one struck again each block.
        events: |i| match i {
            0 => (0..VOICES).flat_map(note).collect(),
            _ => note(i % VOICES).to_vec(),
        },
    };
    let name = "32 voices, 128 frames at 48 kHz".into();
    b.row("voices", name, Mode::Cpu, sound(BLOCK), || {
        play(player, false, |_| synth_rows())
    });
    Ok(())
}

// ── 6. A 2D game: sprites, every one moved every frame ───────────────────────

const HD: [u32; 2] = [1920, 1080];
const SPRITES: [u64; 3] = [100, 500, 1000];
const SPRITE: u32 = 64;

/// Where sprite `k` is at frame `i`.
fn sprite_at(k: u64, i: usize) -> [f64; 3] {
    let i = i as u64;
    let [x, y] = [
        (k * 137 + i * (3 + k % 5)) % u64::from(HD[0] - SPRITE),
        (k * 89 + i * (2 + k % 3)) % u64::from(HD[1] - SPRITE),
    ];
    [x as f64, y as f64, 0.0]
}

/// The rows of a plain ground and one small cached picture, at uids
/// [`FIRST`] and the next.
fn game_2d_rows(host: &mut Host) -> Vec<Json> {
    let half = SPRITE as f32 / 2.0;
    let samples = (0..SPRITE * SPRITE)
        .flat_map(|p| {
            let (x, y) = ((p % SPRITE) as f32 - half, (p / SPRITE) as f32 - half);
            [0.9, 0.6, 0.1, (half - x.hypot(y)).clamp(0.0, 1.0)]
        })
        .collect();
    let disc = CallerPixels {
        width: SPRITE,
        height: SPRITE,
        channels: 4,
        samples: PixelSamples::F32(samples),
    };
    host.resources
        .pixels
        .insert("sprite".into(), Arc::new(disc));
    vec![
        json!([{"Solid": {"rect": {"x": 0, "y": 0, "width": HD[0], "height": HD[1]},
            "rgb": [0.05, 0.08, 0.12], "alpha": 1.0, "colour": {"headroom_nits": null,
            "referred": "Display", "unbounded": false}}}, []]),
        json!([{"PixelSource": {"key": "sprite", "range": "Full", "alpha": "Straight",
            "colour": {"WorkingLinear": {"peak_nits": 203.0}}}}, []]),
    ]
}

/// The ground, then `count` placements of the picture, a layer each.
fn game_2d_frames(mut host: Host, count: u64) -> Res<Ready> {
    let mut rows = game_2d_rows(&mut host);
    let mut under = FIRST;
    for k in 0..count {
        let moved = FIRST + 2 + 3 * k;
        rows.push(still_transform(sprite_at(k, 0), [0.0; 3], 1.0, [0.0; 3]));
        rows.push(json!([{"Place": {"resampler": "Bilinear"}},
            [["image", FIRST + 1], ["transform", moved]]]));
        rows.push(
            json!([{"Composite": {"blend": {"mode": "Normal", "space": "LinearWorking"},
            "opacity": 1.0}}, [["under", under], ["over", moved + 1]]]),
        );
        under = moved + 2;
    }
    let change = Change::Edits(Arc::new(move |i: usize| {
        (0..count)
            .map(|k| {
                let uid = Uid((FIRST + 2 + 3 * k).into());
                set(uid, "/translate", json!(sprite_at(k, i)))
            })
            .collect()
    }));
    frames(host, nodes(Json::Array(rows))?, change)
}

/// The same picture with the `count` sprites one node, replaced each frame.
fn game_2d_batched(mut host: Host, count: u64) -> Res<Ready> {
    let uid = Uid((FIRST + 2).into());
    let mut graph = nodes(Json::Array(game_2d_rows(&mut host)))?;
    let moved = move |i: usize| Node {
        uid,
        name: String::new(),
        kind: NodeKind::Sprites(Sprites {
            width: HD[0],
            height: HD[1],
            resampler: Resampler::Bilinear,
            sprites: (0..count)
                .map(|k| {
                    let [x, y, _] = sprite_at(k, i);
                    Sprite {
                        picture: 0,
                        part: None,
                        transform: [1.0, 0.0, 0.0, 1.0, x, y],
                        opacity: 1.0,
                    }
                })
                .collect(),
        })
        .into(),
        curves: Vec::new(),
        inputs: [("under", FIRST), ("pictures", FIRST + 1)]
            .map(|(port, from)| Input {
                port: port.into(),
                from: Uid(from.into()),
            })
            .into(),
    };
    graph.nodes.push(moved(0));
    graph.outputs[0].from = uid;
    let change = Change::Edits(Arc::new(move |i| {
        vec![Edit::ReplaceNode {
            uid,
            node: moved(i),
        }]
    }));
    frames(host, graph, change)
}

/// How a 2D game's graph holds its sprites: what the row says after their
/// count, and what makes it.
const GAME_2D: [(&str, fn(Host, u64) -> Res<Ready>); 2] =
    [("", game_2d_frames), (", one node", game_2d_batched)];

fn game_2d(b: &mut Bench) -> Res<()> {
    for count in SPRITES {
        for (held, make) in GAME_2D {
            for &mode in b.modes {
                let host = b.host(mode, CACHE, resources()?);
                b.row(
                    "game_2d",
                    format!("{count} sprites{held} 1920x1080"),
                    mode,
                    REALTIME,
                    move || make(host, count),
                );
            }
        }
    }
    Ok(())
}

// ── 7. A 3D game: meshes seen by a moving camera ─────────────────────────────

/// Where the meshes of a 3D game stand.
#[derive(Clone, Copy)]
enum Stand {
    /// In a wall before the camera, all of them seen.
    Wall,
    /// On a ring round the eye, most of them outside the view.
    Round,
}

/// `(meshes, segments, rings, columns, stand)`: about 100,000 triangles in all.
const MESHES: [(u64, u32, u32, u64, Stand); 4] = [
    (1, 320, 160, 1, Stand::Wall),
    (10, 100, 51, 5, Stand::Wall),
    (100, 32, 17, 10, Stand::Wall),
    (100, 32, 17, 10, Stand::Round),
];

fn game_3d_frames(
    host: Host,
    (count, segments, rings, columns, stand): (u64, u32, u32, u64, Stand),
    shadows: Json,
) -> Res<Ready> {
    let down = count.div_ceil(columns);
    let apart = 5.0 / columns as f64;
    let mut things = Vec::new();
    let mut merged = Vec::new();
    for m in 0..count {
        let x = ((m % columns) as f64 - (columns - 1) as f64 / 2.0) * apart;
        let y = ((m / columns) as f64 - (down - 1) as f64 / 2.0) * apart;
        let moved = FIRST + 2 + 2 * m;
        let sphere = json!({"Sphere": {"radius": 0.4 * apart, "segments": segments,
            "rings": rings}});
        let spot = match stand {
            Stand::Wall => [x, y, -8.0],
            Stand::Round => {
                let (sin, cos) = (m as f64 / count as f64 * std::f64::consts::TAU).sin_cos();
                [8.0 * sin, y, -8.0 * cos]
            }
        };
        things.push(still_transform(spot, [0.0; 3], 1.0, [0.0; 3]));
        things.push(mesh(sphere, moved));
        merged.push(moved + 1);
    }
    let graph = scene(HD[0], HD[1], things, &merged, [shadows, json!("None")])?;
    let change = Change::Edits(Arc::new(|i: usize| {
        let turn = i as f64 * 0.1;
        let to = json!([0.5 * turn.sin(), 0.3 * turn.cos(), 0.0]);
        vec![set(Uid(FIRST.into()), "/translate", to)]
    }));
    frames(host, graph, change)
}

fn game_3d(b: &mut Bench) -> Res<()> {
    let maps = json!({"Maps": {"size": 2048, "bias": 0.005, "softness": 1}});
    let shadowed = [
        ("no shadows", json!("None"), vec![]),
        ("shadows 2048", maps.clone(), vec![]),
        (
            "no shadows, hardware edges",
            json!("None"),
            vec![FastPath::HardwareEdges],
        ),
        (
            "shadows 2048, hardware edges",
            maps,
            vec![FastPath::HardwareEdges],
        ),
    ];
    for meshes in MESHES {
        for (name, shadows, fast) in &shadowed {
            // No fast path is the CPU's.
            for &mode in b
                .modes
                .iter()
                .filter(|m| fast.is_empty() || **m != Mode::Cpu)
            {
                let host = Host {
                    fast: fast.clone(),
                    ..b.host(mode, CACHE, resources()?)
                };
                let shadows = shadows.clone();
                b.row(
                    "game_3d",
                    match meshes.4 {
                        Stand::Wall => format!("{} meshes, {name}", meshes.0),
                        Stand::Round => {
                            format!("{} meshes around the camera, {name}", meshes.0)
                        }
                    },
                    mode,
                    REALTIME,
                    move || game_3d_frames(host, meshes, shadows),
                );
            }
        }
    }
    Ok(())
}

// ── 8. An illustration being worked on ───────────────────────────────────────

/// Twice the screen, so the whole of it at scale 1/2 fills 2560x1440.
const BOARD: [u32; 2] = [5120, 2880];
const PATHS: [u32; 3] = [50, 200, 1000];

/// The centre and radius of path `k` of `count`, on a grid over the board.
fn spot(k: u32, count: u32) -> [f32; 3] {
    let columns = (count as f32 * 16.0 / 9.0).sqrt().ceil() as u32;
    let cell = [
        BOARD[0] as f32 / columns as f32,
        BOARD[1] as f32 / count.div_ceil(columns) as f32,
    ];
    [
        ((k % columns) as f32 + 0.5) * cell[0],
        ((k / columns) as f32 + 0.5) * cell[1],
        0.6 * cell[0].min(cell[1]),
    ]
}

/// A viewport of the screen's size, zooming from about 0.52 to 0.98 of the
/// board and drifting over it: every pixel is new.
fn viewport(i: usize) -> (Rational, Rect) {
    // Odd over 64: a reduced fraction.
    let num = 33 + 2 * (i % 16) as i64;
    let [x, y] = [(BOARD[0], 2560, 19), (BOARD[1], 1440, 17)].map(|(board, screen, drift)| {
        (i64::from(board) * num / 64 - screen) / 2 + i as i64 % drift
    });
    (Rational { num, den: 64 }, Rect::new(x, y, 2560, 1440))
}

/// What is done to path `uid`, which lies at `[x, y, r]`.
type Gesture = fn(Uid, [f32; 3]) -> Change;

const GESTURES: [(&str, Gesture); 2] = [
    ("drag a point", |uid, [x, y, r]| {
        Change::Edits(Arc::new(move |i: usize| {
            let to = json!([x + r + 160.0 * place(i) as f32, y]);
            vec![set(uid, "/path/subpaths/0/knots/0/anchor", to)]
        }))
    }),
    ("pan and zoom", |_, _| Change::View(viewport)),
];

/// `count` filled paths, a layer each, as a document holds them.
fn vector_frames(mut host: Host, count: u32, gesture: Gesture) -> Res<Ready> {
    host.scale = Rational { num: 1, den: 2 };
    let layers = (0..count)
        .map(|k| {
            let [x, y, r] = spot(k, count);
            let colour = [(k % 7) as f32 / 7.0, (k % 5) as f32 / 5.0, 0.6];
            let kind = json!({"Vector": {"path": path(vec![blob(x, y, r)]),
                "fill": {"Solid": colour}, "stroke": null}});
            layer(kind, json!({}))
        })
        .collect();
    let graph = document(BOARD[0], BOARD[1], layers)?;
    // The middle one: half the layers lie over it.
    let middle = count / 2;
    let uid = graph
        .nodes
        .iter()
        .filter(|n| matches!(*n.kind, NodeKind::PathLiteral(_)))
        .nth(middle as usize)
        .map(|n| n.uid)
        .ok_or_else(|| PixlError::invalid("vector", "no path node"))?;
    frames(host, graph, gesture(uid, spot(middle, count)))
}

fn vector_live(b: &mut Bench) -> Res<()> {
    for count in PATHS {
        for (name, gesture) in GESTURES {
            for &mode in b.modes {
                let host = b.host(mode, CACHE, resources()?);
                let spec = Spec {
                    warm: 1,
                    ..REALTIME
                };
                b.row(
                    "vector_live",
                    format!("{count} paths, {name}"),
                    mode,
                    spec,
                    move || vector_frames(host, count, gesture),
                );
            }
        }
    }
    Ok(())
}

// ── 9. A photo being graded ──────────────────────────────────────────────────

/// 24 MP fitted to the screen, healed, twelve grade ops of which two are
/// masked groups, and the exposure slider moving.
fn photo_graph() -> Res<(Graph, Change)> {
    let [(_, primary, ..), _] = sliders();
    let band = json!({"hue": 5.0, "saturation": 0.1, "luminance": 0.05});
    let bands = json!({"HslBands": {"red": band, "orange": band, "yellow": band, "green": band,
        "aqua": band, "blue": band, "purple": band, "magenta": band, "smoothing": null}});
    let masked = |op: Json| json!({"Masked": {"mask": radial_mask(), "opacity": 1.0, "ops": [op]}});
    let slope = json!({"r": 1.1, "g": 1.05, "b": 1.0});
    let offset = json!({"r": 0.01, "g": 0.01, "b": 0.01});
    let spot = json!({"shape": {"Circle": {"centre": {"x": 0.4, "y": 0.4}, "radius": 0.02}},
        "source_offset": {"x": 0.08, "y": 0.0}, "feather": {"radius": 0.01, "edge": "Zero"},
        "refine": null, "opacity": 1.0});
    let graph = nodes(json!([
        [{"Resample": {"width": 2160, "height": 1440, "resampler": "Lanczos3"}}, [["image", A]]],
        [{"Retouch": {"channels": 3, "retouch": {"space": "LinearWorking",
            "steps": [{"Heal": spot}]}}}, [["image", FIRST]]],
        [{"GradeOps": {"space": "LinearWorking", "ops": [
            {"WhiteBalance": {"temperature_kelvin": 6800.0, "tint": 0.0}}, primary]}},
            [["image", FIRST + 1]]],
        [{"GradeOps": {"space": srgb(), "ops": [
            {"Tone": {"highlights": -0.4, "shadows": 0.3, "whites": 0.0, "blacks": -0.1,
                "smoothing": null, "base": null}},
            {"Vibrance": {"amount": 0.3, "skin_protection": 0.8, "smoothing": null}},
            bands,
            {"Cdl": {"slope": slope, "offset": offset, "power": slope, "saturation": 1.1}},
            {"LocalContrast": {"amount": 0.3, "radius": 0.02, "midtones": 0.5}},
            {"Dehaze": {"amount": 0.2, "radius": 0.01, "smoothing": null}},
            {"Sharpen": {"amount": 0.8, "radius": 1.0, "detail": 0.5, "masking": 0.3}},
            {"Grain": {"amount": 0.2, "size": 0.001, "roughness": 0.5, "seed": 7,
                "response": "Midtones", "chroma": {"amount": 0.2, "size": 2.0}}},
            masked(json!({"GaussianBlur": {"sigma": 3.0}})),
            masked(json!({"LocalContrast": {"amount": 0.4, "radius": 0.005, "midtones": 0.0}}))]}},
            [["image", FIRST + 2]]],
    ]))?;
    let change = slider(
        Uid((FIRST + 2).into()),
        "/ops/1/Primary/exposure",
        -0.5,
        0.02,
    );
    Ok((graph, change))
}

fn photo_frames(mut host: Host, scale: Rational) -> Res<Ready> {
    host.scale = scale;
    let (graph, change) = photo_graph()?;
    frames(host, graph, change)
}

fn photo_live(b: &mut Bench) -> Res<()> {
    let res = with_pictures(resources()?, PHOTO[0], PHOTO[1]);
    let scales = [
        ("full", Rational { num: 1, den: 1 }),
        ("proxy 1/2", Rational { num: 1, den: 2 }),
    ];
    for (name, scale) in scales {
        for &mode in b.modes {
            let host = b.host(mode, CACHE, res.clone());
            b.row(
                "photo_live",
                format!("24 MP, slider, {name}"),
                mode,
                REALTIME,
                move || photo_frames(host, scale),
            );
        }
    }
    Ok(())
}

// ── The first answer ─────────────────────────────────────────────────────────

/// The photo above, as a host asks for it when the whole comes too late.
enum Asked {
    /// Its parts, one render each.
    Parts(&'static [Rect]),
    /// The whole, given up this long after it was begun.
    Dropped(Duration),
}

const fn part(x: i64, y: i64, width: u32, height: u32) -> Rect {
    Rect {
        x,
        y,
        width,
        height,
    }
}

const ASKED: [(&str, Asked); 3] = [
    (
        "512x512 under the pointer",
        Asked::Parts(&[part(824, 464, 512, 512)]),
    ),
    (
        "in four parts",
        Asked::Parts(&[
            part(0, 0, 1080, 720),
            part(1080, 0, 1080, 720),
            part(0, 720, 1080, 720),
            part(1080, 720, 1080, 720),
        ]),
    ),
    (
        "dropped after 5 ms",
        Asked::Dropped(Duration::from_millis(5)),
    ),
];

fn asked_frames(mut host: Host, asked: &'static Asked, after_dehaze: bool) -> Res<Ready> {
    let (graph, change) = photo_graph()?;
    // The Sharpen that follows the Dehaze, whose light the parts then share.
    let change = match after_dehaze {
        true => slider(Uid((FIRST + 3).into()), "/ops/6/Sharpen/amount", 0.8, 0.02),
        false => change,
    };
    let Change::Edits(edits) = change else {
        return Err(PixlError::invalid("photo", "its slider is no edit"));
    };
    let mut graph = host.held(graph);
    // Both halves of the chain kept before the first is asked for.
    host.frame(&graph, Time::ZERO, None)?;
    let cache = host.cache.clone();
    let step: Step = Box::new(move |i| {
        edit_graph(Arc::make_mut(&mut graph), &edits(i))?;
        match asked {
            Asked::Parts(parts) => {
                let mut reports = Vec::new();
                for part in *parts {
                    reports.extend(host.frame(&graph, Time::ZERO, Some(*part))?);
                }
                Ok(reports)
            }
            Asked::Dropped(after) => {
                let token = CancelToken::new();
                host.cancel = Some(token.clone());
                let done = std::thread::scope(|scope| {
                    scope.spawn(|| {
                        std::thread::sleep(*after);
                        token.cancel();
                    });
                    host.frame(&graph, Time::ZERO, None)
                });
                match done {
                    Err(PixlError::Cancelled { .. }) => Ok(Vec::new()),
                    other => other,
                }
            }
        }
    });
    Ok(Ready {
        step,
        cache: Some(cache),
        heard: None,
    })
}

/// How many frames a host has made ahead of the playhead.
const AHEAD: usize = 4;

/// A comp's frames asked for again after a host made them while it was idle.
fn ahead_frames(mut host: Host) -> Res<Ready> {
    let graph = host.held(comp()?);
    let out = ["out".to_string()];
    let left: &[String] = match host.mode {
        Mode::Gpu => &out,
        Mode::Cpu | Mode::Read | Mode::Bytes => &[],
    };
    let at = |i: usize| Time {
        ticks: (i % AHEAD) as i64,
        timescale: FPS,
    };
    for i in 0..AHEAD {
        host.render(&graph, &out, at(i), None, left)?;
    }
    let (cache, left) = (host.cache.clone(), left.to_vec());
    let step: Step = Box::new(move |i| {
        let nodes = host.render(&graph, &out, at(i), None, &left)?.nodes;
        match nodes.iter().all(|n| n.cache_hit) {
            true => Ok(nodes),
            false => Err(PixlError::invalid(
                "ahead",
                "a frame made ahead was made again",
            )),
        }
    });
    Ok(Ready {
        step,
        cache: Some(cache),
        heard: None,
    })
}

fn first_answer(b: &mut Bench) -> Res<()> {
    let res = with_pictures(resources()?, PHOTO[0], PHOTO[1]);
    for (name, asked) in &ASKED {
        // The slider stands before the Dehaze; for parts, after it too.
        let sliders: &[(&str, bool)] = match asked {
            Asked::Parts(_) => &[("", false), (", after Dehaze", true)],
            Asked::Dropped(_) => &[("", false)],
        };
        for &(where_, after_dehaze) in sliders {
            for &mode in b.modes {
                let host = b.host(mode, CACHE, res.clone());
                b.row(
                    "first_answer",
                    format!("24 MP, slider, {name}{where_}"),
                    mode,
                    REALTIME,
                    move || asked_frames(host, asked, after_dehaze),
                );
            }
        }
    }
    for &mode in b.modes {
        let host = b.host(mode, CACHE, resources()?);
        b.row(
            "first_answer",
            "ten layers 3840x2160, made ahead".into(),
            mode,
            playback(UHD),
            move || ahead_frames(host),
        );
    }
    Ok(())
}

// ── 10 and 11. Two decks, and a mix ──────────────────────────────────────────

const BPM: f64 = 128.0;

/// `seconds` of a stereo tone under noise.
fn tone(seconds: usize, hz: f32) -> Arc<Pcm> {
    let samples = (0..seconds * RATE as usize)
        .flat_map(|f| {
            let turns = hz * (f as f32 / RATE as f32);
            let hash = (f as u32).wrapping_mul(2_654_435_761) >> 24;
            let v = 0.4 * (std::f32::consts::TAU * turns).sin() + 0.1 * (hash as f32 / 255.0 - 0.5);
            [v, 0.8 * v]
        })
        .collect();
    Arc::new(Pcm {
        rate: RATE,
        channels: 2,
        samples,
    })
}

/// A clip of `sample` from the start for `seconds`.
fn clip_of(sample: &str, seconds: usize, speed: f64, pitch: &str, gain: f32) -> Json {
    json!({"Clips": {"clips": [{"sample": sample, "start": 0.0, "duration": seconds,
        "offset": 0.0, "speed": {"Constant": speed}, "pitch": pitch, "gain": gain,
        "fade_in": 0.0, "fade_out": 0.0, "fade_shape": "Linear"}]}})
}

fn three_bands() -> Json {
    json!({"Eq": {"bands": [{"LowShelf": {"fc_hz": 200.0, "gain_db": 2.0, "q": 0.7}},
        {"Peaking": {"fc_hz": 1200.0, "gain_db": -3.0, "q": 1.0}},
        {"HighShelf": {"fc_hz": 6000.0, "gain_db": 1.5, "q": 0.7}}]}})
}

fn compressor(threshold_db: f32) -> Json {
    json!({"Compressor": {"threshold_db": threshold_db, "ratio": 3.0, "knee_db": 6.0,
        "attack": 0.01, "release": 0.1, "makeup_db": 2.0, "window": 0.01}})
}

fn limiter() -> Json {
    json!({"Limiter": {"ceiling_db": -1.0, "lookahead": 0.005, "release": 0.05}})
}

const DECK_SECONDS: usize = 8;

/// `(sample, its tempo, how its speed is matched)`: one deck time-stretched,
/// one repitched.
const DECKS: [(&str, f64, &str); 2] = [("a", 124.0, "Kept"), ("b", 130.0, "Follows")];

/// Each deck at the master tempo through EQ, filter and echo, a crossfader
/// that moves with `turn`, and a limiter.
fn decks(turn: usize) -> Vec<UnitRow> {
    let mut rows: Vec<UnitRow> = Vec::new();
    let mut ends = Vec::new();
    for (sample, bpm, pitch) in DECKS {
        let first = rows.len() as u128 + 1;
        rows.push((
            clip_of(sample, DECK_SECONDS, BPM / bpm, pitch, 0.8),
            Vec::new(),
        ));
        rows.push((three_bands(), vec![("audio", first)]));
        rows.push((
            json!({"Filter": {"kind": "LowPass", "cutoff_hz": 8000.0, "resonance": 0.2}}),
            vec![("audio", first + 1)],
        ));
        rows.push((
            json!({"Delay": {"time": {"Beats": 0.5}, "feedback": 0.3, "damping": 0.3,
                "mix": 0.2}}),
            vec![("audio", first + 2)],
        ));
        ends.push(("inputs", first + 3));
    }
    let across = 0.3 + 0.05 * (turn % 9) as f32;
    rows.push((json!({"Mix": {"gains": [across, 1.0 - across]}}), ends));
    let faded = rows.len() as u128;
    rows.push((limiter(), vec![("audio", faded)]));
    rows
}

/// `count` tracks with EQ and compressor, a reverb and a delay send, and a
/// master chain. An edit moves the first track's threshold.
fn tracks(count: u128, turn: usize) -> Vec<UnitRow> {
    let mut rows: Vec<UnitRow> = Vec::new();
    let mut ends = Vec::new();
    for k in 0..count {
        let first = 3 * k + 1;
        let threshold = if k == 0 {
            -18.0 - (turn % 4) as f32
        } else {
            -18.0
        };
        rows.push((clip_of("t", 1, 1.0, "Follows", 0.1), Vec::new()));
        rows.push((three_bands(), vec![("audio", first)]));
        rows.push((compressor(threshold), vec![("audio", first + 1)]));
        ends.push(("inputs", first + 2));
    }
    let dry = 3 * count + 1;
    let mix = |gain: f32| {
        (
            json!({"Mix": {"gains": vec![gain; ends.len()]}}),
            ends.clone(),
        )
    };
    rows.push(mix(1.0));
    rows.push(mix(0.3));
    rows.push((
        json!({"Reverb": {"size": 1.5, "decay": 2.5, "damping": 0.4, "predelay": 0.02,
            "mix": 1.0}}),
        vec![("audio", dry + 1)],
    ));
    rows.push(mix(0.3));
    rows.push((
        json!({"Delay": {"time": {"Beats": 0.75}, "feedback": 0.35, "damping": 0.3,
            "mix": 1.0}}),
        vec![("audio", dry + 3)],
    ));
    rows.push((
        json!({"Mix": {"gains": [1.0, 0.5, 0.5]}}),
        vec![("inputs", dry), ("inputs", dry + 2), ("inputs", dry + 4)],
    ));
    rows.push((three_bands(), vec![("audio", dry + 5)]));
    rows.push((compressor(-12.0), vec![("audio", dry + 6)]));
    rows.push((limiter(), vec![("audio", dry + 7)]));
    rows
}

fn dj(b: &mut Bench) -> Res<()> {
    for block in [64, 128] {
        let name = format!("two decks, {block} frames at 48 kHz");
        b.row("dj", name, Mode::Cpu, sound(block), move || {
            // A second past the loop, for the faster deck.
            let samples = [("a", 220.0), ("b", 330.0)]
                .map(|(key, hz)| (key.to_string(), tone(DECK_SECONDS + 1, hz)))
                .into_iter()
                .collect();
            let player = Player {
                block,
                samples,
                looped: DECK_SECONDS as i64 * i64::from(RATE),
                events: |_| Vec::new(),
            };
            play(player, true, decks)
        });
    }
    Ok(())
}

fn mix(b: &mut Bench) -> Res<()> {
    for count in [32, 64] {
        for block in [64, 128, 512] {
            let name = format!("{count} tracks, {block} frames at 48 kHz");
            b.row("mix", name, Mode::Cpu, sound(block), move || {
                let player = Player {
                    block,
                    samples: [("t".to_string(), tone(1, 220.0))].into_iter().collect(),
                    looped: i64::from(RATE),
                    events: |_| Vec::new(),
                };
                play(player, true, move |turn| tracks(count, turn))
            });
        }
    }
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
fn scene(
    w: u32,
    h: u32,
    things: Vec<Json>,
    merged: &[u64],
    [shadows, reflections]: [Json; 2],
) -> Res<Graph> {
    let mut rows = vec![
        still_transform([0.0; 3], [0.0; 3], 1.0, [0.0; 3]),
        json!([{"Camera": {"projection": {"Perspective": {"field_of_view":
            {"VerticalDegrees": {"degrees": 40.0}}, "near": 0.1, "far": "Infinite"}},
            "depth_of_field": "Off", "frame": {"x": 0, "y": 0, "width": w, "height": h}}},
            [["transform", FIRST]]]),
    ];
    rows.extend(things);
    let aim = FIRST + rows.len() as u64;
    let light = |kind: Json, inputs: Json| json!([{"SceneLight": {"light": {"colour": [1.0, 0.95, 0.9], "kind": kind}}}, inputs]);
    rows.push(still_transform([0.0; 3], [-45.0, 30.0, 0.0], 1.0, [0.0; 3]));
    rows.push(light(
        json!({"Directional": {"illuminance_lux": 500.0}}),
        json!([["transform", aim]]),
    ));
    rows.push(light(
        json!({"Ambient": {"luminance_nits": 25.0}}),
        json!([]),
    ));
    let all: Vec<Json> = merged
        .iter()
        .copied()
        .chain([aim + 1, aim + 2])
        .map(|uid| json!(["scenes", uid]))
        .collect();
    rows.push(json!([{"SceneMerge": {}}, all]));
    rows.push(json!([{"SceneRender": {"antialiasing": "RotatedGrid4", "shadows": shadows, "reflections": reflections,
        "exposure_stops": 0.0, "colour": {"headroom_nits": 1000.0, "referred": "Display",
        "unbounded": false}}}, [["scene", aim + 3], ["camera", FIRST + 1]]]));
    nodes(Json::Array(rows))
}

/// A sphere of about 100,000 triangles over a floor.
fn sphere_scene(w: u32, h: u32, seen: [Json; 2]) -> Res<Graph> {
    let sphere = json!({"Sphere": {"radius": 1.0, "segments": 320, "rings": 160}});
    let floor = json!({"Plane": {"width": 8.0, "height": 8.0}});
    let things = vec![
        still_transform([0.0, 0.0, -4.0], [0.0; 3], 1.0, [0.0; 3]),
        mesh(sphere, FIRST + 2),
        still_transform([0.0, -1.3, -4.0], [-90.0, 0.0, 0.0], 1.0, [0.0; 3]),
        mesh(floor, FIRST + 4),
    ];
    scene(w, h, things, &[FIRST + 3, FIRST + 5], seen)
}

/// The one thing a simulation row draws, at three units from the camera.
fn simulated(w: u32, h: u32, kind: Json) -> Res<Graph> {
    let things = vec![
        still_transform([0.0, 0.0, -3.0], [0.0; 3], 1.0, [0.0; 3]),
        json!([kind, [["transform", FIRST + 2]]]),
    ];
    scene(w, h, things, &[FIRST + 3], ["None", "None"].map(Json::from))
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
        grade(json!([{"GaussianBlur": {"sigma": 3.0}}]))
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
        grade(
            json!([{"Bloom": {"amount": 0.4, "radius": 0.02, "source": "All",
            "colour": {"r": 1.0, "g": 1.0, "b": 1.0}, "space": "Srgb"}}]),
        )
    }),
    ("halation", STILL, |_, _| {
        grade(
            json!([{"Halation": {"amount": 0.4, "threshold": 0.6, "softness": 0.2,
            "radius": 0.01, "colour": {"r": 1.0, "g": 0.3, "b": 0.1}, "space": "Srgb"}}]),
        )
    }),
    ("grain", STILL, |_, _| {
        grade(
            json!([{"Grain": {"amount": 0.3, "size": 0.001, "roughness": 0.5, "seed": 7,
            "response": "Midtones", "chroma": {"amount": 0.3, "size": 2.0}}}]),
        )
    }),
    ("denoise", STILL, |_, _| {
        grade(
            json!([{"Denoise": {"luminance": 0.5, "luminance_detail": 0.5, "colour": 0.5,
            "colour_detail": 0.5, "reach": 0.01}}]),
        )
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
        on_a(
            json!({"FractalNoise": {"seed": 3, "octaves": 6, "scale": 64.0, "gain": 0.5,
            "animation": "Still"}}),
        )
    }),
    ("resize nearest", STILL, |w, h| resample(w, h, "Nearest")),
    ("resize bilinear", STILL, |w, h| resample(w, h, "Bilinear")),
    ("resize catmull-rom", STILL, |w, h| {
        resample(w, h, "CatmullRom")
    }),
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
        nodes(
            json!([[{"Composite": {"blend": {"mode": "Overlay", "space": srgb()}, "opacity": 0.8}},
            [["under", A], ["over", B]]]]),
        )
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
        document(
            w,
            h,
            vec![layer(text_kind(page, [size, 2.0 * size], size), json!({}))],
        )
    }),
    ("linear gradient", STILL, |w, h| {
        nodes(
            json!([[{"LinearGradientFill": {"canvas": [w, h], "stops": stops(),
            "start": [0.0, 0.0], "end": [w, h]}}, []]]),
        )
    }),
    ("radial gradient", STILL, |w, h| {
        nodes(
            json!([[{"RadialGradientFill": {"canvas": [w, h], "stops": stops(),
            "centre": [w / 2, h / 2], "radius": h}}, []]]),
        )
    }),
    ("3D 100k triangles lit", STILL, |w, h| {
        sphere_scene(w, h, ["None", "None"].map(Json::from))
    }),
    ("3D 100k triangles shadows", STILL, |w, h| {
        let maps = json!({"Maps": {"size": 2048, "bias": 0.005, "softness": 1}});
        sphere_scene(w, h, [maps, json!("None")])
    }),
    ("3D 100k triangles reflections", STILL, |w, h| {
        let traced = json!({"Traced": {"samples": 8, "max_roughness": 0.6, "bias": 0.001}});
        sphere_scene(w, h, [json!("None"), traced])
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
            json!({"Jpeg": {"quality": 90, "subsampling": "Yuv420", "optimize": false,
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
            json!({"Avif": {"quality": 80, "lossless": false, "bit_depth": 8, "chroma": "Yuv420",
                "speed": 8, "matrix": "Bt709", "gain_map": null, "threads": threads,
                "tune": "Ssim", "tiling": "Single"}}),
        ),
    ]
}

fn encoded(encode: Json) -> Res<Graph> {
    on_a(
        json!({"EncodeFile": {"encode": encode, "direct": null, "depth": "Eight",
        "dither": "None", "alpha": false, "reset_exif_orientation": false,
        "signal": {"Sdr": {"space": "Srgb", "intent": "RelativeColorimetric",
            "black_point_compensation": false, "gamut": "Clip"}},
        "metadata": {"exif": false, "icc": true, "xmp": false, "iptc": false}}}),
    )
}

/// The file made once, then decoded each frame.
fn decode_frames(mut host: Host, input: &str, encode: Json) -> Res<Ready> {
    let names = ["out".to_string()];
    let report = host.render(&Arc::new(encoded(encode)?), &names, Time::ZERO, None, &[])?;
    let Some((_, Value::Encoded(file))) = report.outputs.into_iter().next() else {
        return Err(PixlError::invalid("encode", "no file was made"));
    };
    host.resources.files.insert("file".into(), file);
    let graph = nodes(
        json!([[{"DecodeFile": {"source": {"Key": "file"}, "input": input,
        "colour": "Embedded", "gain_map": null, "scale": "Full"}}, []]]),
    )?;
    frames(host, graph, STILL)
}

fn catalogue(b: &mut Bench) -> Res<()> {
    for [w, h] in SIZES {
        let res = with_pictures(resources()?, w, h);
        for (name, change, build) in CATALOGUE {
            let build = *build;
            for &mode in b.modes {
                let cache = match change {
                    Change::Inputs | Change::Edits(_) | Change::View(_) => 0,
                    // A simulation keeps its states there.
                    Change::Play { .. } => CACHE,
                };
                let (host, change) = (b.host(mode, cache, res.clone()), change.clone());
                b.row(
                    "catalogue",
                    format!("{name} {w}x{h}"),
                    mode,
                    REALTIME,
                    move || frames(host, build(w, h)?, change),
                );
            }
        }
    }
    let res = with_pictures(resources()?, PHOTO[0], PHOTO[1]);
    let spec = Spec {
        warm: 1,
        ..picture([None, None])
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

const SESSIONS: [(&str, Session); 36] = [
    ("raw_drag", raw_drag),
    ("brush", brush),
    ("comp_4k", comp_4k),
    ("timeline_4k", timeline_4k),
    ("voices", voices),
    ("game_2d", game_2d),
    ("game_3d", game_3d),
    ("vector_live", vector_live),
    ("photo_live", photo_live),
    ("first_answer", first_answer),
    ("dj", dj),
    ("mix", mix),
    ("catalogue", catalogue),
    ("scrub", video::scrub),
    ("play_graded", video::play_graded),
    ("play_one", video::play_one),
    ("play_ahead", video::play_ahead),
    ("decode_play", video::decode_play),
    ("mask_paint", photoshop::mask_paint),
    ("layer_move", photoshop::layer_move),
    ("layer_opacity", photoshop::layer_opacity),
    ("layer_blend", photoshop::layer_blend),
    ("liquify", photoshop::liquify),
    ("heal_brush", photoshop::heal_brush),
    ("clone_brush", photoshop::clone_brush),
    ("smudge", photoshop::smudge),
    ("type_text", photoshop::type_text),
    ("scene_build", threed::scene_build),
    ("comp_3d", threed::comp_3d),
    ("pdf_open", pages::pdf_open),
    ("pdf_view", pages::pdf_view),
    ("svg_open", pages::svg_open),
    ("svg_view", pages::svg_view),
    ("psd_open", pages::psd_open),
    ("text_page", pages::text_page),
    ("boxes", pages::boxes),
];

/// When the GPU's kernels are compiled: all before the first session, on a
/// thread beside it, or each by the first frame that needs it; or, `Kept`, as
/// `Asked` on a session opened with what an earlier one compiled, as a host's
/// next launch is. A row's `cold` column is its first frame. The driver may
/// keep a cache of its own, which hides the difference: turn it off
/// (`__GL_SHADER_DISK_CACHE=0`, `MESA_SHADER_CACHE_DISABLE=true`) to compare
/// `kept` with `asked`.
#[derive(Debug, Clone, Copy)]
enum Kernels {
    Ahead,
    Beside,
    Asked,
    Kept,
}

fn main() -> Res<()> {
    let mut chosen: Vec<Session> = Vec::new();
    let mut device = if cfg!(feature = "gpu") { "both" } else { "cpu" }.to_string();
    let mut json_path = None;
    let mut kernels = Kernels::Ahead;
    let mut args = std::env::args().skip(1);
    let refuse = |field: &str, why: String| PixlError::invalid(field, why);
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| refuse(&arg, "takes a value".into()))
        };
        match arg.as_str() {
            "--device" => device = value()?,
            "--json" => json_path = Some(value()?),
            "--kernels" => {
                let when = value()?;
                kernels = [
                    Kernels::Ahead,
                    Kernels::Beside,
                    Kernels::Asked,
                    Kernels::Kept,
                ]
                .into_iter()
                .find(|k| format!("{k:?}").to_lowercase() == when)
                .ok_or_else(|| refuse("--kernels", "is ahead, beside, asked or kept".into()))?;
            }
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
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(1024) as u32);
    let session = if modes.iter().any(|m| *m != Mode::Cpu) {
        let spec = GpuSpec {
            backend: if cfg!(target_vendor = "apple") {
                GpuBackend::Metal
            } else {
                GpuBackend::Vulkan
            },
            adapter: GpuAdapter::HighPerformance,
        };
        let mut session = GpuSession::open(spec)?;
        println!(
            "# GPU: {}, opened in {:.0} ms",
            session.adapter(),
            session.open_ms()
        );
        let prepare = {
            let session = session.clone();
            move || -> Res<()> {
                let started = Instant::now();
                session.prepare(&Threads::Scoped(threads))?;
                println!("# every kernel compiled in {:.0} ms", elapsed_ms(started));
                Ok(())
            }
        };
        match kernels {
            Kernels::Ahead => prepare()?,
            Kernels::Beside => drop(std::thread::spawn(prepare)),
            Kernels::Asked => {}
            Kernels::Kept => {
                prepare()?;
                let kept = session.compiled().ok_or_else(|| {
                    refuse("--kernels", "kept: this backend keeps its own".into())
                })?;
                // SAFETY: the bytes `compiled` has just returned.
                session = unsafe { GpuSession::open_compiled(spec, &kept)? };
                println!(
                    "# reopened in {:.0} ms with {} KiB of compiled kernels, taken: {}",
                    session.open_ms(),
                    kept.len() / 1024,
                    session.compiled_used()
                );
            }
        }
        Some(session)
    } else {
        None
    };
    println!(
        "# {threads} CPU threads; times in ms, peak and cache in MiB; verdicts per budget in ms"
    );
    println!(
        "{:<12} {:<40} {:<8} {:>5} {:>8} {:>12} {:>12} {:>9} {:>9} {:>9} {:>9} {:>9}  {:<22} {:<22} time critical",
        "session",
        "row",
        "device",
        "n",
        "fps",
        ">16.7|block",
        ">8.3|half",
        "median",
        "p95",
        "p99",
        "p99.9",
        "worst",
        "FPS holds",
        "response holds"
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
            .map_err(|e| PixlError::invalid("--json", e))?;
        write_encoded_file(&path, &bytes)?;
    }
    Ok(())
}
