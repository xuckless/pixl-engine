//! The render call: a graph, the outputs wanted, a time and a region in;
//! the values and a report of every node that ran out. Synchronous, pure in
//! its stated inputs; nothing is kept but what the caller holds (the cache).

use std::collections::HashMap;
use std::sync::Arc;

use super::plan::{Run, Viewing};
use super::{
    AudioValue, Graph, Host, NodeKind, Op, PluginOp, Rect, RenderCache, Uid, Value, ValueType,
};
use crate::cancel::CancelToken;
use crate::design::on_graph::instance_nodes;
use crate::error::PixlError;
use crate::gpu::exec::LATE_MOST;
use crate::image::Image;
use crate::limits::Limits;
use crate::request::CheckReport;
use crate::time::{Rational, Time};

/// Where the nodes run. Stated by the caller; a node with no kernel on the
/// stated device is refused by its field, never moved. Placement governs
/// the nodes that make an image or a plane, and `EncodeFrame`; every other value
/// (scalars, geometry, measurements, audio, encoded files) is made on the CPU, its
/// raster inputs read back (each transfer reported).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placement {
    /// Every node on the CPU: the oracle, bit-exact at any thread count.
    Cpu,
    /// Every raster node on the GPU; one without a kernel is refused.
    Gpu(GpuTarget),
    /// Every raster node on the GPU but those named, which run on the CPU,
    /// with the transfers between them inserted by the executor. A node inside
    /// a `Subgraph` is named `Uid::derive(subgraph, &inner.to_string())`.
    PerNode {
        /// The device the other raster nodes run on.
        gpu: GpuTarget,
        /// The uids of the raster nodes that run on the CPU.
        cpu_nodes: Vec<Uid>,
    },
}

/// The device a GPU placement runs on, and which requested outputs stay
/// there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuTarget {
    /// The caller's GPU session.
    pub session: Arc<crate::gpu::GpuSession>,
    /// Outputs (by name) left on the device as `Pixels::Gpu` images; every
    /// other output is read back. A plane or a frame output is always read back.
    pub device_outputs: Vec<String>,
    /// The fast paths a node may take here, in place of its exact one; empty
    /// for none. An export states none.
    pub fast: Vec<FastPath>,
}

/// A quicker way to nearly the same picture (`CheckLate`: to the same one),
/// taken only where the caller states it: for a view while it moves. A node
/// that took one says so in its report's line, and a cache never hands its
/// picture to a render that did not state it (`CheckLate`'s: until it has been
/// checked, which makes it an exact one).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FastPath {
    /// `SceneRender`: an opaque triangle covers what the graphics card says it
    /// covers, and hides what the card says it hides. The card moves corners onto
    /// a grid of 1/256 pixel, so a sample that close to an edge may go to the
    /// triangle beside it, and two surfaces almost as far may change places; the
    /// light on them is worked out as ever.
    HardwareEdges,
    /// The render returns once its work is submitted, without waiting for the
    /// card to say whether every sample is a number. The samples are the exact
    /// path's, bit for bit. A bad one is refused, by the error the exact path
    /// gives, by the next render on the session that states `CheckLate` and
    /// finds the check arrived, by [`GpuSession::settle`], and by a read back
    /// of the picture. At most two renders' checks are out: a third waits for
    /// the oldest. Only a render whose outputs all stay on the device, and
    /// that reads nothing else back, runs late; any other runs as ever, and
    /// its outputs' lines say why.
    ///
    /// [`GpuSession::settle`]: crate::gpu::GpuSession::settle
    CheckLate,
    /// `SceneRender`: a pixel is shaded once for each triangle its samples see
    /// (of four), at the middle of the samples that see it, in place of once a
    /// sample. Edges and coverage are the exact path's, and see-through
    /// surfaces and the background are shaded a sample as ever. What differs
    /// is what changes within a pixel inside one triangle: a highlight, a
    /// normal map or a texture finer than a pixel, a shadow's edge. With one
    /// sample it changes nothing. Where [`FastPath::HardwareEdges`] is stated
    /// too and the pattern is `RotatedGrid4`, the card finds all four samples
    /// in one multisampled pass (its standard positions are that pattern's).
    ShadeOnce,
    /// `SceneRender`: a texture is read trilinearly from levels halved in
    /// linear light (premultiplied), made on the card with the scene's
    /// materials and kept with them, in place of the exact footprint's
    /// weights. A texture made smaller is softer in its long direction, and
    /// one made larger is read bilinearly whatever its filter. A `Nearest`
    /// one, and what a reflection's ray meets, are read as ever.
    MipTextures,
    /// `DecodeFile`: a JPEG shown under half its size (the render's `scale`)
    /// is decoded at 1/2, 1/4 or 1/8 by its own reduced inverse DCT
    /// (libjpeg-turbo's), the least that is still no smaller than it is shown,
    /// and resized from there. One with a gain map, a lossless one and one
    /// that states its own `DecodeScale` are decoded as ever, and so is a
    /// `Still`, which holds no file.
    ReducedStills,
}

impl FastPath {
    /// This path's bit in a node's key, past any session's number: a fast
    /// path's picture is never an exact one's.
    pub(crate) fn bit(self) -> u64 {
        1 << (63 - self as u32)
    }

    /// Whether a node of this kind has it.
    pub(crate) fn of(self, kind: &super::NodeKind) -> bool {
        match self {
            FastPath::HardwareEdges | FastPath::ShadeOnce | FastPath::MipTextures => {
                matches!(kind, super::NodeKind::SceneRender(_))
            }
            FastPath::ReducedStills => matches!(kind, super::NodeKind::DecodeFile(_)),
            // The render's, and no node's: its samples are the exact ones.
            FastPath::CheckLate => false,
        }
    }
}

/// Where one node runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum NodeDevice {
    /// On the CPU.
    Cpu,
    /// On the session's GPU.
    Gpu,
}

impl Placement {
    /// Where node `uid` of `kind`, which outputs `output`, runs.
    pub(crate) fn of(&self, uid: Uid, kind: &str, output: ValueType) -> NodeDevice {
        // An encoder's frame is the picture's own samples laid out again.
        let raster = matches!(output, ValueType::Image | ValueType::Plane) || kind == "EncodeFrame";
        match self {
            Placement::Cpu => NodeDevice::Cpu,
            Placement::Gpu(_) if raster => NodeDevice::Gpu,
            Placement::PerNode { cpu_nodes, .. } if raster && !cpu_nodes.contains(&uid) => {
                NodeDevice::Gpu
            }
            Placement::Gpu(_) | Placement::PerNode { .. } => NodeDevice::Cpu,
        }
    }

    pub(crate) fn target(&self) -> Option<&GpuTarget> {
        match self {
            Placement::Cpu => None,
            Placement::Gpu(t) | Placement::PerNode { gpu: t, .. } => Some(t),
        }
    }
}

/// Caller-owned objects a graph's nodes refer to by key. Later node
/// families add their own maps (frame sources, model sessions, fonts).
#[derive(Clone)]
pub struct Resources {
    /// Pictures for `Still` nodes, by key. Must state their colour (an ICC
    /// profile or CICP); an untagged picture is refused.
    pub stills: HashMap<String, Arc<Image>>,
    /// Ops for `Plugin` nodes, by id.
    pub plugins: HashMap<String, Arc<dyn PluginOp>>,
    /// Decoded moving pictures for `FrameSourceRead` nodes, by key.
    pub frame_sources: HashMap<String, Arc<dyn FrameProvider>>,
    /// Decoded PCM for `AudioSource` nodes, by key.
    pub audio_sources: HashMap<String, Arc<AudioValue>>,
    /// Encoded files for the pipeline's source nodes (`DecodeFile`,
    /// `RawDecode`, `JpegReconstruct`, …) named by `FileSource::Key`: the
    /// file's bytes, never sniffed (each node states its format).
    pub files: HashMap<String, Arc<Vec<u8>>>,
    /// Loaded models the model nodes use, matched by their `ModelRef`; a
    /// model with no session here is loaded for the render and dropped.
    pub model_sessions: Vec<Arc<crate::ai::session::ModelSession>>,
    /// Fonts the text nodes name, by key: the caller parses each file once
    /// (`crate::text::FontData::parse`). The engine finds no fonts of its
    /// own and picks no fallback.
    pub fonts: HashMap<String, Arc<crate::text::FontData>>,
    /// Frames on a GPU session for `GpuFrameRead` nodes, by key: uploaded
    /// once by the caller (`GpuFrame::upload`), reused by every render that
    /// names them, their colour stated on the node. Read only by a node
    /// placed on the frame's session.
    pub gpu_frames: HashMap<String, Arc<crate::gpu::GpuFrame>>,
    /// Triangle meshes for `SceneMesh` nodes (`MeshSource::Resource`), by
    /// key: what `lower::gltf` imports, checked when used.
    pub meshes: HashMap<String, Arc<super::value::MeshGeometry>>,
    /// A caller's decoded samples for `PixelSource` nodes, by key: an OS
    /// decoder's output, a video frame. They carry no description; the
    /// node states it.
    pub pixels: HashMap<String, Arc<crate::graph::nodes::pixel_source::CallerPixels>>,
}

impl Resources {
    /// Nothing under any key and no model sessions. A caller states what its
    /// graph names and takes the rest from here (`..Resources::empty()`).
    pub fn empty() -> Resources {
        Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files: HashMap::new(),
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        }
    }
}

/// One decoded frame of a moving clip.
#[derive(Debug, Clone)]
pub enum Frame {
    /// RGB or grey pixels. The picture must state its colour (ICC or CICP);
    /// an untagged one is refused, never read as sRGB.
    Picture(Image),
    /// A decoder's own buffer, as `frame` describes it.
    Memory {
        /// What the bytes are: layout, depth, colour.
        frame: crate::frame::MemoryFrame,
        /// The frame's sample bytes.
        bytes: Arc<Vec<u8>>,
    },
}

/// Where a moving clip's frames come from: the host demuxes and decodes
/// (PIXL never sniffs a media container) and answers one decoded [`Frame`]
/// per source time, in any order the render asks, from any thread.
pub trait FrameProvider: Send + Sync {
    /// The frame at `source_time` (VFR: the last frame at or before it).
    fn frame(&self, source_time: Time) -> Result<Frame, PixlError>;
    /// The source's length; a `FrameSourceRead` past it is refused.
    fn duration(&self) -> Time;
    /// Every frame's `(width, height)` in pixels, known before a frame is
    /// decoded so the plan can state the node's extent.
    fn size(&self) -> (u32, u32);
    /// Every frame's description, when all of them share one and it is known
    /// before any is decoded; `None`: not known, so every frame a render could
    /// show is asked for. With it, a frame under an opaque one is not asked
    /// for. As [`Self::size`] is, it is held to: a [`Frame::Picture`], or a
    /// [`Frame::Memory`] of another size, layout or colour, is refused by
    /// `key`. Its `planes` only say where bytes lie, and may differ from frame
    /// to frame.
    fn describes(&self) -> Option<crate::frame::MemoryFrame>;
}

/// What a render makes in time: one instant, or the interval starting at it.
/// Audio nodes make a block of samples and so need the interval; a render
/// of pictures states `Instant`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum RenderSpan {
    /// The picture (and parameters) at `at` only.
    Instant,
    /// The interval `[at, at + duration)`: audio nodes make that block.
    Interval {
        /// Its length in seconds, above 0.
        duration: Time,
    },
}

/// One render: a graph, the outputs wanted, when, where and under what limits.
pub struct RenderRequest {
    /// The nodes and named outputs, shared with the caller: a render copies
    /// none of it.
    pub graph: Arc<Graph>,
    /// Names from `graph.outputs`, made together (one plan, shared work).
    pub outputs: Vec<String>,
    /// The time to render, in seconds.
    pub at: Time,
    /// Whether the render makes an instant or an interval from `at`.
    pub span: RenderSpan,
    /// The rectangle of every raster output to make; `None` makes each
    /// output's whole extent.
    pub roi: Option<Rect>,
    /// 1/1 is exact; a smaller scale is a proxy the ops scale their pixel
    /// parameters for (not promised equal to the full render downsampled).
    pub scale: Rational,
    /// Which nodes run on the CPU and which on a GPU.
    pub placement: Placement,
    /// How the render's pixel work is threaded: a scoped count
    /// (`Threads::Scoped`, 1..=1024 threads) or a caller-owned
    /// `Threads::Pool`. Never changes a sample.
    pub threads: crate::par::Threads,
    /// The render's size cap; `None` states none.
    pub limits: Option<Limits>,
    /// A token that stops the render between steps; `None` for none.
    pub cancel: Option<Arc<CancelToken>>,
    /// Node results kept between renders; `None` keeps none.
    pub cache: Option<Arc<RenderCache>>,
    /// What the nodes name by key.
    pub resources: Resources,
}

/// One node instance that was made (or found in the cache).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct NodeReport {
    /// The node.
    pub uid: Uid,
    /// Its kind's name.
    pub kind: &'static str,
    /// The time it was made for, in seconds.
    pub at: Time,
    /// How long it took, in microseconds.
    pub micros: u64,
    /// The canvas pixels made; `None` for a value that is no raster.
    pub rect: Option<Rect>,
    /// Whether the value came from the cache.
    pub cache_hit: bool,
    /// `false`: the node measures what it sees (`Op::exact`).
    pub exact: bool,
    /// A line the node left about what it did.
    pub detail: Option<String>,
    /// Where it ran.
    pub device: NodeDevice,
    /// The bar its value is held to against the CPU: `Exact` on the CPU
    /// (it is the oracle), its kernels' loosest class on the GPU.
    pub parity: crate::gpu::spec::ParityClass,
}

/// What a render of a `roi` says of its own exactness.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RegionReport {
    /// The nodes the outputs stand on that measure what they see
    /// (`Op::exact`), in evaluation order, each once: one served from the
    /// cache, or lying under one that was, included; one under a pinned value,
    /// or hidden under an opaque picture, not. Empty: the region is the full
    /// render, cut. A node of an inlined group is named by the id it was
    /// given there, as in `RenderReport::nodes`.
    pub inexact: Vec<Uid>,
}

/// What a render made and how.
#[derive(Debug)]
pub struct RenderReport {
    /// In the order asked.
    pub outputs: Vec<(String, Value)>,
    /// In evaluation order, drivers' sub-renders included.
    pub nodes: Vec<NodeReport>,
    /// Every sanity check run, with its result.
    pub checks: Vec<CheckReport>,
    /// Every move of a value between the CPU and the device, in order.
    pub transfers: Vec<crate::gpu::exec::Transfer>,
    /// Given exactly when the request stated a `roi`.
    pub region: Option<RegionReport>,
}

/// `graph` with every `Subgraph` a device render reaches made its inner nodes
/// (`detach_instance`'s ids and order), so a group or a nested comp is part of
/// the one pass. One in `cpu_nodes`, pinned in `cache`, or with curves of its
/// own, stays a node. One not valid is refused as the CPU render refuses it.
fn inline(
    shared: &mut Arc<Graph>,
    cpu_nodes: &[Uid],
    cache: Option<&RenderCache>,
) -> Result<(), PixlError> {
    // Each group's nodes go after the last, so one walk meets those nested.
    let mut i = 0;
    while let Some(n) = shared.nodes.get(i) {
        let uid = n.uid;
        let NodeKind::Subgraph(sub) = &*n.kind else {
            i += 1;
            continue;
        };
        if !n.curves.is_empty()
            || cpu_nodes.contains(&uid)
            || cache.is_some_and(|c| c.pinned(uid).is_some())
        {
            i += 1;
            continue;
        }
        let field = format!("nodes[{uid}]");
        sub.validate().map_err(|e| super::under(e, &field))?;
        let (inner, result) = instance_nodes(n).map_err(|e| super::under(e, &field))?;
        let graph = Arc::make_mut(shared);
        graph.nodes.remove(i);
        graph.nodes.extend(inner);
        // What read the group reads what it made. A group wired to itself is
        // left naming a node that is gone, which the check refuses.
        let to_result = |u: Uid| if u == uid { result } else { u };
        for n in &mut graph.nodes {
            for input in &mut n.inputs {
                input.from = to_result(input.from);
            }
            for c in &mut n.curves {
                if c.curve.refs().contains(&uid) {
                    c.curve = c.curve.remapped(&to_result);
                }
            }
        }
        for o in &mut graph.outputs {
            o.from = to_result(o.from);
        }
    }
    Ok(())
}

/// Plan and run `request` (see `docs/engine/graph.md` for the order).
pub fn render(request: RenderRequest) -> Result<RenderReport, PixlError> {
    run_as(request, Viewing::Cache)
}

/// [`render`] for a `GpuView`: `request.roi` is its window, and the report's
/// outputs are the parts of it that `host.drawn` names (those that meet the
/// picture), or the whole.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn render_view(
    request: RenderRequest,
    host: &mut Host,
) -> Result<RenderReport, PixlError> {
    run_as(request, Viewing::Host(host))
}

fn run_as(request: RenderRequest, viewing: Viewing<'_>) -> Result<RenderReport, PixlError> {
    let mut request = request;
    // A device render's groups become their nodes (`inline`), those named
    // here apart.
    let apart: Option<&[Uid]> = match &request.placement {
        Placement::Cpu => None,
        Placement::Gpu(_) => Some(&[]),
        Placement::PerNode { cpu_nodes, .. } => Some(cpu_nodes),
    };
    if let Some(apart) = apart {
        inline(&mut request.graph, apart, request.cache.as_deref())?;
    }
    request.threads.validate("threads")?;
    if let Some(l) = &request.limits {
        l.validate("limits")?;
    }
    request.at.validate("at")?;
    if let RenderSpan::Interval { duration } = request.span {
        duration.validate("span.duration")?;
        if duration.to_rational().num <= 0 {
            return Err(PixlError::invalid("span.duration", "must be above 0"));
        }
    }
    request.scale.validate("scale")?;
    if request.scale.num <= 0 {
        return Err(PixlError::invalid("scale", "must be above 0"));
    }
    if let Placement::PerNode { cpu_nodes, .. } = &request.placement {
        for (i, uid) in cpu_nodes.iter().enumerate() {
            if !request.graph.nodes.iter().any(|n| n.uid == *uid) {
                return Err(PixlError::invalid(
                    &format!("placement.cpu_nodes[{i}]"),
                    format!("the graph has no node {uid}"),
                ));
            }
        }
    }
    let mut targets = Vec::with_capacity(request.outputs.len());
    for (i, name) in request.outputs.iter().enumerate() {
        let out = request
            .graph
            .outputs
            .iter()
            .find(|o| &o.name == name)
            .ok_or_else(|| {
                PixlError::invalid(
                    &format!("outputs[{i}]"),
                    format!("the graph has no output named {name:?}"),
                )
            })?;
        targets.push((out.from, request.at));
    }
    let cache = request.cache.as_deref();
    // A bad sample an earlier late render held is this one's refusal, and
    // there is room for this one's check.
    if let Some(t) = request.placement.target()
        && t.fast.contains(&FastPath::CheckLate)
    {
        t.session.hear(LATE_MOST - 1)?;
    }
    // What late renders have since been found good is the cache's.
    if let Some(c) = cache {
        c.arrive();
    }
    let mut run = Run::new(&request, cache.and_then(|c| c.trail()))?;
    run.viewing = viewing;
    let kept: Vec<bool> = request
        .outputs
        .iter()
        .map(|o| {
            request
                .placement
                .target()
                .is_some_and(|t| t.device_outputs.contains(o))
        })
        .collect();
    let done = run.render_kept(&targets, request.roi, &kept)?;
    if let Some(c) = cache {
        c.leave(run.trail(&targets));
    }
    let (nodes, checks, transfers, region) = run.finish();
    Ok(RenderReport {
        // One each; a view's parts are each of its one output.
        outputs: request.outputs.iter().cycle().cloned().zip(done).collect(),
        nodes,
        checks,
        transfers,
        region,
    })
}

#[cfg(test)]
mod tests {
    use super::super::edit::apply_edits;
    use super::super::{ColourState, Input, Node, Output, Referred};
    use super::*;
    use crate::design::on_graph::detach_instance;
    use crate::graph::nodes::comp::luma_to_plane::LumaToPlane;
    use crate::graph::nodes::solid::Solid;
    use crate::graph::nodes::subgraph::Subgraph;
    use crate::graph::nodes::subgraph_input::SubgraphInput;
    use crate::par::{Pool, Threads};

    /// A device render inlines subgraphs: it must refuse what the CPU
    /// refuses and leave a pinned one in place.
    #[test]
    fn inlining_validates_and_keeps_a_pinned_subgraph() {
        let hole = |uid| Node {
            uid: Uid(uid),
            name: String::new(),
            kind: NodeKind::SubgraphInput(SubgraphInput {
                name: "a".into(),
                value_type: ValueType::Scalar,
            })
            .into(),
            curves: Vec::new(),
            inputs: Vec::new(),
        };
        let outer = |nodes| Graph {
            nodes: vec![Node {
                uid: Uid(9),
                name: String::new(),
                kind: NodeKind::Subgraph(Subgraph {
                    graph: Box::new(Graph {
                        nodes,
                        outputs: vec![Output {
                            name: "out".into(),
                            from: Uid(1),
                        }],
                    }),
                    output: "out".into(),
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "a".into(),
                    from: Uid(8),
                }],
            }],
            outputs: Vec::new(),
        };
        let mut twice = Arc::new(outer(vec![hole(1), hole(2)]));
        let e = inline(&mut twice, &[], None).expect_err("two inputs named a");
        assert!(
            matches!(&e, PixlError::InvalidRequest { field, .. } if field == &format!("nodes[{}].graph", Uid(9))),
            "{e:?}"
        );
        let cache = RenderCache::new(0);
        cache.pin(Uid(9), Value::Scalar(1.0));
        let once = Arc::new(outer(vec![hole(1)]));
        let mut kept = once.clone();
        assert!(inline(&mut kept, &[], Some(&cache)).is_ok());
        assert_eq!(kept, once);
    }

    /// Inlined in place, nested and one group reading another, a graph is the
    /// one that detaching them one at a time gives, node order and all.
    #[test]
    fn inlining_is_detaching_each_in_turn() {
        let node = |uid, kind: NodeKind, from: &[u128]| Node {
            uid: Uid(uid),
            name: uid.to_string(),
            kind: kind.into(),
            curves: Vec::new(),
            inputs: from
                .iter()
                .map(|&f| Input {
                    port: "a".into(),
                    from: Uid(f),
                })
                .collect(),
        };
        let graph = |nodes, from| Graph {
            nodes,
            outputs: vec![Output {
                name: "out".into(),
                from: Uid(from),
            }],
        };
        let hole = || {
            NodeKind::SubgraphInput(SubgraphInput {
                name: "a".into(),
                value_type: ValueType::Scalar,
            })
        };
        let group = |inner| {
            NodeKind::Subgraph(Subgraph {
                graph: Box::new(inner),
                output: "out".into(),
            })
        };
        // A wire in, a wire out; then that inside another.
        let wire = graph(vec![node(1, hole(), &[])], 1);
        let nest = graph(vec![node(1, hole(), &[]), node(2, group(wire), &[1])], 2);
        let solid = NodeKind::Solid(Solid {
            rect: Rect::new(0, 0, 2, 2),
            rgb: [0.5; 3],
            alpha: 1.0,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        });
        let outer = graph(
            vec![
                node(8, solid, &[]),
                node(9, group(nest.clone()), &[8]),
                node(10, group(nest), &[9]),
            ],
            10,
        );
        let mut want = outer.clone();
        while let Some(uid) = want
            .nodes
            .iter()
            .find(|n| matches!(*n.kind, NodeKind::Subgraph(_)))
            .map(|n| n.uid)
        {
            let edits = detach_instance(&want, uid).expect("detached");
            want = apply_edits(&want, &edits).expect("applied").0;
        }
        let mut got = Arc::new(outer);
        inline(&mut got, &[], None).expect("inlined");
        assert_eq!(*got, want);
    }

    #[test]
    fn scoped_and_pooled_renders_are_byte_equal() {
        // Solid -> LumaToPlane: the second node cuts its plane into
        // `crate::par` runs on the render's `Threads`, so three executors
        // must make the same samples, bit for bit.
        fn graph() -> Graph {
            Graph {
                nodes: vec![
                    Node {
                        uid: Uid(1),
                        name: "solid".into(),
                        kind: NodeKind::Solid(Solid {
                            rect: Rect::new(0, 0, 200, 200),
                            rgb: [0.2, 0.4, 0.6],
                            alpha: 1.0,
                            colour: ColourState {
                                headroom_nits: None,
                                referred: Referred::Display,
                                unbounded: false,
                            },
                        })
                        .into(),
                        curves: Vec::new(),
                        inputs: Vec::new(),
                    },
                    Node {
                        uid: Uid(2),
                        name: "luma".into(),
                        kind: NodeKind::LumaToPlane(LumaToPlane {}).into(),
                        curves: Vec::new(),
                        inputs: vec![Input {
                            port: "image".into(),
                            from: Uid(1),
                        }],
                    },
                ],
                outputs: vec![Output {
                    name: "plane".into(),
                    from: Uid(2),
                }],
            }
        }

        fn plane_bits(threads: Threads) -> Vec<u32> {
            let report = render(RenderRequest {
                graph: graph().into(),
                outputs: vec!["plane".into()],
                at: Time::ZERO,
                span: RenderSpan::Instant,
                roi: None,
                scale: Rational { num: 1, den: 1 },
                placement: Placement::Cpu,
                threads,
                limits: None,
                cancel: None,
                cache: None,
                resources: Resources::empty(),
            })
            .unwrap();
            match &report.outputs[0].1 {
                Value::Plane(p) => p.data.iter().map(|v| v.to_bits()).collect(),
                _ => panic!("expected a plane"),
            }
        }

        let one = plane_bits(Threads::Scoped(1));
        assert_eq!(one.len(), 200 * 200);
        assert_eq!(plane_bits(Threads::Scoped(8)), one);
        let pool = Pool::new(8).unwrap();
        assert_eq!(plane_bits(Threads::Pool(Arc::clone(&pool))), one);
        // The same pool renders again, unchanged.
        assert_eq!(plane_bits(Threads::Pool(pool)), one);
    }
}
