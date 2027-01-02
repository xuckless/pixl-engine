//! Planning and the CPU executor. In order: the graph is checked once
//! (uids, edges, ports, types, curves, cycles); then per render, instances
//! `(uid, time)` are expanded backwards from the targets (each resolved at
//! its time, parameter inputs evaluated on the way, identities turned into
//! wires), ordered, given extents forward and rectangles backward, checked
//! against the limits, and evaluated forward, but only what a wanted output
//! still needs past the cache, with each value dropped after its last
//! consumer.

use std::borrow::Cow;
use std::cell::LazyCell;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Index;
use std::sync::Arc;
use std::time::Instant;

mod changed;
mod folded;
mod measured;
mod moved;

pub use moved::Redrawn;
#[cfg_attr(not(feature = "gpu"), allow(unused_imports))]
pub(crate) use moved::{Held, Host, Viewing, around};

pub use changed::changed_rect;

use super::cache::{Filing, Keys, Said, Verdict};
use super::curve::{self, Curve};
use super::kind::KindMark;
use super::kind::Written;
use super::nodes::composite;
use super::nodes::document::path_ink;
use super::nodes::pipeline::{reframed, samples_on};
use super::nodes::place;
use super::nodes::still::Coded;
use super::nodes::transform3::inv3;
use super::render::{FastPath, NodeDevice, NodeReport, RegionReport, RenderRequest};
use super::{
    Arity, Brings, EvalCx, Few, Geometry, Graph, ImageValue, Ink, Inputs, NodeKey, NodeKind, Op,
    Pictures, Pixels, PlanCx, PlanIn, PlaneRole, PlaneValue, Reach, Rect, Stated, Uid, Value,
    ValueType, under,
};
use crate::cancel::Cancel;
use crate::color::grade::Blend;
use crate::color::mask::MaskMode;
use crate::error::PixlError;
use crate::expr;
use crate::gpu::exec::{Exec, Late, Resident, Slot, Transfer, validation_on};
use crate::gpu::kernels::{
    Buf, Drawn, Filed, GpuCx, GpuKernel, GpuWork, InkJob, Inked, LEAF_KNOTS, Layout, PathInk,
    SceneGround, Stamp, Step, cut, cut_layout, draws_path, grades, held_words, laid, refusal,
    resized, solid_layout,
};
use crate::gpu::spec::{PATHS, ParityClass};
use crate::held::Measured;
use crate::limits::{Cap, Limits};
use crate::par;
use crate::request::{CheckReport, Resampler};
use crate::resize::{ResizeWindow, resize_f32_with_alpha};
use crate::sanity::Checks;
use crate::time::{Rational, Time};
use crate::vector_tiles::Grid;

type At = (Uid, Time);

/// A node by its place in the graph, at a time: what the walks that build
/// instances know it by, so none looks a uid up.
type Spot = (usize, Time);

/// The most paints a group drawn by its reader holds, and the most clips one
/// mask drawn so multiplies: each pixel walks them all, so past either the
/// picture or plane is made.
const RUN_LAYERS: usize = 8;

/// A finished value (where it is: the CPU, the device, or both), its key,
/// whether it varies with time and with the render's scale, and what the cache
/// keeps beside it.
#[derive(Clone)]
struct Done {
    slot: Slot,
    key: NodeKey,
    varies: bool,
    scales: bool,
    said: Said,
    /// Whether it follows from the graph alone: a parameter made by
    /// [`Run::parameter`] of an instance that lasts, naming nothing outside its
    /// payload, in a render with no pin.
    lasts: bool,
}

impl Done {
    /// The value on the CPU, when it is there (a parameter always is).
    fn host(&self) -> Option<&Value> {
        match &self.slot {
            Slot::Host(v) | Slot::Both(v, _) => Some(v),
            Slot::Device(_) => None,
        }
    }

    fn ty(&self) -> ValueType {
        match &self.slot {
            Slot::Host(v) | Slot::Both(v, _) => v.ty(),
            Slot::Device(r) => match r.shape.layout {
                Layout::Image { .. } => ValueType::Image,
                Layout::Plane { .. } => ValueType::Plane,
                Layout::Bytes { .. } => ValueType::Encoded,
            },
        }
    }
}

/// An instance's op: the graph's own payload, or one built for the render.
#[derive(Clone)]
enum OpOf<'g> {
    Stated(&'g (dyn Op + 'static)),
    Built(Arc<dyn Op>),
}

impl std::ops::Deref for OpOf<'_> {
    type Target = dyn Op;

    fn deref(&self) -> &(dyn Op + 'static) {
        match self {
            OpOf::Stated(op) => *op,
            OpOf::Built(op) => &**op,
        }
    }
}

/// Which payload an instance was built from: the graph's, or the one its
/// curves resolved at its time.
#[derive(Clone)]
enum KindOf {
    Stated,
    Resolved(Box<NodeKind>),
}

/// One edge of an instance: the op's port, the producing instance (after
/// wires; its place in `Run::insts`), and its value when it is a parameter
/// (evaluated at plan; most edges have none, so it lies apart).
#[derive(Clone)]
struct Src {
    port: usize,
    from: usize,
    param: Option<Box<Done>>,
}

/// A node resolved at one time.
#[derive(Clone)]
struct Inst<'g> {
    op: OpOf<'g>,
    facts: Arc<Facts>,
}

impl std::ops::Deref for Inst<'_> {
    type Target = Facts;

    fn deref(&self) -> &Facts {
        &self.facts
    }
}

/// What an instance is beside its op.
#[derive(Clone)]
struct Facts {
    at: At,
    node: usize,
    /// The digest of its payload, its curves' samples included.
    payload: [u8; 32],
    kind: &'static str,
    srcs: Few<Src>,
    kind_of: KindOf,
    /// Set when the node is a wire at this time: the instance it passes on,
    /// by its place in `Run::insts`.
    alias: Option<usize>,
    /// Its own parameters or op vary with time.
    varies: bool,
    /// Whether it follows from its stated payload and from what its edges read
    /// at its own time, parameters that last among them, and from nothing else:
    /// a later render may take it.
    lasts: bool,
}

/// A node as it is made: its instance, the places it reads and what planning
/// knows of them; a composite that hides its `under` is without that edge.
struct Seen<'a, 'g> {
    i: Inst<'g>,
    of: Cow<'a, [Option<usize>]>,
    known: Cow<'a, [PlanIn<'a>]>,
}

/// What a render's plan came to, for the next one's: a caller that changes a shape
/// of a thousand renders the other nodes' facts and keys as they were. A cache
/// holds the last render's, beside its budget: some hundred bytes a node, and no
/// payload. Nothing in it is a guess: a node is taken from it only where it
/// is the same object, reads what it read, and is asked at the same time.
pub(crate) struct Trail {
    targets: Vec<At>,
    scale: Rational,
    span: super::RenderSpan,
    /// By node: who it is, what it does, what its edges read.
    uids: Vec<Uid>,
    kinds: Vec<KindMark>,
    index: Arc<HashMap<Uid, usize>>,
    inputs: Arc<Rows<(usize, usize)>>,
    deps: Arc<Rows<usize>>,
    /// By instance, each after what it reads.
    stops: Vec<Stop>,
    shape: Option<Arc<Shape>>,
}

/// The last render's plan in its order, node by node: what [`Extents`] and
/// [`Planned`] came to, and what they came from beside the [`Facts`].
///
/// **It is void**, and the whole plan made anew, unless [`Run::retrace`] took
/// the last render up (same targets and time, scale, span, nodes, edges and
/// wires) and [`Shape::holds`]. While it stands, a node's fact is copied where
/// the node is the same and every fact it is worked out from is equal to the
/// kept one, and worked out again otherwise.
#[derive(Debug, PartialEq)]
struct Shape {
    roi: Option<Rect>,
    limits: Option<Limits>,
    ids: Arc<Vec<usize>>,
    places: Arc<Rows<Option<usize>>>,
    /// The targets' places.
    wanted: Vec<usize>,
    outside: Arc<Rows<u8>>,
    /// Of each node, the key of its pin.
    pins: Vec<Option<NodeKey>>,
    ext: Vec<Option<Rect>>,
    brought: Vec<Option<Rect>>,
    marked: Vec<Option<Rect>>,
    cuts: Vec<bool>,
    rect: Vec<Option<Rect>>,
    /// What each node asked of what it reads, the last node's row first.
    needs: Rows<Rect>,
    /// How far a grade whose measurements were kept reads past a pixel.
    held: Vec<Option<usize>>,
}

impl Shape {
    /// Whether it is the plan of `req` over `insts`, a retraced run's: the
    /// same region and limits, and each edge a parameter or a node as it was.
    fn holds(&self, req: &RenderRequest, insts: &[Inst]) -> bool {
        (self.roi, self.limits) == (req.roi, req.limits)
            && self.ids.iter().enumerate().all(|(n, &id)| {
                let read = insts[id].srcs.iter().map(|s| s.param.is_none());
                read.eq(self.places[n].iter().map(Option::is_some))
            })
    }
}

/// An instance of the last render.
enum Stop {
    /// One that lasts, and its keys where it had any.
    Stood(Arc<Facts>, Option<Keyed>),
    /// One to be built again, which then has to read these (each edge's port
    /// and the instance it reads) and pass on the same.
    Passed {
        node: usize,
        at: Time,
        alias: Option<usize>,
        reads: Few<(usize, usize)>,
    },
}

/// A node's keys, and what they say of it beside its facts and its inputs' keys.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Keyed {
    varies: bool,
    scales: bool,
    device_id: u64,
    still: NodeKey,
    rect: Option<Rect>,
    inked: Option<usize>,
    key: NodeKey,
    /// Made naming nothing outside its payload.
    bare: bool,
}

/// An instance resolved as far as its edges, until what they read is built.
struct Draft<'g> {
    node: usize,
    op: OpOf<'g>,
    payload: [u8; 32],
    kind_of: KindOf,
    /// Each edge's port and what it reads.
    edges: Few<(usize, Spot)>,
    /// Each edge reads at the instance's own time.
    now: bool,
}

/// What `Run::draft` came to.
enum Drafted<'g> {
    /// Its curves' drivers, to be built first.
    Needs(Vec<Spot>),
    Made(Draft<'g>),
}

#[derive(Debug, PartialEq)]
/// One list a node, end to end in one buffer: `rows[n]` is node `n`'s.
pub(super) struct Rows<T> {
    pub(super) flat: Vec<T>,
    ends: Vec<usize>,
}

impl<T> Rows<T> {
    pub(super) fn with_rows(n: usize) -> Rows<T> {
        Rows {
            flat: Vec::with_capacity(n),
            ends: Vec::with_capacity(n),
        }
    }

    /// Close the row of what was pushed on `flat` since the last one.
    pub(super) fn end(&mut self) {
        self.ends.push(self.flat.len());
    }
}

impl Extents<'_> {
    /// [`known`] of each node, every extent known.
    fn known(&self) -> Rows<PlanIn<'_>> {
        let mut rows = Rows::with_rows(self.order.len());
        for (n, i) in self.order.iter().enumerate() {
            rows.flat.extend(known(i, &self.places[n], &self.ext));
            rows.end();
        }
        rows
    }
}

impl<T> Index<usize> for Rows<T> {
    type Output = [T];

    fn index(&self, n: usize) -> &[T] {
        let from = n.checked_sub(1).map_or(0, |p| self.ends[p]);
        &self.flat[from..self.ends[n]]
    }
}

/// Where each node's instance at a time is in `Run::insts`.
struct Ids {
    /// Of each node, the first built: in most graphs the only one.
    first: Vec<Option<(Time, usize)>>,
    /// Those of a node read at further times.
    more: HashMap<Spot, usize>,
}

impl Ids {
    /// None of `nodes` nodes built.
    fn none(nodes: usize) -> Ids {
        Ids {
            first: vec![None; nodes],
            more: HashMap::new(),
        }
    }

    fn get(&self, at: Spot) -> Option<usize> {
        match self.first[at.0] {
            Some((t, id)) if t == at.1 => Some(id),
            Some(_) => self.more.get(&at).copied(),
            None => None,
        }
    }

    fn insert(&mut self, at: Spot, id: usize) {
        match &mut self.first[at.0] {
            Some(_) => {
                self.more.insert(at, id);
            }
            empty => *empty = Some((at.1, id)),
        }
    }
}

/// What the walks over the instances know of one (see `Run::extents`).
#[derive(Clone, Copy)]
enum Mark {
    Unseen,
    /// On a walk's path.
    Open,
    /// Walked once: how many values wait while it is made.
    Waits(usize),
    /// Walked twice: its place in the order.
    Placed(usize),
}

/// The graph, checked once per render.
struct Checked<'g> {
    graph: &'g Graph,
    index: Arc<HashMap<Uid, usize>>,
    /// Each node's op from its stated payload (its ports and output type).
    base: Vec<OpOf<'g>>,
    /// Each node's stated payload as written (kept on the node itself).
    written: Vec<Arc<Written>>,
    /// Each input's port index, and its producer's place in the graph.
    inputs: Arc<Rows<(usize, usize)>>,
    /// The places of what each node reads, its curves' drivers included.
    deps: Arc<Rows<usize>>,
    /// Whether every node and edge is where the last render had it.
    stands: bool,
    /// Each expression curve as the check parsed it, by node and curve.
    parsed: HashMap<(usize, usize), expr::Parsed>,
}

/// The instances a set of targets reaches and their extents (see
/// `Run::extents`).
struct Extents<'g> {
    /// The targets' places in `order`.
    wanted: Vec<usize>,
    order: Vec<Inst<'g>>,
    /// Of each node in `order`, its place in `Run::insts`.
    ids: Arc<Vec<usize>>,
    /// Of each node in `order`, the place of what each of its edges reads
    /// (`None`: a parameter, a value already).
    places: Arc<Rows<Option<usize>>>,
    /// The last render's plan, where it stands.
    kept: Option<Arc<Shape>>,
    /// Of each node, whether it is as `kept` has it: the same facts, naming
    /// the same outside itself, pinned as it was. All `false` with none kept.
    same: Vec<bool>,
    /// What its payload names outside itself (`RenderCache::outside`).
    outside: Arc<Rows<u8>>,
    pins: Vec<Option<(Value, NodeKey)>>,
    ext: Vec<Option<Rect>>,
    /// The source's own extent, for a node whose picture the plan resamples
    /// to `ext` (an `Op::brings` source at a proxy scale).
    brought: Vec<Option<Rect>>,
}

/// The rectangles planning decided for the instances of [`Extents`] (see
/// `Run::plan`).
struct Planned {
    rect: Vec<Option<Rect>>,
    /// Of a node made whole, what was asked of it when that is less: what each
    /// reader and a wanted output is given.
    part: Vec<Option<Rect>>,
    /// A node made whole whatever part is asked, by the key it is kept under.
    whole: Vec<Option<NodeKey>>,
    /// As [`Shape`] keeps them.
    marked: Vec<Option<Rect>>,
    cuts: Vec<bool>,
    needs: Rows<Rect>,
    held: Vec<Option<usize>>,
}

/// What an instance's keys are made of, wherever it is asked for.
struct Stands<'a> {
    varies: bool,
    /// Whether the render's scale is part of what it is. Not of an outline, a
    /// glyph run or a parameter made of such values alone: those are in canvas
    /// pixels or none, so a zoom finds them as they were.
    scales: bool,
    /// The device that makes it: 0 the CPU, else the session's number.
    device_id: u64,
    /// What its payload names outside itself (`RenderCache::outside`).
    outside: &'a [u8],
    pinned: Option<&'a (Value, NodeKey)>,
}

/// What planning alone says about one target: its extent and the rectangle
/// every node of the graph must make (the union over its times).
pub(crate) struct PlanReport {
    pub(crate) extent: Option<Rect>,
    pub(crate) rects: HashMap<Uid, Rect>,
}

/// Plan `req`'s graph for `target` under `roi` without evaluating it
/// (a `Subgraph`'s extent and reach come from this).
pub(crate) fn plan_only(
    req: &RenderRequest,
    target: At,
    roi: Option<Rect>,
) -> Result<PlanReport, PixlError> {
    let mut run = Run::new(req, None)?;
    let e = run.extents(&[target])?;
    let rect = run.plan(&e, &e.known(), roi, |_, _| None, &[])?.rect;
    let mut rects: HashMap<Uid, Rect> = HashMap::new();
    for (i, r) in e.order.iter().zip(&rect) {
        if let Some(r) = r {
            let all = rects.entry(i.at.0).or_insert(*r);
            *all = all.union(*r);
        }
    }
    Ok(PlanReport {
        extent: e.ext[e.wanted[0]],
        rects,
    })
}

/// `target`'s extent alone: no node is asked its reach, so a `Subgraph`
/// asking for its own extent costs one plan a level of nesting.
pub(crate) fn plan_extent(req: &RenderRequest, target: At) -> Result<Option<Rect>, PixlError> {
    Run::new(req, None)?.extent(target)
}

pub(crate) struct Run<'r> {
    req: &'r RenderRequest,
    g: Checked<'r>,
    cancel: Cancel<'r>,
    checks: Checks,
    /// Every instance built, each after what it reads.
    insts: Vec<Inst<'r>>,
    ids: Ids,
    /// What the last render found, where this one is of its time and scale.
    before: Option<Arc<Trail>>,
    /// What was made on the way to finding that none of it holds.
    dropped: Vec<NodeReport>,
    /// Of each instance, whether it was taken from there.
    stood: Vec<bool>,
    /// Whether parameters may be taken from there: no node is pinned.
    standing: bool,
    /// Of each instance, its keys, once a render has them.
    keyed: Vec<Option<Keyed>>,
    /// The plan of the last set of targets made, for the trail.
    shape: Option<Arc<Shape>>,
    /// The walks' scratch, by instance; all `Unseen` between them.
    marks: Vec<Mark>,
    /// Of each instance, its parameter value once one is asked for.
    params: Vec<Option<Done>>,
    reports: Vec<NodeReport>,
    transfers: Vec<Transfer>,
    /// Set by the walk that has a `roi`, which is the render's own.
    region: Option<RegionReport>,
    /// Whose view of the picture the render starts from and leaves.
    pub(crate) viewing: Viewing<'r>,
    /// Whether the host has waited on the card for something a render of this
    /// run read, a driver's own among them.
    waited: bool,
    /// The outputs' check, where the render ran late.
    late: Option<Arc<Late>>,
}

fn node_field(uid: Uid) -> String {
    use std::fmt::Write;
    let mut field = String::with_capacity(39);
    // Writing to a string cannot fail.
    let _ = write!(field, "nodes[{uid}]");
    field
}

/// Check the graph's structure: unique uids, edges to existing nodes on
/// named ports with matching types, required ports connected, curves valid
/// and driven by Scalar outputs, outputs named once, no cycle.
///
/// `before` is what the last render found: the places it knew are tried first.
fn check<'g>(req: &'g RenderRequest, before: Option<&Trail>) -> Result<Checked<'g>, PixlError> {
    let graph = &req.graph;
    let before = before.filter(|b| {
        let uids = graph.nodes.iter().map(|n| n.uid);
        uids.eq(b.uids.iter().copied())
    });
    // The same uids, each where it was: each is there once.
    let index = match before {
        Some(b) => b.index.clone(),
        None => {
            let mut index = HashMap::with_capacity(graph.nodes.len());
            for (i, n) in graph.nodes.iter().enumerate() {
                if let Some(j) = index.insert(n.uid, i) {
                    return Err(PixlError::invalid(
                        &format!("nodes[{i}].uid"),
                        format!("{} is also nodes[{j}]'s uid", n.uid),
                    ));
                }
            }
            Arc::new(index)
        }
    };
    let mut base = Vec::with_capacity(graph.nodes.len());
    let mut written = Vec::with_capacity(graph.nodes.len());
    for n in &graph.nodes {
        let uid = n.uid;
        base.push(match n.kind.stated() {
            Some(op) => OpOf::Stated(op),
            None => {
                let field = format_args!("nodes[{uid}]");
                OpOf::Built(n.kind.op(&req.resources.plugins, field)?)
            }
        });
        written.push(
            n.kind
                .written()
                .map_err(|e| PixlError::invalid(&node_field(uid), e))?,
        );
    }
    let missing = |u: Uid, f: &str| PixlError::invalid(f, format!("no node has uid {u}"));
    let mut inputs = Rows::with_rows(graph.nodes.len());
    let mut deps = Rows::with_rows(graph.nodes.len());
    let mut parsed = HashMap::new();
    // The edges on each port of the node in hand.
    let mut count = Vec::new();
    for (ni, n) in graph.nodes.iter().enumerate() {
        let field = LazyCell::new(|| node_field(n.uid));
        let specs = n.kind.ports(&*base[ni]);
        count.clear();
        count.resize(specs.len(), 0usize);
        let known = before.map_or(&[][..], |b| &b.inputs[ni]);
        for (k, input) in n.inputs.iter().enumerate() {
            let known = known.get(k).filter(|(p, from)| {
                specs.get(*p).is_some_and(|s| s.name == input.port)
                    && graph.nodes[*from].uid == input.from
            });
            let p = match known {
                Some((p, _)) => *p,
                None => specs
                    .iter()
                    .position(|s| s.name == input.port)
                    .ok_or_else(|| {
                        PixlError::invalid(
                            &format!("{}.inputs[{k}].port", *field),
                            format!(
                                "{} has no port {:?}; its ports are {:?}",
                                n.kind.name(),
                                input.port,
                                specs.iter().map(|s| s.name.as_str()).collect::<Vec<_>>()
                            ),
                        )
                    })?,
            };
            let from_field = LazyCell::new(|| format!("{}.inputs[{k}].from", *field));
            let from = match known {
                Some((_, from)) => *from,
                None => index
                    .get(&input.from)
                    .copied()
                    .ok_or_else(|| missing(input.from, &from_field))?,
            };
            let ty = base[from].output();
            if ty != specs[p].ty {
                return Err(PixlError::invalid(
                    &from_field,
                    format!(
                        "port {:?} takes {:?}; {} outputs {ty:?}",
                        input.port, specs[p].ty, input.from
                    ),
                ));
            }
            count[p] += 1;
            if count[p] > 1 && specs[p].arity != Arity::Variadic {
                return Err(PixlError::invalid(
                    &format!("{}.inputs[{k}].port", *field),
                    format!("port {:?} takes one edge", input.port),
                ));
            }
            inputs.flat.push((p, from));
            deps.flat.push(from);
        }
        if let Some(s) = specs
            .iter()
            .zip(&count)
            .find(|(s, c)| s.arity == Arity::Required && **c == 0)
        {
            return Err(PixlError::invalid(
                &format!("{}.inputs", *field),
                format!("port {:?} is required", s.0.name),
            ));
        }
        for (i, c) in n.curves.iter().enumerate() {
            let cf = || format!("{}.curves[{i}]", *field);
            if n.curves[..i].iter().any(|o| o.path == c.path) {
                return Err(PixlError::invalid(
                    &format!("{}.path", cf()),
                    format!("{:?} has a curve already", c.path),
                ));
            }
            if let Some(p) = c.curve.check(&|| format!("{}.curve", cf()))? {
                parsed.insert((ni, i), p);
            }
            for u in c.curve.refs() {
                let d = index
                    .get(&u)
                    .copied()
                    .ok_or_else(|| missing(u, &format!("{}.curve", cf())))?;
                if base[d].output() != ValueType::Scalar {
                    return Err(PixlError::invalid(
                        &format!("{}.curve", cf()),
                        format!(
                            "{u} drives a curve but outputs {:?}, not Scalar",
                            base[d].output()
                        ),
                    ));
                }
                deps.flat.push(d);
            }
        }
        inputs.end();
        deps.end();
    }
    for (i, o) in graph.outputs.iter().enumerate() {
        if !index.contains_key(&o.from) {
            return Err(missing(o.from, &format!("graph.outputs[{i}].from")));
        }
        if graph.outputs[..i].iter().any(|p| p.name == o.name) {
            return Err(PixlError::invalid(
                &format!("graph.outputs[{i}].name"),
                format!("{:?} is named twice", o.name),
            ));
        }
    }
    // The last render's edges, found to make no cycle then.
    let stands = before.is_some_and(|b| *b.inputs == inputs && *b.deps == deps);
    let found = if stands { Ok(()) } else { acyclic(&deps) };
    found.map_err(|cycle| {
        PixlError::invalid(
            "nodes",
            format!(
                "a cycle: {}",
                cycle
                    .iter()
                    .map(|&i| graph.nodes[i].uid.to_string())
                    .collect::<Vec<_>>()
                    .join(" → ")
            ),
        )
    })?;
    Ok(Checked {
        graph,
        index,
        base,
        written,
        inputs: Arc::new(inputs),
        deps: Arc::new(deps),
        stands,
        parsed,
    })
}

/// Refuses a cycle, by its nodes (iterative depth-first search).
fn acyclic(deps: &Rows<usize>) -> Result<(), Vec<usize>> {
    let n = deps.ends.len();
    let mut state = vec![0u8; n]; // 0 new, 1 on the path, 2 placed
    // Empty again after each root.
    let mut path: Vec<(usize, usize)> = Vec::new();
    for root in 0..n {
        if state[root] != 0 {
            continue;
        }
        path.push((root, 0));
        state[root] = 1;
        while let Some(top) = path.last_mut() {
            let (v, k) = *top;
            if let Some(&w) = deps[v].get(k) {
                top.1 += 1;
                match state[w] {
                    0 => {
                        state[w] = 1;
                        path.push((w, 0));
                    }
                    1 => {
                        let from = path.iter().position(|&(u, _)| u == w).unwrap_or(0);
                        let mut cycle: Vec<usize> = path[from..].iter().map(|&(u, _)| u).collect();
                        cycle.push(w);
                        return Err(cycle);
                    }
                    _ => {}
                }
            } else {
                state[v] = 2;
                path.pop();
            }
        }
    }
    Ok(())
}

impl<'r> Run<'r> {
    pub(crate) fn new(
        req: &'r RenderRequest,
        before: Option<Arc<Trail>>,
    ) -> Result<Run<'r>, PixlError> {
        Ok(Run {
            req,
            g: check(req, before.as_deref())?,
            before,
            dropped: Vec::new(),
            stood: Vec::new(),
            standing: false,
            keyed: Vec::new(),
            shape: None,
            cancel: Cancel::of(req.cancel.as_ref()),
            checks: Checks::new(),
            insts: Vec::new(),
            ids: Ids::none(req.graph.nodes.len()),
            marks: Vec::new(),
            params: Vec::new(),
            reports: Vec::new(),
            transfers: Vec::new(),
            region: None,
            viewing: Viewing::Cache,
            waited: false,
            late: None,
        })
    }

    pub(crate) fn finish(
        mut self,
    ) -> (
        Vec<NodeReport>,
        Vec<CheckReport>,
        Vec<Transfer>,
        Option<RegionReport>,
    ) {
        // A value this render made, then found again, is one it made.
        for made in self.dropped.into_iter().filter(|r| !r.cache_hit) {
            let again = |r: &&mut NodeReport| {
                r.cache_hit && (r.uid, r.at, r.rect) == (made.uid, made.at, made.rect)
            };
            if let Some(r) = self.reports.iter_mut().find(again) {
                *r = made;
            }
        }
        (
            self.reports,
            self.checks.take(),
            self.transfers,
            self.region,
        )
    }

    /// What the next render of this graph may take from this one (see [`Trail`]).
    pub(crate) fn trail(&mut self, targets: &[At]) -> Trail {
        let shape = self.shape.take();
        let nodes = &self.g.graph.nodes;
        Trail {
            shape,
            targets: targets.to_vec(),
            scale: self.req.scale,
            span: self.req.span,
            uids: nodes.iter().map(|n| n.uid).collect(),
            kinds: nodes.iter().map(|n| n.kind.mark()).collect(),
            index: self.g.index.clone(),
            inputs: self.g.inputs.clone(),
            deps: self.g.deps.clone(),
            stops: self
                .insts
                .iter()
                .zip(&self.keyed)
                .map(|(i, keyed)| match i.lasts {
                    true => Stop::Stood(i.facts.clone(), *keyed),
                    false => Stop::Passed {
                        node: i.node,
                        at: i.at.1,
                        alias: i.alias,
                        reads: i.srcs.iter().map(|s| (s.port, s.from)).collect(),
                    },
                })
                .collect(),
        }
    }

    /// Every instance the last render built, in its order: each that lasts and
    /// whose payload is the very one it was is taken, the others are built.
    /// Where one is refused, or reads anything but what it read, none of it
    /// holds, and the instances are found from `targets` as for a first render.
    fn retrace(&mut self, targets: &[At]) {
        let Some(before) = self.before.take() else {
            return;
        };
        self.standing = self.unpinned();
        // One each a stop, but for a driver's: no list grows as it is taken up.
        let n = before.stops.len();
        self.insts.reserve(n);
        self.params.reserve(n);
        self.stood.reserve(n);
        self.keyed.reserve(n);
        let holds = self.g.stands
            && before.targets == targets
            && before.scale == self.req.scale
            && before.span == self.req.span
            && self.insts.is_empty()
            && before.stops.iter().all(|stop| self.step_as(stop, &before));
        match holds {
            true => self.before = Some(before),
            false => {
                self.ids = Ids::none(self.g.graph.nodes.len());
                self.insts.clear();
                self.stood.clear();
                self.keyed.clear();
                self.params.clear();
                self.dropped = std::mem::take(&mut self.reports);
            }
        }
    }

    /// `stop` taken again, or built: whether it reads what it read.
    fn step_as(&mut self, stop: &Stop, before: &Trail) -> bool {
        let nodes = &self.g.graph.nodes;
        let (node, at) = match stop {
            Stop::Stood(f, _)
                if nodes[f.node].curves.is_empty()
                    && nodes[f.node].kind.is(&before.kinds[f.node])
                    && self.takes(f) =>
            {
                self.ids.insert((f.node, f.at.1), self.insts.len());
                let op = self.g.base[f.node].clone();
                let facts = f.clone();
                self.add(Inst { op, facts }, true);
                return true;
            }
            Stop::Stood(f, _) => (f.node, f.at.1),
            Stop::Passed { node, at, .. } => (*node, *at),
        };
        let Ok(Drafted::Made(draft)) = self.draft((node, at)) else {
            return false;
        };
        let made = self.insts.len();
        if !self.unbuilt(draft.edges.iter().map(|e| e.1)).is_empty()
            || self.build((node, at), draft).is_err()
        {
            return false;
        }
        let made = &self.insts[made];
        let now = made.srcs.iter().map(|s| (s.port, s.from));
        match stop {
            Stop::Stood(f, _) => {
                made.alias == f.alias && now.eq(f.srcs.iter().map(|s| (s.port, s.from)))
            }
            Stop::Passed { alias, reads, .. } => {
                made.alias == *alias && now.eq(reads.iter().copied())
            }
        }
    }

    /// `inst`, the next of them; `stood`: taken from the last render.
    fn add(&mut self, inst: Inst<'r>, stood: bool) {
        self.insts.push(inst);
        self.params.push(None);
        self.stood.push(stood);
        self.keyed.push(None);
    }

    /// `i`'s payload as it was built: the stated one, or its curves'
    /// resolution.
    fn kind<'a>(&'a self, i: &'a Inst<'r>) -> &'a NodeKind {
        match &i.kind_of {
            KindOf::Stated => &self.g.graph.nodes[i.node].kind,
            KindOf::Resolved(k) => k,
        }
    }

    /// `at`'s extent alone, as [`plan_extent`]'s; one run answers many, its
    /// graph checked once. A uid the graph has no node of is refused by `node`.
    pub(crate) fn extent(&mut self, (uid, t): At) -> Result<Option<Rect>, PixlError> {
        if !self.g.index.contains_key(&uid) {
            return Err(PixlError::invalid("node", format!("no node has uid {uid}")));
        }
        let p = self.extents(&[(uid, t)])?;
        Ok(p.ext[p.wanted[0]])
    }

    /// The instance `at` passes on (itself, or what its wire leads to), by
    /// its place in `insts`.
    fn target(&mut self, at: Spot) -> Result<usize, PixlError> {
        let id = self.instance(at)?;
        Ok(self.insts[id].alias.unwrap_or(id))
    }

    /// Instance `id`'s parameter value, evaluated by its own render
    /// (memoised).
    fn param(&mut self, id: usize) -> Result<Done, PixlError> {
        if let Some(d) = &self.params[id] {
            return Ok(d.clone());
        }
        let at = self.insts[id].at;
        let d = match self.parameter(id)? {
            Some(d) => d,
            None => self
                .render_done(&[at], None, &[])?
                .pop()
                .ok_or_else(|| PixlError::invariant(&node_field(at.0), "a driver made no value"))?,
        };
        self.params[id] = Some(d.clone());
        Ok(d)
    }

    /// Whether the cache has no pin, which would stand for some node's value.
    fn unpinned(&self) -> bool {
        self.req.cache.as_deref().is_none_or(|c| c.unpinned())
    }

    /// Whether `facts`, the last render's, may be taken: its parameters' makers
    /// were all taken themselves, so each still makes the value it holds, and
    /// the cache holds each not asked for yet in this render, which is then
    /// found there as [`Run::parameter`] finds it.
    fn takes(&mut self, facts: &Facts) -> bool {
        let held = || {
            facts
                .srcs
                .iter()
                .filter_map(|s| Some((s.from, s.param.as_ref()?)))
        };
        if held().next().is_none() {
            return true;
        }
        let Some(cache) = self.req.cache.as_deref().filter(|_| self.standing) else {
            return false;
        };
        if !held().all(|(from, made)| {
            self.stood[from] && (self.params[from].is_some() || cache.get(&made.key).is_some())
        }) {
            return false;
        }
        for (from, made) in held() {
            if self.params[from].is_some() {
                continue;
            }
            self.params[from] = Some(Done::clone(made));
            let i = &self.insts[from];
            self.reports.push(NodeReport {
                uid: i.at.0,
                kind: i.kind,
                at: i.at.1,
                micros: 0,
                rect: None,
                cache_hit: true,
                exact: i.op.exact(),
                detail: None,
                device: NodeDevice::Cpu,
                parity: ParityClass::Exact,
            });
            self.cancel.plan(1);
            self.cancel.step();
        }
        true
    }

    /// What [`Run::render_done`] makes of instance `id` alone, where it reads
    /// nothing but parameters: one value, with no picture to plan. `None` where it
    /// reads more.
    fn parameter(&mut self, id: usize) -> Result<Option<Done>, PixlError> {
        let i = self.insts[id].clone();
        if i.srcs.iter().any(|s| s.param.is_none()) {
            return Ok(None);
        }
        let (uid, t) = i.at;
        let field = LazyCell::new(|| node_field(uid));
        let req: &'r RenderRequest = self.req;
        let places: Few<Option<usize>> = i.srcs.iter().map(|_| None).collect();
        let inputs: Few<PlanIn> = known(&i, &places, &[]).collect();
        let plan = plan_cx(t, &inputs, None, req);
        if i.op.extent(&plan).map_err(|e| under(e, &field))?.is_some() {
            return Ok(None);
        }
        self.cancel.plan(1);
        if self.cancel.requested() {
            self.cancel.check(&field)?;
        }
        let started = Instant::now();
        let cache = req.cache.as_deref();
        let drivers = || i.srcs.iter().filter_map(|s| s.param.as_ref());
        let around = cache.map(|c| {
            let written = &*self.g.written[i.node];
            c.around(std::iter::once((uid, written)), &req.resources)
        });
        let (outside, pinned) = match around {
            Some((outside, mut pins)) => (outside.flat, pins.pop().flatten()),
            None => (Vec::new(), None),
        };
        let varies = i.varies || drivers().any(|d| d.varies);
        let scales = pinned.is_none()
            && (i.kind == "Plugin"
                || i.kind == "Subgraph"
                || i.op.at_scale(req.scale).is_some()
                || drivers().any(|d| d.scales));
        let key = match &pinned {
            Some((_, key)) => *key,
            None => {
                let read: Vec<(usize, NodeKey)> = i
                    .srcs
                    .iter()
                    .filter_map(|s| Some((s.port, s.param.as_ref()?.key)))
                    .collect();
                NodeKey::of(
                    i.kind,
                    &i.payload,
                    &outside,
                    &read,
                    None,
                    if scales {
                        req.scale
                    } else {
                        Rational::raw(1, 1)
                    },
                    req.span,
                    varies.then_some(t),
                    0,
                    None,
                )
            }
        };
        let hit = cache
            .and_then(|c| c.get(&key))
            .map(|(slot, _, said)| (slot, said));
        let hit = hit.or_else(|| {
            let said = Said {
                detail: None,
                parity: ParityClass::Exact,
            };
            pinned.map(|(v, _)| (Slot::Host(v), said))
        });
        let cache_hit = hit.is_some();
        let (slot, said) = match hit {
            Some(held) => held,
            None => {
                let mut ecx = EvalCx {
                    uid,
                    field: (*field).clone(),
                    rect: None,
                    threads: req.threads.clone(),
                    cancel: self.cancel,
                    limits: req.limits.as_ref(),
                    plan,
                    cache,
                    under: None,
                    measured: None,
                    // Nothing but parameters: no frame to search.
                    read: &[],
                    checks: &self.checks,
                    detail: None,
                };
                let items = i
                    .srcs
                    .iter()
                    .filter_map(|s| Some((s.port, s.param.as_ref()?.host()?)))
                    .collect();
                let made = i.op.eval(&mut ecx, &Inputs { items });
                let v = made.map_err(|e| under(e, &field))?;
                sane(&self.checks, &field, &v, None, &req.threads)?;
                let said = Said {
                    detail: ecx.detail.take().map(Cow::Owned),
                    parity: ParityClass::Exact,
                };
                let slot = Slot::Host(v);
                if let Some(c) = cache {
                    c.put(key, &slot, Verdict::Passed, said.clone());
                }
                (slot, said)
            }
        };
        let made = Done {
            slot,
            key,
            varies,
            scales,
            said,
            lasts: i.lasts && self.g.written[i.node].names.is_empty() && self.unpinned(),
        };
        if made.ty() != i.op.output() {
            return Err(wrong_type(&field, &made, i.op.output()));
        }
        self.reports.push(NodeReport {
            uid,
            kind: i.kind,
            at: t,
            micros: started.elapsed().as_micros() as u64,
            rect: None,
            cache_hit,
            exact: i.op.exact(),
            // What is found is reported as found, its line not said again.
            detail: made
                .said
                .detail
                .clone()
                .filter(|_| !cache_hit)
                .map(Cow::into_owned),
            device: NodeDevice::Cpu,
            parity: ParityClass::Exact,
        });
        self.cancel.step();
        Ok(Some(made))
    }

    fn scalar(&mut self, at: Spot) -> Result<f64, PixlError> {
        let id = self.target(at)?;
        let at = self.insts[id].at;
        match self.param(id)?.host() {
            Some(Value::Scalar(v)) => Ok(*v),
            Some(other) => Err(PixlError::invariant(
                &node_field(at.0),
                format!("a driver made {:?}, not a Scalar", other.ty()),
            )),
            None => Err(PixlError::invariant(
                &node_field(at.0),
                "a driver's value stayed on the device",
            )),
        }
    }

    /// Node `uid` resolved at `t`: curves sampled into its payload, the op
    /// built and validated, each edge's producer found (parameters
    /// evaluated), the identity decided. Its place in `insts`.
    ///
    /// What it depends on is built first, off a work stack: a chain of nodes
    /// is as long as the caller likes and must not grow the call stack. Each
    /// is drafted once: its curves' drivers, then (its payload resolved) its
    /// producers.
    fn instance(&mut self, at: Spot) -> Result<usize, PixlError> {
        if let Some(id) = self.ids.get(at) {
            return Ok(id);
        }
        let mut stack: Vec<(Spot, Option<Draft<'r>>)> = vec![(at, None)];
        while let Some((top, draft)) = stack.pop() {
            if self.ids.get(top).is_some() {
                continue;
            }
            let draft = match draft {
                Some(d) => d,
                None => match self.draft(top)? {
                    Drafted::Made(d) => d,
                    Drafted::Needs(needs) => {
                        stack.push((top, None));
                        stack.extend(needs.into_iter().rev().map(|n| (n, None)));
                        continue;
                    }
                },
            };
            let needs = self.unbuilt(draft.edges.iter().map(|e| e.1));
            if needs.is_empty() {
                self.build(top, draft)?;
            } else {
                stack.push((top, Some(draft)));
                stack.extend(needs.into_iter().rev().map(|n| (n, None)));
            }
        }
        self.ids.get(at).ok_or_else(|| {
            let field = node_field(self.g.graph.nodes[at.0].uid);
            PixlError::invariant(&field, "an instance was not built")
        })
    }

    /// Those of `deps` with no instance yet.
    fn unbuilt(&self, deps: impl Iterator<Item = Spot>) -> Vec<Spot> {
        deps.filter(|&d| self.ids.get(d).is_none()).collect()
    }

    /// Instance `at` up to its edges, or the drivers to be built before it
    /// can be.
    fn draft(&mut self, at: Spot) -> Result<Drafted<'r>, PixlError> {
        let (ni, t) = at;
        let graph = self.g.graph;
        let node = &graph.nodes[ni];
        let uid = node.uid;
        let field = LazyCell::new(|| node_field(uid));
        let drivers = node.curves.iter().flat_map(|c| c.curve.refs());
        let needs = self.unbuilt(drivers.map(|u| (self.g.index[&u], t)));
        if !needs.is_empty() {
            return Ok(Drafted::Needs(needs));
        }
        let (mut op, payload, mut kind_of) = if node.curves.is_empty() {
            (
                self.g.base[ni].clone(),
                self.g.written[ni].digest,
                KindOf::Stated,
            )
        } else {
            let mut values = Vec::with_capacity(node.curves.len());
            for (i, c) in node.curves.iter().enumerate() {
                let cf = || format!("{}.curves[{i}].curve", *field);
                // Its own handle on the parse: a driver's value borrows the run.
                let parsed = self.g.parsed.get(&(ni, i)).cloned();
                values.push(c.curve.sample_with(parsed.as_ref(), t, &cf, &mut |u| {
                    self.scalar((self.g.index[&u], t))
                })?);
            }
            let kind = curve::resolve(&node.kind, &node.curves, &values, &field)?;
            (
                OpOf::Built(kind.op(&self.req.resources.plugins, field.as_str())?),
                self.g.written[ni].driven(&node.curves, &values),
                KindOf::Resolved(Box::new(kind)),
            )
        };
        match &kind_of {
            KindOf::Stated => node.kind.validate(&*op),
            KindOf::Resolved(_) => op.validate(),
        }
        .map_err(|e| under(e, &field))?;
        let scale = self.req.scale;
        if scale.num != scale.den
            && let Some(kind) = op.at_scale(scale)
        {
            op = OpOf::Built(kind.op(&self.req.resources.plugins, field.as_str())?);
            // A scale above 1 widens a length past what was just validated.
            op.validate().map_err(|e| under(e, &field))?;
            kind_of = KindOf::Resolved(Box::new(kind));
        }
        let mut edges = Few::with_capacity(node.inputs.len());
        let mut now = true;
        for &(port, from) in &self.g.inputs[ni] {
            match op.times(t, port, self.req.span) {
                None => edges.push((port, (from, t))),
                Some(times) => {
                    now = false;
                    edges.extend(times.into_iter().map(|t2| (port, (from, t2))));
                }
            }
        }
        Ok(Drafted::Made(Draft {
            node: ni,
            op,
            payload,
            kind_of,
            edges,
            now,
        }))
    }

    /// Insert instance `at` from its `draft`, every producer built.
    fn build(&mut self, at: Spot, draft: Draft<'r>) -> Result<(), PixlError> {
        let t = at.1;
        let Draft {
            node: ni,
            op,
            payload,
            kind_of,
            edges,
            now,
        } = draft;
        let graph = self.g.graph;
        let node = &graph.nodes[ni];
        let uid = node.uid;
        let field = LazyCell::new(|| node_field(uid));
        let mut srcs = Few::with_capacity(edges.len());
        for (port, edge) in edges {
            let from = self.target(edge)?;
            let param = if self.g.base[self.insts[from].node].output().is_parameter() {
                Some(Box::new(self.param(from)?))
            } else {
                None
            };
            srcs.push(Src { port, from, param });
        }
        let inputs: Few<PlanIn> = srcs
            .iter()
            .map(|s| PlanIn {
                port: s.port,
                extent: None,
                value: s.param.as_ref().and_then(|d| d.host()),
            })
            .collect();
        let identity = op.identity(&plan_cx(t, &inputs, None, self.req));
        let alias = match identity {
            Some(p) => {
                let mut on = srcs.iter().filter(|s| s.port == p);
                match (on.next(), on.next()) {
                    (Some(s), None) => {
                        if self.g.base[self.insts[s.from].node].output() != op.output() {
                            return Err(PixlError::invariant(
                                &field,
                                "an identity names a port of another type than the output",
                            ));
                        }
                        Some(s.from)
                    }
                    _ => None,
                }
            }
            None => None,
        };
        drop(inputs);
        let lasts = now
            && matches!((&op, &kind_of), (OpOf::Stated(_), KindOf::Stated))
            && node.curves.is_empty()
            && srcs
                .iter()
                .all(|s| s.param.as_ref().is_none_or(|d| d.lasts));
        let facts = Arc::new(Facts {
            at: (uid, t),
            node: ni,
            kind: node.kind.name(),
            varies: op.time_varying()
                || node
                    .curves
                    .iter()
                    .any(|c| !matches!(c.curve, Curve::Constant(_))),
            payload,
            srcs,
            kind_of,
            alias,
            lasts,
        });
        let inst = Inst { op, facts };
        self.ids.insert(at, self.insts.len());
        self.add(inst, false);
        Ok(())
    }

    /// Plan and run `targets` with `roi` on their raster outputs; a target
    /// whose `kept` is set and whose image is on the device stays there.
    pub(crate) fn render_kept(
        &mut self,
        targets: &[At],
        roi: Option<Rect>,
        kept: &[bool],
    ) -> Result<Vec<Value>, PixlError> {
        self.render_done(targets, roi, kept)?
            .into_iter()
            .map(|d| match (d.slot, d.key) {
                (Slot::Host(v) | Slot::Both(v, _), _) => Ok(v),
                (Slot::Device(r), _) => r.as_output(self.late.as_ref()).ok_or_else(|| {
                    PixlError::invariant("outputs", "a plane output left on the device")
                }),
            })
            .collect()
    }

    /// The instances `targets` reach, in evaluation order, and their extents
    /// forward.
    fn extents(&mut self, targets: &[At]) -> Result<Extents<'r>, PixlError> {
        self.retrace(targets);
        let mut wanted = Vec::with_capacity(targets.len());
        for (uid, t) in targets {
            wanted.push(self.target((self.g.index[uid], *t))?);
        }

        // Every instance the targets reach through non-parameter edges
        // (parameters are values already), each just before what first reads
        // it. Of a node's inputs, the one that has most values waiting while
        // it is made goes first, so a stack of layers holds the picture so far
        // and one layer, never all of them. The check has refused a cycle.
        let shape = self.before.as_ref().and_then(|b| b.shape.as_ref());
        let kept = shape.filter(|k| k.holds(self.req, &self.insts)).cloned();
        let (ids, places, wanted) = if let Some(k) = &kept {
            (k.ids.clone(), k.places.clone(), k.wanted.clone())
        } else {
            self.marks.resize(self.insts.len(), Mark::Unseen);
            let waits = |m: Mark| match m {
                Mark::Waits(w) => Some(w),
                Mark::Unseen | Mark::Open | Mark::Placed(_) => None,
            };
            let mut of = Vec::new();
            walk(
                &self.insts,
                &mut self.marks,
                &wanted,
                |m| matches!(m, Mark::Unseen),
                |_, before, marks| {
                    of.clear();
                    of.extend(before.iter().filter_map(|&r| waits(marks[r])));
                    of.sort_unstable_by(|a, b| b.cmp(a));
                    let most = of.iter().enumerate().map(|(held, w)| held + w).max();
                    Mark::Waits(most.unwrap_or(0).max(1))
                },
            );
            let mut ids = Vec::new();
            walk(
                &self.insts,
                &mut self.marks,
                &wanted,
                |m| matches!(m, Mark::Waits(_)),
                |id, _, _| {
                    ids.push(id);
                    Mark::Placed(ids.len() - 1)
                },
            );
            // The order is final: each edge is resolved to its place in it, once.
            let place = |id: usize| match self.marks[id] {
                Mark::Placed(p) => Ok(p),
                Mark::Unseen | Mark::Open | Mark::Waits(_) => Err(PixlError::invariant(
                    &node_field(self.insts[id].at.0),
                    "a node with no place in the order",
                )),
            };
            let mut places = Rows::with_rows(ids.len());
            for &id in &ids {
                for s in &self.insts[id].srcs {
                    let at = s.param.is_none().then(|| place(s.from)).transpose()?;
                    places.flat.push(at);
                }
                places.end();
            }
            for w in &mut wanted {
                *w = place(*w)?;
            }
            for &id in &ids {
                self.marks[id] = Mark::Unseen;
            }
            (Arc::new(ids), Arc::new(places), wanted)
        };
        let order: Vec<Inst<'r>> = ids.iter().map(|&id| self.insts[id].clone()).collect();
        let len = order.len();
        let req: &'r RenderRequest = self.req;
        let scale = req.scale;
        let cache = req.cache.as_deref();
        let (outside, pins) = match cache {
            Some(c) => {
                let written = &self.g.written;
                let nodes = order.iter().map(|i| (i.at.0, &*written[i.node]));
                c.around(nodes, &req.resources)
            }
            None => {
                let mut none = Rows::with_rows(len);
                (0..len).for_each(|_| none.end());
                (none, vec![None; len])
            }
        };
        let outside = Arc::new(outside);
        let same: Vec<bool> = (0..len)
            .map(|n| {
                kept.as_ref().is_some_and(|k| {
                    self.stood[ids[n]]
                        && outside[n] == k.outside[n]
                        && pins[n].as_ref().map(|p| p.1) == k.pins[n]
                })
            })
            .collect();
        // Extents, forward.
        let mut ext: Vec<Option<Rect>> = vec![None; len];
        let mut brought: Vec<Option<Rect>> = vec![None; len];
        let mut inputs: Few<PlanIn> = Few::new();
        for (n, i) in order.iter().enumerate() {
            let old = kept
                .as_ref()
                .filter(|k| same[n] && wired(i, &places[n]).all(|(_, m)| ext[m] == k.ext[m]));
            if let Some(k) = old {
                (ext[n], brought[n]) = (k.ext[n], k.brought[n]);
                continue;
            }
            inputs.clear();
            inputs.extend(known(i, &places[n], &ext));
            ext[n] =
                i.op.extent(&plan_cx(i.at.1, &inputs, None, req))
                    .map_err(|e| under(e, &node_field(i.at.0)))?;
            if i.op.brings() != Brings::Nothing
                && let Some(own) = ext[n]
                && own.scaled(scale) != own
            {
                brought[n] = Some(own);
                ext[n] = Some(own.scaled(scale));
            }
        }
        drop(inputs);
        Ok(Extents {
            wanted,
            order,
            ids,
            places,
            kept,
            same,
            outside,
            pins,
            ext,
            brought,
        })
    }

    /// Forward over `of`'s instances: where each picture can be anything but
    /// clear (`Op::ink`), and whether a part of it is the whole's, cut, all the
    /// way down.
    fn marks(&self, of: &Extents<'r>, known: &Rows<PlanIn<'_>>) -> (Vec<Option<Rect>>, Vec<bool>) {
        let Extents {
            order,
            places,
            ext,
            same,
            pins,
            ..
        } = of;
        let (len, req, scale) = (order.len(), self.req, self.req.scale);
        let mut marked: Vec<Option<Rect>> = Vec::with_capacity(len);
        let mut cuts: Vec<bool> = Vec::with_capacity(len);
        for (n, i) in order.iter().enumerate() {
            let read = || wired(i, &places[n]);
            // A path's mark is read from its payload, so an input has to be
            // the same node too.
            let old = of.kept.as_ref().filter(|k| {
                same[n]
                    && ext[n] == k.ext[n]
                    && read().all(|(_, m)| {
                        same[m]
                            && (ext[m], marked[m], cuts[m]) == (k.ext[m], k.marked[m], k.cuts[m])
                    })
            });
            if let Some(k) = old {
                marked.push(k.marked[n]);
                cuts.push(k.cuts[n]);
                continue;
            }
            cuts.push(i.op.exact() && read().all(|(_, m)| cuts[m]));
            let path = |how| -> Option<Rect> {
                let from = &order[read().next()?.1];
                let NodeKind::PathLiteral(p) = self.kind(from) else {
                    return None;
                };
                let knots = p.path.subpaths.iter().flat_map(|s| &s.knots);
                let points = knots.flat_map(|k| [k.anchor, k.in_ctrl, k.out_ctrl]);
                let boxes = points.map(|q| [q.map(f64::from); 2]);
                let stated = pins[read().next()?.1].is_none();
                path_ink(boxes, p.path.inverted, how, scale).filter(|_| stated)
            };
            let on = |port: usize| -> Option<Rect> {
                let edges = read().filter(|(s, _)| s.port == port);
                edges
                    .map(|(_, m)| marked[m])
                    .reduce(|a, b| Some(a?.union(b?)))
                    .flatten()
            };
            let ink = i.op.ink().filter(|_| pins[n].is_none());
            let moved = |from| i.op.moved(from, &plan_cx(i.at.1, &known[n], ext[n], req));
            let mark = ink.and_then(|ink| lies(ink, path, on, moved));
            marked.push(ext[n].map(|e| mark.map_or(e, |m| m.intersect(e))));
        }
        (marked, cuts)
    }

    /// The rectangles `of`'s instances must make, backward from `roi` on the
    /// wanted raster outputs, checked against the limits. Nothing is
    /// evaluated. A node `whole_of` names a key for, given its place and what
    /// is asked of it, is made over its extent, decided before its inputs'
    /// rectangles are worked out. One whose measurements `measured` holds
    /// reads only its ops' windows round what it makes.
    fn plan(
        &self,
        of: &Extents<'r>,
        known: &Rows<PlanIn<'_>>,
        roi: Option<Rect>,
        whole_of: impl Fn(usize, Rect) -> Option<NodeKey>,
        measured: &[Option<Measured>],
    ) -> Result<Planned, PixlError> {
        let Extents {
            wanted,
            order,
            places,
            ext,
            same,
            ..
        } = of;
        let len = order.len();
        let req: &'r RenderRequest = self.req;

        let (marked, cuts) = self.marks(of, known);
        // How far a node whose every measurement is kept reads past a pixel.
        let held: Vec<Option<usize>> = (0..len)
            .map(|n| Some(measured.get(n)?.as_ref()?.given.as_ref()?.1))
            .collect();

        // Rectangles, backward.
        let mut rect: Vec<Option<Rect>> = vec![None; len];
        let mut part: Vec<Option<Rect>> = vec![None; len];
        let mut whole: Vec<Option<NodeKey>> = vec![None; len];
        for &n in wanted {
            if let Some(e) = ext[n] {
                let r = roi.map_or(e, |r| r.intersect(e));
                rect[n] = Some(rect[n].map_or(r, |d| d.union(r)));
            }
        }
        let mut reaches: Vec<Reach> = Vec::new();
        let mut needs: Rows<Rect> = Rows::with_rows(len);
        for n in (0..len).rev() {
            let i = &order[n];
            let mut own = ext[n].map(|e| rect[n].unwrap_or(e));
            if let (Some(all), Some(asked)) = (ext[n], own)
                && let Some(key) = whole_of(n, asked)
            {
                whole[n] = Some(key);
                part[n] = Some(asked).filter(|a| *a != all);
                own = Some(all);
            }
            rect[n] = own;
            let asked: Few<(usize, usize, Rect)> = wired(i, &places[n])
                .filter_map(|(s, m)| Some((s.port, m, ext[m]?)))
                .collect();
            // `own` takes in `roi` and every reader's need.
            let old = of.kept.as_ref().filter(|k| {
                same[n]
                    && (own, ext[n], held[n]) == (k.rect[n], k.ext[n], k.held[n])
                    && wired(i, &places[n]).all(|(_, m)| {
                        (ext[m], marked[m], cuts[m]) == (k.ext[m], k.marked[m], k.cuts[m])
                    })
            });
            if let Some(k) = old {
                needs.flat.extend_from_slice(&k.needs[len - 1 - n]);
            } else {
                let c = plan_cx(i.at.1, &known[n], ext[n], req);
                reaches.clear();
                if let Some(o) = own {
                    let ports: Few<usize> = asked.iter().map(|a| a.0).collect();
                    i.op.reaches(o, &ports, &c, &mut reaches);
                    if let Some(px) = held[n] {
                        // The picture graded; a mask's reach is the node's own.
                        for (reach, _) in reaches.iter_mut().zip(&ports).filter(|r| *r.1 == 0) {
                            *reach = Reach::Rect(o.grow(px));
                        }
                    }
                }
                // What a composite lays shows only where `over` and the mask
                // can both mark.
                let lays = || asked.iter().filter(|a| a.0 != composite::UNDER);
                let shows = (i.op.ink() == Some(Ink::Laid) && lays().all(|a| cuts[a.1]))
                    .then(|| lays().filter_map(|a| marked[a.1]).reduce(Rect::intersect))
                    .flatten();
                for (k, &(port, _, fe)) in asked.iter().enumerate() {
                    let mut need = match reaches.get(k) {
                        Some(Reach::Rect(r)) => r.intersect(fe),
                        Some(Reach::Whole) | None => fe,
                    };
                    if let Some(shows) = shows.filter(|_| port != composite::UNDER) {
                        need = part_or_pixel(shows, need);
                    }
                    needs.flat.push(need);
                }
            }
            needs.end();
            for (&(_, m, _), &need) in asked.iter().zip(&needs[len - 1 - n]) {
                rect[m] = Some(rect[m].map_or(need, |d| d.union(need)));
            }
        }

        // Limits, before any buffer. A node is named only to refuse it.
        for (n, i) in order.iter().enumerate() {
            if let Some(r) = rect[n] {
                let (w, h) = (u64::from(r.width), u64::from(r.height));
                if Cap::new(req.limits.as_ref(), "").check(w, h).is_err() {
                    Cap::new(req.limits.as_ref(), &node_field(i.at.0)).check(w, h)?;
                }
            }
        }
        Ok(Planned {
            rect,
            part,
            whole,
            marked,
            cuts,
            needs,
            held,
        })
    }

    fn render_done(
        &mut self,
        targets: &[At],
        roi: Option<Rect>,
        kept: &[bool],
    ) -> Result<Vec<Done>, PixlError> {
        let e = self.extents(targets)?;
        let before_run = self.before.clone();
        let Extents {
            wanted,
            order,
            ids,
            places,
            ext,
            brought,
            same,
            outside,
            pins,
            ..
        } = &e;
        let known = e.known();
        let len = order.len();
        let req: &'r RenderRequest = self.req;
        let (res, scale) = (&req.resources, req.scale);
        let target = req.placement.target();
        // Under `ReducedStills` a file may bring a smaller picture than it
        // holds. The plan kept for the next render has the file's own.
        let mut brought = brought.clone();
        if target.is_some_and(|t| t.fast.contains(&FastPath::ReducedStills)) {
            for ((i, own), to) in order.iter().zip(&mut brought).zip(ext) {
                if let (NodeKind::DecodeFile(d), Some(full), Some(to)) = (self.kind(i), *own, *to) {
                    let small = d.reduced(res, full, to);
                    *own = Some(small.map_err(|e| under(e, &node_field(i.at.0)))?);
                }
            }
        }
        let on_gpu = |k: usize| {
            req.placement
                .of(order[k].at.0, order[k].kind, order[k].op.output())
                == NodeDevice::Gpu
        };
        let cache = req.cache.as_deref();
        // A picture whose every reader takes one short of what it asks
        // (`Op::takes_short`) is made only where it can be anything but clear
        // (`Op::ink`), and as many clear pixels round that as one of them
        // reads; an output is made as asked.
        let stacks = |k: usize| order[k].kind == "Composite";
        // What lays its own work on the picture on its first port: a layer of a
        // stack, as a composite is.
        let layers =
            |k: usize| stacks(k) || matches!(order[k].kind, "Shapes" | "Boxes" | "Sprites");
        // A clear picture is not trimmed: a composite over it takes it whole.
        let mut trim: Vec<Option<Ink>> = order
            .iter()
            .map(|i| i.op.ink().filter(|ink| *ink != Ink::Nowhere))
            .collect();
        let mut round = vec![0usize; len];
        // Whether what lies under a node's clear pixels is never seen.
        let mut unseen = vec![true; len];
        for &n in wanted {
            unseen[n] = false;
        }
        unseen_through(order, places, &mut unseen, &mut round);
        for (ink, unseen) in trim.iter_mut().zip(&unseen) {
            if !unseen {
                *ink = None;
            }
        }
        // Where a node's scene may hold its pictures on the device: it is no
        // output, and every node that reads it takes them there.
        let mut there = vec![target.is_some(); len];
        for &n in wanted {
            there[n] = false;
        }
        for (n, i) in order.iter().enumerate().rev() {
            for (s, m) in wired(i, &places[n]) {
                there[m] &= match i.op.pictures(s.port) {
                    Pictures::Host => false,
                    Pictures::Carried => there[n],
                    Pictures::Kernel => on_gpu(n),
                };
            }
        }
        // Whether the input on `port` of node `n` is carried as it lies.
        let carried =
            |n: usize, port: usize| there[n] && order[n].op.pictures(port) == Pictures::Carried;
        // Whether node `n`'s value may hold pictures on the device.
        let holds: Vec<bool> = (0..len)
            .map(|n| wired(&order[n], &places[n]).any(|(s, _)| carried(n, s.port)))
            .collect();
        // Whether the cache has room for a node's whole picture `all`
        // (beside its upload, on a device), the device binds it and the
        // caller's limits admit it.
        let holds_whole = |all: Rect| {
            cache.is_some_and(|c| {
                let upload = usize::from(target.is_some());
                all.pixels().saturating_mul(16 * (1 + upload)) <= c.budget()
            }) && target.is_none_or(|t| t.session.binds(all.pixels() as u64 * 16))
                && Cap::new(req.limits.as_ref(), "")
                    .check(u64::from(all.width), u64::from(all.height))
                    .is_ok()
        };
        // Whether a source read on the CPU is brought to a proxy's scale on the
        // device: where every reader takes it there and the device binds it. Not
        // by what the cache has room for, which changes no sample.
        let mut taken = vec![true; len];
        for &n in wanted {
            taken[n] = false;
        }
        for (n, i) in order.iter().enumerate() {
            for (s, m) in wired(i, &places[n]) {
                taken[m] &= on_gpu(n) || carried(n, s.port);
            }
        }
        let lifted: Vec<bool> = (0..len)
            .map(|n| {
                !on_gpu(n)
                    && taken[n]
                    && order[n].op.brings() == Brings::Whole
                    && target
                        .zip(brought[n])
                        .is_some_and(|(t, all)| t.session.binds(all.pixels() as u64 * 16))
            })
            .collect();
        let mut stood: Vec<Stands> = Vec::with_capacity(len);
        for (n, i) in order.iter().enumerate() {
            let uid = i.at.0;
            let varies = i.varies
                || i.srcs
                    .iter()
                    .filter_map(|s| s.param.as_ref())
                    .any(|d| d.varies)
                || wired(i, &places[n]).any(|(_, m)| stood[m].varies);
            let out = i.op.output();
            let pinned = pins[n].as_ref();
            // A plugin and a subgraph are told the scale.
            let scales = !(out.is_parameter()
                || matches!(out, ValueType::Geometry | ValueType::Glyphs))
                || pinned.is_none()
                    && (matches!(i.kind, "Plugin" | "Subgraph")
                        || i.op.at_scale(scale).is_some()
                        || i.srcs
                            .iter()
                            .filter_map(|s| s.param.as_ref())
                            .any(|d| d.scales)
                        || wired(i, &places[n]).any(|(_, m)| stood[m].scales));
            // A reduced still is made on the CPU, and its key says so.
            let reduced = match target {
                Some(t)
                    if t.fast.contains(&FastPath::ReducedStills)
                        && FastPath::ReducedStills.of(self.kind(i)) =>
                {
                    FastPath::ReducedStills.bit()
                }
                Some(_) | None => 0,
            };
            let device_id = match (req.placement.of(uid, i.kind, out), target) {
                // A fast path's picture is never an exact one's: each that this
                // kind takes is a bit of its own, past any session's number.
                (NodeDevice::Gpu, Some(t)) => t
                    .fast
                    .iter()
                    .filter(|f| f.of(self.kind(i)))
                    .fold(t.session.id, |id, f| id | f.bit()),
                // A scene that holds a device's pictures is that session's.
                (NodeDevice::Cpu, Some(t)) if holds[n] || lifted[n] => t.session.id | reduced,
                (NodeDevice::Gpu, None) | (NodeDevice::Cpu, _) => reduced,
            };
            let outside = match pinned {
                Some(_) => &[][..],
                None => &outside[n],
            };
            stood.push(Stands {
                varies,
                scales,
                device_id,
                outside,
                pinned,
            });
        }
        // Node `n`'s inputs' keys by their ports, a node's being `of` it,
        // into `read`.
        let reads = |n: usize, of: &dyn Fn(usize) -> NodeKey, read: &mut Vec<(usize, NodeKey)>| {
            read.clear();
            let srcs = order[n].srcs.iter().zip(&places[n]);
            read.extend(srcs.filter_map(|(s, m)| {
                let key = match &s.param {
                    Some(d) => d.key,
                    None => of((*m)?),
                };
                Some((s.port, key))
            }));
        };
        let mut read = Vec::new();
        let key_on = |device_id: u64,
                      i: &Inst,
                      s: &Stands,
                      read: &[(usize, NodeKey)],
                      rect: Option<Rect>,
                      scale: Rational,
                      inked: Option<usize>| {
            NodeKey::of(
                i.kind,
                &i.payload,
                s.outside,
                read,
                rect,
                scale,
                req.span,
                s.varies.then_some(i.at.1),
                device_id,
                inked,
            )
        };
        let key_of = |i: &Inst,
                      s: &Stands,
                      read: &[(usize, NodeKey)],
                      rect: Option<Rect>,
                      inked: Option<usize>| {
            let scale = if s.scales { scale } else { Rational::raw(1, 1) };
            key_on(s.device_id, i, s, read, rect, scale, inked)
        };
        // With a cache, what each node is wherever it is asked for, its still
        // key: its key but for its rectangle and its inputs' (their still
        // keys), a pinned one's being its pin's. A pan or a dab leaves it.
        // What the last render had of node `n`, where its facts are from there
        // and its place, device and time say the same of it. One that names
        // something outside its payload names what it did where the plan found
        // it the same (`Extents::same`).
        let had: Vec<Option<&Keyed>> = (0..len)
            .map(|n| {
                let Stop::Stood(_, Some(k)) = before_run.as_ref()?.stops.get(ids[n])? else {
                    return None;
                };
                let s = &stood[n];
                let same = self.stood[ids[n]]
                    && s.pinned.is_none()
                    && (same[n] || k.bare && s.outside.is_empty())
                    && (s.varies, s.scales, s.device_id) == (k.varies, k.scales, k.device_id);
                same.then_some(k)
            })
            .collect();
        let mut stills: Vec<NodeKey> = Vec::new();
        if cache.is_some() {
            for (n, (i, s)) in order.iter().zip(&stood).enumerate() {
                let on = |m: usize| had[m].is_some_and(|k| k.still == stills[m]);
                let still = match (&s.pinned, had[n]) {
                    (Some((_, k)), _) => *k,
                    (None, Some(k)) if wired(i, &places[n]).all(|(_, m)| on(m)) => k.still,
                    (None, Some(_) | None) => {
                        reads(n, &|m| stills[m], &mut read);
                        key_of(i, s, &read, None, None)
                    }
                };
                stills.push(still);
            }
        }
        // What each grade node's ops measure of its whole input, as the cache
        // keeps it: carried from here to the run.
        let measured = (0..len)
            .map(|n| {
                let (i, s) = (&order[n], &stood[n]);
                let (Some(c), Some(frame), None) = (cache, ext[n], &s.pinned) else {
                    return Ok(None);
                };
                let Some((_, m)) = wired(i, &places[n]).find(|(src, _)| src.port == 0) else {
                    return Ok(None);
                };
                let field = node_field(i.at.0);
                let of = measured::Of {
                    field: &field,
                    on_gpu: on_gpu(n),
                    device_id: s.device_id,
                    outside: s.outside,
                    scale,
                    frame,
                    under: stills[m],
                };
                measured::find(c, self.kind(i), &of)
            })
            .collect::<Result<Vec<Option<Measured>>, PixlError>>()?;
        // The layers each node's picture lies under.
        let mut lies_under: Vec<Few<usize>> = vec![Few::new(); len];
        for (r, i) in order.iter().enumerate() {
            if layers(r) {
                for (_, m) in wired(i, &places[r]).filter(|(s, _)| s.port == 0) {
                    lies_under[m].push(r);
                }
            }
        }
        // Whether the cache's last render asked for node `n`. A render with
        // nothing layered or placed (a driver's) leaves what was remembered.
        let now: Keys = stills
            .iter()
            .enumerate()
            .filter(|&(n, _)| layers(n) || order[n].kind == "Place" || !lies_under[n].is_empty())
            .map(|(_, k)| *k)
            .collect();
        let before = cache
            .filter(|_| !now.is_empty())
            .map_or_else(Keys::default, |c| c.asked(now));
        let asked_before = |n: usize| stills.get(n).is_some_and(|k| before.contains(k));
        // A device output stays whole on the device, and a picture made there
        // that the host reads would come back whole each time: both are made as
        // asked.
        let mut as_asked = vec![false; len];
        for (k, &n) in wanted.iter().enumerate() {
            as_asked[n] |= on_gpu(n) || kept.get(k).copied().unwrap_or(false);
        }
        for (k, i) in order.iter().enumerate().filter(|(k, _)| !on_gpu(*k)) {
            for (_, n) in wired(i, &places[k]) {
                as_asked[n] |= on_gpu(n) && k != n;
            }
        }
        // A node is made whole, under a key no asked rectangle changes, where
        // `holds_whole`, when it is a source that reads its whole picture
        // anyway, or the picture under the first layer that changed since the
        // cache's last render, and then for as long as the cache holds it.
        let whole_of = |n: usize, asked: Rect| -> Option<NodeKey> {
            let (i, s, c, all) = (&order[n], &stood[n], cache?, ext[n]?);
            let source = i.op.brings() == Brings::Whole;
            // At a scale that makes a source larger than it is, the larger
            // picture is not kept: the one at its own size is, and what is
            // asked is made from that. Kept too, they push it out of the
            // cache at every zoom.
            if source
                && brought[n].is_some_and(|own| own.pixels() < all.pixels() && holds_whole(own))
            {
                return None;
            }
            if !source && lies_under[n].is_empty()
                || as_asked[n]
                || s.pinned.is_some()
                || !holds_whole(all)
            {
                return None;
            }
            let mut read = Vec::new();
            reads(n, &|m| stills[m], &mut read);
            let key = key_of(i, s, &read, Some(all), None);
            let beneath = || {
                c.get(&key).is_some()
                    || asked != all
                        && asked_before(n)
                        && lies_under[n].iter().any(|&r| !asked_before(r))
            };
            (source || beneath()).then_some(key)
        };
        let Planned {
            mut rect,
            part,
            whole,
            marked,
            cuts,
            needs,
            held,
        } = self.plan(&e, &known, roi, whole_of, &measured)?;
        // Before the rectangles are trimmed to what is drawn.
        if cache.is_some() {
            self.shape = Some(Arc::new(Shape {
                roi,
                limits: req.limits,
                ids: ids.clone(),
                places: places.clone(),
                wanted: wanted.clone(),
                outside: outside.clone(),
                pins: pins.iter().map(|p| p.as_ref().map(|p| p.1)).collect(),
                ext: ext.clone(),
                brought: e.brought.clone(),
                marked,
                cuts,
                rect: rect.clone(),
                needs,
                held,
            }));
        }
        // A picture kept whole is not cut to its ink: its readers are given
        // parts of it.
        for (ink, key) in trim.iter_mut().zip(&whole) {
            if key.is_some() {
                *ink = None;
            }
        }

        // Every node's key, which follows from the graph alone, and what the
        // cache holds under it; then, from the wanted outputs back, the nodes
        // whose value something still has to read.
        let mut keys: Vec<NodeKey> = Vec::with_capacity(len);
        // At a proxy scale, the key of a source's picture at its own size:
        // the one a full-size render gives it made whole.
        let mut full_keys: Vec<Option<NodeKey>> = Vec::with_capacity(len);
        for (n, i) in order.iter().enumerate() {
            let s = &stood[n];
            reads(n, &|m| keys[m], &mut read);
            let inked = trim[n].map(|_| round[n]);
            let on = |m: usize| had[m].is_some_and(|k| k.key == keys[m]);
            let key = match (&s.pinned, whole[n]) {
                (Some((_, k)), _) => *k,
                (None, Some(k)) => k,
                (None, None)
                    if had[n].is_some_and(|k| (k.rect, k.inked) == (rect[n], inked))
                        && wired(i, &places[n]).all(|(_, m)| on(m)) =>
                {
                    had[n].map_or(stills[n], |k| k.key)
                }
                // With no rectangle, and inputs that are their still keys, the
                // key is the still one: hashed once.
                (None, None) => match stills.get(n) {
                    Some(&still)
                        if rect[n].is_none()
                            && trim[n].is_none()
                            && wired(i, &places[n]).all(|(_, m)| keys[m] == stills[m]) =>
                    {
                        still
                    }
                    Some(_) | None => key_of(i, s, &read, rect[n], inked),
                },
            };
            let full = brought[n]
                .filter(|&all| {
                    s.pinned.is_none() && i.op.brings() == Brings::Whole && holds_whole(all)
                })
                .map(|all| {
                    // At its own size a lifted one is the CPU's.
                    let reduced = s.device_id & FastPath::ReducedStills.bit();
                    let device = if lifted[n] { reduced } else { s.device_id };
                    let full = Rational::raw(1, 1);
                    key_on(device, i, s, &read, Some(all), full, None)
                });
            // Not where a pin is in them, nor a key made whole.
            let kept_of = stills.get(n).copied();
            let kept_of = kept_of.filter(|_| whole[n].is_none() && s.pinned.is_none());
            self.keyed[ids[n]] = kept_of.map(|still| Keyed {
                varies: s.varies,
                scales: s.scales,
                device_id: s.device_id,
                still,
                rect: rect[n],
                inked,
                key,
                bare: s.outside.is_empty(),
            });
            keys.push(key);
            full_keys.push(full);
        }
        // What the cache holds under each, read under one lock; else the pin.
        let mut hits = match cache {
            Some(c) => c.get_all(&keys),
            None => vec![None; len],
        };
        for (hit, s) in hits.iter_mut().zip(&stood) {
            if hit.is_none() {
                *hit = s.pinned.map(|(v, _)| {
                    let said = Said {
                        detail: None,
                        parity: ParityClass::Exact,
                    };
                    (Slot::Host(v.clone()), Verdict::Passed, said)
                });
            }
        }
        // One picture left on the device with every node under it true of a
        // region, on the session's exact path: a scroll of it starts from the
        // last view (`moved`), and this one is left for the next.
        // An edit of it does too, by this render's plan kept beside it.
        let view = match (cache, target, wanted.as_slice(), kept) {
            (Some(_), Some(t), &[n], &[true]) if !matches!(self.viewing, Viewing::Strip) => {
                let exact = order.iter().zip(&stood).all(|(i, s)| {
                    i.op.exact() && s.pinned.is_none() && [0, t.session.id].contains(&s.device_id)
                });
                let picture = order[n].op.output() == ValueType::Image && on_gpu(n);
                (exact && picture).then(|| {
                    let shape = (len <= moved::EDIT_NODES).then_some(self.shape.as_ref());
                    let last = shape.flatten().map(|shape| moved::Last {
                        side: changed::Side::of(
                            self.g.graph,
                            order,
                            places,
                            ext,
                            &shape.marked,
                            &unseen,
                            |k| (stood[k].outside.to_vec(), stills.get(k).copied()),
                            |s| s.param.as_ref().map(|d| d.key),
                        ),
                        root: n,
                        when: (req.at, req.span, req.scale),
                    });
                    let view = moved::View {
                        at: NodeKey::view(order[n].at.0, t.session.id),
                        of: stills[n],
                        output: keys[n],
                        last,
                    };
                    (Arc::new(view), n, t)
                })
            }
            _ => None,
        };
        // A host's view: what of its window differs from what it shows is
        // rendered, part by part; all of it goes on as any render does.
        if let Viewing::Host(host) = &mut self.viewing
            && !kept.is_empty()
        {
            let next = view.as_ref().zip(req.roi).map(|((view, ..), window)| Held {
                view: view.clone(),
                window,
            });
            let was = std::mem::replace(&mut host.held, next);
            let drawn = match (&was, &host.held) {
                (Some(was), Some(next)) => next.since(was, req, |k, port, dirt| {
                    changed::spread(&order[k], &known[k], ext[k], req, port, dirt)
                }),
                (None, _) | (_, None) => Redrawn::Whole,
            };
            host.drawn = match drawn {
                Redrawn::Same => Redrawn::Same,
                // Noise is of the corner of what is written: no part alike.
                _ if host.dithers => Redrawn::Whole,
                drawn => drawn,
            };
            if let (Some((view, n, _)), Some(window)) = (&view, req.roi)
                && let Some(asked) = rect[*n]
                && (host.drawn != Redrawn::Whole || asked.is_empty())
            {
                let parts = host.drawn.parts(window).into_iter();
                let parts: Vec<Rect> = parts.map(|p| p.intersect(asked)).collect();
                let made = self.strips(targets, kept, &parts)?;
                return Ok(made
                    .into_iter()
                    .map(|(r, parity)| Done {
                        slot: Slot::Device(r),
                        key: view.output,
                        varies: stood[*n].varies,
                        scales: stood[*n].scales,
                        said: Said {
                            detail: None,
                            parity,
                        },
                        lasts: false,
                    })
                    .collect());
            }
        }
        if matches!(self.viewing, Viewing::Cache)
            && let (Some((view, n, t)), Some(c)) = (&view, cache)
            && hits[*n].is_none()
            && let Some(asked) = rect[*n]
            && let Some(start) = view.start(c, &t.session, asked, req, |k, port, dirt| {
                changed::spread(&order[k], &known[k], ext[k], req, port, dirt)
            })
        {
            let of = &order[*n];
            let (slot, said) = self.moved(targets, kept, (of.at, of.kind), (asked, c), start)?;
            c.put(view.output, &slot, Verdict::Passed, said.clone());
            view.clone().leave(c);
            return Ok(vec![Done {
                slot,
                key: view.output,
                varies: stood[*n].varies,
                scales: stood[*n].scales,
                said,
                lasts: false,
            }]);
        }
        // Whose value is still read, from the wanted outputs back. A composite
        // that is made, and whose `over` hides its `under`
        // (`Composite::covers`), does not read it: what lies only under it is
        // not made. What each node states of its picture (`Op::states`) is
        // asked for only here, for such a composite, once a node.
        let mut uses = vec![0usize; len];
        // Of those, the readers that take only where the picture lies.
        let mut looks = vec![0usize; len];
        // The same as (reader, its port).
        let mut looking: HashSet<(usize, usize)> = HashSet::new();
        for &n in wanted {
            uses[n] += 1;
        }
        let mut reader = vec![None; len];
        let mut hides = vec![false; len];
        // Each node as it is made, and the places it reads: a composite that
        // hides its `under` is seen without it.
        let mut seen: Vec<Seen> = order
            .iter()
            .enumerate()
            .map(|(n, i)| Seen {
                i: i.clone(),
                of: Cow::Borrowed(&places[n]),
                known: Cow::Borrowed(&known[n]),
            })
            .collect();
        let mut stated: Vec<Option<Option<Stated>>> = vec![None; len];
        for n in (0..len).rev() {
            if uses[n] == 0 || hits[n].is_some() {
                continue;
            }
            let i = &order[n];
            let port = |p: usize| wired(i, &places[n]).find(|(s, _)| s.port == p).map(|r| r.1);
            if let NodeKind::Composite(c) = self.kind(i)
                && c.plain()
                && let (Some(asked), Some(under), Some(over), None) = (
                    rect[n],
                    port(composite::UNDER),
                    port(composite::OVER),
                    port(composite::MASK),
                )
            {
                let cx_of = |m: usize| plan_cx(order[m].at.1, &known[m], ext[m], req);
                // `over` first: unless it is opaque over all that is asked,
                // nothing under it is asked what it states.
                for root in [over, under] {
                    // Inputs first, off a work stack: a chain of layers is as
                    // long as the caller likes.
                    let mut stack = vec![root];
                    while let Some(&m) = stack.last() {
                        let unasked: Vec<usize> = wired(&order[m], &places[m])
                            .map(|r| r.1)
                            .filter(|&k| stated[k].is_none())
                            .collect();
                        if stated[m].is_none() && !unasked.is_empty() {
                            stack.extend(unasked);
                            continue;
                        }
                        if stated[m].is_none() {
                            let of: Vec<Option<Stated>> =
                                places[m].iter().map(|k| stated[(*k)?].flatten()).collect();
                            // A pinned value is the caller's, whatever the
                            // node would state.
                            stated[m] = Some(match stood[m].pinned {
                                Some(_) => None,
                                None => order[m].op.states(&cx_of(m), &of),
                            });
                        }
                        stack.pop();
                    }
                    let opaque = stated[over].flatten().map(|o| o.opaque);
                    if opaque.is_none_or(|o| o.intersect(asked) != asked) {
                        break;
                    }
                }
                let of: Vec<Option<Stated>> =
                    places[n].iter().map(|k| stated[(*k)?].flatten()).collect();
                hides[n] = c.covers(&cx_of(n), &of, asked);
            }
            if hides[n] {
                let mut over = Inst::clone(i);
                Arc::make_mut(&mut over.facts)
                    .srcs
                    .retain(|s| s.port != composite::UNDER);
                let left = i.srcs.iter().zip(&places[n]);
                let left = left.filter(|(s, _)| s.port != composite::UNDER);
                seen[n].of = Cow::Owned(left.map(|r| *r.1).collect());
                let left = known[n].iter().filter(|k| k.port != composite::UNDER);
                seen[n].known = Cow::Owned(left.copied().collect());
                seen[n].i = over;
            }
            let Seen { i, of, known } = &seen[n];
            let cx = plan_cx(i.at.1, known, ext[n], req);
            for (s, m) in wired(i, of) {
                uses[m] += 1;
                match i.op.reads_no_sample(s.port, &cx) {
                    true => {
                        looks[m] += 1;
                        looking.insert((n, s.port));
                    }
                    false => reader[m] = Some(n),
                }
            }
        }
        // A region names the nodes it stands on that measure what they see:
        // walked back from the outputs over the edges as they are made, and
        // past no pinned node, whose value is the caller's.
        if roi.is_some() {
            let mut on = vec![false; len];
            for &n in wanted {
                on[n] = true;
            }
            let mut inexact = Vec::new();
            for n in (0..len).rev() {
                let Seen { i, of, .. } = &seen[n];
                if !on[n] || stood[n].pinned.is_some() {
                    continue;
                }
                if !i.op.exact() && !inexact.contains(&i.at.0) {
                    inexact.push(i.at.0);
                }
                for (_, m) in wired(i, of) {
                    on[m] = true;
                }
            }
            inexact.reverse();
            self.region = Some(RegionReport { inexact });
        }
        // A grade read by one other grade alone, both on the device over one
        // rectangle: the reader works on its picture (`GpuWork::graded`).
        let passes: Vec<bool> = (0..len)
            .map(|n| {
                let grades_here = |k: usize| {
                    grades(order[k].kind)
                        && req
                            .placement
                            .of(order[k].at.0, order[k].kind, order[k].op.output())
                            == NodeDevice::Gpu
                };
                uses[n] == 1
                    && whole[n].is_none()
                    && reader[n].is_some_and(|r| {
                        grades_here(n) && grades_here(r) && rect[n].is_some() && rect[n] == rect[r]
                    })
            })
            .collect();
        // A link of a stack: a layer whose samples one other alone reads,
        // as what that one lies on, both made on one device. Its reader, by
        // place. (A mask whose shape only stands on it reads none.)
        let link: Vec<Option<usize>> = (0..len)
            .map(|n| {
                let on = |k: usize| {
                    req.placement
                        .of(order[k].at.0, order[k].kind, order[k].op.output())
                };
                reader[n].filter(|&r| {
                    uses[n] == 1 + looks[n]
                        && hits[n].is_none()
                        && whole[n].is_none()
                        && layers(n)
                        && lies_under[n].contains(&r)
                        && on(n) == on(r)
                })
            })
            .collect();
        // A link is a step of a stack of layers, drawn over by the next. None
        // is kept, but the one under the first layer that changed since the
        // cache's last render (made whole above, where the cache has room).
        let step_of_a_stack: Vec<bool> = (0..len)
            .map(|n| link[n].is_some_and(|r| !asked_before(n) || asked_before(r)))
            .collect();
        // Which nodes' outputs are CHECKed on the device as they are made, with
        // or without a cache: every node when validation is on; otherwise only a
        // wanted output, or one a CPU node reads back (that node's `host` then
        // runs the checks so far, and the render's end runs the wanted ones). A
        // value kept unchecked is checked by the first render that reads it.
        let checks: Vec<bool> = if validation_on() {
            vec![true; len]
        } else {
            let mut check = vec![false; len];
            for &n in wanted {
                check[n] = true;
            }
            for (k, consumer) in order.iter().enumerate() {
                // An encoder's frame is bytes: the picture it is made of is
                // checked in its place.
                if !on_gpu(k) || consumer.op.output() == ValueType::Encoded {
                    for (_, n) in wired(consumer, &places[k]) {
                        check[n] = true;
                    }
                }
            }
            check
        };
        // What a composite may draw from paths' words in place of a picture
        // or a mask, by node (`Drawn::Paths`). `paints`: the paths a picture
        // is, bottom first, each laid Normal at opacity 1 on the one before (a
        // drawable node itself, or a group of them). `outlines`: the paths a
        // coverage plane multiplies, in order (one path's alpha, and such
        // planes intersected).
        let port_of = |n: usize, p: usize| -> Option<usize> {
            let Seen { i, of, .. } = &seen[n];
            wired(i, of).find(|(s, _)| s.port == p).map(|r| r.1)
        };
        let drawable = |n: usize| hits[n].is_none() && on_gpu(n) && !validation_on();
        // The CPU folds such layers too (`folded`), with lists of its own
        // nodes: no node draws from one of the other device.
        let on_cpu = |n: usize| hits[n].is_none() && !on_gpu(n);
        let listed = |n: usize| drawable(n) || on_cpu(n);
        let near = |n: usize, p: usize| port_of(n, p).filter(|&k| on_gpu(k) == on_gpu(n));
        let mut paints: Vec<Few<usize>> = vec![Few::new(); len];
        let mut outlines: Vec<Few<usize>> = vec![Few::new(); len];
        for n in 0..len {
            if !listed(n) {
                continue;
            }
            let kind = self.kind(&seen[n].i);
            if draws_path(kind) {
                paints[n] = Few::from_iter([n]);
            } else if let NodeKind::Composite(c) = kind {
                if let (true, Some(under), Some(over), None) = (
                    c.plain(),
                    near(n, composite::UNDER),
                    near(n, composite::OVER),
                    port_of(n, composite::MASK),
                ) && !paints[under].is_empty()
                    && paints[over].len() == 1
                    && paints[under].len() < RUN_LAYERS
                    && uses[under] == 1
                    && uses[over] == 1
                {
                    paints[n] = both(&paints[under], &paints[over]);
                }
            } else if let NodeKind::AlphaToPlane(_) = kind {
                let Some(mut from) = near(n, 0) else {
                    continue;
                };
                // A layer alone over nothing has its own alpha.
                if let NodeKind::Composite(c) = self.kind(&seen[from].i)
                    && c.plain()
                    && listed(from)
                    && port_of(from, composite::MASK).is_none()
                    && let Some(under) = port_of(from, composite::UNDER)
                    && let NodeKind::Solid(nothing) = self.kind(&seen[under].i)
                    && nothing.alpha == 0.0
                    && let Some(over) = near(from, composite::OVER)
                {
                    from = over;
                }
                // A path's alpha is its coverage; a ramp's is its stops', and
                // a gradient over the canvas has none.
                if paints[from].as_slice() == [from]
                    && matches!(
                        self.kind(&seen[from].i),
                        NodeKind::VectorFill(_) | NodeKind::VectorStroke(_)
                    )
                {
                    outlines[n] = Few::from_iter([from]);
                }
            } else if let NodeKind::PlaneCombine(c) = kind
                && c.mode == MaskMode::Intersect
                && let (Some(base), Some(layer)) = (near(n, 0), near(n, 1))
                && !outlines[base].is_empty()
                // Left-deep only: the order the plane multiplies in.
                && outlines[layer].len() == 1
                && outlines[base].len() < RUN_LAYERS
            {
                outlines[n] = both(&outlines[base], &outlines[layer]);
            }
        }
        // A composite that draws its `over`, and what its mask lets through,
        // from those words.
        let absorbs: Vec<bool> = (0..len)
            .map(|n| {
                drawable(n)
                    && matches!(self.kind(&seen[n].i), NodeKind::Composite(_))
                    && port_of(n, composite::UNDER).is_some()
                    && near(n, composite::OVER)
                        .is_some_and(|o| uses[o] == 1 && !paints[o].is_empty())
                    && port_of(n, composite::MASK)
                        .is_none_or(|m| on_gpu(m) && !outlines[m].is_empty())
            })
            .collect();
        // What the CPU may lay on its chain's canvas (`folded`).
        let folds: Vec<bool> = (0..len)
            .map(|n| {
                let kind = self.kind(&seen[n].i);
                on_cpu(n) && matches!(kind, NodeKind::Composite(_) | NodeKind::Shapes(_))
            })
            .collect();
        // The composites whose `over` is a fill, a stroke or a ramp that
        // nothing else reads: laid from its payload, with no picture of it.
        let drawn_over: Vec<bool> = (0..len)
            .map(|n| {
                folds[n]
                    && matches!(self.kind(&seen[n].i), NodeKind::Composite(_))
                    && near(n, composite::OVER).is_some_and(|o| {
                        let kind = self.kind(&seen[o].i);
                        let path =
                            matches!(kind, NodeKind::VectorFill(_) | NodeKind::VectorStroke(_))
                                && paints[o].as_slice() == [o];
                        on_cpu(o)
                            && uses[o] == 1
                            && whole[o].is_none()
                            && (path || matches!(kind, NodeKind::RampFill(_)))
                    })
            })
            .collect();
        // Of those, the ones whose mask is paths' coverage.
        let clipped: Vec<bool> = (0..len)
            .map(|n| {
                drawn_over[n] && near(n, composite::MASK).is_some_and(|m| !outlines[m].is_empty())
            })
            .collect();
        // The layers laid by the one over them: made from payloads alone, and
        // a step of a stack, which is no value to keep.
        let joined: Vec<bool> = (0..len)
            .map(|n| {
                let payloads = matches!(self.kind(&seen[n].i), NodeKind::Shapes(_))
                    || drawn_over[n] && (clipped[n] || port_of(n, composite::MASK).is_none());
                folds[n]
                    && payloads
                    && step_of_a_stack[n]
                    && uses[n] == 1
                    && reader[n].is_some_and(|r| folds[r])
            })
            .collect();
        // A raster no reader needs as a picture is not made, nor what only it
        // reads.
        let mut held = vec![false; len];
        for &n in wanted {
            held[n] = true;
        }
        let mut unmade = vec![false; len];
        for n in (0..len).rev() {
            if uses[n] == 0 || hits[n].is_some() {
                continue;
            }
            let Seen { i, of, .. } = &seen[n];
            let raster = matches!(i.op.output(), ValueType::Image | ValueType::Plane);
            unmade[n] = !held[n] && raster && listed(n);
            for (s, m) in wired(i, of) {
                let from_words = absorbs[n]
                    && (s.port == composite::OVER || s.port == composite::MASK)
                    || drawn_over[n] && s.port == composite::OVER
                    || clipped[n] && s.port == composite::MASK;
                // On the device a shape needs only where its frame lies.
                let stands = drawable(n) && looking.contains(&(n, s.port));
                // Only a reader on a node's own device leaves it unmade.
                held[m] |= !(on_gpu(n) == on_gpu(m) && (unmade[n] || from_words || stands));
            }
        }
        // The path nodes whose outlines a folded composite will read, and the
        // ramps whose rows it will, and those once their turn has come.
        let mut traces = vec![false; len];
        let mut ramped = vec![false; len];
        for n in (0..len).filter(|&n| drawn_over[n] && !unmade[n] && uses[n] > 0) {
            if let Some(o) = port_of(n, composite::OVER) {
                if let NodeKind::RampFill(_) = self.kind(&seen[o].i) {
                    ramped[o] = true;
                } else {
                    traces[o] = true;
                }
            }
            if let Some(m) = port_of(n, composite::MASK).filter(|_| clipped[n]) {
                for &p in &outlines[m] {
                    traces[p] = true;
                }
            }
        }
        let mut traced: Vec<Option<Arc<Geometry>>> = vec![None; len];
        let mut ramps: Vec<Option<[[f64; 3]; 2]>> = vec![None; len];
        // The paths whose words a composite that is made will draw from.
        let mut leaf = vec![false; len];
        for n in 0..len {
            if !absorbs[n] || unmade[n] || uses[n] == 0 {
                continue;
            }
            let over = port_of(n, composite::OVER).map(|o| &paints[o]);
            let mask = port_of(n, composite::MASK).map(|m| &outlines[m]);
            for &p in over.into_iter().chain(mask).flatten() {
                leaf[p] = true;
            }
        }
        // A `Place` that only a `Composite` reads, as what it lays on a
        // picture, is not made by itself either: that composite draws it as it
        // lays it (`gpu::kernels::laid`). Only where it moved: one the cache's
        // last render asked for is made, and kept.
        let mut stamps: Vec<Option<Stamp>> = Vec::with_capacity(len);
        for (n, i) in order.iter().enumerate() {
            let lays = |r: usize| {
                let Seen { i, of, .. } = &seen[r];
                let port = |p: usize| i.srcs.iter().zip(of.iter()).find(|(s, _)| s.port == p);
                stacks(r) && port(0).is_some() && port(1).is_some_and(|(_, m)| *m == Some(n))
            };
            let alone = hits[n].is_none() && uses[n] == 1 && !validation_on();
            let read = reader[n].filter(|&r| alone && on_gpu(n) && on_gpu(r) && lays(r));
            let moved = !asked_before(n);
            stamps.push(
                if let (NodeKind::Place(p), Some(_), Some(rect), true) =
                    (self.kind(i), read, rect[n], moved)
                {
                    let cx = plan_cx(i.at.1, &known[n], ext[n], req);
                    let map = p.map(&cx).map_err(|e| under(e, &node_field(i.at.0)))?;
                    (!map.is_identity() && inv3(&map.h).is_some()).then_some(Stamp {
                        map,
                        resampler: p.resampler,
                        rect,
                    })
                } else {
                    None
                },
            );
        }
        // A `Still` that one `Place` alone reads, both on the CPU, is not made:
        // the place converts its codes a row at a time (`Place::read_rows`).
        // Nor is it kept then: the codes are the caller's already, and the
        // picture is 16 bytes a pixel. One the cache holds, one pinned, an
        // output and one brought to a proxy's scale are pictures as ever.
        let mut coded: Vec<Option<Coded>> = std::iter::repeat_with(|| None).take(len).collect();
        for r in 0..len {
            let NodeKind::Place(p) = self.kind(&seen[r].i) else {
                continue;
            };
            let runs = on_cpu(r) && !unmade[r] && uses[r] > 0;
            let Some(n) = port_of(r, place::IMAGE).filter(|_| runs) else {
                continue;
            };
            let NodeKind::Still(still) = self.kind(&seen[n].i) else {
                continue;
            };
            let alone = on_cpu(n) && uses[n] == 1 && reader[n] == Some(r) && brought[n].is_none();
            let cx = plan_cx(order[r].at.1, &known[r], ext[r], req);
            let window = part[n].or(rect[n]);
            let Some(window) = window.filter(|w| alone && !w.is_empty()) else {
                continue;
            };
            if p.by_rows(&cx).is_some() {
                let field = node_field(order[n].at.0);
                coded[n] = still.coded(res, window, field, req.threads.workers(), cache)?;
                unmade[n] = coded[n].is_some();
            }
        }
        // Of each node, the opaque colour it is where it is not made: a
        // `Solid` that one node alone reads, as what it lays on, whose run then
        // starts from the colour.
        let mut flat: Vec<Option<[f32; 3]>> = vec![None; len];
        // Of each node, the colour a scene's render lays itself on, in place
        // of the composite that alone reads it.
        let mut laid_on: Vec<Option<SceneGround>> = vec![None; len];
        // Each leaf's words, once its turn has come.
        let mut inks: Vec<Option<Inked>> = vec![None; len];
        // Those words before that: filed, or found in the cache, side by side,
        // with their refusals, for its turn to take; each under the key of its
        // node at no scale or rectangle and of its tiles, so that a zoom
        // inside an octave and a pan find them.
        type Words = Result<(NodeKey, PathInk, Arc<Filed>), PixlError>;
        let mut words: Vec<Option<Words>> = std::iter::repeat_with(|| None).take(len).collect();
        // The device's executor, when the placement names one and a value read
        // here is made or lies there (a parameter's own render needs none): its
        // counters, one pair a node.
        let there_now = |k: usize| {
            on_gpu(k)
                || match &hits[k] {
                    Some((Slot::Device(_) | Slot::Both(..), ..)) => true,
                    Some((Slot::Host(_), ..)) | None => false,
                }
        };
        let mut exec = match target.filter(|_| (0..len).any(|k| uses[k] > 0 && there_now(k))) {
            Some(t) => Some(Exec::new(
                &t.session,
                checks.clone(),
                req.cache.clone(),
                req.threads.clone(),
                self.cancel,
            )?),
            None => None,
        };
        // Device values for the cache, held back until the checks and counts
        // that can refuse them have been read; only as many as its budget
        // keeps.
        let mut unchecked: VecDeque<(NodeKey, Slot, Verdict, Said)> = VecDeque::new();
        let mut unchecked_bytes = 0;
        // Cached device values checked in this render, marked once it passes.
        let mut passing: Vec<(NodeKey, Resident)> = Vec::new();
        self.cancel.plan(len as u64);
        let threads = &req.threads;
        let mut vals: Vec<Option<Done>> = vec![None; len];
        // Each node's place in the reports, for the lines only the device's
        // counts can word (`Exec::details`).
        let mut reported: Vec<Option<usize>> = vec![None; len];
        self.reports.reserve(len);
        // The run's order: what makes an outline, and what only that needs,
        // before any picture. None of it reads one, so the order stays
        // topological, and every outline is there to lay the pictures by.
        let mut plain: Vec<bool> = Vec::with_capacity(len);
        for Seen { i, of, .. } in &seen {
            let raster = matches!(i.op.output(), ValueType::Image | ValueType::Plane);
            plain.push(!raster && wired(i, of).all(|(_, m)| plain[m]));
        }
        let mut early = vec![false; len];
        for n in (0..len).rev() {
            let Seen { i, of, .. } = &seen[n];
            early[n] |= plain[n] && i.op.output() == ValueType::Geometry;
            if early[n] {
                for (_, m) in wired(i, of) {
                    early[m] = true;
                }
            }
        }
        let mut visit: Vec<usize> = (0..len).collect();
        visit.sort_by_key(|&n| !early[n]);
        let first_picture = early.iter().filter(|e| **e).count();
        for (turn, n) in visit.into_iter().enumerate() {
            if turn == first_picture {
                // The outlines the pictures are laid and drawn by, flattened
                // side by side.
                let paths: Vec<&Geometry> = (0..len)
                    .filter(|&m| hits[m].is_none() && (trim[m].is_some() || leaf[m]))
                    .filter_map(|m| {
                        let Seen { i, of, .. } = &seen[m];
                        let from = wired(i, of).next()?.1;
                        match vals[from].as_ref()?.host() {
                            Some(Value::Geometry(path)) => Some(&**path),
                            Some(_) | None => None,
                        }
                    })
                    .filter(|path| !path.outlined())
                    .collect();
                let knots = |path: &&Geometry| -> usize {
                    path.subpaths.iter().map(|s| s.knots.len()).sum()
                };
                let work = paths.iter().map(knots).sum();
                par::map_shared(&paths, work, LEAF_KNOTS, threads, |path, _: &mut (), _| {
                    path.outline();
                });
                // Where every picture lies, forward, now its outlines are
                // made: what `marked` is at plan time from the stated knots.
                let mut lie: Vec<Option<Rect>> = Vec::with_capacity(len);
                for (m, Seen { i, of, known }) in seen.iter().enumerate() {
                    if let Some((slot, ..)) = &hits[m] {
                        lie.push(slot.rect());
                        continue;
                    }
                    if let (Some(ink), Some(planned)) = (trim[m], rect[m]) {
                        let read = || wired(i, of);
                        let path = |how: ([u32; 2], f64, bool)| -> Option<Rect> {
                            let from = read().next()?.1;
                            match vals[from].as_ref()?.host() {
                                Some(Value::Geometry(path)) => {
                                    let boxes = path.outline().iter().map(|f| f.bounds);
                                    path_ink(boxes, path.inverted, how, scale)
                                }
                                Some(_) | None => None,
                            }
                        };
                        let on = |port: usize| -> Option<Rect> {
                            let edges = read().filter(|(s, _)| s.port == port);
                            edges
                                // A stamp holds its source: it marks where it
                                // is drawn.
                                .map(|(_, k)| match &stamps[k] {
                                    Some(s) => Some(s.rect),
                                    None => lie[k],
                                })
                                .reduce(|a, b| Some(a?.union(b?)))
                                .flatten()
                        };
                        let moved = |from| i.op.moved(from, &plan_cx(i.at.1, known, ext[m], req));
                        let marked = lies(ink, path, on, moved);
                        rect[m] = Some(
                            marked.map_or(planned, |x| part_or_pixel(x.grow(round[m]), planned)),
                        );
                    }
                    lie.push(rect[m]);
                }
                // On the device a stack's picture has from its first step the
                // size it ends at: each step then draws on the one before,
                // with no copy. The CPU makes each step anew, no larger than
                // it must be.
                for m in (0..len).rev() {
                    if let Some(r) = link[m].filter(|_| on_gpu(m)) {
                        rect[m] = rect[r];
                    }
                }
                // The grounds, now every rectangle is the one its node is
                // made on.
                for r in 0..len {
                    let lays = matches!(
                        self.kind(&seen[r].i),
                        NodeKind::Composite(_)
                            | NodeKind::Sprites(_)
                            | NodeKind::Boxes(_)
                            | NodeKind::Shapes(_)
                    );
                    // The picture under is each one's first port.
                    let Some(s) = port_of(r, composite::UNDER).filter(|_| lays) else {
                        continue;
                    };
                    let NodeKind::Solid(solid) = self.kind(&seen[s].i) else {
                        continue;
                    };
                    // It must be under all that its reader is made on, and
                    // nothing else may want its picture: an output is a second
                    // use, a pin a hit, and one kept whole is the cache's.
                    let on_device = |k: usize| hits[k].is_none() && on_gpu(k);
                    if solid.alpha == 1.0
                        && on_device(r)
                        && on_device(s)
                        && !validation_on()
                        && !unmade[r]
                        && uses[r] > 0
                        && uses[s] == 1
                        && whole[s].is_none()
                        && ext[s]
                            .zip(rect[r])
                            .is_some_and(|(e, out)| e.intersect(out) == out)
                    {
                        flat[s] = Some(solid.rgb);
                        unmade[s] = true;
                        // A scene that changed, laid on that colour by a plain
                        // composite and read by nothing else, is laid by its
                        // own last dispatch.
                        if let NodeKind::Composite(c) = self.kind(&seen[r].i)
                            && c.blend == Blend::NORMAL
                            && port_of(r, composite::MASK).is_none()
                            && let Some(o) = port_of(r, composite::OVER)
                            && let NodeKind::SceneRender(scene) = self.kind(&seen[o].i)
                            && on_device(o)
                            && uses[o] == 1
                            && !asked_before(o)
                            && whole[o].is_none()
                            && part[o].is_none()
                            && stood[o].pinned.is_none()
                            && rect[o] == rect[r]
                            && let Ok(colour) =
                                composite::joined_colour(Some(solid.colour), scene.colour)
                        {
                            laid_on[o] = Some(SceneGround {
                                under: solid.rgb,
                                opacity: c.opacity,
                                colour,
                            });
                        }
                    }
                }
                // Every leaf's words, now its rectangle and its outline are
                // known: filed where the cache does not hold them, side by
                // side, and each one's header.
                let drawn: Vec<(usize, Rect)> = (0..len)
                    .filter(|&m| leaf[m] && uses[m] > 0)
                    .filter_map(|m| Some((m, rect[m]?)))
                    .collect();
                let mut read_by = Rows::with_rows(drawn.len());
                for &(m, _) in &drawn {
                    let Seen { of, known, .. } = &seen[m];
                    read_by
                        .flat
                        .extend(known.iter().zip(of.iter()).map(|(k, from)| {
                            let value = from.and_then(|k| vals[k].as_ref()).and_then(Done::host);
                            PlanIn {
                                value: value.or(k.value),
                                ..*k
                            }
                        }));
                    read_by.end();
                }
                let (mut of_job, mut jobs) = (Vec::new(), Vec::new());
                for (k, &(m, out)) in drawn.iter().enumerate() {
                    let Seen { i, .. } = &seen[m];
                    let pcx = plan_cx(i.at.1, &read_by[k], ext[m], req);
                    reads(m, &|k| keys[k], &mut read);
                    let (s, full) = (&stood[m], Rational::raw(1, 1));
                    let path = key_on(s.device_id, i, s, &read, None, full, None);
                    let job = InkJob::of(self.kind(i), &pcx, out, node_field(i.at.0));
                    match job.and_then(|job| Ok((job.grid()?, job))) {
                        Ok((grid, job)) => {
                            let (key, held) = match cache {
                                Some(c) => held_words(c, path, grid),
                                None => (Grid::key(path, grid), None),
                            };
                            of_job.push((m, key));
                            jobs.push((job, held));
                        }
                        Err(e) => words[m] = Some(Err(e)),
                    }
                }
                let work = jobs
                    .iter()
                    .filter(|(_, held)| held.is_none())
                    .map(|(job, _)| job.knots())
                    .sum();
                let cancel = self.cancel;
                let made = par::map_shared(
                    &jobs,
                    work,
                    LEAF_KNOTS,
                    threads,
                    |(job, held), scratch, within| {
                        let filed = match held {
                            Some(filed) => filed.clone(),
                            None => Arc::new(job.file(within, cancel, scratch)?),
                        };
                        Ok::<_, PixlError>((job.ink(&filed)?, filed))
                    },
                );
                for ((m, key), made) in of_job.into_iter().zip(made) {
                    words[m] = Some(made.map(|(ink, filed)| (key, ink, filed)));
                }
            }
            let Seen { i, of, known } = &seen[n];
            let (uid, t) = i.at;
            // Written only where something reads it.
            let field = LazyCell::new(|| node_field(uid));
            if self.cancel.requested() {
                self.cancel.check(&field)?;
            }
            let started = Instant::now();
            let device = req.placement.of(uid, i.kind, i.op.output());
            let (key, varies, scales) = (keys[n], stood[n].varies, stood[n].scales);
            let hit = hits[n].take();
            let cache_hit = hit.is_some();
            let mut detail: Option<Cow<'static, str>> = None;
            let mut parity = ParityClass::Exact;
            // A source to be made at a proxy scale, whose picture at its own
            // size is kept: only the resize runs.
            let full = full_keys[n]
                .filter(|_| hit.is_none() && uses[n] > 0)
                .and_then(|k| Some((k, cache?.get(&k)?)));
            // What is read from the cache, checked before its first reader's
            // work is recorded: the node's own output, or that picture.
            let from_cache = match &hit {
                Some(h) => (uses[n] > 0).then_some((key, h)),
                None => full.as_ref().map(|(k, f)| (*k, f)),
            };
            if full.is_some() {
                detail = Some("from the picture kept at its own size".into());
            }
            if let Some((k, (slot, Verdict::Due, _))) = from_cache {
                let (Slot::Device(r) | Slot::Both(_, r), Some(x)) = (slot, exec.as_mut()) else {
                    return Err(PixlError::invariant(
                        &field,
                        "an unchecked value with no device",
                    ));
                };
                x.check((n, uid), r, &field)?;
                let samples = r.shape.layout.samples(r.pixels());
                self.checks.device(&field, samples as usize, started);
                passing.push((k, r.clone()));
            }
            let (slot, said) = match (hit, uses[n]) {
                // Nothing reads it: neither made nor, unless the cache has
                // it, reported.
                (None, 0) => {
                    self.cancel.step();
                    continue;
                }
                (Some((slot, _, said)), _) => {
                    if trim[n].is_some() {
                        rect[n] = slot.rect();
                    }
                    (slot, said)
                }
                (None, _) => {
                    if traces[n]
                        && let Some(from) = wired(i, of).next().map(|r| r.1)
                        && let Some(Value::Geometry(path)) =
                            vals[from].as_ref().and_then(Done::host)
                    {
                        traced[n] = Some(path.clone());
                    }
                    // Each raster input moved to where this node runs (a
                    // transfer only for a value not there yet, kept beside
                    // the cached value so no later render repeats it).
                    for (s, m) in wired(i, of) {
                        let Some(d) = vals[m].as_mut() else {
                            return Err(PixlError::invariant(
                                &field,
                                "an input was dropped before its use",
                            ));
                        };
                        match (device, exec.as_mut()) {
                            // A picture the node only carries stays where it
                            // lies (`cuts`, below).
                            (NodeDevice::Cpu, Some(_)) if carried(n, s.port) => {}
                            (NodeDevice::Cpu, Some(x)) => {
                                x.host(order[m].at.0, &mut d.slot)?;
                            }
                            (NodeDevice::Gpu, Some(x)) => {
                                // Only raster values have a device form; a
                                // geometry, scalar or transform stays on the
                                // CPU for the packer.
                                if matches!(d.ty(), ValueType::Image | ValueType::Plane) {
                                    let moved = x.transfers.len();
                                    x.resident(order[m].at.0, &mut d.slot)?;
                                    if let Some(c) = cache.filter(|_| x.transfers.len() > moved) {
                                        // Only a value from the host moves.
                                        c.put(d.key, &d.slot, Verdict::Passed, d.said.clone());
                                    }
                                }
                            }
                            (NodeDevice::Cpu, None) => {}
                            (NodeDevice::Gpu, None) => {
                                return Err(PixlError::invariant(
                                    &field,
                                    "a GPU node with no device",
                                ));
                            }
                        }
                    }
                    // A fold's canvas: what it lays on, taken from its maker
                    // where this node is its last reader.
                    let mut taken = None;
                    if folds[n]
                        && !joined[n]
                        && !unmade[n]
                        && let Some(u) = port_of(n, composite::UNDER)
                        && uses[u] == 1
                        && part[u].is_none()
                        && let Some(Done {
                            slot: Slot::Host(v),
                            ..
                        }) = &mut vals[u]
                        && matches!(v, Value::Image(img) if img.channels == 3)
                        && let Value::Image(img) = std::mem::replace(v, nothing(ValueType::Image))
                    {
                        taken = Some(img);
                    }
                    let mut ins: Few<(usize, &Done)> = Few::with_capacity(i.srcs.len());
                    let mut spent: Few<bool> = Few::with_capacity(i.srcs.len());
                    for (s, m) in i.srcs.iter().zip(of.iter()) {
                        let (d, last) = match (s.param.as_deref(), *m) {
                            (Some(d), _) => (d, false),
                            (None, Some(m)) => (
                                vals[m].as_ref().ok_or_else(|| {
                                    PixlError::invariant(
                                        &field,
                                        "an input was dropped before its use",
                                    )
                                })?,
                                uses[m] == 1,
                            ),
                            (None, None) => {
                                return Err(PixlError::invariant(&field, "an input has no place"));
                            }
                        };
                        ins.push((s.port, d));
                        spent.push(last);
                    }
                    // A node made whole is read by its part: copied out here
                    // for a CPU node, cut on the device below for a GPU one (a
                    // grade measures, and a resize walks, all it is handed).
                    // (One not made has nothing to cut.)
                    let asked: Few<Option<Rect>> = of
                        .iter()
                        .map(|m| {
                            let m = (*m)?;
                            part[m].filter(|_| !unmade[m])
                        })
                        .collect();
                    // What a CPU node is handed in place of an input's value
                    // on the host.
                    let mut cuts: Few<Option<Value>> = Few::with_capacity(ins.len());
                    for (&to, &(port, d)) in asked.iter().zip(&ins) {
                        cuts.push(match (to, device) {
                            (Some(to), NodeDevice::Cpu) => {
                                d.host().map(|v| part_of(v, to, &field)).transpose()?
                            }
                            (None, NodeDevice::Cpu) if carried(n, port) => {
                                exec.as_ref().and_then(|x| x.lying(&d.slot))
                            }
                            (Some(_), NodeDevice::Gpu) | (None, _) => None,
                        });
                    }
                    // The input this node draws itself, by place. A stamp's
                    // source is held there.
                    let drawn = wired(i, of).map(|r| r.1).find(|&m| stamps[m].is_some());
                    let mut inputs: Few<PlanIn> = known.iter().copied().collect();
                    let first = wired(i, of).next().map(|(_, m)| keys[m]);
                    reads(n, &|k| keys[k], &mut read);
                    // A step of a pass is no value to keep, nor a stamp, nor
                    // what is not made.
                    let mut keep = !step_of_a_stack[n]
                        && stamps[n].is_none()
                        && !unmade[n]
                        && laid_on[n].is_none();
                    // Nor is a strip of a moved picture, nor a host's view,
                    // which keeps it itself; a driver's value is.
                    let unkept = match self.viewing {
                        Viewing::Cache => false,
                        Viewing::Strip => true,
                        Viewing::Host(_) => !kept.is_empty(),
                    };
                    keep &= !(unkept && wanted.contains(&n));
                    // Nor is a source larger than it is, where its own size's
                    // picture is kept (`whole_of`).
                    keep &= !(full_keys[n].is_some()
                        && brought[n]
                            .zip(ext[n])
                            .is_some_and(|(own, to)| own.pixels() < to.pixels()));
                    // The source's picture at its own size, made here to keep.
                    let mut made_full = None;
                    let slot = match (device, exec.as_mut()) {
                        (NodeDevice::Gpu, Some(x)) => {
                            let Some(out) = rect[n] else {
                                return Err(PixlError::invariant(
                                    &field,
                                    "a GPU node with no rectangle",
                                ));
                            };
                            let (mut r, class) = match &full {
                                Some((_, (Slot::Device(r) | Slot::Both(_, r), _, said))) => {
                                    (r.clone(), said.parity)
                                }
                                Some((_, (Slot::Host(_), ..))) => {
                                    return Err(PixlError::invariant(
                                        &field,
                                        "a device's picture was kept on the host",
                                    ));
                                }
                                None => {
                                    let mut pieces: Few<_> = Few::with_capacity(ins.len());
                                    let mut shapes = Few::new();
                                    let mut residents: Few<&Resident> = Few::new();
                                    let mut last: Few<bool> = Few::new();
                                    // A packer reads its non-raster inputs (a
                                    // geometry, a scalar) as the CPU's eval does.
                                    for (((_, d), to), pi) in
                                        ins.iter().zip(&asked).zip(inputs.iter_mut())
                                    {
                                        if to.is_none()
                                            && let Some(v) = d.host()
                                        {
                                            pi.value = Some(v);
                                        }
                                    }
                                    for (&to, &(port, d)) in asked.iter().zip(&ins) {
                                        // A composite copies `under` to its
                                        // own rectangle itself: no copy of the
                                        // part first.
                                        let to =
                                            to.filter(|_| !(stacks(n) && port == composite::UNDER));
                                        pieces.push(match (to, &d.slot) {
                                            (Some(to), Slot::Device(r) | Slot::Both(_, r)) => {
                                                let step = cut(Buf::Input(0), Buf::Output)?;
                                                let work = GpuWork {
                                                    steps: vec![Step::Kernel(step)],
                                                    ..GpuWork::of(cut_layout(r.shape, to))
                                                };
                                                let (r, _) = x.run(
                                                    n,
                                                    uid,
                                                    &field,
                                                    to,
                                                    work,
                                                    &[r],
                                                    &[false],
                                                    self.cancel,
                                                )?;
                                                Some(r)
                                            }
                                            (Some(_), Slot::Host(_)) | (None, _) => None,
                                        });
                                    }
                                    for (((port, d), spent), piece) in
                                        ins.iter().zip(&spent).zip(&pieces)
                                    {
                                        if let Slot::Device(r) | Slot::Both(_, r) = &d.slot
                                            && !d.ty().is_parameter()
                                        {
                                            // A piece is this node's alone.
                                            let (r, spent) =
                                                piece.as_ref().map_or((r, *spent), |p| (p, true));
                                            shapes.push((*port, r.shape));
                                            residents.push(r);
                                            last.push(spent);
                                        }
                                    }
                                    if stamps[n].is_some() {
                                        // Not run: its reader is handed its
                                        // source, cut as it would have read it.
                                        let &[source] = residents.as_slice() else {
                                            return Err(PixlError::invariant(
                                                &field,
                                                "a stamp with no one picture",
                                            ));
                                        };
                                        detail = Some("drawn with its reader".into());
                                        (source.clone(), ParityClass::Warp)
                                    } else if port_of(n, composite::OVER)
                                        .is_some_and(|o| laid_on[o].is_some())
                                    {
                                        // Not run: the scene on it has laid
                                        // itself on the colour under both.
                                        let over =
                                            shapes.iter().position(|p| p.0 == composite::OVER);
                                        let Some(over) = over else {
                                            return Err(PixlError::invariant(
                                                &field,
                                                "a scene laid with no picture",
                                            ));
                                        };
                                        detail = Some("laid by the scene's own pass".into());
                                        (residents.as_slice()[over].clone(), ParityClass::Pointwise)
                                    } else {
                                        // The input that is a colour and no
                                        // picture, by its place in `shapes`.
                                        let ground = wired(i, of).find_map(|(s, m)| {
                                            let k = shapes.iter().position(|p| p.0 == s.port)?;
                                            Some((k, flat[m]?))
                                        });
                                        let Some(t) = target else {
                                            return Err(PixlError::invariant(
                                                &field,
                                                "a GPU node with no device",
                                            ));
                                        };
                                        // A source brings its picture at its own size.
                                        let own = brought[n].or(ext[n]);
                                        // A fill's or a stroke's key as a
                                        // leaf's words are filed under it.
                                        let path = matches!(
                                            self.kind(i),
                                            NodeKind::VectorFill(_) | NodeKind::VectorStroke(_)
                                        )
                                        .then(|| {
                                            let mut from = Vec::new();
                                            reads(n, &|k| keys[k], &mut from);
                                            let (s, full) = (&stood[n], Rational::raw(1, 1));
                                            key_on(s.device_id, i, s, &from, None, full, None)
                                        });
                                        // `Shapes` keeps what follows from its
                                        // payload alone, whatever it lies on.
                                        let path = path.or_else(|| {
                                            matches!(self.kind(i), NodeKind::Shapes(_))
                                                .then_some(NodeKey(i.payload))
                                        });
                                        let mut gcx = GpuCx {
                                            lay: laid_on[n],
                                            plan: plan_cx(i.at.1, &inputs, own, req),
                                            field: &field,
                                            out: brought[n].unwrap_or(out),
                                            inputs: shapes,
                                            frames: &res.gpu_frames,
                                            session: &t.session,
                                            fast: &t.fast,
                                            threads: threads.workers(),
                                            cancel: self.cancel,
                                            // A source has no input: its
                                            // own key at its own size, which
                                            // no proxy's scale changes.
                                            kept: cache.zip(first.or_else(|| {
                                                (i.op.brings() == Brings::Whole).then(|| {
                                                    let full = Rational::raw(1, 1);
                                                    let s = &stood[n];
                                                    key_on(s.device_id, i, s, &[], None, full, None)
                                                })
                                            })),
                                            cache: req.cache.as_ref(),
                                            own: path,
                                            uid: i.at.0,
                                            measured: measured[n].as_ref(),
                                            read: &read,
                                        };
                                        let kind = self.kind(i);
                                        // A placed picture is not drawn: its
                                        // composite lays it as ever.
                                        if let NodeKind::SceneRender(r) = kind
                                            && laid_on[n].is_some()
                                            && !crate::gpu::scene::drawn_here(r, &gcx)
                                                .map_err(|e| under(e, &field))?
                                        {
                                            laid_on[n] = None;
                                            gcx.lay = None;
                                        }
                                        if leaf[n] {
                                            let (key, ink, filed) = words[n]
                                                .take()
                                                .ok_or_else(|| {
                                                    PixlError::invariant(
                                                        &field,
                                                        "a path with no words",
                                                    )
                                                })?
                                                .map_err(|e| under(e, &field))?;
                                            // The cache's first: a path drawn
                                            // twice shares one.
                                            let ink = match cache
                                                .and_then(|c| c.state(&key))
                                                .and_then(|s| s.downcast::<Filed>().ok())
                                            {
                                                Some(first) => ink.sharing(&first),
                                                None => {
                                                    if let Some(c) = cache {
                                                        let bytes = filed.bytes();
                                                        c.put_state(key, filed, bytes);
                                                    }
                                                    ink
                                                }
                                            };
                                            let ink = Arc::new(ink);
                                            inks[n] = Some(Inked { ink, rect: out });
                                        }
                                        if unmade[n] {
                                            // Not run: its readers draw from
                                            // words, or start from its colour.
                                            detail = Some("drawn with its reader".into());
                                            let mut r = x.unmade(out, i.op.output());
                                            if let NodeKind::Solid(s) = kind {
                                                r.shape.layout = solid_layout(s);
                                                (r, ParityClass::Exact)
                                            } else {
                                                (r, PATHS.parity)
                                            }
                                        } else {
                                            let lay = match drawn {
                                                Some(m) => stamps[m].take().map(Drawn::Stamp),
                                                None if absorbs[n] => {
                                                    let words =
                                                        |of: Option<usize>, by: &[Few<usize>]| {
                                                            of.map_or(&[][..], |k| &by[k])
                                                                .iter()
                                                                .map(|&p| inks[p].clone())
                                                                .collect::<Option<Vec<_>>>()
                                                                .ok_or_else(|| {
                                                                    PixlError::invariant(
                                                                        &field,
                                                                        "a path with no words",
                                                                    )
                                                                })
                                                        };
                                                    Some(Drawn::Paths {
                                                        paints: words(
                                                            port_of(n, composite::OVER),
                                                            &paints,
                                                        )?,
                                                        clips: words(
                                                            port_of(n, composite::MASK),
                                                            &outlines,
                                                        )?,
                                                    })
                                                }
                                                None => None,
                                            };
                                            let packed = match lay {
                                                None => kind.gpu(&gcx),
                                                Some(lay) => {
                                                    let NodeKind::Composite(c) = kind else {
                                                        return Err(PixlError::invariant(
                                                            &field,
                                                            "a picture drawn by no composite",
                                                        ));
                                                    };
                                                    laid(c, &gcx, Some(lay))
                                                }
                                            };
                                            let mut work = match packed
                                                .map_err(|e| under(e, &field))?
                                            {
                                                GpuKernel::Work(w) => w,
                                                GpuKernel::None(why) => {
                                                    return Err(refusal(&field, i.kind, &why.0));
                                                }
                                            };
                                            work.ground = ground;
                                            keep &= !(passes[n] && work.one_pass());
                                            let made = brought[n].unwrap_or(out);
                                            let (r, class) = x.run(
                                                n,
                                                uid,
                                                &field,
                                                made,
                                                work,
                                                &residents,
                                                &last,
                                                self.cancel,
                                            )?;
                                            if let Some(k) = full_keys[n] {
                                                let said = Said {
                                                    detail: None,
                                                    parity: class,
                                                };
                                                made_full =
                                                    Some((k, Slot::Device(r.clone()), said));
                                            }
                                            (r, class)
                                        }
                                    }
                                }
                            };
                            parity = class;
                            if let (Some(own), Some(to)) = (brought[n], ext[n]) {
                                // A picture the cache keeps is not written over.
                                let spent = full_keys[n].is_none();
                                let at = (n, uid, field.as_str());
                                let (small, class) =
                                    to_scale(x, at, (own, to, out), (&r, spent), self.cancel)?;
                                r = small;
                                parity = parity.max(class);
                            }
                            if checks[n] {
                                let samples = r.shape.layout.samples(out.pixels() as u64);
                                self.checks.device(&field, samples as usize, started);
                            }
                            Slot::Device(r)
                        }
                        (NodeDevice::Gpu, None) => {
                            return Err(PixlError::invariant(&field, "a GPU node with no device"));
                        }
                        (NodeDevice::Cpu, _) if unmade[n] || joined[n] => {
                            // Not run: its reader lays it. A link of a chain
                            // hands on what lies under it, as it lies.
                            detail = Some(match coded[n] {
                                Some(_) => "read by its reader, a row at a time".into(),
                                None => "drawn with its reader".into(),
                            });
                            if ramped[n]
                                && let NodeKind::RampFill(r) = self.kind(i)
                            {
                                for ((_, d), pi) in ins.iter().zip(inputs.iter_mut()) {
                                    pi.value = d.host();
                                }
                                let cx = plan_cx(i.at.1, &inputs, ext[n], req);
                                ramps[n] = Some(r.rows(&cx).map_err(|e| under(e, &field))?);
                            }
                            let mut edges = ins.iter().zip(&cuts);
                            let handed = edges
                                .find(|((port, _), _)| joined[n] && *port == composite::UNDER)
                                .and_then(|((_, d), piece)| piece.as_ref().or_else(|| d.host()));
                            Slot::Host(match handed {
                                Some(v) => v.clone(),
                                None => nothing(i.op.output()),
                            })
                        }
                        // A fold where it saves something: a picture not
                        // made, or a canvas not copied. Else the node's own.
                        (NodeDevice::Cpu, _)
                            if folds[n]
                                && (drawn_over[n]
                                    || taken.is_some()
                                    || port_of(n, composite::UNDER).is_some_and(|u| joined[u])) =>
                        {
                            let value = |port: usize| {
                                let mut edges = ins.iter().zip(&cuts);
                                edges
                                    .find(|((p, _), _)| *p == port)
                                    .and_then(|((_, d), piece)| piece.as_ref().or_else(|| d.host()))
                            };
                            let base = taken.take().or_else(|| match value(composite::UNDER) {
                                Some(Value::Image(img)) => Some(img.clone()),
                                Some(_) | None => None,
                            });
                            let over = match value(composite::OVER) {
                                Some(Value::Image(img)) => Some(&**img),
                                Some(_) | None => None,
                            };
                            let mask = match value(composite::MASK) {
                                Some(Value::Plane(p)) => Some(&**p),
                                Some(_) | None => None,
                            };
                            let fold = folded::Fold {
                                seen: &seen,
                                rect: &rect,
                                ext,
                                traced: &traced,
                                ramps: &ramps,
                                outlines: &outlines,
                                drawn: &drawn_over,
                                clipped: &clipped,
                                joined: &joined,
                            };
                            let chain = fold.chain(n);
                            let pinned = fold
                                .from(chain[0], composite::UNDER)
                                .is_some_and(|u| stood[u].pinned.is_some());
                            let ecx = EvalCx {
                                uid,
                                field: (*field).clone(),
                                rect: rect[n],
                                threads: threads.clone(),
                                cancel: self.cancel,
                                limits: req.limits.as_ref(),
                                plan: plan_cx(t, &inputs, ext[n], req),
                                cache,
                                under: first,
                                measured: None,
                                read: &read,
                                checks: &self.checks,
                                detail: None,
                            };
                            let made = fold.draw(self, &chain, base, pinned, (over, mask), &ecx);
                            Slot::Host(made.map_err(|e| under(e, &field))?)
                        }
                        (NodeDevice::Cpu, x) => {
                            let mut items = Vec::with_capacity(ins.len());
                            for (((p, d), piece), pi) in
                                ins.iter().zip(&cuts).zip(inputs.iter_mut())
                            {
                                let v = piece.as_ref().or_else(|| d.host()).ok_or_else(|| {
                                    PixlError::invariant(&field, "an input stayed on the device")
                                })?;
                                pi.value = Some(v);
                                items.push((*p, v));
                            }
                            // A source is evaluated at its own size.
                            let own = brought[n].or(ext[n]);
                            let mut ecx = EvalCx {
                                uid,
                                field: (*field).clone(),
                                rect: brought[n].or(rect[n]),
                                threads: threads.clone(),
                                cancel: self.cancel,
                                limits: req.limits.as_ref(),
                                plan: plan_cx(t, &inputs, own, req),
                                cache,
                                under: first,
                                measured: measured[n].as_ref(),
                                read: &read,
                                checks: &self.checks,
                                detail: None,
                            };
                            let items = Inputs { items };
                            let mut v = match &full {
                                Some((_, (Slot::Host(v) | Slot::Both(v, _), _, said))) => {
                                    detail = said.detail.clone().or(detail);
                                    v.clone()
                                }
                                Some((_, (Slot::Device(_), ..))) => {
                                    return Err(PixlError::invariant(
                                        &field,
                                        "a CPU node's picture was kept on a device",
                                    ));
                                }
                                None => {
                                    let rows = if let NodeKind::Place(p) = self.kind(i) {
                                        port_of(n, place::IMAGE)
                                            .and_then(|m| coded[m].as_ref())
                                            .map(|src| (src, p))
                                    } else {
                                        None
                                    };
                                    let v = match rows {
                                        Some((src, p)) => p.read_rows(&ecx, src),
                                        None => i.op.eval(&mut ecx, &items),
                                    }
                                    .map_err(|e| under(e, &field))?;
                                    detail = ecx.detail.take().map(Cow::Owned);
                                    if let Some(k) = full_keys[n] {
                                        sane(&self.checks, &field, &v, brought[n], threads)?;
                                        let said = Said {
                                            detail: detail.clone(),
                                            parity,
                                        };
                                        made_full = Some((k, Slot::Host(v.clone()), said));
                                    }
                                    v
                                }
                            };
                            if let (true, Some(own)) = (lifted[n], brought[n]) {
                                let (Some(x), Some(to), Some(out)) = (x, ext[n], rect[n]) else {
                                    return Err(PixlError::invariant(
                                        &field,
                                        "a source to scale with no device or rectangle",
                                    ));
                                };
                                let mut whole = match &full {
                                    Some((_, (slot, ..))) => slot.clone(),
                                    None => Slot::Host(v),
                                };
                                let moved = x.transfers.len();
                                let r = x.resident(uid, &mut whole)?.clone();
                                if x.transfers.len() > moved {
                                    // Kept with its upload.
                                    made_full = full_keys[n].map(|k| {
                                        let said = Said {
                                            detail: detail.clone(),
                                            parity,
                                        };
                                        (k, whole, said)
                                    });
                                }
                                let at = (n, uid, field.as_str());
                                let (small, class) =
                                    to_scale(x, at, (own, to, out), (&r, false), self.cancel)?;
                                parity = parity.max(class);
                                if checks[n] {
                                    let samples = small.shape.layout.samples(out.pixels() as u64);
                                    self.checks.device(&field, samples as usize, started);
                                }
                                Slot::Device(small)
                            } else {
                                if let Some(own) = brought[n] {
                                    let (Value::Image(img), Some(to)) = (&v, ext[n]) else {
                                        return Err(PixlError::invariant(
                                            &field,
                                            "a source made no picture",
                                        ));
                                    };
                                    // Only what is asked is resized, from the
                                    // rows its taps read: the whole resize's
                                    // bits.
                                    let want = rect[n]
                                        .map(|r| r.intersect(to))
                                        .filter(|r| !r.is_empty())
                                        .unwrap_or(to);
                                    let (window, _) = ResizeWindow::serving(
                                        (want.x as u32, want.y as u32, want.width, want.height),
                                        (own.width, own.height),
                                        (to.width, to.height),
                                        Resampler::Bilinear,
                                    );
                                    let (col, cols) = window.cols;
                                    let rows = Rect::new(
                                        0,
                                        i64::from(window.rows.0),
                                        own.width,
                                        window.rows.1,
                                    );
                                    let (rgb, alpha) = samples_on(img, rows)?;
                                    let (rgb, alpha) = resize_f32_with_alpha(
                                        rgb,
                                        alpha,
                                        (own.width, own.height),
                                        img.channels,
                                        (to.width, to.height),
                                        window,
                                        Resampler::Bilinear,
                                        threads.workers(),
                                    )?;
                                    ecx.rect = rect[n];
                                    let small = (rgb, alpha, cols, to.height);
                                    let at = (i64::from(col), 0);
                                    v = reframed(img, small, at, img.planes, &ecx)?;
                                }
                                sane(&self.checks, &field, &v, rect[n], threads)?;
                                Slot::Host(v)
                            }
                        }
                    };
                    if let (Some(m), Some(c)) = (&measured[n], cache) {
                        m.keep(c);
                    }
                    if hides[n] {
                        detail = Some("covers what is under it".into());
                    }
                    let said = Said {
                        detail: detail.clone(),
                        parity,
                    };
                    if let Some(c) = cache {
                        let own = keep.then(|| (key, slot.clone(), said.clone()));
                        for (key, slot, said) in [made_full, own].into_iter().flatten() {
                            // A device value, and a scene that holds one, is
                            // kept once the render has passed.
                            match holds[n] || matches!(slot, Slot::Device(_)) {
                                true if slot.bytes() <= c.budget() => {
                                    unchecked_bytes += slot.bytes();
                                    // A host value passed `sane`.
                                    let verdict = match &slot {
                                        Slot::Device(_) if !checks[n] => Verdict::Due,
                                        Slot::Device(_) | Slot::Host(_) | Slot::Both(..) => {
                                            Verdict::Passed
                                        }
                                    };
                                    unchecked.push_back((key, slot, verdict, said));
                                    while unchecked_bytes > c.budget() {
                                        let Some((_, old, ..)) = unchecked.pop_front() else {
                                            break;
                                        };
                                        unchecked_bytes -= old.bytes();
                                    }
                                    // Both are in memory now, not one after
                                    // the other.
                                    c.room(unchecked_bytes);
                                }
                                true => {}
                                false => c.put(key, &slot, Verdict::Passed, said),
                            }
                        }
                    }
                    drop((ins, inputs));
                    for (_, m) in wired(i, of) {
                        uses[m] -= 1;
                        if uses[m] == 0 {
                            vals[m] = None;
                        }
                    }
                    (slot, said)
                }
            };
            let made = Done {
                slot,
                key,
                varies,
                scales,
                said,
                lasts: false,
            };
            if made.ty() != i.op.output() {
                return Err(wrong_type(&field, &made, i.op.output()));
            }
            reported[n] = Some(self.reports.len());
            self.reports.push(NodeReport {
                uid,
                kind: i.kind,
                at: t,
                micros: started.elapsed().as_micros() as u64,
                rect: rect[n],
                cache_hit,
                exact: i.op.exact(),
                detail: detail.map(Cow::into_owned),
                device,
                parity,
            });
            if uses[n] > 0 {
                vals[n] = Some(made);
            }
            self.cancel.step();
        }
        let mut out = Vec::with_capacity(wanted.len());
        for (k, &n) in wanted.iter().enumerate() {
            let uid = order[n].at.0;
            let Some(mut d) = vals[n].clone() else {
                return Err(PixlError::invariant(
                    &node_field(uid),
                    "an output was dropped",
                ));
            };
            if let Some(to) = part[n] {
                let field = node_field(uid);
                let v = d.host().ok_or_else(|| {
                    PixlError::invariant(&field, "a whole picture is not on the host")
                })?;
                d.slot = Slot::Host(part_of(v, to, &field)?);
            }
            let keep = kept.get(k).copied().unwrap_or(false) && d.ty() == ValueType::Image;
            d.slot = match (d.slot, exec.as_mut(), keep) {
                (Slot::Device(r) | Slot::Both(_, r), Some(_), true) => Slot::Device(r),
                (slot @ Slot::Host(_), _, _) => slot,
                (Slot::Both(v, _), _, false) => Slot::Host(v),
                (mut slot @ Slot::Device(_), Some(x), false) => {
                    let v = x.host(uid, &mut slot)?.clone();
                    Slot::Host(v)
                }
                (Slot::Device(_) | Slot::Both(..), None, _) => {
                    return Err(PixlError::invariant(
                        &node_field(uid),
                        "a device value with no device",
                    ));
                }
            };
            out.push(d);
        }
        if let Some(mut x) = exec {
            // The render asked for, not a driver's own, may state that it is
            // checked late; it is where nothing else holds it to the card. The
            // strips of a moved picture are small, and it is kept as checked.
            let asked_late = !kept.is_empty()
                && !matches!(self.viewing, Viewing::Strip)
                && target.is_some_and(|t| t.fast.contains(&FastPath::CheckLate));
            let held_back = asked_late.then(|| {
                if matches!(self.viewing, Viewing::Host(_)) {
                    Some("a view's frame is checked as it is drawn")
                } else if !out.iter().all(|d| matches!(d.slot, Slot::Device(_))) {
                    Some("an output is read back")
                } else if self.waited {
                    Some("the host read from the card to plan it")
                } else {
                    x.must_wait()
                }
            });
            match held_back {
                Some(None) => self.late = x.send_off()?,
                Some(Some(_)) | None => x.finish()?,
            }
            self.waited |= x.waited();
            if let Some(held_back) = held_back {
                let line = held_back.map_or_else(
                    || "checked late".to_string(),
                    |why| format!("not checked late: {why}"),
                );
                x.details.extend(wanted.iter().map(|&n| (n, line.clone())));
            }
            // Other renders may see it once it is submitted and has passed.
            if let Some(c) = cache {
                let filing = Filing {
                    passed: passing,
                    outputs: unchecked,
                    states: std::mem::take(&mut x.keeps),
                };
                match &self.late {
                    Some(late) => c.file_after(late.clone(), filing),
                    None => c.file(filing),
                }
            }
            for (n, line) in x.details {
                if let Some(r) = reported[n].and_then(|at| self.reports.get_mut(at)) {
                    r.detail = Some(match r.detail.take() {
                        Some(said) => format!("{said}; {line}"),
                        None => line,
                    });
                }
            }
            self.transfers.append(&mut x.transfers);
        }
        // Past the checks: the next view may start from this one.
        if matches!(self.viewing, Viewing::Cache)
            && let (Some((view, ..)), Some(c)) = (view, cache)
        {
            view.leave(c);
        }
        Ok(out)
    }
}

/// Visit every instance `wanted` reaches that is `fresh`, once, after the
/// inputs it reads (given beside it); of those, the one with most values
/// waiting goes first, equals in port order. `close` marks what is left.
fn walk(
    insts: &[Inst],
    marks: &mut [Mark],
    wanted: &[usize],
    fresh: fn(Mark) -> bool,
    mut close: impl FnMut(usize, &[usize], &[Mark]) -> Mark,
) {
    // What the open nodes read, end to end; each open node with where its own
    // start and the next to take.
    let mut reads: Vec<usize> = Vec::new();
    let mut path: Vec<(usize, usize, usize)> = Vec::new();
    for &root in wanted {
        let mut enter = Some(root).filter(|&r| fresh(marks[r]));
        loop {
            if let Some(id) = enter.take() {
                marks[id] = Mark::Open;
                let start = reads.len();
                let read = insts[id].srcs.iter().filter(|s| s.param.is_none());
                reads.extend(read.map(|s| s.from));
                reads[start..].sort_by_key(|&r| {
                    Reverse(match marks[r] {
                        Mark::Waits(w) => w,
                        Mark::Unseen | Mark::Open | Mark::Placed(_) => 0,
                    })
                });
                path.push((id, start, start));
            }
            let Some(top) = path.last_mut() else {
                break;
            };
            match reads.get(top.2).copied() {
                Some(from) => {
                    top.2 += 1;
                    enter = Some(from).filter(|&f| fresh(marks[f]));
                }
                None => {
                    let (id, start, _) = *top;
                    let mark = close(id, &reads[start..], marks);
                    marks[id] = mark;
                    reads.truncate(start);
                    path.pop();
                }
            }
        }
    }
}

/// `a`, then `b`.
fn both(a: &[usize], b: &[usize]) -> Few<usize> {
    a.iter().chain(b).copied().collect()
}

/// `made` is not the `output` its node states.
fn wrong_type(field: &str, made: &Done, output: ValueType) -> PixlError {
    PixlError::invariant(
        field,
        format!(
            "made {:?} where the node outputs {output:?} (a pin of the wrong type?)",
            made.ty()
        ),
    )
}

/// What planning knows of each edge of `i`, with the extents known so far.
fn known<'a>(
    i: &'a Inst,
    places: &[Option<usize>],
    ext: &[Option<Rect>],
) -> impl Iterator<Item = PlanIn<'a>> {
    i.srcs.iter().zip(places).map(|(s, m)| PlanIn {
        port: s.port,
        extent: m.and_then(|m| ext[m]),
        value: s.param.as_ref().and_then(|d| d.host()),
    })
}

/// The planning context of an instance at `at` whose edges are `inputs` and whose
/// own extent is `extent`.
fn plan_cx<'a>(
    at: Time,
    inputs: &'a [PlanIn<'a>],
    extent: Option<Rect>,
    req: &'a RenderRequest,
) -> PlanCx<'a> {
    PlanCx {
        at,
        scale: req.scale,
        span: req.span,
        inputs,
        extent,
        resources: &req.resources,
        limits: req.limits.as_ref(),
    }
}

/// The edges of `i` that read a node, each with its place (`places` being
/// `i`'s own).
fn wired<'a>(
    i: &'a Inst,
    places: &'a [Option<usize>],
) -> impl Iterator<Item = (&'a Src, usize)> + 'a {
    i.srcs
        .iter()
        .zip(places)
        .filter_map(|(s, m)| Some((s, (*m)?)))
}

/// Readers first: `unseen[m]` stays set only where every reader of `m` takes
/// it short, and `round[m]` is the most clear pixels one of them reads round
/// its marks.
fn unseen_through(
    order: &[Inst],
    places: &Rows<Option<usize>>,
    unseen: &mut [bool],
    round: &mut [usize],
) {
    for (n, r) in order.iter().enumerate().rev() {
        let through = r.op.shows_hidden() && !unseen[n];
        for (s, m) in wired(r, &places[n]) {
            match r.op.takes_short(s.port).filter(|_| !through) {
                Some(clear) => round[m] = round[m].max(clear),
                None => unseen[m] = false,
            }
        }
    }
}

/// Where a node with this `ink` can mark, its raster inputs lying where `on`
/// says (`None`: not connected), a drawn path where `path` does, a moved
/// picture where `moved` takes it. `None`: anywhere.
fn lies(
    ink: Ink,
    path: impl FnOnce(([u32; 2], f64, bool)) -> Option<Rect>,
    on: impl Fn(usize) -> Option<Rect>,
    moved: impl FnOnce(Rect) -> Option<Rect>,
) -> Option<Rect> {
    match ink {
        Ink::Path {
            canvas,
            grow,
            inverts,
        } => path((canvas, grow, inverts)),
        Ink::All(ports) => ports
            .iter()
            .map(|&p| on(p))
            .reduce(|a, b| Some(a?.intersect(b?)))
            .flatten(),
        Ink::Any(ports) => ports.iter().filter_map(|&p| on(p)).reduce(Rect::union),
        Ink::Within(r) => Some(r),
        Ink::Over(port, r) => Some(on(port).map_or(r, |under| under.union(r))),
        Ink::Laid => {
            let over = on(composite::OVER)?;
            let shown = on(composite::MASK).map_or(over, |m| over.intersect(m));
            Some(on(composite::UNDER).map_or(shown, |u| u.union(shown)))
        }
        Ink::Moved(port) => moved(on(port)?),
        Ink::Drawn(port) => moved(on(port).unwrap_or(Rect::new(0, 0, 0, 0))),
        Ink::Nowhere => Some(Rect::new(0, 0, 0, 0)),
    }
}

/// The part of `planned` that `marked` covers, or one clear pixel where that is
/// nothing (no rectangle is empty, which a device cannot hold).
fn part_or_pixel(marked: Rect, planned: Rect) -> Rect {
    let part = marked.intersect(planned);
    if part.is_empty() {
        Rect::new(
            planned.x,
            planned.y,
            planned.width.min(1),
            planned.height.min(1),
        )
    } else {
        part
    }
}

/// The asked part of a whole picture.
fn part_of(v: &Value, part: Rect, field: &str) -> Result<Value, PixlError> {
    let Value::Image(img) = v else {
        return Err(PixlError::invariant(field, "a whole value is no picture"));
    };
    Ok(Value::Image(ImageValue::cut(img, part)?))
}

/// Node `n`'s picture `r` at its own size, `own`, brought to a proxy's, `to`,
/// and made on `out`; written over where it is `spent`.
fn to_scale(
    x: &mut Exec,
    (n, uid, field): (usize, Uid, &str),
    (own, to, out): (Rect, Rect, Rect),
    (r, spent): (&Resident, bool),
    cancel: Cancel,
) -> Result<(Resident, ParityClass), PixlError> {
    let (from, size) = ((own.width, own.height), (to.width, to.height));
    let work = resized((0, r.shape), from, size, out, Resampler::Bilinear, field)?;
    x.run(n, uid, field, out, work, &[r], &[spent], cancel)
}

/// What stands for the raster of a node its reader draws: no pixel.
fn nothing(output: ValueType) -> Value {
    let rect = Rect::new(0, 0, 0, 0);
    if output == ValueType::Plane {
        return Value::Plane(Arc::new(PlaneValue {
            rect,
            data: Vec::new(),
            role: PlaneRole::Coverage,
        }));
    }
    let colour = crate::graph::nodes::document::DOCUMENT_COLOUR;
    let empty = || Pixels::Cpu(Vec::new());
    Value::Image(Arc::new(ImageValue::new(
        rect,
        3,
        empty(),
        Some(empty()),
        colour,
    )))
}

/// The checks after a node (Pass 98): a raster value covers exactly its
/// planned rectangle, every sample (a sound's too) is a number, alpha and coverage lie in
/// `0..=1`.
fn sane(
    checks: &Checks,
    field: &str,
    v: &Value,
    planned: Option<Rect>,
    threads: &crate::par::Threads,
) -> Result<(), PixlError> {
    if v.rect() != planned && v.rect().is_some() {
        return Err(PixlError::invariant(
            field,
            format!("made {:?} where {planned:?} was planned", v.rect()),
        ));
    }
    match v {
        Value::Image(img) => {
            let alpha = match &img.alpha {
                Some(a) => Some(a.cpu()?),
                None => None,
            };
            checks.pixels(
                field,
                None,
                img.rgb.cpu()?,
                img.channels as usize,
                alpha,
                (img.rect.width, img.rect.height),
                threads,
            )
        }
        // A coverage plane is checked as an alpha (finite and in 0..=1)
        // beside no colour; any other plane as one colour channel.
        Value::Plane(p) if p.role == PlaneRole::Coverage => checks.pixels(
            field,
            None,
            &[],
            0,
            Some(&p.data),
            (p.rect.width, p.rect.height),
            threads,
        ),
        Value::Plane(p) => checks.pixels(
            field,
            None,
            &p.data,
            1,
            None,
            (p.rect.width, p.rect.height),
            threads,
        ),
        Value::Scalar(x) if !x.is_finite() => {
            Err(PixlError::invariant(field, format!("the scalar is {x}")))
        }
        Value::Transform(m) if m.iter().any(|x| !x.is_finite()) => Err(PixlError::invariant(
            field,
            "a transform holds a sample that is not a number",
        )),
        Value::Audio(a) if a.samples.iter().any(|x| !x.is_finite()) => Err(PixlError::invariant(
            field,
            "the sound holds a sample that is not a number",
        )),
        Value::Scalar(_)
        | Value::Transform(_)
        | Value::Audio(_)
        | Value::Geometry(_)
        | Value::Vector(_)
        | Value::Measurement(_)
        | Value::Mosaic(_)
        | Value::Scene(_)
        | Value::Camera(_)
        | Value::Encoded(_)
        | Value::Plates(_)
        | Value::Deep(_)
        | Value::Glyphs(_) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::super::nodes::composite::Composite;
    use super::super::nodes::constant::Constant;
    use super::super::nodes::crop::Crop;
    use super::super::nodes::document::path_literal::PathLiteral;
    use super::super::nodes::document::vector_fill::VectorFill;
    use super::super::nodes::place::Place;
    use super::super::nodes::solid::Solid;
    use super::super::nodes::time::switch::Switch;
    use super::super::nodes::transform3::Transform3;
    use super::super::{
        ColourState, Input, Node, Output, ParamCurve, Placement, Referred, RenderReport,
        RenderSpan, Resources, render,
    };
    use super::*;
    use crate::color::grade::{Blend, BlendMode, GradeSpace};
    use crate::color::mask::FillRule;
    use crate::document::{Knot, PathOp, Subpath, VectorPaint, VectorPath};
    use crate::graph::RenderCache;
    use crate::par::Threads;
    use crate::request::Resampler;

    fn node(uid: u128, kind: NodeKind, inputs: &[(&str, u128)]) -> Node {
        let inputs = inputs.iter().map(|(port, from)| Input {
            port: (*port).into(),
            from: Uid(*from),
        });
        Node {
            uid: Uid(uid),
            name: String::new(),
            kind: kind.into(),
            curves: Vec::new(),
            inputs: inputs.collect(),
        }
    }

    fn sdr() -> ColourState {
        ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        }
    }

    fn solid(k: u32, red: f32) -> NodeKind {
        NodeKind::Solid(Solid {
            rect: Rect::new(i64::from(k), i64::from(k % 5), 9, 7),
            rgb: [red, 0.25, 0.5],
            alpha: if k == 0 { 1.0 } else { 0.5 },
            colour: sdr(),
        })
    }

    fn lay(opacity: f32) -> NodeKind {
        let (mode, space) = (BlendMode::Normal, GradeSpace::LinearWorking);
        NodeKind::Composite(Composite {
            blend: Blend { mode, space },
            opacity,
        })
    }

    fn chosen(selector: f64) -> NodeKind {
        let inputs = 2;
        NodeKind::Switch(Switch { inputs, selector })
    }

    /// Twelve layers (10 + k laid by 100 + k), the opacity of one driven by 50,
    /// under a switch (200) between the stack and its first layer.
    fn stack() -> Graph {
        let mut nodes = vec![
            node(10, solid(0, 0.1), &[]),
            node(50, NodeKind::Constant(Constant { value: 0.75 }), &[]),
        ];
        let mut under = 10;
        for k in 1..12 {
            let at = u128::from(k);
            nodes.push(node(10 + at, solid(k, 0.05 * k as f32), &[]));
            let inputs = [("under", under), ("over", 10 + at)];
            nodes.push(node(100 + at, lay(0.9), &inputs));
            under = 100 + at;
        }
        nodes.push(node(200, chosen(0.0), &[("input0", under), ("input1", 10)]));
        let mut graph = Graph {
            nodes,
            outputs: vec![Output {
                name: "out".into(),
                from: Uid(200),
            }],
        };
        find(&mut graph, 103).curves = vec![ParamCurve {
            path: "/opacity".into(),
            curve: Curve::Driven(Uid(50)),
        }];
        graph
    }

    fn find(graph: &mut Graph, uid: u128) -> &mut Node {
        let at = graph.nodes.iter().position(|n| n.uid == Uid(uid));
        &mut graph.nodes[at.expect("the node")]
    }

    /// What a host changes between two frames.
    struct Frame {
        graph: Graph,
        at: Time,
        scale: Rational,
        roi: Option<Rect>,
    }

    fn request(f: &Frame, cache: &Arc<RenderCache>) -> RenderRequest {
        RenderRequest {
            graph: f.graph.clone().into(),
            outputs: vec!["out".into()],
            at: f.at,
            span: RenderSpan::Instant,
            roi: f.roi,
            scale: f.scale,
            placement: Placement::Cpu,
            threads: Threads::Scoped(1),
            limits: None,
            cancel: None,
            cache: Some(cache.clone()),
            resources: Resources::empty(),
        }
    }

    fn drawn(f: &Frame, cache: &Arc<RenderCache>) -> Result<RenderReport, PixlError> {
        render(request(f, cache))
    }

    /// What a render said and made, the time it took apart.
    fn told(r: RenderReport) -> String {
        let nodes: Vec<_> = r
            .nodes
            .into_iter()
            .map(|n| super::super::NodeReport { micros: 0, ..n })
            .collect();
        format!("{nodes:?} {:?}", r.outputs)
    }

    /// Each instance's place in the graph, and its keys.
    fn keys(c: &RenderCache) -> Vec<(usize, Option<Keyed>)> {
        let trail = c.trail().expect("a render ended");
        let of = |stop: &Stop| match stop {
            Stop::Stood(f, keyed) => (f.node, *keyed),
            Stop::Passed { node, .. } => (*node, None),
        };
        trail.stops.iter().map(of).collect()
    }

    /// How many of `now`'s facts are `before`'s own.
    fn taken(before: &Trail, now: &Trail) -> usize {
        let facts = |t: &Trail| -> Vec<Arc<Facts>> {
            let of = |s: &Stop| match s {
                Stop::Stood(f, _) => Some(f.clone()),
                Stop::Passed { .. } => None,
            };
            t.stops.iter().filter_map(of).collect()
        };
        let had = facts(before);
        let same = |f: &&Arc<Facts>| had.iter().any(|h| Arc::ptr_eq(h, f));
        facts(now).iter().filter(same).count()
    }

    /// A render planned from the last one's is the render planned from nothing:
    /// the same samples, the same report and the same keys, whatever a caller
    /// changes between them, and a refusal says the same.
    #[test]
    fn a_plan_taken_up_is_the_plan_made_anew() {
        type Change = fn(&mut Frame, &RenderCache);
        // Each change, and whether the plan before it is then taken up.
        let changes: &[(&str, bool, Change)] = &[
            ("nothing", true, |_, _| {}),
            ("a layer's colour", true, |f, _| {
                find(&mut f.graph, 15).kind = solid(5, 0.9).into();
            }),
            ("a layer moved", true, |f, _| {
                find(&mut f.graph, 15).kind = solid(8, 0.9).into();
            }),
            ("an equal payload, another object", true, |f, _| {
                find(&mut f.graph, 17).kind = solid(7, 0.05 * 7.0).into();
            }),
            ("a region", true, |f, _| f.roi = Some(Rect::new(3, 2, 6, 4))),
            ("the whole again", true, |f, _| f.roi = None),
            ("a driver's value", true, |f, _| {
                let value = 0.25;
                find(&mut f.graph, 50).kind = NodeKind::Constant(Constant { value }).into();
            }),
            ("a driver that makes a wire", false, |f, _| {
                let value = 0.0;
                find(&mut f.graph, 50).kind = NodeKind::Constant(Constant { value }).into();
            }),
            ("a driver that makes a layer", false, |f, _| {
                let value = 0.5;
                find(&mut f.graph, 50).kind = NodeKind::Constant(Constant { value }).into();
            }),
            ("a pin", true, |f, c| {
                let image = drawn(f, &RenderCache::new(1 << 20)).expect("renders");
                c.pin(Uid(106), image.outputs[0].1.clone());
            }),
            ("a pin gone", true, |_, c| c.unpin(Uid(106))),
            ("a layer hidden: a wire", false, |f, _| {
                find(&mut f.graph, 108).kind = lay(0.0).into();
            }),
            ("a layer shown", false, |f, _| {
                find(&mut f.graph, 108).kind = lay(0.4).into();
            }),
            ("a refused value", false, |f, _| {
                find(&mut f.graph, 104).kind = lay(7.0).into();
            }),
            ("a value that stands", true, |f, _| {
                find(&mut f.graph, 104).kind = lay(0.7).into();
            }),
            ("another branch", false, |f, _| {
                find(&mut f.graph, 200).kind = chosen(1.0).into();
            }),
            // What is not chosen is not asked, wrong as it is.
            ("a wrong layer, unread", true, |f, _| {
                find(&mut f.graph, 104).kind = lay(7.0).into();
            }),
            ("the first branch, put right", false, |f, _| {
                find(&mut f.graph, 104).kind = lay(0.7).into();
                find(&mut f.graph, 200).kind = chosen(0.0).into();
            }),
            ("an edge moved", false, |f, _| {
                find(&mut f.graph, 109).inputs[1].from = Uid(12);
            }),
            ("a node added", false, |f, _| {
                f.graph.nodes.push(node(300, solid(3, 0.3), &[]));
            }),
            ("two nodes changing places", false, |f, _| {
                f.graph.nodes.swap(2, 8)
            }),
            ("a curve added", true, |f, _| {
                find(&mut f.graph, 107).curves = vec![ParamCurve {
                    path: "/opacity".into(),
                    curve: Curve::Constant(0.3),
                }];
            }),
            ("another time", false, |f, _| {
                f.at = Time::from_seconds_f64(1.5)
            }),
            ("half the size", false, |f, _| f.scale = Rational::raw(1, 2)),
            ("a colour at half the size", true, |f, _| {
                find(&mut f.graph, 12).kind = solid(2, 0.6).into();
            }),
        ];
        let mut f = Frame {
            graph: stack(),
            at: Time::ZERO,
            scale: Rational::raw(1, 1),
            roi: None,
        };
        let [kept, anew] = [(), ()].map(|()| RenderCache::new(1 << 22));
        for c in [&kept, &anew] {
            drawn(&f, c).expect("the first");
        }
        for (name, takes, change) in changes {
            change(&mut f, &kept);
            if name.contains("pin") {
                change(&mut f, &anew);
            }
            anew.forget();
            let before = kept.trail().expect("a render ended");
            match (drawn(&f, &kept), drawn(&f, &anew)) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(told(a), told(b), "{name}");
                    assert_eq!(keys(&kept), keys(&anew), "{name}");
                    let now = kept.trail().expect("a render ended");
                    assert_eq!(taken(&before, &now) > 0, *takes, "{name}");
                }
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string(), "{name}"),
                (a, b) => panic!("{name}: {} and {}", a.is_ok(), b.is_ok()),
            }
        }
    }

    /// A payload of the kind named, drawn from `next` (`next(n)` is below `n`).
    /// Every one overlaps every other, so no picture is empty.
    fn payload(name: &str, next: &mut impl FnMut(u64) -> u64) -> NodeKind {
        let at = |v: u64| v as i64;
        match name {
            "Solid" => NodeKind::Solid(Solid {
                rect: Rect::new(
                    at(next(8)),
                    at(next(4)),
                    8 + next(9) as u32,
                    6 + next(6) as u32,
                ),
                rgb: [next(8) as f32 / 8.0, 0.25, 0.5],
                alpha: [0.5, 1.0][next(2) as usize],
                colour: sdr(),
            }),
            "PathLiteral" => {
                let (x, y) = (next(6) as f32, next(4) as f32);
                let (r, b) = (x + 9.0 + next(9) as f32, y + 7.0 + next(6) as f32);
                let knots = [[x, y], [r, y], [r, b], [x, b]].map(|p| Knot {
                    anchor: p,
                    in_ctrl: p,
                    out_ctrl: p,
                });
                let subpaths = vec![Subpath {
                    closed: true,
                    knots: knots.into(),
                    op: PathOp::Combine,
                }];
                let path = VectorPath {
                    subpaths,
                    fill_rule: FillRule::NonZero,
                    inverted: next(6) == 0,
                };
                NodeKind::PathLiteral(PathLiteral { path })
            }
            "VectorFill" => NodeKind::VectorFill(VectorFill {
                canvas: [24, 16],
                paint: VectorPaint::Solid([next(8) as f32 / 8.0, 0.5, 0.25]),
            }),
            "Crop" => NodeKind::Crop(Crop {
                rect: Rect::new(
                    at(next(6)),
                    at(next(4)),
                    10 + next(10) as u32,
                    8 + next(8) as u32,
                ),
            }),
            // The same in two nodes at times; none at all makes a wire.
            "Transform3" => NodeKind::Transform3(Transform3 {
                translate: [next(3) as f64, next(2) as f64 * 1.5, 0.0],
                rotate: [0.0; 3],
                scale: [1.0; 3],
                anchor: [0.0; 3],
            }),
            "Place" => NodeKind::Place(Place {
                resampler: [Resampler::Bilinear, Resampler::Nearest][next(2) as usize],
            }),
            // Opacity 0 makes a wire of it.
            _ => lay([0.0, 0.4, 0.7, 1.0, 0.9][next(5) as usize]),
        }
    }

    /// Lay a new leaf (a solid, a cropped solid, a filled path) over the
    /// output.
    fn grow(graph: &mut Graph, next: &mut impl FnMut(u64) -> u64) {
        let mut add = |graph: &mut Graph, name: &str, inputs: &[(&str, u128)]| {
            let uid = graph.nodes.iter().map(|n| n.uid.0).max().unwrap_or(0) + 1;
            graph.nodes.push(node(uid, payload(name, next), inputs));
            uid
        };
        let sort = graph.nodes.len() % 4;
        let leaf = if sort == 0 {
            let path = add(graph, "PathLiteral", &[]);
            add(graph, "VectorFill", &[("geometry", path)])
        } else {
            let solid = add(graph, "Solid", &[]);
            if sort == 1 {
                add(graph, "Crop", &[("image", solid)])
            } else if sort == 2 {
                // A parameter that reads a parameter.
                let parent = add(graph, "Transform3", &[]);
                let own = add(graph, "Transform3", &[("parent", parent)]);
                add(graph, "Place", &[("image", solid), ("transform", own)])
            } else {
                solid
            }
        };
        let under = graph.outputs[0].from.0;
        let top = add(graph, "Composite", &[("under", under), ("over", leaf)]);
        graph.outputs[0].from = Uid(top);
    }

    /// Random graphs, and random edits of each: the plan taken up from the last
    /// one is the plan made anew, fact by fact, and so is what is drawn.
    #[test]
    fn a_kept_plan_is_the_plan_made_anew() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut held = 0;
        for graph in 0..8 {
            let first = node(1, payload("Solid", &mut next), &[]);
            let mut f = Frame {
                graph: Graph {
                    nodes: vec![first],
                    outputs: vec![Output {
                        name: "out".into(),
                        from: Uid(1),
                    }],
                },
                at: Time::ZERO,
                scale: Rational::raw(1, 1),
                roi: None,
            };
            for _ in 0..3 + next(4) {
                grow(&mut f.graph, &mut next);
            }
            let [kept, anew] = [(), ()].map(|()| RenderCache::new(1 << 22));
            for c in [&kept, &anew] {
                drawn(&f, c).expect("the first");
            }
            for step in 0..60 {
                let len = f.graph.nodes.len() as u64;
                let pick = next(len) as usize;
                match next(12) {
                    0 => grow(&mut f.graph, &mut next),
                    // The layer on top, taken off.
                    1 => {
                        let top = f.graph.outputs[0].from;
                        let mut read = f.graph.nodes.iter().flat_map(|n| &n.inputs);
                        let unread = read.all(|i| i.from != top);
                        let under = find(&mut f.graph, top.0).inputs.first().map(|i| i.from);
                        if let Some(under) = under.filter(|_| unread) {
                            f.graph.nodes.retain(|n| n.uid != top);
                            f.graph.outputs[0].from = under;
                        }
                    }
                    // An edge moved to another picture made before its reader.
                    2 => {
                        let pictures: Vec<Uid> = f.graph.nodes[..pick]
                            .iter()
                            .filter(|n| !["PathLiteral", "Transform3"].contains(&n.kind.name()))
                            .map(|n| n.uid)
                            .collect();
                        let n = &mut f.graph.nodes[pick];
                        if !["VectorFill", "Transform3"].contains(&n.kind.name())
                            && !pictures.is_empty()
                        {
                            let from = pictures[next(pictures.len() as u64) as usize];
                            let ports = match n.kind.name() {
                                "Place" => 1,
                                _ => n.inputs.len() as u64,
                            };
                            if ports > 0 {
                                n.inputs[next(ports) as usize].from = from;
                            }
                        }
                    }
                    3 => {
                        // Meets every picture, at either scale.
                        let (x, y) = (next(4) as i64, next(2) as i64);
                        let (w, h) = (9 + next(7) as u32, 5 + next(6) as u32);
                        f.roi = [None, Some(Rect::new(x, y, w, h))][next(2) as usize];
                    }
                    4 => f.at = [Time::ZERO, Time::from_seconds_f64(1.5)][next(2) as usize],
                    5 => f.scale = Rational::raw(1, 1 + next(2) as i64),
                    // A node's parameters, the commonest edit.
                    _ => {
                        let n = &mut f.graph.nodes[pick];
                        n.kind = payload(n.kind.name(), &mut next).into();
                    }
                }
                let name = format!("graph {graph} step {step}");
                let req = request(&f, &kept);
                let targets = [(f.graph.outputs[0].from, f.at)];
                let mut run = Run::new(&req, kept.trail()).expect("a sound graph");
                let stands = run.extents(&targets).expect("planned").kept.is_some();
                held += usize::from(stands);
                // Planning files the parameters it evaluates: in both caches.
                let req = request(&f, &anew);
                let mut run = Run::new(&req, None).expect("a sound graph");
                run.extents(&targets).expect("planned");
                anew.forget();
                let [a, b] = [&kept, &anew].map(|c| drawn(&f, c).expect("renders"));
                assert_eq!(told(a), told(b), "{name}");
                assert_eq!(keys(&kept), keys(&anew), "{name}");
                let [a, b] = [&kept, &anew].map(|c| {
                    let trail = c.trail().expect("a render ended");
                    trail.shape.clone().expect("a plan")
                });
                macro_rules! same {
                    ($($fact:ident)*) => {
                        $(assert_eq!(a.$fact, b.$fact, "{name}: {}", stringify!($fact));)*
                    };
                }
                same!(roi limits ids places wanted outside pins);
                same!(ext brought marked cuts rect needs);
            }
        }
        // Not every edit keeps the plan, but the commonest do.
        assert!(held > 100, "the kept plan stood {held} times");
    }
}
