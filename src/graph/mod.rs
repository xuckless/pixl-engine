//! The one typed graph and its CPU executor (the refactor's S1 + S2; the
//! contract is written out in `docs/engine/graph.md`).
//!
//! A [`Graph`] is nodes with caller-minted [`Uid`]s, explicit input edges
//! and named outputs. Every node has exactly one output [`Value`]. A node's
//! behaviour is its [`NodeKind`]'s payload, which implements [`Op`];
//! adding a kind is a payload struct with `impl Op` in its own file under
//! `nodes/` plus one line in the [`node_kinds!`] list below.
//! [`render`] plans and runs a graph; [`apply_edits`] edits one purely, [`edit_graph`] in place.

pub mod audio;
pub mod cache;
pub mod curve;
pub mod curve_edit;
pub mod edit;
mod kept;
mod kind;
pub mod live;
pub mod lower;
pub(crate) mod named;
pub mod nodes;
mod plan;
#[cfg_attr(not(feature = "gpu"), allow(unused_imports))]
pub(crate) use plan::{Held, Host, around};
pub use plan::{Redrawn, changed_rect};
pub mod query;
pub mod render;
pub mod value;

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use cache::{NodeKey, RenderCache};
pub use curve::{Curve, Interp, Key, ParamCurve};
pub use curve_edit::CurveEdit;
pub use edit::{Edit, apply_edits, edit_graph};
pub use kept::Kept;
pub(crate) use kept::unlike;
pub use kind::Kind;
pub(crate) use kind::Written;
pub use render::{
    FastPath, Frame, FrameProvider, GpuTarget, NodeDevice, NodeReport, Placement, RegionReport,
    RenderReport, RenderRequest, RenderSpan, Resources, render,
};
pub use value::{
    AudioValue, CfaPattern, ColourState, Geometry, ImagePlanes, ImageValue, MosaicValue, Pixels,
    PlaneRole, PlaneValue, Rect, Referred, SceneValue, Value, ValueType, copy_overlap,
};

use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::limits::Limits;
use crate::sanity::Checks;
use crate::time::{Rational, Time};

// ── Identity ────────────────────────────────────────────────────────────────

/// A node's identity, minted by the caller and permanent (a moved or
/// renamed node keeps it). Serialised as 32 lowercase hex digits; an error
/// field names a node as `nodes[<hex>]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Uid(pub u128);

impl Uid {
    /// A child id derived from `namespace` and an import `path` (the first
    /// 16 bytes of SHA-256 over the namespace's big-endian bytes and the
    /// path): a re-import mints the same ids.
    pub fn derive(namespace: Uid, path: &str) -> Uid {
        let digest = Sha256::new()
            .chain_update(namespace.0.to_be_bytes())
            .chain_update(path.as_bytes())
            .finalize();
        let mut b = [0u8; 16];
        b.copy_from_slice(&digest[..16]);
        Uid(u128::from_be_bytes(b))
    }
}

impl fmt::Display for Uid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Written by hand: a render names every node it reports on.
        let digits: [u8; 32] = std::array::from_fn(|k| {
            let d = (self.0 >> (124 - 4 * k)) as u8 & 15;
            d + if d < 10 { b'0' } else { b'a' - 10 }
        });
        f.write_str(std::str::from_utf8(&digits).map_err(|_| fmt::Error)?)
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for Uid {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Uid".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "string",
            "pattern": "^[0-9a-f]{32}$",
            "description": "A node's identity, minted by the caller and permanent: 32 lowercase hex digits."
        })
    }
}

impl Serialize for Uid {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Uid {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Uid, D::Error> {
        let s = String::deserialize(d)?;
        u128::from_str_radix(&s, 16)
            .map(Uid)
            .map_err(|e| serde::de::Error::custom(format!("a uid is hex digits: {e}")))
    }
}

// ── The graph ───────────────────────────────────────────────────────────────

/// Nodes and the named outputs a render may ask for. Order of `nodes` means
/// nothing to evaluation (edges do); it is kept for the host.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Graph {
    /// Every node, each uid once.
    pub nodes: Vec<Node>,
    /// The results a render may ask for, each name once.
    pub outputs: Vec<Output>,
}

/// One node: its identity, what it does and where its inputs come from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Node {
    /// The node's permanent id, unique in the graph; edits and edges name it.
    pub uid: Uid,
    /// For reports only; never a key.
    pub name: String,
    /// What the node does, with its parameters.
    pub kind: Kind,
    /// Leaves of the payload overridden over time; each path at most once.
    pub curves: Vec<ParamCurve>,
    /// Explicit edges: `port` names one of the op's [`PortSpec`]s (a
    /// variadic port may appear several times, in order).
    pub inputs: Vec<Input>,
}

/// One edge into a node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Input {
    /// The name of the port fed; an unknown one is refused by `inputs[k].port`.
    pub port: String,
    /// The uid of the node whose output arrives; its type must be the port's.
    pub from: Uid,
}

/// One named result of a graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Output {
    /// What a render asks for it by; unique among the outputs.
    pub name: String,
    /// The uid of the node whose value this output is.
    pub from: Uid,
}

// ── Ops ─────────────────────────────────────────────────────────────────────

/// One input port of an op.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PortSpec {
    /// The name an `Input` states.
    pub name: String,
    /// The type of value the port takes.
    pub ty: ValueType,
    /// How many edges it takes.
    pub arity: Arity,
}

impl PortSpec {
    /// A port called `name` taking values of `ty`.
    pub fn new(name: &str, ty: ValueType, arity: Arity) -> PortSpec {
        PortSpec {
            name: name.to_string(),
            ty,
            arity,
        }
    }
}

/// How many edges a port takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Arity {
    /// Exactly one edge.
    Required,
    /// One edge or none.
    Optional,
    /// Any number of edges, zero included, in the node's input order.
    Variadic,
}

/// The input rectangle a node needs for an output rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    /// These pixels of the input, on the canvas grid.
    Rect(Rect),
    /// The input's whole extent (the node measures what it sees).
    Whole,
}

/// Where a node's picture can be anything but clear (its alpha, a plane's
/// sample, above 0), as what it is made from says.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Ink {
    /// Around the path on its one input: the flattened outline's box, `grow`
    /// canvas pixels out, on the `canvas` it is drawn on. With `inverts`, an
    /// inverted path is everywhere.
    Path {
        /// The drawing node's `[width, height]`.
        canvas: [u32; 2],
        /// In canvas pixels.
        grow: f64,
        /// Whether the node fills outside an inverted path.
        inverts: bool,
    },
    /// Only where the raster inputs on all of these ports lie: the node
    /// multiplies by each. Anywhere when one is not connected.
    All(&'static [usize]),
    /// Wherever any connected one of these raster inputs lies: the node is
    /// clear where they all are. Anywhere when none is connected.
    Any(&'static [usize]),
    /// Inside this rectangle, in canvas pixels, which the payload states.
    Within(Rect),
    /// Inside this rectangle, in canvas pixels, and wherever the raster input
    /// on this port lies, if one is connected.
    Over(usize, Rect),
    /// A composite: where `under` lies, and where `over` and the mask, if
    /// any, both do.
    Laid,
    /// Where [`Op::moved`] takes what the picture on this port marks.
    Moved(usize),
    /// Where [`Op::moved`] says, at the render's scale, given where the raster
    /// input on this port lies: an empty rectangle with none.
    Drawn(usize),
    /// Nowhere: a clear picture.
    Nowhere,
}

/// Whether a node brings a picture in from outside the graph, and how much
/// of it a render has it make. One that does is planned and evaluated at the
/// source's own size, and the plan resamples what it makes to the render's
/// scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Brings {
    /// Not a source.
    Nothing,
    /// A source that reads its whole picture whatever part is asked: with a
    /// cache that has room for it, the whole is made once and kept, and each
    /// reader is given the part it asks.
    Whole,
    /// A source that does only the asked part's work, or takes only its
    /// whole frame: made on the rectangle asked.
    Part,
}

/// What a node knows of the picture it will make, before it is made
/// ([`Op::states`]): enough for the plan to see what that picture hides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stated {
    /// Colour samples a pixel: 1 (grey) or 3.
    pub channels: u8,
    /// The picture's colour state.
    pub colour: ColourState,
    /// Every pixel's alpha is exactly 0 or 1, and it is 1 on all of this
    /// (canvas pixels, inside the node's extent; empty: none is known to be).
    pub opaque: Rect,
}

/// What a node does with the samples of a picture that reaches it on a port:
/// the picture itself, or one a scene there holds ([`Op::pictures`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pictures {
    /// Reads them on the host: one on a device is read back first.
    Host,
    /// Reads none: its output holds the picture as it is, wherever it lies.
    Carried,
    /// Its GPU kernel reads them where they lie; on the CPU, as [`Self::Host`].
    Kernel,
}

/// A node kind's behaviour. Implemented by each payload type (and by what a
/// [`PluginOp`] builds). Ports are indexed in [`Op::ports`]'s order; every
/// method sees the payload *resolved at the render's time* (its curves
/// applied). Errors with `InvalidRequest` name a field of the payload
/// (`"opacity"`, `"ops[2].exposure"`); the plan prefixes `nodes[<uid>].`.
pub trait Op: Send + Sync {
    /// The input ports. Structure: must not depend on animatable numbers.
    fn ports(&self) -> Vec<PortSpec>;

    /// This node with its pixel lengths at a proxy render's `scale`, which
    /// the plan builds in its place. `None` when it states none, or reads
    /// the scale where it uses them.
    fn at_scale(&self, _scale: Rational) -> Option<NodeKind> {
        None
    }

    /// Whether the node brings a picture in from outside the graph.
    fn brings(&self) -> Brings {
        Brings::Nothing
    }

    /// What the node does with the samples of the pictures on `port`. The
    /// plan leaves a picture on the device only where every node that gets it
    /// takes it there, and no output holds it.
    fn pictures(&self, _port: usize) -> Pictures {
        Pictures::Host
    }

    /// Whether the node reads no sample of the picture on `port`, only where
    /// it lies. The plan then lets the one node that does read it work in its
    /// place.
    fn reads_no_sample(&self, _port: usize, _cx: &PlanCx) -> bool {
        false
    }

    /// The one output's type.
    fn output(&self) -> ValueType;

    /// Refuse a payload by field before anything is planned past it.
    fn validate(&self) -> Result<(), PixlError> {
        Ok(())
    }

    /// Temporal reach: the times of input `port` needed for output time
    /// `at` (each becomes its own instance of the input node). `None`: `at` alone.
    fn times(&self, _at: Time, _port: usize, _span: RenderSpan) -> Option<Vec<Time>> {
        None
    }

    /// Whether the op reads the time itself (an expression, a frame
    /// source), so its output varies with `at` even with constant
    /// parameters and time-invariant inputs. Decides the cache key.
    fn time_varying(&self) -> bool {
        false
    }

    /// The region of definition, from the inputs' extents (and parameter
    /// values) in `cx`. `None` for a non-raster output.
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError>;

    /// Spatial reach: the rectangle of raster input `port` needed to make
    /// `out` (the plan clamps it to that input's extent). Not asked for
    /// non-raster ports, nor by a node with no extent (its raster inputs
    /// are asked whole).
    fn reach(&self, out: Rect, port: usize, cx: &PlanCx) -> Reach;

    /// [`Op::reach`] of each of `ports`, in order; the plan asks this, so an
    /// op whose answer for one port costs the answer for all gives them once.
    fn reaches(&self, out: Rect, ports: &[usize], cx: &PlanCx, into: &mut Vec<Reach>) {
        into.extend(ports.iter().map(|&p| self.reach(out, p, cx)));
    }

    /// `Some(port)`: at these resolved parameters (and the parameter
    /// values in `cx`; extents are not known yet) the node is a wire from
    /// the single edge on `port`, bit for bit, and the plan removes it.
    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        None
    }

    /// Where this payload and `earlier`, of the same kind, draw differently
    /// over the same inputs, at `cx`'s scale: outside it the samples are the
    /// same to the bit, those under clear pixels too. Both are the payloads as
    /// made (curves sampled, [`Op::at_scale`] taken). `None`: anywhere.
    fn differs(&self, _earlier: &NodeKind, _cx: &PlanCx) -> Option<Rect> {
        None
    }

    /// `Some`: the node's picture is clear (alpha, or a plane's sample, 0)
    /// outside what `Ink` says. A `Composite` asks its `over` and its mask
    /// only where both can be anything else, and so for all they read. When
    /// every reader of a node [takes a short picture](Op::takes_short), the
    /// plan makes it on that part of its rectangle alone. Extents stay as
    /// stated.
    fn ink(&self) -> Option<Ink> {
        None
    }

    /// Where the node's picture can mark when the one on [`Ink::Moved`]'s port
    /// is clear outside `from`. `None`: anywhere.
    fn moved(&self, _from: Rect, _cx: &PlanCx) -> Option<Rect> {
        None
    }

    /// `Some`: the picture on `port` may be given on less than what
    /// [`Op::reach`] asks, clear outside what is given, and the node draws
    /// the same. It is given at least this many clear pixels round what it
    /// marks, where its extent has them. `None`: it is given all that is
    /// asked.
    fn takes_short(&self, _port: usize) -> Option<usize> {
        None
    }

    /// `true`: the colour its input has under a clear pixel is its own there,
    /// for a reader that gives the pixel another alpha to show. Its inputs are
    /// then given short only where its own readers take it short.
    fn shows_hidden(&self) -> bool {
        false
    }

    /// `Some`: what the payload and the inputs' own statements (`inputs`, one
    /// for each of `cx.inputs`) prove of the picture ([`Stated`]); `cx.extent`
    /// is the node's own. Never a guess, and only of a picture the node makes
    /// without refusing: a node under an opaque one is not made.
    fn states(&self, _cx: &PlanCx, _inputs: &[Option<Stated>]) -> Option<Stated> {
        None
    }

    /// `false`: the node measures what it sees, so a region render is not
    /// promised to equal the full render cut.
    fn exact(&self) -> bool {
        true
    }

    /// Make the output on `cx.rect` (exactly that rectangle for a raster
    /// output). Inputs cover at least what [`Op::reach`] asked, clamped to
    /// their extents, and may cover more.
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError>;
}

/// What planning knows about one input edge.
#[derive(Debug, Clone, Copy)]
pub struct PlanIn<'a> {
    /// The op's port index.
    pub port: usize,
    /// The producer's extent (`None` while identities are decided, and for
    /// a non-raster producer).
    pub extent: Option<Rect>,
    /// The producer's value: always for a parameter type (Scalar, Vector,
    /// Transform), and for every input once evaluation runs.
    pub value: Option<&'a Value>,
}

/// What a node has one of for each edge: most have three or fewer, which lie
/// in place.
pub(crate) type Few<T> = smallvec::SmallVec<[T; 3]>;

/// The planning context of one node instance.
pub struct PlanCx<'a> {
    /// The instance's time.
    pub at: Time,
    /// The render's proxy scale (1/1 exact); pixel parameters scale by it.
    pub scale: Rational,
    /// Whether the render makes an instant or an interval from `at`; audio
    /// nodes refuse `Instant`.
    pub span: RenderSpan,
    /// One entry per edge, in the node's input order (a variadic port's
    /// edges in order; a temporal op's several times in `times` order).
    pub inputs: &'a [PlanIn<'a>],
    /// The node's own extent (set when reach and eval are asked).
    pub extent: Option<Rect>,
    /// The objects the caller supplies for nodes that name them by key.
    pub resources: &'a Resources,
    /// The render's size cap (`None`: the caller stated none); planning
    /// reads that make a picture are held to it, by the node's field.
    pub limits: Option<&'a Limits>,
}

impl<'a> PlanCx<'a> {
    /// The first edge's extent on `port`.
    pub fn input_extent(&self, port: usize) -> Option<Rect> {
        self.inputs
            .iter()
            .find(|i| i.port == port)
            .and_then(|i| i.extent)
    }

    /// The union of every raster input's extent.
    pub fn inputs_union(&self) -> Option<Rect> {
        self.inputs
            .iter()
            .filter_map(|i| i.extent)
            .reduce(Rect::union)
    }

    /// The first edge's value on `port`.
    pub fn value(&self, port: usize) -> Option<&'a Value> {
        self.inputs
            .iter()
            .find(|i| i.port == port)
            .and_then(|i| i.value)
    }

    /// The first edge's Transform on `port`.
    pub fn transform(&self, port: usize) -> Option<[f64; 16]> {
        match self.value(port) {
            Some(Value::Transform(m)) => Some(*m),
            _ => None,
        }
    }
}

/// The evaluation context of one node instance.
pub struct EvalCx<'a> {
    /// The node being evaluated.
    pub uid: Uid,
    /// `nodes[<uid>]`: the stage name for cancel and checks.
    pub field: String,
    /// The rectangle to make (`None` for a non-raster output).
    pub rect: Option<Rect>,
    /// Threads for `crate::par`: the render's [`crate::par::Threads`]
    /// (output identical at any count). A node that hands its work to a
    /// helper still on a worker count passes `cx.threads.workers()`.
    pub threads: crate::par::Threads,
    /// Polled between steps of the work; it never changes a sample.
    pub cancel: Cancel<'a>,
    /// The render's size cap; `None` when the caller stated none.
    pub limits: Option<&'a Limits>,
    /// Time, scale, resources, the inputs' extents and values, the node's
    /// own extent.
    pub plan: PlanCx<'a>,
    /// The caller's cache, where a simulation keeps its states.
    pub(crate) cache: Option<&'a RenderCache>,
    /// The first raster input's key, for a node that keeps values of its own.
    pub(crate) under: Option<NodeKey>,
    /// A grade node's measurements of its whole input, kept and made.
    pub(crate) measured: Option<&'a crate::held::Measured>,
    /// Each input's key with its port, in edge order, for a node that keeps
    /// what two of them make (a block search between frames).
    pub(crate) read: &'a [(usize, NodeKey)],
    pub(crate) checks: &'a Checks,
    /// One line the node may leave for its [`NodeReport`].
    pub detail: Option<String>,
}

/// The input values of one evaluation, in the node's edge order.
pub struct Inputs<'a> {
    /// Each edge's port index and value, in the node's input order.
    pub items: Vec<(usize, &'a Value)>,
}

impl<'a> Inputs<'a> {
    /// The first value on `port`.
    pub fn one(&self, port: usize) -> Option<&'a Value> {
        self.items.iter().find(|(p, _)| *p == port).map(|(_, v)| *v)
    }

    /// Every value on `port`, in order.
    pub fn many(&self, port: usize) -> impl Iterator<Item = &'a Value> + '_ {
        self.items
            .iter()
            .filter(move |(p, _)| *p == port)
            .map(|(_, v)| *v)
    }

    /// The first value on `port`, if it is an image.
    pub fn image(&self, port: usize) -> Option<&'a Arc<ImageValue>> {
        match self.one(port) {
            Some(Value::Image(i)) => Some(i),
            _ => None,
        }
    }

    /// The first value on `port`, if it is a plane.
    pub fn plane(&self, port: usize) -> Option<&'a Arc<PlaneValue>> {
        match self.one(port) {
            Some(Value::Plane(p)) => Some(p),
            _ => None,
        }
    }

    /// The first value on `port`, if it is a set of ink plates.
    pub fn plates(&self, port: usize) -> Option<&'a crate::graph::nodes::print::plates::Plates> {
        match self.one(port) {
            Some(Value::Plates(p)) => Some(p),
            _ => None,
        }
    }

    /// Every image on `port`, in order.
    pub fn images(&self, port: usize) -> impl Iterator<Item = &'a Arc<ImageValue>> + '_ {
        self.many(port).filter_map(|v| {
            if let Value::Image(i) = v {
                Some(i)
            } else {
                None
            }
        })
    }

    /// Every plane on `port`, in order.
    pub fn planes(&self, port: usize) -> impl Iterator<Item = &'a Arc<PlaneValue>> + '_ {
        self.many(port).filter_map(|v| {
            if let Value::Plane(p) = v {
                Some(p)
            } else {
                None
            }
        })
    }

    /// Every scalar on `port`, in order.
    pub fn scalars(&self, port: usize) -> impl Iterator<Item = f64> + '_ {
        self.many(port).filter_map(|v| {
            if let Value::Scalar(s) = v {
                Some(*s)
            } else {
                None
            }
        })
    }

    /// Every audio block on `port`, in order.
    pub fn audios(&self, port: usize) -> impl Iterator<Item = &'a Arc<AudioValue>> + '_ {
        self.many(port).filter_map(|v| {
            if let Value::Audio(a) = v {
                Some(a)
            } else {
                None
            }
        })
    }

    /// The first value on `port`, if it is a number.
    pub fn scalar(&self, port: usize) -> Option<f64> {
        match self.one(port) {
            Some(Value::Scalar(v)) => Some(*v),
            _ => None,
        }
    }

    /// The first value on `port`, if it is a transform (column-major 4×4).
    pub fn transform(&self, port: usize) -> Option<[f64; 16]> {
        match self.one(port) {
            Some(Value::Transform(m)) => Some(*m),
            _ => None,
        }
    }
}

/// An `InvalidRequest` named under `field` (`nodes[<uid>]`); other errors
/// as they are.
pub(crate) fn under(e: PixlError, field: &str) -> PixlError {
    match e {
        PixlError::InvalidRequest { field: f, detail } if !f.starts_with("nodes[") => {
            PixlError::InvalidRequest {
                field: if f.is_empty() {
                    field.to_string()
                } else {
                    format!("{field}.{f}")
                },
                detail,
            }
        }
        other => other,
    }
}

// ── Plug-ins ────────────────────────────────────────────────────────────────

/// A caller-supplied node kind (particles, fluids, cloth, deep
/// compositing): builds the op for a `Plugin` node's parameters (resolved
/// at the render's time).
pub trait PluginOp: Send + Sync {
    /// `params` is the node's JSON with its curves applied. A refusal names a
    /// leaf of it (`"offset"`), which the plan puts under
    /// `nodes[<uid>].kind.Plugin.params`.
    fn build(&self, params: &serde_json::Value) -> Result<Arc<dyn Op>, PixlError>;
}

/// A node whose op comes from `Resources::plugins[id]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PluginNode {
    /// The plug-in's key in `Resources::plugins`.
    pub id: String,
    /// The plug-in's own parameters; a curve's path reaches them as
    /// `/params/...`.
    pub params: serde_json::Value,
}

// ── The kinds ───────────────────────────────────────────────────────────────

/// Declares [`NodeKind`] from `Variant(Payload)` pairs and its dispatch to
/// [`Op`]. Each payload is `Debug + Clone + PartialEq + Serialize +
/// Deserialize + Op + 'static`.
macro_rules! node_kinds {
    (@gpu $p:ident $cx:ident $gpu:path) => {
        $gpu($p, $cx)
    };
    (@gpu $p:ident $cx:ident) => {{
        let _ = ($p, $cx);
        Ok(crate::gpu::kernels::GpuKernel::none(crate::gpu::kernels::NO_PACKER))
    }};
    ($($variant:ident($payload:ty) $(=> $gpu:path)?),* $(,)?) => {
        /// What a node does: its payload, by kind. Serialised externally
        /// tagged (`{"GradeOps": {...}}`); a curve's path points into the
        /// payload.
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        #[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
        pub enum NodeKind {
            $(
                /// The node of this name; its payload type states what it does and takes.
                $variant($payload),
            )*
            /// A node whose op the caller supplies in `Resources::plugins`.
            Plugin(PluginNode),
        }

        impl NodeKind {
            /// The kind's name (reports, cache keys).
            pub fn name(&self) -> &'static str {
                match self {
                    $(NodeKind::$variant(_) => stringify!($variant),)*
                    NodeKind::Plugin(_) => "Plugin",
                }
            }

            /// Its input ports, and the type of what it makes, at this
            /// payload. A plug-in's are its host's to know: refused.
            pub fn signature(&self) -> Result<(Vec<PortSpec>, ValueType), PixlError> {
                let op = self.op(&HashMap::new(), "node")?;
                Ok((op.ports(), op.output()))
            }

            /// The payload as its own op; none where the op is built of more
            /// than the payload (a plug-in, a group that may hold one).
            pub(crate) fn stated(&self) -> Option<&(dyn Op + 'static)> {
                if matches!(self, NodeKind::Subgraph(_)) {
                    return None;
                }
                match self {
                    NodeKind::Plugin(_) => None,
                    $(NodeKind::$variant(p) => Some(p),)*
                }
            }

            /// The op, built from this payload; a plug-in id with no plug-in
            /// in `plugins` is refused by `{field}.kind.Plugin.id`.
            pub(crate) fn op(
                &self,
                plugins: &HashMap<String, Arc<dyn PluginOp>>,
                field: impl std::fmt::Display,
            ) -> Result<Arc<dyn Op>, PixlError> {
                // Its output's type may be a plug-in's.
                if let NodeKind::Subgraph(p) = self {
                    return Ok(p.resolved(plugins));
                }
                match self {
                    $(NodeKind::$variant(p) => Ok(Arc::new(p.clone())),)*
                    NodeKind::Plugin(p) => plugins
                        .get(&p.id)
                        .ok_or_else(|| {
                            PixlError::invalid(
                                &format!("{field}.kind.Plugin.id"),
                                format!("no plug-in {:?} in the request's resources", p.id),
                            )
                        })?
                        .build(&p.params)
                        .map_err(|e| under(e, &format!("{field}.kind.Plugin.params"))),
                }
            }

            /// What the node runs on the GPU: the packer its line names
            /// (`Kind(Payload) => packer`), or no kernel.
            pub(crate) fn gpu(
                &self,
                cx: &crate::gpu::kernels::GpuCx,
            ) -> Result<crate::gpu::kernels::GpuKernel, PixlError> {
                match self {
                    $(NodeKind::$variant(p) => node_kinds!(@gpu p cx $($gpu)?),)*
                    NodeKind::Plugin(_) => Ok(crate::gpu::kernels::GpuKernel::none(
                        "a plug-in runs on the CPU",
                    )),
                }
            }

            /// Every kind's name and whether its line names a GPU packer
            /// (the coverage table in docs/engine/graph.md).
            pub fn gpu_coverage() -> Vec<(&'static str, bool)> {
                vec![$((stringify!($variant), false $(|| !stringify!($gpu).is_empty())?),)*]
            }
        }
    };
}

node_kinds! {
    Constant(nodes::constant::Constant),
    Math(nodes::math::Math),
    Solid(nodes::solid::Solid) => crate::gpu::kernels::solid,
    Still(nodes::still::Still) => crate::gpu::kernels::still,
    PixelSource(nodes::pixel_source::PixelSource) => crate::gpu::kernels::pixel_source,
    MemoryFrameRead(nodes::memory_frame::MemoryFrameRead),
    EncodeFrame(nodes::memory_frame::EncodeFrame) => crate::gpu::kernels::encode_frame,
    GradeOps(nodes::grade_ops::GradeOps) => crate::gpu::grading::grade_ops,
    Composite(nodes::composite::Composite) => crate::gpu::kernels::composite,
    LayerMix(nodes::composite::LayerMix) => crate::gpu::grading::layer_mix,
    Mix(nodes::mix::Mix) => crate::gpu::kernels::mix,
    Transform3(nodes::transform3::Transform3),
    Place(nodes::place::Place) => crate::gpu::kernels::place,
    Crop(nodes::crop::Crop) => crate::gpu::kernels::crop,
    Retime(nodes::retime::Retime) => crate::gpu::kernels::retime,
    Channels(nodes::pipeline::channels::Channels) => crate::gpu::frame::channels,
    DecodeFile(nodes::pipeline::decode_file::DecodeFile),
    SourceMetadata(nodes::pipeline::source_metadata::SourceMetadata),
    RawDecode(nodes::pipeline::raw_decode::RawDecode),
    RawDevelop(nodes::pipeline::raw_develop::RawDevelop) => crate::gpu::raw::raw_develop,
    RawEmbeddedPreview(nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview),
    JpegReconstruct(nodes::pipeline::jpeg_reconstruct::JpegReconstruct),
    MasterCacheSource(nodes::pipeline::master_cache_source::MasterCacheSource),
    MasterCacheSink(nodes::pipeline::master_cache_sink::MasterCacheSink),
    EncodeFile(nodes::pipeline::encode_file::EncodeFile),
    EncodeGainMapFile(nodes::pipeline::encode_gain_map_file::EncodeGainMapFile),
    ToneMap(nodes::pipeline::tone_map::ToneMap) => crate::gpu::master::tone_map,
    Expand(nodes::pipeline::expand::Expand) => crate::gpu::master::expand,
    PeakLimit(nodes::pipeline::peak_limit::PeakLimit) => crate::gpu::master::peak_limit,
    HeadroomCeiling(nodes::pipeline::headroom_ceiling::HeadroomCeiling) => crate::gpu::master::headroom_ceiling,
    DisplayToneMap(nodes::pipeline::display_tone_map::DisplayToneMap) => crate::gpu::master::display_tone_map,
    GamutCompression(nodes::pipeline::gamut_compression::GamutCompression) => crate::gpu::master::gamut_compression,
    LensCorrection(nodes::pipeline::lens_correction::LensCorrection) => crate::gpu::lens::lens_correction,
    Framing(nodes::pipeline::framing::Framing) => crate::gpu::kernels::framing,
    Resample(nodes::pipeline::resample::Resample) => crate::gpu::kernels::resample,
    Retouch(nodes::pipeline::retouch::Retouch) => crate::gpu::retouch::retouch,
    MasterLook(nodes::pipeline::master_look::MasterLook) => crate::gpu::master::master_look,
    MasterGuard(nodes::pipeline::master_guard::MasterGuard) => crate::gpu::master::master_guard,
    Enhance(nodes::pipeline::enhance::Enhance),
    ImageAnalysis(nodes::pipeline::image_analysis::ImageAnalysis),
    PromptSegment(nodes::pipeline::prompt_segment::PromptSegment),
    MaskMeasure(nodes::pipeline::mask_measure::MaskMeasure),
    RawNoise(nodes::pipeline::raw_noise::RawNoise),
    MosaicDenoise(nodes::pipeline::mosaic_denoise::MosaicDenoise),
    Measure(nodes::pipeline::measure::Measure),
    InspectPlane(nodes::pipeline::inspect_plane::InspectPlane) => crate::gpu::master::inspect_plane,
    GradeProbe(nodes::pipeline::grade_probe::GradeProbe) => crate::gpu::grading::grade_probe,
    PlaneImage(nodes::pipeline::plane_image::PlaneImage) => crate::gpu::frame::plane_image,
    FrameSourceRead(nodes::time::frame_source_read::FrameSourceRead) => crate::gpu::kernels::frame_source_read,
    Sequence(nodes::time::sequence::Sequence) => crate::gpu::kernels::sequence,
    FrameBlend(nodes::time::frame_blend::FrameBlend) => crate::gpu::kernels::frame_blend,
    ShutterIntegrate(nodes::time::shutter_integrate::ShutterIntegrate) => crate::gpu::kernels::shutter_integrate,
    Switch(nodes::time::switch::Switch) => crate::gpu::kernels::switch,
    TimeRemap(nodes::time::time_remap::TimeRemap) => crate::gpu::kernels::time_remap,
    TemporalDenoise(nodes::time::temporal_denoise::TemporalDenoise) => crate::gpu::frame::temporal_denoise,
    MaskRect(nodes::planes::mask_rect::MaskRect) => crate::gpu::kernels::generator,
    MaskEllipse(nodes::planes::mask_ellipse::MaskEllipse) => crate::gpu::kernels::generator,
    MaskPolygon(nodes::planes::mask_polygon::MaskPolygon) => crate::gpu::kernels::generator,
    MaskLinearGradient(nodes::planes::mask_linear_gradient::MaskLinearGradient) => crate::gpu::kernels::generator,
    MaskBidirectionalGradient(nodes::planes::mask_bidirectional_gradient::MaskBidirectionalGradient) => crate::gpu::kernels::generator,
    MaskRadialGradient(nodes::planes::mask_radial_gradient::MaskRadialGradient) => crate::gpu::kernels::generator,
    MaskStrokes(nodes::planes::mask_strokes::MaskStrokes) => crate::gpu::kernels::generator,
    MaskRaster(nodes::planes::mask_raster::MaskRaster) => crate::gpu::kernels::generator,
    MaskRange(nodes::planes::mask_range::MaskRange) => crate::gpu::kernels::generator,
    MaskWand(nodes::planes::mask_wand::MaskWand) => crate::gpu::kernels::generator,
    MaskEdges(nodes::planes::mask_edges::MaskEdges) => crate::gpu::kernels::generator,
    MaskDepthRange(nodes::planes::mask_depth_range::MaskDepthRange) => crate::gpu::kernels::generator,
    MaskFromPlane(nodes::planes::mask_from_plane::MaskFromPlane) => crate::gpu::shape::mask_from_plane,
    PlaneCombine(nodes::planes::plane_combine::PlaneCombine) => crate::gpu::kernels::plane_combine,
    PlaneInvert(nodes::planes::plane_invert::PlaneInvert) => crate::gpu::kernels::plane_invert,
    PlaneOpacity(nodes::planes::plane_opacity::PlaneOpacity) => crate::gpu::kernels::plane_opacity,
    PlaneGrow(nodes::planes::plane_grow::PlaneGrow) => crate::gpu::shape::plane_grow,
    PlaneSmooth(nodes::planes::plane_smooth::PlaneSmooth) => crate::gpu::shape::plane_smooth,
    PlaneFeather(nodes::planes::plane_feather::PlaneFeather) => crate::gpu::kernels::plane_feather,
    PlaneContrast(nodes::planes::plane_contrast::PlaneContrast) => crate::gpu::kernels::plane_contrast,
    PlaneCurve(nodes::planes::plane_curve::PlaneCurve) => crate::gpu::kernels::plane_curve,
    PlaneShift(nodes::planes::plane_shift::PlaneShift) => crate::gpu::shape::plane_shift,
    PlaneRefine(nodes::planes::plane_refine::PlaneRefine) => crate::gpu::mask::plane_refine,
    SetAlpha(nodes::comp::set_alpha::SetAlpha) => crate::gpu::kernels::set_alpha,
    AlphaToPlane(nodes::comp::alpha_to_plane::AlphaToPlane) => crate::gpu::kernels::alpha_to_plane,
    EncodedLumaToPlane(nodes::comp::encoded_luma_to_plane::EncodedLumaToPlane) => crate::gpu::kernels::encoded_luma_to_plane,
    LumaToPlane(nodes::comp::luma_to_plane::LumaToPlane) => crate::gpu::kernels::luma_to_plane,
    BlendRange(nodes::comp::blend_range::BlendRange),
    Matrix4(nodes::comp::matrix4::Matrix4),
    Subgraph(nodes::subgraph::Subgraph),
    AlignTranslation(nodes::multi::align_translation::AlignTranslation),
    MergeHdr(nodes::multi::merge_hdr::MergeHdr) => crate::gpu::frame::merge_hdr,
    FocusStack(nodes::multi::focus_stack::FocusStack) => crate::gpu::frame::focus_stack,
    FrameUse(nodes::multi::frame_use::FrameUse),
    CmykSeparations(nodes::print::cmyk_separations::CmykSeparations),
    Preflight(nodes::print::preflight::Preflight),
    PlateTrap(nodes::print::plate_trap::PlateTrap),
    PlateOverprint(nodes::print::plate_overprint::PlateOverprint),
    PlateProof(nodes::print::plate_proof::PlateProof),
    EncodePlates(nodes::print::encode_plates::EncodePlates),
    SubgraphInput(nodes::subgraph_input::SubgraphInput),
    AudioSource(nodes::audio::audio_source::AudioSource),
    AudioMix(nodes::audio::audio_mix::AudioMix),
    AudioResample(nodes::audio::audio_resample::AudioResample),
    AudioGain(nodes::audio::audio_gain::AudioGain),
    AudioDuck(nodes::audio::audio_duck::AudioDuck),
    AudioEq(nodes::audio::audio_eq::AudioEq),
    AudioPeaks(nodes::audio::audio_peaks::AudioPeaks),
    AudioLevel(nodes::audio::audio_level::AudioLevel),
    AudioUnit(pixl_audio::Unit),
    Glow(nodes::effects::glow::Glow) => crate::gpu::frame::glow,
    Displacement(nodes::effects::displacement::Displacement) => crate::gpu::kernels::displacement,
    FractalNoise(nodes::effects::fractal_noise::FractalNoise) => crate::gpu::frame::fractal_noise,
    Glitch(nodes::effects::glitch::Glitch) => crate::gpu::frame::glitch,
    LightRays(nodes::effects::light_rays::LightRays) => crate::gpu::frame::light_rays,
    LensFlare(nodes::effects::lens_flare::LensFlare) => crate::gpu::frame::lens_flare,
    MeshWarp(nodes::effects::mesh_warp::MeshWarp) => crate::gpu::kernels::mesh_warp,
    LinearGradientFill(nodes::document::linear_gradient_fill::LinearGradientFill) => crate::gpu::kernels::linear_gradient_fill,
    RadialGradientFill(nodes::document::radial_gradient_fill::RadialGradientFill) => crate::gpu::kernels::radial_gradient_fill,
    RampFill(nodes::document::ramp_fill::RampFill) => crate::gpu::kernels::ramp_fill,
    PaintFill(nodes::document::paint_fill::PaintFill) => crate::gpu::kernels::paint_fill,
    VectorFill(nodes::document::vector_fill::VectorFill) => crate::gpu::kernels::vector_fill,
    VectorStroke(nodes::document::vector_stroke::VectorStroke) => crate::gpu::kernels::vector_stroke,
    PathLiteral(nodes::document::path_literal::PathLiteral),
    VectorNetworkPaths(nodes::document::vector_network_paths::VectorNetworkPaths),
    PathLiveShape(nodes::document::path_live_shape::PathLiveShape),
    PathSimplify(nodes::document::path_simplify::PathSimplify),
    PathRoundedCorners(nodes::document::path_rounded_corners::PathRoundedCorners),
    PathOutlineStroke(nodes::document::path_outline_stroke::PathOutlineStroke),
    PathBoolean(nodes::document::path_boolean::PathBoolean),
    PathOffset(nodes::document::path_offset::PathOffset),
    PathGroup(nodes::document::path_group::PathGroup),
    PathArrowhead(nodes::document::path_arrowhead::PathArrowhead),
    TextShape(nodes::text::text_shape::TextShape),
    TextLayout(nodes::text::text_layout::TextLayout),
    TextMetrics(nodes::text::text_metrics::TextMetrics),
    GlyphOutlines(nodes::text::glyph_outlines::GlyphOutlines),
    GlyphColourLayers(nodes::text::glyph_colour_layers::GlyphColourLayers) => crate::gpu::paint::glyph_colour_layers,
    GlyphRun(nodes::text::glyph_run::GlyphRun),
    PaintStrokes(nodes::document::paint_strokes::PaintStrokes) => crate::gpu::paint::paint_strokes,
    EraseStrokes(nodes::document::erase_strokes::EraseStrokes) => crate::gpu::paint::erase_strokes,
    PatternPaint(nodes::document::pattern_paint::PatternPaint) => crate::gpu::paint::pattern_paint,
    Smudge(nodes::document::smudge::Smudge) => crate::gpu::paint::smudge,
    Mixer(nodes::document::mixer::Mixer) => crate::gpu::paint::mixer,
    RasterImage(nodes::document::raster_image::RasterImage) => crate::gpu::kernels::raster_image,
    TileImage(nodes::document::tile_image::TileImage) => crate::gpu::kernels::tile_image,
    Liquify(nodes::document::liquify::Liquify) => crate::gpu::kernels::liquify,
    WarpGrid(nodes::document::warp_grid::WarpGrid) => crate::gpu::kernels::warp_grid,
    SeamCarve(nodes::document::seam_carve::SeamCarve),
    Adjustment(nodes::document::adjustment::Adjustment) => crate::gpu::grading::adjustment,
    PlaneBlur(nodes::document::plane_blur::PlaneBlur) => crate::gpu::kernels::plane_blur,
    PlaneOffset(nodes::document::plane_offset::PlaneOffset) => crate::gpu::kernels::plane_offset,
    PlaneStrokeBand(nodes::document::plane_stroke_band::PlaneStrokeBand) => crate::gpu::shape::plane_stroke_band,
    PlaneBevel(nodes::document::plane_bevel::PlaneBevel) => crate::gpu::shape::plane_bevel,
    ChromaKey(nodes::motion::chroma_key::ChromaKey) => crate::gpu::frame::chroma_key,
    Keyer(nodes::motion::keyer::Keyer) => crate::gpu::frame::keyer,
    OpticalFlow(nodes::motion::optical_flow::OpticalFlow),
    FlowFrames(nodes::motion::flow_frames::FlowFrames) => crate::gpu::mask::flow_frames,
    PlanarTrack(nodes::motion::planar_track::PlanarTrack),
    Stabilise(nodes::motion::stabilise::Stabilise),
    CornerPin(nodes::motion::corner_pin::CornerPin) => crate::gpu::kernels::corner_pin,
    MaskStabilise(nodes::motion::mask_stabilise::MaskStabilise) => crate::gpu::mask::mask_stabilise,
    MaskTransport(nodes::motion::mask_transport::MaskTransport) => crate::gpu::mask::mask_transport,
    TrimPath(nodes::anim::trim_path::TrimPath),
    TextAnimator(nodes::anim::text_animator::TextAnimator),
    TextAnimatorOpacity(nodes::anim::text_animator_opacity::TextAnimatorOpacity),
    MorphPath(nodes::anim::morph_path::MorphPath),
    PathPoint(nodes::anim::path_point::PathPoint),
    PathAlong(nodes::anim::path_point::PathAlong),
    RepeaterTransform(nodes::anim::repeater_transform::RepeaterTransform),
    GpuFrameRead(nodes::gpu_frame_read::GpuFrameRead) => crate::gpu::kernels::gpu_frame_read,
    Particles(nodes::sim::particles::Particles),
    Cloth(nodes::sim::cloth::Cloth),
    Fluid(nodes::sim::fluid::Fluid),
    Camera(nodes::scene::camera::Camera),
    SceneMesh(nodes::scene::scene_mesh::SceneMesh),
    SceneImagePlane(nodes::scene::scene_image_plane::SceneImagePlane),
    SceneExtrude(nodes::scene::scene_extrude::SceneExtrude),
    SceneLight(nodes::scene::scene_light::SceneLight),
    SceneEnvironment(nodes::scene::scene_environment::SceneEnvironment),
    SceneMerge(nodes::scene::scene_merge::SceneMerge),
    SceneTransform(nodes::scene::scene_transform::SceneTransform),
    SceneShadow(nodes::scene::scene_shadow::SceneShadow),
    SceneRender(nodes::scene::scene_render::SceneRender) => crate::gpu::scene::scene_render,
    SceneDepth(nodes::scene::scene_depth::SceneDepth) => crate::gpu::scene::scene_depth,
    SceneDeep(nodes::deep::scene_deep::SceneDeep),
    DeepFromImage(nodes::deep::deep_from_image::DeepFromImage),
    DeepMerge(nodes::deep::deep_merge::DeepMerge),
    DeepHoldout(nodes::deep::deep_holdout::DeepHoldout),
    DeepLayer(nodes::deep::deep_layer::DeepLayer),
    DeepShutter(nodes::deep::deep_shutter::DeepShutter),
    DeepFlatten(nodes::deep::deep_flatten::DeepFlatten) => crate::gpu::scene::deep_flatten,
    SvgFilter(nodes::effects::svg_filter::SvgFilter) => crate::gpu::svg_filter::svg_filter,
    Boxes(nodes::boxes::Boxes) => crate::gpu::kernels::boxes,
    Sprites(nodes::sprites::Sprites) => crate::gpu::kernels::sprites,
    Shapes(nodes::shapes::Shapes) => crate::gpu::kernels::shapes,
}
