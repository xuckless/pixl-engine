//! A node's [`NodeKind`] with what renders have written of it: a node is
//! written down once, until it changes, not on every render.

use std::borrow::Cow;
use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::BuildHasher;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, LazyLock, OnceLock, Weak};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

use super::named::{self, Names};
use super::{NodeKind, Op, ParamCurve, PortSpec};
use crate::error::PixlError;

/// What a node does ([`NodeKind`], which it derefs to), shared by the clones
/// of a graph. The one way to change it (a mutable deref) copies a shared
/// kind and drops what was written of it, so a stale written form cannot
/// exist. Serialises, compares and prints as its [`NodeKind`].
#[derive(Clone)]
pub struct Kind(Arc<Held>);

#[derive(Clone)]
struct Held {
    kind: NodeKind,
    known: Known,
}

/// What follows from a kind alone, each empty until a render first asks.
#[derive(Clone)]
struct Known {
    written: OnceLock<Arc<Written>>,
    /// The ports of a payload that is its own op ([`NodeKind::stated`]).
    ports: OnceLock<Vec<PortSpec>>,
    /// Set once such a payload has passed its own check.
    valid: OnceLock<()>,
}

impl Known {
    fn nothing() -> Known {
        Known {
            written: OnceLock::new(),
            ports: OnceLock::new(),
            valid: OnceLock::new(),
        }
    }
}

/// What a cache key needs of a payload ([`super::named`]).
pub(crate) struct Written {
    /// SHA-256 of the payload as fed.
    pub(crate) digest: [u8; 32],
    /// Each string value of it, with its key, sorted and each pair once: what
    /// [`super::RenderCache`] looks up outside the payload.
    pub(crate) names: Names,
    /// Of each of `names`' strings, a hash to tell it by in a pass's table:
    /// seeded once a process.
    pub(crate) prints: Vec<u64>,
}

static PRINTS: LazyLock<RandomState> = LazyLock::new(RandomState::new);

#[cfg(test)]
thread_local! {
    /// How many kinds this thread has written.
    static WRITES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Written {
    pub(crate) fn of<T: Serialize + ?Sized>(payload: &T) -> serde_json::Result<Written> {
        #[cfg(test)]
        WRITES.set(WRITES.get() + 1);
        let mut h = Sha256::new();
        let mut names = named::feed(&mut h, payload)?;
        names.sort_unstable();
        names.dedup();
        let prints = names
            .iter()
            .map(|(_, s)| PRINTS.hash_one(s.as_str()))
            .collect();
        Ok(Written {
            digest: h.finalize().into(),
            names,
            prints,
        })
    }

    /// The digest of the node once its `curves` sampled `values`: the stated
    /// digest, then each curve's path and its value's bits. A sample changes
    /// numbers and bools only ([`super::curve::resolve`]), so the names are
    /// the stated ones.
    pub(crate) fn driven(&self, curves: &[ParamCurve], values: &[f64]) -> [u8; 32] {
        let mut h = Sha256::new().chain_update(self.digest);
        for (c, v) in curves.iter().zip(values) {
            h.update((c.path.len() as u64).to_le_bytes());
            h.update(c.path.as_bytes());
            h.update(v.to_bits().to_le_bytes());
        }
        h.finalize().into()
    }
}

impl Kind {
    /// The kind itself: moved out where no clone shares it, else copied.
    pub(crate) fn into_inner(self) -> NodeKind {
        Arc::unwrap_or_clone(self.0).kind
    }

    /// What is written of it, made on first use. A failure is returned, not kept.
    pub(crate) fn written(&self) -> serde_json::Result<Arc<Written>> {
        if let Some(w) = self.0.known.written.get() {
            return Ok(w.clone());
        }
        let w = Arc::new(Written::of(&self.0.kind)?);
        Ok(self.0.known.written.get_or_init(|| w).clone())
    }

    /// The ports of `op`, this kind's.
    pub(crate) fn ports(&self, op: &dyn Op) -> Cow<'_, [PortSpec]> {
        // Kept only for a stated op: no need to ask which this is again.
        if let Some(ports) = self.0.known.ports.get() {
            return Cow::Borrowed(ports);
        }
        match self.0.kind.stated() {
            Some(_) => Cow::Borrowed(self.0.known.ports.get_or_init(|| op.ports())),
            None => Cow::Owned(op.ports()),
        }
    }

    /// Whether `op`, this kind's, is valid: a payload asked once. A refusal is
    /// returned, not kept.
    pub(crate) fn validate(&self, op: &dyn Op) -> Result<(), PixlError> {
        // Set only for a stated op.
        if self.0.known.valid.get().is_some() {
            return Ok(());
        }
        if self.0.kind.stated().is_none() {
            return op.validate();
        }
        op.validate()?;
        self.0.known.valid.get_or_init(|| ());
        Ok(())
    }
}

/// A [`Kind`] seen before, known again only as the very same object: its
/// payload is not kept, and while this lives no other lies at its address.
pub(crate) struct KindMark(Weak<Held>);

impl Kind {
    pub(crate) fn mark(&self) -> KindMark {
        KindMark(Arc::downgrade(&self.0))
    }

    /// Whether this is the object `mark` was made of, unchanged since.
    pub(crate) fn is(&self, mark: &KindMark) -> bool {
        std::ptr::eq(Arc::as_ptr(&self.0), mark.0.as_ptr())
    }
}

impl From<NodeKind> for Kind {
    fn from(kind: NodeKind) -> Kind {
        Kind(Arc::new(Held {
            kind,
            known: Known::nothing(),
        }))
    }
}

impl Deref for Kind {
    type Target = NodeKind;

    fn deref(&self) -> &NodeKind {
        &self.0.kind
    }
}

impl DerefMut for Kind {
    fn deref_mut(&mut self) -> &mut NodeKind {
        let held = Arc::make_mut(&mut self.0);
        held.known = Known::nothing();
        &mut held.kind
    }
}

impl PartialEq for Kind {
    fn eq(&self, other: &Kind) -> bool {
        self.0.kind == other.0.kind
    }
}

impl fmt::Debug for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.kind.fmt(f)
    }
}

impl Serialize for Kind {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.kind.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Kind {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Kind, D::Error> {
        NodeKind::deserialize(d).map(Kind::from)
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for Kind {
    fn inline_schema() -> bool {
        <NodeKind as schemars::JsonSchema>::inline_schema()
    }

    fn schema_name() -> std::borrow::Cow<'static, str> {
        <NodeKind as schemars::JsonSchema>::schema_name()
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        <NodeKind as schemars::JsonSchema>::schema_id()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        <NodeKind as schemars::JsonSchema>::json_schema(generator)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::nodes::constant::Constant;
    use super::super::{
        Curve, Edit, Graph, Node, Output, Placement, RenderRequest, RenderSpan, Resources, Uid,
        Value, apply_edits, render,
    };
    use super::*;
    use crate::par::Threads;
    use crate::time::{Rational, Time};

    fn constant(value: f64) -> Kind {
        NodeKind::Constant(Constant { value }).into()
    }

    /// A graph of one `Constant` holding `value`, output `v`.
    fn graph(value: f64) -> Graph {
        Graph {
            nodes: vec![Node {
                uid: Uid(1),
                name: "c".into(),
                kind: constant(value),
                curves: Vec::new(),
                inputs: Vec::new(),
            }],
            outputs: vec![Output {
                name: "v".into(),
                from: Uid(1),
            }],
        }
    }

    fn digest(g: &Graph) -> [u8; 32] {
        g.nodes[0].kind.written().expect("written").digest
    }

    /// The scalar `g` makes.
    fn made(g: &Graph) -> f64 {
        let report = render(RenderRequest {
            graph: g.clone().into(),
            outputs: vec!["v".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: Threads::Scoped(1),
            limits: None,
            cancel: None,
            cache: None,
            resources: Resources::empty(),
        })
        .expect("rendered");
        match report.outputs[0].1 {
            Value::Scalar(v) => v,
            ref other => panic!("no scalar: {other:?}"),
        }
    }

    #[test]
    fn an_unchanged_graph_is_written_once() {
        let g = graph(1.0);
        let before = WRITES.get();
        assert_eq!(made(&g), 1.0);
        assert_eq!(WRITES.get(), before + 1);
        assert_eq!(made(&g), 1.0);
        assert_eq!(WRITES.get(), before + 1);
    }

    /// Every mutable way in: the two edits (a typed leaf and the JSON round
    /// trip's whole payload), and a host's own assignment and deref.
    #[test]
    fn a_changed_kind_is_written_and_rendered_again() {
        let set = |g: &Graph, path: &str, value| {
            let edit = Edit::SetParam {
                uid: Uid(1),
                path: path.into(),
                value,
            };
            apply_edits(g, &[edit]).expect("applied").0
        };
        let ways: [(&str, &dyn Fn(&mut Graph)); 4] = [
            ("a typed edit", &|g| *g = set(g, "/value", json!(2.0))),
            ("a whole-payload edit", &|g| {
                *g = set(g, "", json!({ "value": 2.0 }))
            }),
            ("an assignment", &|g| g.nodes[0].kind = constant(2.0)),
            ("a mutable deref", &|g| {
                if let NodeKind::Constant(c) = &mut *g.nodes[0].kind {
                    c.value = 2.0;
                }
            }),
        ];
        for (way, change) in ways {
            let mut g = graph(1.0);
            assert_eq!(made(&g), 1.0, "{way}");
            let was = digest(&g);
            let clone = g.clone();
            change(&mut g);
            assert_ne!(digest(&g), was, "{way}");
            assert_eq!(made(&g), 2.0, "{way}");
            // The clone it was shared with keeps its own.
            assert_eq!((digest(&clone), made(&clone)), (was, 1.0), "{way}");
        }
    }

    #[test]
    fn negative_zero_and_a_curve_at_rest() {
        assert_ne!(digest(&graph(0.0)), digest(&graph(-0.0)));
        let stated = constant(1.0).written().expect("written");
        let curve = [ParamCurve {
            path: "/value".into(),
            curve: Curve::Constant(0.0),
        }];
        let at = |v| stated.driven(&curve, &[v]);
        assert_eq!(at(0.5), at(0.5));
        assert_ne!(at(0.0), at(-0.0));
        // Two NaNs may give different samples.
        assert_ne!(at(f64::NAN), at(f64::from_bits(f64::NAN.to_bits() ^ 1)));
    }

    #[test]
    fn a_graph_reads_and_writes_as_before() {
        let uid = "0".repeat(31) + "1";
        let text = format!(
            r#"{{"nodes":[{{"uid":"{uid}","name":"c","kind":{{"Constant":{{"value":1.5}}}},"curves":[],"inputs":[]}}],"outputs":[{{"name":"v","from":"{uid}"}}]}}"#
        );
        let g: Graph = serde_json::from_str(&text).expect("read");
        assert_eq!(g, graph(1.5));
        assert_eq!(serde_json::to_string(&g).expect("written"), text);
    }
}
