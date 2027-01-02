//! `Subgraph`: a whole graph as one node (nested comps, isolated groups,
//! component instances). The outer node's input ports are the inner graph's
//! [`SubgraphInput`] nodes (same names, same types); its one output is the
//! inner graph's output called `output`.
//!
//! Rendering delegates to the inner graph with the executor itself
//! (`graph::render`, one code path): each `SubgraphInput` is replaced, for
//! that render, by a held value — the outer input — through the plug-in
//! seam, so the inner plan, cache-free evaluation and checks are the
//! ordinary ones. Extent and reach come from the inner *plan* (`plan_only`):
//! the extent of `output` given the outer inputs' extents, and for each
//! input the rectangle the inner graph needs of it for the asked output
//! rectangle.
//!
//! **Time.** An outer input is held at the subgraph's own time: an inner
//! time shift (`Retime`, `FrameBlend`, …) applied *to a `SubgraphInput`*
//! would need that input at another time, and is refused at render
//! (`graph` names the node). Time shifts between inner nodes are free. The
//! node is time-varying exactly when anything inside is.
//!
//! **Parameters.** Planning knows an outer input's extent, and its value only
//! when it is a parameter: a parameter the plan must evaluate (one feeding an
//! inner node) from any other `SubgraphInput` is refused (`graph` names the
//! input) under a CPU placement;
//! a device render inlines the graph and needs no refusal.
//!
//! **Cancel.** The inner render is given the outer call's token
//! (`Cancel::token`), so a cancel stops inside the subgraph at the inner
//! plan's own checks, and the inner steps add to the token's progress
//! counters with the outer ones. Extent and reach planning carry none.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::subgraph_input::SubgraphInput;
use crate::error::PixlError;
use crate::graph::curve::Curve;
use crate::graph::plan::{plan_extent, plan_only};
use crate::graph::{
    Arity, EvalCx, Graph, ImageValue, Inputs, NodeKind, Op, Placement, PlanCx, PlaneValue,
    PluginNode, PluginOp, PortSpec, Reach, Rect, RenderRequest, Resources, Uid, Value, ValueType,
    render,
};
use crate::time::Time;

/// The most `Subgraph`s one inside another. Planning, rendering and the
/// payload itself recurse once a level, and planning's cost grows with the
/// depth's cube; layered files and comps nest about ten.
pub const MAX_SUBGRAPH_DEPTH: usize = 32;

/// Whether `graph` nests `Subgraph`s more than `left` deep.
fn nests_past(graph: &Graph, left: usize) -> bool {
    graph.nodes.iter().any(|n| match &*n.kind {
        NodeKind::Subgraph(s) => left == 0 || nests_past(&s.graph, left - 1),
        _ => false,
    })
}

/// A graph used as one node. `output` names one of `graph.outputs`.
///
/// Refused by `output` when the graph has no such output, by `graph` when
/// two `SubgraphInput`s share a name, an inner node is not valid on its own
/// (the executor checks the rest when it renders) or it nests past
/// [`MAX_SUBGRAPH_DEPTH`]. A `Subgraph` may contain `Subgraph`s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Subgraph {
    /// The inner graph; its `SubgraphInput` nodes are this node's inputs.
    pub graph: Box<Graph>,
    /// The name of the inner output this node makes.
    pub output: String,
}

/// An outer input standing in for a `SubgraphInput` during one inner render
/// or plan: its type, its extent, and its value (always for a parameter,
/// for a raster only when it is being evaluated), valid at `at`.
#[derive(Clone)]
struct Held {
    ty: ValueType,
    extent: Option<Rect>,
    value: HeldValue,
    at: Time,
}

/// What a held input knows of its value.
#[derive(Clone)]
enum HeldValue {
    /// Planning, and a raster: only the extent is known.
    Unevaluated,
    /// The outer input's value.
    Known(Value),
}

struct HeldPlugin(Held);

impl PluginOp for HeldPlugin {
    fn build(&self, _params: &serde_json::Value) -> Result<Arc<dyn Op>, PixlError> {
        Ok(Arc::new(self.0.clone()))
    }
}

impl Op for Held {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        self.ty
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(self.extent)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        if cx.plan.at != self.at {
            return Err(PixlError::invalid(
                "graph",
                "an inner node asks a SubgraphInput for another time than the subgraph's; time shifts must sit between inner nodes, not on an input",
            ));
        }
        let HeldValue::Known(value) = self.value.clone() else {
            // Only planning leaves a value unknown, and it evaluates only
            // what makes parameters.
            return Err(PixlError::invalid(
                "graph",
                format!(
                    "SubgraphInput {} feeds a parameter node and is not itself a parameter (planning has no picture or geometry to give it); compute that parameter outside the subgraph",
                    cx.uid
                ),
            ));
        };
        let rect = cx.rect;
        Ok(match (value, rect) {
            (Value::Image(i), Some(r)) => Value::Image(ImageValue::cut(&i, r)?),
            (Value::Plane(p), Some(r)) => Value::Plane(PlaneValue::cut(&p, r)),
            (v, Some(r)) if v.rect().is_some_and(|have| have != r) => {
                return Err(PixlError::unsupported(
                    "subgraph input",
                    "a mosaic input must be asked on its own rectangle",
                ));
            }
            (v, _) => v,
        })
    }
}

impl Subgraph {
    /// The inner `SubgraphInput`s as `(node, name, type)`, in node order.
    fn inputs(&self) -> Vec<(Uid, &SubgraphInput)> {
        self.graph
            .nodes
            .iter()
            .filter_map(|n| {
                if let NodeKind::SubgraphInput(p) = &*n.kind {
                    Some((n.uid, p))
                } else {
                    None
                }
            })
            .collect()
    }

    fn output_uid(&self) -> Option<Uid> {
        self.graph
            .outputs
            .iter()
            .find(|o| o.name == self.output)
            .map(|o| o.from)
    }

    /// The inner ops of every node, borrowed, `None` for a plug-in (unknown
    /// here). A group inside answers for its own.
    fn ops(&self) -> impl Iterator<Item = Option<&dyn Op>> {
        self.graph.nodes.iter().map(|n| match &*n.kind {
            NodeKind::Subgraph(s) => Some(s as &dyn Op),
            kind => kind.stated().map(|op| op as &dyn Op),
        })
    }

    /// The inner graph with every `SubgraphInput` replaced by its held
    /// value, and the resources that serve them.
    fn bound(&self, base: &Resources, held: Vec<Held>) -> (Graph, Resources) {
        let mut graph = (*self.graph).clone();
        let mut resources = base.clone();
        let mut held = held.into_iter();
        for node in &mut graph.nodes {
            if matches!(*node.kind, NodeKind::SubgraphInput(_))
                && let Some(h) = held.next()
            {
                let id = format!("subgraph-input:{}", node.uid);
                resources
                    .plugins
                    .insert(id.clone(), Arc::new(HeldPlugin(h)));
                node.kind = NodeKind::Plugin(PluginNode {
                    id,
                    params: serde_json::Value::Null,
                })
                .into();
            }
        }
        (graph, resources)
    }

    #[expect(clippy::too_many_arguments)]
    fn request(
        &self,
        graph: Graph,
        resources: Resources,
        at: Time,
        span: crate::graph::RenderSpan,
        scale: crate::time::Rational,
        roi: Option<Rect>,
        threads: crate::par::Threads,
        limits: Option<crate::limits::Limits>,
        cancel: Option<Arc<crate::cancel::CancelToken>>,
    ) -> RenderRequest {
        RenderRequest {
            graph: graph.into(),
            outputs: vec![self.output.clone()],
            at,
            span,
            roi,
            scale,
            placement: Placement::Cpu,
            threads,
            limits,
            cancel,
            cache: None,
            resources,
        }
    }

    /// Held stand-ins from a plan context: extents, and parameter values.
    fn held_from_plan(&self, cx: &PlanCx) -> Vec<Held> {
        self.inputs()
            .into_iter()
            .enumerate()
            .map(|(port, (_, p))| Held {
                ty: p.value_type,
                extent: cx.input_extent(port),
                value: cx
                    .value(port)
                    .filter(|_| p.value_type.is_parameter())
                    .map_or(HeldValue::Unevaluated, |v| HeldValue::Known(v.clone())),
                at: cx.at,
            })
            .collect()
    }
}

impl Subgraph {
    /// The type of the inner output, with `plugins` to build it; `Image`
    /// when it cannot be built (the render then refuses by what is missing).
    fn output_type(&self, plugins: &HashMap<String, Arc<dyn PluginOp>>) -> ValueType {
        let inner = self
            .output_uid()
            .and_then(|u| self.graph.nodes.iter().find(|n| n.uid == u));
        match inner.map(|n| &*n.kind) {
            // Walked, not built: building a nested one asks this again.
            Some(NodeKind::Subgraph(s)) => s.output_type(plugins),
            kind => kind
                .and_then(|k| match k.stated() {
                    Some(op) => Some(op.output()),
                    None => k.op(plugins, "graph").ok().map(|op| op.output()),
                })
                .unwrap_or(ValueType::Image),
        }
    }

    /// This node's op in a graph rendered with `plugins`: itself, unless only
    /// they tell its output's type.
    pub(crate) fn resolved(&self, plugins: &HashMap<String, Arc<dyn PluginOp>>) -> Arc<dyn Op> {
        let output = self.output_type(plugins);
        if output == Op::output(self) {
            Arc::new(self.clone())
        } else {
            Arc::new(Typed {
                of: self.clone(),
                output,
            })
        }
    }
}

/// A `Subgraph` whose output is a plug-in's: the type only the plug-in knows,
/// everything else the subgraph's.
struct Typed {
    of: Subgraph,
    output: ValueType,
}

impl Op for Typed {
    fn ports(&self) -> Vec<PortSpec> {
        self.of.ports()
    }

    fn output(&self) -> ValueType {
        self.output
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.of.validate()
    }

    fn time_varying(&self) -> bool {
        self.of.time_varying()
    }

    fn exact(&self) -> bool {
        self.of.exact()
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        self.of.extent(cx)
    }

    fn reach(&self, out: Rect, port: usize, cx: &PlanCx) -> Reach {
        self.of.reach(out, port, cx)
    }

    fn reaches(&self, out: Rect, ports: &[usize], cx: &PlanCx, into: &mut Vec<Reach>) {
        self.of.reaches(out, ports, cx, into);
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        self.of.eval(cx, inputs)
    }
}

impl Op for Subgraph {
    /// A name twice makes one port: the edges are then accepted and
    /// `validate` refuses by `graph`, as a device render does.
    fn ports(&self) -> Vec<PortSpec> {
        let inputs = self.inputs();
        inputs
            .iter()
            .enumerate()
            .filter(|(i, (_, p))| !inputs[..*i].iter().any(|(_, q)| q.name == p.name))
            .map(|(_, (_, p))| PortSpec::new(&p.name, p.value_type, Arity::Required))
            .collect()
    }

    fn output(&self) -> ValueType {
        self.output_type(&HashMap::new())
    }

    fn validate(&self) -> Result<(), PixlError> {
        if nests_past(&self.graph, MAX_SUBGRAPH_DEPTH - 1) {
            return Err(PixlError::invalid(
                "graph",
                format!("Subgraphs nest more than {MAX_SUBGRAPH_DEPTH} deep"),
            ));
        }
        if self.output_uid().is_none() {
            return Err(PixlError::invalid(
                "output",
                format!("the inner graph has no output named {:?}", self.output),
            ));
        }
        let inputs = self.inputs();
        for (i, (_, p)) in inputs.iter().enumerate() {
            p.validate()
                .map_err(|e| crate::graph::under(e, &format!("graph.inputs[{i}]")))?;
            if inputs[..i].iter().any(|(_, q)| q.name == p.name) {
                return Err(PixlError::invalid(
                    "graph",
                    format!("two SubgraphInputs are named {:?}", p.name),
                ));
            }
        }
        Ok(())
    }

    fn time_varying(&self) -> bool {
        let curved = self.graph.nodes.iter().any(|n| {
            n.curves
                .iter()
                .any(|c| !matches!(c.curve, Curve::Constant(_)))
        });
        curved || self.ops().any(|op| op.is_none_or(|o| o.time_varying()))
    }

    fn exact(&self) -> bool {
        self.ops().all(|op| op.is_some_and(|o| o.exact()))
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let (graph, resources) = self.bound(cx.resources, self.held_from_plan(cx));
        let req = self.request(
            graph,
            resources,
            cx.at,
            cx.span,
            cx.scale,
            None,
            crate::par::Threads::Scoped(1),
            None,
            None,
        );
        let target = self
            .output_uid()
            .ok_or_else(|| PixlError::invalid("output", "no such inner output"))?;
        plan_extent(&req, (target, cx.at)).map_err(|e| crate::graph::under(e, "graph"))
    }

    fn reach(&self, out: Rect, port: usize, cx: &PlanCx) -> Reach {
        let mut one = Vec::with_capacity(1);
        self.reaches(out, &[port], cx, &mut one);
        one.pop().unwrap_or(Reach::Whole)
    }

    /// One inner plan answers every port.
    fn reaches(&self, out: Rect, ports: &[usize], cx: &PlanCx, into: &mut Vec<Reach>) {
        let (graph, resources) = self.bound(cx.resources, self.held_from_plan(cx));
        let req = self.request(
            graph,
            resources,
            cx.at,
            cx.span,
            cx.scale,
            Some(out),
            crate::par::Threads::Scoped(1),
            None,
            None,
        );
        let inputs = self.inputs();
        let report = self
            .output_uid()
            .and_then(|t| plan_only(&req, (t, cx.at), Some(out)).ok());
        into.extend(ports.iter().map(|&port| match (&report, inputs.get(port)) {
            (Some(report), Some((input, _))) => match report.rects.get(input) {
                Some(r) => Reach::Rect(*r),
                None => Reach::Rect(Rect::new(out.x, out.y, 0, 0)),
            },
            // The inner graph's render refuses what its plan did.
            _ => Reach::Whole,
        }));
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        cx.cancel.check(&cx.field)?;
        let held = self
            .inputs()
            .into_iter()
            .enumerate()
            .map(|(port, (_, p))| {
                inputs
                    .one(port)
                    .map(|v| Held {
                        ty: p.value_type,
                        extent: cx.plan.input_extent(port),
                        value: HeldValue::Known((*v).clone()),
                        at: cx.plan.at,
                    })
                    .ok_or_else(|| {
                        PixlError::invariant(&cx.field, format!("input {:?} has no value", p.name))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (graph, resources) = self.bound(cx.plan.resources, held);
        let req = self.request(
            graph,
            resources,
            cx.plan.at,
            cx.plan.span,
            cx.plan.scale,
            cx.rect,
            cx.threads.clone(),
            cx.limits.copied(),
            cx.cancel.token(),
        );
        let report = render(req).map_err(|e| crate::graph::under(e, "graph"))?;
        report
            .outputs
            .into_iter()
            .next()
            .map(|(_, v)| v)
            .ok_or_else(|| PixlError::invariant(&cx.field, "the inner graph made no output"))
    }
}
