//! Design tokens, components and vector networks.
//!
//! Modelled on storytold/figcraft's variables (`crates/doc/src/styles.rs`):
//! named modes, a value per mode, aliases to other variables and scopes
//! naming what a variable is offered for.
//!
//! Pixl adaptations, stated plainly:
//!
//! - A figcraft collection is one [`TokenSet`]: its modes are a flat list of
//!   [`ModeDef`]s (a group and its options, e.g. `theme = [light, dark]`),
//!   and a *selection* is a `BTreeMap<group, option>`. A variable's entry key
//!   for a selection is the canonical join, groups sorted (the map's order),
//!   `"group=option;group=option"`; the empty selection's key is `""`. A
//!   variable resolves by that exact key: there is no fallback entry and no
//!   default in disguise, so a missing key is refused naming the variable and
//!   the selection — never a guess.
//! - Figma/figcraft scopes are picker filters over many fields. Pixl keeps
//!   one [`Variable::scope`] string (or `None` = any) and enforces it only at
//!   binding time, in [`token_edits`]: a binding that states a scope binds
//!   only a variable stating the same scope.
//! - Tokens change a graph as edits ([`token_edits`]). A component is a
//!   `Graph` and an instance a `Subgraph` node ([`instantiate_component`],
//!   [`detach_instance`]).
//! - A [`VectorNetwork`] is points joined by segments; [`network_to_nodes`]
//!   paints it.

use std::collections::{BTreeMap, HashMap};

use crate::document::{FillRule, Knot, PathOp, Subpath, VectorPath};
use crate::error::PixlError;

// ---------------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------------

/// The kind of a [`Variable`]'s value. [`TokenValue::Alias`] is exempt from
/// the kind match: it is resolved before its type is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TokenKind {
    Colour,
    Number,
    Text,
    Boolean,
}

impl TokenKind {
    fn name(self) -> &'static str {
        match self {
            TokenKind::Colour => "colour",
            TokenKind::Number => "number",
            TokenKind::Text => "text",
            TokenKind::Boolean => "boolean",
        }
    }

    fn matches(self, value: &TokenValue) -> bool {
        matches!(
            (self, value),
            (TokenKind::Colour, TokenValue::Colour(_))
                | (TokenKind::Number, TokenValue::Number(_))
                | (TokenKind::Text, TokenValue::Text(_))
                | (TokenKind::Boolean, TokenValue::Boolean(_))
        )
    }
}

/// One token value. [`TokenValue::Alias`] names another variable, resolved
/// in the same selection; alias chains are followed by [`resolve_scoped`] and a
/// cycle is refused naming the chain.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TokenValue {
    /// A linear PixlRGB triple, like every colour in `document`.
    Colour([f32; 3]),
    Number(f32),
    Text(String),
    Boolean(bool),
    Alias(String),
}

/// One named mode group: `group` (e.g. `"theme"`) and the `options` it may
/// take (`["light", "dark"]`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModeDef {
    pub group: String,
    pub options: Vec<String>,
}

/// The modes in force: group → chosen option. Its canonical key (see the
/// module docs) joins the pairs sorted by group as `"group=option;…"`.
pub type ModeSelection = BTreeMap<String, String>;

/// The canonical key of a selection: `"group=option"` pairs joined by `;`,
/// groups sorted (a `BTreeMap` already iterates so). The empty selection's
/// key is `""`.
pub fn mode_key(selection: &ModeSelection) -> String {
    selection
        .iter()
        .map(|(g, o)| format!("{g}={o}"))
        .collect::<Vec<_>>()
        .join(";")
}

/// One design token: a name, a kind, and a value per exact mode key (the
/// empty selection's canonical key is `""`). There is no fallback entry: a
/// selection whose key is absent is refused. When [`Variable::alias`] is
/// `Some`, the variable always resolves through that target (in the same
/// selection) and its `values` are ignored — it may then be empty. A
/// per-mode [`TokenValue::Alias`] entry does the same for that mode only.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Variable {
    pub name: String,
    pub value_type: TokenKind,
    pub values: HashMap<String, TokenValue>,
    /// When set, resolution follows this variable name instead of `values`.
    pub alias: Option<String>,
    /// The one scope this variable may be bound for (e.g. `"opacity"`), or
    /// `None` for any. Enforced by [`token_edits`], not by [`resolve_scoped`] with no scope.
    pub scope: Option<String>,
}

/// A set of tokens: the mode groups they vary over and the variables.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TokenSet {
    pub modes: Vec<ModeDef>,
    pub variables: Vec<Variable>,
}

impl TokenValue {
    fn kind_of(&self) -> TokenKind {
        match self {
            TokenValue::Colour(_) => TokenKind::Colour,
            TokenValue::Number(_) => TokenKind::Number,
            TokenValue::Text(_) => TokenKind::Text,
            TokenValue::Boolean(_) => TokenKind::Boolean,
            // Only named in a message; an alias reaching here is between two
            // variables, never the value being classified for a kind.
            TokenValue::Alias(_) => TokenKind::Text,
        }
    }
}

fn variable_index(tokens: &TokenSet, name: &str) -> Option<usize> {
    tokens.variables.iter().position(|v| v.name == name)
}

fn validate_selection(tokens: &TokenSet, selection: &ModeSelection) -> Result<(), PixlError> {
    for (group, option) in selection {
        match tokens.modes.iter().find(|m| &m.group == group) {
            None => {
                return Err(PixlError::invalid(
                    "selection",
                    format!(
                        "mode group {group:?} is not in tokens.modes — state a group the set defines"
                    ),
                ));
            }
            Some(def) if !def.options.iter().any(|o| o == option) => {
                return Err(PixlError::invalid(
                    "selection",
                    format!(
                        "option {option:?} is not one of mode group {group:?}'s options ({}) — state one of them",
                        def.options.join(", ")
                    ),
                ));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// The value of the variable `name` in `selection`, aliases followed. When
/// `scope` is `Some`, the named variable must state exactly that
/// [`Variable::scope`] (an alias target's scope is not consulted); `None`
/// accepts any variable.
pub fn resolve_scoped(
    tokens: &TokenSet,
    name: &str,
    selection: &ModeSelection,
    scope: Option<&str>,
) -> Result<TokenValue, PixlError> {
    validate_selection(tokens, selection)?;
    let key = mode_key(selection);
    if let Some(want) = scope {
        match variable_index(tokens, name) {
            Some(i) if tokens.variables[i].scope.as_deref() == Some(want) => {}
            Some(i) => {
                return Err(PixlError::invalid(
                    "scope",
                    format!(
                        "variable {name:?} (tokens.variables[{i}]) states scope {:?}, not {want:?} — bind it for its own scope, or state no scope on the binding",
                        tokens.variables[i].scope
                    ),
                ));
            }
            None => {
                return Err(PixlError::invalid(
                    "tokens.variables",
                    format!(
                        "variable {name:?} is not in this token set — state an existing variable"
                    ),
                ));
            }
        }
    }
    let mut chain: Vec<String> = Vec::new();
    let mut current: String = name.to_string();
    loop {
        if chain.iter().any(|n| n == &current) {
            let shown = chain
                .iter()
                .cloned()
                .chain(std::iter::once(current.clone()))
                .collect::<Vec<_>>()
                .join(" -> ");
            return Err(PixlError::invalid(
                "tokens.variables.alias",
                format!(
                    "alias cycle resolving {name:?}: {shown} — break the cycle by stating a concrete value at one link"
                ),
            ));
        }
        let Some(i) = variable_index(tokens, &current) else {
            return Err(PixlError::invalid(
                "tokens.variables",
                format!(
                    "variable {current:?} is not in this token set (chain: {}) — state an existing variable",
                    chain.join(" -> ")
                ),
            ));
        };
        chain.push(current.clone());
        let var = &tokens.variables[i];
        let field = format!("tokens.variables[{i}]");
        // A whole-variable alias takes precedence over any per-mode entry.
        let entry: TokenValue = if let Some(target) = &var.alias {
            TokenValue::Alias(target.clone())
        } else {
            match var.values.get(&key) {
                Some(v) => v.clone(),
                None => {
                    return Err(PixlError::invalid(
                        &field,
                        format!(
                            "variable {current:?} has no value for selection key {key:?} — state values[{key:?}] for this selection (there is no implicit default)"
                        ),
                    ));
                }
            }
        };
        match entry {
            TokenValue::Alias(target) => {
                match variable_index(tokens, &target) {
                    None => {
                        return Err(PixlError::invalid(
                            "tokens.variables.alias",
                            format!(
                                "variable {current:?} aliases {target:?}, which is not a variable in this set — state an existing variable"
                            ),
                        ));
                    }
                    Some(j) if tokens.variables[j].value_type != var.value_type => {
                        return Err(PixlError::invalid(
                            "tokens.variables.alias",
                            format!(
                                "variable {current:?} ({}) aliases {target:?} ({}), a different kind — an alias target must have the same kind as the variable aliasing it",
                                var.value_type.name(),
                                tokens.variables[j].value_type.name()
                            ),
                        ));
                    }
                    Some(_) => {}
                }
                current = target;
            }
            concrete => {
                if !var.value_type.matches(&concrete) {
                    return Err(PixlError::invalid(
                        &field,
                        format!(
                            "variable {current:?} is a {} but its resolved entry is a {} value — state a value of the variable's kind",
                            var.value_type.name(),
                            concrete.kind_of().name()
                        ),
                    ));
                }
                return Ok(concrete);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Vector networks
// ---------------------------------------------------------------------------

/// The cubic handles of one curved network segment, as absolute
/// layer-space coordinates (not offsets from the endpoints).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NetCurve {
    pub ctrl_a: [f32; 2],
    pub ctrl_b: [f32; 2],
}

/// One connection between two network points. `curve: None` is straight.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NetSegment {
    pub from: usize,
    pub to: usize,
    pub curve: Option<NetCurve>,
}

/// A point-and-segment graph, the editable form of a stroked vector path:
/// junctions are points of degree ≥ 3 (see [`point_degrees`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VectorNetwork {
    pub points: Vec<[f32; 2]>,
    pub segments: Vec<NetSegment>,
}

/// Whether a network is well formed: every point finite, every segment's
/// endpoints in range and distinct, every curve handle finite. A segment
/// stated twice (in either direction) is allowed — parallel connections
/// are a caller's choice, and each counts toward its endpoints' degrees.
pub fn validate_network(net: &VectorNetwork) -> Result<(), PixlError> {
    for (i, p) in net.points.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(PixlError::invalid(
                &format!("points[{i}]"),
                format!("point {i} has a non-finite coordinate — state finite coordinates"),
            ));
        }
    }
    for (i, seg) in net.segments.iter().enumerate() {
        let field = format!("segments[{i}]");
        if seg.from >= net.points.len() || seg.to >= net.points.len() {
            return Err(PixlError::invalid(
                &field,
                format!(
                    "segment {i} runs {} → {}, outside the {} stated point(s) — state endpoints within the points",
                    seg.from,
                    seg.to,
                    net.points.len()
                ),
            ));
        }
        if seg.from == seg.to {
            return Err(PixlError::invalid(
                &field,
                format!(
                    "segment {i} joins point {} to itself — state two distinct endpoints",
                    seg.from
                ),
            ));
        }
        if let Some(curve) = &seg.curve
            && !curve
                .ctrl_a
                .iter()
                .chain(curve.ctrl_b.iter())
                .all(|v| v.is_finite())
        {
            return Err(PixlError::invalid(
                &format!("{field}.curve"),
                format!(
                    "segment {i}'s curve handles have a non-finite coordinate — state finite coordinates"
                ),
            ));
        }
    }
    Ok(())
}

/// How many segments touch each point, in point order. A segment counts
/// once at each end.
pub fn point_degrees(net: &VectorNetwork) -> Vec<usize> {
    let mut degrees = vec![0usize; net.points.len()];
    for seg in &net.segments {
        if seg.from < degrees.len() {
            degrees[seg.from] += 1;
        }
        if seg.to < degrees.len() {
            degrees[seg.to] += 1;
        }
    }
    degrees
}

fn corner(p: [f32; 2]) -> Knot {
    Knot {
        anchor: p,
        in_ctrl: p,
        out_ctrl: p,
    }
}

fn circle_subpath(centre: [f32; 2], radius: f32) -> Subpath {
    const KAPPA: f32 = 0.552_284_7;
    let (cx, cy) = (centre[0], centre[1]);
    let (r, k) = (radius, KAPPA * radius);
    Subpath {
        closed: true,
        knots: vec![
            Knot {
                anchor: [cx, cy - r],
                in_ctrl: [cx - k, cy - r],
                out_ctrl: [cx + k, cy - r],
            },
            Knot {
                anchor: [cx + r, cy],
                in_ctrl: [cx + r, cy - k],
                out_ctrl: [cx + r, cy + k],
            },
            Knot {
                anchor: [cx, cy + r],
                in_ctrl: [cx + k, cy + r],
                out_ctrl: [cx - k, cy + r],
            },
            Knot {
                anchor: [cx - r, cy],
                in_ctrl: [cx - r, cy + k],
                out_ctrl: [cx - r, cy - k],
            },
        ],
        op: PathOp::Combine,
    }
}

/// Every segment of a (valid) network as its own open subpath: a straight
/// segment is two corner knots, a curved one two knots carrying
/// `ctrl_a`/`ctrl_b`. Stroke it; this is the network's line work.
pub fn network_stroke_path(net: &VectorNetwork) -> VectorPath {
    VectorPath {
        subpaths: net
            .segments
            .iter()
            .map(|seg| {
                let p0 = net.points[seg.from];
                let p3 = net.points[seg.to];
                let knots = match seg.curve {
                    None => vec![corner(p0), corner(p3)],
                    Some(curve) => vec![
                        Knot {
                            anchor: p0,
                            in_ctrl: p0,
                            out_ctrl: curve.ctrl_a,
                        },
                        Knot {
                            anchor: p3,
                            in_ctrl: curve.ctrl_b,
                            out_ctrl: p3,
                        },
                    ],
                };
                Subpath {
                    closed: false,
                    knots,
                    op: PathOp::Combine,
                }
            })
            .collect(),
        fill_rule: FillRule::NonZero,
        inverted: false,
    }
}

/// One disc of `radius` at every point of degree 3 or more (a junction) of
/// a (valid) network. Fill it; a network with no junction makes no subpath.
pub fn network_junction_path(net: &VectorNetwork, radius: f32) -> VectorPath {
    VectorPath {
        subpaths: net
            .points
            .iter()
            .zip(point_degrees(net))
            .filter(|(_, d)| *d >= 3)
            .map(|(p, _)| circle_subpath(*p, radius))
            .collect(),
        fill_rule: FillRule::NonZero,
        inverted: false,
    }
}

// ---------------------------------------------------------------------------
// On the graph: token edits, components, networks
// ---------------------------------------------------------------------------

/// The design system as pure functions over a [`Graph`](crate::graph::Graph).
///
/// - **Tokens** bind to `(node, payload path)`: [`token_edits`] resolves
///   them in a mode selection and returns [`Edit::SetParam`]s.
/// - **A component is a `Graph`** (its `SubgraphInput` nodes are its slots
///   and inputs, one named output is its picture); **an instance is a
///   `Subgraph` node** holding the main's graph with the instance's
///   overrides applied. Overrides are [`Edit`]s the host keeps beside the
///   instance; [`instantiate_component`] reapplies them to a changed main,
///   reporting the ones whose target vanished. Variants are separate
///   component graphs (or a `Switch` between them); a text, boolean or swap
///   property is an override on the payload leaf that carries it.
/// - **A page is just a `Graph`**: project and page files are the host's.
pub mod on_graph {
    use std::collections::HashMap;

    use serde::{Deserialize, Serialize};

    use super::{ModeSelection, TokenKind, TokenSet, TokenValue, resolve_scoped};
    use crate::error::PixlError;
    use crate::graph::curve::payload_mut;
    use crate::graph::edit::{Edit, apply_edits};
    use crate::graph::nodes::subgraph::Subgraph;
    use crate::graph::{Graph, Node, NodeKind, Output, Uid};

    /// Which variable scopes a binding accepts.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub enum ScopeRule {
        /// Any variable.
        Any,
        /// Only a variable stating exactly this scope.
        Exactly(String),
    }

    /// Bind one payload leaf to one token.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct GraphBinding {
        /// The node whose payload is bound.
        pub node: Uid,
        /// The leaf, a JSON pointer into the payload (`/opacity`, `/rgb`).
        pub path: String,
        /// The variable to resolve.
        pub token: String,
        pub scope: ScopeRule,
    }

    /// What a token resolves to as the JSON leaf it sets.
    fn token_json(v: &TokenValue, field: &str) -> Result<serde_json::Value, PixlError> {
        match v {
            TokenValue::Colour(c) if c.iter().all(|x| x.is_finite()) => Ok(serde_json::json!(c)),
            TokenValue::Number(n) if n.is_finite() => Ok(serde_json::json!(n)),
            TokenValue::Colour(_) | TokenValue::Number(_) => Err(PixlError::invalid(
                field,
                "the token resolved to a non-finite number",
            )),
            TokenValue::Text(t) => Ok(serde_json::json!(t)),
            TokenValue::Boolean(b) => Ok(serde_json::json!(b)),
            TokenValue::Alias(_) => Err(PixlError::invariant(field, "resolve returned an alias")),
        }
    }

    /// Whether the payload leaf `current` holds what a token of `kind` sets.
    fn leaf_takes(kind: TokenKind, current: &serde_json::Value) -> bool {
        match kind {
            TokenKind::Colour => current
                .as_array()
                .is_some_and(|a| a.len() == 3 && a.iter().all(serde_json::Value::is_number)),
            TokenKind::Number => current.is_number(),
            TokenKind::Text => current.is_string(),
            TokenKind::Boolean => current.is_boolean(),
        }
    }

    /// The edits that set every binding's leaf to its token's value in
    /// `mode`. Refused by `bindings[i].token` when the token does not
    /// resolve (or states another scope), by `bindings[i].node` when the
    /// graph has no such node, and by `bindings[i].path` when the payload has
    /// no such leaf or the leaf is not of the token's kind (a colour is a
    /// 3-number leaf, a number a number, text a string, a boolean a bool).
    pub fn token_edits(
        graph: &Graph,
        tokens: &TokenSet,
        mode: &ModeSelection,
        bindings: &[GraphBinding],
    ) -> Result<Vec<Edit>, PixlError> {
        let mut edits = Vec::with_capacity(bindings.len());
        for (i, b) in bindings.iter().enumerate() {
            let field = |what: &str| format!("bindings[{i}].{what}");
            let scope = match &b.scope {
                ScopeRule::Any => None,
                ScopeRule::Exactly(s) => Some(s.as_str()),
            };
            let value = resolve_scoped(tokens, &b.token, mode, scope).map_err(|e| match e {
                PixlError::InvalidRequest { detail, .. } => {
                    PixlError::invalid(&field("token"), format!("token {:?}: {detail}", b.token))
                }
                other => other,
            })?;
            let node = graph
                .nodes
                .iter()
                .find(|n| n.uid == b.node)
                .ok_or_else(|| {
                    PixlError::invalid(&field("node"), format!("no node has uid {}", b.node))
                })?;
            let mut doc = serde_json::to_value(&node.kind)
                .map_err(|e| PixlError::invalid(&field("node"), e))?;
            let leaf = payload_mut(&mut doc)
                .and_then(|p| p.pointer(&b.path))
                .ok_or_else(|| {
                    PixlError::invalid(&field("path"), "names no field of the node's payload")
                })?;
            let kind = match &value {
                TokenValue::Colour(_) => TokenKind::Colour,
                TokenValue::Number(_) => TokenKind::Number,
                TokenValue::Text(_) => TokenKind::Text,
                TokenValue::Boolean(_) => TokenKind::Boolean,
                TokenValue::Alias(_) => {
                    return Err(PixlError::invariant(
                        &field("token"),
                        "resolve returned an alias",
                    ));
                }
            };
            if !leaf_takes(kind, leaf) {
                return Err(PixlError::invalid(
                    &field("path"),
                    format!(
                        "the leaf holds {leaf}, which a {} token cannot set",
                        kind.name()
                    ),
                ));
            }
            edits.push(Edit::SetParam {
                uid: b.node,
                path: b.path.clone(),
                value: token_json(&value, &field("token"))?,
            });
        }
        Ok(edits)
    }

    /// An override that no longer applies to the main graph.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct DanglingOverride {
        /// Its index in the overrides stated.
        pub index: usize,
        /// Why it does not apply (the target node or leaf is gone, or the
        /// value no longer fits).
        pub detail: String,
    }

    /// What an instantiation or a push did with the overrides: the ones that
    /// applied are counted, the ones that did not are named (never an error:
    /// overrides survive a main that changed).
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct OverrideReport {
        pub applied: usize,
        pub dangling: Vec<DanglingOverride>,
    }

    /// `overrides` applied one by one to `main`; each that fails is dangling.
    fn apply_overrides(main: &Graph, overrides: &[Edit]) -> (Graph, OverrideReport) {
        let mut g = main.clone();
        let mut report = OverrideReport {
            applied: 0,
            dangling: Vec::new(),
        };
        for (index, e) in overrides.iter().enumerate() {
            match apply_edits(&g, std::slice::from_ref(e)) {
                Ok((next, _)) => {
                    g = next;
                    report.applied += 1;
                }
                Err(err) => report.dangling.push(DanglingOverride {
                    index,
                    detail: err.to_string(),
                }),
            }
        }
        (g, report)
    }

    /// An instance of the component `main`: a `Subgraph` node payload whose
    /// inner graph is `main` with `overrides` applied. Refused by `output`
    /// when `main` has no output of that name.
    pub fn instantiate_component(
        main: &Graph,
        output: &str,
        overrides: &[Edit],
    ) -> Result<(Subgraph, OverrideReport), PixlError> {
        if !main.outputs.iter().any(|o| o.name == output) {
            return Err(PixlError::invalid(
                "output",
                format!("the component has no output named {output:?}"),
            ));
        }
        let (graph, report) = apply_overrides(main, overrides);
        Ok((
            Subgraph {
                graph: Box::new(graph),
                output: output.to_string(),
            },
            report,
        ))
    }

    /// What [`reset_overrides`] drops.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub enum ResetScope {
        /// Every override.
        All,
        /// Every override on one inner node.
        Node(Uid),
        /// The overrides of one payload leaf (or curve) of one inner node.
        Leaf { node: Uid, path: String },
    }

    /// The overrides left once `scope` is reset to the main's values.
    pub fn reset_overrides(overrides: &[Edit], scope: &ResetScope) -> Vec<Edit> {
        let hit = |e: &Edit| match (scope, e) {
            (ResetScope::All, _) => true,
            (ResetScope::Node(n), e) => edit_node(e) == Some(*n),
            (
                ResetScope::Leaf { node, path },
                Edit::SetParam { uid, path: p, .. } | Edit::SetCurve { uid, path: p, .. },
            ) => uid == node && p == path,
            (ResetScope::Leaf { .. }, _) => false,
        };
        overrides.iter().filter(|e| !hit(e)).cloned().collect()
    }

    /// The node an edit changes, when it names one.
    fn edit_node(e: &Edit) -> Option<Uid> {
        match e {
            Edit::SetParam { uid, .. }
            | Edit::SetCurve { uid, .. }
            | Edit::RemoveNode { uid }
            | Edit::TakeNode { uid }
            | Edit::Connect { uid, .. }
            | Edit::Rename { uid, .. }
            | Edit::MoveNode { uid, .. }
            | Edit::ReplaceNode { uid, .. } => Some(*uid),
            Edit::AddNode { node, .. } => Some(node.uid),
            Edit::SetOutput { .. } | Edit::SetOutputs { .. } => None,
        }
    }

    /// The main with `overrides` made part of it (the ones whose target is
    /// gone are reported and left out). The instance then carries no
    /// overrides.
    pub fn push_overrides_to_main(main: &Graph, overrides: &[Edit]) -> (Graph, OverrideReport) {
        apply_overrides(main, overrides)
    }

    /// The edits that turn the instance `instance` (a `Subgraph` node of
    /// `outer`) into ordinary nodes of `outer`: its inner nodes are added
    /// (ids derived from the instance's and their own), each inner
    /// `SubgraphInput` becomes a wire to what the instance's port was
    /// connected to, whatever read the instance now reads the inner output,
    /// and the instance is removed. Refused by `instance` when it is not a
    /// `Subgraph`, has curves of its own or an input port with no edge, or its
    /// output is missing.
    pub fn detach_instance(outer: &Graph, instance: Uid) -> Result<Vec<Edit>, PixlError> {
        let bad = |d: String| PixlError::invalid("instance", d);
        let node = outer
            .nodes
            .iter()
            .find(|n| n.uid == instance)
            .ok_or_else(|| bad(format!("no node has uid {instance}")))?;
        let NodeKind::Subgraph(sub) = &node.kind else {
            return Err(bad(format!(
                "{instance} is a {}, not a Subgraph",
                node.kind.name()
            )));
        };
        if !node.curves.is_empty() {
            return Err(bad(format!(
                "{instance} has curves of its own, which address the instance; state them on its inner nodes"
            )));
        }
        let inner_out = sub
            .graph
            .outputs
            .iter()
            .find(|o| o.name == sub.output)
            .map(|o| o.from)
            .ok_or_else(|| bad(format!("the instance has no output named {:?}", sub.output)))?;
        let mut wires: HashMap<Uid, Uid> = HashMap::new();
        for n in &sub.graph.nodes {
            if let NodeKind::SubgraphInput(p) = &n.kind {
                let from = node
                    .inputs
                    .iter()
                    .find(|i| i.port == p.name)
                    .map(|i| i.from)
                    .ok_or_else(|| bad(format!("the input port {:?} has no edge", p.name)))?;
                wires.insert(n.uid, from);
            }
        }
        let renamed = |u: Uid| {
            wires
                .get(&u)
                .copied()
                .unwrap_or_else(|| Uid::derive(instance, &u.to_string()))
        };
        let mut edits = Vec::new();
        let added = sub
            .graph
            .nodes
            .iter()
            .filter(|n| !wires.contains_key(&n.uid));
        for (index, n) in (outer.nodes.len()..).zip(added) {
            edits.push(Edit::AddNode {
                node: Node {
                    uid: renamed(n.uid),
                    name: n.name.clone(),
                    kind: n.kind.clone(),
                    curves: n
                        .curves
                        .iter()
                        .map(|c| crate::graph::ParamCurve {
                            path: c.path.clone(),
                            curve: c.curve.remapped(&renamed),
                        })
                        .collect(),
                    inputs: n
                        .inputs
                        .iter()
                        .map(|i| crate::graph::Input {
                            port: i.port.clone(),
                            from: renamed(i.from),
                        })
                        .collect(),
                },
                index,
            });
        }
        let result = renamed(inner_out);
        let to_result = |u: Uid| if u == instance { result } else { u };
        for n in outer.nodes.iter().filter(|n| n.uid != instance) {
            let reads = n.inputs.iter().any(|i| i.from == instance)
                || n.curves.iter().any(|c| c.curve.refs().contains(&instance));
            if reads {
                let mut n = n.clone();
                for i in &mut n.inputs {
                    i.from = to_result(i.from);
                }
                for c in &mut n.curves {
                    c.curve = c.curve.remapped(&to_result);
                }
                edits.push(Edit::ReplaceNode {
                    uid: n.uid,
                    node: n,
                });
            }
        }
        if outer.outputs.iter().any(|o| o.from == instance) {
            edits.push(Edit::SetOutputs {
                outputs: outer
                    .outputs
                    .iter()
                    .map(|o| Output {
                        name: o.name.clone(),
                        from: to_result(o.from),
                    })
                    .collect(),
            });
        }
        edits.push(Edit::RemoveNode { uid: instance });
        Ok(edits)
    }

    /// A vector network as nodes painting `canvas`: its segments stroked with
    /// `stroke`, a disc (radius half the stroke's width) filled with `fill`
    /// at every junction, composited over the strokes. Returns the picture's
    /// node, or `None` for a network with no segments (nothing to paint).
    /// Refused as [`validate_network`](super::validate_network) refuses, and by
    /// `stroke.width` unless it is finite and above 0.
    pub fn network_to_nodes(
        net: &super::VectorNetwork,
        fill: &crate::document::VectorPaint,
        stroke: &crate::document::VectorStroke,
        canvas: [u32; 2],
        path: &str,
        b: &mut crate::graph::lower::LowerBuilder,
    ) -> Result<Option<Uid>, PixlError> {
        use crate::graph::nodes::composite::Composite;
        use crate::graph::nodes::document::vector_network_paths::{
            NetworkPart, VectorNetworkPaths,
        };
        use crate::graph::nodes::document::{vector_fill::VectorFill, vector_stroke::VectorStroke};
        super::validate_network(net)?;
        if !stroke.width.is_finite() || stroke.width <= 0.0 {
            return Err(PixlError::invalid(
                "stroke.width",
                "must be finite and above 0 (it states the junction radius)",
            ));
        }
        if net.segments.is_empty() {
            return Ok(None);
        }
        let mut part = |name: &str, part: NetworkPart| {
            b.add(
                &format!("{path}/{name}"),
                NodeKind::VectorNetworkPaths(VectorNetworkPaths {
                    network: net.clone(),
                    part,
                }),
                &[],
                Vec::new(),
            )
        };
        let lines = part("segments", NetworkPart::Segments);
        let discs = (super::point_degrees(net).iter().any(|d| *d >= 3)).then(|| {
            part(
                "junctions",
                NetworkPart::Junctions {
                    radius: stroke.width / 2.0,
                },
            )
        });
        let stroked = b.add(
            &format!("{path}/stroke"),
            NodeKind::VectorStroke(VectorStroke {
                canvas,
                stroke: stroke.clone(),
            }),
            &[("geometry", lines)],
            Vec::new(),
        );
        let Some(discs) = discs else {
            return Ok(Some(stroked));
        };
        let filled = b.add(
            &format!("{path}/fill"),
            NodeKind::VectorFill(VectorFill {
                canvas,
                paint: fill.clone(),
            }),
            &[("geometry", discs)],
            Vec::new(),
        );
        Ok(Some(b.add(
            &format!("{path}/picture"),
            NodeKind::Composite(Composite {
                blend: crate::color::grade::Blend::NORMAL,
                opacity: 1.0,
            }),
            &[("under", stroked), ("over", filled)],
            Vec::new(),
        )))
    }
}

pub use on_graph::*;
