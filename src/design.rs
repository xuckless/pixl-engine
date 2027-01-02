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
//!   paints it and [`network_edits`] edits it.
//! - [`token_usage`] says who uses a token, and [`aspect_margins`] what grows
//!   a canvas to a ratio.

use std::collections::{BTreeMap, HashMap};

use crate::document::{FillRule, Knot, PathOp, Subpath, VectorPath};
use crate::error::PixlError;
use crate::expand::Margins;

// ---------------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------------

/// The kind of a [`Variable`]'s value. [`TokenValue::Alias`] is exempt from
/// the kind match: it is resolved before its type is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TokenKind {
    /// A linear PixlRGB triple.
    Colour,
    /// A plain number, in the unit of the leaf it is bound to.
    Number,
    /// A string.
    Text,
    /// True or false.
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
    /// A finite number when it is bound, in the unit of the bound leaf.
    Number(f32),
    /// A string value.
    Text(String),
    /// A true or false value.
    Boolean(bool),
    /// The name of another variable of the same kind.
    Alias(String),
}

/// One named mode group: `group` (e.g. `"theme"`) and the `options` it may
/// take (`["light", "dark"]`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModeDef {
    /// The group's name, the key in a selection.
    pub group: String,
    /// The option names a selection may choose for this group.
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
    /// Unique across the token set; bindings and aliases name it.
    pub name: String,
    /// The kind every entry must resolve to.
    pub value_type: TokenKind,
    /// The value per canonical mode key (see [`mode_key`]).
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
    /// The mode groups the variables vary over.
    pub modes: Vec<ModeDef>,
    /// The tokens, each with its own name.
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
/// accepts any variable. A set naming two variables alike is refused by the
/// second's `tokens.variables[j].name`.
pub fn resolve_scoped(
    tokens: &TokenSet,
    name: &str,
    selection: &ModeSelection,
    scope: Option<&str>,
) -> Result<TokenValue, PixlError> {
    check_names(tokens)?;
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
    Ok(follow_aliases(tokens, name, selection)?.1)
}

/// Refuses a set that names two variables alike (names are compared across
/// the whole set), by the second's `tokens.variables[j].name`.
fn check_names(tokens: &TokenSet) -> Result<(), PixlError> {
    let mut first = HashMap::new();
    for (j, v) in tokens.variables.iter().enumerate() {
        if let Some(i) = first.insert(v.name.as_str(), j) {
            return Err(PixlError::invalid(
                &format!("tokens.variables[{j}].name"),
                format!(
                    "tokens.variables[{i}] and tokens.variables[{j}] are both named {:?} — rename one",
                    v.name
                ),
            ));
        }
    }
    Ok(())
}

/// The names `name` resolves through in `selection`, itself first, and the
/// value at the end.
fn follow_aliases(
    tokens: &TokenSet,
    name: &str,
    selection: &ModeSelection,
) -> Result<(Vec<String>, TokenValue), PixlError> {
    validate_selection(tokens, selection)?;
    let key = mode_key(selection);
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
                return Ok((chain, concrete));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Canvas
// ---------------------------------------------------------------------------

/// Where the old canvas sits along one axis of a grown one. `Centre` gives an
/// odd spare pixel to the far side (right, bottom).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CanvasAlign {
    /// Flush with the left or top.
    Start,
    /// In the middle.
    Centre,
    /// Flush with the right or bottom.
    End,
}

/// The margins that grow a `canvas` (`[width, height]` pixels) to the aspect
/// `ratio` (`[width, height]`), for `expand_canvas_edits`; `align` states
/// where the old canvas sits, `[horizontal, vertical]`. Only the short axis
/// grows, to the other side times the ratio rounded up, so the new canvas is
/// never narrower (or lower) than the ratio asks. A canvas already at the
/// ratio gets four zeros. Refused by `canvas[i]` and `ratio[i]` at 0, and by
/// `ratio` when the grown side passes `u32::MAX`.
pub fn aspect_margins(
    canvas: [u32; 2],
    ratio: [u32; 2],
    align: [CanvasAlign; 2],
) -> Result<Margins, PixlError> {
    for (name, pair) in [("canvas", canvas), ("ratio", ratio)] {
        if let Some(i) = pair.iter().position(|&v| v == 0) {
            return Err(PixlError::invalid(
                &format!("{name}[{i}]"),
                "must be greater than 0",
            ));
        }
    }
    let [w, h] = canvas.map(u64::from);
    let [rw, rh] = ratio.map(u64::from);
    let needed = [(h * rw).div_ceil(rh), (w * rh).div_ceil(rw)];
    let mut sides = [[0u32; 2]; 2];
    for (i, side) in sides.iter_mut().enumerate() {
        let new = u32::try_from(needed[i].max(u64::from(canvas[i]))).map_err(|_| {
            PixlError::invalid(
                "ratio",
                format!("asks for a side of {} pixels, past {}", needed[i], u32::MAX),
            )
        })?;
        let spare = new - canvas[i];
        let before = match align[i] {
            CanvasAlign::Start => 0,
            CanvasAlign::Centre => spare / 2,
            CanvasAlign::End => spare,
        };
        *side = [before, spare - before];
    }
    let [[left, right], [top, bottom]] = sides;
    Ok(Margins {
        left,
        top,
        right,
        bottom,
    })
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
    /// The handle at the `from` end, in layer pixels.
    pub ctrl_a: [f32; 2],
    /// The handle at the `to` end, in layer pixels.
    pub ctrl_b: [f32; 2],
}

/// One connection between two network points. `curve: None` is straight.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NetSegment {
    /// Index into `points` of the first end.
    pub from: usize,
    /// Index into `points` of the second end, not equal to `from`.
    pub to: usize,
    /// The cubic handles, or `None` for a straight segment.
    pub curve: Option<NetCurve>,
}

/// A point-and-segment graph, the editable form of a stroked vector path:
/// junctions are points of degree ≥ 3 (see [`point_degrees`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VectorNetwork {
    /// The points in layer pixels, every coordinate finite.
    pub points: Vec<[f32; 2]>,
    /// The connections between points.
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
// Editing a network
// ---------------------------------------------------------------------------

/// One end of a [`NetSegment`]: its handle there is `ctrl_a` at `From`,
/// `ctrl_b` at `To`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SegmentEnd {
    /// The end at the segment's `from` point.
    From,
    /// The end at the segment's `to` point.
    To,
}

/// What moving a handle does to the handle of segment `with` at the same
/// point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HandleCoupling {
    /// Only the moved handle.
    Free,
    /// The other turns to point directly away, keeping its own length. A
    /// handle moved onto its point has no direction: the other stays.
    Angle {
        /// Index of another segment meeting the same point.
        with: usize,
    },
    /// The other becomes the moved one's reflection through the point.
    AngleAndLength {
        /// Index of another segment meeting the same point.
        with: usize,
    },
}

/// What becomes of the segments at a removed point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PointRemoval {
    /// They go with it.
    Delete,
    /// The point's two segments (refused at any other degree, and when both
    /// reach the same neighbour) become one between the neighbours, in the
    /// first's place, keeping the handles at the neighbours; straight if both
    /// were. The shape between changes.
    Join,
}

/// One edit of a [`VectorNetwork`]. Positions are absolute layer space. A
/// straight segment has its handles on its endpoints.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum NetworkChange {
    /// Move a point to `to`, the handles at it moving with it.
    MovePoint {
        /// Index into `points`.
        point: usize,
        /// The new position, in layer pixels.
        to: [f32; 2],
    },
    /// Move the handle at one end of `segment` to `to`; a straight segment
    /// becomes a curve.
    MoveHandle {
        /// Index into `segments`.
        segment: usize,
        /// Which end's handle moves.
        end: SegmentEnd,
        /// The handle's new position, in layer pixels.
        to: [f32; 2],
        /// What happens to another handle at the same point.
        coupling: HandleCoupling,
    },
    /// Split `segment` at `t` (strictly between 0 and 1: the curve parameter,
    /// or the fraction of a straight segment's length) without changing its
    /// shape. The new point is last in `points`, the segment to its far end
    /// last in `segments`.
    InsertPoint {
        /// Index into `segments`.
        segment: usize,
        /// Where to split, strictly between 0 and 1.
        t: f32,
    },
    /// Remove a point; later points move down one index.
    RemovePoint {
        /// Index into `points`.
        point: usize,
        /// What becomes of the segments at the point.
        segments: PointRemoval,
    },
}

impl NetSegment {
    fn point(&self, end: SegmentEnd) -> usize {
        match end {
            SegmentEnd::From => self.from,
            SegmentEnd::To => self.to,
        }
    }

    /// The end that is at `point`, if either.
    fn end_at(&self, point: usize) -> Option<SegmentEnd> {
        [SegmentEnd::From, SegmentEnd::To]
            .into_iter()
            .find(|&e| self.point(e) == point)
    }

    /// The handles, on the endpoints for a straight segment.
    fn handles(&self, points: &[[f32; 2]]) -> NetCurve {
        self.curve.unwrap_or(NetCurve {
            ctrl_a: points[self.from],
            ctrl_b: points[self.to],
        })
    }
}

impl NetCurve {
    fn at_mut(&mut self, end: SegmentEnd) -> &mut [f32; 2] {
        match end {
            SegmentEnd::From => &mut self.ctrl_a,
            SegmentEnd::To => &mut self.ctrl_b,
        }
    }
}

/// `net` (valid) with `change` made. Refused by `change.…`.
fn changed_network(
    net: &VectorNetwork,
    change: &NetworkChange,
) -> Result<VectorNetwork, PixlError> {
    let mut out = net.clone();
    let have = |field: &str, i: usize, n: usize| {
        if i < n {
            Ok(())
        } else {
            Err(PixlError::invalid(
                field,
                format!("there is no index {i}; the network has {n}"),
            ))
        }
    };
    match *change {
        NetworkChange::MovePoint { point, to } => {
            have("change.point", point, net.points.len())?;
            let was = net.points[point];
            let by = [to[0] - was[0], to[1] - was[1]];
            out.points[point] = to;
            for seg in &mut out.segments {
                if let Some(end) = seg.end_at(point)
                    && let Some(curve) = &mut seg.curve
                {
                    let h = curve.at_mut(end);
                    *h = [h[0] + by[0], h[1] + by[1]];
                }
            }
        }
        NetworkChange::MoveHandle {
            segment,
            end,
            to,
            coupling,
        } => {
            have("change.segment", segment, net.segments.len())?;
            let seg = net.segments[segment];
            let point = seg.point(end);
            let mut curve = seg.handles(&net.points);
            *curve.at_mut(end) = to;
            out.segments[segment].curve = Some(curve);
            // The other segment at the point, and the end of it that is there.
            let other = |with: usize| {
                net.segments
                    .get(with)
                    .filter(|_| with != segment)
                    .and_then(|s| Some((with, *s, s.end_at(point)?)))
                    .ok_or_else(|| {
                        PixlError::invalid(
                            "change.coupling.with",
                            format!("segment {with} is not another segment at point {point}"),
                        )
                    })
            };
            let p = net.points[point];
            let away = [p[0] - to[0], p[1] - to[1]];
            // Where the other handle goes, from where it is.
            let turned = match coupling {
                HandleCoupling::Free => None,
                HandleCoupling::Angle { with } => {
                    let (with, s, at) = other(with)?;
                    let mut curve = s.handles(&net.points);
                    let h = *curve.at_mut(at);
                    let moved = away[0].hypot(away[1]);
                    let scale = (h[0] - p[0]).hypot(h[1] - p[1]) / moved;
                    let new = if moved > 0.0 {
                        [p[0] + away[0] * scale, p[1] + away[1] * scale]
                    } else {
                        h
                    };
                    Some((with, curve, at, new))
                }
                HandleCoupling::AngleAndLength { with } => {
                    let (with, s, at) = other(with)?;
                    let new = [p[0] + away[0], p[1] + away[1]];
                    Some((with, s.handles(&net.points), at, new))
                }
            };
            // A straight segment whose handle does not move stays straight.
            if let Some((with, mut curve, at, new)) = turned
                && *curve.at_mut(at) != new
            {
                *curve.at_mut(at) = new;
                out.segments[with].curve = Some(curve);
            }
        }
        NetworkChange::InsertPoint { segment, t } => {
            have("change.segment", segment, net.segments.len())?;
            if !(t > 0.0 && t < 1.0) {
                return Err(PixlError::invalid(
                    "change.t",
                    format!("must be strictly between 0 and 1, got {t}"),
                ));
            }
            let lerp = |a: [f32; 2], b: [f32; 2]| {
                [0, 1].map(|i| {
                    (f64::from(a[i]) + (f64::from(b[i]) - f64::from(a[i])) * f64::from(t)) as f32
                })
            };
            let seg = net.segments[segment];
            let (p0, p3) = (net.points[seg.from], net.points[seg.to]);
            let new = net.points.len();
            // De Casteljau: the halves' handles are the steps on the way to
            // the point at `t`.
            let (point, first, second) = match seg.curve {
                None => (lerp(p0, p3), None, None),
                Some(c) => {
                    let p01 = lerp(p0, c.ctrl_a);
                    let p12 = lerp(c.ctrl_a, c.ctrl_b);
                    let p23 = lerp(c.ctrl_b, p3);
                    let (p012, p123) = (lerp(p01, p12), lerp(p12, p23));
                    let first = NetCurve {
                        ctrl_a: p01,
                        ctrl_b: p012,
                    };
                    let second = NetCurve {
                        ctrl_a: p123,
                        ctrl_b: p23,
                    };
                    (lerp(p012, p123), Some(first), Some(second))
                }
            };
            out.points.push(point);
            out.segments[segment] = NetSegment {
                from: seg.from,
                to: new,
                curve: first,
            };
            out.segments.push(NetSegment {
                from: new,
                to: seg.to,
                curve: second,
            });
        }
        NetworkChange::RemovePoint { point, segments } => {
            have("change.point", point, net.points.len())?;
            match segments {
                PointRemoval::Delete => out.segments.retain(|s| s.end_at(point).is_none()),
                PointRemoval::Join => {
                    // Each segment at the point: its index, and its far end's
                    // point and handle.
                    let at: Vec<(usize, usize, [f32; 2])> = net
                        .segments
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| {
                            let far = match s.end_at(point)? {
                                SegmentEnd::From => SegmentEnd::To,
                                SegmentEnd::To => SegmentEnd::From,
                            };
                            Some((i, s.point(far), *s.handles(&net.points).at_mut(far)))
                        })
                        .collect();
                    let refuse = |why: String| PixlError::invalid("change.segments", why);
                    let [(i, from, ctrl_a), (j, to, ctrl_b)] = at[..] else {
                        return Err(refuse(format!(
                            "Join needs exactly two segments at point {point}, it has {}",
                            at.len()
                        )));
                    };
                    if from == to {
                        return Err(refuse(format!(
                            "both segments at point {point} reach point {from}; Join would loop it"
                        )));
                    }
                    let straight =
                        net.segments[i].curve.is_none() && net.segments[j].curve.is_none();
                    out.segments[i] = NetSegment {
                        from,
                        to,
                        curve: (!straight).then_some(NetCurve { ctrl_a, ctrl_b }),
                    };
                    out.segments.remove(j);
                }
            }
            out.points.remove(point);
            for seg in &mut out.segments {
                for end in [&mut seg.from, &mut seg.to] {
                    *end -= usize::from(*end > point);
                }
            }
        }
    }
    Ok(out)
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

    use super::{
        ModeSelection, NetworkChange, TokenKind, TokenSet, TokenValue, changed_network,
        check_names, follow_aliases, resolve_scoped, validate_network,
    };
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
        /// Which variable scopes the token may state.
        pub scope: ScopeRule,
    }

    /// `error`, if it refuses the request, refused by `field` instead, with
    /// `what` before its detail.
    fn refield(error: PixlError, field: &str, what: &str) -> PixlError {
        match error {
            PixlError::InvalidRequest { detail, .. } => {
                PixlError::invalid(field, format!("{what}: {detail}"))
            }
            other => other,
        }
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
        check_names(tokens)?;
        let mut edits = Vec::with_capacity(bindings.len());
        for (i, b) in bindings.iter().enumerate() {
            let field = |what: &str| format!("bindings[{i}].{what}");
            let scope = match &b.scope {
                ScopeRule::Any => None,
                ScopeRule::Exactly(s) => Some(s.as_str()),
            };
            let value = resolve_scoped(tokens, &b.token, mode, scope)
                .map_err(|e| refield(e, &field("token"), &format!("token {:?}", b.token)))?;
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

    /// A binding that uses a token.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct TokenUse {
        /// Its index in the bindings stated.
        pub binding: usize,
        /// The node it sets.
        pub node: Uid,
        /// The leaf it sets.
        pub path: String,
        /// It names the token itself; otherwise it reaches it by an alias in at
        /// least one of the modes stated.
        pub direct: bool,
    }

    /// Where a token is used and what it is.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct TokenUsage {
        /// The bindings using it, in the order stated.
        pub uses: Vec<TokenUse>,
        /// Its value in each of the modes stated, in their order.
        pub values: Vec<TokenValue>,
    }

    /// Who uses the token `token`, and its value in each of `modes`. Aliases are
    /// followed in those modes only, so state every one that matters. Refused by
    /// `modes` when empty, `token` when it is no variable, `modes[i]` when the
    /// token does not resolve there, `bindings[i].token` when a binding's does
    /// not, `bindings[i].node` when the graph has no such node, and
    /// `tokens.variables[j].name` as [`resolve_scoped`] is.
    pub fn token_usage(
        graph: &Graph,
        tokens: &TokenSet,
        modes: &[ModeSelection],
        bindings: &[GraphBinding],
        token: &str,
    ) -> Result<TokenUsage, PixlError> {
        check_names(tokens)?;
        if modes.is_empty() {
            return Err(PixlError::invalid(
                "modes",
                "state at least one mode selection (the empty one for a set with no modes)",
            ));
        }
        if !tokens.variables.iter().any(|v| v.name == token) {
            return Err(PixlError::invalid(
                "token",
                format!("variable {token:?} is not in this token set"),
            ));
        }
        let values = modes
            .iter()
            .enumerate()
            .map(|(i, mode)| {
                follow_aliases(tokens, token, mode)
                    .map(|(_, value)| value)
                    .map_err(|e| refield(e, &format!("modes[{i}]"), "the token does not resolve"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut uses = Vec::new();
        for (i, b) in bindings.iter().enumerate() {
            if !graph.nodes.iter().any(|n| n.uid == b.node) {
                return Err(PixlError::invalid(
                    &format!("bindings[{i}].node"),
                    format!("no node has uid {}", b.node),
                ));
            }
            let mut reaches = false;
            for mode in modes {
                let (chain, _) = follow_aliases(tokens, &b.token, mode).map_err(|e| {
                    let field = format!("bindings[{i}].token");
                    refield(e, &field, &format!("token {:?}", b.token))
                })?;
                reaches |= chain.iter().any(|n| n == token);
            }
            if reaches {
                uses.push(TokenUse {
                    binding: i,
                    node: b.node,
                    path: b.path.clone(),
                    direct: b.token == token,
                });
            }
        }
        Ok(TokenUsage { uses, values })
    }

    /// The edits that make `change` to the network of each of `nodes`: name every
    /// `VectorNetworkPaths` holding a copy of it ([`network_to_nodes`] makes one
    /// for the segments and one for the junctions). One `SetParam` of `/network`
    /// each, so `apply_edits`'s inverse restores it. Refused by `nodes` when
    /// empty, `nodes[i]` when not a `VectorNetworkPaths`, and `change.…` for a
    /// missing index or what [`NetworkChange`] refuses; nothing is edited then.
    pub fn network_edits(
        graph: &Graph,
        nodes: &[Uid],
        change: &NetworkChange,
    ) -> Result<Vec<Edit>, PixlError> {
        if nodes.is_empty() {
            return Err(PixlError::invalid("nodes", "name at least one node"));
        }
        nodes
            .iter()
            .enumerate()
            .map(|(i, &uid)| {
                let field = format!("nodes[{i}]");
                let kind = graph.nodes.iter().find(|n| n.uid == uid).map(|n| &*n.kind);
                let Some(NodeKind::VectorNetworkPaths(held)) = kind else {
                    return Err(PixlError::invalid(
                        &field,
                        format!("no VectorNetworkPaths node has uid {uid}"),
                    ));
                };
                validate_network(&held.network).map_err(|e| refield(e, &field, "its network"))?;
                let network = changed_network(&held.network, change)?;
                validate_network(&network)
                    .map_err(|e| refield(e, "change", "the changed network is malformed"))?;
                Ok(Edit::SetParam {
                    uid,
                    path: "/network".to_string(),
                    value: serde_json::to_value(network)
                        .map_err(|e| PixlError::invalid(&field, e))?,
                })
            })
            .collect()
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
        /// How many overrides applied.
        pub applied: usize,
        /// The overrides that did not apply, in the order stated.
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
        Leaf {
            /// The inner node.
            node: Uid,
            /// The leaf's JSON pointer into the node's payload.
            path: String,
        },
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

    /// What stands in place of the `Subgraph` node `node`: its inner nodes
    /// (ids derived from the instance's and their own), each reading of a
    /// `SubgraphInput` wired to what the instance's port reads, and the uid
    /// that then makes the instance's output. Refused as [`detach_instance`]
    /// says.
    pub(crate) fn instance_nodes(node: &Node) -> Result<(Vec<Node>, Uid), PixlError> {
        let instance = node.uid;
        let bad = |d: String| PixlError::invalid("instance", d);
        let NodeKind::Subgraph(sub) = &*node.kind else {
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
            if let NodeKind::SubgraphInput(p) = &*n.kind {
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
        let added = sub
            .graph
            .nodes
            .iter()
            .filter(|n| !wires.contains_key(&n.uid))
            .map(|n| Node {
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
            })
            .collect();
        Ok((added, renamed(inner_out)))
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
        let (added, result) = instance_nodes(node)?;
        let mut edits: Vec<Edit> = (outer.nodes.len()..)
            .zip(added)
            .map(|(index, node)| Edit::AddNode { node, index })
            .collect();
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
