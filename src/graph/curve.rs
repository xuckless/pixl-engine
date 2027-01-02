//! Parameters over time. A node's payload is an ordinary serde struct whose
//! constants stand as written; a [`ParamCurve`] overrides one numeric (or
//! bool) leaf of it, addressed by a JSON pointer, with a [`Curve`] sampled
//! at the render's time.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::nodes::shapes::Shape;
use super::{NodeKind, Uid};
use crate::anim::{bez, solve_u};
use crate::document::{VectorPaint, VectorPath, VectorStroke};
use crate::error::PixlError;
use crate::expr::{self, ExprCtx};
use crate::time::Time;

/// One leaf of a node's payload, overridden over time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ParamCurve {
    /// A JSON pointer into the payload (`"/exposure"`, `"/ops/0/Primary/exposure"`,
    /// `"/offset/1"` for one component of a vector leaf).
    pub path: String,
    /// What the leaf's value is over time.
    pub curve: Curve,
}

/// A scalar over time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Curve {
    /// The same finite value at every time.
    Constant(f64),
    /// Strictly increasing keys; the value is held before the first and
    /// after the last.
    Keys(Vec<Key>),
    /// An expression (`crate::expr`) whose variables are the named scalar
    /// outputs of other nodes at the same time, plus `time` (seconds).
    /// `seed` keys its randomness.
    Expr {
        /// The expression's text (`crate::expr`).
        source: String,
        /// Keys the expression's random numbers; the same seed repeats them.
        seed: u32,
        /// The variables: each a name and the node whose Scalar output it
        /// reads. A name is stated once and is not `time`.
        inputs: Vec<(String, Uid)>,
    },
    /// Another node's Scalar output at the same time.
    Driven(Uid),
}

/// One key of a keyed curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Key {
    /// The time of the key; strictly later than the one before.
    pub at: Time,
    /// The value at that time, finite, in the unit of the leaf driven.
    pub value: f64,
    /// How the segment leaving this key runs to the next.
    pub interp: Interp,
}

/// How a keyed curve runs from one key to the next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Interp {
    /// This key's value is held until the next key.
    Step,
    /// A straight line to the next key.
    Linear,
    /// A quarter sine to the next key, a fade of equal power: rising from `a`
    /// to `b` it is `a + (b − a)·sin(u·π/2)`, falling `b + (a − b)·cos(u·π/2)`,
    /// `u` from 0 to 1 along the segment.
    EqualPower,
    /// The graph editor's cubic in (seconds, value): `out` is this key's
    /// handle as an offset `(dt ≥ 0, dvalue)` from it, `in_` the next key's
    /// handle as an offset `(dt ≤ 0, dvalue)` from that key. Each `dt` lies
    /// inside the segment, so time is monotone along the cubic.
    Bezier {
        /// This key's handle: `[seconds forward, value change]`.
        out: [f64; 2],
        /// The next key's handle: `[seconds (0 or less), value change]` from that key.
        in_: [f64; 2],
    },
}

impl Curve {
    /// The nodes this curve reads.
    pub fn refs(&self) -> Vec<Uid> {
        match self {
            Curve::Constant(_) | Curve::Keys(_) => Vec::new(),
            Curve::Expr { inputs, .. } => inputs.iter().map(|(_, u)| *u).collect(),
            Curve::Driven(u) => vec![*u],
        }
    }

    /// The curve with every node it reads renamed by `to` (keys and
    /// constants read none and are unchanged).
    pub fn remapped(&self, to: &dyn Fn(Uid) -> Uid) -> Curve {
        match self {
            Curve::Constant(_) | Curve::Keys(_) => self.clone(),
            Curve::Expr {
                source,
                seed,
                inputs,
            } => Curve::Expr {
                source: source.clone(),
                seed: *seed,
                inputs: inputs.iter().map(|(n, u)| (n.clone(), to(*u))).collect(),
            },
            Curve::Driven(u) => Curve::Driven(to(*u)),
        }
    }

    /// Every number finite, keys strictly increasing with handles inside
    /// their segments, the expression parsed; refusals name `field`.
    pub fn validate(&self, field: &str) -> Result<(), PixlError> {
        self.check(&|| field.to_owned()).map(drop)
    }

    /// [`Self::validate`], the field's name made on a refusal only, giving
    /// back an expression as parsed for [`Self::sample_with`].
    pub(crate) fn check(
        &self,
        field: &dyn Fn() -> String,
    ) -> Result<Option<expr::Parsed>, PixlError> {
        let finite = |name: &dyn Fn() -> String, v: f64| {
            if v.is_finite() {
                Ok(())
            } else {
                Err(PixlError::invalid(
                    &name(),
                    format!("must be finite, got {v}"),
                ))
            }
        };
        match self {
            Curve::Constant(v) => {
                finite(&|| format!("{}.Constant", field()), *v)?;
                Ok(None)
            }
            Curve::Driven(_) => Ok(None),
            Curve::Expr { source, inputs, .. } => {
                let parsed = expr::parsed(source)
                    .map_err(|e| refield(e, &format!("{}.Expr.source", field())))?;
                for (i, (name, _)) in inputs.iter().enumerate() {
                    if inputs[..i].iter().any(|(n, _)| n == name) || name == "time" {
                        return Err(PixlError::invalid(
                            &format!("{}.Expr.inputs[{i}]", field()),
                            format!("the variable {name:?} is named twice (or is `time`)"),
                        ));
                    }
                }
                Ok(Some(parsed))
            }
            Curve::Keys(keys) => {
                if keys.is_empty() {
                    return Err(PixlError::invalid(&field(), "a keyed curve needs a key"));
                }
                for (i, k) in keys.iter().enumerate() {
                    let kf = || format!("{}.Keys[{i}]", field());
                    k.at.validate("")
                        .map_err(|e| refield(e, &format!("{}.at", kf())))?;
                    finite(&|| format!("{}.value", kf()), k.value)?;
                    let Some(next) = keys.get(i + 1) else {
                        continue;
                    };
                    if next.at <= k.at {
                        return Err(PixlError::invalid(
                            &format!("{}.Keys[{}].at", field(), i + 1),
                            "key times must be strictly increasing",
                        ));
                    }
                    if let Interp::Bezier { out, in_ } = k.interp {
                        let seg = (next.at - k.at).to_f64();
                        for (j, v) in out.iter().chain(&in_).enumerate() {
                            finite(&|| format!("{}.interp.Bezier[{j}]", kf()), *v)?;
                        }
                        if !(-1e-9..=seg + 1e-9).contains(&out[0])
                            || !(-seg - 1e-9..=1e-9).contains(&in_[0])
                        {
                            return Err(PixlError::invalid(
                                &format!("{}.interp", kf()),
                                format!(
                                    "handle times must lie inside the segment of {seg} s (out in [0, seg], in_ in [-seg, 0])"
                                ),
                            ));
                        }
                    }
                }
                Ok(None)
            }
        }
    }

    /// The value at `t`. `scalar` answers a node's Scalar output at `t`
    /// (the plan evaluates drivers through it).
    pub fn sample(
        &self,
        t: Time,
        field: &str,
        scalar: &mut dyn FnMut(Uid) -> Result<f64, PixlError>,
    ) -> Result<f64, PixlError> {
        self.sample_with(None, t, &|| field.to_owned(), scalar)
    }

    /// [`Self::sample`], the field's name made on a refusal only, an
    /// expression taken as `parsed` where [`Self::check`] gave it.
    pub(crate) fn sample_with(
        &self,
        parsed: Option<&expr::Parsed>,
        t: Time,
        field: &dyn Fn() -> String,
        scalar: &mut dyn FnMut(Uid) -> Result<f64, PixlError>,
    ) -> Result<f64, PixlError> {
        match self {
            Curve::Constant(v) => Ok(*v),
            Curve::Driven(u) => scalar(*u),
            Curve::Expr {
                source,
                seed,
                inputs,
            } => {
                let mut vars = Vec::with_capacity(inputs.len());
                for (name, u) in inputs {
                    vars.push((name.clone(), scalar(*u)?));
                }
                match parsed {
                    Some(p) => run_expr(p, *seed, t, vars),
                    None => expr::parsed(source).and_then(|p| run_expr(&p, *seed, t, vars)),
                }
                .map_err(|e| refield(e, &format!("{}.Expr.source", field())))
            }
            Curve::Keys(keys) => {
                let i = keys.partition_point(|k| k.at <= t);
                let (Some(a), Some(b)) = (i.checked_sub(1).and_then(|j| keys.get(j)), keys.get(i))
                else {
                    // Before the first key, or at/after the last: held.
                    return Ok(keys.get(i).or(keys.last()).map_or(0.0, |k| k.value));
                };
                let (t0, t1, x) = (a.at.to_f64(), b.at.to_f64(), t.to_f64());
                Ok(match a.interp {
                    Interp::Step => a.value,
                    Interp::Linear => a.value + (b.value - a.value) * ((x - t0) / (t1 - t0)),
                    Interp::EqualPower => {
                        let u = (x - t0) / (t1 - t0);
                        let (sin, cos) = (u * std::f64::consts::FRAC_PI_2).sin_cos();
                        if b.value >= a.value {
                            a.value + (b.value - a.value) * sin
                        } else {
                            b.value + (a.value - b.value) * cos
                        }
                    }
                    Interp::Bezier { out, in_ } => {
                        let u = solve_u(t0, t0 + out[0], t1 + in_[0], t1, x);
                        bez(a.value, a.value + out[1], b.value + in_[1], b.value, u)
                    }
                })
            }
        }
    }
}

/// Evaluate `source` at `t` with `vars` (and `time`); an expression's
/// refusal names `field`.
pub fn eval_expr(
    source: &str,
    seed: u32,
    t: Time,
    vars: Vec<(String, f64)>,
    field: &str,
) -> Result<f64, PixlError> {
    expr::parsed(source)
        .and_then(|p| run_expr(&p, seed, t, vars))
        .map_err(|e| refield(e, field))
}

/// A parsed expression at `t` with `vars` (and `time`).
fn run_expr(
    parsed: &expr::Parsed,
    seed: u32,
    t: Time,
    vars: Vec<(String, f64)>,
) -> Result<f64, PixlError> {
    let mut ctx = ExprCtx::new(t.to_f64(), seed);
    ctx.vars.extend(vars);
    ctx.vars.insert("time".to_string(), t.to_f64());
    parsed.eval(&ctx)
}

/// An `InvalidRequest`'s field replaced by `field` (the expression module
/// names everything `expr`).
fn refield(e: PixlError, field: &str) -> PixlError {
    match e {
        PixlError::InvalidRequest { detail, .. } => PixlError::invalid(field, detail),
        other => other,
    }
}

/// The payload inside a serialised [`NodeKind`] (`{"Variant": payload}`).
pub(crate) fn payload_mut(kind: &mut serde_json::Value) -> Option<&mut serde_json::Value> {
    kind.as_object_mut()
        .filter(|m| m.len() == 1)
        .and_then(|m| m.values_mut().next())
}

/// What one leaf assignment carries: a sampled curve value (in [`resolve`])
/// or a verbatim JSON value (an [`super::edit::Edit::SetParam`]). One core
/// below sets typed and JSON leaves from either, so the two callers cannot
/// drift on which paths exist or how a JSON value converts.
#[derive(Debug, Clone, Copy)]
pub(crate) enum LeafAssign<'a> {
    Sample(f64),
    Json(&'a serde_json::Value),
}

/// A typed-leaf assignment refused, before anything was mutated: a
/// non-finite sample for a float leaf, a leaf that is neither number nor
/// bool, or a JSON value the leaf's type will not take.
#[derive(Debug)]
pub(crate) enum LeafRefusal {
    NonFinite(f64),
    NotNumberOrBool,
    BadJson(serde_json::Error),
}

/// A typed patch's answer: applied (with the leaf's old JSON value when the
/// assignment was a verbatim JSON one, for an edit's inverse), or not a
/// shape the typed table claims — the caller must not have mutated the
/// kind, and falls back to the JSON round-trip.
#[derive(Debug)]
pub(crate) enum TypedPatch {
    Applied(Option<serde_json::Value>),
    NotTyped,
}

fn finite(v: f64) -> Result<f64, LeafRefusal> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(LeafRefusal::NonFinite(v))
    }
}

/// Set an `f64` leaf: a sample verbatim (finite-checked), a JSON value by
/// conversion. Nothing mutates before the new value is in hand.
fn assign_f64(slot: &mut f64, assign: LeafAssign<'_>) -> Result<TypedPatch, LeafRefusal> {
    match assign {
        LeafAssign::Sample(v) => {
            *slot = finite(v)?;
            Ok(TypedPatch::Applied(None))
        }
        LeafAssign::Json(v) => {
            let new: f64 = serde_json::from_value(v.clone()).map_err(LeafRefusal::BadJson)?;
            let old = serde_json::to_value(*slot).map_err(LeafRefusal::BadJson)?;
            *slot = new;
            Ok(TypedPatch::Applied(Some(old)))
        }
    }
}

/// Set an `f32` leaf, as [`assign_f64`] (a sample is finite-checked as
/// `f64`, then cast, as the JSON number it used to ride in was).
fn assign_f32(slot: &mut f32, assign: LeafAssign<'_>) -> Result<TypedPatch, LeafRefusal> {
    match assign {
        LeafAssign::Sample(v) => {
            *slot = finite(v)? as f32;
            Ok(TypedPatch::Applied(None))
        }
        LeafAssign::Json(v) => {
            let new: f32 = serde_json::from_value(v.clone()).map_err(LeafRefusal::BadJson)?;
            let old = serde_json::to_value(*slot).map_err(LeafRefusal::BadJson)?;
            *slot = new;
            Ok(TypedPatch::Applied(Some(old)))
        }
    }
}

/// Set a JSON leaf (a plug-in's `params`, whose shape is the caller's and
/// stays JSON): a sample converts by the leaf's kind (bool `round != 0`,
/// float verbatim finite-checked, integer `round` saturating), a JSON value
/// replaces verbatim.
fn assign_json_leaf(
    slot: &mut serde_json::Value,
    assign: LeafAssign<'_>,
) -> Result<TypedPatch, LeafRefusal> {
    match assign {
        LeafAssign::Json(v) => Ok(TypedPatch::Applied(Some(std::mem::replace(
            slot,
            v.clone(),
        )))),
        LeafAssign::Sample(v) => {
            let new = match slot {
                serde_json::Value::Bool(_) => serde_json::Value::Bool(v.round() != 0.0),
                serde_json::Value::Number(n) if n.is_f64() => serde_json::Number::from_f64(v)
                    .map(serde_json::Value::Number)
                    .ok_or(LeafRefusal::NonFinite(v))?,
                // JSON cannot say whether a non-negative integer is a signed
                // field: a negative value is written as it is, and an
                // unsigned field refuses it when the payload is read back.
                serde_json::Value::Number(n) if n.is_u64() && v.round() >= 0.0 => {
                    serde_json::Value::from(v.round() as u64)
                }
                serde_json::Value::Number(_) => serde_json::Value::from(v.round() as i64),
                _ => return Err(LeafRefusal::NotNumberOrBool),
            };
            *slot = new;
            Ok(TypedPatch::Applied(None))
        }
    }
}

/// A JSON pointer's segments (`~1`, `~0` unescaped), or `None` when it is
/// not a pointer at all. `""` is the empty list (the whole payload), which
/// no typed shape claims.
fn pointer_segments(path: &str) -> Option<Vec<String>> {
    if path.is_empty() {
        return Some(Vec::new());
    }
    path.strip_prefix('/')?
        .split('/')
        .map(|s| s.replace("~1", "/").replace("~0", "~"))
        .map(Some)
        .collect()
}

/// A canonical array index segment (`"0"`, `"1"`, …; no sign, no leading
/// zero), else `None` — a non-canonical spelling falls to the JSON
/// round-trip, which keeps whatever `serde_json` makes of it.
fn segment_index(seg: &str) -> Option<usize> {
    if seg.is_empty()
        || !seg.bytes().all(|b| b.is_ascii_digit())
        || (seg.len() > 1 && seg.starts_with('0'))
    {
        return None;
    }
    seg.parse().ok()
}

/// The JSON leaf at `segs` under `root`, or `None` when it names nothing.
fn json_leaf_mut<'a>(
    root: &'a mut serde_json::Value,
    segs: &[String],
) -> Option<&'a mut serde_json::Value> {
    let mut cur = root;
    for seg in segs {
        cur = match cur {
            serde_json::Value::Object(m) => m.get_mut(seg)?,
            serde_json::Value::Array(a) => a.get_mut(segment_index(seg)?)?,
            _ => return None,
        };
    }
    Some(cur)
}

/// Set `items[i]` where `seg` names `i`, through `setter`.
fn assign_indexed<T>(
    items: &mut [T],
    seg: &str,
    assign: LeafAssign<'_>,
    setter: impl FnOnce(&mut T, LeafAssign<'_>) -> Result<TypedPatch, LeafRefusal>,
) -> Result<TypedPatch, LeafRefusal> {
    let Some(i) = segment_index(seg) else {
        return Ok(TypedPatch::NotTyped);
    };
    match items.get_mut(i) {
        Some(slot) => setter(slot, assign),
        None => Ok(TypedPatch::NotTyped),
    }
}

/// Set a leaf that is no single number (a vector, a colour, a knot's point):
/// a JSON value by conversion; a sample is refused.
fn assign_whole<T: Serialize + DeserializeOwned>(
    slot: &mut T,
    assign: LeafAssign<'_>,
) -> Result<TypedPatch, LeafRefusal> {
    match assign {
        LeafAssign::Sample(_) => Err(LeafRefusal::NotNumberOrBool),
        LeafAssign::Json(v) => {
            let new = T::deserialize(v).map_err(LeafRefusal::BadJson)?;
            let old = serde_json::to_value(&*slot).map_err(LeafRefusal::BadJson)?;
            *slot = new;
            Ok(TypedPatch::Applied(Some(old)))
        }
    }
}

/// The leaf at `segs` of one part of a payload (an op, a blend), that part
/// alone to JSON and back: what the whole payload's round trip does to it,
/// without the rest. Where the leaf is not there or the part does not read
/// back, `NotTyped`: the whole payload's round trip refuses it.
fn assign_part<T: Serialize + DeserializeOwned>(
    slot: &mut T,
    segs: &[String],
    assign: LeafAssign<'_>,
) -> Result<TypedPatch, LeafRefusal> {
    let mut doc = serde_json::to_value(&*slot).map_err(LeafRefusal::BadJson)?;
    let Some(leaf) = json_leaf_mut(&mut doc, segs) else {
        return Ok(TypedPatch::NotTyped);
    };
    let patched = assign_json_leaf(leaf, assign)?;
    match T::deserialize(doc) {
        Ok(new) => {
            *slot = new;
            Ok(patched)
        }
        Err(_) => Ok(TypedPatch::NotTyped),
    }
}

/// The array `slot` whole (`rest` empty), or its element `rest` names.
fn assign_array<T, const N: usize>(
    slot: &mut [T; N],
    rest: &[String],
    assign: LeafAssign<'_>,
    setter: fn(&mut T, LeafAssign<'_>) -> Result<TypedPatch, LeafRefusal>,
) -> Result<TypedPatch, LeafRefusal>
where
    [T; N]: Serialize + DeserializeOwned,
{
    match rest {
        [] => assign_whole(slot, assign),
        [i] => assign_indexed(slot, i, assign, setter),
        _ => Ok(TypedPatch::NotTyped),
    }
}

/// A paint's `Solid` colour, whole or by channel; `segs` are those after the
/// paint.
fn assign_paint(
    paint: &mut VectorPaint,
    segs: &[String],
    assign: LeafAssign<'_>,
) -> Result<TypedPatch, LeafRefusal> {
    if let VectorPaint::Solid(rgb) = paint
        && let [tag, rest @ ..] = segs
        && tag == "Solid"
    {
        return assign_array(rgb, rest, assign, assign_f32);
    }
    Ok(TypedPatch::NotTyped)
}

/// A stroke's width, opacity and colour; `segs` are those after the stroke.
fn assign_stroke(
    stroke: &mut VectorStroke,
    segs: &[String],
    assign: LeafAssign<'_>,
) -> Result<TypedPatch, LeafRefusal> {
    match segs {
        [only] if only == "width" => assign_f32(&mut stroke.width, assign),
        [only] if only == "opacity" => assign_f32(&mut stroke.opacity, assign),
        [head, rest @ ..] if head == "paint" => assign_paint(&mut stroke.paint, rest, assign),
        _ => Ok(TypedPatch::NotTyped),
    }
}

/// A knot's point of `path`, whole or by axis; `segs` are those after the path.
fn assign_knot(
    path: &mut VectorPath,
    segs: &[String],
    assign: LeafAssign<'_>,
) -> Result<TypedPatch, LeafRefusal> {
    let [subpaths, s, knots, k, point, rest @ ..] = segs else {
        return Ok(TypedPatch::NotTyped);
    };
    if subpaths != "subpaths" || knots != "knots" {
        return Ok(TypedPatch::NotTyped);
    }
    let knot = segment_index(s)
        .and_then(|i| path.subpaths.get_mut(i))
        .and_then(|sub| sub.knots.get_mut(segment_index(k)?));
    let Some(knot) = knot else {
        return Ok(TypedPatch::NotTyped);
    };
    let slot = match point.as_str() {
        "anchor" => &mut knot.anchor,
        "in_ctrl" => &mut knot.in_ctrl,
        "out_ctrl" => &mut knot.out_ctrl,
        _ => return Ok(TypedPatch::NotTyped),
    };
    assign_array(slot, rest, assign, assign_f32)
}

/// One shape's opacity, knot point, fill colour or stroke leaf; `segs` are
/// those after the shape.
fn assign_shape(
    shape: &mut Shape,
    segs: &[String],
    assign: LeafAssign<'_>,
) -> Result<TypedPatch, LeafRefusal> {
    match segs {
        [only] if only == "opacity" => assign_f32(&mut shape.opacity, assign),
        [head, rest @ ..] if head == "path" => assign_knot(&mut shape.path, rest, assign),
        [head, rest @ ..] if head == "fill" => match &mut shape.fill {
            Some(fill) => assign_paint(fill, rest, assign),
            None => Ok(TypedPatch::NotTyped),
        },
        [head, rest @ ..] if head == "stroke" => match &mut shape.stroke {
            Some(stroke) => assign_stroke(stroke, rest, assign),
            None => Ok(TypedPatch::NotTyped),
        },
        _ => Ok(TypedPatch::NotTyped),
    }
}

impl NodeKind {
    /// A kind no typed shape claims: the named fall-through of
    /// [`patch_typed_leaf`], so its match over kinds lists the claimed ones
    /// and hands every other kind here.
    fn not_typed_leaf(&self) -> Result<TypedPatch, LeafRefusal> {
        Ok(TypedPatch::NotTyped)
    }
}

/// Each kind [`patch_typed_leaf`] claims, by name, with the fields it claims
/// there: a new arm is a row here too, or it never runs.
const TYPED: &[(&str, &[&str])] = &[
    ("Constant", &["value"]),
    ("Transform3", &["translate", "rotate", "scale", "anchor"]),
    ("Matrix4", &["matrix"]),
    ("Composite", &["opacity", "blend"]),
    ("LayerMix", &["opacity"]),
    ("SceneImagePlane", &["opacity"]),
    ("Switch", &["selector"]),
    ("Solid", &["rgb"]),
    ("GradeOps", &["ops"]),
    ("VectorFill", &["paint"]),
    ("VectorStroke", &["stroke"]),
    ("PathOutlineStroke", &["stroke"]),
    ("PathLiteral", &["path"]),
    ("Shapes", &["shapes"]),
    ("PlaneOpacity", &["opacity"]),
    ("PlaneBlur", &["sigma"]),
    ("PathOffset", &["distance"]),
    ("PathAlong", &["distance"]),
    ("TrimPath", &["start", "end"]),
    ("TimeRemap", &["seconds"]),
    ("Sequence", &["clips"]),
    ("Plugin", &["params"]),
];

/// Whether [`patch_typed_leaf`] may take `path` of `kind`: asked before a
/// shared kind is borrowed to change, which copies it.
pub(crate) fn typed(kind: &NodeKind, path: &str) -> bool {
    let Some(head) = path.strip_prefix('/').and_then(|p| p.split('/').next()) else {
        return false;
    };
    TYPED
        .iter()
        .any(|(name, fields)| *name == kind.name() && fields.contains(&head))
}

/// Set the leaf at `path` in `kind` on the typed fast path: no clone or
/// serialisation of the payload (a `GradeOps` op or a blend goes to JSON and
/// back alone). The claimed shapes are the ones graphs animate and edit —
/// `Constant` `/value`; `Transform3` `/translate|rotate|scale|anchor`, whole
/// or `/{i}`; `Matrix4` `/matrix` or `/matrix/{i}`; `Composite` `/blend/…`;
/// `GradeOps` `/ops/{i}/…`; `Composite`, `LayerMix`, `SceneImagePlane` and
/// `PlaneOpacity` `/opacity`; `Switch` `/selector`; `Sequence` `/clips/{i}/opacity`; `Solid`
/// `/rgb` or `/rgb/{i}`; `VectorFill` `/paint/Solid[/{i}]`; `VectorStroke`
/// and `PathOutlineStroke` `/stroke/width|opacity|paint/Solid[/{i}]`;
/// `PathLiteral` `/path/subpaths/{s}/knots/{k}/anchor|in_ctrl|out_ctrl[/{i}]`;
/// `Shapes` `/shapes/{i}/opacity`, `/shapes/{i}/path/…` as `PathLiteral`'s,
/// `/shapes/{i}/fill/…` and `/shapes/{i}/stroke/…` as a fill's paint and a
/// stroke;
/// `PlaneBlur` `/sigma`; `PathOffset` and `PathAlong` `/distance`; `TrimPath`
/// `/start|end`; `TimeRemap` `/seconds`; and a `Plugin`'s `/params/…`, whose leaf stays
/// JSON. A whole vector takes a JSON value, never a sample. Everything else — other kinds,
/// other paths on these kinds, out-of-range or non-canonical indices —
/// answers [`TypedPatch::NotTyped`] unmutated, and the caller falls back
/// to the JSON round-trip, which preserves every other addressable leaf
/// with the original refusals. A claimed leaf refuses [`LeafRefusal::NonFinite`] /
/// [`LeafRefusal::NotNumberOrBool`] / [`LeafRefusal::BadJson`] as its
/// assignment requires, likewise unmutated.
pub(crate) fn patch_typed_leaf(
    kind: &mut NodeKind,
    path: &str,
    assign: LeafAssign<'_>,
) -> Result<TypedPatch, LeafRefusal> {
    let Some(segs) = pointer_segments(path) else {
        return Ok(TypedPatch::NotTyped);
    };
    if segs.is_empty() {
        return Ok(TypedPatch::NotTyped);
    }
    match kind {
        NodeKind::Constant(p) => match segs.as_slice() {
            [only] if only == "value" => assign_f64(&mut p.value, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::Transform3(p) => match segs.as_slice() {
            [field, rest @ ..] => {
                let slot = match field.as_str() {
                    "translate" => &mut p.translate,
                    "rotate" => &mut p.rotate,
                    "scale" => &mut p.scale,
                    "anchor" => &mut p.anchor,
                    _ => return Ok(TypedPatch::NotTyped),
                };
                assign_array(slot, rest, assign, assign_f64)
            }
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::Matrix4(p) => match segs.as_slice() {
            [head, rest @ ..] if head == "matrix" => {
                assign_array(&mut p.matrix, rest, assign, assign_f64)
            }
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::Composite(p) => match segs.as_slice() {
            [only] if only == "opacity" => assign_f32(&mut p.opacity, assign),
            [head, rest @ ..] if head == "blend" => assign_part(&mut p.blend, rest, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::LayerMix(p) => match segs.as_slice() {
            [only] if only == "opacity" => assign_f32(&mut p.opacity, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::SceneImagePlane(p) => match segs.as_slice() {
            [only] if only == "opacity" => assign_f32(&mut p.opacity, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::Switch(p) => match segs.as_slice() {
            [only] if only == "selector" => assign_f64(&mut p.selector, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::Solid(p) => match segs.as_slice() {
            [only, rest @ ..] if only == "rgb" => {
                assign_array(&mut p.rgb, rest, assign, assign_f32)
            }
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::GradeOps(p) => match segs.as_slice() {
            [head, i, rest @ ..] if head == "ops" => {
                assign_indexed(&mut p.ops, i, assign, |op, a| assign_part(op, rest, a))
            }
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::VectorFill(p) => match segs.as_slice() {
            [head, rest @ ..] if head == "paint" => assign_paint(&mut p.paint, rest, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::VectorStroke(p) => match segs.as_slice() {
            [head, rest @ ..] if head == "stroke" => assign_stroke(&mut p.stroke, rest, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::PathOutlineStroke(p) => match segs.as_slice() {
            [head, rest @ ..] if head == "stroke" => assign_stroke(&mut p.stroke, rest, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::PathLiteral(p) => match segs.as_slice() {
            [head, rest @ ..] if head == "path" => assign_knot(&mut p.path, rest, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::Shapes(p) => match segs.as_slice() {
            [head, i, rest @ ..] if head == "shapes" => {
                assign_indexed(&mut p.shapes, i, assign, |shape, a| {
                    assign_shape(shape, rest, a)
                })
            }
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::PlaneOpacity(p) => match segs.as_slice() {
            [only] if only == "opacity" => assign_f32(&mut p.opacity, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::PlaneBlur(p) => match segs.as_slice() {
            [only] if only == "sigma" => assign_f32(&mut p.sigma, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::PathOffset(p) => match segs.as_slice() {
            [only] if only == "distance" => assign_f32(&mut p.distance, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::TrimPath(p) => match segs.as_slice() {
            [only] if only == "start" => assign_f32(&mut p.start, assign),
            [only] if only == "end" => assign_f32(&mut p.end, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::PathAlong(p) => match segs.as_slice() {
            [only] if only == "distance" => assign_f64(&mut p.distance, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::TimeRemap(p) => match segs.as_slice() {
            [only] if only == "seconds" => assign_f64(&mut p.seconds, assign),
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::Sequence(p) => match segs.as_slice() {
            [head, idx, tail] if head == "clips" && tail == "opacity" => {
                let Some(ci) = segment_index(idx) else {
                    return Ok(TypedPatch::NotTyped);
                };
                match p.clips.get_mut(ci) {
                    Some(clip) => assign_f32(&mut clip.opacity, assign),
                    None => Ok(TypedPatch::NotTyped),
                }
            }
            _ => Ok(TypedPatch::NotTyped),
        },
        NodeKind::Plugin(p) => match segs.first().map(String::as_str) {
            Some("params") => match json_leaf_mut(&mut p.params, &segs[1..]) {
                Some(leaf) => assign_json_leaf(leaf, assign),
                None => Ok(TypedPatch::NotTyped),
            },
            _ => Ok(TypedPatch::NotTyped),
        },
        other => other.not_typed_leaf(),
    }
}

/// `leaves` (each a curve's index, path and sample) set in one JSON
/// round-trip (the fallback of [`resolve`]): serialise `kind`, set each by
/// [`assign_json_leaf`]'s conversions, deserialise once. A refusal names the
/// first curve that setting them one at a time refuses, under `field`.
fn resolve_json(
    kind: &NodeKind,
    leaves: &[(usize, &str, f64)],
    field: &str,
) -> Result<NodeKind, PixlError> {
    let at_once = || -> Result<NodeKind, PixlError> {
        let mut doc = serde_json::to_value(kind).map_err(|e| PixlError::invalid(field, e))?;
        for &(i, path, v) in leaves {
            let bad = |d: &str| PixlError::invalid(&format!("{field}.curves[{i}].path"), d);
            let payload =
                payload_mut(&mut doc).ok_or_else(|| bad("the payload is not an object"))?;
            let leaf = payload
                .pointer_mut(path)
                .ok_or_else(|| bad("names no field of the payload"))?;
            assign_json_leaf(leaf, LeafAssign::Sample(v)).map_err(|e| refused(e, i, v, field))?;
        }
        serde_json::from_value(doc).map_err(|e| {
            // Named by the curve when it is the only one; else replaced below.
            let (i, _, v) = leaves[0];
            PixlError::invalid(
                &format!("{field}.curves[{i}].curve"),
                format!("sampled {v}, the resolved payload: {e}"),
            )
        })
    };
    at_once().or_else(|e| match leaves {
        [_] => Err(e),
        _ => leaves.iter().try_fold(kind.clone(), |k, leaf| {
            resolve_json(&k, std::slice::from_ref(leaf), field)
        }),
    })
}

/// A leaf's refusal, naming curve `i` under `field`, its sample `v`.
fn refused(e: LeafRefusal, i: usize, v: f64, field: &str) -> PixlError {
    match e {
        LeafRefusal::NonFinite(sampled) => PixlError::invalid(
            &format!("{field}.curves[{i}].curve"),
            format!("sampled {sampled}, not a finite number"),
        ),
        LeafRefusal::NotNumberOrBool => PixlError::invalid(
            &format!("{field}.curves[{i}].path"),
            "names a leaf that is not a number or a bool",
        ),
        LeafRefusal::BadJson(e) => PixlError::invalid(
            &format!("{field}.curves[{i}].curve"),
            format!("sampled {v}, not a finite number: {e}"),
        ),
    }
}

/// `kind` with each curve's leaf set to `values[i]`. A number leaf takes the
/// value (an integer leaf rounded), a bool leaf `round(v) != 0`; a path that
/// names nothing, or names something else, is refused by
/// `{field}.curves[i].path`. Curves apply in slice order on one typed
/// clone: the shapes [`patch_typed_leaf`] claims patch in place, and each run
/// of other leaves round-trips through JSON once (the fallback that preserves
/// every other addressable leaf), so order and refusals match setting them
/// one at a time.
pub(crate) fn resolve(
    kind: &NodeKind,
    curves: &[ParamCurve],
    values: &[f64],
    field: &str,
) -> Result<NodeKind, PixlError> {
    let mut resolved = kind.clone();
    // The untyped leaves not yet set.
    let mut waiting = Vec::new();
    for (i, (c, &v)) in curves.iter().zip(values).enumerate() {
        let leaf = (i, c.path.as_str(), v);
        if !typed(&resolved, &c.path) {
            waiting.push(leaf);
            continue;
        }
        // Set in the curves' order, so the first refused is the one named.
        if !waiting.is_empty() {
            resolved = resolve_json(&resolved, &waiting, field)?;
            waiting.clear();
        }
        match patch_typed_leaf(&mut resolved, &c.path, LeafAssign::Sample(v)) {
            Ok(TypedPatch::Applied(_)) => {}
            Ok(TypedPatch::NotTyped) => waiting.push(leaf),
            Err(e) => return Err(refused(e, i, v, field)),
        }
    }
    if !waiting.is_empty() {
        resolved = resolve_json(&resolved, &waiting, field)?;
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::color::grade::{Blend, GradeOp, GradeSpace, Primary};
    use crate::graph::edit::{Edit, apply_edits};
    use crate::graph::nodes::composite::Composite;
    use crate::graph::nodes::constant::Constant;
    use crate::graph::nodes::crop::Crop;
    use crate::graph::nodes::grade_ops::GradeOps;
    use crate::graph::nodes::scene::scene_image_plane::SceneImagePlane;
    use crate::graph::nodes::solid::Solid;
    use crate::graph::nodes::time::sequence::{EdgeTransition, Sequence, SequenceClip};
    use crate::graph::nodes::time::switch::Switch;
    use crate::graph::nodes::transform3::Transform3;
    use crate::graph::value::Shading;
    use crate::graph::{ColourState, PluginNode, Referred};
    use crate::request::Resampler;
    use crate::time::Time;

    const DISPLAY: ColourState = ColourState {
        headroom_nits: None,
        referred: Referred::Display,
        unbounded: false,
    };
    const FIELD: &str = "nodes[0]";

    fn leaf(path: &str) -> ParamCurve {
        ParamCurve {
            path: path.to_string(),
            curve: Curve::Constant(0.0),
        }
    }

    fn one(kind: &NodeKind, path: &str, v: f64) -> Result<NodeKind, PixlError> {
        resolve(kind, &[leaf(path)], &[v], FIELD)
    }

    fn refusal(e: &PixlError) -> (String, String) {
        match e {
            PixlError::InvalidRequest { field, detail } => (field.clone(), detail.clone()),
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    fn transform3() -> Transform3 {
        Transform3 {
            translate: [0.0, 0.0, 0.0],
            rotate: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            anchor: [0.0, 0.0, 0.0],
        }
    }

    fn grey(level: f32, alpha: f32) -> Solid {
        Solid {
            rect: crate::graph::Rect::new(0, 0, 2, 2),
            rgb: [level; 3],
            alpha,
            colour: DISPLAY,
        }
    }

    fn clip(opacity: f32) -> SequenceClip {
        SequenceClip {
            start: Time::from_seconds_f64(0.0),
            duration: Time::from_seconds_f64(1.0),
            opacity,
            transition_in: EdgeTransition::Cut,
            transition_out: EdgeTransition::Cut,
        }
    }

    fn plugin(params: serde_json::Value) -> NodeKind {
        NodeKind::Plugin(PluginNode {
            id: "test".to_string(),
            params,
        })
    }

    /// A leaf's signedness is its field's, not its stated value's: `Crop`'s
    /// `x` (`i64`, stated 0) goes negative; its `width` (`u32`) refuses.
    #[test]
    fn a_negative_sample_reaches_a_signed_leaf_and_is_refused_by_an_unsigned_one() {
        let crop = |x, width| {
            NodeKind::Crop(Crop {
                rect: crate::graph::Rect::new(x, 0, width, 100),
            })
        };
        assert_eq!(
            one(&crop(0, 100), "/rect/x", -50.0).ok(),
            Some(crop(-50, 100))
        );
        let e = one(&crop(0, 100), "/rect/width", -50.0).expect_err("refused");
        assert_eq!(refusal(&e).0, format!("{FIELD}.curves[0].curve"));
    }

    /// Every claimed shape patches from the sample, and a plug-in's JSON
    /// leaves convert by kind (bool / unsigned / signed / float, with
    /// `~1` / `~0` escapes); a `GradeOps` op leaf resolves identically.
    #[test]
    fn typed_shapes_and_conversions_apply() {
        let mut t = transform3();
        t.translate[1] = 7.0;
        let mut rotate = transform3();
        rotate.rotate[2] = 45.0;
        let mut scale = transform3();
        scale.scale[0] = 2.0;
        let mut solid = Solid {
            rect: crate::graph::Rect::new(0, 0, 2, 2),
            rgb: [0.0, 0.0, 0.0],
            alpha: 1.0,
            colour: DISPLAY,
        };
        solid.rgb[2] = 0.5;
        let rows: Vec<(&str, NodeKind, &str, f64, NodeKind)> = vec![
            (
                "Constant /value",
                NodeKind::Constant(Constant { value: 1.0 }),
                "/value",
                2.5,
                NodeKind::Constant(Constant { value: 2.5 }),
            ),
            (
                "Transform3 /translate/1",
                NodeKind::Transform3(transform3()),
                "/translate/1",
                7.0,
                NodeKind::Transform3(t),
            ),
            (
                "Transform3 /rotate/2",
                NodeKind::Transform3(transform3()),
                "/rotate/2",
                45.0,
                NodeKind::Transform3(rotate),
            ),
            (
                "Transform3 /scale/0",
                NodeKind::Transform3(transform3()),
                "/scale/0",
                2.0,
                NodeKind::Transform3(scale),
            ),
            (
                "Composite /opacity",
                NodeKind::Composite(Composite {
                    blend: Blend::NORMAL,
                    opacity: 1.0,
                }),
                "/opacity",
                0.25,
                NodeKind::Composite(Composite {
                    blend: Blend::NORMAL,
                    opacity: 0.25,
                }),
            ),
            (
                "SceneImagePlane /opacity",
                NodeKind::SceneImagePlane(SceneImagePlane {
                    resampler: Resampler::Bilinear,
                    opacity: 1.0,
                    shading: Shading::Unlit,
                }),
                "/opacity",
                0.5,
                NodeKind::SceneImagePlane(SceneImagePlane {
                    resampler: Resampler::Bilinear,
                    opacity: 0.5,
                    shading: Shading::Unlit,
                }),
            ),
            (
                "Switch /selector",
                NodeKind::Switch(Switch {
                    inputs: 2,
                    selector: 0.0,
                }),
                "/selector",
                1.0,
                NodeKind::Switch(Switch {
                    inputs: 2,
                    selector: 1.0,
                }),
            ),
            (
                "Sequence /clips/1/opacity",
                NodeKind::Sequence(Sequence {
                    canvas: [2, 2],
                    colour: DISPLAY,
                    clips: vec![clip(0.1), clip(0.2)],
                }),
                "/clips/1/opacity",
                0.75,
                NodeKind::Sequence(Sequence {
                    canvas: [2, 2],
                    colour: DISPLAY,
                    clips: vec![clip(0.1), clip(0.75)],
                }),
            ),
            (
                "Solid /rgb/2",
                NodeKind::Solid(Solid {
                    rect: crate::graph::Rect::new(0, 0, 2, 2),
                    rgb: [0.0, 0.0, 0.0],
                    alpha: 1.0,
                    colour: DISPLAY,
                }),
                "/rgb/2",
                0.5,
                NodeKind::Solid(solid),
            ),
            (
                "Plugin bool /params/flag at 0.4 rounds to false",
                plugin(json!({ "flag": true })),
                "/params/flag",
                0.4,
                plugin(json!({ "flag": false })),
            ),
            (
                "Plugin bool /params/flag at 0.6 rounds to true",
                plugin(json!({ "flag": false })),
                "/params/flag",
                0.6,
                plugin(json!({ "flag": true })),
            ),
            (
                "Plugin /params/count stated 3 takes a negative",
                plugin(json!({ "count": 3u64 })),
                "/params/count",
                -3.7,
                plugin(json!({ "count": -4 })),
            ),
            (
                "Plugin unsigned /params/count rounds",
                plugin(json!({ "count": 3u64 })),
                "/params/count",
                2.6,
                plugin(json!({ "count": 3u64 })),
            ),
            (
                "Plugin signed /params/offset rounds",
                plugin(json!({ "offset": -2 })),
                "/params/offset",
                -2.6,
                plugin(json!({ "offset": -3 })),
            ),
            (
                "Plugin float /params/gain",
                plugin(json!({ "gain": 1.5 })),
                "/params/gain",
                2.5,
                plugin(json!({ "gain": 2.5 })),
            ),
            (
                "Plugin escape ~1 in /params/a~1b",
                plugin(json!({ "a/b": 1.5 })),
                "/params/a~1b",
                9.0,
                plugin(json!({ "a/b": 9.0 })),
            ),
            (
                "Plugin escape ~0 in /params/a~0b",
                plugin(json!({ "a~b": 1.5 })),
                "/params/a~0b",
                9.0,
                plugin(json!({ "a~b": 9.0 })),
            ),
            (
                "GradeOps /ops/0/Primary/exposure",
                NodeKind::GradeOps(GradeOps {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Primary(Primary::IDENTITY)],
                }),
                "/ops/0/Primary/exposure",
                1.5,
                NodeKind::GradeOps(GradeOps {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Primary(Primary {
                        exposure: 1.5,
                        ..Primary::IDENTITY
                    })],
                }),
            ),
            (
                "Transform3 /anchor/1",
                NodeKind::Transform3(transform3()),
                "/anchor/1",
                4.0,
                NodeKind::Transform3(Transform3 {
                    anchor: [0.0, 4.0, 0.0],
                    ..transform3()
                }),
            ),
            (
                "Solid fallback /alpha",
                NodeKind::Solid(grey(0.0, 1.0)),
                "/alpha",
                0.25,
                NodeKind::Solid(grey(0.0, 0.25)),
            ),
        ];
        for (name, kind, path, v, expected) in rows {
            assert_eq!(one(&kind, path, v).expect(name), expected, "{name}");
        }
    }

    /// Refusals keep the serialising original's fields and details:
    /// unknown and out-of-range paths name no field, a whole payload or a
    /// non-numeric leaf is not a number or a bool, and a non-finite sample
    /// on a float leaf names the curve.
    #[test]
    fn refusals_keep_their_fields() {
        let constant = NodeKind::Constant(Constant { value: 1.0 });
        let rows: Vec<(&str, NodeKind, &str, f64, &str, &str)> = vec![
            (
                "Constant unknown path",
                constant.clone(),
                "/bogus",
                1.0,
                "nodes[0].curves[0].path",
                "names no field of the payload",
            ),
            (
                "Constant whole-payload path",
                constant.clone(),
                "",
                1.0,
                "nodes[0].curves[0].path",
                "names a leaf that is not a number or a bool",
            ),
            (
                "Constant non-finite sample",
                constant.clone(),
                "/value",
                f64::INFINITY,
                "nodes[0].curves[0].curve",
                "sampled inf, not a finite number",
            ),
            (
                "Composite f32 non-finite sample",
                NodeKind::Composite(Composite {
                    blend: Blend::NORMAL,
                    opacity: 1.0,
                }),
                "/opacity",
                f64::NAN,
                "nodes[0].curves[0].curve",
                "sampled NaN, not a finite number",
            ),
            (
                "Transform3 index out of range",
                NodeKind::Transform3(transform3()),
                "/translate/9",
                1.0,
                "nodes[0].curves[0].path",
                "names no field of the payload",
            ),
            (
                "Transform3 array leaf",
                NodeKind::Transform3(transform3()),
                "/translate",
                1.0,
                "nodes[0].curves[0].path",
                "names a leaf that is not a number or a bool",
            ),
            (
                "Sequence clip out of range",
                NodeKind::Sequence(Sequence {
                    canvas: [2, 2],
                    colour: DISPLAY,
                    clips: vec![clip(0.1)],
                }),
                "/clips/9/opacity",
                0.5,
                "nodes[0].curves[0].path",
                "names no field of the payload",
            ),
            (
                "Solid rgb index out of range",
                NodeKind::Solid(Solid {
                    rect: crate::graph::Rect::new(0, 0, 2, 2),
                    rgb: [0.0; 3],
                    alpha: 1.0,
                    colour: DISPLAY,
                }),
                "/rgb/3",
                0.5,
                "nodes[0].curves[0].path",
                "names no field of the payload",
            ),
            (
                "Plugin string leaf",
                plugin(json!({ "label": "x" })),
                "/params/label",
                1.0,
                "nodes[0].curves[0].path",
                "names a leaf that is not a number or a bool",
            ),
            (
                "Plugin unknown params path",
                plugin(json!({ "label": "x" })),
                "/params/nope",
                1.0,
                "nodes[0].curves[0].path",
                "names no field of the payload",
            ),
            (
                "GradeOps has no top-level /exposure",
                NodeKind::GradeOps(GradeOps {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Primary(Primary::IDENTITY)],
                }),
                "/exposure",
                1.0,
                "nodes[0].curves[0].path",
                "names no field of the payload",
            ),
        ];
        for (name, kind, path, v, field, detail) in rows {
            let e = one(&kind, path, v).expect_err(name);
            assert_eq!(
                refusal(&e),
                (field.to_string(), detail.to_string()),
                "{name}"
            );
        }
    }

    /// A typed leaf ends where the payload written to JSON, set there and read
    /// back would, and an edit's inverse is the old leaf as written.
    #[test]
    fn typed_leaves_read_as_the_payload_written_and_read_back() {
        let stroke = json!({
            "width": 2.0, "paint": { "Solid": [0.0, 0.0, 0.0] }, "opacity": 1.0,
            "align": "Centre", "cap": "Butt", "join": "Miter", "miter_limit": 4.0,
            "dashes": [], "dash_offset": 0.0, "width_profile": null
        });
        let knot = json!({ "anchor": [0.0, 0.0], "in_ctrl": [0.0, 0.0], "out_ctrl": [0.0, 0.0] });
        let path = json!({ "path": {
            "subpaths": [{ "closed": false, "knots": [knot], "op": "Combine" }],
            "fill_rule": "NonZero", "inverted": false
        } });
        let fill = json!({ "canvas": [4, 4], "paint": { "Solid": [0.0, 0.0, 0.0] } });
        let outline = json!({ "stroke": stroke });
        let stroked = json!({ "canvas": [4, 4], "stroke": stroke });
        let trim = json!({ "start": 0.0, "end": 1.0 });
        let composite = json!({
            "blend": { "mode": "Normal", "space": "LinearWorking" }, "opacity": 1.0
        });
        let matrix = json!({ "matrix": [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0
        ] });
        let white = json!({ "r": 1.0, "g": 1.0, "b": 1.0 });
        let grade = json!({ "space": "LinearWorking", "ops": [{ "Primary": {
            "exposure": 0.0, "lift": { "r": -0.0, "g": 0.1, "b": 0.0 }, "gamma": white,
            "gain": white, "contrast": 1.0, "contrast_pivot": 0.18, "saturation": 1.0,
            "hue_shift": 0.0
        } }] });
        let rows = [
            ("Composite", &composite, "/blend/mode", json!("Multiply")),
            (
                "Composite",
                &composite,
                "/blend",
                json!({ "mode": "Screen", "space": "LinearWorking" }),
            ),
            ("Matrix4", &matrix, "/matrix/12", json!(3.5)),
            ("GradeOps", &grade, "/ops/0/Primary/exposure", json!(0.1)),
            ("GradeOps", &grade, "/ops/0/Primary/gain/g", json!(1.3)),
            ("VectorFill", &fill, "/paint/Solid", json!([1.0, 0.5, 0.25])),
            ("VectorFill", &fill, "/paint/Solid/1", json!(0.5)),
            ("VectorStroke", &stroked, "/stroke/width", json!(3.5)),
            ("VectorStroke", &stroked, "/stroke/opacity", json!(0.5)),
            (
                "VectorStroke",
                &stroked,
                "/stroke/paint/Solid/2",
                json!(0.5),
            ),
            ("PathOutlineStroke", &outline, "/stroke/width", json!(0.5)),
            (
                "PathLiteral",
                &path,
                "/path/subpaths/0/knots/0/anchor",
                json!([3.0, -4.0]),
            ),
            (
                "PathLiteral",
                &path,
                "/path/subpaths/0/knots/0/in_ctrl/0",
                json!(-1.5),
            ),
            (
                "PathLiteral",
                &path,
                "/path/subpaths/0/knots/0/out_ctrl/1",
                json!(2.5),
            ),
            (
                "PlaneOpacity",
                &json!({ "opacity": 1.0 }),
                "/opacity",
                json!(0.25),
            ),
            ("PlaneBlur", &json!({ "sigma": 1.0 }), "/sigma", json!(2.5)),
            (
                "PathOffset",
                &json!({ "distance": 1.0, "join": "Round" }),
                "/distance",
                json!(-2.0),
            ),
            ("TrimPath", &trim, "/start", json!(0.25)),
            ("TrimPath", &trim, "/end", json!(0.75)),
            (
                "TimeRemap",
                &json!({ "seconds": 0.0 }),
                "/seconds",
                json!(1.5),
            ),
        ];
        for (name, payload, at, value) in rows {
            let read = |doc| serde_json::from_value::<NodeKind>(doc).expect(name);
            let mut doc = json!({});
            doc[name] = payload.clone();
            let mut kind = read(doc.clone());
            let pointer = format!("/{name}{at}");
            let written = serde_json::to_value(&kind).expect(name);
            let old = written.pointer(&pointer).expect(name).clone();
            *doc.pointer_mut(&pointer).expect(name) = value.clone();
            let got = patch_typed_leaf(&mut kind, at, LeafAssign::Json(&value));
            assert!(
                matches!(&got, Ok(TypedPatch::Applied(Some(v))) if *v == old),
                "{name} {at}: {got:?}"
            );
            assert_eq!(kind, read(doc), "{name} {at}");
        }
    }

    /// Curves apply in slice order across the fast path and the fallback:
    /// the last write to a leaf wins.
    #[test]
    fn curves_apply_in_slice_order_across_paths() {
        let kind = NodeKind::Solid(grey(0.0, 1.0));
        let curves = vec![leaf("/alpha"), leaf("/rgb/0"), leaf("/rgb/0")];
        let got = resolve(&kind, &curves, &[0.5, 1.0, 2.0], FIELD).expect("resolve");
        let want = Solid {
            rgb: [2.0, 0.0, 0.0],
            ..grey(0.0, 0.5)
        };
        assert_eq!(got, NodeKind::Solid(want));
    }

    /// Untyped leaves set in one round trip come out as each alone would,
    /// and the refusal names the curve at fault.
    #[test]
    fn untyped_curves_share_one_round_trip() {
        let crop = |x, y, width| {
            NodeKind::Crop(Crop {
                rect: crate::graph::Rect::new(x, y, width, 100),
            })
        };
        let curves = [leaf("/rect/x"), leaf("/rect/y"), leaf("/rect/width")];
        let got = resolve(&crop(0, 0, 100), &curves, &[3.0, -4.0, 7.0], FIELD);
        assert_eq!(got.ok(), Some(crop(3, -4, 7)));
        let e = resolve(&crop(0, 0, 100), &curves, &[3.0, -4.0, -7.0], FIELD).expect_err("width");
        assert_eq!(refusal(&e).0, format!("{FIELD}.curves[2].curve"));
    }

    /// `Edit::SetParam` shares the core: claimed shapes patch typed (the
    /// inverse restores the old leaf), unclaimed ones keep the JSON
    /// round-trip and its `{field}.value` refusal.
    #[test]
    fn set_param_shares_the_leaf_core() {
        let node = |kind: NodeKind| crate::graph::Node {
            uid: Uid(1),
            name: "n".to_string(),
            kind: kind.into(),
            curves: Vec::new(),
            inputs: Vec::new(),
        };
        let graph = |kind: NodeKind| crate::graph::Graph {
            nodes: vec![node(kind)],
            outputs: Vec::new(),
        };

        let g = graph(NodeKind::Constant(Constant { value: 1.0 }));
        let (next, undo) = apply_edits(
            &g,
            &[Edit::SetParam {
                uid: Uid(1),
                path: "/value".to_string(),
                value: json!(2.5),
            }],
        )
        .expect("typed SetParam");
        assert_eq!(
            *next.nodes[0].kind,
            NodeKind::Constant(Constant { value: 2.5 })
        );
        let (back, _) = apply_edits(&next, &undo).expect("undo");
        assert_eq!(back, g);

        let g = graph(NodeKind::Solid(grey(0.0, 1.0)));
        let (next, undo) = apply_edits(
            &g,
            &[Edit::SetParam {
                uid: Uid(1),
                path: "/alpha".to_string(),
                value: json!(0.5),
            }],
        )
        .expect("fallback SetParam");
        assert_eq!(*next.nodes[0].kind, NodeKind::Solid(grey(0.0, 0.5)));
        let (back, _) = apply_edits(&next, &undo).expect("undo");
        assert_eq!(back, g);

        let g = graph(NodeKind::Constant(Constant { value: 1.0 }));
        let e = apply_edits(
            &g,
            &[Edit::SetParam {
                uid: Uid(1),
                path: "/value".to_string(),
                value: json!("x"),
            }],
        )
        .expect_err("a string for an f64 leaf");
        assert_eq!(refusal(&e).0, "edits[0].value");
    }
}
