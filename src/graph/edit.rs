//! Edits by uid, applied purely: [`apply_edits`] returns the new graph and
//! the edits that restore the old one exactly. History, undo stacks and
//! storage are the host's.

use serde::{Deserialize, Serialize};

use super::curve::{Curve, LeafAssign, ParamCurve, TypedPatch, patch_typed_leaf, payload_mut};
use super::{Graph, Input, Node, NodeKind, Output, Uid};
use crate::error::PixlError;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Edit {
    /// Set the payload leaf at the JSON pointer `path` (`""` is the whole
    /// payload) to `value`.
    SetParam {
        uid: Uid,
        path: String,
        value: serde_json::Value,
    },
    /// Set (in place, else appended) or remove the curve on `path`.
    SetCurve {
        uid: Uid,
        path: String,
        /// Stated even when `null`: a misspelled field must not remove.
        #[serde(deserialize_with = "Option::deserialize")]
        curve: Option<Curve>,
    },
    /// Insert `node` at `index` of `nodes`.
    AddNode {
        node: Node,
        index: usize,
    },
    /// Remove the node and every edge and output from it. A curve another
    /// node drives from it is refused (remove the curve first).
    RemoveNode {
        uid: Uid,
    },
    /// Remove the node alone: edges, curves and outputs naming it stay. The
    /// exact inverse of `AddNode`.
    TakeNode {
        uid: Uid,
    },
    /// Make `port`'s edges exactly `from` (one edge at the first one's
    /// place, else appended) or none.
    Connect {
        uid: Uid,
        port: String,
        #[serde(deserialize_with = "Option::deserialize")]
        from: Option<Uid>,
    },
    Rename {
        uid: Uid,
        name: String,
    },
    /// Move the node to `index` of `nodes`.
    MoveNode {
        uid: Uid,
        index: usize,
    },
    /// Point output `name` at `from` (in place, else appended), or remove it.
    SetOutput {
        name: String,
        #[serde(deserialize_with = "Option::deserialize")]
        from: Option<Uid>,
    },
    /// Replace the node with uid `uid` by `node` (same uid), in place. The
    /// inverse of the edits that change a node's lists.
    ReplaceNode {
        uid: Uid,
        node: Node,
    },
    /// Replace the whole output list.
    SetOutputs {
        outputs: Vec<Output>,
    },
}

/// `edits` applied in order to a copy of `graph`, and the inverse edits:
/// applying them to the result gives `graph` back exactly. The result is
/// not checked as a graph (a render does that); an edit that cannot apply
/// is refused by `edits[i]…`.
pub fn apply_edits(graph: &Graph, edits: &[Edit]) -> Result<(Graph, Vec<Edit>), PixlError> {
    let mut g = graph.clone();
    let mut undo: Vec<Vec<Edit>> = Vec::with_capacity(edits.len());
    for (i, e) in edits.iter().enumerate() {
        undo.push(apply(&mut g, e, &format!("edits[{i}]"))?);
    }
    Ok((g, undo.into_iter().rev().flatten().collect()))
}

fn at(g: &Graph, uid: Uid, field: &str) -> Result<usize, PixlError> {
    g.nodes.iter().position(|n| n.uid == uid).ok_or_else(|| {
        PixlError::invalid(&format!("{field}.uid"), format!("no node has uid {uid}"))
    })
}

/// A `SetParam` the typed core did not claim, through the JSON round-trip:
/// replace the leaf at `path` verbatim, deserialise, and return the leaf's
/// old value (the edit's inverse). Refusals name `{field}.path` /
/// `{field}.value`, as always.
fn set_param_json(
    kind: &mut NodeKind,
    path: &str,
    value: &serde_json::Value,
    field: &str,
) -> Result<serde_json::Value, PixlError> {
    let bad = |d: &str| PixlError::invalid(&format!("{field}.path"), d);
    let mut doc = serde_json::to_value(&*kind).map_err(|e| PixlError::invalid(field, e))?;
    let leaf = payload_mut(&mut doc)
        .ok_or_else(|| bad("the payload is not an object"))?
        .pointer_mut(path)
        .ok_or_else(|| bad("names no field of the payload"))?;
    let old = std::mem::replace(leaf, value.clone());
    *kind = serde_json::from_value::<NodeKind>(doc)
        .map_err(|e| PixlError::invalid(&format!("{field}.value"), e))?;
    Ok(old)
}

/// One edit, in place; returns its inverse.
fn apply(g: &mut Graph, e: &Edit, field: &str) -> Result<Vec<Edit>, PixlError> {
    let replace = |g: &Graph, i: usize| Edit::ReplaceNode {
        uid: g.nodes[i].uid,
        node: g.nodes[i].clone(),
    };
    Ok(match e {
        Edit::SetParam { uid, path, value } => {
            let i = at(g, *uid, field)?;
            // The typed core `curve::resolve` shares: a claimed shape
            // patches in place and hands back the leaf's old value for the
            // inverse. `patch_typed_leaf` mutates nothing on `NotTyped` or
            // refusal, so those fall through to the JSON round-trip below,
            // which keeps the original refusals (including a leaf the
            // typed conversion would not take) byte for byte.
            let old = match patch_typed_leaf(&mut g.nodes[i].kind, path, LeafAssign::Json(value)) {
                Ok(TypedPatch::Applied(Some(old))) => old,
                Ok(TypedPatch::Applied(None)) => {
                    return Err(PixlError::invariant(
                        field,
                        "a JSON assignment captured no old value",
                    ));
                }
                Ok(TypedPatch::NotTyped) | Err(_) => {
                    set_param_json(&mut g.nodes[i].kind, path, value, field)?
                }
            };
            vec![Edit::SetParam {
                uid: *uid,
                path: path.clone(),
                value: old,
            }]
        }
        Edit::SetCurve { uid, path, curve } => {
            let i = at(g, *uid, field)?;
            let inverse = replace(g, i);
            let curves = &mut g.nodes[i].curves;
            let found = curves.iter().position(|c| &c.path == path);
            match (found, curve) {
                (Some(k), Some(c)) => curves[k].curve = c.clone(),
                (None, Some(c)) => curves.push(ParamCurve {
                    path: path.clone(),
                    curve: c.clone(),
                }),
                (Some(k), None) => {
                    curves.remove(k);
                }
                (None, None) => {}
            }
            vec![inverse]
        }
        Edit::AddNode { node, index } => {
            if g.nodes.iter().any(|n| n.uid == node.uid) {
                return Err(PixlError::invalid(
                    &format!("{field}.node.uid"),
                    format!("{} is taken", node.uid),
                ));
            }
            if *index > g.nodes.len() {
                return Err(PixlError::invalid(
                    &format!("{field}.index"),
                    format!("past the {} nodes", g.nodes.len()),
                ));
            }
            g.nodes.insert(*index, node.clone());
            vec![Edit::TakeNode { uid: node.uid }]
        }
        Edit::RemoveNode { uid } => {
            let i = at(g, *uid, field)?;
            if let Some(n) = g
                .nodes
                .iter()
                .find(|n| n.curves.iter().any(|c| c.curve.refs().contains(uid)))
            {
                return Err(PixlError::invalid(
                    &format!("{field}.uid"),
                    format!(
                        "{} has a curve driven by {uid}; remove the curve first",
                        n.uid
                    ),
                ));
            }
            let node = g.nodes.remove(i);
            let mut inverse = vec![Edit::AddNode { node, index: i }];
            for k in 0..g.nodes.len() {
                if g.nodes[k].inputs.iter().any(|x| x.from == *uid) {
                    inverse.push(replace(g, k));
                    g.nodes[k].inputs.retain(|x| x.from != *uid);
                }
            }
            if g.outputs.iter().any(|o| o.from == *uid) {
                inverse.push(Edit::SetOutputs {
                    outputs: g.outputs.clone(),
                });
                g.outputs.retain(|o| o.from != *uid);
            }
            inverse
        }
        Edit::TakeNode { uid } => {
            let i = at(g, *uid, field)?;
            vec![Edit::AddNode {
                node: g.nodes.remove(i),
                index: i,
            }]
        }
        Edit::Connect { uid, port, from } => {
            let i = at(g, *uid, field)?;
            let inverse = replace(g, i);
            let inputs = &mut g.nodes[i].inputs;
            let first = inputs.iter().position(|x| &x.port == port);
            inputs.retain(|x| &x.port != port);
            if let Some(from) = from {
                let edge = Input {
                    port: port.clone(),
                    from: *from,
                };
                match first {
                    Some(k) => inputs.insert(k, edge),
                    None => inputs.push(edge),
                }
            }
            vec![inverse]
        }
        Edit::Rename { uid, name } => {
            let i = at(g, *uid, field)?;
            let old = std::mem::replace(&mut g.nodes[i].name, name.clone());
            vec![Edit::Rename {
                uid: *uid,
                name: old,
            }]
        }
        Edit::MoveNode { uid, index } => {
            let i = at(g, *uid, field)?;
            if *index >= g.nodes.len() {
                return Err(PixlError::invalid(
                    &format!("{field}.index"),
                    format!("past the {} nodes", g.nodes.len()),
                ));
            }
            let node = g.nodes.remove(i);
            g.nodes.insert(*index, node);
            vec![Edit::MoveNode {
                uid: *uid,
                index: i,
            }]
        }
        Edit::SetOutput { name, from } => {
            let inverse = Edit::SetOutputs {
                outputs: g.outputs.clone(),
            };
            let found = g.outputs.iter().position(|o| &o.name == name);
            match (found, from) {
                (Some(k), Some(f)) => g.outputs[k].from = *f,
                (None, Some(f)) => g.outputs.push(Output {
                    name: name.clone(),
                    from: *f,
                }),
                (Some(k), None) => {
                    g.outputs.remove(k);
                }
                (None, None) => {}
            }
            vec![inverse]
        }
        Edit::ReplaceNode { uid, node } => {
            let i = at(g, *uid, field)?;
            if node.uid != *uid {
                return Err(PixlError::invalid(
                    &format!("{field}.node.uid"),
                    "a replacement keeps its node's uid",
                ));
            }
            vec![Edit::ReplaceNode {
                uid: *uid,
                node: std::mem::replace(&mut g.nodes[i], node.clone()),
            }]
        }
        Edit::SetOutputs { outputs } => vec![Edit::SetOutputs {
            outputs: std::mem::replace(&mut g.outputs, outputs.clone()),
        }],
    })
}
