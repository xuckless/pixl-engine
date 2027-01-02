//! Edits by uid, applied purely: [`apply_edits`] returns the new graph and
//! the edits that restore the old one exactly. History, undo stacks and
//! storage are the host's.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::curve::{
    Curve, LeafAssign, ParamCurve, TypedPatch, patch_typed_leaf, payload_mut, typed,
};
use super::{Graph, Input, Kind, Node, Output, Uid};
use crate::error::PixlError;

/// One change to a graph, by uid. A refusal names `edits[i]` and the field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Edit {
    /// Set the payload leaf at the JSON pointer `path` (`""` is the whole
    /// payload) to `value`.
    SetParam {
        /// The node changed; refused by `uid` when there is none.
        uid: Uid,
        /// A JSON pointer into the node's payload; refused by `path` when it names no field.
        path: String,
        /// The new value; refused by `value` when the field's type does not take it.
        value: serde_json::Value,
    },
    /// Set (in place, else appended) or remove the curve on `path`.
    SetCurve {
        /// The node changed; refused by `uid` when there is none.
        uid: Uid,
        /// The JSON pointer of the payload leaf the curve drives.
        path: String,
        /// Stated even when `null`: a misspelled field must not remove.
        #[serde(deserialize_with = "Option::deserialize")]
        curve: Option<Curve>,
    },
    /// Insert `node` at `index` of `nodes`.
    AddNode {
        /// The node inserted; refused by `node.uid` when its uid is taken.
        node: Node,
        /// Its place in `nodes`, from 0, at most the node count.
        index: usize,
    },
    /// Remove the node and every edge and output from it. A curve another
    /// node drives from it is refused (remove the curve first).
    RemoveNode {
        /// The node removed; refused by `uid` when there is none or a curve reads it.
        uid: Uid,
    },
    /// Remove the node alone: edges, curves and outputs naming it stay. The
    /// exact inverse of `AddNode`.
    TakeNode {
        /// The node taken out; refused by `uid` when there is none.
        uid: Uid,
    },
    /// Make `port`'s edges exactly `from` (one edge at the first one's
    /// place, else appended) or none.
    Connect {
        /// The node whose inputs change.
        uid: Uid,
        /// The name of the input port.
        port: String,
        /// The node to feed the port; `None` disconnects it.
        #[serde(deserialize_with = "Option::deserialize")]
        from: Option<Uid>,
    },
    /// Give a node another name.
    Rename {
        /// The node renamed.
        uid: Uid,
        /// The new name, for reports only.
        name: String,
    },
    /// Move the node to `index` of `nodes`.
    MoveNode {
        /// The node moved.
        uid: Uid,
        /// Its new place in `nodes`, from 0, below the node count.
        index: usize,
    },
    /// Point output `name` at `from` (in place, else appended), or remove it.
    SetOutput {
        /// The output's name.
        name: String,
        /// The node it reads; `None` removes the output.
        #[serde(deserialize_with = "Option::deserialize")]
        from: Option<Uid>,
    },
    /// Replace the node with uid `uid` by `node` (same uid), in place. The
    /// inverse of the edits that change a node's lists.
    ReplaceNode {
        /// The node replaced; refused by `uid` when there is none.
        uid: Uid,
        /// The new node, with the same uid (else refused by `node.uid`).
        node: Node,
    },
    /// Replace the whole output list.
    SetOutputs {
        /// The new output list, in order.
        outputs: Vec<Output>,
    },
}

/// `edits` applied in order to a copy of `graph`, and the inverse edits:
/// applying them to the result gives `graph` back exactly. The result is
/// not checked as a graph (a render does that); an edit that cannot apply
/// is refused by `edits[i]…`.
pub fn apply_edits(graph: &Graph, edits: &[Edit]) -> Result<(Graph, Vec<Edit>), PixlError> {
    let mut next = graph.clone();
    let undo = edit_graph(&mut next, edits)?;
    Ok((next, undo))
}

/// [`apply_edits`] on the caller's own graph, which a large one is copied
/// less for: only what an edit changes. A graph behind an `Arc` a render was
/// given is the caller's alone again once that render is done
/// (`Arc::make_mut`). A refused list leaves `graph` as it was.
pub fn edit_graph(graph: &mut Graph, edits: &[Edit]) -> Result<Vec<Edit>, PixlError> {
    let mut undo: Vec<Vec<Edit>> = Vec::with_capacity(edits.len());
    // Where each node stood before the first edit, for a list that would walk
    // the graph many times over.
    let places: HashMap<Uid, usize> = match edits.len() > MANY {
        true => graph
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.uid, i))
            .collect(),
        false => HashMap::new(),
    };
    for (i, e) in edits.iter().enumerate() {
        match apply(graph, &places, e, &format!("edits[{i}]")) {
            Ok(back) => undo.push(back),
            Err(refusal) => {
                for e in undo.iter().rev().flatten() {
                    apply(graph, &places, e, "edits")?;
                }
                return Err(refusal);
            }
        }
    }
    Ok(undo.into_iter().rev().flatten().collect())
}

/// The edits from which looking every node up once costs less than a walk for
/// each.
const MANY: usize = 16;

/// Where node `uid` is: where it stood, if it is still there, else found.
fn at(g: &Graph, places: &HashMap<Uid, usize>, uid: Uid, field: &str) -> Result<usize, PixlError> {
    let stood = places.get(&uid).copied();
    let here = stood.filter(|&i| g.nodes.get(i).is_some_and(|n| n.uid == uid));
    here.or_else(|| g.nodes.iter().position(|n| n.uid == uid))
        .ok_or_else(|| {
            PixlError::invalid(&format!("{field}.uid"), format!("no node has uid {uid}"))
        })
}

/// A `SetParam` the typed core did not claim, through the JSON round-trip:
/// replace the leaf at `path` verbatim, deserialise, and return the leaf's
/// old value (the edit's inverse). Refusals name `{field}.path` /
/// `{field}.value`, as always.
fn set_param_json(
    kind: &mut Kind,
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
    *kind = serde_json::from_value::<Kind>(doc)
        .map_err(|e| PixlError::invalid(&format!("{field}.value"), e))?;
    Ok(old)
}

/// One edit, in place; returns its inverse.
fn apply(
    g: &mut Graph,
    places: &HashMap<Uid, usize>,
    e: &Edit,
    field: &str,
) -> Result<Vec<Edit>, PixlError> {
    let replace = |g: &Graph, i: usize| Edit::ReplaceNode {
        uid: g.nodes[i].uid,
        node: g.nodes[i].clone(),
    };
    Ok(match e {
        Edit::SetParam { uid, path, value } => {
            let i = at(g, places, *uid, field)?;
            // The typed core `curve::resolve` shares: a claimed shape
            // patches in place and hands back the leaf's old value for the
            // inverse. `patch_typed_leaf` mutates nothing on `NotTyped` or
            // refusal, so those fall through to the JSON round-trip below,
            // which keeps the original refusals (including a leaf the
            // typed conversion would not take) byte for byte. A path no
            // shape claims is not borrowed to change: that copies a shared
            // kind, and the round-trip replaces it whole.
            let kind = &mut g.nodes[i].kind;
            let patched =
                typed(kind, path).then(|| patch_typed_leaf(kind, path, LeafAssign::Json(value)));
            let old = match patched {
                Some(Ok(TypedPatch::Applied(Some(old)))) => old,
                Some(Ok(TypedPatch::Applied(None))) => {
                    return Err(PixlError::invariant(
                        field,
                        "a JSON assignment captured no old value",
                    ));
                }
                None | Some(Ok(TypedPatch::NotTyped) | Err(_)) => {
                    set_param_json(kind, path, value, field)?
                }
            };
            vec![Edit::SetParam {
                uid: *uid,
                path: path.clone(),
                value: old,
            }]
        }
        Edit::SetCurve { uid, path, curve } => {
            let i = at(g, places, *uid, field)?;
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
            let i = at(g, places, *uid, field)?;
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
            let i = at(g, places, *uid, field)?;
            vec![Edit::AddNode {
                node: g.nodes.remove(i),
                index: i,
            }]
        }
        Edit::Connect { uid, port, from } => {
            let i = at(g, places, *uid, field)?;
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
            let i = at(g, places, *uid, field)?;
            let old = std::mem::replace(&mut g.nodes[i].name, name.clone());
            vec![Edit::Rename {
                uid: *uid,
                name: old,
            }]
        }
        Edit::MoveNode { uid, index } => {
            let i = at(g, places, *uid, field)?;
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
            let i = at(g, places, *uid, field)?;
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A long list of edits, which move, take and put nodes back between the
    /// parameters they set, is its edits one by one, and its inverse undoes it.
    #[test]
    fn many_edits_are_each_edit_in_turn() {
        let scalar = |uid: u128| Node {
            uid: Uid(uid),
            name: String::new(),
            kind: serde_json::from_value(json!({"Transform3": {"translate": [0.0, 0.0, 0.0],
                "rotate": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0],
                "anchor": [0.0, 0.0, 0.0]}}))
            .expect("a kind"),
            curves: Vec::new(),
            inputs: Vec::new(),
        };
        let graph = Graph {
            nodes: (0..40).map(scalar).collect(),
            outputs: Vec::new(),
        };
        let edits: Vec<Edit> = (0..40u128)
            .flat_map(|k| {
                let uid = Uid((7 * k) % 40);
                let set = Edit::SetParam {
                    uid,
                    path: "/translate".into(),
                    value: json!([k as f64, 1.0, 2.0]),
                };
                let moved = match k % 4 {
                    0 => vec![Edit::MoveNode { uid, index: 3 }],
                    1 => vec![
                        Edit::TakeNode { uid },
                        Edit::AddNode {
                            node: scalar(uid.0),
                            index: 0,
                        },
                    ],
                    2 => vec![Edit::AddNode {
                        node: scalar(100 + k),
                        index: 5,
                    }],
                    _ => Vec::new(),
                };
                moved.into_iter().chain([set])
            })
            .collect();
        assert!(edits.len() > MANY);
        let one_by_one = edits.iter().fold(graph.clone(), |g, e| {
            apply_edits(&g, std::slice::from_ref(e))
                .expect("one edit")
                .0
        });
        let (all, undo) = apply_edits(&graph, &edits).expect("every edit");
        assert!(all == one_by_one);
        assert!(apply_edits(&all, &undo).expect("undone").0 == graph);

        let mut own = graph.clone();
        let refused = Edit::TakeNode { uid: Uid(999) };
        let list: Vec<Edit> = edits.iter().cloned().chain([refused]).collect();
        assert!(edit_graph(&mut own, &list).is_err());
        assert!(own == graph, "a refused list changes nothing");
    }
}
