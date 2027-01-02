//! Lowerings: the old request types (comps, timelines, …) as [`Graph`]s.
//! Each is a pure function of its input; the caller's `namespace` makes the
//! node ids, so a re-lowering mints the same ids ([`Uid::derive`]).
//!
//! Shared here: [`LowerBuilder`] (nodes by import path) and the one
//! keyframe conversion every lowering uses ([`curve_from_track`],
//! [`curve_from_bezier`], [`param_curve`]).

pub mod comp;
mod comp_camera;
pub mod convert;
pub mod document;
pub mod eps;
pub mod gltf;
pub mod layered_files;
pub mod lottie;
pub mod masks;
pub mod master;
pub mod pdf;
mod psd_look;
pub(crate) mod runs;
pub mod styles;
pub mod timeline;

use crate::anim::{self, BezierCurve};
use crate::error::PixlError;
use crate::graph::curve::{Curve, Interp, Key, ParamCurve};
use crate::graph::{Graph, Input, Node, NodeKind, Output, Uid};
use crate::video::{Easing, Keyframe, Lerp, Param, Track};

/// Collects the nodes of a lowering. A node's id is
/// `Uid::derive(namespace, path)`, the import path naming what it came from
/// (`layers/Title/opacity`), so the same input lowers to the same ids.
pub struct LowerBuilder {
    namespace: Uid,
    nodes: Vec<Node>,
}

impl LowerBuilder {
    /// A builder with no nodes whose ids derive from `namespace`.
    pub fn new(namespace: Uid) -> LowerBuilder {
        LowerBuilder {
            namespace,
            nodes: Vec::new(),
        }
    }

    /// The namespace node ids are derived in (a child lowering derives its own from it).
    pub fn namespace(&self) -> Uid {
        self.namespace
    }

    /// The id the node at `path` has (or will have).
    pub fn uid(&self, path: &str) -> Uid {
        Uid::derive(self.namespace, path)
    }

    /// Add a node at `path`: `inputs` are `(port, from)` edges in order,
    /// `curves` its animated leaves. Returns its id.
    pub fn add(
        &mut self,
        path: &str,
        kind: NodeKind,
        inputs: &[(&str, Uid)],
        curves: Vec<ParamCurve>,
    ) -> Uid {
        let uid = self.uid(path);
        self.nodes.push(Node {
            uid,
            name: path.to_string(),
            kind: kind.into(),
            curves,
            inputs: inputs
                .iter()
                .map(|(port, from)| Input {
                    port: (*port).to_string(),
                    from: *from,
                })
                .collect(),
        });
        uid
    }

    /// The nodes so far, for a lowering that appends its own (`masks`).
    pub fn nodes_mut(&mut self) -> &mut Vec<Node> {
        &mut self.nodes
    }

    /// The finished graph with its named outputs.
    pub fn finish(self, outputs: &[(&str, Uid)]) -> Graph {
        Graph {
            nodes: self.nodes,
            outputs: outputs
                .iter()
                .map(|(name, from)| Output {
                    name: (*name).to_string(),
                    from: *from,
                })
                .collect(),
        }
    }
}

/// A `ParamCurve` on `path` (a JSON pointer into the payload).
pub fn leaf(path: &str, curve: Curve) -> ParamCurve {
    ParamCurve {
        path: path.to_string(),
        curve,
    }
}

/// The keys of a graph-editor curve: each segment a cubic by its handles.
pub fn curve_from_bezier(curve: &BezierCurve) -> Curve {
    Curve::Keys(
        curve
            .keys
            .iter()
            .enumerate()
            .map(|(i, k)| Key {
                at: k.at,
                value: k.value,
                interp: match curve.keys.get(i + 1) {
                    Some(next) => Interp::Bezier {
                        out: [k.out_handle.0, k.out_handle.1],
                        in_: [next.in_handle.0, next.in_handle.1],
                    },
                    None => Interp::Step,
                },
            })
            .collect(),
    )
}

/// One component of a keyframe track as a curve: a `Linear` segment stays
/// linear, an eased one becomes the cubic with the easing's end slopes
/// (`anim::from_track`; exact for smoothstep, an approximation for the
/// cubic eases). Refused by `field` when the track is empty or unordered.
pub fn curve_from_track<T: Lerp>(
    track: &Track<T>,
    component: impl Fn(&T) -> f64,
    field: &str,
) -> Result<Curve, PixlError> {
    let t64 = Track {
        keys: track
            .keys
            .iter()
            .map(|k| Keyframe {
                at: k.at,
                value: component(&k.value),
                easing: k.easing,
            })
            .collect(),
    };
    let bezier = anim::from_track(&t64).map_err(|e| match e {
        PixlError::InvalidRequest { detail, .. } => PixlError::invalid(field, detail),
        other => other,
    })?;
    let Curve::Keys(mut keys) = curve_from_bezier(&bezier) else {
        return Err(PixlError::invariant(field, "a track made no keys"));
    };
    for (k, src) in keys.iter_mut().zip(&track.keys) {
        if src.easing == Easing::Linear && k.interp != Interp::Step {
            k.interp = Interp::Linear;
        }
    }
    Ok(Curve::Keys(keys))
}

/// A parameter's component as a curve: a constant, or its track's.
pub fn param_curve<T: Lerp>(
    param: &Param<T>,
    component: impl Fn(&T) -> f64,
    field: &str,
) -> Result<Curve, PixlError> {
    match param {
        Param::Constant(v) => Ok(Curve::Constant(component(v))),
        Param::Animated(track) => curve_from_track(track, component, field),
    }
}
