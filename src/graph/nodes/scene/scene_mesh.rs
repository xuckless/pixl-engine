//! `SceneMesh`: a mesh (a built-in primitive, or triangles from
//! `Resources::meshes`) with a material, in the shape its morph weights and
//! its skeleton give it, at an optional Transform → a Scene of one node.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::super::transform3::mul;
use super::primitives::Primitive;
use super::{MaterialSpec, deform, one_node, placement, texture_ports};
use crate::error::PixlError;
use crate::graph::value::SceneContent;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Where a mesh's triangles come from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum MeshSource {
    /// A built-in shape, its tessellation stated.
    Primitive(Primitive),
    /// `Resources::meshes[key]` (what a glTF import keys).
    Resource {
        /// The mesh's key in `Resources::meshes`; refused by
        /// `geometry.Resource.key` when absent.
        key: String,
    },
}

/// A mesh in a scene. Ports: `transform` (optional: absent, the mesh sits
/// at the world origin), `joints` (Transforms, joint → world, as `skin`
/// says), and the material's textures (Images, each connected exactly when the
/// material says `Port`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneMesh {
    /// The mesh's triangles.
    pub geometry: MeshSource,
    /// The weight of each of the mesh's morph targets, one a target (none for
    /// a mesh without). Any finite number; a curve on `/morph/0` moves one.
    pub morph: Vec<f64>,
    /// Whether joints pose the mesh.
    pub skin: Skin,
    /// What the mesh's surface is made of.
    pub material: MaterialSpec,
}

/// What a mesh's skeleton does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Skin {
    /// Nothing: the mesh stands as it was made.
    AsBound,
    /// Each vertex follows its joints: edge `k` on the `joints` port is joint
    /// `k` where it is now, `inverse_bind[k]` (column-major) the way from the
    /// mesh into its frame when it was bound. The joints then place the mesh,
    /// and the `transform` port must have no edge.
    Posed {
        /// One column-major 4×4 per joint, finite: mesh space to the joint's
        /// frame as bound.
        inverse_bind: Vec<[f64; 16]>,
    },
}

const TRANSFORM: usize = 0;
const JOINTS: usize = 1;
const TEXTURE: usize = 2;

impl Op for SceneMesh {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("transform", ValueType::Transform, Arity::Optional),
            PortSpec::new("joints", ValueType::Transform, Arity::Variadic),
        ]
        .into_iter()
        .chain(texture_ports())
        .collect()
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn validate(&self) -> Result<(), PixlError> {
        match &self.geometry {
            MeshSource::Primitive(p) => p.validate("geometry.Primitive")?,
            MeshSource::Resource { .. } => {}
        }
        if let Some(i) = self.morph.iter().position(|w| !w.is_finite()) {
            return Err(PixlError::invalid(&format!("morph[{i}]"), "must be finite"));
        }
        if let Skin::Posed { inverse_bind } = &self.skin
            && inverse_bind.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(PixlError::invalid(
                "skin.Posed.inverse_bind",
                "every number must be finite",
            ));
        }
        self.material.validate("material")
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        if let MeshSource::Resource { key } = &self.geometry
            && !cx.resources.meshes.contains_key(key)
        {
            return Err(PixlError::invalid(
                "geometry.Resource.key",
                format!("no mesh {key:?} in the request's resources"),
            ));
        }
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let geometry = match &self.geometry {
            MeshSource::Primitive(p) => Arc::new(p.mesh()),
            MeshSource::Resource { key } => {
                let m = cx.plan.resources.meshes.get(key).ok_or_else(|| {
                    PixlError::invalid(
                        "geometry.Resource.key",
                        format!("no mesh {key:?} in the request's resources"),
                    )
                })?;
                m.check("geometry.Resource.key")?;
                m.clone()
            }
        };
        let geometry = if self.morph.is_empty() && geometry.targets.is_empty() {
            geometry
        } else {
            Arc::new(deform::morph(&geometry, &self.morph)?)
        };
        let joints: Vec<[f64; 16]> = inputs
            .many(JOINTS)
            .filter_map(|v| match v {
                Value::Transform(m) => Some(*m),
                _ => None,
            })
            .collect();
        let geometry = match &self.skin {
            Skin::AsBound if joints.is_empty() => geometry,
            Skin::AsBound => {
                return Err(PixlError::invalid(
                    "skin",
                    "AsBound, but the joints port has edges; state Posed or remove them",
                ));
            }
            Skin::Posed { inverse_bind } => {
                if inverse_bind.len() != joints.len() {
                    return Err(PixlError::invalid(
                        "skin.Posed.inverse_bind",
                        format!("{} for {} joints", inverse_bind.len(), joints.len()),
                    ));
                }
                if inputs.one(TRANSFORM).is_some() {
                    return Err(PixlError::invalid(
                        "skin",
                        "a posed mesh is placed by its joints; remove the transform edge",
                    ));
                }
                let poses: Vec<[f64; 16]> = joints
                    .iter()
                    .zip(inverse_bind)
                    .map(|(joint, back)| mul(joint, back))
                    .collect();
                Arc::new(deform::pose(&geometry, &poses)?)
            }
        };
        let material = self
            .material
            .material(inputs, TEXTURE, &geometry.second_uvs, "material")?;
        Ok(one_node(
            placement(inputs, TRANSFORM),
            SceneContent::Mesh {
                geometry,
                material: 0,
            },
            vec![material],
        ))
    }
}
