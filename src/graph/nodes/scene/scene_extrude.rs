//! `SceneExtrude`: a Geometry (a filled path: text from `GlyphOutlines`, a
//! shape) as a solid with a material → a Scene of one mesh. The fill is
//! exact (fill rule, holes, the components' `PathOp`s; `extrude`); the solid
//! is in the frame `(x, −y, z)` of the path's pixels, front at `z = 0`
//! facing +Z, back at `z = −depth`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::extrude::{Bevel, Sides, extrude};
use super::{MaterialSpec, one_node, placement, texture_ports};
use crate::error::PixlError;
use crate::graph::value::SceneContent;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Ports: `geometry`, `transform` (optional: absent, at the origin), and the
/// material's textures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneExtrude {
    /// How deep the solid is, in the path's units (pixels), above 0.
    pub depth: f64,
    /// The edge between the caps and the sides.
    pub bevel: Bevel,
    /// Whether the sides shade flat or rounded.
    pub sides: Sides,
    /// What the solid's surface is made of.
    pub material: MaterialSpec,
}

const GEOMETRY: usize = 0;
const TRANSFORM: usize = 1;
const TEXTURE: usize = 2;

impl Op for SceneExtrude {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("geometry", ValueType::Geometry, Arity::Required),
            PortSpec::new("transform", ValueType::Transform, Arity::Optional),
        ]
        .into_iter()
        .chain(texture_ports())
        .collect()
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(self.depth.is_finite() && self.depth > 0.0) {
            return Err(PixlError::invalid("depth", "must be finite and above 0"));
        }
        self.bevel.validate(self.depth)?;
        self.sides.validate()?;
        self.material.validate("material")
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(Value::Geometry(path)) = inputs.one(GEOMETRY) else {
            return Err(PixlError::invariant(&cx.field, "no geometry"));
        };
        let mesh = extrude(
            path,
            self.depth,
            &self.bevel,
            &self.sides,
            cx.cancel,
            &cx.field,
        )?;
        cx.detail = Some(format!("{} triangles", mesh.indices.len() / 3));
        let material = self
            .material
            .material(inputs, TEXTURE, &mesh.second_uvs, "material")?;
        Ok(one_node(
            placement(inputs, TRANSFORM),
            SceneContent::Mesh {
                geometry: Arc::new(mesh),
                material: 0,
            },
            vec![material],
        ))
    }
}
