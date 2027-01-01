//! `VectorNetworkPaths`: a vector network (points joined by straight or
//! cubic segments, as a design tool edits it) as `Geometry`.

use serde::{Deserialize, Serialize};

use crate::design::{VectorNetwork, network_junction_path, network_stroke_path, validate_network};
use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Which paths of the network the node makes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum NetworkPart {
    /// Every segment as its own open subpath: the line work, to be stroked.
    Segments,
    /// A disc of `radius` canvas pixels at every point where three or more
    /// segments meet: the joins, to be filled (a stroke's half width makes
    /// them round). A network with no such point makes a path with no
    /// subpaths.
    Junctions {
        /// Disc radius in canvas pixels, finite and above 0.
        radius: f32,
    },
}

/// A vector network's paths. Refused by `network.…` as the network model
/// refuses a malformed network (finite points and handles, segments between
/// distinct points the network has) and by `part.Junctions.radius` unless
/// the radius is finite and above 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VectorNetworkPaths {
    /// The points and segments.
    pub network: VectorNetwork,
    /// Segments or junction discs.
    pub part: NetworkPart,
}

impl Op for VectorNetworkPaths {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Geometry
    }
    fn validate(&self) -> Result<(), PixlError> {
        validate_network(&self.network).map_err(|e| match e {
            PixlError::InvalidRequest { field, detail } => {
                PixlError::invalid(&format!("network.{field}"), detail)
            }
            other => other,
        })?;
        match self.part {
            NetworkPart::Segments => Ok(()),
            NetworkPart::Junctions { radius } if radius.is_finite() && radius > 0.0 => Ok(()),
            NetworkPart::Junctions { .. } => Err(PixlError::invalid(
                "part.Junctions.radius",
                "must be finite and above 0",
            )),
        }
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let path = match self.part {
            NetworkPart::Segments => network_stroke_path(&self.network),
            NetworkPart::Junctions { radius } => network_junction_path(&self.network, radius),
        };
        Ok(Value::Geometry(std::sync::Arc::new(path)))
    }
}
