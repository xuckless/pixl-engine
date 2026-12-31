//! `SceneLight`: one light at an optional Transform (absent: at the world
//! origin, shining down −Z) → a Scene of one node.

use serde::{Deserialize, Serialize};

use super::{one_node, placement};
use crate::error::PixlError;
use crate::graph::value::{LightKind, LightRange, SceneContent, SceneLight as Light};
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// One light in a 3D scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneLight {
    /// Its colour and kind, in the units `LightKind` states.
    pub light: Light,
}

fn non_negative(v: f32, field: &str) -> Result<(), PixlError> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(PixlError::invalid(field, "must be finite and at least 0"))
    }
}

fn range(r: LightRange, field: &str) -> Result<(), PixlError> {
    match r {
        LightRange::Unbounded => Ok(()),
        LightRange::Window { distance } => {
            if distance.is_finite() && distance > 0.0 {
                Ok(())
            } else {
                Err(PixlError::invalid(
                    &format!("{field}.distance"),
                    "must be finite and above 0",
                ))
            }
        }
    }
}

impl Light {
    /// Refuse the numbers, by field under `field`.
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        for (i, c) in self.colour.iter().enumerate() {
            non_negative(*c, &format!("{field}.colour[{i}]"))?;
        }
        let k = format!("{field}.kind");
        match self.kind {
            LightKind::Directional { illuminance_lux } => {
                non_negative(illuminance_lux, &format!("{k}.illuminance_lux"))
            }
            LightKind::Point {
                intensity_candela,
                range: r,
            } => {
                non_negative(intensity_candela, &format!("{k}.intensity_candela"))?;
                range(r, &format!("{k}.range"))
            }
            LightKind::Spot {
                intensity_candela,
                range: r,
                inner_cone_degrees,
                outer_cone_degrees,
            } => {
                non_negative(intensity_candela, &format!("{k}.intensity_candela"))?;
                range(r, &format!("{k}.range"))?;
                if !(inner_cone_degrees >= 0.0
                    && inner_cone_degrees < outer_cone_degrees
                    && outer_cone_degrees <= 90.0)
                {
                    return Err(PixlError::invalid(
                        &format!("{k}.outer_cone_degrees"),
                        "0 ≤ inner_cone_degrees < outer_cone_degrees ≤ 90",
                    ));
                }
                Ok(())
            }
            LightKind::Ambient { luminance_nits } => {
                non_negative(luminance_nits, &format!("{k}.luminance_nits"))
            }
        }
    }
}

const TRANSFORM: usize = 0;

impl Op for SceneLight {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new(
            "transform",
            ValueType::Transform,
            Arity::Optional,
        )]
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.light.validate("light")
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, _cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        Ok(one_node(
            placement(inputs, TRANSFORM),
            SceneContent::Light(self.light),
            Vec::new(),
        ))
    }
}
