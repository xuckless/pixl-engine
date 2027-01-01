//! `PathLiveShape`: a parametric shape as `Geometry`.

use serde::{Deserialize, Serialize};

use crate::document::{LiveShape, live_shape_path};
use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// The most sides a polygon or star takes: each is one or two knots, so an
/// unbounded count is an unbounded allocation. Far past what reads as other
/// than a circle.
const MAX_SIDES: u32 = 10_000;

/// A rectangle (with corner radii), ellipse, polygon or star, triangle…
/// (`LiveShape`) in canvas pixels, as the path `live_shape_path` makes of it.
/// Every number is animatable through the node's curves. Refused by
/// `shape.…` when a number is not finite, a rectangle's far edge overflows,
/// or `sides` is outside `3..=`[`MAX_SIDES`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathLiveShape {
    /// The shape and its numbers, in canvas pixels.
    pub shape: LiveShape,
}

impl Op for PathLiveShape {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Geometry
    }
    fn validate(&self) -> Result<(), PixlError> {
        let finite = |field: &str, values: &[f32]| {
            if values.iter().all(|v| v.is_finite()) {
                Ok(())
            } else {
                Err(PixlError::invalid(
                    field,
                    format!("must be finite, got {values:?}"),
                ))
            }
        };
        let (name, rect) = match &self.shape {
            LiveShape::Rect { rect, radii } => {
                finite("shape.Rect.radii", radii)?;
                ("Rect", rect)
            }
            LiveShape::Ellipse { rect } => ("Ellipse", rect),
            LiveShape::Polygon {
                rect,
                sides,
                star_ratio,
            } => {
                if !(3..=MAX_SIDES).contains(sides) {
                    return Err(PixlError::invalid(
                        "shape.Polygon.sides",
                        format!("must be within 3..={MAX_SIDES}, got {sides}"),
                    ));
                }
                finite("shape.Polygon.star_ratio", &[*star_ratio])?;
                ("Polygon", rect)
            }
            LiveShape::Triangle { rect } => ("Triangle", rect),
        };
        let [x, y, w, h] = *rect;
        finite(&format!("shape.{name}.rect"), &[x, y, w, h, x + w, y + h])
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        Ok(Value::Geometry(std::sync::Arc::new(live_shape_path(
            &self.shape,
        ))))
    }
}
