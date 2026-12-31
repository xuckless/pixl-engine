//! `PathPoint`: a Transform that moves a thing along a path — translation
//! to the point at `progress` of the first subpath's arc length, and, when
//! `orient`, a rotation about Z to the path's heading there (degrees from
//! +x, y down). Animate `progress` for a motion path; pass the result as a
//! `Place`'s transform or another node's `parent`.
use serde::{Deserialize, Serialize};

use crate::document::{arc_len, flatten, point_at};
use crate::error::PixlError;
use crate::graph::nodes::transform3::{Transform3, mul};
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A Transform at a point along a path, turned to its heading if asked: animate `progress` to move along it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathPoint {
    /// 0..=1 along the first subpath.
    pub progress: f64,
    /// Rotate to the heading.
    pub orient: bool,
}

impl Op for PathPoint {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("path", ValueType::Geometry, Arity::Required),
            PortSpec::new("parent", ValueType::Transform, Arity::Optional),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Transform
    }
    fn validate(&self) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.progress) {
            return Err(PixlError::invalid("progress", "must be in 0..=1"));
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(super::no_extent(cx))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(Value::Geometry(g)) = inputs.one(0) else {
            return Err(PixlError::invariant(&cx.field, "no path"));
        };
        let flat = flatten(g);
        let Some(sub) = flat.first().filter(|f| f.pts.len() >= 2) else {
            return Err(PixlError::invalid(
                "path",
                "needs a subpath of at least two points",
            ));
        };
        let total = arc_len(&sub.pts, sub.closed);
        let s = self.progress * total;
        let p = point_at(&sub.pts, s, sub.closed);
        let heading = if self.orient {
            let eps = (total * 1e-4).max(1e-9);
            let (a, b) = (
                point_at(&sub.pts, (s - eps).max(0.0), sub.closed),
                point_at(&sub.pts, (s + eps).min(total), sub.closed),
            );
            (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees()
        } else {
            0.0
        };
        let local = Transform3 {
            translate: [p[0], p[1], 0.0],
            rotate: [0.0, 0.0, heading],
            scale: [1.0; 3],
            anchor: [0.0; 3],
        }
        .local();
        Ok(Value::Transform(match inputs.transform(1) {
            Some(parent) => mul(&parent, &local),
            None => local,
        }))
    }
}
