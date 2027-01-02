//! `PathPoint`: a Transform that moves a thing along a path — translation
//! to the point at `progress` of the first subpath's arc length, and, when
//! `orient`, a rotation about Z to the path's heading there (degrees from
//! +x, y down). Animate `progress` for a motion path; pass the result as a
//! `Place`'s transform or another node's `parent`.
//!
//! `PathAlong`: the same path as a motion curve for any number. One of the
//! place's `x`, `y` or heading a stated distance along it, as a Scalar a
//! [`crate::graph::Curve::Driven`] reads.
use serde::{Deserialize, Serialize};

use crate::document::{arc_len, point_at};
use crate::error::PixlError;
use crate::graph::nodes::transform3::{Transform3, mul};
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// The first subpath of the path on port 0, which a thing rides, as its
/// points, whether it is a loop, and its length in pixels.
fn ridden<'a>(inputs: &'a Inputs, field: &str) -> Result<(&'a [[f64; 2]], bool, f64), PixlError> {
    let Some(Value::Geometry(g)) = inputs.one(0) else {
        return Err(PixlError::invariant(field, "no path"));
    };
    let Some(sub) = g.outline().first().filter(|f| f.pts.len() >= 2) else {
        return Err(PixlError::invalid(
            "path",
            "needs a subpath of at least two points",
        ));
    };
    Ok((&sub.pts, sub.closed, arc_len(&sub.pts, sub.closed)))
}

/// The path's direction `s` pixels along it, in degrees from +x with y down,
/// -180..=180: that of the chord across `total / 10000` either side.
fn heading(pts: &[[f64; 2]], closed: bool, total: f64, s: f64) -> f64 {
    let eps = (total * 1e-4).max(1e-9);
    let (a, b) = (
        point_at(pts, (s - eps).max(0.0), closed),
        point_at(pts, (s + eps).min(total), closed),
    );
    (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees()
}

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
        let (pts, closed, total) = ridden(inputs, &cx.field)?;
        let s = self.progress * total;
        let p = point_at(pts, s, closed);
        let heading = if self.orient {
            heading(pts, closed, total, s)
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

/// What [`PathAlong`] reads of the place it has reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PathRead {
    /// Its x, in canvas pixels.
    X,
    /// Its y, in canvas pixels.
    Y,
    /// The path's direction there, in degrees from +x with y down,
    /// -180..=180 (it steps by 360 where the direction passes -x).
    Angle,
}

/// A number from a place on a path: how far along is stated in pixels, so
/// a curve on `distance` moves along it at a stated speed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathAlong {
    /// Pixels of arc along the first subpath, as the outline is flattened,
    /// finite; before its start and past its end it is held there.
    pub distance: f64,
    /// Which number of that place.
    pub read: PathRead,
}

impl Op for PathAlong {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("path", ValueType::Geometry, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Scalar
    }
    fn validate(&self) -> Result<(), PixlError> {
        if !self.distance.is_finite() {
            return Err(PixlError::invalid("distance", "must be finite"));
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
        let (pts, closed, total) = ridden(inputs, &cx.field)?;
        let s = self.distance.clamp(0.0, total);
        Ok(Value::Scalar(match self.read {
            PathRead::X => point_at(pts, s, closed)[0],
            PathRead::Y => point_at(pts, s, closed)[1],
            PathRead::Angle => heading(pts, closed, total, s),
        }))
    }
}
