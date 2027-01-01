//! `PathGroup`: several paths as one, moved by a transform.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::document::{FillRule, PathOp, VectorPath};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// How the gathered subpaths meet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum PathMeeting {
    /// Each by its own operation, under the first path's fill rule.
    AsStated,
    /// All as one shape under `rule`: a subpath inside another may cut a hole.
    Joined {
        /// The fill rule over every subpath.
        rule: FillRule,
    },
}

/// The `paths` in edge order as one path, its points moved by `transform`
/// (nothing moves without one). Curves stay exact: no picture is resampled.
/// The transform's x and y at z = 0 are used; one with a perspective row is
/// refused by `inputs`, and so is an inverted path among several.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathGroup {
    /// How the subpaths combine.
    pub meeting: PathMeeting,
}

impl Op for PathGroup {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("paths", ValueType::Geometry, Arity::Variadic),
            PortSpec::new("transform", ValueType::Transform, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Geometry
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let mut out = VectorPath {
            subpaths: Vec::new(),
            fill_rule: FillRule::NonZero,
            inverted: false,
        };
        let paths = inputs.many(0).filter_map(|v| match v {
            Value::Geometry(g) => Some(g),
            _ => None,
        });
        for (i, path) in paths.enumerate() {
            if i == 0 {
                out.fill_rule = path.fill_rule;
                out.inverted = path.inverted;
            } else if out.inverted || path.inverted {
                return Err(PixlError::invalid(
                    "inputs",
                    "an inverted path cannot be gathered with others",
                ));
            }
            out.subpaths.extend(path.subpaths.iter().cloned());
        }
        cx.cancel.check(&cx.field)?;
        if let PathMeeting::Joined { rule } = self.meeting {
            out.fill_rule = rule;
            for (i, s) in out.subpaths.iter_mut().enumerate() {
                s.op = if i == 0 {
                    PathOp::Combine
                } else {
                    PathOp::Join
                };
            }
        }
        if let Some(Value::Transform(m)) = inputs.one(1) {
            if [m[3], m[7], m[15]] != [0.0, 0.0, 1.0] {
                return Err(PixlError::invalid(
                    "inputs",
                    "a path is moved by an affine transform: this one has a perspective",
                ));
            }
            let at = |p: [f32; 2]| {
                let [x, y] = p.map(f64::from);
                [
                    (m[0] * x + m[4] * y + m[12]) as f32,
                    (m[1] * x + m[5] * y + m[13]) as f32,
                ]
            };
            for k in out.subpaths.iter_mut().flat_map(|s| &mut s.knots) {
                k.anchor = at(k.anchor);
                k.in_ctrl = at(k.in_ctrl);
                k.out_ctrl = at(k.out_ctrl);
            }
        }
        Ok(Value::Geometry(Arc::new(out)))
    }
}
