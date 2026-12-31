//! `PlaneInvert`: `c = 1 − c`.

use serde::{Deserialize, Serialize};

use super::{PLANE, coverage, coverage_in, shaper_extent, shaper_ports};
use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::par;

/// The complement of a coverage plane over its extent. Inverting the whole
/// mask is not inverting each component (the mask's `invert` is this node
/// once, after the edge controls).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneInvert {}

impl Op for PlaneInvert {
    fn ports(&self) -> Vec<PortSpec> {
        shaper_ports()
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        shaper_extent(cx)
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(out) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle"));
        };
        let p = coverage_in(inputs.plane(PLANE), "plane")?;
        let mut data = crate::graph::PlaneValue::cut(p, out).data.clone();
        par::for_each_run_min(
            &mut data,
            1,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |_, run| {
                for v in run.iter_mut() {
                    *v = 1.0 - *v;
                }
            },
        );
        Ok(coverage(out, data, out))
    }
}
