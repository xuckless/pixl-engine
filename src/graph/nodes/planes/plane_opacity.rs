//! `PlaneOpacity`: a component's strength.

use serde::{Deserialize, Serialize};

use super::{PLANE, coverage, coverage_in, shaper_extent, shaper_ports};
use crate::error::PixlError;
use crate::graph::{EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::par;

/// `c ← c · opacity`. `1` is a wire; `0` is allowed (a slider at zero is an
/// ordinary state).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneOpacity {
    /// `0.0..=1.0`.
    pub opacity: f32,
}

impl Op for PlaneOpacity {
    fn ports(&self) -> Vec<PortSpec> {
        shaper_ports()
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(PixlError::invalid("opacity", "must be in 0..=1"));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        shaper_extent(cx)
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // `0 · opacity` is 0.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }
    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.opacity == 1.0).then_some(PLANE)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(out) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle"));
        };
        let p = coverage_in(inputs.plane(PLANE), "plane")?;
        let mut data = crate::graph::PlaneValue::cut(p, out).data.clone();
        let o = self.opacity;
        par::for_each_run_min(
            &mut data,
            1,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |_, run| {
                for v in run.iter_mut() {
                    *v *= o;
                }
            },
        );
        Ok(coverage(out, data, out))
    }
}
