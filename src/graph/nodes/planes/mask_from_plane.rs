//! `MaskFromPlane`: any plane (a model's segmentation, a key, a depth map)
//! read as coverage.

use serde::{Deserialize, Serialize};

use super::{PLANE, coverage};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, Op, PlanCx, PlaneValue, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::par;

/// The input plane's samples closed to `0..=1`, as a Coverage plane. It is
/// how a `segment` node's plane, a `Key` or a `Weight` plane becomes a mask:
/// a stated step, never an implicit one. `invert` makes it `1 − c` (the
/// polarity of a model's mask is the caller's to state).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskFromPlane {
    /// `true`: the coverage is `1 − clamp(sample)`.
    pub invert: bool,
}

impl Op for MaskFromPlane {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("plane", ValueType::Plane, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(PLANE))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // Inverted, a clear sample is full coverage.
    fn ink(&self) -> Option<Ink> {
        (!self.invert).then_some(Ink::All(&[PLANE]))
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(out), Some(p)) = (cx.rect, inputs.plane(PLANE)) else {
            return Err(PixlError::invariant(&cx.field, "no plane"));
        };
        let mut data = PlaneValue::cut(p, out).data.clone();
        let invert = self.invert;
        par::for_each_run_min(
            &mut data,
            1,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |_, run| {
                for v in run.iter_mut() {
                    let c = v.clamp(0.0, 1.0);
                    *v = if invert { 1.0 - c } else { c };
                }
            },
        );
        Ok(coverage(out, data, out))
    }
}
