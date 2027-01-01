//! `PlaneCombine`: one coverage plane combined into another — the mask
//! algebra's one table.

use serde::{Deserialize, Serialize};

use super::{coverage, coverage_in};
use crate::color::mask::MaskMode;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, Op, PlanCx, PlaneValue, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::par;

const BASE: usize = 0;
const LAYER: usize = 1;

/// `layer` combined into `base` by `mode` (`MaskMode::combine`, per sample):
///
/// ```text
/// Add        m ← m + c − m·c        Subtract   m ← m·(1 − c)        Intersect  m ← m·c
/// ```
///
/// With no `base` the mask so far is empty (all 0), so `Add` makes `layer`
/// itself. The extent is the union of the two; each is 0 outside its own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneCombine {
    /// How `layer` joins `base`.
    pub mode: MaskMode,
}

impl Op for PlaneCombine {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("base", ValueType::Plane, Arity::Optional),
            PortSpec::new("layer", ValueType::Plane, Arity::Required),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // `m + c − m·c` is 0 where both are, `m·(1 − c)` where `m` is, `m·c`
    // where either is.
    fn ink(&self) -> Option<Ink> {
        Some(match self.mode {
            MaskMode::Add => Ink::Any(&[BASE, LAYER]),
            MaskMode::Subtract => Ink::All(&[BASE]),
            MaskMode::Intersect => Ink::All(&[BASE, LAYER]),
        })
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(out) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle"));
        };
        let layer = PlaneValue::cut(coverage_in(inputs.plane(LAYER), "layer")?, out);
        let mut data = match inputs.plane(BASE) {
            Some(b) => PlaneValue::cut(coverage_in(Some(b), "base")?, out)
                .data
                .clone(),
            None => vec![0.0; out.pixels()],
        };
        let (mode, layer) = (self.mode, &layer.data);
        let cancel = cx.cancel;
        let field = cx.field.as_str();
        cancel.check(field)?;
        par::for_each_run_min(
            &mut data,
            1,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first, run| {
                if cancel.requested() {
                    return;
                }
                for (i, m) in run.iter_mut().enumerate() {
                    *m = mode.combine(*m, layer[first + i]);
                }
            },
        );
        cancel.check(field)?;
        Ok(coverage(out, data, out))
    }
}
