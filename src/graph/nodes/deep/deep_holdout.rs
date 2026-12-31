//! `DeepHoldout`: one deep picture with what another hides cut out of it, so
//! the two can be made and graded apart and added.

use serde::{Deserialize, Serialize};

use super::{DeepFragment, build, deeps, from_shares, same_pattern};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Ports `deep`, `holdout`, of one sample pattern (refused by `inputs`). What
/// a fragment adds to the flat picture is multiplied by what the holdout lets
/// through in front of it (at the same depth the holdout hides). The holdout's
/// colour is not used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeepHoldout {}

const DEEP: usize = 0;
const HOLDOUT: usize = 1;

impl Op for DeepHoldout {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("deep", ValueType::Deep, Arity::Required),
            PortSpec::new("holdout", ValueType::Deep, Arity::Required),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Deep
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(DEEP))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (deep, holdout) = (
            deeps(inputs, DEEP, "inputs")?,
            deeps(inputs, HOLDOUT, "inputs")?,
        );
        let (Some(deep), Some(holdout), Some(rect)) = (deep.first(), holdout.first(), cx.rect)
        else {
            return Err(PixlError::invariant(&cx.field, "no deep input"));
        };
        same_pattern(&[*deep, *holdout], "inputs")?;
        let per_pixel = deep.per_pixel();
        build(
            rect,
            deep.pattern,
            deep.blends.clone(),
            &cx.threads,
            cx.cancel,
            &cx.field,
            |pixel, s, out: &mut Vec<DeepFragment>| {
                let mut hiding = holdout.seen(per_pixel, pixel, s).iter().peekable();
                // What the holdout lets through, and what the fragments
                // before this one do.
                let (mut open, mut clear) = (1.0f32, 1.0f32);
                let shares = deep.seen(per_pixel, pixel, s).iter().map(|f| {
                    while let Some(h) = hiding.next_if(|h| h.depth <= f.depth) {
                        open *= 1.0 - h.alpha;
                    }
                    let share = clear * f.alpha * open;
                    clear *= 1.0 - f.alpha;
                    (*f, share)
                });
                from_shares(shares, out);
            },
        )
    }
}
