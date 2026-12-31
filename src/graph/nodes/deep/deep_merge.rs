//! `DeepMerge`: any number of deep pictures interleaved by depth.

use serde::{Deserialize, Serialize};

use super::{DeepFragment, build, deeps};
use crate::color::grade::Blend;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Port `deep` (variadic), all of one sample pattern (refused by `inputs`).
/// At one depth the earlier input lies in front. What lies behind a solid
/// `Normal` fragment is dropped: nothing can see it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeepMerge {}

impl Op for DeepMerge {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("deep", ValueType::Deep, Arity::Variadic)]
    }

    fn output(&self) -> ValueType {
        ValueType::Deep
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        match cx.inputs_union() {
            Some(r) => Ok(Some(r)),
            None => Err(PixlError::invalid("inputs", "nothing to merge")),
        }
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn identity(&self, cx: &PlanCx) -> Option<usize> {
        (cx.inputs.len() == 1).then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let all = deeps(inputs, 0, "inputs")?;
        let (Some(first), Some(rect)) = (all.first(), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no deep input"));
        };
        let per_pixel = first.per_pixel();
        let mut blends = vec![Blend::NORMAL];
        // Each input's blends by their places in the merged table.
        let mut places: Vec<Vec<u16>> = Vec::with_capacity(all.len());
        for d in &all {
            let mut own = Vec::with_capacity(d.blends.len());
            for b in &d.blends {
                let at = blends.iter().position(|x| x == b).unwrap_or_else(|| {
                    blends.push(b.clone());
                    blends.len() - 1
                });
                own.push(u16::try_from(at).map_err(|_| {
                    PixlError::invalid("inputs", "more than 65536 different blends")
                })?);
            }
            places.push(own);
        }
        build(
            rect,
            first.pattern,
            blends,
            &cx.threads,
            cx.cancel,
            &cx.field,
            |pixel, s, out: &mut Vec<DeepFragment>| {
                let start = out.len();
                for (d, places) in all.iter().zip(&places) {
                    let seen = d.seen(per_pixel, pixel, s).iter();
                    out.extend(seen.map(|f| DeepFragment {
                        blend: places[usize::from(f.blend)],
                        ..*f
                    }));
                }
                // Stable: equal depths stay in input order.
                out[start..].sort_by(|a, b| a.depth.total_cmp(&b.depth));
                let hides = |f: &DeepFragment| f.alpha >= 1.0 && f.blend == 0;
                if let Some(solid) = out[start..].iter().position(hides) {
                    out.truncate(start + solid + 1);
                }
            },
        )
    }
}
