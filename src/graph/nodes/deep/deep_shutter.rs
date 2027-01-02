//! `DeepShutter`: a deep picture averaged over a shutter, each moment's
//! fragments kept at their own depths.

use serde::{Deserialize, Serialize};

use super::super::time::shutter_integrate::ShutterIntegrate;
use super::{DeepFragment, build, deeps, from_shares};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, RenderSpan, Value, ValueType,
};
use crate::time::Time;

/// Port `deep`, read at the shutter's moments ([`ShutterIntegrate`]'s).
/// Flattened alone it is the mean of the moments flattened. What the moments
/// hold at one depth under one blend is one fragment, so a layer that does not
/// move is the layer it was.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeepShutter {
    /// The shutter: which moments are taken and averaged.
    pub shutter: ShutterIntegrate,
}

impl Op for DeepShutter {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("deep", ValueType::Deep, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Deep
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.shutter
            .validate()
            .map_err(|e| crate::graph::under(e, "shutter"))
    }

    fn times(&self, at: Time, port: usize, span: RenderSpan) -> Option<Vec<Time>> {
        self.shutter.times(at, port, span)
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn identity(&self, cx: &PlanCx) -> Option<usize> {
        self.shutter.identity(cx)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let moments = deeps(inputs, 0, "inputs")?;
        let (Some(first), Some(rect)) = (moments.first(), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no deep input"));
        };
        if moments.iter().any(|m| m.blends != first.blends) {
            return Err(PixlError::invalid(
                "inputs",
                "the blend changes inside the shutter; put DeepLayer after it",
            ));
        }
        let per_pixel = first.per_pixel();
        let count = moments.len() as f32;
        build(
            rect,
            first.pattern,
            first.blends.clone(),
            &cx.threads,
            cx.cancel,
            &cx.field,
            |pixel, s, out: &mut Vec<DeepFragment>| {
                let mut shares: Vec<(DeepFragment, f32)> = Vec::new();
                for m in &moments {
                    let mut clear = 1.0f32;
                    for f in m.seen(per_pixel, pixel, s) {
                        shares.push((*f, clear * f.alpha));
                        clear *= 1.0 - f.alpha;
                    }
                }
                shares.sort_by(|a, b| a.0.depth.total_cmp(&b.0.depth));
                // Kept apart, copies of one surface would each take a later
                // blend, opacity or mask.
                shares.dedup_by(|next, kept| {
                    let same = next.0.depth == kept.0.depth && next.0.blend == kept.0.blend;
                    if same && next.1 > 0.0 {
                        kept.1 += next.1;
                        let by = next.1 / kept.1;
                        for (c, v) in kept.0.rgb.iter_mut().zip(next.0.rgb) {
                            *c += (v - *c) * by;
                        }
                    }
                    same
                });
                // Divided once, after the sum: a solid surface stays 1.
                from_shares(shares.into_iter().map(|(f, share)| (f, share / count)), out);
            },
        )
    }
}
