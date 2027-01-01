//! `Mix`: `under` moved toward `over` by `w = opacity × mask`, colour and
//! alpha together, premultiplied (a pass-through group's opacity and mask):
//!
//! ```text
//! αout = αu + w · (αo − αu)
//! C    = ((1 − w) · αu · Cu + w · αo · Co) / αout
//! ```
//!
//! `w ≤ 0` is `under` and `w ≥ 1` is `over`, sample for sample; a grey `over`
//! on a colour `under` is three equal channels.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::composite::joined_colour;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Op, Pixels, PlanCx, PlaneRole, PlaneValue, PortSpec,
    Reach, Rect, Value, ValueType,
};
use crate::par;

/// Two pictures mixed by an opacity and an optional mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Mix {
    /// `0..=1`; 0 is a wire from `under`.
    pub opacity: f32,
}

const UNDER: usize = 0;
const OVER: usize = 1;
const MASK: usize = 2;

impl Op for Mix {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("under", ValueType::Image, Arity::Required),
            PortSpec::new("over", ValueType::Image, Arity::Required),
            PortSpec::new("mask", ValueType::Plane, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(PixlError::invalid("opacity", "must be in 0..=1"));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok([cx.input_extent(UNDER), cx.input_extent(OVER)]
            .into_iter()
            .flatten()
            .reduce(Rect::union))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // Between two clear pixels there is nothing to mix.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Any(&[UNDER, OVER]))
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn shows_hidden(&self) -> bool {
        true
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.opacity == 0.0).then_some(UNDER)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(under), Some(over), Some(out)) =
            (inputs.image(UNDER), inputs.image(OVER), cx.rect)
        else {
            return Err(PixlError::invariant(&cx.field, "no images to mix"));
        };
        // A grey `over` on a colour `under` is three equal channels.
        if over.channels != under.channels && (over.channels, under.channels) != (1, 3) {
            return Err(PixlError::invalid(
                "inputs",
                "under and over have different channel counts; make both grey or both RGB",
            ));
        }
        let colour = joined_colour(Some(under.colour), over.colour)?;
        let mask = match inputs.plane(MASK) {
            Some(m) if m.role != PlaneRole::Coverage => {
                return Err(PixlError::invalid("inputs", "the mask is a Coverage plane"));
            }
            Some(m) => Some(PlaneValue::cut(m, out)),
            None => None,
        };
        let (ch, over_ch) = (under.channels as usize, over.channels as usize);
        let n = out.pixels();
        let (under, over) = (ImageValue::cut(under, out)?, ImageValue::cut(over, out)?);
        let alpha_of = |i: &ImageValue| -> Result<Vec<f32>, PixlError> {
            Ok(match &i.alpha {
                Some(a) => a.cpu()?.to_vec(),
                None => vec![1.0; n],
            })
        };
        let (au, ao) = (alpha_of(&under)?, alpha_of(&over)?);
        let src = over.rgb.cpu()?;
        let mut rgb = under.rgb.cpu()?.to_vec();
        let alpha: Vec<f32> = par::map_runs_min(
            &mut rgb,
            ch,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first, run| {
                let mut a_run = Vec::with_capacity(run.len() / ch);
                for (i, px) in run.chunks_exact_mut(ch).enumerate() {
                    let k = first + i;
                    let w = self.opacity * mask.as_ref().map_or(1.0, |m| m.data[k]);
                    if w <= 0.0 {
                        a_run.push(au[k]);
                        continue;
                    }
                    let over = |c: usize| src[k * over_ch + c.min(over_ch - 1)];
                    if w >= 1.0 {
                        for (c, v) in px.iter_mut().enumerate() {
                            *v = over(c);
                        }
                        a_run.push(ao[k]);
                        continue;
                    }
                    let a = au[k] + w * (ao[k] - au[k]);
                    a_run.push(a);
                    if a <= 0.0 {
                        continue;
                    }
                    for (c, v) in px.iter_mut().enumerate() {
                        *v = ((1.0 - w) * au[k] * *v + w * ao[k] * over(c)) / a;
                    }
                }
                a_run
            },
        )
        .into_iter()
        .flatten()
        .collect();
        Ok(Value::Image(Arc::new(ImageValue::new(
            out,
            under.channels,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            colour,
        ))))
    }
}
