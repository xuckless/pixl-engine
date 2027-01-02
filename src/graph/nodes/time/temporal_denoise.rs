//! `TemporalDenoise`: pull each colour sample toward the previous frame
//! where the two nearly agree: `out = cur + (prev − cur)·strength·
//! exp(−(cur − prev)²/σ²)` (`crate::clipfx::TemporalDenoise`'s maths), in
//! linear PixlRGB. Alpha is the current frame's. The previous frame is the
//! input at `at − step`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::clipfx::TemporalDenoise as Kernel;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::par;
use crate::time::Time;

/// Frame-recursive-free temporal denoise over two frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TemporalDenoise {
    /// How far a small change is pulled toward the previous frame, `0..=1`.
    pub strength: f32,
    /// The scale of "small", in linear PixlRGB units (above 0).
    pub sigma: f32,
    /// The time to the previous frame in seconds (above 0).
    pub step: Time,
}

const CURRENT: usize = 0;
const PREVIOUS: usize = 1;

impl Op for TemporalDenoise {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("current", ValueType::Image, Arity::Required),
            PortSpec::new("previous", ValueType::Image, Arity::Required),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.strength) {
            return Err(PixlError::invalid("strength", "must be in 0..=1"));
        }
        // The kernel divides by sigma squared in f32: it must be a normal
        // number, or equal samples give 0/0.
        if !(self.sigma > 0.0 && (self.sigma * self.sigma).is_normal()) {
            return Err(PixlError::invalid(
                "sigma",
                "must be above 0, with a square that is a normal 32-bit float",
            ));
        }
        self.step.validate("step")?;
        if self.step.to_rational().num <= 0 {
            return Err(PixlError::invalid("step", "must be above 0"));
        }
        Ok(())
    }

    fn times(&self, at: Time, port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        (port == PREVIOUS).then(|| vec![at - self.step])
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(CURRENT))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.strength == 0.0).then_some(CURRENT)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(cur), Some(prev), Some(rect)) =
            (inputs.image(CURRENT), inputs.image(PREVIOUS), cx.rect)
        else {
            return Err(PixlError::invariant(&cx.field, "no frames to denoise"));
        };
        if cur.channels != prev.channels {
            return Err(PixlError::invalid(
                "inputs",
                "the frames differ in channel count",
            ));
        }
        let (cur, prev) = (ImageValue::cut(cur, rect)?, ImageValue::cut(prev, rect)?);
        let (c, p) = (cur.rgb.cpu()?, prev.rgb.cpu()?);
        let kernel = Kernel {
            strength: self.strength,
            sigma: self.sigma,
        };
        let cancel = cx.cancel;
        let field = cx.field.as_str();
        cancel.check(field)?;
        let rgb: Vec<f32> =
            par::map_ranges_min(c.len(), par::MIN_UNITS_PER_RUN, &cx.threads, |first, n| {
                if cancel.requested() {
                    Vec::new()
                } else {
                    kernel.apply(&p[first..first + n], &c[first..first + n])
                }
            })
            .into_iter()
            .flatten()
            .collect();
        cancel.check(field)?;
        Ok(Value::Image(Arc::new(ImageValue::new(
            rect,
            cur.channels,
            Pixels::Cpu(rgb),
            cur.alpha.clone(),
            cur.colour,
        ))))
    }
}
