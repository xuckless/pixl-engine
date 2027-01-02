//! `FrameBlend`: a decay-weighted echo of the past — the input at
//! `at − k·step` for `k = 0..=frames`, weight `decay^k`, as the normalised
//! premultiplied mean. [`blend_images`] is the one weighted premultiplied
//! mean; `ShutterIntegrate` calls it with equal weights.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::par;
use crate::time::{Rational, Time, scaled};

/// The echo of an image's past. `frames = 0` or `decay = 0` is a wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FrameBlend {
    /// How many earlier frames join the current one (at most 256).
    pub frames: u32,
    /// The time between two echoes, in seconds (above 0; one frame
    /// duration for a frame-by-frame echo).
    pub step: Time,
    /// The weight ratio between neighbouring echoes, `0..=1`; echo `k`
    /// weighs `decay^k`.
    pub decay: f32,
}

/// The mean of `images` weighted by `weights`, on `rect`, premultiplied:
/// `C = Σ wₖ·aₖ·Cₖ / Σ wₖ·aₖ`, `α = Σ wₖ·aₖ / Σ wₖ` (an image with no
/// alpha has `a = 1`; the result has no alpha plane only when none did).
/// Every image needs the same channel count and colour state. Refusals
/// name `field`.
pub(crate) fn blend_images(
    images: &[&Arc<ImageValue>],
    weights: &[f64],
    rect: Rect,
    threads: &crate::par::Threads,
    field: &str,
) -> Result<ImageValue, PixlError> {
    let Some(first) = images.first() else {
        return Err(PixlError::invalid(field, "no image to blend"));
    };
    let ch = first.channels as usize;
    if images
        .iter()
        .any(|i| i.channels != first.channels || i.colour != first.colour)
    {
        return Err(PixlError::invalid(
            field,
            "the blended frames differ in channel count or colour state",
        ));
    }
    let cut: Vec<Arc<ImageValue>> = images
        .iter()
        .map(|i| ImageValue::cut(i, rect))
        .collect::<Result<_, _>>()?;
    let rgbs: Vec<&[f32]> = cut.iter().map(|i| i.rgb.cpu()).collect::<Result<_, _>>()?;
    let alphas: Vec<Option<&[f32]>> = cut
        .iter()
        .map(|i| i.alpha.as_ref().map(Pixels::cpu).transpose())
        .collect::<Result<_, _>>()?;
    let wsum: f64 = weights.iter().sum();
    if wsum.is_nan() || wsum <= 0.0 {
        return Err(PixlError::invalid(field, "the weights sum to 0"));
    }
    let any_alpha = alphas.iter().any(Option::is_some);
    // One interleaved buffer: `ch` colour samples then the alpha.
    let unit = ch + 1;
    let mut out = vec![0f32; rect.pixels() * unit];
    par::for_each_run_min(
        &mut out,
        unit,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first_px, run| {
            for (i, px) in run.chunks_exact_mut(unit).enumerate() {
                let k = first_px + i;
                let mut acc = vec![0f64; unit];
                for (n, w) in weights.iter().enumerate() {
                    let a = f64::from(alphas[n].map_or(1.0, |a| a[k]));
                    for c in 0..ch {
                        acc[c] += w * f64::from(rgbs[n][k * ch + c]) * a;
                    }
                    acc[ch] += w * a;
                }
                let a_out = acc[ch] / wsum;
                px[ch] = a_out as f32;
                if acc[ch] > 0.0 {
                    for c in 0..ch {
                        px[c] = (acc[c] / acc[ch]) as f32;
                    }
                }
            }
        },
    );
    let mut rgb = Vec::with_capacity(rect.pixels() * ch);
    let mut alpha = Vec::with_capacity(rect.pixels());
    for px in out.chunks_exact(unit) {
        rgb.extend_from_slice(&px[..ch]);
        alpha.push(px[ch]);
    }
    Ok(ImageValue::new(
        rect,
        first.channels,
        Pixels::Cpu(rgb),
        any_alpha.then_some(Pixels::Cpu(alpha)),
        first.colour,
    ))
}

impl FrameBlend {
    /// `decay^k` for each echo, current frame first.
    pub(crate) fn weights(&self) -> Vec<f64> {
        (0..=self.frames)
            .map(|k| f64::from(self.decay).powi(k as i32))
            .collect()
    }
}

impl Op for FrameBlend {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("source", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.step.validate("step")?;
        if self.step.to_rational().num <= 0 {
            return Err(PixlError::invalid("step", "must be above 0"));
        }
        if self.frames > 256 {
            return Err(PixlError::invalid("frames", "at most 256 echoes"));
        }
        if !(0.0..=1.0).contains(&self.decay) {
            return Err(PixlError::invalid("decay", "must be in 0..=1"));
        }
        Ok(())
    }

    fn times(&self, at: Time, _port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        // A wire asks one instant: the planner aliases only a single source.
        if self.decay == 0.0 {
            return None;
        }
        let times = (0..=self.frames)
            .map(|k| {
                at - scaled(
                    self.step,
                    Rational {
                        num: i64::from(k),
                        den: 1,
                    },
                )
            })
            .collect();
        Some(times)
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.frames == 0 || self.decay == 0.0).then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(rect) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle to make"));
        };
        let images: Vec<&Arc<ImageValue>> = inputs.images(0).collect();
        let weights = self.weights();
        // An identity at plan time leaves one input; `decay^k` weights
        // run in `times` order, current frame first.
        let weights = &weights[..images.len().min(weights.len())];
        Ok(Value::Image(Arc::new(blend_images(
            &images,
            weights,
            rect,
            &cx.threads,
            "source",
        )?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wire_asks_only_the_instant_rendered() {
        let second = Time {
            ticks: 1,
            timescale: 1,
        };
        for (frames, decay) in [(0, 0.5), (3, 0.0)] {
            let echo = FrameBlend {
                frames,
                step: second,
                decay,
            };
            let asked = echo
                .times(second, 0, crate::graph::RenderSpan::Instant)
                .unwrap_or_else(|| vec![second]);
            assert_eq!(asked, [second], "{frames} frames, decay {decay}");
        }
    }
}
