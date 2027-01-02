//! `FocusStack`: per pixel, the sharpest frame's samples.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{luma_of, same_rect};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::multi::{stack_energy, winning_frame};

/// Stack the `frames` (variadic, at least two, one geometry and channel
/// count, already registered): per pixel the frame whose blurred focus
/// energy is highest (`|4c − up − down − left − right|` of the luma, edges
/// clamped, then a 5x5 box blur; ties to the lowest index), its colour and
/// alpha copied as they are. Linear PixlRGB in and out: the old `focus_stack`
/// compared the decoded 8/16-bit codes of the file as stored, so the chosen
/// frame there was by code luma and here is by linear luma. Reads every frame
/// whole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FocusStack {}

/// Which frame each pixel of the stack is taken from; the frames are one
/// geometry and channel count, `first`'s.
pub(super) fn stack_wins(
    images: &[&Arc<ImageValue>],
    first: &ImageValue,
    cx: &EvalCx,
) -> Result<Vec<usize>, PixlError> {
    same_rect(images, first.rect, "frames")?;
    if let Some(k) = images.iter().position(|i| i.channels != first.channels) {
        return Err(PixlError::invalid(
            &format!("frames[{k}]"),
            format!(
                "has {} channels and frame 0 has {}",
                images[k].channels, first.channels
            ),
        ));
    }
    let (w, h) = (first.rect.width, first.rect.height);
    let mut energies = Vec::with_capacity(images.len());
    for img in images {
        energies.push(stack_energy(
            &luma_of(img, &cx.threads)?,
            w,
            h,
            cx.threads.workers(),
        ));
        cx.cancel.check(&cx.field)?;
    }
    Ok((0..first.rect.pixels())
        .map(|p| winning_frame(&energies, p))
        .collect())
}

impl Op for FocusStack {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("frames", ValueType::Image, Arity::Variadic)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        if cx.inputs.len() < 2 {
            return Err(PixlError::invalid(
                "frames",
                format!(
                    "a focus stack picks between at least two frames, got {}",
                    cx.inputs.len()
                ),
            ));
        }
        Ok(cx.inputs.first().and_then(|i| i.extent))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let images: Vec<&Arc<ImageValue>> = inputs.images(0).collect();
        let (Some(first), Some(rect)) = (images.first(), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no frames"));
        };
        let wins = stack_wins(&images, first, cx)?;
        let ch = first.channels as usize;
        let n = first.rect.pixels();
        let rgbs = images
            .iter()
            .map(|i| i.rgb.cpu())
            .collect::<Result<Vec<_>, PixlError>>()?;
        let mut rgb = vec![0f32; n * ch];
        crate::par::for_each_run_min(
            &mut rgb,
            ch,
            crate::par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first_px, run| {
                for (i, px) in run.chunks_exact_mut(ch).enumerate() {
                    let p = first_px + i;
                    px.copy_from_slice(&rgbs[wins[p]][p * ch..(p + 1) * ch]);
                }
            },
        );
        let alpha = if images.iter().any(|i| i.alpha.is_some()) {
            let alphas = images
                .iter()
                .map(|i| i.alpha.as_ref().map(|a| a.cpu()).transpose())
                .collect::<Result<Vec<_>, PixlError>>()?;
            Some(Pixels::Cpu(
                wins.iter()
                    .enumerate()
                    .map(|(p, &k)| alphas[k].map_or(1.0, |a| a[p]))
                    .collect(),
            ))
        } else {
            None
        };
        let full = Arc::new(ImageValue::new(
            first.rect,
            first.channels,
            Pixels::Cpu(rgb),
            alpha,
            first.colour,
        ));
        Ok(Value::Image(ImageValue::cut(&full, rect)?))
    }
}
