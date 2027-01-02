//! `MergeHdr`: exposure brackets averaged into one scene-referred picture.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::same_rect;
use crate::error::PixlError;
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect,
    Referred, Value, ValueType,
};
use crate::multi::merge_linear;

/// One bracket's stated exposure and alignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HdrExposure {
    /// Stops relative to the others: the radiance sample is the linear value
    /// divided by `2^exposure_ev`. Finite, `-20..=20`.
    pub exposure_ev: f32,
    /// The frame's alignment to frame 0 in `AlignReport` terms: output pixel
    /// `p` samples this frame at `p − shift_px`; `[0, 0]` is aligned.
    pub shift_px: [i32; 2],
}

/// Merge `frames` (the variadic `frames` port, one `HdrExposure` each, in
/// order) into linear radiance: per sample the Debevec triangle weight
/// `w = z(1 − z)` with `z = clamp(v, 0, 1)^(1/2.2)`, radiance `v / 2^ev`,
/// a weighted average per channel over the frames whose shifted sample lands
/// in-frame (nearest, no interpolation); zero total weight is 0. All frames
/// are colour and one geometry (frame 0's, the canvas). The output is
/// scene-referred with `headroom_nits` stated by the caller (the merge's peak
/// is not measured, so a region render equals the full render cut). Alpha is
/// dropped. Reads every frame whole. At least two frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MergeHdr {
    /// One per input edge, in edge order.
    pub frames: Vec<HdrExposure>,
    /// The output's stated headroom in cd/m² at SDR white = 203; above 203.
    pub headroom_nits: f32,
}

/// The frames as [`merge_linear`] reads them: colour, and one geometry.
pub(super) fn merge_views<'a>(
    images: &[&'a Arc<ImageValue>],
    rect: Rect,
) -> Result<Vec<(&'a [f32], u32, u32)>, PixlError> {
    same_rect(images, rect, "frames")?;
    if let Some(k) = images.iter().position(|i| i.channels != 3) {
        return Err(PixlError::invalid(
            &format!("frames[{k}]"),
            "a grey picture cannot be merged — this node needs colour",
        ));
    }
    images
        .iter()
        .map(|i| Ok((i.rgb.cpu()?, i.rect.width, i.rect.height)))
        .collect()
}

impl Op for MergeHdr {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("frames", ValueType::Image, Arity::Variadic)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.frames.len() < 2 {
            return Err(PixlError::invalid(
                "frames",
                format!(
                    "an HDR merge averages at least two brackets, got {}",
                    self.frames.len()
                ),
            ));
        }
        for (i, f) in self.frames.iter().enumerate() {
            if !f.exposure_ev.is_finite() || !(-20.0..=20.0).contains(&f.exposure_ev) {
                return Err(PixlError::invalid(
                    &format!("frames[{i}].exposure_ev"),
                    format!("must be finite and within -20..=20, got {}", f.exposure_ev),
                ));
            }
        }
        if !self.headroom_nits.is_finite() || self.headroom_nits <= 203.0 {
            return Err(PixlError::invalid(
                "headroom_nits",
                "must be finite and above 203 (SDR white), the peak the merge is stated to reach",
            ));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        if cx.inputs.len() != self.frames.len() {
            return Err(PixlError::invalid(
                "frames",
                format!(
                    "{} exposures are stated and {} pictures are wired — one exposure per input",
                    self.frames.len(),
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
        let views = merge_views(&images, first.rect)?;
        let evs: Vec<f32> = self.frames.iter().map(|f| f.exposure_ev).collect();
        let shifts: Vec<[i32; 2]> = self.frames.iter().map(|f| f.shift_px).collect();
        let merged = merge_linear(
            &views,
            &evs,
            &shifts,
            (first.rect.width, first.rect.height),
            cx.threads.workers(),
        );
        cx.cancel.check(&cx.field)?;
        let colour = ColourState {
            headroom_nits: Some(self.headroom_nits),
            referred: Referred::Scene,
            unbounded: true,
        };
        let full = Arc::new(ImageValue::new(
            first.rect,
            3,
            Pixels::Cpu(merged),
            None,
            colour,
        ));
        Ok(Value::Image(ImageValue::cut(&full, rect)?))
    }
}
