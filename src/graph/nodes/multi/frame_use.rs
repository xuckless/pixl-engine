//! `FrameUse`: how much of each frame a merge or a focus stack of the same
//! frames uses, as a `FrameUseReport` in a `Measurement`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::focus_stack::{FocusStack, stack_wins};
use super::merge_hdr::{MergeHdr, merge_views};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::multi::{FrameUseReport, merge_use};

/// Which node's use of its frames is measured, with that node's payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum StackedBy {
    /// `MergeHdr`'s triangle weights.
    MergeHdr(MergeHdr),
    /// `FocusStack`'s sharpest frame per pixel.
    FocusStack(FocusStack),
}

/// The frames on the variadic `frames` port, measured as `of` would read them;
/// it refuses what `of` refuses. Reads every frame whole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FrameUse {
    /// The merge or stack asked about.
    pub of: StackedBy,
}

impl Op for FrameUse {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("frames", ValueType::Image, Arity::Variadic)]
    }

    fn output(&self) -> ValueType {
        ValueType::Measurement
    }

    fn validate(&self) -> Result<(), PixlError> {
        match &self.of {
            StackedBy::MergeHdr(m) => m.validate(),
            StackedBy::FocusStack(f) => f.validate(),
        }
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        // The count of frames, checked as the node asked about checks it.
        match &self.of {
            StackedBy::MergeHdr(m) => m.extent(cx)?,
            StackedBy::FocusStack(f) => f.extent(cx)?,
        };
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let images: Vec<&Arc<ImageValue>> = inputs.images(0).collect();
        let Some(first) = images.first() else {
            return Err(PixlError::invariant(&cx.field, "no frames"));
        };
        let report = match &self.of {
            StackedBy::MergeHdr(m) => {
                let views = merge_views(&images, first.rect)?;
                let shifts: Vec<[i32; 2]> = m.frames.iter().map(|f| f.shift_px).collect();
                merge_use(
                    &views,
                    &shifts,
                    (first.rect.width, first.rect.height),
                    cx.threads.workers(),
                )
            }
            StackedBy::FocusStack(_) => {
                let mut won = vec![0u64; images.len()];
                for k in stack_wins(&images, first, cx)? {
                    won[k] += 1;
                }
                FrameUseReport::of(&won, &won, first.rect.pixels())
            }
        };
        cx.cancel.check(&cx.field)?;
        Ok(Value::Measurement(Arc::new(report)))
    }
}
