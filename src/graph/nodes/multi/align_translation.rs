//! `AlignTranslation`: the integer shift that lays `moving` on `reference`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::luma_of;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::multi::{AlignReport, align_luma};

/// Search `max_shift` pixels either way for the translation with the best
/// normalised cross-correlation between the two luma planes (coarse at most
/// 256 px on the long side, refined over ±2 at each doubling up to full
/// size). The output is a
/// `Measurement` holding an [`AlignReport`]: `shift_px` is the shift `s` with
/// `reference(p) ≈ moving(p − s)`, so placing `moving` at `+s` registers it.
/// Reads both pictures whole; refused by `moving` when the aspects differ by
/// more than 1%.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AlignTranslation {
    /// Per-axis search bound in pixels at full resolution, `[x, y]`.
    /// `[0, 0]` scores only the identity.
    pub max_shift: [u32; 2],
}

impl Op for AlignTranslation {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("reference", ValueType::Image, Arity::Required),
            PortSpec::new("moving", ValueType::Image, Arity::Required),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Measurement
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    /// The search measures what it sees.
    fn exact(&self) -> bool {
        false
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(reference), Some(moving)) = (inputs.image(0), inputs.image(1)) else {
            return Err(PixlError::invariant(&cx.field, "a picture is missing"));
        };
        let (rl, ml) = (
            luma_of(reference, &cx.threads)?,
            luma_of(moving, &cx.threads)?,
        );
        cx.cancel.check(&cx.field)?;
        let report: AlignReport = align_luma(
            (&rl, reference.rect.width, reference.rect.height),
            (&ml, moving.rect.width, moving.rect.height),
            self.max_shift,
            cx.threads.workers(),
            &cx.cancel,
            "moving",
        )?;
        Ok(Value::Measurement(Arc::new(report)))
    }
}
