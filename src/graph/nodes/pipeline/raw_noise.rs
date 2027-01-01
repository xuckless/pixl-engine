//! `RawNoise`: `raw_noise` as a graph node, its report (`RawNoiseReport`)
//! the node's `Measurement`. The one analysis that still reads its own
//! file: it measures the sensor's photosites before any develop, which no
//! graph image holds. Every other analysis takes the graph's image
//! (`ImageAnalysis`) or planes (`MaskMeasure`, `PromptSegment`).

use serde::{Deserialize, Serialize};

use super::image_analysis::measured;
use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::limits::Limits;

/// One `raw_noise` call, its request as the call takes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RawNoise {
    /// What is measured and where.
    pub request: crate::raw_noise::RawNoiseRequest,
}

impl Op for RawNoise {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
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

    fn exact(&self) -> bool {
        false
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        cx.cancel.check(&cx.field)?;
        let mut request = self.request.clone();
        // The render's token, when it has one, is the read's; its caps hold
        // beside the payload's own.
        request.cancel = cx.cancel.token().or(request.cancel);
        request.limits = match (cx.limits, request.limits) {
            (Some(a), Some(b)) => Some(Limits {
                max_pixels: a.max_pixels.min(b.max_pixels),
                max_side: a.max_side.min(b.max_side),
            }),
            (a, b) => a.copied().or(b),
        };
        Ok(measured(crate::raw_noise::raw_noise(request)?))
    }
}
