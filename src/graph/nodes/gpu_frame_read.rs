//! `GpuFrameRead`: a caller's frame already on a GPU session
//! (`Resources::gpu_frames`), as the graph's image: linear PixlRGB in the
//! colour the payload states. It runs only on the GPU (an ingest kernel into
//! the graph's layout, alpha as its own plane); on the CPU it is refused,
//! never read back behind the caller's back.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Brings, ColourState, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Stated, Value,
    ValueType,
};

/// A frame the caller already holds on a GPU, read on that GPU only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GpuFrameRead {
    /// The frame's key in `Resources::gpu_frames`.
    pub key: String,
    /// What the frame's numbers mean (they are linear PixlRGB, 1.0 at SDR
    /// white, as `GpuFrameSpec` states).
    pub colour: ColourState,
}

impl Op for GpuFrameRead {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    /// The frame's whole size at the origin.
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        match cx.resources.gpu_frames.get(&self.key) {
            Some(f) => Ok(Some(Rect::new(0, 0, f.width(), f.height()))),
            None => Err(PixlError::invalid(
                "key",
                format!("no GPU frame {:?} in the request's resources", self.key),
            )),
        }
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        Err(PixlError::invalid(
            "placement",
            "a GpuFrameRead runs on the GPU only; place it on the frame's session",
        ))
    }

    /// Opaque when the frame was uploaded with no alpha.
    fn states(&self, cx: &PlanCx, _inputs: &[Option<Stated>]) -> Option<Stated> {
        if cx.resources.gpu_frames.get(&self.key)?.spec().alpha {
            return None;
        }
        Some(Stated {
            channels: 3,
            colour: self.colour,
            opaque: cx.extent?,
        })
    }

    fn brings(&self) -> Brings {
        Brings::Part
    }
}
