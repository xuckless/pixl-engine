//! `JpegReconstruct`: a JPEG decoded by solving for the picture its DCT
//! coefficients allow (the enhance chain's `JpegReconstruct` step), the
//! float answer ingested through its stated description, never rounded.
//! Replaces the step's place in front of `convert`'s decoder.

use serde::{Deserialize, Serialize};

use super::{Decoded, FileSource, SourceColour, ingest, source_value};
use crate::color::apply::FloatFrame;
use crate::error::PixlError;
use crate::graph::{Brings, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::limits::Cap;
use crate::request::{Depth, InputFormat};

/// A JPEG decoded as the smoothest picture its data allows, for heavy compression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct JpegReconstruct {
    /// The JPEG file.
    pub source: FileSource,
    /// What the decoded pixels are.
    pub colour: SourceColour,
    /// The solve: its iterations and fidelity, as the enhance step states.
    pub step: crate::request::JpegReconstruct,
}

impl Op for JpegReconstruct {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let data = self.source.bytes(cx.resources, "source")?;
        crate::decode::check_declared(InputFormat::Jpeg, &data)?;
        let (w, h, _) = crate::probe_declared(InputFormat::Jpeg, &data)?;
        Ok(Some(Rect::new(0, 0, w, h)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let data = self.source.bytes(cx.plan.resources, "source")?;
        let r = crate::enhance::jpeg::reconstruct(
            &data,
            &self.step,
            "step",
            cx.threads.workers(),
            cx.cancel,
            Cap::new(cx.limits, &cx.field),
        )?;
        cx.detail = Some(format!("{:?}", r.report));
        let frame = FloatFrame {
            width: r.width,
            height: r.height,
            colour_ch: r.channels,
            colour: r.samples,
            alpha: None,
            source_depth: Depth::Eight,
            meta: crate::decode::jpeg_meta(&data)?,
        };
        let value = ingest(Decoded::Float(frame), &self.colour, "colour", cx)?;
        source_value(value, cx)
    }

    fn brings(&self) -> Brings {
        Brings::Whole
    }
}
