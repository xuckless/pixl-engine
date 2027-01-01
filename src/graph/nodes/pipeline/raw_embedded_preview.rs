//! `RawEmbeddedPreview`: the largest preview a camera wrote into its RAW
//! file that PIXL decodes, turned upright, ingested through its stated
//! description. Its size is read from the container's listing. Replaces
//! `RawMode::EmbeddedPreview`.

use serde::{Deserialize, Serialize};

use super::{Decoded, FileSource, SourceColour, ingest, source_value};
use crate::error::PixlError;
use crate::graph::{Brings, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::limits::Cap;
use crate::request::{InputFormat, RawMode};

/// The largest preview a camera wrote into its RAW file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RawEmbeddedPreview {
    /// The RAW file.
    pub source: FileSource,
    /// What the preview's pixels are.
    pub colour: SourceColour,
    /// `Reduced` for a camera format's JPEG preview only (refused for a
    /// bitmap or a DNG's preview).
    pub scale: super::DecodeScale,
}

impl Op for RawEmbeddedPreview {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let data = self.source.bytes(cx.resources, "source")?;
        crate::decode::check_declared(InputFormat::Raw, &data)?;
        let preview = crate::raw::probe(&data)?
            .previews
            .into_iter()
            .find(|p| p.decodable)
            .ok_or_else(|| {
                PixlError::unsupported(
                    "raw embedded preview",
                    "the file carries no preview PIXL decodes",
                )
            })?;
        let d = self.scale.denominator();
        Ok(Some(Rect::new(
            0,
            0,
            preview.width.div_ceil(d),
            preview.height.div_ceil(d),
        )))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let data = self.source.bytes(cx.plan.resources, "source")?;
        let developed = crate::raw::to_pixels_capped(
            &data,
            RawMode::EmbeddedPreview,
            self.scale.reduce(),
            cx.threads.workers(),
            cx.cancel,
            Cap::new(cx.limits, &cx.field),
            crate::ai::session::Sessions::of(&[]),
            None,
        )?;
        let value = ingest(Decoded::Image(developed), &self.colour, "colour", cx)?;
        source_value(value, cx)
    }

    fn brings(&self) -> Brings {
        Brings::Whole
    }
}
