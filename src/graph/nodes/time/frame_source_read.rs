//! `FrameSourceRead`: the frame a caller's provider
//! (`Resources::frame_sources[key]`) holds at the render's time, as linear
//! PixlRGB. The provider hands a picture that states its colour (ICC or CICP;
//! an untagged one is refused, never assumed sRGB) or a decoder's buffer
//! with its description. It enters through the
//! ingest every source shares (`pipeline::ingest`, as `Still` does). The
//! node reads the time itself, so its output changes with `at`.
//!
//! On the GPU a decoder's buffer is uploaded as it stands and unpacked there
//! (`frame_unpack`); a decoded picture, and a buffer stated in an ICC profile,
//! are refused: their way in is the CPU's.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::nodes::memory_frame::{frame_states, memory_value};
use crate::graph::nodes::pipeline::{Decoded, SourceColour, ingest, source_value};
use crate::graph::{
    Brings, EvalCx, Frame, FrameProvider, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Resources,
    Stated, Value, ValueType,
};
use crate::time::Time;

/// The frame of source `key` at the render's time (`at`, source seconds).
/// Retime it to map a timeline onto the source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FrameSourceRead {
    /// The provider's key in `Resources::frame_sources`.
    pub key: String,
}

impl FrameSourceRead {
    fn provider<'a>(&self, res: &'a Resources) -> Result<&'a Arc<dyn FrameProvider>, PixlError> {
        res.frame_sources.get(&self.key).ok_or_else(|| {
            PixlError::invalid(
                "key",
                format!("no frame source {:?} in the request's resources", self.key),
            )
        })
    }

    /// The provider, refused by `key` past what it holds.
    fn holding<'a>(&self, cx: &PlanCx<'a>) -> Result<&'a Arc<dyn FrameProvider>, PixlError> {
        let provider = self.provider(cx.resources)?;
        let at: Time = cx.at;
        if at.to_rational().num < 0 || at > provider.duration() {
            return Err(PixlError::invalid(
                "key",
                format!(
                    "the source {:?} holds 0..={} s, asked {} s",
                    self.key,
                    provider.duration().to_f64(),
                    at.to_f64()
                ),
            ));
        }
        Ok(provider)
    }

    /// The provider's frame at the plan's time, at the size it stated and, if
    /// it describes its frames, as described.
    pub(crate) fn frame_at(&self, cx: &PlanCx) -> Result<Frame, PixlError> {
        let provider = self.holding(cx)?;
        let frame = provider.frame(cx.at)?;
        let size = match &frame {
            Frame::Picture(picture) => (picture.width, picture.height),
            Frame::Memory { frame, .. } => (frame.width, frame.height),
        };
        if size != provider.size() {
            return Err(PixlError::invalid(
                "key",
                format!(
                    "the provider stated {:?} but handed a {}x{} frame",
                    provider.size(),
                    size.0,
                    size.1
                ),
            ));
        }
        if let Some(said) = provider.describes() {
            let as_said = match &frame {
                Frame::Picture(_) => false,
                Frame::Memory { frame, .. } => {
                    (frame.width, frame.height, &frame.layout, &frame.colour)
                        == (said.width, said.height, &said.layout, &said.colour)
                }
            };
            if !as_said {
                return Err(PixlError::invalid(
                    "key",
                    "the provider described its frames and handed another",
                ));
            }
        }
        Ok(frame)
    }
}

impl Op for FrameSourceRead {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn time_varying(&self) -> bool {
        true
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let (w, h) = self.provider(cx.resources)?.size();
        Ok(Some(Rect::new(0, 0, w, h)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let frame = self.frame_at(&cx.plan)?;
        match frame {
            Frame::Picture(picture) => {
                let value = ingest(Decoded::Image(picture), &SourceColour::Embedded, "key", cx)?;
                source_value(value, cx)
            }
            Frame::Memory { frame, bytes } => memory_value(&frame, &bytes, "frame", cx),
        }
    }

    fn states(&self, cx: &PlanCx, _inputs: &[Option<Stated>]) -> Option<Stated> {
        let said = self.holding(cx).ok()?.describes()?;
        frame_states(&said, cx)
    }

    fn brings(&self) -> Brings {
        Brings::Whole
    }
}
