//! `Still`: a caller-supplied picture (`Resources::stills[key]`) as linear
//! PixlRGB, alpha split off, its top-left at the canvas origin. The
//! picture must state its colour (ICC or CICP); an untagged one is refused,
//! never assumed sRGB. It enters through the one ingest every source
//! shares (`pipeline::ingest`, as `SourceColour::Embedded`): a PQ still
//! comes in with its headroom, an HLG one is refused (its OOTF needs a
//! display peak — hand its samples to a `PixelSource` with
//! `PixelColour::Hlg`).
//!
//! On a GPU the picture's samples are uploaded as they are stored and read
//! there (`frame_unpack`); one with an ICC profile has no kernel.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::pipeline::{Decoded, SourceColour, asked, ingest_window, source_value, stated_colour};
use crate::error::PixlError;
use crate::framing::cut_image;
use crate::graph::{
    Brings, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Resources, Stated, Value, ValueType,
};
use crate::image::Image;
use crate::request::Depth;

/// A picture the caller holds, by its key, at the canvas origin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Still {
    /// The picture's key in `Resources::stills`; refused by `key` when absent.
    pub key: String,
}

impl Still {
    pub(crate) fn image<'a>(&self, res: &'a Resources) -> Result<&'a Arc<Image>, PixlError> {
        res.stills.get(&self.key).ok_or_else(|| {
            PixlError::invalid(
                "key",
                format!("no still {:?} in the request's resources", self.key),
            )
        })
    }
}

impl Op for Still {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let img = self.image(cx.resources)?;
        Ok(Some(Rect::new(0, 0, img.width, img.height)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let img = self.image(cx.plan.resources)?;
        // Only the pixels asked for are copied out of the caller's picture.
        let window = asked((img.width, img.height), cx)?;
        let value = ingest_window(
            Decoded::Image(cut_image(img, window)),
            window,
            &SourceColour::Embedded,
            "key",
            cx,
        )?;
        source_value(value, cx)
    }

    /// Opaque when it has no alpha; its colour is the one it states.
    fn states(&self, cx: &PlanCx, _inputs: &[Option<Stated>]) -> Option<Stated> {
        let img = self.image(cx.resources).ok()?;
        if !matches!(img.channels, 1 | 3) {
            return None;
        }
        Some(Stated {
            channels: img.channels,
            colour: stated_colour(
                &SourceColour::Embedded,
                &img.meta,
                img.channels,
                img.depth == Depth::F32,
            )?,
            opaque: cx.extent?,
        })
    }

    fn brings(&self) -> Brings {
        Brings::Whole
    }
}
