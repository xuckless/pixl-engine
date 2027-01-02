//! `Still`: a caller-supplied picture (`Resources::stills[key]`) as linear
//! PixlRGB, alpha split off, its top-left at the canvas origin. The
//! picture must state its colour (ICC or CICP); an untagged one is refused,
//! never assumed sRGB. It enters through the one ingest every source
//! shares (`pipeline::ingest`, as `SourceColour::Embedded`): a PQ still
//! comes in with its headroom, an HLG one is refused (its OOTF needs a
//! display peak — hand its samples to a `PixelSource` with
//! `PixelColour::Hlg`).
//!
//! On the CPU a picture of 8-bit grey or RGB that one `Place` alone reads is
//! not made: its reader converts the codes a row at a time ([`Coded`]).
//!
//! On a GPU the picture's samples are uploaded as they are stored and read
//! there (`frame_unpack`); one with an ICC profile has no kernel.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::pipeline::{
    Decoded, SourceColour, asked, entering, ingest_window, source_value, stated_colour,
};
use crate::color::cms::Tabulated;
use crate::error::PixlError;
use crate::framing::cut_image;
use crate::graph::{
    Brings, ColourState, EvalCx, ImagePlanes, Inputs, Op, PlanCx, PortSpec, Reach, Rect,
    RenderCache, Resources, Stated, Value, ValueType,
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

/// A `Still`'s picture left as its 8-bit codes, for a reader that converts
/// them as it reads: what of it, and what the picture made would have said.
pub(crate) struct Coded {
    pub image: Arc<Image>,
    pub window: Rect,
    /// [`ingest_window`]'s own tables and matrix for it.
    pub tables: Arc<Tabulated>,
    pub colour: ColourState,
    pub planes: ImagePlanes,
    pub primaries: [[f32; 3]; 3],
    /// The `Still` node's, which a bad sample is refused by.
    pub field: String,
}

impl Still {
    /// `window` of the picture as [`Coded`], `field` the node's; `None` where
    /// it is not 8-bit grey or RGB of an SDR signal, or its way in is no table
    /// and matrix.
    pub(crate) fn coded(
        &self,
        res: &Resources,
        window: Rect,
        field: String,
        threads: usize,
        cache: Option<&RenderCache>,
    ) -> Result<Option<Coded>, PixlError> {
        let under = |e| crate::graph::under(e, &field);
        let img = self.image(res).map_err(under)?;
        let plain = img.depth == Depth::Eight
            && matches!(img.channels, 1 | 3)
            && img.data.len() == img.expected_len()
            && !img.meta.linear_hdr;
        if !plain {
            return Ok(None);
        }
        let e = entering(&img.meta, &SourceColour::Embedded, false, "key").map_err(under)?;
        if e.hdr.is_some() {
            return Ok(None);
        }
        let entry = e.entry(img.channels, "key").map_err(under)?;
        let kept = cache.zip(e.resolved.icc.as_deref());
        let tables = entry
            .tabulated(img.channels, threads, kept)
            .map_err(under)?;
        Ok(tables.map(|tables| Coded {
            image: img.clone(),
            window,
            tables,
            colour: e.state,
            planes: e.planes,
            primaries: e.primaries,
            field,
        }))
    }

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
