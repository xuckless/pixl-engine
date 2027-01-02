//! `DecodeFile`: an encoded picture (JPEG, PNG, HEIF, JPEG XL, TIFF, WebP,
//! PSD's merged image, GIF's first frame) decoded by the decoder `input`
//! names — never sniffed: a file that is not that format is
//! `FormatMismatch` — and brought into linear PixlRGB through its stated
//! description ([`super::ingest`]). A file with a gain map states which
//! rendition is read. Replaces `convert`'s decode, gain-map and ingest
//! stages (`decode_cut`, `apply_gain_map`, `apply::ingest_linear`).
//!
//! A region: the file is decoded whole (no decoder here reads a window;
//! a JPEG can be read reduced, `DecodeScale`) and a gain map applied over
//! the whole base, then only the plan's rectangle is ingested
//! ([`super::ingest`], per pixel, so exactly the whole frame's pixels).

use serde::{Deserialize, Serialize};

use super::{Decoded, FileSource, SourceColour, ingest, source_value};
use crate::color::master::WHITE_NITS;
use crate::color::{ColourSpaceRef, cms};
use crate::error::PixlError;
use crate::graph::{Brings, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::limits::Cap;
use crate::request::{DecodeReduce, InputFormat};

/// Which rendition of a file that carries a gain map is read.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum SourceGainMap {
    /// The base as stored (SDR).
    Base,
    /// The HDR rendition for a display `headroom_stops` above SDR white: the
    /// map applied to the base in linear light. Its headroom is
    /// `203 · 2^headroom_stops` cd/m².
    Apply {
        /// The display's headroom above SDR white, in stops.
        headroom_stops: f32,
    },
}

/// An encoded picture file (JPEG, PNG, HEIF, JPEG XL, TIFF, WebP, PSD, GIF) read by the decoder `input` names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DecodeFile {
    /// The encoded file.
    pub source: FileSource,
    /// The decoder: any pixel format but `Raw` (`RawDecode`),
    /// `MasterCache` (`MasterCacheSource`) and `GpuFrame`.
    pub input: InputFormat,
    /// What the pixels are.
    pub colour: SourceColour,
    /// Required exactly when the file carries a gain map; refused otherwise.
    pub gain_map: Option<SourceGainMap>,
    /// `Reduced` for a JPEG only.
    pub scale: super::DecodeScale,
}

impl DecodeFile {
    fn bytes(&self, res: &crate::graph::Resources) -> Result<std::sync::Arc<Vec<u8>>, PixlError> {
        let data = self.source.bytes(res, "source")?;
        crate::decode::check_declared(self.input, &data)?;
        Ok(data)
    }

    /// The size this brings under `FastPath::ReducedStills`, of a file of
    /// `full` shown at `shown`: reduced where it is shown under half its size,
    /// else `full`.
    pub(crate) fn reduced(
        &self,
        res: &crate::graph::Resources,
        full: Rect,
        shown: Rect,
    ) -> Result<Rect, PixlError> {
        let small = u64::from(shown.width) * 2 < u64::from(full.width)
            && u64::from(shown.height) * 2 < u64::from(full.height);
        let plain = self.input == InputFormat::Jpeg
            && self.scale == super::DecodeScale::Full
            && self.gain_map.is_none();
        if !(small && plain)
            || crate::jpeg_sys::header(&self.bytes(res)?, "turbojpeg header")?.lossless
        {
            return Ok(full);
        }
        let reduce = reduction((full.width, full.height), (shown.width, shown.height));
        Ok(reduce.map_or(full, |r| {
            Rect::new(0, 0, r.side(full.width), r.side(full.height))
        }))
    }
}

/// The largest reduction of a `width × height` JPEG that is still at least
/// `least` on both sides.
fn reduction((width, height): (u32, u32), least: (u32, u32)) -> Option<DecodeReduce> {
    let all = [
        DecodeReduce::Eighth,
        DecodeReduce::Quarter,
        DecodeReduce::Half,
    ];
    all.into_iter()
        .find(|r| r.side(width) >= least.0 && r.side(height) >= least.1)
}

impl Op for DecodeFile {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if matches!(self.input, InputFormat::Raw | InputFormat::MasterCache) {
            return Err(PixlError::invalid(
                "input",
                "a RAW is read by RawDecode, a master cache by MasterCacheSource",
            ));
        }
        if self.scale != super::DecodeScale::Full && self.input != InputFormat::Jpeg {
            return Err(PixlError::invalid(
                "scale",
                "a reduced decode is libjpeg-turbo's, for a JPEG — set DecodeScale::Full",
            ));
        }
        if let Some(SourceGainMap::Apply { headroom_stops }) = self.gain_map
            && !(headroom_stops.is_finite() && headroom_stops >= 0.0)
        {
            return Err(PixlError::invalid(
                "gain_map.headroom_stops",
                "must be a finite number of stops, 0 or more",
            ));
        }
        Ok(())
    }

    /// The header's size (a reduced JPEG's, rounded up as libjpeg-turbo
    /// scales it), at the canvas origin.
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let data = self.bytes(cx.resources)?;
        let (w, h, _) = crate::probe_declared(self.input, &data)?;
        let d = self.scale.denominator();
        let (w, h) = (w.div_ceil(d), h.div_ceil(d));
        Ok(Some(Rect::new(0, 0, w, h)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let data = self.bytes(cx.plan.resources)?;
        let cap = Cap::new(cx.limits, &cx.field);
        let reduce = match self.scale {
            super::DecodeScale::Reduced { .. } => self.scale.reduce(),
            // The size planned is the file's own but under `ReducedStills`.
            super::DecodeScale::Full => {
                let (w, h, _) = crate::probe_declared(self.input, &data)?;
                let planned = cx.plan.extent.map(|r| (r.width, r.height));
                let small = planned.filter(|&p| p != (w, h));
                let reduce = small.and_then(|p| reduction((w, h), p));
                if let Some(r) = reduce {
                    let d = r.denominator();
                    cx.detail = Some(format!("decoded at 1/{d} (ReducedStills)"));
                }
                reduce
            }
        };
        let mut img = match reduce {
            Some(_) => crate::decode::jpeg::decode_jpeg_reduced(&data, cap, reduce)?,
            None => crate::decode::decode_capped(self.input, &data, cx.threads.workers(), cap)?,
        };
        cx.cancel.check(&cx.field)?;
        // Two decoders read a HEIF, one a platform, and their samples differ.
        if self.input == InputFormat::Heif {
            cx.detail = Some(format!("decoded by {}", crate::decode::heif::DECODER));
        }
        let mode = self.gain_map.map(|g| match g {
            SourceGainMap::Base => crate::gainmap::GainMapMode::Base,
            SourceGainMap::Apply { headroom_stops } => crate::gainmap::GainMapMode::Apply {
                headroom_stops,
                signal: ColourSpaceRef::Rec2100Pq,
            },
        });
        let found = crate::gain_map_of(self.input, &data, mode.as_ref())?;
        // The map is applied on the base's light as the caller states it.
        if let SourceColour::Stated { space } = &self.colour {
            (img.meta.icc, img.meta.cicp) = match space {
                ColourSpaceRef::Icc(b) => (Some(b.clone()), None),
                s if s.cicp().is_some() => (None, s.cicp()),
                s => (Some(cms::icc_bytes(&cms::profile_for(s)?)?), None),
            };
        }
        let decoded = match (&found, &mode) {
            (Some(_), Some(crate::gainmap::GainMapMode::Apply { .. })) => {
                if matches!(self.colour, SourceColour::Embedded)
                    && img.meta.icc.is_none()
                    && img.meta.cicp.is_none()
                {
                    return Err(PixlError::invalid(
                        "colour",
                        "the base states no colour — state it with SourceColour::Stated",
                    ));
                }
                match crate::apply_gain_map(
                    img,
                    &data,
                    found.as_ref(),
                    mode.as_ref(),
                    self.input,
                    cx.threads.workers(),
                    cap,
                )? {
                    (crate::color::apply::Pixels::Float(f), _) => Decoded::Float(f),
                    (crate::color::apply::Pixels::Int(i), _) => Decoded::Image(i),
                }
            }
            (Some(_), None | Some(crate::gainmap::GainMapMode::Base))
            | (
                None,
                None
                | Some(crate::gainmap::GainMapMode::Base)
                | Some(crate::gainmap::GainMapMode::Apply { .. }),
            ) => Decoded::Image(img),
        };
        let mut value = ingest(decoded, &self.colour, "colour", cx)?;
        if let Some(SourceGainMap::Apply { headroom_stops }) = self.gain_map {
            value.colour.headroom_nits = Some(WHITE_NITS * headroom_stops.exp2());
            value.colour.unbounded = true;
        }
        source_value(value, cx)
    }

    fn brings(&self) -> Brings {
        Brings::Whole
    }
}
