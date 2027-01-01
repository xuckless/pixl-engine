//! `RawDecode`: a RAW file's photosites as a `Mosaic` value — a DNG through
//! PIXL's reader (OpcodeList1 and 2 run on the mosaic as `dng_opcodes`
//! states), any other camera format through LibRaw — with the levels,
//! layout, matrices, as-shot white and EXIF a develop reads. The mosaic's
//! rectangle is the frame a develop makes of it under `frame`, read from
//! the file's header before a photosite is decoded. Replaces the decode half
//! of `raw::to_pixels_capped` (`raw::decode_sensor`).
//!
//! OpcodeList1 and 2 stay a stated field of the decode, not Mosaic → Mosaic
//! nodes: the DNG reader runs them while it builds the sensor (list 1 on
//! the stored values, before linearisation; list 2 after it), so they are
//! part of reading the file.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::FileSource;
use crate::error::PixlError;
use crate::graph::{
    EvalCx, Inputs, MosaicValue, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::limits::Cap;
use crate::request::{DngCrop, DngOpcodes, InputFormat, RawResolution};

/// The frame a mosaic develops into, stated at the decode so the plan
/// knows its size from the header.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RawFrame {
    /// The whole sensor, the active area, or the camera's default crop.
    pub crop: DngCrop,
    /// One pixel per photosite, per filter cell, or per block of cells.
    pub resolution: RawResolution,
    /// `true`: the frame is turned by the orientation the file states (as
    /// every old develop did); `false`: it stays as the sensor lies, for a
    /// `Framing` node to turn.
    pub upright: bool,
}

/// A camera RAW's photosites, undeveloped: what `RawDevelop` takes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RawDecode {
    /// The RAW file.
    pub source: FileSource,
    /// A DNG's OpcodeList1 and 2: each applied or skipped (its value maps
    /// always run, item 51). Ignored by a camera format, which has none.
    pub dng_opcodes: DngOpcodes,
    /// The area, resolution and orientation the mosaic develops into.
    pub frame: RawFrame,
}

impl RawDecode {
    fn bytes(&self, res: &crate::graph::Resources) -> Result<Arc<Vec<u8>>, PixlError> {
        let data = self.source.bytes(res, "source")?;
        crate::decode::check_declared(InputFormat::Raw, &data)?;
        Ok(data)
    }
}

/// `(width, height)` turned by EXIF orientation `o` when `upright`.
pub(crate) fn turned((w, h): (usize, usize), o: u16, upright: bool) -> (u32, u32) {
    if upright && (5..=8).contains(&o) {
        (h as u32, w as u32)
    } else {
        (w as u32, h as u32)
    }
}

impl Op for RawDecode {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Mosaic
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.frame
            .resolution
            .check()
            .map_err(|e| super::renamed(e, "raw", "frame"))
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let data = self.bytes(cx.resources)?;
        let (size, o) = crate::raw::developed_frame(
            &data,
            self.frame.crop,
            self.frame.resolution,
            self.dng_opcodes,
        )?;
        let (w, h) = turned(size, o, self.frame.upright);
        Ok(Some(Rect::new(0, 0, w, h)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    /// The whole sensor, whatever part of the frame is asked for: a develop
    /// reads it whole.
    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let data = self.bytes(cx.plan.resources)?;
        let d = crate::raw::decode_sensor(
            &data,
            self.dng_opcodes,
            cx.threads.workers(),
            cx.cancel,
            Cap::new(cx.limits, &cx.field),
        )?;
        let rect = cx
            .rect
            .ok_or_else(|| PixlError::invariant(&cx.field, "a mosaic with no rectangle"))?;
        Ok(Value::Mosaic(Arc::new(MosaicValue {
            rect,
            frame: self.frame,
            sensor: Arc::new(d.sensor),
            exif: d.exif,
            file_orientation: d.orientation,
            opcodes: d.opcodes,
        })))
    }
}
