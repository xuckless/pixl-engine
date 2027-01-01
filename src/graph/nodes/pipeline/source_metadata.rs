//! `SourceMetadata`: a file's metadata blocks (EXIF, XMP, IPTC, its ICC
//! profile, CICP and light level), read from its header by the decoder
//! `input` names, as a `Measurement` holding a [`Meta`]. A sink's
//! `metadata` port takes it to carry the blocks over (each filtered by the
//! sink's `MetadataPolicy`). A RAW's EXIF is read from its container.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::FileSource;
use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::metadata::Meta;
use crate::request::InputFormat;

/// A file's metadata (EXIF, XMP, IPTC, its colour description), for a sink's `metadata` port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SourceMetadata {
    /// The file the blocks are read from.
    pub source: FileSource,
    /// The format the file is (checked, never sniffed).
    pub input: InputFormat,
}

impl Op for SourceMetadata {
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

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let data = self.source.bytes(cx.plan.resources, "source")?;
        crate::decode::check_declared(self.input, &data)?;
        let meta = match self.input {
            InputFormat::Raw => Meta {
                exif: crate::raw::exif_blob(&data)?,
                ..Meta::default()
            },
            // A cache's JXL describes the cached floats, but the blocks a
            // render carries are the original's, held in its `pixl` box:
            // the render from the cache writes what the render from the
            // original wrote.
            InputFormat::MasterCache => {
                let pixl = crate::decode::jxl::probe_jxl(&data)?.pixl;
                crate::master_cache::record(pixl.as_deref())?.meta
            }
            input => crate::probe_declared(input, &data)?.2,
        };
        Ok(Value::Measurement(Arc::new(meta)))
    }
}
