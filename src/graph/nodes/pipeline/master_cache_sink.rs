//! `MasterCacheSink`: an image written as a master cache — linear PixlRGB
//! in 32-bit floats, a lossless JPEG XL, with PIXL's `pixl` box recording
//! the engine, the original's SHA-256, what shaped the frame, the image's
//! headroom and whether it is
//! scene-referred — for `MasterCacheSource` to resume from. Nothing
//! rounds. Replaces `Encode::MasterCache`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::encode_file::source_meta;
use super::master_cache_source::{KEY_FIELD, REFERRED_FIELD, digest, referred_name};
use super::{FileSource, image_in, linear_f32_image};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::master_cache::Made;
use crate::request::{Depth, InputFormat};

/// A picture written as a master cache: lossless floats a later render resumes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MasterCacheSink {
    /// The key a `MasterCacheSource` must state to read it back.
    pub key: String,
    /// The format of the original the cached image came from (recorded).
    pub original: InputFormat,
    /// libjxl's effort, 1–9.
    pub effort: u8,
    /// libjxl's threads (its own pool), 1 or more.
    pub threads: u32,
    /// The original: its SHA-256 and length are recorded.
    pub source: FileSource,
    /// What shaped the frame, each a field and its value, held by digest: a
    /// `MasterCacheSource` stating another value is refused.
    pub settings: Vec<(String, String)>,
    /// The original's decoder turned the frame upright.
    pub decoded_upright: bool,
    /// The lens resampled the frame.
    pub warped: bool,
    /// A model made pixels up.
    pub synthesised: bool,
}

const IMAGE: usize = 0;
const METADATA: usize = 1;

impl Op for MasterCacheSink {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("metadata", ValueType::Measurement, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Encoded
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(1..=9).contains(&self.effort) {
            return Err(PixlError::invalid("effort", "must be 1–9"));
        }
        if self.threads == 0 {
            return Err(PixlError::invalid("threads", "must be 1 or more"));
        }
        Ok(())
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, IMAGE, cx)?;
        let mut frame = linear_f32_image(img, cx.threads.workers())?;
        frame.meta.peak_nits = img.colour.headroom_nits;
        // The box holds the original's whole `Meta` (from the metadata
        // port, as a sink's egress carries it): a render from the cache
        // writes the same blocks as a render from the original. Its
        // peak is the image's headroom at the seam.
        let mut made_meta = match source_meta(inputs, METADATA)? {
            Some(m) => m.clone(),
            None => frame.meta.clone(),
        };
        made_meta.peak_nits = img.colour.headroom_nits;
        let original = self.source.bytes(cx.plan.resources, "source")?;
        let mut settings = vec![
            (KEY_FIELD.to_string(), digest(&self.key)),
            (
                REFERRED_FIELD.to_string(),
                digest(referred_name(img.colour.referred)),
            ),
        ];
        settings.extend(self.settings.iter().map(|(f, v)| (f.clone(), digest(v))));
        let made = Made {
            engine_version: crate::VERSION.to_string(),
            source_sha256: Sha256::digest(original.as_slice()).into(),
            source_bytes: original.len() as u64,
            input: self.original,
            settings,
            width: frame.width,
            height: frame.height,
            source_depth: Depth::F32,
            source_channels: frame.channels,
            decoded_upright: self.decoded_upright,
            warped: self.warped,
            synthesised: self.synthesised,
            meta: made_meta,
        };
        cx.cancel.check(&cx.field)?;
        let bytes = crate::master_cache::write(&frame, &made, self.effort, self.threads)?;
        Ok(Value::Encoded(Arc::new(bytes)))
    }
}
