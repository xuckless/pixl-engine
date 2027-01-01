//! `MasterCacheSource`: a master cache (`MasterCacheSink`'s lossless float
//! JPEG XL with PIXL's `pixl` box) read back as the image it holds, held
//! to the key and engine it was made with: a cache made by another engine
//! or for another key is `StaleCache`, never read as if it were this
//! render's. Replaces `InputFormat::MasterCache`.

use sha2::{Digest, Sha256};

use serde::{Deserialize, Serialize};

use super::{Decoded, FileSource, SourceColour, ingest, source_value};
use crate::error::PixlError;
use crate::graph::{
    Brings, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Referred, Value, ValueType,
};
use crate::limits::Cap;
use crate::master_cache::{Made, read_frame, record};

/// The record's field holding a cache's key.
pub(crate) const KEY_FIELD: &str = "graph.key";
/// The record's field holding whether the image was scene-referred.
pub(crate) const REFERRED_FIELD: &str = "graph.referred";

pub(crate) fn digest(text: &str) -> [u8; 32] {
    Sha256::digest(text.as_bytes()).into()
}

pub(crate) fn referred_name(r: Referred) -> &'static str {
    match r {
        Referred::Scene => "Scene",
        Referred::Display => "Display",
    }
}

/// A master cache read back as the picture it holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MasterCacheSource {
    /// The cache file.
    pub source: FileSource,
    /// The key the cache must have been made with (the caller's name for
    /// what made it: a node key, a settings digest).
    pub key: String,
    /// The fields and values the cache must have been made with: one that
    /// differs, or that the cache does not record, is `StaleCache` on it.
    pub settings: Vec<(String, String)>,
}

impl MasterCacheSource {
    fn made(&self, data: &[u8]) -> Result<Made, PixlError> {
        let made = record(crate::decode::jxl::probe_jxl(data)?.pixl.as_deref())?;
        let stale = |field: &str, detail: String| PixlError::StaleCache {
            field: field.to_string(),
            detail,
        };
        if made.engine_version != crate::VERSION {
            return Err(stale(
                "engine",
                format!(
                    "PIXL {} made this cache and this is {}; make it again",
                    made.engine_version,
                    crate::VERSION
                ),
            ));
        }
        let key = digest(&self.key);
        if !made
            .settings
            .iter()
            .any(|(f, d)| f == KEY_FIELD && *d == key)
        {
            return Err(stale(
                "key",
                "the cache was made for another key; make it again".into(),
            ));
        }
        for (field, value) in &self.settings {
            let held = digest(value);
            if !made.settings.iter().any(|(f, d)| f == field && *d == held) {
                return Err(stale(
                    field,
                    format!("the cache was made with another {field}; make it again"),
                ));
            }
        }
        Ok(made)
    }
}

impl Op for MasterCacheSource {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let data = self.source.bytes(cx.resources, "source")?;
        let made = self.made(&data)?;
        Ok(Some(Rect::new(0, 0, made.width, made.height)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let data = self.source.bytes(cx.plan.resources, "source")?;
        let made = self.made(&data)?;
        let mut frame = read_frame(
            &data,
            &made,
            cx.threads.workers(),
            Cap::new(cx.limits, &cx.field),
        )?;
        // The stored samples are linear PixlRGB as they stand (the seam),
        // whatever the original's description in the record says — the
        // record's blocks are the original's, for the egress to carry.
        frame.meta.linear_hdr = true;
        let headroom = frame.meta.peak_nits;
        let mut value = ingest(Decoded::Float(frame), &SourceColour::Embedded, "source", cx)?;
        value.colour.headroom_nits = headroom;
        value.colour.unbounded = headroom.is_some();
        if made
            .settings
            .iter()
            .any(|(f, d)| f == REFERRED_FIELD && *d == digest(referred_name(Referred::Scene)))
        {
            value.colour.referred = Referred::Scene;
        }
        source_value(value, cx)
    }

    fn brings(&self) -> Brings {
        Brings::Whole
    }
}
