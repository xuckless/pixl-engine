use crate::request::InputFormat;
use thiserror::Error;

/// Every way a PIXL call can fail.
///
/// Each variant carries enough context for the caller to act without re-deriving
/// anything: which field was wrong, which stage failed, what the engine actually
/// saw. PIXL never swallows a failure, never half-honours a request, and never
/// panics across an FFI boundary.
#[derive(Error, Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PixlError {
    /// Reading the source or writing the sink failed.
    #[error("io error on {path}: {detail}")]
    Io {
        /// The path being read or written.
        path: String,
        /// What the operating system said.
        detail: String,
    },

    /// The request itself is not internally valid — fix the named field and retry.
    #[error("invalid request field `{field}`: {detail}")]
    InvalidRequest {
        /// The request field to change, by its path (`grade.layers[0].mask`).
        field: String,
        /// What is wrong with it.
        detail: String,
    },

    /// `request.input` disagrees with what the bytes actually are.
    #[error("declared input format {declared:?} but the data looks like {detected}")]
    FormatMismatch {
        /// The format the request stated.
        declared: InputFormat,
        /// What the bytes look like.
        detected: String,
    },

    /// The source could not be decoded by the decoder the caller named.
    #[error("decode failed ({format:?}): {detail}")]
    Decode {
        /// The decoder that ran.
        format: InputFormat,
        /// Why it failed.
        detail: String,
    },

    /// A combination PIXL will not perform, e.g. resizing a Bayer mosaic.
    #[error("unsupported: {operation} — {detail}")]
    Unsupported {
        /// What was refused.
        operation: String,
        /// Why, and often what to change.
        detail: String,
    },

    /// The encoder exists in the API but is missing from this build of its
    /// backing library (e.g. libheif compiled without an HEVC encoder).
    #[error("encoder `{encoder}` unavailable: {detail}")]
    EncoderUnavailable {
        /// The encoder that is missing.
        encoder: String,
        /// Why this build cannot use it.
        detail: String,
    },

    /// The encoder ran and failed.
    #[error("encode failed ({encoder}): {detail}")]
    Encode {
        /// The encoder that failed.
        encoder: String,
        /// What it reported.
        detail: String,
    },

    /// Metadata the caller asked to preserve could not be read or attached.
    #[error("metadata error ({kind}): {detail}")]
    Metadata {
        /// Which metadata block.
        kind: String,
        /// What went wrong with it.
        detail: String,
    },

    /// A colour transform could not be built or applied. Distinct from
    /// `Metadata`: the profile was not merely absent, it was unusable, so the
    /// pixels could not be placed in a known space. Never downgraded to a
    /// pass-through, because that would emit mislabelled colour.
    #[error("colour error ({operation}): {detail}")]
    Color {
        /// The colour step that failed.
        operation: String,
        /// Why it failed.
        detail: String,
    },

    /// A caller-supplied model or its runtime could not be loaded, did not
    /// have the shape its description states, or failed while running.
    /// `stage` names which of those it was (`load-runtime`, `register …
    /// provider`, `build-session`, `load-model`, `inspect-model`, `run`,
    /// `tile`). A mismatch the caller can fix by changing a field of the
    /// description is an `InvalidRequest` naming that field instead.
    #[error("model failed ({stage}): {detail}")]
    Model {
        /// Which step of loading or running failed.
        stage: String,
        /// What the runtime or PIXL reported.
        detail: String,
    },

    /// A grade operation could not be run: a LUT that was fine on paper but
    /// not on these pixels, a mask that does not fit the geometry. `stage`
    /// names the operation.
    #[error("grade failed ({stage}): {detail}")]
    Grade {
        /// The grade operation that failed.
        stage: String,
        /// Why it failed.
        detail: String,
    },

    /// A named seam that exists in the API but has no implementation yet.
    #[error("not implemented: {feature}")]
    NotImplemented {
        /// What is not implemented.
        feature: String,
    },

    /// The caller cancelled the call through its `CancelToken`. `stage` names
    /// where it stopped (`decode`, `enhance`, `grade`, `colour`, `measure`,
    /// `encode`, `analyze`). Nothing was produced: no file at a
    /// `Sink::Path`, no bytes for `Sink::Bytes`, no partial report.
    #[error("cancelled during {stage}")]
    Cancelled {
        /// Where the call stopped.
        stage: String,
    },

    /// A picture the request would decode or make is larger than the
    /// request's own `limits` admit (Pass 58). `field` names what brought it
    /// in (`source`, `grade.layers[0].mask.components[1].shape.Raster`,
    /// `resize`, …); `pixels` and `side` (its longer side) are the size found
    /// — from a header, before any pixel buffer was allocated — and `limit`
    /// and `max_side` are the caller's bounds, so a host can tell which one
    /// broke. Distinct from `InvalidRequest`: the request is well formed, the
    /// picture is larger than the caller allowed.
    #[error(
        "{field}: {pixels} pixels, {side} on the longer side; the limits allow {limit} pixels and {max_side} a side"
    )]
    TooLarge {
        /// What brought the picture in, by field.
        field: String,
        /// The picture's `width × height`.
        pixels: u64,
        /// The request's `limits.max_pixels`.
        limit: u64,
        /// The picture's longer side in pixels.
        side: u64,
        /// The request's `limits.max_side`.
        max_side: u32,
    },

    /// A render from a master cache (`InputFormat::MasterCache`) that the
    /// cache does not match: `field` names what changed since it was made
    /// (`raw`, `lens`, `enhance`, `framing.orientation`, `pixel.channels`),
    /// or is `engine` when another version of PIXL made it.
    /// Nothing was rendered; make the cache again from the original
    /// (`Encode::MasterCache`) and render from that.
    #[error("the master cache is stale ({field}): {detail}")]
    StaleCache {
        /// What changed since the cache was made, or `engine`.
        field: String,
        /// How it differs.
        detail: String,
    },

    /// A check of the pixels between two stages failed (Pass 98,
    /// `crate::sanity`): a sample was NaN or infinite, an alpha left
    /// `0..=1`, or a buffer's length disagreed with its size. `stage` names
    /// where (`ingest`, `lens`, `retouch`, `look`, `grade`, `framing`,
    /// `resample`, `output sharpen`, `overlays`, `egress`, `enhance[i]`,
    /// `gain map`); `detail` names the op when the stage has several, the
    /// first bad sample's pixel and channel, and how many there were.
    /// Nothing was written. This is PIXL's own failure, not the caller's:
    /// every request field was accepted, and the engine produced a value it
    /// must not hand on.
    #[error("invariant failed after {stage}: {detail}")]
    Invariant {
        /// The stage after which the check failed.
        stage: String,
        /// The op, first bad pixel and channel, and count.
        detail: String,
    },
}

impl PixlError {
    /// Build an `InvalidRequest` from outside the crate. Useful to a caller that
    /// validates its own inputs and wants to report them in the same shape.
    pub fn invalid_public(field: &str, detail: impl std::fmt::Display) -> Self {
        PixlError::invalid(field, detail)
    }

    pub(crate) fn io(path: impl std::fmt::Display, e: impl std::fmt::Display) -> Self {
        PixlError::Io {
            path: path.to_string(),
            detail: e.to_string(),
        }
    }

    pub(crate) fn invalid(field: &str, detail: impl std::fmt::Display) -> Self {
        PixlError::InvalidRequest {
            field: field.to_string(),
            detail: detail.to_string(),
        }
    }

    pub(crate) fn decode(format: InputFormat, detail: impl std::fmt::Display) -> Self {
        PixlError::Decode {
            format,
            detail: detail.to_string(),
        }
    }

    pub(crate) fn unsupported(operation: &str, detail: impl std::fmt::Display) -> Self {
        PixlError::Unsupported {
            operation: operation.to_string(),
            detail: detail.to_string(),
        }
    }

    pub(crate) fn encode(encoder: &str, detail: impl std::fmt::Display) -> Self {
        PixlError::Encode {
            encoder: encoder.to_string(),
            detail: detail.to_string(),
        }
    }

    pub(crate) fn color(operation: &str, detail: impl std::fmt::Display) -> Self {
        PixlError::Color {
            operation: operation.to_string(),
            detail: detail.to_string(),
        }
    }

    pub(crate) fn grade(stage: &str, detail: impl std::fmt::Display) -> Self {
        PixlError::Grade {
            stage: stage.to_string(),
            detail: detail.to_string(),
        }
    }

    pub(crate) fn invariant(stage: &str, detail: impl std::fmt::Display) -> Self {
        PixlError::Invariant {
            stage: stage.to_string(),
            detail: detail.to_string(),
        }
    }

    pub(crate) fn metadata(kind: &str, detail: impl std::fmt::Display) -> Self {
        PixlError::Metadata {
            kind: kind.to_string(),
            detail: detail.to_string(),
        }
    }
}
