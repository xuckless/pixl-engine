//! A prompt segmenter's image embedding: what its encoder made of one frame,
//! kept by the caller for the decoder calls that follow.
//!
//! A prompt segmenter (SAM) splits into an expensive image encoder, run once
//! per frame, and a cheap decoder, run once per prompt. `prompt_embedding`
//! runs the encoder and hands back a [`PromptEmbedding`]; every
//! `segment_prompt` for that frame takes it back with a new box or click.
//! The engine keeps nothing between the calls: the embedding is the
//! caller's object, and [`PromptEmbedding::to_bytes`] /
//! [`PromptEmbedding::from_bytes`] carry it to a disk cache and back.
//!
//! It says what it was made from ([`EmbeddingProvenance`]): the encoder (an
//! ONNX file's SHA-256, or a client's id and version), the frame's size and orientation, the grid the frame was
//! shown on and where the frame sat on it, and each tensor's name and shape.
//! A decoder states which encoder it pairs with, and a decode against an
//! embedding from another is refused.
//!
//! # The bytes (version 2, little-endian)
//!
//! ```text
//! b"PIXLEMB\0"  u32 version = 2  u32 flags (bit 0: a guide follows)
//! u8 the encoder: 0, then [u8; 32] its file's SHA-256; or 1, then a client's
//!     u32 length + UTF-8 id, u32 length + UTF-8 version
//! u32 frame width, u32 frame height
//! u8 orientation (its EXIF value), u8 lens applied (0/1), u8 reserved = 0
//! u32 length + UTF-8: the model space, described
//! u32 grid width, u32 grid height, u32 content x, y, width, height
//! u32 tensor count, then per tensor:
//!     u32 length + UTF-8 name, u32 rank, u32 × rank dims, f32 × Π dims
//! with the guide flag: u16 × (frame width × height), the frame's luminance
//!     (`round(Y × 65535)`); f32 × (content width × height), the grid's
//! [u8; 32] SHA-256 of every byte before it
//! ```
//!
//! [`PromptEmbedding::from_bytes`] refuses, by the field `bytes`, anything
//! that is not exactly that: another magic or version, a length that runs
//! past the end, a zero dimension, a content rectangle off its grid, bytes
//! left over, a checksum that does not match.

use std::fmt;
use std::sync::Arc;

use sha2::Digest;

use super::segment::GridRect;
use super::{ModelIdentity, ModelRan};
use crate::error::PixlError;
use crate::framing::Orientation;

/// What an embedding was made from.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EmbeddingProvenance {
    /// The encoder. A decoder names the one it pairs with the same way.
    pub encoder: ModelIdentity,
    /// The oriented (and lens-corrected) frame: every plane's size.
    pub frame_width: u32,
    /// The frame's height in pixels.
    pub frame_height: u32,
    /// The orientation applied straight after decode.
    pub orientation: Orientation,
    /// Whether a lens correction was applied after it.
    pub lens_applied: bool,
    /// The space the encoder was shown, described.
    pub model_space: String,
    /// The grid the encoder was shown, and where the frame sat on it.
    pub grid_width: u32,
    /// The grid's height in grid pixels.
    pub grid_height: u32,
    /// The part of the grid the frame occupies.
    pub content: GridRect,
    /// The encoder's outputs kept, in order: what the decoder is fed.
    pub tensors: Vec<EmbeddedTensor>,
    /// The frame's luminance is kept for a guided upsample.
    pub guide: bool,
}

/// One tensor of an embedding.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EmbeddedTensor {
    /// The encoder output's name.
    pub name: String,
    /// Its dimensions, outermost first.
    pub shape: Vec<u32>,
}

/// What the call that made an embedding did. Not part of its bytes: an
/// embedding read back from them reports none.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PromptEmbeddingReport {
    /// The encoder that ran.
    pub model: ModelRan,
    /// Samples clipped into `0..=1` on the way to the encoder.
    pub input_clipped: u64,
    /// `InputScale::ImageMax`'s divisor; `None` for `Unit` or a black frame.
    pub input_divisor: Option<f32>,
    /// A grey frame shown as three equal channels.
    pub grey_as_rgb: bool,
    /// Decoding the source, in milliseconds.
    pub decode_ms: u64,
    /// Taking the encoder file's SHA-256; 0 when a session had it already, or
    /// the encoder is a client's.
    pub hash_ms: u64,
    /// Building the session; 0 on a caller's `ModelSession`.
    pub model_load_ms: u64,
    /// On a caller's `ModelSession`, how long the call waited for it.
    pub session_wait_ms: Option<u64>,
    /// Running the encoder, in milliseconds.
    pub model_ms: u64,
}

/// The frame's luminance, kept for a guided upsample.
#[derive(Clone)]
pub(crate) struct EmbeddedGuide {
    /// `frame_width × frame_height`, `round(Y × 65535)`.
    pub full: Vec<u16>,
    /// The grid content's, as the encoder was shown it.
    pub low: Vec<f32>,
}

/// An image embedding: what a prompt segmenter's encoder made of one frame.
/// The caller's object — made by `prompt_embedding` or read back with
/// [`from_bytes`](PromptEmbedding::from_bytes) — handed to every
/// `segment_prompt` for that frame.
pub struct PromptEmbedding {
    provenance: EmbeddingProvenance,
    report: Option<PromptEmbeddingReport>,
    tensors: Vec<Vec<f32>>,
    guide: Option<EmbeddedGuide>,
}

const MAGIC: &[u8; 8] = b"PIXLEMB\0";
const VERSION: u32 = 2;

/// Which encoder follows: a file's digest, or a client's words.
const ENCODER_FILE: u8 = 0;
const ENCODER_CLIENT: u8 = 1;

impl PromptEmbedding {
    /// Its tensors and guide, for the render cache.
    pub(crate) fn bytes(&self) -> usize {
        let tensors: usize = self.tensors.iter().map(|t| t.len() * 4).sum();
        let guide = self.guide.as_ref();
        tensors + guide.map_or(0, |g| g.full.len() * 2 + g.low.len() * 4)
    }

    /// Read an embedding back from [`to_bytes`](PromptEmbedding::to_bytes).
    /// Refused by `bytes` unless they are exactly that format (see the
    /// module); the embedding then reports no call.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Arc<Self>, PixlError> {
        parse(&bytes).map(Arc::new)
    }

    /// What it was made from.
    pub fn provenance(&self) -> EmbeddingProvenance {
        self.provenance.clone()
    }

    /// What the call that made it did; `None` for one read from bytes.
    pub fn report(&self) -> Option<PromptEmbeddingReport> {
        self.report.clone()
    }

    /// The embedding as bytes, for a disk cache: the format the module
    /// states, the same bytes for the same embedding.
    pub fn to_bytes(&self) -> Vec<u8> {
        let p = &self.provenance;
        let mut out = Vec::with_capacity(
            128 + self.tensors.iter().map(|t| t.len() * 4 + 64).sum::<usize>()
                + self
                    .guide
                    .as_ref()
                    .map_or(0, |g| g.full.len() * 2 + g.low.len() * 4),
        );
        out.extend_from_slice(MAGIC);
        put_u32(&mut out, VERSION);
        put_u32(&mut out, u32::from(self.guide.is_some()));
        match &p.encoder {
            ModelIdentity::File { sha256 } => {
                out.push(ENCODER_FILE);
                out.extend_from_slice(&unhex(sha256));
            }
            ModelIdentity::Client { id, version } => {
                out.push(ENCODER_CLIENT);
                put_str(&mut out, id);
                put_str(&mut out, version);
            }
        }
        put_u32(&mut out, p.frame_width);
        put_u32(&mut out, p.frame_height);
        out.push(p.orientation.exif() as u8);
        out.push(u8::from(p.lens_applied));
        out.push(0);
        put_str(&mut out, &p.model_space);
        for v in [
            p.grid_width,
            p.grid_height,
            p.content.x,
            p.content.y,
            p.content.width,
            p.content.height,
        ] {
            put_u32(&mut out, v);
        }
        put_u32(&mut out, p.tensors.len() as u32);
        for (t, data) in p.tensors.iter().zip(&self.tensors) {
            put_str(&mut out, &t.name);
            put_u32(&mut out, t.shape.len() as u32);
            for &d in &t.shape {
                put_u32(&mut out, d);
            }
            for v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        if let Some(g) = &self.guide {
            for v in &g.full {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in &g.low {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let sum = sha2::Sha256::digest(&out);
        out.extend_from_slice(&sum);
        out
    }
}

impl PromptEmbedding {
    /// An embedding as the encoder call made it.
    pub(crate) fn new(
        provenance: EmbeddingProvenance,
        report: PromptEmbeddingReport,
        tensors: Vec<Vec<f32>>,
        guide: Option<EmbeddedGuide>,
    ) -> Self {
        PromptEmbedding {
            provenance,
            report: Some(report),
            tensors,
            guide,
        }
    }

    /// Each tensor's values, in `provenance().tensors` order.
    pub(crate) fn tensors(&self) -> &[Vec<f32>] {
        &self.tensors
    }

    pub(crate) fn guide(&self) -> Option<&EmbeddedGuide> {
        self.guide.as_ref()
    }

    pub(crate) fn provenance_ref(&self) -> &EmbeddingProvenance {
        &self.provenance
    }
}

/// Two embeddings are equal only when they are the same object, as a request
/// holding one compares equal to itself.
impl PartialEq for PromptEmbedding {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl fmt::Debug for PromptEmbedding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PromptEmbedding")
            .field("provenance", &self.provenance)
            .field("report", &self.report)
            .finish_non_exhaustive()
    }
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

/// 64 hex digits to 32 bytes; anything else (which the encoder call never
/// makes) to zeros.
fn unhex(s: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    if s.len() == 64 {
        for (i, o) in out.iter_mut().enumerate() {
            *o = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap_or(0);
        }
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn bad(detail: impl std::fmt::Display) -> PixlError {
    PixlError::invalid("bytes", detail)
}

/// The largest frame an embedding may describe, in pixels. A format
/// bound, like the DNG reader's side cap: with no guide the frame's size
/// is backed by no bytes in the file, yet `segment_prompt` allocates a
/// plane at it — a crafted header claiming 70000×70000 aborted on that
/// allocation instead of refusing here.
const MAX_FRAME_PIXELS: u64 = 1 << 28;

/// The one bound on an embedding's frame, held where one is made and where
/// one is read, so what is written reads back. Refused by `field`.
pub(super) fn check_frame_size(width: u32, height: u32, field: &str) -> Result<(), PixlError> {
    if u64::from(width) * u64::from(height) > MAX_FRAME_PIXELS {
        return Err(PixlError::invalid(
            field,
            format!(
                "a frame of {width}×{height} is larger than any frame an embedding can describe ({MAX_FRAME_PIXELS} pixels)"
            ),
        ));
    }
    Ok(())
}

/// A cursor that never reads past the end.
struct Reader<'a> {
    at: crate::bytes::Cursor<'a>,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], PixlError> {
        let at = self.at.pos();
        self.at.take(n).ok_or_else(|| {
            bad(format!(
                "ends inside {what}: {n} bytes wanted at offset {at}, {} left",
                self.at.remaining()
            ))
        })
    }

    fn u32(&mut self, what: &str) -> Result<u32, PixlError> {
        let at = self.at.pos();
        self.at.u32_le().ok_or_else(|| {
            bad(format!(
                "ends inside {what}: 4 bytes wanted at offset {at}, {} left",
                self.at.remaining()
            ))
        })
    }

    fn u8(&mut self, what: &str) -> Result<u8, PixlError> {
        let at = self.at.pos();
        self.at.u8().ok_or_else(|| {
            bad(format!(
                "ends inside {what}: 1 bytes wanted at offset {at}, {} left",
                self.at.remaining()
            ))
        })
    }

    fn string(&mut self, what: &str) -> Result<String, PixlError> {
        let n = self.u32(what)? as usize;
        let b = self.take(n, what)?;
        String::from_utf8(b.to_vec()).map_err(|_| bad(format!("{what} is not UTF-8")))
    }

    /// `n` values of `size` bytes each, checked to fit before anything is
    /// allocated.
    fn values(&mut self, n: usize, size: usize, what: &str) -> Result<&'a [u8], PixlError> {
        let len = n
            .checked_mul(size)
            .ok_or_else(|| bad(format!("{what} is impossibly large")))?;
        self.take(len, what)
    }
}

fn parse(bytes: &[u8]) -> Result<PromptEmbedding, PixlError> {
    if bytes.len() < MAGIC.len() + 8 + 32 || &bytes[..MAGIC.len()] != MAGIC {
        return Err(bad(
            "not a PIXL prompt embedding (it does not start PIXLEMB)",
        ));
    }
    let (body, sum) = bytes.split_at(bytes.len() - 32);
    let mut r = Reader {
        at: crate::bytes::Cursor::new(body),
    };
    r.take(MAGIC.len(), "the magic")?;
    let version = r.u32("the version")?;
    if version != VERSION {
        return Err(bad(format!(
            "an embedding of format version {version}; this engine reads version {VERSION}"
        )));
    }
    if sha2::Sha256::digest(body).as_slice() != sum {
        return Err(bad(
            "the checksum does not match: the bytes were changed or cut short",
        ));
    }
    let flags = r.u32("the flags")?;
    if flags > 1 {
        return Err(bad(format!("unknown flags {flags:#x}")));
    }
    let encoder = match r.u8("the encoder's kind")? {
        ENCODER_FILE => ModelIdentity::File {
            sha256: hex(r.take(32, "the encoder's digest")?),
        },
        ENCODER_CLIENT => ModelIdentity::Client {
            id: r.string("the encoder's id")?,
            version: r.string("the encoder's version")?,
        },
        kind => return Err(bad(format!("encoder kind {kind} is neither 0 nor 1"))),
    };
    encoder
        .validate("encoder")
        .map_err(|e| bad(format!("the encoder is not one: {e}")))?;
    let frame_width = r.u32("the frame width")?;
    let frame_height = r.u32("the frame height")?;
    let orientation = r.u8("the orientation")?;
    let orientation = Orientation::from_exif(orientation as u16).ok_or_else(|| {
        bad(format!(
            "orientation {orientation} is not an EXIF orientation"
        ))
    })?;
    let lens_applied = match r.u8("the lens flag")? {
        0 => false,
        1 => true,
        v => return Err(bad(format!("lens flag {v} is neither 0 nor 1"))),
    };
    let reserved = r.u8("the reserved byte")?;
    if reserved != 0 {
        return Err(bad(format!("the reserved byte is {reserved}, not 0")));
    }
    let model_space = r.string("the model space")?;
    let mut grid = [0u32; 6];
    for g in &mut grid {
        *g = r.u32("the grid")?;
    }
    let [grid_width, grid_height, cx, cy, cw, ch] = grid;
    let content = GridRect {
        x: cx,
        y: cy,
        width: cw,
        height: ch,
    };
    check_frame_size(frame_width, frame_height, "bytes")?;
    if frame_width == 0
        || frame_height == 0
        || cw == 0
        || ch == 0
        || cx.checked_add(cw).is_none_or(|e| e > grid_width)
        || cy.checked_add(ch).is_none_or(|e| e > grid_height)
    {
        return Err(bad(format!(
            "a frame of {frame_width}×{frame_height} at {content:?} on a {grid_width}×{grid_height} grid is not a frame on its grid"
        )));
    }
    let count = r.u32("the tensor count")? as usize;
    if count == 0 {
        return Err(bad("an embedding of no tensors"));
    }
    let mut tensors = Vec::new();
    let mut data = Vec::new();
    for i in 0..count {
        let what = format!("tensor {i}");
        let name = r.string(&what)?;
        let rank = r.u32(&what)? as usize;
        if rank == 0 || rank > 8 {
            return Err(bad(format!("{what} (`{name}`) has rank {rank}")));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(r.u32(&what)?);
        }
        if shape.contains(&0) {
            return Err(bad(format!("{what} (`{name}`) is shaped {shape:?}")));
        }
        let n = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d as usize))
            .ok_or_else(|| bad(format!("{what} is impossibly large")))?;
        let raw = r.values(n, 4, &what)?;
        let values: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        // A model's tensor holds numbers (Pass 98).
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(bad(format!(
                "{what} (`{name}`) holds {} at index {i}",
                values[i]
            )));
        }
        data.push(values);
        tensors.push(EmbeddedTensor { name, shape });
    }
    let guide = if flags & 1 == 1 {
        let n = frame_width as usize * frame_height as usize;
        let full = r
            .values(n, 2, "the frame's luminance")?
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        let low: Vec<f32> = r
            .values(cw as usize * ch as usize, 4, "the grid's luminance")?
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        if let Some(i) = low.iter().position(|v| !v.is_finite()) {
            return Err(bad(format!(
                "the grid's luminance holds {} at index {i}",
                low[i]
            )));
        }
        Some(EmbeddedGuide { full, low })
    } else {
        None
    };
    if r.at.pos() != body.len() {
        return Err(bad(format!(
            "{} bytes follow the embedding",
            body.len() - r.at.pos()
        )));
    }
    Ok(PromptEmbedding {
        provenance: EmbeddingProvenance {
            encoder,
            frame_width,
            frame_height,
            orientation,
            lens_applied,
            model_space,
            grid_width,
            grid_height,
            content,
            tensors,
            guide: guide.is_some(),
        },
        report: None,
        tensors: data,
        guide,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file() -> ModelIdentity {
        ModelIdentity::File {
            sha256: "ab".repeat(32),
        }
    }

    fn client() -> ModelIdentity {
        ModelIdentity::Client {
            id: "kodiak".into(),
            version: "2β".into(),
        }
    }

    fn small(guide: bool, encoder: ModelIdentity) -> PromptEmbedding {
        PromptEmbedding::new(
            EmbeddingProvenance {
                encoder,
                frame_width: 3,
                frame_height: 2,
                orientation: Orientation::Rotate90,
                lens_applied: true,
                model_space: "sRGB, 0–1".into(),
                grid_width: 4,
                grid_height: 4,
                content: GridRect {
                    x: 0,
                    y: 1,
                    width: 4,
                    height: 2,
                },
                tensors: vec![
                    EmbeddedTensor {
                        name: "a".into(),
                        shape: vec![1, 2, 2],
                    },
                    EmbeddedTensor {
                        name: "β".into(),
                        shape: vec![3],
                    },
                ],
                guide,
            },
            PromptEmbeddingReport {
                model: ModelRan::Client {
                    id: "kodiak".into(),
                    version: "2β".into(),
                },
                input_clipped: 0,
                input_divisor: None,
                grey_as_rgb: false,
                decode_ms: 1,
                hash_ms: 2,
                model_load_ms: 3,
                session_wait_ms: None,
                model_ms: 4,
            },
            vec![vec![1.0, -2.5, 0.0, f32::MAX], vec![0.5, 0.25, -0.0]],
            guide.then(|| EmbeddedGuide {
                full: vec![0, 1, 65535, 7, 8, 9],
                low: vec![0.5; 8],
            }),
        )
    }

    #[test]
    fn bytes_read_back_to_the_same_embedding_and_the_same_bytes() {
        for (guide, encoder) in [(false, file()), (true, file()), (true, client())] {
            let e = small(guide, encoder);
            let bytes = e.to_bytes();
            let back = PromptEmbedding::from_bytes(bytes.clone()).unwrap();
            assert_eq!(back.provenance(), e.provenance());
            assert_eq!(back.report(), None);
            assert_eq!(back.tensors(), e.tensors());
            assert_eq!(
                back.guide().map(|g| (g.full.clone(), g.low.clone())),
                e.guide().map(|g| (g.full.clone(), g.low.clone()))
            );
            assert_eq!(back.to_bytes(), bytes);
        }
    }

    #[test]
    fn a_frame_claimed_larger_than_any_embedding_describes_is_refused() {
        // With no guide the frame size is backed by no bytes, yet a
        // segment allocates a plane at it: 70000² in a few hundred bytes
        // (checksum recomputed — integrity, not authenticity) aborted.
        let e = small(false, file());
        let mut prov = e.provenance().clone();
        prov.frame_width = 70_000;
        prov.frame_height = 70_000;
        let crafted = PromptEmbedding::new(
            prov,
            e.report().unwrap().clone(),
            e.tensors().to_vec(),
            None,
        );
        let refused = PromptEmbedding::from_bytes(crafted.to_bytes());
        assert!(
            matches!(refused, Err(PixlError::InvalidRequest { ref field, .. }) if field == "bytes"),
            "{refused:?}"
        );
    }

    #[test]
    fn anything_but_the_format_is_refused_by_bytes() {
        let bytes = small(true, file()).to_bytes();
        let refused = |b: Vec<u8>| match PromptEmbedding::from_bytes(b) {
            Err(PixlError::InvalidRequest { field, detail }) => {
                assert_eq!(field, "bytes");
                detail
            }
            other => panic!("expected a refusal, got {other:?}"),
        };
        assert!(refused(vec![1, 2, 3]).contains("PIXLEMB"));
        assert!(refused(bytes[..bytes.len() - 1].to_vec()).contains("checksum"));
        let mut flipped = bytes.clone();
        flipped[60] ^= 1;
        assert!(refused(flipped).contains("checksum"));
        let mut version = bytes.clone();
        version[8] = 1;
        assert!(refused(version).contains("version 1"));
        let summed = |mut body: Vec<u8>| {
            let sum = sha2::Sha256::digest(&body);
            body.extend_from_slice(&sum);
            body
        };
        // The encoder is a file's digest or a client's two words, no third.
        let mut kind = bytes[..bytes.len() - 32].to_vec();
        kind[16] = 2;
        assert!(refused(summed(kind)).contains("encoder kind 2"));
        // After the file digest (17..49), the frame's size, orientation and
        // lens flag comes the reserved byte.
        let mut reserved = bytes[..bytes.len() - 32].to_vec();
        assert_eq!(reserved[59], 0);
        reserved[59] = 7;
        assert!(refused(summed(reserved)).contains("reserved byte is 7"));
        // The bound a written embedding is held to as well: 2^28 pixels.
        assert!(check_frame_size(1 << 14, 1 << 14, "inputs").is_ok());
        assert!(matches!(
            check_frame_size((1 << 14) + 1, 1 << 14, "inputs"),
            Err(PixlError::InvalidRequest { ref field, .. }) if field == "inputs"
        ));
        // Well-formed bytes with a wrong length inside, re-summed: the
        // lengths are checked, not just the sum.
        let cut = bytes[..bytes.len() - 32 - 4].to_vec();
        assert!(refused(summed(cut)).contains("ends inside"));
        let mut extra = bytes[..bytes.len() - 32].to_vec();
        extra.push(0);
        assert!(refused(summed(extra)).contains("follow"));
    }
}
