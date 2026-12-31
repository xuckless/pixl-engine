//! FLAC (RFC 9639): lossless audio, PIXL's own format for sound.
//!
//! A file holds integers and the graph holds `f32`. Reading divides by the
//! depth's full scale, which is exact to 24 bits (a 32-bit sample rounds
//! once, to `f32`). Writing is stated in full: the depth, the dither, and
//! what becomes of a sample past full scale ([`FlacEncode`]).

mod bits;
mod decode;
mod encode;

pub use decode::{Decoded, Reader, decode};
pub use encode::{Dither, Encoded, FlacEncode, Over, encode};

use crate::AudioError;

/// What a FLAC file says of its sound.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct StreamInfo {
    /// Frames in the shortest and the longest block.
    pub min_block: u16,
    pub max_block: u16,
    pub rate: u32,
    /// `1..=8`.
    pub channels: u8,
    /// `4..=32`.
    pub bits: u8,
    /// Frames in all; `None` when the file does not say.
    pub frames: Option<u64>,
    /// MD5 of the samples; all zero when the file does not say.
    pub md5: [u8; 16],
}

/// A comment the file carries: `TITLE`, `ARTIST` and so on. Names are
/// printable ASCII without `=`, and their case means nothing.
pub type Tag = (String, String);

/// A frame that starts a block, and where that block is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SeekPoint {
    frame: u64,
    /// Bytes past the first block.
    offset: u64,
}

const STREAMINFO: u8 = 0;
const SEEKTABLE: u8 = 3;
const VORBIS_COMMENT: u8 = 4;

fn format_error(detail: impl std::fmt::Display) -> AudioError {
    AudioError::Format {
        format: "FLAC",
        detail: detail.to_string(),
    }
}

/// The bytes the MD5 is taken over: each sample little-endian in as many
/// whole bytes as its depth needs.
struct Signature {
    context: md5::Context,
    bytes: usize,
}

impl Signature {
    fn new(bits: u8) -> Signature {
        Signature {
            context: md5::Context::new(),
            bytes: usize::from(bits).div_ceil(8),
        }
    }

    /// `samples` interleaved.
    fn take(&mut self, samples: &[i32]) {
        let mut run = Vec::with_capacity(samples.len() * self.bytes);
        for s in samples {
            run.extend_from_slice(&s.to_le_bytes()[..self.bytes]);
        }
        self.context.consume(&run);
    }

    fn finish(self) -> [u8; 16] {
        self.context.finalize().0
    }
}

/// The frame header's code for a rate, where it has one.
const RATES: [(u32, u32); 11] = [
    (1, 88_200),
    (2, 176_400),
    (3, 192_000),
    (4, 8_000),
    (5, 16_000),
    (6, 22_050),
    (7, 24_000),
    (8, 32_000),
    (9, 44_100),
    (10, 48_000),
    (11, 96_000),
];

/// The same for a depth.
const DEPTHS: [(u32, u8); 6] = [(1, 8), (2, 12), (4, 16), (5, 20), (6, 24), (7, 32)];

/// Sample `i` as the fixed predictor of `order` says it from the ones before
/// (`i >= order`).
fn fixed(order: usize, s: &[i64], i: usize) -> i64 {
    match order {
        0 => 0,
        1 => s[i - 1],
        2 => 2 * s[i - 1] - s[i - 2],
        3 => 3 * s[i - 1] - 3 * s[i - 2] + s[i - 3],
        _ => 4 * s[i - 1] - 6 * s[i - 2] + 4 * s[i - 3] - s[i - 4],
    }
}
