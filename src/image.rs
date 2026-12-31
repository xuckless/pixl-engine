//! The one in-memory pixel buffer PIXL passes between stages.

use crate::metadata::Meta;
use crate::request::Depth;

/// Interleaved pixels plus whatever metadata came with them.
///
/// 16-bit samples are stored as native-endian `u16` pairs inside `data`;
/// each format boundary converts to whatever byte order it needs.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    /// 1 = grey, 2 = grey+alpha, 3 = RGB, 4 = RGBA.
    pub channels: u8,
    pub depth: Depth,
    pub data: Vec<u8>,
    pub meta: Meta,
}

impl Image {
    /// Bytes one full image buffer of this geometry must occupy.
    pub fn expected_len(&self) -> usize {
        self.width as usize * self.height as usize * self.channels as usize * self.depth.bytes()
    }

    pub fn has_alpha(&self) -> bool {
        self.channels == 2 || self.channels == 4
    }

    /// Reinterpret the buffer as native-endian `u16` samples.
    pub fn as_u16(&self) -> Vec<u16> {
        self.data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes([c[0], c[1]]))
            .collect()
    }
}
