//! How a Core Graphics image stores its samples, read without Core Graphics:
//! from the numbers a `CGImage` states to straight RGB(A) at 8 or 16 bits.
//! A layout PIXL would have to undo a change for (premultiplied alpha, floats,
//! an extended range) is refused by name, never converted back.

use crate::error::PixlError;
use crate::request::{Depth, InputFormat};

/// What a `CGImage` says of its samples.
#[derive(Debug, Clone, Copy)]
pub(super) struct Stated {
    pub bits_per_component: usize,
    pub bits_per_pixel: usize,
    /// `CGBitmapInfo`: the alpha's place, the byte order and the packing.
    pub info: u32,
    /// The colour space is grey, not RGB.
    pub grey: bool,
}

/// Where one pixel's samples lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    /// Bytes a pixel.
    step: usize,
    samples: Samples,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Samples {
    /// A byte each, at these places; the last is alpha.
    Bytes([usize; 3], Option<usize>),
    /// Two bytes each, at these places, little-endian or big.
    Words([usize; 3], Option<usize>, Endian),
    /// Three times ten bits in a little-endian word, red on top.
    Ten,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

impl Layout {
    pub(super) fn of(s: Stated) -> Result<Layout, PixlError> {
        const FLOAT: u32 = 1 << 8;
        let odd = |what: &str| {
            Err(PixlError::unsupported(
                "the system decoder's samples",
                format!(
                    "ImageIO gave {what} ({} bits a sample, {} a pixel, bitmap info {:#x}), \
                     which PIXL does not take as the file's own",
                    s.bits_per_component, s.bits_per_pixel, s.info
                ),
            ))
        };
        if s.info & FLOAT != 0 {
            return odd("floating-point samples");
        }
        // Where alpha, or an unused sample in its place, stands: after the
        // colours or before them, and whether it means anything.
        let (first, extra, alpha) = match s.info & 0x1F {
            0 => (0, 0, false),
            1 | 2 => return odd("premultiplied alpha"),
            3 => (0, 1, true),
            4 => (1, 1, true),
            5 => (0, 1, false),
            6 => (1, 1, false),
            _ => return odd("an alpha mask"),
        };
        let (order, packing) = (s.info >> 12 & 7, s.info >> 16 & 0xF);
        if (s.bits_per_component, s.bits_per_pixel, packing, order) == (10, 32, 3, 2) && !alpha {
            return Ok(Layout {
                step: 4,
                samples: Samples::Ten,
            });
        }
        if packing != 0 {
            return odd("a packed format");
        }
        let colours = if s.grey { 1 } else { 3 };
        let count = colours + extra;
        let at = |k: usize| first + if s.grey { 0 } else { k };
        let places = [at(0), at(1), at(2)];
        let alpha = alpha.then_some(if first == 1 { 0 } else { colours });
        let (samples, size) = match (s.bits_per_component, order) {
            (8, 0 | 4) => (Samples::Bytes(places, alpha), 1),
            // A little-endian word of four bytes holds them last to first.
            (8, 2) if count == 4 => (
                Samples::Bytes(places.map(|p| 3 - p), alpha.map(|p| 3 - p)),
                1,
            ),
            (16, 1) => (Samples::Words(places, alpha, Endian::Little), 2),
            (16, 0 | 3) => (Samples::Words(places, alpha, Endian::Big), 2),
            _ => return odd("samples in an order it does not name"),
        };
        if s.bits_per_pixel != count * size * 8 {
            return odd("padded pixels");
        }
        Ok(Layout {
            step: count * size,
            samples,
        })
    }

    pub(super) fn depth(self) -> Depth {
        match self.samples {
            Samples::Bytes(..) => Depth::Eight,
            Samples::Words(..) | Samples::Ten => Depth::Sixteen,
        }
    }

    pub(super) fn channels(self) -> u8 {
        match self.samples {
            Samples::Bytes(_, Some(_)) | Samples::Words(_, Some(_), _) => 4,
            Samples::Bytes(_, None) | Samples::Words(_, None, _) | Samples::Ten => 3,
        }
    }

    /// `width × height` pixels of `data`, rows `stride` bytes apart, as
    /// interleaved RGB(A), native-endian at 16 bits. Ten-bit samples stay
    /// right-aligned (`bits` says so).
    pub(super) fn read(
        self,
        data: &[u8],
        stride: usize,
        (width, height): (usize, usize),
    ) -> Result<Vec<u8>, PixlError> {
        let row = width * self.step;
        let whole = stride
            .checked_mul(height.saturating_sub(1))
            .and_then(|n| n.checked_add(row));
        if row > stride || whole.is_none_or(|n| n > data.len()) {
            return Err(PixlError::decode(
                InputFormat::Heif,
                "ImageIO gave fewer samples than the picture has",
            ));
        }
        let size = usize::from(self.channels()) * self.depth().bytes();
        let mut out = Vec::with_capacity(width * height * size);
        for line in data.chunks(stride).take(height) {
            for px in line[..row].chunks_exact(self.step) {
                match self.samples {
                    Samples::Bytes(at, alpha) => {
                        out.extend(at.iter().chain(&alpha).map(|&k| px[k]));
                    }
                    Samples::Words(at, alpha, endian) => {
                        for &k in at.iter().chain(&alpha) {
                            let pair = [px[2 * k], px[2 * k + 1]];
                            let v = match endian {
                                Endian::Little => u16::from_le_bytes(pair),
                                Endian::Big => u16::from_be_bytes(pair),
                            };
                            out.extend_from_slice(&v.to_ne_bytes());
                        }
                    }
                    Samples::Ten => {
                        let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                        for shift in [20, 10, 0] {
                            out.extend_from_slice(&((v >> shift & 0x3FF) as u16).to_ne_bytes());
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// The bits a sample of [`Layout::read`] uses of its depth.
    pub(super) fn bits(self) -> u8 {
        match self.samples {
            Samples::Bytes(..) => 8,
            Samples::Words(..) => 16,
            Samples::Ten => 10,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(bits: (usize, usize), info: u32, grey: bool, px: &[u8]) -> Vec<u8> {
        let l = Layout::of(Stated {
            bits_per_component: bits.0,
            bits_per_pixel: bits.1,
            info,
            grey,
        })
        .unwrap();
        assert_eq!(usize::from(l.bits()), bits.0);
        l.read(px, px.len(), (1, 1)).unwrap()
    }

    #[test]
    fn each_order_reads_as_red_green_blue_and_straight_alpha() {
        let little = 2 << 12;
        assert_eq!(read((8, 24), 0, false, &[1, 2, 3]), [1, 2, 3]);
        assert_eq!(read((8, 32), 5, false, &[1, 2, 3, 9]), [1, 2, 3]);
        assert_eq!(read((8, 32), 3, false, &[1, 2, 3, 9]), [1, 2, 3, 9]);
        // Alpha first in a little-endian word is BGRA in memory.
        assert_eq!(
            read((8, 32), 4 | little, false, &[3, 2, 1, 9]),
            [1, 2, 3, 9]
        );
        assert_eq!(read((8, 8), 0, true, &[7]), [7, 7, 7]);
        let ten = (1023u32 << 20 | 512 << 10 | 1).to_le_bytes();
        let samples = read((10, 32), 6 | little | 3 << 16, false, &ten);
        let words: Vec<u16> = samples
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(words, [1023, 512, 1]);
        for info in [1, 2, 1 << 8 | 3] {
            let s = Stated {
                bits_per_component: 8,
                bits_per_pixel: 32,
                info,
                grey: false,
            };
            assert!(Layout::of(s).is_err(), "{info:#x} is not the file's own");
        }
    }
}
