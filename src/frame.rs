//! A picture in a caller's memory, laid out as decoders and encoders lay
//! theirs out: RGB interleaved in any common order, planar or `r210`, grey,
//! or YUV (planar, two-plane or packed). A decoder's frame comes in through a `MemoryFrameRead`
//! node or a `FrameProvider`; an `EncodeFrame` node makes one for an encoder.
//! `docs/guide/bring-your-own-codec.md` names each platform's formats in
//! these terms.
//!
//! Nothing is guessed: the matrix, the range, where the chroma sits, whether
//! the lines are two fields and the colour are stated. Samples are
//! little-endian, but for `r210`'s words.
//!
//! **Fields.** An interlaced frame's lines are two fields, taken in turn.
//! [`Deinterlace::Weave`] takes the lines as they lie; `First` and `Second`
//! keep one field's and make each line of the other the mean of the lines
//! above and below it (the one there is, at an edge), on the encoded values
//! after YUV's matrix. 4:2:0 is refused: its chroma rows lie per field.
//!
//! **YUV to RGB.** `R = Y + 2(1 − Kr)·Cr`, `B = Y + 2(1 − Kb)·Cb`,
//! `G = (Y − Kr·R − Kb·B) / Kg` on the encoded values, held to `0..=1`
//! (codes outside the RGB cube exist in every coded video). Halved chroma is
//! interpolated linearly between the samples at their stated places, the
//! edge samples repeated. **RGB to YUV** is the inverse, rounded once; halved
//! chroma is the mean of two samples when it sits between them and `1 2 1`
//! when it sits on one. Both directions' arithmetic is proved in
//! `proofs/pixlrgb/PixlRGB/Yuv.lean`; a change here changes it there.

use serde::{Deserialize, Serialize};

use crate::color::cms::FrameCodes;
use crate::color::dither::noise;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, SignalRange,
};
use crate::par::{self, Threads};
use crate::request::Dither;

/// The order of an RGB pixel's samples in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RgbOrder {
    /// Red, green, blue.
    Rgb,
    /// Blue, green, red.
    Bgr,
    /// Red, green, blue, alpha.
    Rgba,
    /// Blue, green, red, alpha.
    Bgra,
    /// Alpha, red, green, blue.
    Argb,
    /// Alpha, blue, green, red.
    Abgr,
}

impl RgbOrder {
    /// Where red, green, blue and the fourth sample stand in a pixel.
    fn places(self) -> ([usize; 3], Option<usize>) {
        match self {
            RgbOrder::Rgb => ([0, 1, 2], None),
            RgbOrder::Bgr => ([2, 1, 0], None),
            RgbOrder::Rgba => ([0, 1, 2], Some(3)),
            RgbOrder::Bgra => ([2, 1, 0], Some(3)),
            RgbOrder::Argb => ([1, 2, 3], Some(0)),
            RgbOrder::Abgr => ([3, 2, 1], Some(0)),
        }
    }
}

/// The order of a planar RGB frame's planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PlanarOrder {
    /// Red, green, blue.
    Rgb,
    /// Green, blue, red: FFmpeg's `gbrp`.
    Gbr,
}

/// One of an interlaced frame's two fields, by where its first line lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Field {
    /// Lines 0, 2, 4 and so on.
    Top,
    /// Lines 1, 3, 5 and so on.
    Bottom,
}

/// What is made of an interlaced frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Deinterlace {
    /// The first field's lines; the others interpolated.
    First,
    /// The second field's lines; the others interpolated.
    Second,
    /// Both fields woven: every line as it lies.
    Weave,
}

/// Whether a frame's lines are one picture or two fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FrameFields {
    /// One picture.
    Progressive,
    /// Two fields, line about.
    Interlaced {
        /// The field that is first in time.
        first: Field,
        /// What is made of them.
        deinterlace: Deinterlace,
    },
}

impl FrameFields {
    /// The parity of the lines kept where the others are interpolated.
    fn kept(self) -> Option<usize> {
        match self {
            FrameFields::Progressive => None,
            FrameFields::Interlaced { first, deinterlace } => {
                let first = match first {
                    Field::Top => 0,
                    Field::Bottom => 1,
                };
                match deinterlace {
                    Deinterlace::First => Some(first),
                    Deinterlace::Second => Some(1 - first),
                    Deinterlace::Weave => None,
                }
            }
        }
    }
}

/// How one sample is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FrameSample {
    /// 8-bit unsigned.
    U8,
    /// `bits` (9 to 16) in the low bits of 16: FFmpeg's `yuv420p10le`.
    Low {
        /// Significant bits, 9 to 16; refused by `bits` otherwise.
        bits: u8,
    },
    /// `bits` (9 to 16) in the high bits of 16: P010, Y210, Apple's `x420`.
    High {
        /// Significant bits, 9 to 16; refused by `bits` otherwise.
        bits: u8,
    },
    /// Half floats. RGB only.
    F16,
    /// Floats. RGB only.
    F32,
}

impl FrameSample {
    fn bytes(self) -> usize {
        match self {
            FrameSample::U8 => 1,
            FrameSample::Low { .. } | FrameSample::High { .. } | FrameSample::F16 => 2,
            FrameSample::F32 => 4,
        }
    }

    /// The bits of an integer sample.
    fn bits(self) -> Option<u32> {
        match self {
            FrameSample::U8 => Some(8),
            FrameSample::Low { bits } | FrameSample::High { bits } => Some(u32::from(bits)),
            FrameSample::F16 | FrameSample::F32 => None,
        }
    }

    fn validate(self, field: &str) -> Result<(), PixlError> {
        match self {
            FrameSample::Low { bits } | FrameSample::High { bits } if !(9..=16).contains(&bits) => {
                Err(PixlError::invalid(
                    &format!("{field}.bits"),
                    format!("must be 9 to 16, got {bits}"),
                ))
            }
            FrameSample::U8
            | FrameSample::Low { .. }
            | FrameSample::High { .. }
            | FrameSample::F16
            | FrameSample::F32 => Ok(()),
        }
    }

    /// `[kind, shift, mask]` as the device decodes a code: 0 a byte, 1 sixteen
    /// bits shifted and masked, 2 a half float, 3 a float.
    pub(crate) fn words(self) -> [u32; 3] {
        match self {
            FrameSample::U8 => [0, 0, 0],
            FrameSample::Low { bits } => [1, 0, u32::from(u16::MAX >> (16 - bits))],
            FrameSample::High { bits } => [1, u32::from(16 - bits), u32::from(u16::MAX)],
            FrameSample::F16 => [2, 0, 0],
            FrameSample::F32 => [3, 0, 0],
        }
    }

    /// The code at `at` of `row`.
    #[inline(always)]
    fn code(self, row: &[u8], at: usize) -> f32 {
        let word = || u16::from_le_bytes([row[at], row[at + 1]]);
        match self {
            FrameSample::U8 => f32::from(row[at]),
            FrameSample::Low { bits } => f32::from(word() & (u16::MAX >> (16 - bits))),
            FrameSample::High { bits } => f32::from(word() >> (16 - bits)),
            FrameSample::F16 => half::f16::from_bits(word()).to_f32(),
            FrameSample::F32 => {
                f32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]])
            }
        }
    }

    /// Store `code`, a whole number for an integer sample.
    fn store(self, row: &mut [u8], at: usize, code: f32) {
        let mut word = |v: u16| row[at..at + 2].copy_from_slice(&v.to_le_bytes());
        match self {
            FrameSample::U8 => row[at] = code as u8,
            FrameSample::Low { .. } => word(code as u16),
            FrameSample::High { bits } => word((code as u16) << (16 - bits)),
            FrameSample::F16 => word(half::f16::from_f32(code).to_bits()),
            FrameSample::F32 => row[at..at + 4].copy_from_slice(&code.to_le_bytes()),
        }
    }
}

/// Where a chroma sample sits across a row at half width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RowSiting {
    /// On the left one of its two luma samples: video.
    Left,
    /// Half way between them: JPEG.
    Middle,
}

/// Where a 4:2:0 chroma sample sits among its four luma samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FrameSiting {
    /// On the left column, between the rows: H.264 and most HEVC (H.273's 0).
    Left,
    /// On the upper left sample: HDR and UHD broadcast (H.273's 2).
    TopLeft,
    /// In the middle of the four: JPEG and MPEG-1 (H.273's 1).
    Centre,
}

/// How far chroma is halved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FrameChroma {
    /// 4:4:4: a sample for every pixel.
    Yuv444,
    /// 4:2:2: half as many across.
    Yuv422 {
        /// Where each chroma sample sits across its row.
        siting: RowSiting,
    },
    /// 4:2:0: half as many across and down. An odd side rounds up.
    Yuv420 {
        /// Where each chroma sample sits among its four luma samples.
        siting: FrameSiting,
    },
}

/// The luma weights YUV was made with (H.273's matrix coefficients).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum YuvMatrix {
    /// SD video and JPEG (5 and 6): 0.299, 0.114.
    Bt601,
    /// HD video (1): 0.2126, 0.0722.
    Bt709,
    /// UHD and HDR video, non-constant luminance (9): 0.2627, 0.0593.
    Bt2020,
}

impl YuvMatrix {
    /// `(Kr, Kb)`.
    fn weights(self) -> (f32, f32) {
        match self {
            YuvMatrix::Bt601 => (0.299, 0.114),
            YuvMatrix::Bt709 => (0.2126, 0.0722),
            YuvMatrix::Bt2020 => (0.2627, 0.0593),
        }
    }
}

/// How Y, Cb and Cr share the memory. Alpha, when stated, is a last plane of
/// its own, but for `Uyva`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum YuvPlanes {
    /// Y, Cb, Cr: I420, `yuv422p10le`.
    Planar {
        /// How far chroma is halved.
        chroma: FrameChroma,
    },
    /// Y, then Cb and Cr in turn: NV12, NV16, P010.
    CbCr {
        /// How far chroma is halved.
        chroma: FrameChroma,
    },
    /// Y, then Cr and Cb in turn: NV21.
    CrCb {
        /// How far chroma is halved.
        chroma: FrameChroma,
    },
    /// One plane of Y Cb Y Cr, 4:2:2: YUY2, Y210.
    Yuyv {
        /// Where the chroma sits across the row.
        siting: RowSiting,
    },
    /// One plane of Cb Y Cr Y, 4:2:2: UYVY.
    Uyvy {
        /// Where the chroma sits across the row.
        siting: RowSiting,
    },
    /// One plane of Cb Y Cr A, 4:4:4: Y416.
    Uyva,
    /// One plane of 4:4:4 in 10 bits, a little-endian word a pixel: Cb from
    /// bit 0, Y from 10, Cr from 20 and two bits of alpha from 30. Y410. Its
    /// sample is `Low { bits: 10 }`.
    Y410,
    /// One plane of 4:2:2 in 10 bits, six pixels to 16 bytes: v210. Its
    /// sample is `Low { bits: 10 }`.
    V210 {
        /// Where the chroma sits across the row.
        siting: RowSiting,
    },
}

impl YuvPlanes {
    fn chroma(self) -> FrameChroma {
        match self {
            YuvPlanes::Planar { chroma }
            | YuvPlanes::CbCr { chroma }
            | YuvPlanes::CrCb { chroma } => chroma,
            YuvPlanes::Yuyv { siting }
            | YuvPlanes::Uyvy { siting }
            | YuvPlanes::V210 { siting } => FrameChroma::Yuv422 { siting },
            YuvPlanes::Uyva | YuvPlanes::Y410 => FrameChroma::Yuv444,
        }
    }
}

/// What the memory holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FrameLayout {
    /// One plane of RGB pixels. With `alpha: None` a fourth sample is not
    /// read, and is written as the most it holds.
    Rgb {
        /// The order of the samples of a pixel.
        order: RgbOrder,
        /// How each sample is stored.
        sample: FrameSample,
        /// Which codes stand for black and white.
        range: SignalRange,
        /// Whether there is alpha, and how it relates to the colour.
        alpha: PixelAlpha,
    },
    /// RGB in a plane each, in `order`, then alpha's where there is one.
    Planar {
        /// The order of the colour planes.
        order: PlanarOrder,
        /// How each sample is stored.
        sample: FrameSample,
        /// Which codes stand for black and white.
        range: SignalRange,
        /// Whether there is a fourth plane of alpha, and how it relates to
        /// the colour.
        alpha: PixelAlpha,
    },
    /// One plane of 10-bit RGB, a big-endian word a pixel: two bits unused,
    /// then red, green and blue. `r210`.
    R210 {
        /// Which codes stand for black and white.
        range: SignalRange,
    },
    /// One plane of grey.
    Grey {
        /// How each sample is stored.
        sample: FrameSample,
        /// Which codes stand for black and white.
        range: SignalRange,
    },
    /// Luma and chroma; integers only. Alpha is full range.
    Yuv {
        /// How the planes are arranged.
        planes: YuvPlanes,
        /// How each sample is stored.
        sample: FrameSample,
        /// Which codes stand for black and white.
        range: SignalRange,
        /// The luma weights the Y, Cb and Cr were made with.
        matrix: YuvMatrix,
        /// Whether there is alpha, and how it relates to the colour.
        alpha: PixelAlpha,
    },
}

/// Where a plane begins in the frame's bytes, and how far its rows are apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneAt {
    /// Bytes from the start.
    pub offset: u64,
    /// Bytes from one row to the next: at least a row. What pads it is not
    /// read.
    pub stride: u64,
}

/// The bytes a plane's rows hold, and how many rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PlaneSize {
    /// Bytes of one row, without padding.
    pub row_bytes: u64,
    /// Number of rows.
    pub rows: u64,
}

/// A frame in memory: its size, its layout, where its planes are and what its
/// colour is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MemoryFrame {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// What the memory holds.
    pub layout: FrameLayout,
    /// In the layout's order.
    pub planes: Vec<PlaneAt>,
    /// Whether the lines are two fields, and what is made of them.
    pub fields: FrameFields,
    /// The space the RGB values are encoded in, YUV's after the matrix. SDR
    /// video is `Rec709`.
    pub colour: PixelColour,
}

/// One component's samples: its plane, its first sample's place in a row (in
/// samples) and the samples from one to the next.
#[derive(Clone, Copy)]
struct Component {
    plane: usize,
    first: usize,
    step: usize,
}

/// A packing whose codes are not whole samples: groups of `bytes` bytes, each
/// holding `pixels` pixels.
pub(crate) struct Packed {
    /// As `frame_unpack` and `frame_pack` know it (0 is none).
    kind: u32,
    bytes: usize,
    pixels: usize,
    /// Where each sample of a group lies, in turn: word, shift, bits. A code
    /// of fewer than ten bits is scaled to ten.
    at: &'static [(usize, u32, u32)],
    big_endian: bool,
    /// A packed row is `.1` bytes to every `.0` pixels.
    row: (u64, u64),
}

/// v210: Cb Y Cr Y Cb Y … three to a word; rows of 128 bytes to 48 pixels.
static V210: Packed = Packed {
    kind: 1,
    bytes: 16,
    pixels: 6,
    at: &[
        (0, 0, 10),
        (0, 10, 10),
        (0, 20, 10),
        (1, 0, 10),
        (1, 10, 10),
        (1, 20, 10),
        (2, 0, 10),
        (2, 10, 10),
        (2, 20, 10),
        (3, 0, 10),
        (3, 10, 10),
        (3, 20, 10),
    ],
    big_endian: false,
    row: (48, 128),
};

/// Y410: Cb, Y, Cr and alpha.
static Y410: Packed = Packed {
    kind: 2,
    bytes: 4,
    pixels: 1,
    at: &[(0, 0, 10), (0, 10, 10), (0, 20, 10), (0, 30, 2)],
    big_endian: false,
    row: (1, 4),
};

/// `r210`: red, green and blue; rows of 256 bytes to 64 pixels.
static R210: Packed = Packed {
    kind: 3,
    bytes: 4,
    pixels: 1,
    at: &[(0, 20, 10), (0, 10, 10), (0, 0, 10)],
    big_endian: true,
    row: (64, 256),
};

impl Packed {
    /// A row as ten-bit codes in 16-bit samples, in `at`'s order.
    fn unpack(&self, row: &[u8]) -> Vec<u8> {
        row.chunks_exact(self.bytes)
            .flat_map(|group| {
                self.at.iter().flat_map(|&(word, shift, bits)| {
                    let at = 4 * word;
                    let w = [group[at], group[at + 1], group[at + 2], group[at + 3]];
                    let w = match self.big_endian {
                        true => u32::from_be_bytes(w),
                        false => u32::from_le_bytes(w),
                    };
                    let top = (1u32 << bits) - 1;
                    ((((w >> shift) & top) * (1023 / top)) as u16).to_le_bytes()
                })
            })
            .collect()
    }

    /// `unpack`'s samples back into `row`, each rounded to its bits.
    fn pack(&self, samples: &[u8], row: &mut [u8]) {
        for (group, codes) in row
            .chunks_exact_mut(self.bytes)
            .zip(samples.chunks(2 * self.at.len()))
        {
            let mut words = [0u32; 4];
            for (&(word, shift, bits), s) in self.at.iter().zip(codes.as_chunks::<2>().0) {
                let step = 1023 / ((1u32 << bits) - 1);
                let code = u32::from(u16::from_le_bytes([s[0], s[1]]));
                words[word] |= ((code + step / 2) / step) << shift;
            }
            for (out, w) in group.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                out.copy_from_slice(&match self.big_endian {
                    true => w.to_be_bytes(),
                    false => w.to_le_bytes(),
                });
            }
        }
    }
}

/// The lines line `y` of `h` is the mean of, the lines of parity `kept` being
/// their own.
fn field_lines(y: usize, h: usize, kept: usize) -> (usize, usize) {
    if y % 2 == kept {
        return (y, y);
    }
    let above = if y > 0 { y - 1 } else { y + 1 };
    let below = if y + 1 < h { y + 1 } else { y - 1 };
    (above, below)
}

/// Lines `y0..y0 + count` of `h`, their other field's interpolated where one
/// field is `kept`. `made` holds the lines from `top`, those about them among
/// them; with no field kept it is the lines asked and is handed back.
fn deinterlaced(
    made: Vec<f32>,
    (width, h): (usize, usize),
    top: usize,
    (y0, count): (usize, usize),
    kept: Option<usize>,
    threads: &Threads,
) -> Vec<f32> {
    let Some(kept) = kept else {
        return made;
    };
    rows(
        (width, count),
        threads,
        || (),
        |i, line: &mut [f32], ()| {
            let (above, below) = field_lines(y0 + i, h, kept);
            let pairs = made[(above - top) * width..][..width]
                .iter()
                .zip(&made[(below - top) * width..][..width]);
            for (o, (a, b)) in line.iter_mut().zip(pairs) {
                *o = (a + b) * 0.5;
            }
        },
    )
}

impl FrameLayout {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        let refuse =
            |name: &str, why: &str| Err(PixlError::invalid(&format!("{field}.{name}"), why));
        let (sample, range) = match *self {
            FrameLayout::Rgb {
                order,
                sample,
                range,
                alpha,
            } => {
                if alpha != PixelAlpha::None && order.places().1.is_none() {
                    return refuse("alpha", "this order has no fourth sample to be alpha");
                }
                (sample, range)
            }
            FrameLayout::Grey { sample, range } | FrameLayout::Planar { sample, range, .. } => {
                (sample, range)
            }
            FrameLayout::R210 { range } => (self.sample(), range),
            FrameLayout::Yuv {
                planes,
                sample,
                range,
                alpha,
                ..
            } => {
                if sample.bits().is_none() {
                    return refuse("sample", "YUV is read and written in integers");
                }
                match planes {
                    YuvPlanes::V210 { .. } | YuvPlanes::Y410
                        if sample != (FrameSample::Low { bits: 10 }) =>
                    {
                        return refuse("sample", "v210 and Y410 hold Low { bits: 10 }");
                    }
                    YuvPlanes::V210 { .. } | YuvPlanes::Yuyv { .. } | YuvPlanes::Uyvy { .. }
                        if alpha != PixelAlpha::None =>
                    {
                        return refuse("alpha", "this packing has no alpha");
                    }
                    YuvPlanes::Planar { .. }
                    | YuvPlanes::CbCr { .. }
                    | YuvPlanes::CrCb { .. }
                    | YuvPlanes::Yuyv { .. }
                    | YuvPlanes::Uyvy { .. }
                    | YuvPlanes::Uyva
                    | YuvPlanes::Y410
                    | YuvPlanes::V210 { .. } => {}
                }
                (sample, range)
            }
        };
        sample.validate(&format!("{field}.sample"))?;
        if range == SignalRange::Limited && sample.bits().is_none() {
            return refuse("range", "float samples have no video range — state Full");
        }
        Ok(())
    }

    pub(crate) fn alpha(&self) -> PixelAlpha {
        match self {
            FrameLayout::Rgb { alpha, .. }
            | FrameLayout::Planar { alpha, .. }
            | FrameLayout::Yuv { alpha, .. } => *alpha,
            FrameLayout::Grey { .. } | FrameLayout::R210 { .. } => PixelAlpha::None,
        }
    }

    /// How each sample is stored; `r210`'s are ten bits.
    pub fn sample(&self) -> FrameSample {
        match *self {
            FrameLayout::Rgb { sample, .. }
            | FrameLayout::Planar { sample, .. }
            | FrameLayout::Grey { sample, .. }
            | FrameLayout::Yuv { sample, .. } => sample,
            FrameLayout::R210 { .. } => FrameSample::Low { bits: 10 },
        }
    }

    /// The layout's packing, where its codes are not whole samples.
    fn packing_of_bits(&self) -> Option<&'static Packed> {
        match self {
            FrameLayout::R210 { .. } => Some(&R210),
            FrameLayout::Yuv { planes, .. } => match planes {
                YuvPlanes::V210 { .. } => Some(&V210),
                YuvPlanes::Y410 => Some(&Y410),
                YuvPlanes::Planar { .. }
                | YuvPlanes::CbCr { .. }
                | YuvPlanes::CrCb { .. }
                | YuvPlanes::Yuyv { .. }
                | YuvPlanes::Uyvy { .. }
                | YuvPlanes::Uyva => None,
            },
            FrameLayout::Rgb { .. } | FrameLayout::Planar { .. } | FrameLayout::Grey { .. } => None,
        }
    }

    /// The planes a `width × height` frame has, in order, without padding.
    pub fn plane_sizes(&self, width: u32, height: u32) -> Vec<PlaneSize> {
        let (w, h) = (u64::from(width), u64::from(height));
        let plane = |samples: u64, sample: FrameSample, rows: u64| PlaneSize {
            row_bytes: samples * sample.bytes() as u64,
            rows,
        };
        match *self {
            FrameLayout::Rgb { order, sample, .. } => {
                vec![plane(
                    w * if order.places().1.is_some() { 4 } else { 3 },
                    sample,
                    h,
                )]
            }
            FrameLayout::Grey { sample, .. } => vec![plane(w, sample, h)],
            FrameLayout::Planar { sample, alpha, .. } => {
                let planes = if alpha == PixelAlpha::None { 3 } else { 4 };
                vec![plane(w, sample, h); planes]
            }
            FrameLayout::R210 { .. } => vec![PlaneSize {
                row_bytes: 4 * w,
                rows: h,
            }],
            FrameLayout::Yuv {
                planes,
                sample,
                alpha,
                ..
            } => {
                let (cw, ch) = chroma_size(planes.chroma(), w, h);
                let mut all = match planes {
                    YuvPlanes::Planar { .. } => vec![
                        plane(w, sample, h),
                        plane(cw, sample, ch),
                        plane(cw, sample, ch),
                    ],
                    YuvPlanes::CbCr { .. } | YuvPlanes::CrCb { .. } => {
                        vec![plane(w, sample, h), plane(2 * cw, sample, ch)]
                    }
                    YuvPlanes::Yuyv { .. } | YuvPlanes::Uyvy { .. } | YuvPlanes::Uyva => {
                        return vec![plane(4 * cw, sample, h)];
                    }
                    YuvPlanes::Y410 => {
                        return vec![PlaneSize {
                            row_bytes: 4 * w,
                            rows: h,
                        }];
                    }
                    YuvPlanes::V210 { .. } => {
                        return vec![PlaneSize {
                            row_bytes: w.div_ceil(V210.pixels as u64) * V210.bytes as u64,
                            rows: h,
                        }];
                    }
                };
                if alpha != PixelAlpha::None {
                    all.push(plane(w, sample, h));
                }
                all
            }
        }
    }

    /// The planes one after another with no padding between rows (v210's rows
    /// at its own 128-byte step, `r210`'s at 256), and the bytes they take:
    /// how `EncodeFrame` writes a frame.
    pub fn packed(&self, width: u32, height: u32) -> (Vec<PlaneAt>, u64) {
        let packed = self.packing_of_bits();
        let mut end = 0;
        let planes = self
            .plane_sizes(width, height)
            .into_iter()
            .map(|p| {
                let stride = match packed {
                    Some(k) => u64::from(width).div_ceil(k.row.0) * k.row.1,
                    None => p.row_bytes,
                };
                let at = PlaneAt {
                    offset: end,
                    stride,
                };
                end += stride * p.rows;
                at
            })
            .collect();
        (planes, end)
    }

    /// Y, Cb, Cr (or R, G, B; or grey) and alpha.
    fn components(&self) -> (Vec<Component>, Option<Component>) {
        let at = |plane, first, step| Component { plane, first, step };
        match *self {
            FrameLayout::Rgb { order, .. } => {
                let (rgb, fourth) = order.places();
                let step = if fourth.is_some() { 4 } else { 3 };
                (
                    rgb.iter().map(|&i| at(0, i, step)).collect(),
                    fourth.map(|i| at(0, i, step)),
                )
            }
            FrameLayout::Grey { .. } => (vec![at(0, 0, 1)], None),
            FrameLayout::Planar { order, alpha, .. } => {
                let planes = match order {
                    PlanarOrder::Rgb => [0, 1, 2],
                    PlanarOrder::Gbr => [2, 0, 1],
                };
                (
                    planes.iter().map(|&p| at(p, 0, 1)).collect(),
                    (alpha != PixelAlpha::None).then_some(at(3, 0, 1)),
                )
            }
            FrameLayout::R210 { .. } => (vec![at(0, 0, 3), at(0, 1, 3), at(0, 2, 3)], None),
            FrameLayout::Yuv { planes, alpha, .. } => {
                let (ycc, a) = match planes {
                    YuvPlanes::Planar { .. } => {
                        ([at(0, 0, 1), at(1, 0, 1), at(2, 0, 1)], at(3, 0, 1))
                    }
                    YuvPlanes::CbCr { .. } => {
                        ([at(0, 0, 1), at(1, 0, 2), at(1, 1, 2)], at(2, 0, 1))
                    }
                    YuvPlanes::CrCb { .. } => {
                        ([at(0, 0, 1), at(1, 1, 2), at(1, 0, 2)], at(2, 0, 1))
                    }
                    YuvPlanes::Yuyv { .. } => {
                        ([at(0, 0, 2), at(0, 1, 4), at(0, 3, 4)], at(0, 0, 0))
                    }
                    YuvPlanes::Uyvy { .. } | YuvPlanes::V210 { .. } => {
                        ([at(0, 1, 2), at(0, 0, 4), at(0, 2, 4)], at(0, 0, 0))
                    }
                    YuvPlanes::Uyva | YuvPlanes::Y410 => {
                        ([at(0, 1, 4), at(0, 0, 4), at(0, 2, 4)], at(0, 3, 4))
                    }
                };
                // A packing with a place for alpha writes it, stated or not.
                let fourth = alpha != PixelAlpha::None
                    || matches!(planes, YuvPlanes::Uyva | YuvPlanes::Y410);
                (ycc.to_vec(), fourth.then_some(a))
            }
        }
    }
}

/// Chroma's columns and rows for a `w × h` picture.
fn chroma_size(chroma: FrameChroma, w: u64, h: u64) -> (u64, u64) {
    match chroma {
        FrameChroma::Yuv444 => (w, h),
        FrameChroma::Yuv422 { .. } => (w.div_ceil(2), h),
        FrameChroma::Yuv420 { .. } => (w.div_ceil(2), h.div_ceil(2)),
    }
}

/// What a halved side does: whether the sample sits on the first of its two.
fn halved(chroma: FrameChroma) -> [Option<bool>; 2] {
    match chroma {
        FrameChroma::Yuv444 => [None, None],
        FrameChroma::Yuv422 { siting } => [Some(siting == RowSiting::Left), None],
        FrameChroma::Yuv420 { siting } => match siting {
            FrameSiting::Left => [Some(true), Some(false)],
            FrameSiting::TopLeft => [Some(true), Some(true)],
            FrameSiting::Centre => [Some(false), Some(false)],
        },
    }
}

/// The two chroma samples about luma position `i` and the second's weight.
fn between(i: usize, n: usize, side: Option<bool>) -> (usize, usize, f32) {
    let at = match side {
        None => return (i, i, 0.0),
        Some(true) => i as f32 / 2.0,
        Some(false) => i as f32 / 2.0 - 0.25,
    };
    let low = at.floor();
    let hold = |v: f32| (v.max(0.0) as usize).min(n - 1);
    (hold(low), hold(low + 1.0), at - low)
}

/// The luma samples a chroma sample `i` is the mean of, with their weights.
fn about(i: usize, n: usize, side: Option<bool>) -> [(usize, f32); 3] {
    let hold = |v: usize| v.min(n - 1);
    match side {
        None => [(i, 1.0), (i, 0.0), (i, 0.0)],
        Some(false) => [(hold(2 * i), 0.5), (hold(2 * i + 1), 0.5), (0, 0.0)],
        Some(true) => [
            ((2 * i).saturating_sub(1), 0.25),
            (hold(2 * i), 0.5),
            (hold(2 * i + 1), 0.25),
        ],
    }
}

/// `value = (code − zero) / span`.
#[derive(Clone, Copy)]
pub(crate) struct Scale {
    zero: f32,
    span: f32,
    /// The highest code.
    top: f32,
}

impl Scale {
    pub(crate) fn of(sample: FrameSample, range: SignalRange, chroma: bool) -> Scale {
        let Some(bits) = sample.bits() else {
            return Scale {
                zero: 0.0,
                span: 1.0,
                top: f32::INFINITY,
            };
        };
        let k = (1u32 << (bits - 8)) as f32;
        let top = ((1u32 << bits) - 1) as f32;
        let (zero, span) = match (range, chroma) {
            (SignalRange::Full, false) => (0.0, top),
            (SignalRange::Full, true) => (128.0 * k, top),
            (SignalRange::Limited, false) => (16.0 * k, 219.0 * k),
            (SignalRange::Limited, true) => (128.0 * k, 224.0 * k),
        };
        Scale { zero, span, top }
    }

    fn value(self, code: f32) -> f32 {
        (code - self.zero) / self.span
    }

    /// The code of `value`, `noise` steps added before the rounding. A float
    /// sample is its own code.
    pub(crate) fn code(self, value: f32, noise: f32) -> f32 {
        if self.top.is_infinite() {
            return value;
        }
        (value * self.span + self.zero + noise)
            .round()
            .clamp(0.0, self.top)
    }
}

impl MemoryFrame {
    /// Refused by the field: a side of 0, a layout that cannot be, a missing
    /// plane, a stride below a row, a plane past the end of `len` bytes, and
    /// of an interlaced frame a height below 2 or 4:2:0.
    pub(crate) fn validate(&self, field: &str, len: Option<u64>) -> Result<(), PixlError> {
        self.layout.validate(&format!("{field}.layout"))?;
        for (name, side) in [("width", self.width), ("height", self.height)] {
            if side == 0 {
                return Err(PixlError::invalid(&format!("{field}.{name}"), "is 0"));
            }
        }
        match self.fields {
            FrameFields::Progressive => {}
            FrameFields::Interlaced { .. } => {
                if self.height < 2 {
                    return Err(PixlError::invalid(
                        &format!("{field}.height"),
                        "an interlaced frame has a line of each field",
                    ));
                }
                if let FrameLayout::Yuv { planes, .. } = self.layout
                    && matches!(planes.chroma(), FrameChroma::Yuv420 { .. })
                {
                    return Err(PixlError::invalid(
                        &format!("{field}.fields"),
                        "4:2:0's chroma rows lie per field, which PIXL does not place — state 4:2:2 or 4:4:4",
                    ));
                }
            }
        }
        let sizes = self.layout.plane_sizes(self.width, self.height);
        if sizes.len() != self.planes.len() {
            return Err(PixlError::invalid(
                &format!("{field}.planes"),
                format!(
                    "this layout has {} planes, {} are stated",
                    sizes.len(),
                    self.planes.len()
                ),
            ));
        }
        for (i, (at, size)) in self.planes.iter().zip(&sizes).enumerate() {
            if at.stride < size.row_bytes {
                return Err(PixlError::invalid(
                    &format!("{field}.planes[{i}].stride"),
                    format!("is {}, and a row holds {} bytes", at.stride, size.row_bytes),
                ));
            }
            let end = at
                .stride
                .checked_mul(size.rows - 1)
                .and_then(|n| n.checked_add(size.row_bytes))
                .and_then(|n| n.checked_add(at.offset));
            if len.is_some_and(|len| end.is_none_or(|end| end > len)) {
                return Err(PixlError::invalid(
                    &format!("{field}.planes[{i}]"),
                    format!(
                        "reaches past the end of the frame's {} bytes",
                        len.unwrap_or(0)
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The samples `bytes` holds of the frame's pixels in `window`, with
    /// what is left to undo of them: those of the whole frame, cut. The frame
    /// is validated against `bytes`.
    pub(crate) fn read(
        &self,
        bytes: &[u8],
        window: MaskBounds,
        threads: &Threads,
    ) -> (CallerPixels, SignalRange) {
        // One arm a kind of sample, so each load is made for its own.
        match self.layout.sample() {
            FrameSample::U8 => self.read_as(
                bytes,
                window,
                |row, at| FrameSample::U8.code(row, at),
                threads,
            ),
            FrameSample::Low { bits } => self.read_as(
                bytes,
                window,
                move |row, at| FrameSample::Low { bits }.code(row, at),
                threads,
            ),
            FrameSample::High { bits } => self.read_as(
                bytes,
                window,
                move |row, at| FrameSample::High { bits }.code(row, at),
                threads,
            ),
            FrameSample::F16 => self.read_as(
                bytes,
                window,
                |row, at| FrameSample::F16.code(row, at),
                threads,
            ),
            FrameSample::F32 => self.read_as(
                bytes,
                window,
                |row, at| FrameSample::F32.code(row, at),
                threads,
            ),
        }
    }

    /// [`MemoryFrame::read`], `load` being the code at a byte of a row.
    fn read_as(
        &self,
        bytes: &[u8],
        window: MaskBounds,
        load: impl Fn(&[u8], usize) -> f32 + Sync,
        threads: &Threads,
    ) -> (CallerPixels, SignalRange) {
        let sizes = self.layout.plane_sizes(self.width, self.height);
        let stored = |plane: usize, y: usize| -> &[u8] {
            let at = self.planes[plane];
            let from = (at.offset + at.stride * y as u64) as usize;
            &bytes[from..from + sizes[plane].row_bytes as usize]
        };
        // A packed layout is one plane: its line `y` as whole samples.
        let packed = self.layout.packing_of_bits();
        let unpacked = |y: usize| packed.map(|k| k.unpack(stored(0, y)));
        let kept = self.fields.kept();
        let (colour, fourth) = self.layout.components();
        let fourth = fourth.filter(|_| self.layout.alpha() != PixelAlpha::None);
        let parts: Vec<Component> = colour.iter().copied().chain(fourth).collect();
        let (w, h, n) = (self.width as usize, self.height as usize, parts.len());
        let [x0, y0, across_asked, down_asked] =
            [window.x, window.y, window.width, window.height].map(|v| v as usize);
        // An interpolated line is made of the lines about it too.
        let (top, bottom) = match kept {
            None => (y0, y0 + down_asked),
            Some(_) => (y0.saturating_sub(1), (y0 + down_asked + 1).min(h)),
        };
        let shape = (across_asked * n, bottom - top);
        let sample = self.layout.sample();
        let size = sample.bytes();
        // Component `c`'s code at `x` of its row.
        let code = |row: &[u8], c: Component, x: usize| load(row, (c.first + x * c.step) * size);
        let (samples, range) = match self.layout {
            FrameLayout::Rgb { range, .. }
            | FrameLayout::Planar { range, .. }
            | FrameLayout::R210 { range }
            | FrameLayout::Grey { range, .. } => {
                // A line interpolated is a mean, which is not rounded to a code.
                match sample.bits().filter(|_| kept.is_none()) {
                    Some(8) => (
                        PixelSamples::U8(rows(
                            shape,
                            threads,
                            || (),
                            |i, line, ()| {
                                let whole = unpacked(top + i);
                                for (c, part) in parts.iter().enumerate() {
                                    let row = whole
                                        .as_deref()
                                        .unwrap_or_else(|| stored(part.plane, top + i));
                                    for (x, o) in (x0..).zip(line[c..].iter_mut().step_by(n)) {
                                        *o = code(row, *part, x) as u8;
                                    }
                                }
                            },
                        )),
                        range,
                    ),
                    Some(16) => (
                        PixelSamples::U16(rows(
                            shape,
                            threads,
                            || (),
                            |i, line, ()| {
                                let whole = unpacked(top + i);
                                for (c, part) in parts.iter().enumerate() {
                                    let row = whole
                                        .as_deref()
                                        .unwrap_or_else(|| stored(part.plane, top + i));
                                    for (x, o) in (x0..).zip(line[c..].iter_mut().step_by(n)) {
                                        *o = code(row, *part, x) as u16;
                                    }
                                }
                            },
                        )),
                        range,
                    ),
                    Some(_) | None => {
                        let scale = Scale::of(sample, range, false);
                        let alpha = Scale::of(sample, SignalRange::Full, false);
                        let made = rows(
                            shape,
                            threads,
                            || (),
                            |i, line: &mut [f32], ()| {
                                let whole = unpacked(top + i);
                                for (c, part) in parts.iter().enumerate() {
                                    let row = whole
                                        .as_deref()
                                        .unwrap_or_else(|| stored(part.plane, top + i));
                                    let scale = if c < colour.len() { scale } else { alpha };
                                    for (x, o) in (x0..).zip(line[c..].iter_mut().step_by(n)) {
                                        *o = scale.value(code(row, *part, x));
                                    }
                                }
                            },
                        );
                        (
                            PixelSamples::F32(deinterlaced(
                                made,
                                (shape.0, h),
                                top,
                                (y0, down_asked),
                                kept,
                                threads,
                            )),
                            SignalRange::Full,
                        )
                    }
                }
            }
            FrameLayout::Yuv {
                planes,
                range,
                matrix,
                ..
            } => {
                let chroma = planes.chroma();
                let (cw, ch) = chroma_size(chroma, w as u64, h as u64);
                let (cw, ch) = (cw as usize, ch as usize);
                let [across, down] = halved(chroma);
                let luma = Scale::of(sample, range, false);
                let tint = Scale::of(sample, range, true);
                let full = Scale::of(sample, SignalRange::Full, false);
                let (kr, kb) = matrix.weights();
                // The chroma columns the asked pixels lie between.
                let low = between(x0, cw, across).0;
                let wide = between(x0 + across_asked - 1, cw, across).1 + 1 - low;
                let pair = || [vec![0f32; wide], vec![0f32; wide]];
                // Two chroma rows' Cb and Cr, by the row they are, and the
                // line's own between them.
                let state = || ([(None, pair()), (None, pair())], pair());
                let made = rows(
                    shape,
                    threads,
                    state,
                    |i, line: &mut [f32], (held, mixed)| {
                        let y = top + i;
                        let whole = unpacked(y);
                        let (above, below, t) = between(y, ch, down);
                        // A packing is never halved down: `j` is then `y`.
                        let fill = |into: &mut (Option<usize>, [Vec<f32>; 2]), j: usize| {
                            if into.0 == Some(j) {
                                return;
                            }
                            into.0 = Some(j);
                            for (c, out) in [colour[1], colour[2]].into_iter().zip(&mut into.1) {
                                let row = whole.as_deref().unwrap_or_else(|| stored(c.plane, j));
                                for (x, o) in (low..).zip(out.iter_mut()) {
                                    *o = tint.value(code(row, c, x));
                                }
                            }
                        };
                        let [first, second] = held;
                        // The line below's upper row is often this one's lower.
                        if second.0 == Some(above) && first.0 != Some(above) {
                            std::mem::swap(first, second);
                        }
                        fill(first, above);
                        let lower = if below == above {
                            &*first
                        } else {
                            fill(second, below);
                            &*second
                        };
                        for ((m, a), b) in mixed.iter_mut().zip(&first.1).zip(&lower.1) {
                            for ((m, a), b) in m.iter_mut().zip(a).zip(b) {
                                *m = a + t * (b - a);
                            }
                        }
                        let [cb, cr] = &*mixed;
                        let luma_row = whole
                            .as_deref()
                            .unwrap_or_else(|| stored(colour[0].plane, y));
                        let alpha_row = fourth
                            .map(|a| (a, whole.as_deref().unwrap_or_else(|| stored(a.plane, y))));
                        for (x, px) in (x0..).zip(line.chunks_exact_mut(n)) {
                            let (left, right, t) = between(x, cw, across);
                            let at = |v: &[f32]| {
                                let (l, r) = (v[left - low], v[right - low]);
                                l + t * (r - l)
                            };
                            let l = luma.value(code(luma_row, colour[0], x));
                            let r = l + 2.0 * (1.0 - kr) * at(cr);
                            let b = l + 2.0 * (1.0 - kb) * at(cb);
                            let g = (l - kr * r - kb * b) / (1.0 - kr - kb);
                            for (o, v) in px.iter_mut().zip([r, g, b]) {
                                *o = v.clamp(0.0, 1.0);
                            }
                            if let Some((a, row)) = alpha_row {
                                px[3] = full.value(code(row, a, x));
                            }
                        }
                    },
                );
                (
                    PixelSamples::F32(deinterlaced(
                        made,
                        (shape.0, h),
                        top,
                        (y0, down_asked),
                        kept,
                        threads,
                    )),
                    SignalRange::Full,
                )
            }
        };
        (
            CallerPixels {
                width: window.width,
                height: window.height,
                channels: n as u8,
                samples,
            },
            range,
        )
    }
}

/// How the device's `frame_unpack` kernel reads a frame's bytes: what
/// [`MemoryFrame::read`] does, as numbers.
pub(crate) struct Unpacking {
    /// [`FrameSample::words`].
    pub sample: [u32; 3],
    /// [`Packed::kind`]: 0 whole samples, 1 v210, 2 Y410, 3 r210.
    pub packed: u32,
    /// The picture's lines, and 0 to take them as they lie, else 1 more than
    /// the parity of the lines kept while the others are interpolated.
    pub height: u32,
    pub field: u32,
    /// Colour samples a pixel, 1 or 3.
    pub channels: u8,
    /// `[offset, stride]` in bytes and `[first, step]` in samples, for R, G,
    /// B (or Y, Cb, Cr, or grey) and then alpha.
    pub planes: [u32; 16],
    /// YUV's `(Kr, Kb)`; `None` for RGB and grey.
    pub weights: Option<[f32; 2]>,
    /// `[zero, span]` of colour or luma codes.
    pub luma: [f32; 2],
    /// `[zero, span]` of chroma codes.
    pub chroma: [f32; 2],
    /// `[zero, span]` of alpha codes.
    pub alpha: [f32; 2],
    /// Chroma's columns and rows.
    pub chroma_size: [u32; 2],
    /// Across and down: 0 not halved, 1 the sample on the first of its two,
    /// 2 between them.
    pub sides: [u32; 2],
    /// [`MemoryFrame::read`] hands on integers at their own depth, so the
    /// picture stays bounded.
    pub integers: bool,
}

/// How the device's `frame_pack` kernel writes a frame: what
/// [`Encoded::write`] does, as numbers.
pub(crate) struct Packing {
    /// Where each sample lies, and how a code stands for a value.
    pub to: Unpacking,
    /// The highest code; `None` for a float sample, which is its own code.
    pub top: Option<f32>,
    /// The bytes of one sample.
    pub sample_bytes: u32,
    /// The bytes of the frame.
    pub bytes: u64,
}

impl Unpacking {
    /// Samples interleaved as they lie, row by row with no padding: grey or
    /// RGB, then alpha, by `channels` (1 to 4). The rows' bytes fit a `u32`
    /// where the whole picture binds on a device.
    pub(crate) fn interleaved(
        (width, height): (u32, u32),
        channels: u8,
        sample: FrameSample,
        range: SignalRange,
    ) -> Unpacking {
        let colour = crate::resize::colour_channels(channels);
        let stride = width
            .saturating_mul(u32::from(channels))
            .saturating_mul(sample.bytes() as u32);
        let mut planes = [0u32; 16];
        for (c, slot) in planes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            // Slot 3 is the alpha's, the sample after the colour.
            let first = match c {
                3 if colour < channels => Some(u32::from(colour)),
                3 => None,
                c if c < usize::from(colour) => Some(c as u32),
                _ => None,
            };
            if let Some(first) = first {
                *slot = [0, stride, first, u32::from(channels)];
            }
        }
        let luma = Scale::of(sample, range, false);
        let alpha = Scale::of(sample, SignalRange::Full, false);
        Unpacking {
            sample: sample.words(),
            packed: 0,
            height,
            field: 0,
            channels: colour,
            planes,
            weights: None,
            luma: [luma.zero, luma.span],
            chroma: [luma.zero, luma.span],
            alpha: [alpha.zero, alpha.span],
            chroma_size: [width, height],
            sides: [0, 0],
            integers: matches!(sample.bits(), Some(8 | 16)) && range == SignalRange::Full,
        }
    }
}

impl MemoryFrame {
    /// The frame is validated against its bytes.
    pub(crate) fn unpacking(&self) -> Unpacking {
        let (_, fourth) = self.layout.components();
        let fourth = fourth.filter(|_| self.layout.alpha() != PixelAlpha::None);
        let mut to = self
            .layout
            .unpacking((self.width, self.height), &self.planes, fourth);
        if let Some(kept) = self.fields.kept() {
            to.field = 1 + kept as u32;
            to.integers = false;
        }
        to
    }
}

impl FrameLayout {
    /// A frame of `(width, height)` with its planes at `at` and its fourth
    /// sample at `fourth`, as the device goes through it.
    fn unpacking(
        &self,
        (width, height): (u32, u32),
        at: &[PlaneAt],
        fourth: Option<Component>,
    ) -> Unpacking {
        let (colour, _) = self.components();
        let mut planes = [0u32; 16];
        let parts = colour.iter().map(Some).chain(std::iter::repeat(None));
        for (slot, part) in planes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(parts.take(3).chain([fourth.as_ref()]))
        {
            if let Some(c) = part {
                let at = at[c.plane];
                // The bytes fit one binding, so what is cut off here is only
                // the stride of a plane of one row, which nothing multiplies.
                *slot = [
                    at.offset as u32,
                    at.stride as u32,
                    c.first as u32,
                    c.step as u32,
                ];
            }
        }
        let (sample, range, yuv) = match *self {
            FrameLayout::Rgb { range, .. }
            | FrameLayout::Planar { range, .. }
            | FrameLayout::R210 { range }
            | FrameLayout::Grey { range, .. } => (self.sample(), range, None),
            FrameLayout::Yuv {
                planes,
                sample,
                range,
                matrix,
                ..
            } => (sample, range, Some((planes, matrix.weights()))),
        };
        let scale = |range, chroma| {
            let s = Scale::of(sample, range, chroma);
            [s.zero, s.span]
        };
        let chroma = yuv.map_or(FrameChroma::Yuv444, |(planes, _)| planes.chroma());
        let (cw, ch) = chroma_size(chroma, u64::from(width), u64::from(height));
        Unpacking {
            sample: sample.words(),
            packed: self.packing_of_bits().map_or(0, |k| k.kind),
            height,
            field: 0,
            channels: colour.len() as u8,
            planes,
            weights: yuv.map(|(_, (kr, kb))| [kr, kb]),
            luma: scale(range, false),
            chroma: scale(range, true),
            alpha: scale(SignalRange::Full, false),
            chroma_size: [cw as u32, ch as u32],
            sides: halved(chroma).map(|side| match side {
                None => 0,
                Some(true) => 1,
                Some(false) => 2,
            }),
            integers: yuv.is_none()
                && matches!(sample.bits(), Some(8 | 16))
                && range == SignalRange::Full
                && self.alpha() != PixelAlpha::Premultiplied,
        }
    }
    /// What the device writes of a `width × height` picture: where each sample
    /// goes, the highest code of a colour, a chroma and an alpha one, and the
    /// bytes it takes.
    pub(crate) fn packing(&self, width: u32, height: u32) -> Packing {
        let (planes, bytes) = self.packed(width, height);
        let (_, fourth) = self.components();
        let to = self.unpacking((width, height), &planes, fourth);
        let sample = self.sample();
        Packing {
            to,
            top: sample.bits().map(|bits| ((1u32 << bits) - 1) as f32),
            sample_bytes: sample.bytes() as u32,
            bytes,
        }
    }
}

/// `h` rows of `width` samples. A run of rows is filled in order with one
/// `state` of its own, so what a row leaves there only saves the next the
/// work of making it.
fn rows<T: Copy + Default + Send + 'static, S>(
    (width, h): (usize, usize),
    threads: &Threads,
    state: impl Fn() -> S + Sync,
    fill: impl Fn(usize, &mut [T], &mut S) + Sync,
) -> Vec<T> {
    let mut out = vec![T::default(); width * h];
    par::for_each_run_min(
        &mut out,
        width,
        par::min_rows(width),
        threads,
        |first, run| {
            let mut kept = state();
            for (y, line) in run.chunks_exact_mut(width).enumerate() {
                fill(first + y, line, &mut kept);
            }
        },
    );
    out
}

/// Encoded colour (`channels` 1 or 3, interleaved, nominally `0..=1`) with its
/// straight alpha, as a frame.
pub(crate) struct Encoded<'a> {
    pub width: u32,
    pub height: u32,
    pub channels: usize,
    pub colour: &'a [f32],
    pub alpha: Option<&'a [f32]>,
}

impl Encoded<'_> {
    /// The bytes of the frame, its planes where [`FrameLayout::packed`] says.
    /// Colour is dithered, alpha is not.
    pub(crate) fn write(
        &self,
        layout: &FrameLayout,
        dither: Dither,
        threads: &Threads,
    ) -> Result<Vec<u8>, PixlError> {
        layout.validate("layout")?;
        let (sample, range, yuv) = match *layout {
            FrameLayout::Rgb { range, .. }
            | FrameLayout::Planar { range, .. }
            | FrameLayout::R210 { range } => (layout.sample(), range, None),
            FrameLayout::Grey { sample, range } => {
                if self.channels != 1 {
                    return Err(PixlError::invalid(
                        "layout",
                        "a grey frame cannot hold colour — make the image grey first",
                    ));
                }
                (sample, range, None)
            }
            FrameLayout::Yuv {
                planes,
                sample,
                range,
                matrix,
                ..
            } => (sample, range, Some((planes, matrix.weights()))),
        };
        let (w, h) = (self.width as usize, self.height as usize);
        let premultiplied = layout.alpha() == PixelAlpha::Premultiplied;
        let alpha = |i: usize| self.alpha.map_or(1.0, |a| a[i].clamp(0.0, 1.0));
        // Channel `c` of pixel `i`, in the frame's own alpha.
        let rgb = |i: usize, c: usize| {
            let v = self.colour[i * self.channels + c.min(self.channels - 1)];
            // A float frame keeps what lies past white.
            let v = if sample.bits().is_some() {
                v.clamp(0.0, 1.0)
            } else {
                v
            };
            if premultiplied { v * alpha(i) } else { v }
        };
        let luma = |i: usize, (kr, kb): (f32, f32)| {
            kr * rgb(i, 0) + (1.0 - kr - kb) * rgb(i, 1) + kb * rgb(i, 2)
        };
        let (colour, fourth) = layout.components();
        let sizes = layout.plane_sizes(self.width, self.height);
        let (planes, len) = layout.packed(self.width, self.height);
        let mut out = vec![0u8; len as usize];
        let mut rest = out.as_mut_slice();
        let size = sample.bytes();
        let packed = layout.packing_of_bits();
        for (p, (at, plane)) in planes.iter().zip(&sizes).enumerate() {
            let (bytes, after) = rest.split_at_mut((at.stride * plane.rows) as usize);
            rest = after;
            let stride = at.stride as usize;
            let first_sample = at.offset as usize / size;
            par::for_each_run_min(bytes, stride, par::min_rows(w), threads, |first, run| {
                for (y, line) in run.chunks_exact_mut(stride).enumerate() {
                    let y = first + y;
                    let mut unpacked = Vec::new();
                    let row: &mut [u8] = match packed {
                        Some(k) => {
                            unpacked.resize(w.div_ceil(k.pixels) * k.at.len() * size, 0);
                            &mut unpacked
                        }
                        None => &mut *line,
                    };
                    let per_row = row.len() / size;
                    for (c, part) in colour
                        .iter()
                        .enumerate()
                        .filter(|(_, part)| part.plane == p)
                    {
                        let tint = yuv.filter(|_| c > 0);
                        let scale = Scale::of(sample, range, tint.is_some());
                        let count = tint.map_or(w, |(planes, _)| {
                            chroma_size(planes.chroma(), w as u64, 1).0 as usize
                        });
                        for x in 0..count {
                            let v = match (yuv, tint) {
                                (None, _) => rgb(y * w + x, c),
                                (Some((_, k)), None) => luma(y * w + x, k),
                                (Some((planes, k)), Some(_)) => {
                                    // Cb is (B − Y) / 2(1 − Kb), Cr as red.
                                    let [across, down] = halved(planes.chroma());
                                    let (of, weight) = if c == 1 { (2, k.1) } else { (0, k.0) };
                                    let mut sum = 0.0;
                                    for (yy, wy) in about(y, h, down) {
                                        for (xx, wx) in about(x, w, across) {
                                            if wy * wx > 0.0 {
                                                let i = yy * w + xx;
                                                sum += wy * wx * (rgb(i, of) - luma(i, k));
                                            }
                                        }
                                    }
                                    sum / (2.0 * (1.0 - weight))
                                }
                            };
                            let at = part.first + x * part.step;
                            let n = noise(dither, first_sample + y * per_row + at);
                            sample.store(row, at * size, scale.code(v, n));
                        }
                    }
                    if let Some(part) = fourth.filter(|part| part.plane == p) {
                        let scale = Scale::of(sample, SignalRange::Full, false);
                        for x in 0..w {
                            let v = match layout.alpha() {
                                PixelAlpha::None => 1.0,
                                PixelAlpha::Straight | PixelAlpha::Premultiplied => {
                                    alpha(y * w + x)
                                }
                            };
                            let at = (part.first + x * part.step) * size;
                            sample.store(row, at, scale.code(v, 0.0));
                        }
                    }
                    if let Some(k) = packed {
                        k.pack(&unpacked, line);
                    }
                }
            });
        }
        Ok(out)
    }
}

/// A linear RGB picture with its straight alpha as a packed, undithered, 8-bit
/// RGB frame of `order`: the bytes [`Encoded::write`] makes of it once `to`'s
/// move has encoded it, written here in one step, a row at a time. Eight pixels
/// go through the matrix together, and a pixel whose bits are those of the one
/// before it is copied: a run of them is one fill, and a row that is the one
/// above it, to the bit, a copy of that row's bytes.
pub(crate) fn write_codes(
    to: &FrameCodes,
    (width, height): (u32, u32),
    rgb: &[f32],
    alpha: Option<&[f32]>,
    (order, kind): (RgbOrder, PixelAlpha),
    threads: &Threads,
) -> Vec<u8> {
    let ([r, g, b], fourth) = order.places();
    let step = 3 + usize::from(fourth.is_some());
    let w = width as usize;
    let mut out = vec![0u8; w * height as usize * step];
    let full = Scale::of(FrameSample::U8, SignalRange::Full, false);
    par::for_each_run_min(
        &mut out,
        w * step,
        par::min_rows(w),
        threads,
        |first, run| {
            // Whether two rows of samples are the same bits.
            let same = |a: &[f32], b: &[f32]| {
                a.chunks(64).zip(b.chunks(64)).all(|(a, b)| {
                    let differ = a.iter().zip(b);
                    differ.fold(0u32, |d, (a, b)| d | (a.to_bits() ^ b.to_bits())) == 0
                })
            };
            let colours = |y: usize| &rgb[y * w * 3..(y + 1) * w * 3];
            let alphas = |y: usize| alpha.map(|a| &a[y * w..(y + 1) * w]);
            for y in 0..run.len() / (w * step) {
                let (done, rest) = run.split_at_mut(y * w * step);
                let line = &mut rest[..w * step];
                let at = first + y;
                // A run's first row has none above it in its own bytes.
                if y > 0
                    && same(colours(at), colours(at - 1))
                    && alphas(at)
                        .zip(alphas(at - 1))
                        .is_none_or(|(a, b)| same(a, b))
                {
                    line.copy_from_slice(&done[done.len() - w * step..]);
                    continue;
                }
                let colour = colours(at).as_chunks::<3>().0;
                let alpha = alphas(at);
                // A pixel's bits.
                let key = |i: usize| {
                    let [r, g, b] = colour[i].map(f32::to_bits);
                    [r, g, b, alpha.map_or(1.0, |a| a[i]).to_bits()]
                };
                // The last pixel's bits and its bytes.
                let mut last: Option<([u32; 4], [u8; 4])> = None;
                let mut i = 0;
                while i < w {
                    let n = 8.min(w - i);
                    let mut px = [[0f32; 3]; 8];
                    px[..n].copy_from_slice(&colour[i..i + n]);
                    let mut a = [1f32; 8];
                    if let Some(alpha) = alpha {
                        a[..n].copy_from_slice(&alpha[i..i + n]);
                    }
                    let keys: [[u32; 4]; 8] = std::array::from_fn(|k| {
                        let [r, g, b] = px[k].map(f32::to_bits);
                        [r, g, b, a[k].to_bits()]
                    });
                    if let Some((of, bytes)) = last
                        && keys[..n].iter().all(|k| *k == of)
                    {
                        // As far as the pixels are this one.
                        let end = (i + n..w).find(|&j| key(j) != of).unwrap_or(w);
                        let span = &mut line[i * step..end * step];
                        match fourth {
                            Some(_) => span.as_chunks_mut::<4>().0.fill(bytes),
                            None => span
                                .as_chunks_mut::<3>()
                                .0
                                .fill([bytes[0], bytes[1], bytes[2]]),
                        }
                        i = end;
                        continue;
                    }
                    let m = to.matrixed(&px);
                    let block = &mut line[i * step..(i + n) * step];
                    for (k, o) in block.chunks_exact_mut(step).enumerate() {
                        let bytes = match last {
                            Some((of, bytes)) if of == keys[k] => bytes,
                            _ => {
                                let a = a[k].clamp(0.0, 1.0);
                                let codes = if kind == PixelAlpha::Premultiplied && a != 1.0 {
                                    to.under(m[k], a)
                                } else {
                                    to.opaque(m[k])
                                };
                                let mut bytes = [0u8; 4];
                                (bytes[r], bytes[g], bytes[b]) = (codes[0], codes[1], codes[2]);
                                if let Some(at) = fourth {
                                    bytes[at] = match kind {
                                        PixelAlpha::None => u8::MAX,
                                        PixelAlpha::Straight | PixelAlpha::Premultiplied => {
                                            full.code(a, 0.0) as u8
                                        }
                                    };
                                }
                                bytes
                            }
                        };
                        o.copy_from_slice(&bytes[..step]);
                        last = Some((keys[k], bytes));
                    }
                    i += n;
                }
            }
        },
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::cms::SpaceMove;
    use crate::color::{ColourSpaceRef, RenderingIntent};

    const ONE: Threads = Threads::Scoped(1);
    const LEFT: FrameChroma = FrameChroma::Yuv420 {
        siting: FrameSiting::Left,
    };

    fn yuv(
        planes: YuvPlanes,
        sample: FrameSample,
        range: SignalRange,
        matrix: YuvMatrix,
    ) -> FrameLayout {
        FrameLayout::Yuv {
            planes,
            sample,
            range,
            matrix,
            alpha: PixelAlpha::None,
        }
    }

    fn encoded(size: (u32, u32), colour: &[f32]) -> Encoded<'_> {
        Encoded {
            width: size.0,
            height: size.1,
            channels: 3,
            colour,
            alpha: None,
        }
    }

    fn write(size: (u32, u32), colour: &[f32], layout: &FrameLayout) -> Vec<u8> {
        encoded(size, colour)
            .write(layout, Dither::None, &ONE)
            .unwrap()
    }

    fn memory(size: (u32, u32), layout: FrameLayout) -> MemoryFrame {
        MemoryFrame {
            width: size.0,
            height: size.1,
            layout,
            planes: layout.packed(size.0, size.1).0,
            fields: FrameFields::Progressive,
            colour: PixelColour::Space {
                space: ColourSpaceRef::Rec709,
            },
        }
    }

    fn all(frame: &MemoryFrame) -> MaskBounds {
        MaskBounds {
            x: 0,
            y: 0,
            width: frame.width,
            height: frame.height,
        }
    }

    fn floats(frame: &MemoryFrame, bytes: &[u8]) -> Vec<f32> {
        frame.validate("frame", Some(bytes.len() as u64)).unwrap();
        match frame.read(bytes, all(frame), &ONE).0.samples {
            PixelSamples::F32(v) => v,
            other => panic!("{other:?}"),
        }
    }

    /// 100% colour bars and the codes broadcast references print for them.
    #[test]
    fn colour_bars_have_the_codes_the_standards_print() {
        const WHITE: [f32; 3] = [1.0, 1.0, 1.0];
        let rows: [(YuvMatrix, [f32; 3], [u8; 3]); 14] = [
            (YuvMatrix::Bt709, WHITE, [235, 128, 128]),
            (YuvMatrix::Bt709, [1.0, 1.0, 0.0], [219, 16, 138]),
            (YuvMatrix::Bt709, [0.0, 1.0, 1.0], [188, 154, 16]),
            (YuvMatrix::Bt709, [0.0, 1.0, 0.0], [173, 42, 26]),
            (YuvMatrix::Bt709, [1.0, 0.0, 1.0], [78, 214, 230]),
            (YuvMatrix::Bt709, [1.0, 0.0, 0.0], [63, 102, 240]),
            (YuvMatrix::Bt709, [0.0, 0.0, 1.0], [32, 240, 118]),
            (YuvMatrix::Bt709, [0.0; 3], [16, 128, 128]),
            (YuvMatrix::Bt601, [1.0, 1.0, 0.0], [210, 16, 146]),
            (YuvMatrix::Bt601, [0.0, 1.0, 1.0], [170, 166, 16]),
            (YuvMatrix::Bt601, [0.0, 1.0, 0.0], [145, 54, 34]),
            (YuvMatrix::Bt601, [1.0, 0.0, 1.0], [106, 202, 222]),
            (YuvMatrix::Bt601, [1.0, 0.0, 0.0], [81, 90, 240]),
            (YuvMatrix::Bt601, [0.0, 0.0, 1.0], [41, 240, 110]),
        ];
        let full = YuvPlanes::Planar {
            chroma: FrameChroma::Yuv444,
        };
        for (matrix, rgb, codes) in rows {
            let layout = yuv(full, FrameSample::U8, SignalRange::Limited, matrix);
            assert_eq!(write((1, 1), &rgb, &layout), codes, "{matrix:?} {rgb:?}");
            let back = floats(&memory((1, 1), layout), &codes);
            for (a, b) in back.iter().zip(rgb) {
                assert!((a - b).abs() < 0.008, "{matrix:?} {rgb:?}: {back:?}");
            }
        }
    }

    /// Chroma that climbs in a straight line is that line's value wherever it
    /// was sampled, so a wrong phase shows as an offset. Edges repeat, so only
    /// the inside is asked.
    #[test]
    fn halved_chroma_sits_where_it_is_stated() {
        let (w, h) = (16u32, 12u32);
        let line = |x: f32, y: f32| 0.1 + 0.01 * x + 0.02 * y;
        // Grey plus blue: Cb = (B − Y) / 2(1 − Kb), Y as below.
        let (kr, kb) = YuvMatrix::Bt709.weights();
        let rgb: Vec<f32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .flat_map(|(x, y)| [0.2, 0.2, 0.2 + line(x as f32, y as f32)])
            .collect();
        let cb = |x: f32, y: f32| line(x, y) * (1.0 - kb) / (2.0 * (1.0 - kb));
        let _ = kr;
        let half = |siting| FrameChroma::Yuv422 { siting };
        let quarter = |siting| FrameChroma::Yuv420 { siting };
        for (chroma, dx, dy) in [
            (half(RowSiting::Left), 0.0, None),
            (half(RowSiting::Middle), 0.5, None),
            (quarter(FrameSiting::Left), 0.0, Some(0.5)),
            (quarter(FrameSiting::TopLeft), 0.0, Some(0.0)),
            (quarter(FrameSiting::Centre), 0.5, Some(0.5)),
        ] {
            let layout = yuv(
                YuvPlanes::Planar { chroma },
                FrameSample::Low { bits: 16 },
                SignalRange::Full,
                YuvMatrix::Bt709,
            );
            let bytes = write((w, h), &rgb, &layout);
            let frame = memory((w, h), layout);
            let (cw, ch) = chroma_size(chroma, w.into(), h.into());
            let at = frame.planes[1];
            for cy in 1..ch - 1 {
                for cx in 1..cw - 1 {
                    let i = (at.offset + cy * at.stride + 2 * cx) as usize;
                    let code = f32::from(u16::from_le_bytes([bytes[i], bytes[i + 1]]));
                    let x = 2.0 * cx as f32 + dx;
                    let y = dy.map_or(cy as f32, |dy| 2.0 * cy as f32 + dy);
                    let got = (code - 32_768.0) / 65_535.0;
                    assert!(
                        (got - cb(x, y)).abs() < 2e-5,
                        "{chroma:?} ({cx}, {cy}): {got}"
                    );
                }
            }
            let back = floats(&frame, &bytes);
            for y in 3..h - 3 {
                for x in 3..w - 3 {
                    let i = (3 * (y * w + x)) as usize;
                    for c in 0..3 {
                        let (a, b) = (back[i + c], rgb[i + c]);
                        assert!(
                            (a - b).abs() < 1e-4,
                            "{chroma:?} ({x}, {y}, {c}): {a} for {b}"
                        );
                    }
                }
            }
        }
    }

    /// A picture reads the same from every packing of the same codes, with
    /// padded rows, an odd size and any thread count.
    #[test]
    fn every_packing_holds_the_same_picture() {
        let (w, h) = (13u32, 7u32);
        let rgb: Vec<f32> = (0..w * h * 3)
            .map(|i| ((i * 7919) % 1009) as f32 / 1008.0)
            .collect();
        let ten = FrameSample::Low { bits: 10 };
        let p010 = FrameSample::High { bits: 10 };
        let siting = RowSiting::Left;
        let half = FrameChroma::Yuv422 { siting };
        let groups: [Vec<(YuvPlanes, FrameSample)>; 3] = [
            vec![
                (YuvPlanes::Planar { chroma: LEFT }, ten),
                (YuvPlanes::CbCr { chroma: LEFT }, p010),
                (YuvPlanes::CrCb { chroma: LEFT }, ten),
            ],
            vec![
                (YuvPlanes::Planar { chroma: half }, ten),
                (YuvPlanes::CbCr { chroma: half }, p010),
                (YuvPlanes::Yuyv { siting }, p010),
                (YuvPlanes::Uyvy { siting }, ten),
                (YuvPlanes::V210 { siting }, ten),
            ],
            vec![
                (
                    YuvPlanes::Planar {
                        chroma: FrameChroma::Yuv444,
                    },
                    ten,
                ),
                (YuvPlanes::Uyva, p010),
                (YuvPlanes::Y410, ten),
            ],
        ];
        for group in groups {
            let mut first: Option<Vec<f32>> = None;
            for (planes, sample) in group {
                let layout = yuv(planes, sample, SignalRange::Limited, YuvMatrix::Bt2020);
                let bytes = write((w, h), &rgb, &layout);
                let threaded =
                    encoded((w, h), &rgb).write(&layout, Dither::None, &Threads::Scoped(5));
                assert_eq!(threaded.unwrap(), bytes, "{planes:?}");
                // The rows moved apart, what is between them set.
                let mut frame = memory((w, h), layout);
                let sizes = layout.plane_sizes(w, h);
                let mut padded = vec![0xFFu8; 5];
                for (at, size) in frame.planes.iter_mut().zip(&sizes) {
                    let from = *at;
                    *at = PlaneAt {
                        offset: padded.len() as u64,
                        stride: size.row_bytes + 6,
                    };
                    for y in 0..size.rows {
                        let i = (from.offset + y * from.stride) as usize;
                        padded.extend_from_slice(&bytes[i..i + size.row_bytes as usize]);
                        padded.extend_from_slice(&[0xFF; 6]);
                    }
                }
                let read = floats(&frame, &padded);
                match &first {
                    None => first = Some(read),
                    Some(want) => assert_eq!(&read, want, "{planes:?} {sample:?}"),
                }
            }
        }
    }

    /// A window of a frame is the whole frame's samples there: halved chroma
    /// across the window's edges, a packing and an interpolated field line at
    /// the window's first row too.
    #[test]
    fn a_window_of_a_frame_is_the_whole_one_cut() {
        let (w, h) = (13u32, 9u32);
        let rgb: Vec<f32> = (0..w * h * 3)
            .map(|i| ((i * 7919) % 1009) as f32 / 1008.0)
            .collect();
        let interlaced = FrameFields::Interlaced {
            first: Field::Top,
            deinterlace: Deinterlace::First,
        };
        let ten = FrameSample::Low { bits: 10 };
        let v210 = YuvPlanes::V210 {
            siting: RowSiting::Middle,
        };
        let cases = [
            (
                yuv(
                    YuvPlanes::Planar { chroma: LEFT },
                    FrameSample::U8,
                    SignalRange::Limited,
                    YuvMatrix::Bt709,
                ),
                FrameFields::Progressive,
            ),
            (
                yuv(v210, ten, SignalRange::Limited, YuvMatrix::Bt2020),
                interlaced,
            ),
            (
                FrameLayout::R210 {
                    range: SignalRange::Limited,
                },
                interlaced,
            ),
            (
                FrameLayout::Rgb {
                    order: RgbOrder::Bgr,
                    sample: FrameSample::U8,
                    range: SignalRange::Full,
                    alpha: PixelAlpha::None,
                },
                FrameFields::Progressive,
            ),
        ];
        let window = MaskBounds {
            x: 3,
            y: 4,
            width: 5,
            height: 3,
        };
        for (layout, fields) in cases {
            let bytes = write((w, h), &rgb, &layout);
            let frame = MemoryFrame {
                fields,
                ..memory((w, h), layout)
            };
            let whole = frame.read(&bytes, all(&frame), &ONE).0.samples;
            let part = frame.read(&bytes, window, &Threads::Scoped(3)).0.samples;
            let rows = (window.y..window.y + window.height).map(|y| {
                let from = ((y * w + window.x) * 3) as usize;
                from..from + window.width as usize * 3
            });
            let want = match whole {
                PixelSamples::U8(v) => PixelSamples::U8(rows.flat_map(|r| v[r].to_vec()).collect()),
                PixelSamples::U16(v) => {
                    PixelSamples::U16(rows.flat_map(|r| v[r].to_vec()).collect())
                }
                PixelSamples::F32(v) => {
                    PixelSamples::F32(rows.flat_map(|r| v[r].to_vec()).collect())
                }
                PixelSamples::F16(_) => panic!("no frame is read as halves"),
            };
            assert_eq!(part, want, "{layout:?} {fields:?}");
        }
    }

    /// Bytes of one pixel, 1, 2, 3 and 4 being red, green, blue and alpha.
    #[test]
    fn an_rgb_order_puts_each_sample_in_its_place() {
        for (order, bytes) in [
            (RgbOrder::Rgb, vec![1, 2, 3]),
            (RgbOrder::Bgr, vec![3, 2, 1]),
            (RgbOrder::Rgba, vec![1, 2, 3, 4]),
            (RgbOrder::Bgra, vec![3, 2, 1, 4]),
            (RgbOrder::Argb, vec![4, 1, 2, 3]),
            (RgbOrder::Abgr, vec![4, 3, 2, 1]),
        ] {
            let has = bytes.len() == 4;
            for alpha in [PixelAlpha::None, PixelAlpha::Straight] {
                let layout = FrameLayout::Rgb {
                    order,
                    sample: FrameSample::U8,
                    range: SignalRange::Full,
                    alpha,
                };
                if alpha == PixelAlpha::Straight && !has {
                    assert!(layout.validate("layout").is_err());
                    continue;
                }
                let frame = memory((1, 1), layout);
                let (pixels, _) = frame.read(&bytes, all(&frame), &ONE);
                let want = [1, 2, 3, 4][..if alpha == PixelAlpha::None { 3 } else { 4 }].to_vec();
                assert_eq!(pixels.samples, PixelSamples::U8(want), "{order:?}");
                let rgb = [1.0 / 255.0, 2.0 / 255.0, 3.0 / 255.0];
                let made = Encoded {
                    alpha: Some(&[4.0 / 255.0]),
                    ..encoded((1, 1), &rgb)
                }
                .write(&layout, Dither::None, &ONE)
                .unwrap();
                let opaque = |b: &u8| {
                    if *b == 4 && alpha == PixelAlpha::None {
                        255
                    } else {
                        *b
                    }
                };
                assert_eq!(
                    made,
                    bytes.iter().map(opaque).collect::<Vec<u8>>(),
                    "{order:?}"
                );
            }
        }
    }

    /// The bytes each layout's definition gives, written by hand.
    #[test]
    fn packed_and_planar_bytes_are_their_definitions() {
        // Codes 0x3FF, 0 and 0x155 as red, green, blue.
        let rgb = [1.0, 0.0, 341.0 / 1023.0];
        let r210 = FrameLayout::R210 {
            range: SignalRange::Full,
        };
        // Big-endian 00 | 1111111111 | 0000000000 | 0101010101, its row
        // filled to 256 bytes.
        let bytes = write((1, 1), &rgb, &r210);
        assert_eq!(bytes[..4], [0x3F, 0xF0, 0x01, 0x55]);
        assert_eq!(bytes.len(), 256);
        assert!(bytes[4..].iter().all(|&b| b == 0));
        assert_eq!(floats(&memory((1, 1), r210), &bytes), rgb);

        // Y410 full range: white is Y 1023, Cb and Cr 512, alpha 3.
        let y410 = yuv(
            YuvPlanes::Y410,
            FrameSample::Low { bits: 10 },
            SignalRange::Full,
            YuvMatrix::Bt709,
        );
        let word: u32 = 512 | 1023 << 10 | 512 << 20 | 3 << 30;
        assert_eq!(write((1, 1), &[1.0; 3], &y410), word.to_le_bytes());
        // Alpha's two bits are thirds.
        let with_alpha = FrameLayout::Yuv {
            planes: YuvPlanes::Y410,
            sample: FrameSample::Low { bits: 10 },
            range: SignalRange::Full,
            matrix: YuvMatrix::Bt709,
            alpha: PixelAlpha::Straight,
        };
        let word: u32 = 512 | 512 << 20 | 2 << 30;
        let read = floats(&memory((1, 1), with_alpha), &word.to_le_bytes());
        assert_eq!(read[3], 682.0 / 1023.0);

        // Planes one after another, in the stated order, alpha last.
        for (order, want) in [
            (PlanarOrder::Rgb, [10u8, 11, 20, 21, 30, 31, 40, 41]),
            (PlanarOrder::Gbr, [20, 21, 30, 31, 10, 11, 40, 41]),
        ] {
            let layout = FrameLayout::Planar {
                order,
                sample: FrameSample::U8,
                range: SignalRange::Full,
                alpha: PixelAlpha::Straight,
            };
            let colour: Vec<f32> = [10.0, 20.0, 30.0, 11.0, 21.0, 31.0]
                .map(|v| v / 255.0)
                .to_vec();
            let made = Encoded {
                alpha: Some(&[40.0 / 255.0, 41.0 / 255.0]),
                ..encoded((2, 1), &colour)
            }
            .write(&layout, Dither::None, &ONE)
            .unwrap();
            assert_eq!(made, want, "{order:?}");
            let frame = memory((2, 1), layout);
            let (pixels, _) = frame.read(&made, all(&frame), &ONE);
            assert_eq!(
                pixels.samples,
                PixelSamples::U8(vec![10, 20, 30, 40, 11, 21, 31, 41]),
                "{order:?}"
            );
        }
    }

    /// Three lines of grey, 10, 20 and 50: one field's are kept and the other
    /// line of each is the mean of those about it.
    #[test]
    fn a_field_kept_has_the_others_interpolated() {
        let grey = FrameLayout::Grey {
            sample: FrameSample::U8,
            range: SignalRange::Full,
        };
        let codes = [10u8, 20, 50];
        let read = |first, deinterlace| {
            let frame = MemoryFrame {
                fields: FrameFields::Interlaced { first, deinterlace },
                ..memory((1, 3), grey)
            };
            frame.validate("frame", Some(3)).unwrap();
            frame.read(&codes, all(&frame), &ONE).0.samples
        };
        let floats = |v: [u8; 3]| PixelSamples::F32(v.map(|v| f32::from(v) / 255.0).to_vec());
        let (top, bottom) = (floats([10, 30, 50]), floats([20, 20, 20]));
        for (first, deinterlace, want) in [
            (Field::Top, Deinterlace::First, &top),
            (Field::Top, Deinterlace::Second, &bottom),
            (Field::Bottom, Deinterlace::First, &bottom),
            (Field::Bottom, Deinterlace::Second, &top),
            (
                Field::Top,
                Deinterlace::Weave,
                &PixelSamples::U8(codes.to_vec()),
            ),
        ] {
            let got = read(first, deinterlace);
            match (&got, want) {
                (PixelSamples::F32(a), PixelSamples::F32(b)) => {
                    for (a, b) in a.iter().zip(b) {
                        assert!((a - b).abs() < 1e-6, "{first:?} {deinterlace:?}: {got:?}");
                    }
                }
                _ => assert_eq!(&got, want, "{first:?} {deinterlace:?}"),
            }
        }
    }

    #[test]
    fn a_frame_that_cannot_be_is_refused_by_field() {
        let layout = yuv(
            YuvPlanes::CbCr { chroma: LEFT },
            FrameSample::U8,
            SignalRange::Limited,
            YuvMatrix::Bt709,
        );
        let good = memory((4, 4), layout);
        let with = |change: &dyn Fn(&mut MemoryFrame)| {
            let mut f = good.clone();
            change(&mut f);
            f
        };
        let sampled = |sample| {
            yuv(
                YuvPlanes::CbCr { chroma: LEFT },
                sample,
                SignalRange::Full,
                YuvMatrix::Bt709,
            )
        };
        good.validate("frame", Some(24)).unwrap();
        let interlaced = FrameFields::Interlaced {
            first: Field::Top,
            deinterlace: Deinterlace::Weave,
        };
        for (frame, len, field) in [
            (with(&|f| f.fields = interlaced), 24, "frame.fields"),
            (
                with(&|f| (f.fields, f.height) = (interlaced, 1)),
                24,
                "frame.height",
            ),
            (with(&|f| f.width = 0), 24, "frame.width"),
            (with(&|f| f.height = 0), 24, "frame.height"),
            (with(&|f| f.planes.truncate(1)), 24, "frame.planes"),
            (
                with(&|f| f.planes[1].stride = 3),
                24,
                "frame.planes[1].stride",
            ),
            (with(&|f| f.planes[1].offset = 17), 24, "frame.planes[1]"),
            (
                with(&|f| f.planes[0].stride = u64::MAX),
                24,
                "frame.planes[0]",
            ),
            (good.clone(), 23, "frame.planes[1]"),
            (
                with(&|f| f.layout = sampled(FrameSample::F16)),
                24,
                "frame.layout.sample",
            ),
            (
                with(&|f| f.layout = sampled(FrameSample::Low { bits: 8 })),
                24,
                "frame.layout.sample.bits",
            ),
            (
                with(&|f| {
                    f.layout = yuv(
                        YuvPlanes::V210 {
                            siting: RowSiting::Left,
                        },
                        FrameSample::U8,
                        SignalRange::Full,
                        YuvMatrix::Bt709,
                    )
                }),
                24,
                "frame.layout.sample",
            ),
            (
                with(&|f| {
                    f.layout = FrameLayout::Rgb {
                        order: RgbOrder::Rgba,
                        sample: FrameSample::F32,
                        range: SignalRange::Limited,
                        alpha: PixelAlpha::None,
                    }
                }),
                24,
                "frame.layout.range",
            ),
        ] {
            match frame.validate("frame", Some(len)) {
                Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field),
                other => panic!("{field}: {other:?}"),
            }
        }
    }

    /// The frame written in one step is the old two: the move into floats, then
    /// [`Encoded::write`] of them.
    #[test]
    fn a_frame_written_from_linear_is_the_move_then_the_write() {
        // Runs of one pixel, longer than eight and shorter, among others that
        // differ, with what lies outside 0..=1 and what is no number.
        let (w, h) = (61usize, 300usize);
        let odd = [f32::NAN, f32::INFINITY, -0.0, -0.5, 1.5, 1e30, 0.0031308];
        let mut z = 0x0DDB_1A5E_5BAD_5EEDu64;
        let mut next = || {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            z
        };
        let (mut rgb, mut alpha) = (Vec::new(), Vec::new());
        while alpha.len() < w * h {
            let mut sample = || {
                let bits = next();
                match bits % 16 {
                    0 => odd[(bits >> 8) as usize % odd.len()],
                    _ => (bits >> 40) as f32 / (1u64 << 24) as f32,
                }
            };
            let px = [sample(), sample(), sample()];
            let a = [1.0, 1.0, 0.0, sample()][next() as usize % 4];
            let run = 1 + next() as usize % 20;
            for _ in 0..run.min(w * h - alpha.len()) {
                rgb.extend(px);
                alpha.push(a);
            }
        }
        // Rows that are the one above, and one that is but for its last alpha;
        // a run longer than a row.
        for y in (20..h).step_by(11) {
            for row in y..(y + 4).min(h) {
                rgb.copy_within((y - 1) * w * 3..y * w * 3, row * w * 3);
                alpha.copy_within((y - 1) * w..y * w, row * w);
            }
            alpha[(y + 1) * w - 1] = 0.25;
        }
        for i in 150 * w + 9..152 * w + 30 {
            rgb.copy_within((150 * w + 8) * 3..(150 * w + 9) * 3, i * 3);
            alpha[i] = alpha[150 * w + 8];
        }
        let size = (w as u32, h as u32);
        let orders = [
            RgbOrder::Rgb,
            RgbOrder::Bgr,
            RgbOrder::Rgba,
            RgbOrder::Bgra,
            RgbOrder::Argb,
            RgbOrder::Abgr,
        ];
        for space in [
            ColourSpaceRef::Srgb,
            ColourSpaceRef::LinearSrgb,
            ColourSpaceRef::DisplayP3,
            ColourSpaceRef::AdobeRgb,
            ColourSpaceRef::Rec709,
        ] {
            let way =
                SpaceMove::into_named(&space, 3, RenderingIntent::RelativeColorimetric, false)
                    .unwrap();
            let mut moved = rgb.clone();
            way.apply(&mut moved, 1).unwrap();
            for range in [SignalRange::Full, SignalRange::Limited] {
                let to = way.frame_codes(range).unwrap();
                for order in orders {
                    for kind in [
                        PixelAlpha::None,
                        PixelAlpha::Straight,
                        PixelAlpha::Premultiplied,
                    ] {
                        let layout = FrameLayout::Rgb {
                            order,
                            sample: FrameSample::U8,
                            range,
                            alpha: kind,
                        };
                        if layout.validate("layout").is_err() {
                            continue;
                        }
                        for alpha in [Some(alpha.as_slice()), None] {
                            let want = Encoded {
                                width: size.0,
                                height: size.1,
                                channels: 3,
                                colour: &moved,
                                alpha,
                            }
                            .write(&layout, Dither::None, &ONE)
                            .unwrap();
                            for threads in [1, 7] {
                                let threads = Threads::Scoped(threads);
                                let got =
                                    write_codes(&to, size, &rgb, alpha, (order, kind), &threads);
                                assert!(got == want, "{space:?} {layout:?} {threads:?}");
                            }
                        }
                        // A window of the picture is the whole frame's, cut.
                        let (x, y, cut) = (3, 5, (17usize, 9usize));
                        let rows = |v: &[f32], n: usize| -> Vec<f32> {
                            (y..y + cut.1)
                                .flat_map(|y| v[(y * w + x) * n..(y * w + x + cut.0) * n].to_vec())
                                .collect()
                        };
                        let whole = write_codes(&to, size, &rgb, Some(&alpha), (order, kind), &ONE);
                        let part = write_codes(
                            &to,
                            (cut.0 as u32, cut.1 as u32),
                            &rows(&rgb, 3),
                            Some(&rows(&alpha, 1)),
                            (order, kind),
                            &ONE,
                        );
                        let step = whole.len() / (w * h);
                        for (line, y) in part.chunks(cut.0 * step).zip(y..) {
                            let at = (y * w + x) * step;
                            assert_eq!(line, &whole[at..at + cut.0 * step], "{layout:?}");
                        }
                    }
                }
            }
        }
    }
}
