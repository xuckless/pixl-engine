//! Encoders. Each one takes the buffer as it stands and the parameters the
//! caller named — none of them resize, convert or "fix" anything on their own.

#[cfg(not(target_os = "ios"))]
pub mod heif;
#[cfg(target_os = "ios")]
#[path = "heif_absent.rs"]
pub mod heif;
#[cfg(not(target_os = "ios"))]
pub(crate) mod heif_sys;
pub mod jpeg;
pub mod jxl;
pub mod pixels;
pub mod png;
pub mod tiff;
pub mod webp;

use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::Meta;
use crate::request::{AvifTiling, AvifTune, Chroma, Encode, YCbCrMatrix};

/// Refuse a short buffer at the door. Every encoder below indexes rows directly,
/// so a truncated decode must not turn into a panic three frames deeper.
pub(crate) fn ensure_complete(img: &Image, encoder: &str) -> Result<(), PixlError> {
    let expected = img.expected_len();
    if img.data.len() < expected {
        return Err(PixlError::encode(
            encoder,
            format!(
                "pixel buffer is {} bytes, expected {expected} for {}x{}x{} at {:?}",
                img.data.len(),
                img.width,
                img.height,
                img.channels,
                img.depth
            ),
        ));
    }
    Ok(())
}

/// The backstop for an `f32` buffer reaching a sink with no float mode. The
/// caps table refuses it by `pixel.depth` before a byte is read; this is
/// what the sink says if a routing mistake gets one past it.
pub(crate) fn f32_refused(encoder: &str) -> PixlError {
    PixlError::invalid(
        "pixel.depth",
        format!("{encoder} has no float samples — set pixel.depth to Eight or Sixteen"),
    )
}

/// Everything the AVIF encoder can be told.
pub struct Params {
    pub quality: u8,
    pub lossless: bool,
    /// 8, 10 or 12 bits per channel.
    pub bit_depth: u8,
    pub chroma: Chroma,
    /// 0 slowest and smallest … 9 fastest.
    pub speed: u8,
    /// The AV1 encoder's threads, 1–64.
    pub threads: u32,
    pub tune: AvifTune,
    /// The RGB → Y/Cb/Cr matrix libheif converts with, stated in the `nclx`.
    pub matrix: YCbCrMatrix,
    /// One coded image, or a grid of tiles.
    pub tiling: AvifTiling,
}

/// A gain map to write beside the primary as ISO 21496-1 `tmap`: the map
/// image, and the transfer (PQ or HLG) of the HDR rendition it makes, which
/// the `tmap` item's `colr` states with Rec.2020 primaries.
pub(crate) struct TmapGainMap<'a> {
    pub made: &'a crate::gainmap::write::Made,
    pub alternate_transfer: u8,
}

/// Refuses an encoding whose encoder this platform's build does not have,
/// before any pixel is made for it: AVIF on iOS and iPadOS, where libheif is
/// not linked.
pub(crate) fn available(encode: &Encode) -> Result<(), PixlError> {
    match encode {
        Encode::Avif { .. } if cfg!(target_os = "ios") => Err(no_avif()),
        _ => Ok(()),
    }
}

fn no_avif() -> PixlError {
    PixlError::EncoderUnavailable {
        encoder: "avif".into(),
        detail: "libheif is not part of PIXL on iOS and iPadOS, and no other AVIF encoder is: \
                 write JPEG XL, JPEG or PNG"
            .into(),
    }
}

/// What `Encode::Avif` tells the HEIF sink; `None` for any other encoding. A
/// gain map is written by [`heif::encode_file`].
pub(crate) fn heif_params(encode: &Encode) -> Option<Params> {
    match encode {
        Encode::Avif {
            quality,
            lossless,
            bit_depth,
            chroma,
            speed,
            matrix,
            gain_map: _,
            threads,
            tune,
            tiling,
        } => Some(Params {
            quality: *quality,
            lossless: *lossless,
            bit_depth: *bit_depth,
            chroma: *chroma,
            speed: *speed,
            threads: *threads,
            tune: *tune,
            tiling: *tiling,
            matrix: *matrix,
        }),
        _ => None,
    }
}

/// [`encode_pixels`] with the request's threads for the work PIXL itself
/// does (Pass 124, P5: `Encode::Pixels`' conversion); the bytes are the
/// same at any count. The codecs take their own threads from `encode`.
pub(crate) fn encode_pixels_with(
    img: &Image,
    encode: &Encode,
    meta: &Meta,
    threads: usize,
) -> Result<Vec<u8>, PixlError> {
    match encode {
        Encode::JxlLossy {
            distance,
            effort,
            threads,
        } => jxl::encode_pixels(img, jxl::Mode::Distance(*distance), *effort, *threads, meta),
        Encode::JxlLossless { effort, threads } => {
            jxl::encode_pixels(img, jxl::Mode::Lossless, *effort, *threads, meta)
        }
        // A gain map is written around these encoders, by `gainmap::write`.
        Encode::Jpeg {
            quality,
            subsampling,
            optimize,
            gain_map: _,
        } => jpeg::encode(img, *quality, *subsampling, *optimize, meta),
        Encode::Png {
            compression,
            filter,
        } => png::encode(img, *compression, *filter, meta),
        Encode::Avif { .. } => match heif_params(encode) {
            Some(params) => heif::encode(img, &params, meta),
            None => Err(PixlError::encode(encode.name(), "not a HEIF encoding")),
        },
        Encode::Tiff { compression } => tiff::encode(img, *compression, meta),
        Encode::Pixels { sample } => pixels::encode(img, *sample, threads),
        Encode::WebP {
            quality,
            lossless,
            method,
        } => webp::encode(img, *quality, *lossless, *method, meta),
        // Written by `convert`, with the box that says how it was made.
        Encode::MasterCache { .. } => Err(PixlError::encode(
            encode.name(),
            "a master cache is written by convert, which records how it was made",
        )),
        // Written by `convert`, which knows the output's description.
        Encode::LinearDng { .. } => Err(PixlError::encode(
            encode.name(),
            "a linear DNG is written by convert, from the frame's own colour description",
        )),
        Encode::JxlJpegRepack { .. } | Encode::JpegFromJxl | Encode::Dng { .. } => {
            Err(PixlError::encode(
                encode.name(),
                "this encoder works on the source bytes, not decoded pixels",
            ))
        }
    }
}
