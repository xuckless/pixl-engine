//! The calls PIXL makes into libjpeg-turbo, but JPEG reconstruction's own
//! (`enhance/jpeg.rs`). `jpeg_sys_absent.rs` is this module without the `jpeg`
//! feature.

use crate::decode::jpeg::Header;
use crate::error::PixlError;
use crate::request::{DecodeReduce, InputFormat, Subsampling};

/// `data`'s frame header; a failure is a decode error that begins with `what`.
pub(crate) fn header(data: &[u8], what: &str) -> Result<Header, PixlError> {
    let header = turbojpeg::read_header(data)
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("{what}: {e}")))?;
    Ok(Header {
        width: header.width as u32,
        height: header.height as u32,
        // 4:4:0, 4:1:1 and 4:4:1 decode fine but no `Encode::Jpeg` writes them.
        subsampling: match header.subsamp {
            turbojpeg::Subsamp::None => Some(Subsampling::Yuv444),
            turbojpeg::Subsamp::Sub2x1 => Some(Subsampling::Yuv422),
            turbojpeg::Subsamp::Sub2x2 => Some(Subsampling::Yuv420),
            turbojpeg::Subsamp::Gray => Some(Subsampling::Grey),
            _ => None,
        },
        lossless: header.is_lossless,
    })
}

/// `data` decoded to tightly packed 8-bit rows of `channels` (1 grey, else
/// RGB), at `reduce` of its size: the width, the height and the samples. A
/// failure is a decode error that begins with `what`.
pub(crate) fn decompress(
    data: &[u8],
    channels: u8,
    reduce: Option<DecodeReduce>,
    what: &str,
) -> Result<(u32, u32, Vec<u8>), PixlError> {
    let failed = |e: turbojpeg::Error| PixlError::decode(InputFormat::Jpeg, format!("{what}: {e}"));
    let mut decompressor = turbojpeg::Decompressor::new().map_err(failed)?;
    let header = decompressor.read_header(data).map_err(failed)?;
    let (mut width, mut height) = (header.width, header.height);
    if let Some(reduce) = reduce {
        let factor = match reduce {
            DecodeReduce::Half => turbojpeg::ScalingFactor::ONE_HALF,
            DecodeReduce::Quarter => turbojpeg::ScalingFactor::ONE_QUARTER,
            DecodeReduce::Eighth => turbojpeg::ScalingFactor::ONE_EIGHTH,
        };
        let scaled = header.scaled(factor);
        (width, height) = (scaled.width, scaled.height);
        decompressor.set_scaling_factor(factor).map_err(failed)?;
    }
    let pitch = width * usize::from(channels);
    let mut out = turbojpeg::Image {
        pixels: vec![0u8; pitch * height],
        width,
        pitch,
        height,
        format: pixel_format(channels),
    };
    decompressor
        .decompress(data, out.as_deref_mut())
        .map_err(failed)?;
    Ok((width as u32, height as u32, out.pixels))
}

/// The tightly packed 8-bit `pixels` of `(width, height, channels)` as a JPEG
/// stream, with no metadata. One channel is written grey whatever
/// `subsampling` says; a failure is `encoder`'s.
pub(crate) fn compress(
    pixels: &[u8],
    (width, height, channels): (u32, u32, u8),
    quality: u8,
    subsampling: Subsampling,
    optimize: bool,
    encoder: &str,
) -> Result<Vec<u8>, PixlError> {
    let failed = |e: turbojpeg::Error| PixlError::encode(encoder, e);
    let source = turbojpeg::Image {
        pixels,
        width: width as usize,
        pitch: width as usize * usize::from(channels),
        height: height as usize,
        format: pixel_format(channels),
    };
    let mut compressor = turbojpeg::Compressor::new().map_err(failed)?;
    compressor.set_quality(i32::from(quality)).map_err(failed)?;
    compressor
        .set_subsamp(match (subsampling, channels) {
            (_, 1) | (Subsampling::Grey, _) => turbojpeg::Subsamp::Gray,
            (Subsampling::Yuv444, _) => turbojpeg::Subsamp::None,
            (Subsampling::Yuv422, _) => turbojpeg::Subsamp::Sub2x1,
            (Subsampling::Yuv420, _) => turbojpeg::Subsamp::Sub2x2,
        })
        .map_err(failed)?;
    compressor.set_optimize(optimize).map_err(failed)?;
    compressor.compress_to_vec(source).map_err(failed)
}

fn pixel_format(channels: u8) -> turbojpeg::PixelFormat {
    if channels == 1 {
        turbojpeg::PixelFormat::GRAY
    } else {
        turbojpeg::PixelFormat::RGB
    }
}
