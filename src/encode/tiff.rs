//! TIFF output. Always lossless; the only choice is how hard to compress.
//! 8- and 16-bit integer samples, and 32-bit IEEE float (SampleFormat 3) —
//! the one sink with a float mode, written as the samples stand, unbounded.
//!
//! The directory is written with the `tiff` crate's encoder, tag by tag, so
//! nothing is written that PIXL did not decide on (its image encoder would add
//! a predictor and a resolution of its own). EXIF goes in as the photograph's
//! IFD0 tags plus Exif and GPS sub-IFDs (`exif::into_tiff`). The pixel strips
//! and their compression are done here: LZW via `weezl`, Deflate via `flate2`
//! (compression 8, the "Adobe" code every reader understands).

use std::io::{Cursor, Write};

use tiff::encoder::TiffEncoder;
use tiff::tags::Tag;

use crate::error::PixlError;
use crate::exif;
use crate::image::Image;
use crate::metadata::Meta;
use crate::request::TiffCompression;

const ENCODER: &str = "tiff";

/// TIFF tag 700 — the XMP packet.
const TAG_XMP: u16 = 700;
/// TIFF tag 33723 — the IPTC-IIM stream.
const TAG_IPTC: u16 = 33723;
/// TIFF tag 34675 — an embedded ICC profile.
const TAG_ICC: u16 = 34675;

/// Strips are kept to about this many bytes uncompressed, so a reader that
/// streams by strip never has to hold much at once.
const STRIP_BYTES: usize = 1 << 20;

fn err(e: impl std::fmt::Display) -> PixlError {
    PixlError::encode(ENCODER, e)
}

pub fn encode(
    img: &Image,
    compression: TiffCompression,
    meta: &Meta,
) -> Result<Vec<u8>, PixlError> {
    super::ensure_complete(img, ENCODER)?;
    // A 0-side image carries no samples and `ensure_complete` admits it;
    // the strip arithmetic below would clamp (1, height) upside-down.
    if img.width == 0 || img.height == 0 {
        return Err(PixlError::unsupported(
            "tiff dimensions",
            format!(
                "TIFF takes a picture of at least 1x1, got {}x{}",
                img.width, img.height
            ),
        ));
    }

    let (photometric, extra_samples) = match img.channels {
        1 => (1u16, None),
        2 => (1u16, Some(2u16)),
        3 => (2u16, None),
        4 => (2u16, Some(2u16)),
        n => {
            return Err(PixlError::unsupported(
                "tiff channels",
                format!("TIFF takes 1–4 channels, got {n}"),
            ));
        }
    };
    let channels = img.channels as usize;
    let bits = img.depth.bits() as u16;
    let row_bytes = img.width as usize * channels * img.depth.bytes();
    let rows_per_strip = (STRIP_BYTES / row_bytes.max(1)).clamp(1, img.height as usize);

    let mut out = Cursor::new(Vec::with_capacity(img.data.len() + 4096));
    let mut tiff = TiffEncoder::new(&mut out).map_err(err)?;

    // The EXIF sub-IFDs go first: the image directory borrows the encoder
    // until it is finished.
    let exif = match &meta.exif {
        Some(blob) => Some(exif::into_tiff(blob, &mut tiff)?),
        None => None,
    };

    let mut dir = tiff.image_directory().map_err(err)?;

    // Pixel strips next: their offsets are what the directory points at.
    let mut offsets = Vec::new();
    let mut counts = Vec::new();
    for strip in img.data.chunks(row_bytes * rows_per_strip) {
        let bytes = compress(strip, compression)?;
        let offset = dir.write_data(bytes.as_slice()).map_err(err)?;
        offsets.push(u32::try_from(offset).map_err(|_| err("the file passes 4 GB"))?);
        counts.push(bytes.len() as u32);
    }

    let compression_code: u16 = match compression {
        TiffCompression::None => 1,
        TiffCompression::Lzw => 5,
        TiffCompression::Deflate => 8,
    };
    (|| -> tiff::TiffResult<()> {
        dir.write_tag(Tag::ImageWidth, img.width)?;
        dir.write_tag(Tag::ImageLength, img.height)?;
        dir.write_tag(Tag::BitsPerSample, vec![bits; channels].as_slice())?;
        dir.write_tag(Tag::Compression, compression_code)?;
        dir.write_tag(Tag::PhotometricInterpretation, photometric)?;
        dir.write_tag(Tag::StripOffsets, offsets.as_slice())?;
        dir.write_tag(Tag::SamplesPerPixel, img.channels as u16)?;
        dir.write_tag(Tag::RowsPerStrip, rows_per_strip as u32)?;
        dir.write_tag(Tag::StripByteCounts, counts.as_slice())?;
        dir.write_tag(Tag::PlanarConfiguration, 1u16)?;
        if img.depth == crate::request::Depth::F32 {
            // 3 = IEEE floating point, every sample; unsigned integer (1) is
            // the default and goes unwritten, as it always has.
            dir.write_tag(Tag::SampleFormat, vec![3u16; channels].as_slice())?;
        }
        if let Some(extra) = extra_samples {
            // 2 = unassociated alpha: PIXL's buffers are never premultiplied.
            dir.write_tag(Tag::ExtraSamples, extra)?;
        }
        Ok(())
    })()
    .map_err(err)?;

    if let Some(icc) = &meta.icc {
        let entry = dir
            .write_entry_bytes(tiff::tags::Type::UNDEFINED, icc)
            .map_err(err)?;
        dir.extend_from(&tiff::Directory::from_iter([(
            Tag::from_u16_exhaustive(TAG_ICC),
            entry,
        )]));
    }
    if let Some(xmp) = &meta.xmp {
        dir.write_tag(Tag::from_u16_exhaustive(TAG_XMP), xmp.as_slice())
            .map_err(err)?;
    }
    if let Some(iptc) = &meta.iptc {
        dir.write_tag(Tag::from_u16_exhaustive(TAG_IPTC), iptc.as_slice())
            .map_err(err)?;
    }
    if let Some(exif) = &exif {
        exif.write_root(&mut dir)?;
    }

    dir.finish().map_err(err)?;
    Ok(out.into_inner())
}

fn compress(strip: &[u8], compression: TiffCompression) -> Result<Vec<u8>, PixlError> {
    Ok(match compression {
        TiffCompression::None => strip.to_vec(),
        TiffCompression::Lzw => {
            weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
                .encode(strip)
                .map_err(|e| err(format!("lzw: {e}")))?
        }
        TiffCompression::Deflate => {
            let mut enc = flate2::write::ZlibEncoder::new(
                Vec::with_capacity(strip.len() / 2),
                flate2::Compression::default(),
            );
            enc.write_all(strip)
                .map_err(|e| err(format!("deflate: {e}")))?;
            enc.finish().map_err(|e| err(format!("deflate: {e}")))?
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Depth;

    #[test]
    fn a_zero_sized_image_is_refused_not_a_clamp_panic() {
        for (width, height) in [(0, 4), (4, 0), (0, 0)] {
            let img = Image {
                width,
                height,
                channels: 3,
                depth: Depth::Eight,
                data: Vec::new(),
                meta: Meta::default(),
            };
            match encode(&img, TiffCompression::None, &Meta::default()) {
                Err(PixlError::Unsupported { ref operation, .. }) => {
                    assert_eq!(operation, "tiff dimensions");
                }
                other => panic!("expected Unsupported, got {other:?}"),
            }
        }
    }
}
