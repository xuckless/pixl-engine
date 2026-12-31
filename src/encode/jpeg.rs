//! JPEG output via libjpeg-turbo, with EXIF/ICC/XMP written back into APP segments.

use img_parts::jpeg::{Jpeg, JpegSegment};
use img_parts::{Bytes, ImageEXIF, ImageICC};

use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::{self, Meta};
use crate::request::{Depth, Subsampling};

const ENCODER: &str = "jpeg";
const APP1: u8 = 0xE1;
const APP13: u8 = 0xED;

pub fn encode(
    img: &Image,
    quality: u8,
    subsampling: Subsampling,
    optimize: bool,
    meta: &Meta,
) -> Result<Vec<u8>, PixlError> {
    if img.depth != Depth::Eight {
        return Err(PixlError::unsupported(
            "16-bit → jpeg",
            "JPEG carries 8-bit samples — set pixel.depth to Depth::Eight",
        ));
    }
    super::ensure_complete(img, ENCODER)?;

    let format = match img.channels {
        1 => turbojpeg::PixelFormat::GRAY,
        3 => turbojpeg::PixelFormat::RGB,
        n => {
            return Err(PixlError::unsupported(
                "jpeg channels",
                format!("JPEG takes 1 (grey) or 3 (RGB) channels, got {n} — set pixel.channels"),
            ));
        }
    };

    // One component cannot be described by the RGB profile the three had.
    if img.channels == 3 && subsampling == Subsampling::Grey && meta.icc.is_some() {
        return Err(PixlError::invalid(
            "encode.subsampling",
            "Subsampling::Grey writes one component from RGB pixels, and their RGB profile cannot describe it — set pixel.channels to 1, or metadata.icc to false",
        ));
    }

    let subsamp = match (subsampling, img.channels) {
        (_, 1) | (Subsampling::Grey, _) => turbojpeg::Subsamp::Gray,
        (Subsampling::None, _) => turbojpeg::Subsamp::None,
        (Subsampling::Half, _) => turbojpeg::Subsamp::Sub2x1,
        (Subsampling::Quarter, _) => turbojpeg::Subsamp::Sub2x2,
    };

    let source = turbojpeg::Image {
        pixels: img.data.as_slice(),
        width: img.width as usize,
        pitch: img.width as usize * img.channels as usize,
        height: img.height as usize,
        format,
    };

    let mut compressor = turbojpeg::Compressor::new().map_err(|e| PixlError::encode(ENCODER, e))?;
    compressor
        .set_quality(quality as i32)
        .map_err(|e| PixlError::encode(ENCODER, e))?;
    compressor
        .set_subsamp(subsamp)
        .map_err(|e| PixlError::encode(ENCODER, e))?;
    compressor
        .set_optimize(optimize)
        .map_err(|e| PixlError::encode(ENCODER, e))?;

    let bytes = compressor
        .compress_to_vec(source)
        .map_err(|e| PixlError::encode(ENCODER, e))?;

    attach_metadata(bytes, meta)
}

/// Write EXIF (APP1), ICC (APP2, split across segments by img-parts) and XMP (APP1).
pub fn attach_metadata(jpeg: Vec<u8>, meta: &Meta) -> Result<Vec<u8>, PixlError> {
    if meta == &Meta::default() {
        return Ok(jpeg);
    }
    let mut parsed =
        Jpeg::from_bytes(Bytes::from(jpeg)).map_err(|e| PixlError::metadata("jpeg", e))?;

    if let Some(exif) = &meta.exif {
        // img-parts' `set_exif` writes the `Exif\0\0` identifier itself
        // (`JpegSegment::new_exif`), so it is handed the bare TIFF blob.
        // Adding the identifier here as well wrote it twice, which every
        // reader but PIXL's own refuses (0.16.0 and earlier).
        fits_a_segment("exif", metadata::JPEG_EXIF_PREFIX.len() + exif.len())?;
        parsed.set_exif(Some(Bytes::copy_from_slice(exif)));
    }
    if let Some(icc) = &meta.icc {
        parsed.set_icc_profile(Some(Bytes::copy_from_slice(icc)));
    }
    if let Some(xmp) = &meta.xmp {
        let mut contents = Vec::with_capacity(metadata::JPEG_XMP_PREFIX.len() + xmp.len());
        contents.extend_from_slice(metadata::JPEG_XMP_PREFIX);
        contents.extend_from_slice(xmp);
        fits_a_segment("xmp", contents.len())?;
        let segment = JpegSegment::new_with_contents(APP1, Bytes::from(contents));
        parsed.segments_mut().push(segment);
    }
    if let Some(iptc) = &meta.iptc {
        // IPTC rides in a Photoshop resource block in APP13, as the only
        // resource in it: the source's other Photoshop state is not carried.
        let block = metadata::photoshop_block_from_iptc(iptc);
        let mut contents = Vec::with_capacity(metadata::PHOTOSHOP_PREFIX.len() + block.len());
        contents.extend_from_slice(metadata::PHOTOSHOP_PREFIX);
        contents.extend_from_slice(&block);
        fits_a_segment("iptc", contents.len())?;
        let segment = JpegSegment::new_with_contents(APP13, Bytes::from(contents));
        parsed.segments_mut().push(segment);
    }

    order_app_segments(parsed.segments_mut());

    let mut out = Vec::new();
    parsed
        .encoder()
        .write_to(&mut out)
        .map_err(|e| PixlError::metadata("jpeg", e))?;
    Ok(out)
}

/// A JPEG segment's length is 16 bits and counts itself: its contents hold
/// at most 65 533 bytes. EXIF, XMP and IPTC each go in one (only the ICC
/// profile has a standard way to split), so a larger block is refused by
/// name rather than written as a corrupt file — img-parts would panic.
fn fits_a_segment(kind: &str, len: usize) -> Result<(), PixlError> {
    const MAX: usize = 65_533;
    if len > MAX {
        return Err(PixlError::metadata(
            kind,
            format!(
                "the {kind} block is {len} bytes, and a JPEG segment holds at most {MAX} — leave it \
                 out (metadata.{kind}: false), or write a format without the limit"
            ),
        ));
    }
    Ok(())
}

/// Move the APPn segments to the front in the order readers expect
/// (JFIF, EXIF, XMP, ICC, IPTC, anything else), leaving every other segment
/// where it was. img-parts appends what it writes, which would otherwise leave EXIF
/// sitting behind the quantisation tables.
fn order_app_segments(segments: &mut Vec<JpegSegment>) {
    fn rank(s: &JpegSegment) -> u8 {
        match s.marker() {
            0xE0 => 0,
            APP1 if s.contents().starts_with(metadata::JPEG_EXIF_PREFIX) => 1,
            APP1 if s.contents().starts_with(metadata::JPEG_XMP_PREFIX) => 2,
            0xE2 => 3,
            APP13 => 4,
            m if (0xE0..=0xEF).contains(&m) => 5,
            _ => 6,
        }
    }
    // ICC chunks within their rank go by sequence number: img-parts'
    // `set_icc_profile` inserts each chunk at a fixed index, leaving a
    // multi-segment profile in reverse order (n … 1) in the file, and
    // readers that concatenate APP2 payloads in file order reassemble it
    // chunk-reversed. PIXL's own reader sorts by seqno, which hid this.
    fn seq(s: &JpegSegment) -> u8 {
        let contents = s.contents();
        if s.marker() == 0xE2 && contents.starts_with(b"ICC_PROFILE\0") && contents.len() > 12 {
            contents[12]
        } else {
            0
        }
    }
    // Stable, so segments that share a rank and sequence keep their order.
    let mut ordered: Vec<JpegSegment> = std::mem::take(segments);
    ordered.sort_by_key(|s| (rank(s), seq(s)));
    *segments = ordered;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grey_subsampling_of_rgb_cannot_keep_an_rgb_profile() {
        let img = Image {
            width: 2,
            height: 2,
            channels: 3,
            depth: Depth::Eight,
            data: vec![90; 12],
            meta: Meta::default(),
        };
        let tagged = Meta {
            icc: Some(vec![0; 128]),
            ..Meta::default()
        };
        let e = encode(&img, 90, Subsampling::Grey, false, &tagged).unwrap_err();
        assert!(
            matches!(&e, PixlError::InvalidRequest { field, .. } if field == "encode.subsampling"),
            "{e:?}"
        );
        encode(&img, 90, Subsampling::Grey, false, &Meta::default()).unwrap();
    }

    #[test]
    fn a_metadata_block_larger_than_a_segment_is_refused_not_a_panic() {
        let img = Image {
            width: 2,
            height: 2,
            channels: 1,
            depth: Depth::Eight,
            data: vec![0, 64, 128, 255],
            meta: Meta::default(),
        };
        // A TIFF-shaped EXIF blob of 70 000 bytes: more than one APP1 holds.
        let mut exif = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
        exif.resize(70_000, 0);
        let meta = Meta {
            exif: Some(exif),
            ..Meta::default()
        };
        match encode(&img, 90, Subsampling::None, false, &meta) {
            Err(PixlError::Metadata { kind, .. }) => assert_eq!(kind, "exif"),
            other => panic!("expected a Metadata error naming exif, got {other:?}"),
        }
        // One that fits is written.
        let meta = Meta {
            exif: Some(b"II\x2a\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00".to_vec()),
            ..Meta::default()
        };
        assert!(encode(&img, 90, Subsampling::None, false, &meta).is_ok());
    }

    /// Every APPn segment before the scan, as (marker, contents), read off
    /// the bytes themselves — not through img-parts, which strips the EXIF
    /// identifier on the way out and so cannot see it doubled.
    fn app_segments(jpeg: &[u8]) -> Vec<(u8, Vec<u8>)> {
        assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
        let mut out = Vec::new();
        let mut at = 2;
        while at + 4 <= jpeg.len() && jpeg[at] == 0xFF && jpeg[at + 1] != 0xDA {
            let marker = jpeg[at + 1];
            let len = u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]) as usize;
            if (0xE0..=0xEF).contains(&marker) {
                out.push((marker, jpeg[at + 4..at + 2 + len].to_vec()));
            }
            at += 2 + len;
        }
        out
    }

    #[test]
    fn a_multi_segment_icc_profile_is_written_in_sequence_order() {
        let img = Image {
            width: 2,
            height: 2,
            channels: 1,
            depth: Depth::Eight,
            data: vec![0, 64, 128, 255],
            meta: Meta::default(),
        };
        // Four APP2 segments' worth, each byte marking its position so a
        // chunk-reversed reassembly cannot accidentally match.
        let icc: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let meta = Meta {
            icc: Some(icc.clone()),
            ..Meta::default()
        };
        let jpeg = encode(&img, 90, Subsampling::None, false, &meta).unwrap();
        let segments = app_segments(&jpeg);
        let chunks: Vec<&Vec<u8>> = segments
            .iter()
            .filter(|(m, c)| *m == 0xE2 && c.starts_with(b"ICC_PROFILE\0"))
            .map(|(_, c)| c)
            .collect();
        assert!(chunks.len() > 1, "the profile must span segments");
        let seqs: Vec<u8> = chunks.iter().map(|c| c[12]).collect();
        let ascending: Vec<u8> = (1..=chunks.len() as u8).collect();
        assert_eq!(seqs, ascending, "APP2 ICC chunks in file order");
        // Concatenated in file order, the payloads are the profile.
        let joined: Vec<u8> = chunks
            .iter()
            .flat_map(|c| c[14..].iter().copied())
            .collect();
        assert_eq!(joined, icc);
    }

    #[test]
    fn the_exif_segment_holds_the_identifier_once_then_the_tiff_header() {
        let img = Image {
            width: 2,
            height: 2,
            channels: 1,
            depth: Depth::Eight,
            data: vec![0, 64, 128, 255],
            meta: Meta::default(),
        };
        for tiff in [
            b"II\x2a\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00".to_vec(),
            b"MM\x00\x2a\x00\x00\x00\x08\x00\x00\x00\x00\x00\x00".to_vec(),
        ] {
            let meta = Meta {
                exif: Some(tiff.clone()),
                ..Meta::default()
            };
            let jpeg = encode(&img, 90, Subsampling::None, false, &meta).unwrap();
            let exif: Vec<_> = app_segments(&jpeg)
                .into_iter()
                .filter(|(m, c)| *m == 0xE1 && c.starts_with(metadata::JPEG_EXIF_PREFIX))
                .collect();
            assert_eq!(exif.len(), 1, "one EXIF segment");
            let contents = &exif[0].1;
            // `Exif\0\0`, then straight away the TIFF header, then the blob.
            assert_eq!(&contents[..6], metadata::JPEG_EXIF_PREFIX);
            assert!(matches!(&contents[6..10], b"II\x2a\x00" | b"MM\x00\x2a"));
            assert_eq!(&contents[6..], &tiff[..]);
        }
    }
}
