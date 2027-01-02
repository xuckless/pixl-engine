//! Decoders. One module per format, each named explicitly by the caller —
//! there is no dispatch-by-extension and no fallback chain.
//!
//! Every decoder returns an [`Image`] plus a [`Meta`] describing what the file
//! said about itself, including its colour. A decoder that cannot honour the
//! request fails loudly; none of them quietly substitute a different format,
//! depth or channel count.

#[cfg(any(all(target_os = "ios", not(feature = "libheif")), test))]
mod cg_pixels;
pub mod gif;
pub mod heif;
#[cfg(all(target_os = "ios", not(feature = "libheif")))]
mod heif_image_io;
mod heif_stream;
mod heif_transform;
#[cfg(feature = "libheif")]
mod heif_ycbcr;
pub mod jpeg;
#[cfg_attr(not(feature = "jxl"), path = "jxl_absent.rs")]
pub mod jxl;
pub mod png;
pub mod psd;
mod psd_adjust;
mod psd_descriptor;
mod psd_look;
pub mod tiff;
#[cfg_attr(not(feature = "webp"), path = "webp_absent.rs")]
pub mod webp;

use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::Meta;
use crate::request::{Depth, InputFormat};
use crate::source_info::JxlInfo;

pub use jpeg::jpeg_meta;
pub use jxl::reconstruct_jpeg;

/// The refusal of a decode whose Cargo `feature` this build left out: `what`
/// names the format.
pub(crate) fn no_decoder(what: &str, feature: &str) -> PixlError {
    PixlError::unsupported(
        &format!("{what} pixels"),
        format!("this build has no {what} decoder (the `{feature}` feature)"),
    )
}

/// What a JXL codestream says about itself, without decoding any pixels.
pub struct Info {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub depth: Depth,
    /// Significant bits per sample as recorded in the codestream.
    pub bits: u8,
    pub meta: Meta,
    pub has_animation: bool,
    /// True when the file carries JPEG reconstruction data and can be turned back
    /// into its original JPEG byte-for-byte.
    pub jpeg_reconstructable: bool,
    /// The codestream's `uses_original_profile` flag. See [`JxlInfo::lossless`].
    pub uses_original_profile: bool,
    /// The `pixl` box of a master cache (`crate::master_cache`).
    pub(crate) pixl: Option<Vec<u8>>,
    /// The codestream states an orientation and libjxl has applied it: the
    /// decode is upright, whatever the Exif box still says.
    pub(crate) turned: bool,
}

/// What the file says about its own encoding.
pub(crate) fn jxl_info(info: &Info) -> JxlInfo {
    JxlInfo {
        has_jpeg_reconstruction: info.jpeg_reconstructable,
        uses_original_profile: info.uses_original_profile,
        // libjxl records no lossless flag. `uses_original_profile` is what a
        // lossless encode sets and PIXL's lossy encode clears, so it is the
        // best the file can say — and "not set" is unknown, not "lossy".
        lossless: if info.uses_original_profile {
            Some(true)
        } else {
            None
        },
    }
}

/// The samples of a JPEG XL tile, as a DNG stores its raw image in one.
pub(crate) enum TileSamples {
    /// Integers at the codestream's own bit depth (a 12-bit tile reads
    /// 0–4095), never rescaled to 16 bits.
    U16(Vec<u16>),
    /// 16-bit floats, widened.
    F32(Vec<f32>),
}

/// A decoded DNG tile: `width × height` pixels of `channels` interleaved
/// colour channels.
pub(crate) struct Tile {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub samples: TileSamples,
}

/// Best-effort container sniff, used to catch a caller declaring the wrong
/// `InputFormat` before a decoder chews on the wrong bytes.
pub fn sniff(data: &[u8]) -> &'static str {
    if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return "jpeg";
    }
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "png";
    }
    if data.starts_with(b"8BPS") {
        return "psd";
    }
    if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        return "gif";
    }
    if data.starts_with(b"RIFF") && data.len() >= 12 && &data[8..12] == b"WEBP" {
        return "webp";
    }
    // A bare JXL codestream, and the ISOBMFF-wrapped form.
    if data.starts_with(&[0xFF, 0x0A]) {
        return "jxl";
    }
    if data.starts_with(&[
        0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ]) {
        return "jxl";
    }
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        return match &data[8..12] {
            b"crx " => "raw",
            b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"hevm" | b"hevs"
            | b"mif1" | b"msf1" | b"miaf" | b"avif" | b"avis" => "heif",
            _ => "isobmff",
        };
    }
    // RAW containers with their own signatures (LibRaw reads each): a
    // Panasonic RW2 and an Olympus ORF (TIFF with another magic), a Canon CRW
    // (CIFF), a Minolta MRW, a Phase One IIQ, a Sigma X3F.
    if data.starts_with(b"IIU\0")
        || data.starts_with(b"IIRO")
        || data.starts_with(b"IIRS")
        || data.starts_with(b"MMOR")
        || data.starts_with(b"\0MRM")
        || data.starts_with(b"IIII")
        || data.starts_with(b"FOVb")
        || (data.len() >= 14 && data.starts_with(b"II") && &data[6..14] == b"HEAPCCDR")
    {
        return "raw";
    }
    if crate::metadata::looks_like_tiff(data) {
        // CR2/NEF/ARW/DNG/RW2/ORF are all TIFF-rooted, and so is a plain TIFF.
        // Telling them apart needs the decoder, so the caller's declaration wins
        // between those two and only those two.
        return "tiff-or-raw";
    }
    if data.starts_with(b"FUJIFILMCCD-RAW") {
        return "raw";
    }
    "unknown"
}

/// Reject a request whose declared format cannot be what the bytes are.
pub fn check_declared(declared: InputFormat, data: &[u8]) -> Result<(), PixlError> {
    let detected = sniff(data);
    let ok = match declared {
        InputFormat::Jpeg => detected == "jpeg",
        InputFormat::Png => detected == "png",
        InputFormat::Heif => detected == "heif",
        InputFormat::Jxl => detected == "jxl",
        // A cache is a JPEG XL; its own box is read by `master_cache`.
        InputFormat::MasterCache => detected == "jxl",
        InputFormat::WebP => detected == "webp",
        InputFormat::Psd => detected == "psd",
        InputFormat::Gif => detected == "gif",
        // TIFF and RAW share a container signature; neither can be ruled out by
        // magic bytes alone, so only positively-identified other formats are rejected.
        InputFormat::Tiff | InputFormat::Raw => {
            matches!(detected, "tiff-or-raw" | "raw" | "unknown")
        }
    };
    if ok {
        Ok(())
    } else {
        Err(PixlError::FormatMismatch {
            declared,
            detected: detected.to_string(),
        })
    }
}

/// [`decode`], refusing a frame the cap does not admit from the format's own
/// header, before any pixel buffer is allocated (Pass 58). `threads` is the
/// request's, for the decoders that do pixel work of their own (HEIF's
/// chroma); the samples are the same at any count.
pub(crate) fn decode_capped(
    format: InputFormat,
    data: &[u8],
    threads: usize,
    cap: Cap<'_>,
) -> Result<Image, PixlError> {
    match format {
        InputFormat::Jpeg => jpeg::decode_jpeg_capped(data, cap),
        InputFormat::Png => png::decode_png_capped(data, cap),
        InputFormat::Heif => heif::decode_heif_capped(data, threads, cap),
        InputFormat::Jxl => jxl::decode_jxl_capped(data, threads, cap),
        InputFormat::Tiff => tiff::decode_tiff_capped(data, cap),
        InputFormat::WebP => webp::decode_webp_capped(data, cap),
        InputFormat::Psd => psd::decode_psd_capped(data, cap),
        InputFormat::Gif => gif::decode_gif_capped(data, cap),
        InputFormat::Raw => Err(PixlError::unsupported(
            "raw → pixels",
            "a RAW source needs an explicit `raw` mode on the request — set RawMode::Develop, RawMode::Scene or RawMode::EmbeddedPreview",
        )),
        InputFormat::MasterCache => Err(PixlError::unsupported(
            "master cache → pixels",
            "a master cache holds the master partway through a render, and only convert resumes from it — read the original instead",
        )),
    }
}

/// A decoder that returned fewer bytes than its own geometry claims is a decode
/// failure, not something for a later stage to trip over.
pub(crate) fn complete(img: Image, format: InputFormat) -> Result<Image, PixlError> {
    let expected = img.expected_len();
    if img.data.len() < expected {
        return Err(PixlError::decode(
            format,
            format!(
                "decoder returned {} bytes for a {}x{}x{} image needing {expected}",
                img.data.len(),
                img.width,
                img.height,
                img.channels
            ),
        ));
    }
    Ok(img)
}

/// Copy out a tightly packed buffer when the decoder handed back padded rows.
pub(crate) fn strip_padding(
    data: &[u8],
    stride: usize,
    row_bytes: usize,
    height: usize,
) -> Vec<u8> {
    if stride == row_bytes {
        return data.to_vec();
    }
    let mut out = Vec::with_capacity(row_bytes * height);
    for y in 0..height {
        let start = y * stride;
        match data.get(start..start + row_bytes) {
            Some(row) => out.extend_from_slice(row),
            None => break,
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn containers_are_told_apart_by_their_signatures() {
        assert_eq!(sniff(&[0xFF, 0xD8, 0xFF, 0xE0]), "jpeg");
        assert_eq!(sniff(b"\x89PNG\r\n\x1a\n...."), "png");
        assert_eq!(sniff(b"RIFF\0\0\0\0WEBPVP8 "), "webp");
        assert_eq!(sniff(&[0xFF, 0x0A, 0x00]), "jxl");
        assert_eq!(sniff(b"MM\0*\0\0\0\x08"), "tiff-or-raw");
        assert_eq!(sniff(b"not an image at all"), "unknown");
    }

    #[test]
    fn a_jxl_container_is_recognised_as_well_as_a_bare_codestream() {
        let container = [
            0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A, 0x00,
        ];
        assert_eq!(sniff(&container), "jxl");
    }

    #[test]
    fn tiff_and_raw_share_a_signature_so_neither_is_rejected() {
        let tiff = b"II*\0\x08\0\0\0";
        assert!(check_declared(InputFormat::Tiff, tiff).is_ok());
        assert!(check_declared(InputFormat::Raw, tiff).is_ok());
        // But a positively-identified PNG is still refused for both.
        let png = b"\x89PNG\r\n\x1a\n....";
        assert!(check_declared(InputFormat::Raw, png).is_err());
        assert!(check_declared(InputFormat::Tiff, png).is_err());
    }
}
