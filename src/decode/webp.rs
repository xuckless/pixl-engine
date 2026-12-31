//! WebP decoding, with the RIFF metadata chunks parsed here rather than by
//! libwebp — the simple decoding API exposes only pixels.

use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::{self, Meta};
use crate::request::{Depth, InputFormat};
use crate::source_info::WebpInfo;

const FORMAT: InputFormat = InputFormat::WebP;

/// What the container itself states: canvas size, alpha, animation —
/// read from the chunks, so a forged header is refused by the cap before
/// libwebp is asked to look at a bitstream whose stated size it may
/// refuse for other reasons (a VP8L claiming more than the VP8X canvas).
/// The VP8L header's dimensions lead: they are what decoding allocates.
fn header_dims(data: &[u8]) -> Option<(u32, u32, bool, bool)> {
    let mut canvas: Option<(u32, u32)> = None;
    let mut inner: Option<(u32, u32)> = None;
    let mut alpha = false;
    let mut animated = false;
    for (kind, payload) in chunks(data) {
        match &kind {
            b"VP8X" if payload.len() >= 10 => {
                alpha |= payload[0] & 0x10 != 0;
                let w = 1 + u32::from_le_bytes([payload[4], payload[5], payload[6], 0]);
                let h = 1 + u32::from_le_bytes([payload[7], payload[8], payload[9], 0]);
                canvas = Some((w, h));
            }
            b"ALPH" => alpha = true,
            b"ANIM" | b"ANMF" => animated = true,
            b"VP8L" if payload.len() >= 5 && payload[0] == 0x2f => {
                let bits = u32::from_le_bytes(payload[1..5].try_into().ok()?);
                inner = Some((1 + (bits & 0x3fff), 1 + ((bits >> 14) & 0x3fff)));
                alpha |= bits >> 28 & 1 == 1;
            }
            b"VP8 " if payload.len() >= 10 && payload[3..6] == [0x9d, 0x01, 0x2a] => {
                let w = u32::from(u16::from_le_bytes([payload[6], payload[7]])) & 0x3fff;
                let h = u32::from(u16::from_le_bytes([payload[8], payload[9]])) & 0x3fff;
                inner = Some((w, h));
            }
            _ => {}
        }
    }
    let (w, h) = inner.or(canvas)?;
    Some((w, h, alpha, animated))
}

/// [`decode_webp`], refusing a frame the cap does not admit from the
/// bitstream's features, before libwebp decodes it.
pub(crate) fn decode_webp_capped(data: &[u8], cap: Cap<'_>) -> Result<Image, PixlError> {
    if let Some((w, h, _, _)) = header_dims(data) {
        cap.check(u64::from(w), u64::from(h))?;
    }
    let features = webp::BitstreamFeatures::new(data)
        .ok_or_else(|| PixlError::decode(FORMAT, "not a readable WebP bitstream"))?;
    cap.check(u64::from(features.width()), u64::from(features.height()))?;

    if features.has_animation() {
        return Err(PixlError::unsupported(
            "animated webp",
            "this file is an animation; PIXL converts single images and will not silently pick a frame",
        ));
    }

    let decoded = webp::Decoder::new(data)
        .decode()
        .ok_or_else(|| PixlError::decode(FORMAT, "libwebp could not decode this file"))?;

    let channels = if decoded.is_alpha() { 4u8 } else { 3u8 };

    super::complete(
        Image {
            width: decoded.width(),
            height: decoded.height(),
            channels,
            depth: Depth::Eight,
            data: decoded.to_vec(),
            meta: webp_meta(data),
        },
        FORMAT,
    )
}

/// Walk the RIFF chunks and pull out the metadata ones.
pub fn webp_meta(data: &[u8]) -> Meta {
    let mut meta = Meta::default();
    for (kind, payload) in chunks(data) {
        match &kind {
            b"ICCP" => meta.icc = Some(payload.to_vec()),
            // Some writers copy a JPEG's APP1 payload, identifier and all.
            b"EXIF" => meta.exif = Some(metadata::tiff_from_jpeg_app1(payload).to_vec()),
            b"XMP " => meta.xmp = Some(payload.to_vec()),
            _ => {}
        }
    }
    meta
}

/// Iterate `(four-character type, payload)` over a RIFF container.
///
/// Tolerant of a truncated file: it stops rather than panicking, because a
/// corrupt trailer should not take out an otherwise readable image.
fn chunks(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return out;
    }
    let mut pos = 12;
    while pos + 8 <= data.len() {
        let kind = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        let start = pos + 8;
        let Some(payload) = data.get(start..start.saturating_add(size)) else {
            break;
        };
        out.push((kind, payload));
        // Chunks are padded to an even length.
        pos = start + size + (size % 2);
    }
    out
}

/// What the file says about its own encoding: which bitstream it holds, and
/// whether it has alpha or is an animation.
pub(crate) fn webp_info(data: &[u8]) -> Result<WebpInfo, PixlError> {
    // libwebp refuses a bitstream whose header disagrees with its canvas
    // (a forged VP8L dimension): the container's own statement still
    // probes (see `header_dims`), so the caller's cap can refuse it by
    // name — fall back to the chunks for the encoding facts.
    let Some(features) = webp::BitstreamFeatures::new(data) else {
        let (_, _, alpha, animated) = header_dims(data)
            .ok_or_else(|| PixlError::decode(FORMAT, "not a readable WebP bitstream"))?;
        let mut lossless = None;
        for (kind, _) in chunks(data) {
            match &kind {
                b"VP8L" => lossless = Some(true),
                b"VP8 " => lossless = Some(false),
                _ => {}
            }
            if lossless.is_some() {
                break;
            }
        }
        let lossless = match lossless {
            Some(l) => l,
            None if animated => false,
            None => {
                return Err(PixlError::decode(
                    FORMAT,
                    "no VP8 or VP8L chunk in the container",
                ));
            }
        };
        return Ok(WebpInfo {
            lossless,
            has_alpha: alpha,
            animated,
        });
    };
    let animated = features.has_animation();
    let mut lossless = None;
    for (kind, _) in chunks(data) {
        match &kind {
            b"VP8L" => lossless = Some(true),
            b"VP8 " => lossless = Some(false),
            _ => {}
        }
        if lossless.is_some() {
            break;
        }
    }
    let lossless = match lossless {
        Some(l) => l,
        // An animation keeps its bitstreams inside ANMF chunks, which are not
        // inspected: PIXL refuses animations before their encoding matters.
        None if animated => false,
        None => {
            return Err(PixlError::decode(
                FORMAT,
                "no VP8 or VP8L chunk in the container",
            ));
        }
    };
    Ok(WebpInfo {
        lossless,
        has_alpha: features.has_alpha(),
        animated,
    })
}

/// Geometry and metadata without decoding pixels.
pub fn probe_webp(data: &[u8]) -> Result<(u32, u32, u8, Meta), PixlError> {
    // The container's own statement first (see `header_dims`): a forged
    // VP8L header must probe at its claimed size so the limits refuse it
    // by name, not as an unreadable bitstream.
    if let Some((w, h, alpha, _)) = header_dims(data) {
        return Ok((w, h, if alpha { 4 } else { 3 }, webp_meta(data)));
    }
    let features = webp::BitstreamFeatures::new(data)
        .ok_or_else(|| PixlError::decode(FORMAT, "not a readable WebP bitstream"))?;
    Ok((
        features.width(),
        features.height(),
        if features.has_alpha() { 4 } else { 3 },
        webp_meta(data),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_are_walked_with_their_padding() {
        let mut riff = Vec::new();
        riff.extend_from_slice(b"RIFF");
        riff.extend_from_slice(&0u32.to_le_bytes());
        riff.extend_from_slice(b"WEBP");
        riff.extend_from_slice(b"XMP ");
        riff.extend_from_slice(&3u32.to_le_bytes());
        riff.extend_from_slice(b"abc");
        riff.push(0); // pad
        riff.extend_from_slice(b"EXIF");
        riff.extend_from_slice(&2u32.to_le_bytes());
        riff.extend_from_slice(b"hi");

        let found = chunks(&riff);
        assert_eq!(found.len(), 2);
        assert_eq!(&found[0].0, b"XMP ");
        assert_eq!(found[0].1, b"abc");
        assert_eq!(&found[1].0, b"EXIF");
        assert_eq!(found[1].1, b"hi");
    }

    #[test]
    fn an_exif_chunk_keeps_no_jpeg_identifier() {
        let mut riff = b"RIFF\0\0\0\0WEBPEXIF".to_vec();
        riff.extend_from_slice(&10u32.to_le_bytes());
        riff.extend_from_slice(b"Exif\0\0II*\0");
        assert_eq!(webp_meta(&riff).exif.as_deref(), Some(b"II*\0".as_slice()));
    }

    #[test]
    fn a_truncated_container_stops_instead_of_panicking() {
        let mut riff = Vec::new();
        riff.extend_from_slice(b"RIFF\0\0\0\0WEBP");
        riff.extend_from_slice(b"ICCP");
        riff.extend_from_slice(&999u32.to_le_bytes()); // claims far more than is present
        riff.extend_from_slice(b"short");
        assert!(chunks(&riff).is_empty());
    }

    #[test]
    fn a_non_riff_buffer_yields_nothing() {
        assert!(chunks(b"\x89PNG\r\n\x1a\n").is_empty());
    }
}
