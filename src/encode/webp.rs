//! WebP output via libwebp, with the metadata chunks muxed in by hand.
//!
//! libwebp's simple encoding API emits a bare VP8/VP8L bitstream with no room
//! for metadata — except lossy-with-alpha, which wraps VP8 in its own VP8X +
//! ALPH; [`mux`] drops that header chunk and writes its own. Rather than pull
//! in the separate mux library, this module writes the RIFF container
//! itself: `VP8X` (declaring which chunks follow) then `ICCP`, the
//! bitstream, `EXIF` and `XMP `. That is a well-specified layout and about a
//! hundred lines, which is cheaper than another native dependency.

use webp::{Encoder, PixelLayout};

use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::Meta;
use crate::request::Depth;

const ENCODER: &str = "webp";
/// WebP stores dimensions as 24-bit minus one, so this is a hard format limit.
pub const MAX_DIMENSION: u32 = 16383;

pub fn encode(
    img: &Image,
    quality: u8,
    lossless: bool,
    method: u8,
    meta: &Meta,
) -> Result<Vec<u8>, PixlError> {
    super::ensure_complete(img, ENCODER)?;

    if img.depth != Depth::Eight {
        return Err(PixlError::unsupported(
            "16-bit → webp",
            "WebP carries 8-bit samples — set pixel.depth to Depth::Eight",
        ));
    }
    if img.width > MAX_DIMENSION || img.height > MAX_DIMENSION {
        return Err(PixlError::unsupported(
            "webp dimensions",
            format!(
                "WebP cannot exceed {MAX_DIMENSION} pixels on a side, got {}x{}",
                img.width, img.height
            ),
        ));
    }

    let layout = match img.channels {
        3 => PixelLayout::Rgb,
        4 => PixelLayout::Rgba,
        n => {
            return Err(PixlError::unsupported(
                "webp channels",
                format!("WebP takes 3 (RGB) or 4 (RGBA) channels, got {n} — set pixel.channels"),
            ));
        }
    };

    let encoder = Encoder::new(&img.data, layout, img.width, img.height);

    let mut config = webp::WebPConfig::new()
        .map_err(|_| PixlError::encode(ENCODER, "libwebp rejected its own default config"))?;
    config.quality = quality as f32;
    config.method = method as i32;
    config.lossless = i32::from(lossless);
    // For lossless, libwebp reads `quality` as an effort dial. `exact` keeps
    // the colour under fully transparent pixels, which libwebp otherwise
    // rewrites.
    config.exact = i32::from(lossless);

    let bitstream = encoder
        .encode_advanced(&config)
        .map_err(|e| PixlError::encode(ENCODER, format!("libwebp: {e:?}")))?;

    if meta.icc.is_none() && meta.exif.is_none() && meta.xmp.is_none() {
        return Ok(bitstream.to_vec());
    }
    mux(&bitstream, img, meta)
}

/// Rebuild the RIFF container with an extended header and metadata chunks.
fn mux(bitstream: &[u8], img: &Image, meta: &Meta) -> Result<Vec<u8>, PixlError> {
    // The encoder's own output is a complete RIFF file; the payload we need is
    // everything after the 12-byte `RIFF....WEBP` header.
    let payload = bitstream
        .get(12..)
        .ok_or_else(|| PixlError::encode(ENCODER, "libwebp returned a truncated RIFF container"))?;
    // Lossy encoding with alpha already wraps its bitstream in a VP8X
    // (then ALPH, then VP8): ours replaces it — two VP8X chunks, the
    // second out of order, are spec-invalid even where readers tolerate
    // them. Drop the encoder's header chunk; its ALPH/VP8 stay.
    let payload = strip_vp8x(payload);

    let mut body = Vec::with_capacity(bitstream.len() + 1024);

    // VP8X: a flags byte, three reserved bytes, then canvas size minus one.
    let mut flags = 0u8;
    if meta.icc.is_some() {
        flags |= 0b0010_0000;
    }
    if img.channels == 4 {
        flags |= 0b0001_0000;
    }
    if meta.exif.is_some() {
        flags |= 0b0000_1000;
    }
    if meta.xmp.is_some() {
        flags |= 0b0000_0100;
    }

    let mut vp8x = Vec::with_capacity(10);
    vp8x.push(flags);
    vp8x.extend_from_slice(&[0, 0, 0]);
    vp8x.extend_from_slice(&u24_le(img.width - 1));
    vp8x.extend_from_slice(&u24_le(img.height - 1));
    push_chunk(&mut body, b"VP8X", &vp8x);

    // ICC must precede the bitstream; EXIF and XMP must follow it.
    if let Some(icc) = &meta.icc {
        push_chunk(&mut body, b"ICCP", icc);
    }
    body.extend_from_slice(payload);
    if let Some(exif) = &meta.exif {
        push_chunk(&mut body, b"EXIF", exif);
    }
    if let Some(xmp) = &meta.xmp {
        push_chunk(&mut body, b"XMP ", xmp);
    }

    let mut out = Vec::with_capacity(body.len() + 12);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(&body);
    Ok(out)
}

/// The payload after a leading `VP8X` chunk, or the payload itself when
/// it does not start with a whole one.
fn strip_vp8x(payload: &[u8]) -> &[u8] {
    if payload.len() < 8 || &payload[..4] != b"VP8X" {
        return payload;
    }
    let size = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    let end = size
        .checked_add(8 + (size & 1))
        .and_then(|n| payload.get(n..));
    end.unwrap_or(payload)
}

fn u24_le(v: u32) -> [u8; 3] {
    let b = v.to_le_bytes();
    [b[0], b[1], b[2]]
}

/// Append one RIFF chunk: a four-character type, a little-endian size, the
/// payload, and a pad byte when the payload length is odd.
fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(kind);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_are_padded_to_an_even_length() {
        let mut out = Vec::new();
        push_chunk(&mut out, b"XMP ", b"abc");
        // 4 type + 4 size + 3 payload + 1 pad
        assert_eq!(out.len(), 12);
        assert_eq!(&out[..4], b"XMP ");
        assert_eq!(u32::from_le_bytes([out[4], out[5], out[6], out[7]]), 3);
        assert_eq!(out[11], 0, "odd payloads need a pad byte");

        let mut even = Vec::new();
        push_chunk(&mut even, b"ICCP", b"abcd");
        assert_eq!(even.len(), 12, "even payloads need no padding");
    }

    fn chunk_kinds(webp: &[u8]) -> Vec<String> {
        assert_eq!(&webp[..4], b"RIFF");
        assert_eq!(&webp[8..12], b"WEBP");
        let mut kinds = Vec::new();
        let mut at = 12;
        while at + 8 <= webp.len() {
            kinds.push(String::from_utf8_lossy(&webp[at..at + 4]).into_owned());
            let size = u32::from_le_bytes([webp[at + 4], webp[at + 5], webp[at + 6], webp[at + 7]])
                as usize;
            at += 8 + size + (size & 1);
        }
        kinds
    }

    #[test]
    fn lossless_keeps_the_colour_under_alpha_zero() {
        let data: Vec<u8> = (0..16u8).flat_map(|i| [200 - i, 50 + i, 10, 0]).collect();
        let img = Image {
            width: 4,
            height: 4,
            channels: 4,
            depth: Depth::Eight,
            data: data.clone(),
            meta: Meta::default(),
        };
        let out = encode(&img, 75, true, 4, &Meta::default()).unwrap();
        let back = webp::Decoder::new(&out).decode().unwrap();
        assert_eq!(&*back, &data[..]);
    }

    #[test]
    fn lossy_rgba_with_metadata_has_one_vp8x_in_spec_order() {
        // libwebp's lossy RGBA output is VP8X + ALPH + VP8; muxing metadata
        // in used to splice a second VP8X ahead of it (VP8X, ICCP, VP8X,
        // ALPH, VP8) — invalid, though libwebp's own demuxer tolerates it.
        let img = Image {
            width: 4,
            height: 2,
            channels: 4,
            depth: Depth::Eight,
            data: (0..32u8).collect(),
            meta: Meta::default(),
        };
        let meta = Meta {
            icc: Some(vec![1, 2, 3, 4]),
            ..Meta::default()
        };
        // Lossy carries alpha in an ALPH chunk; lossless inside VP8L.
        for (lossless, want) in [
            (false, vec!["VP8X", "ICCP", "ALPH", "VP8 "]),
            (true, vec!["VP8X", "ICCP", "VP8L"]),
        ] {
            let out = encode(&img, 75, lossless, 4, &meta).unwrap();
            assert_eq!(chunk_kinds(&out), want, "lossless={lossless}");
        }
    }
}
