//! PNG output, carrying ICC as iCCP, EXIF as eXIf, XMP as an iTXt chunk, and
//! colour and light-level signalling as `cICP` and `cLLI`.
//!
//! `png` 0.18 models `cICP` and `cLLI` on its `Info` but its encoder does not
//! write either, so the two chunks are spliced in here, straight after IHDR
//! where the specification wants them (before PLTE and IDAT).

use png::text_metadata::ITXtChunk;

use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::Meta;
use crate::request::{Depth, PngCompression, PngFilter};

const ENCODER: &str = "png";
const XMP_KEYWORD: &str = "XML:com.adobe.xmp";

pub fn encode(
    img: &Image,
    compression: PngCompression,
    filter: PngFilter,
    meta: &Meta,
) -> Result<Vec<u8>, PixlError> {
    super::ensure_complete(img, ENCODER)?;

    let color_type = match img.channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        n => {
            return Err(PixlError::unsupported(
                "png channels",
                format!("PNG takes 1–4 channels, got {n}"),
            ));
        }
    };

    let mut info = png::Info::default();
    info.width = img.width;
    info.height = img.height;
    info.color_type = color_type;
    info.bit_depth = match img.depth {
        Depth::Eight => png::BitDepth::Eight,
        Depth::Sixteen => png::BitDepth::Sixteen,
        // The caps table keeps f32 away from this sink; this is the backstop.
        Depth::F32 => return Err(super::f32_refused("PNG")),
    };
    if let Some(icc) = &meta.icc {
        info.icc_profile = Some(std::borrow::Cow::Owned(icc.clone()));
    }
    if let Some(exif) = &meta.exif {
        info.exif_metadata = Some(std::borrow::Cow::Owned(exif.clone()));
    }
    // PNG can state its colour numerically as well as by profile. Writing both
    // costs four bytes and lets a reader that ignores ICC still get it right.
    // The chunk itself is spliced in below; `Info` is told too, so any future
    // `png` release that writes it does not write it twice.
    if let Some(cicp) = meta.cicp {
        info.coding_independent_code_points = Some(png::CodingIndependentCodePoints {
            color_primaries: cicp.primaries,
            transfer_function: cicp.transfer,
            matrix_coefficients: cicp.matrix,
            is_video_full_range_image: cicp.full_range,
        });
    }

    let mut out = Vec::new();
    let mut encoder =
        png::Encoder::with_info(&mut out, info).map_err(|e| PixlError::encode(ENCODER, e))?;
    encoder.set_compression(match compression {
        PngCompression::Fast => png::Compression::Fast,
        PngCompression::Balanced => png::Compression::Balanced,
        PngCompression::Best => png::Compression::High,
    });
    encoder.set_filter(match filter {
        PngFilter::NoFilter => png::Filter::NoFilter,
        PngFilter::Sub => png::Filter::Sub,
        PngFilter::Up => png::Filter::Up,
        PngFilter::Average => png::Filter::Avg,
        PngFilter::Paeth => png::Filter::Paeth,
        PngFilter::Adaptive => png::Filter::Adaptive,
    });

    if let Some(xmp) = &meta.xmp {
        let text = String::from_utf8(xmp.clone())
            .map_err(|e| PixlError::metadata("xmp", format!("XMP packet is not UTF-8: {e}")))?;
        let mut chunk = ITXtChunk::new(XMP_KEYWORD, &text);
        chunk.compressed = false;
        encoder
            .add_itxt_chunk(chunk.keyword.clone(), text)
            .map_err(|e| PixlError::metadata("xmp", e))?;
    }

    let mut writer = encoder
        .write_header()
        .map_err(|e| PixlError::encode(ENCODER, e))?;

    // PNG samples are big-endian; PIXL holds 16-bit data in native order.
    if img.depth == Depth::Sixteen && cfg!(target_endian = "little") {
        let mut be = img.data.clone();
        for pair in be.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        writer
            .write_image_data(&be)
            .map_err(|e| PixlError::encode(ENCODER, e))?;
    } else {
        writer
            .write_image_data(&img.data)
            .map_err(|e| PixlError::encode(ENCODER, e))?;
    }

    writer.finish().map_err(|e| PixlError::encode(ENCODER, e))?;

    // The chunks the crate does not write, in the order the specification
    // lists them.
    let mut extra = Vec::new();
    if let Some(cicp) = meta.cicp {
        // A PNG holds RGB samples, so the matrix is identity by the spec.
        extra.push(chunk(
            b"cICP",
            &[cicp.primaries, cicp.transfer, 0, u8::from(cicp.full_range)],
        ));
    }
    if let Some(peak) = meta.peak_nits.filter(|n| *n > 0.0) {
        let fall = meta.frame_average_nits.filter(|n| *n > 0.0).unwrap_or(0.0);
        let unit = |nits: f32| {
            ((nits as f64 * 10_000.0).round().clamp(0.0, u32::MAX as f64) as u32).to_be_bytes()
        };
        let mut payload = Vec::with_capacity(8);
        payload.extend_from_slice(&unit(peak));
        payload.extend_from_slice(&unit(fall));
        extra.push(chunk(b"cLLI", &payload));
    }
    if extra.is_empty() {
        return Ok(out);
    }
    Ok(splice_after_ihdr(out, &extra))
}

/// One PNG chunk: length, type, data, CRC-32 over type and data.
fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut c = Vec::with_capacity(12 + data.len());
    c.extend_from_slice(&(data.len() as u32).to_be_bytes());
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    c.extend_from_slice(&crc.sum().to_be_bytes());
    c
}

/// Insert chunks straight after IHDR (signature 8 bytes + IHDR 25 bytes).
fn splice_after_ihdr(mut png: Vec<u8>, chunks: &[Vec<u8>]) -> Vec<u8> {
    const AFTER_IHDR: usize = 8 + 25;
    let tail = png.split_off(AFTER_IHDR);
    for c in chunks {
        png.extend_from_slice(c);
    }
    png.extend_from_slice(&tail);
    png
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Cicp;

    /// Every filter and compression, 8 and 16 bit, one to four channels:
    /// what a decoder reads is what was given (16-bit big-endian).
    #[test]
    fn every_filter_and_compression_round_trips() {
        let (width, height) = (13u32, 7u32);
        for channels in 1..=4u8 {
            for depth in [Depth::Eight, Depth::Sixteen] {
                let bytes = match depth {
                    Depth::Eight => 1,
                    Depth::Sixteen | Depth::F32 => 2,
                };
                let n = (width * height) as usize * channels as usize * bytes;
                let data: Vec<u8> = (0..n).map(|i| (i * i * 31 + i * 7) as u8).collect();
                let img = Image {
                    width,
                    height,
                    channels,
                    depth,
                    data: data.clone(),
                    meta: Meta::default(),
                };
                let want: Vec<u8> = match depth {
                    Depth::Eight => data,
                    Depth::Sixteen | Depth::F32 => data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .flat_map(|c| u16::from_ne_bytes([c[0], c[1]]).to_be_bytes())
                        .collect(),
                };
                for compression in [
                    PngCompression::Fast,
                    PngCompression::Balanced,
                    PngCompression::Best,
                ] {
                    for filter in [
                        PngFilter::NoFilter,
                        PngFilter::Sub,
                        PngFilter::Up,
                        PngFilter::Average,
                        PngFilter::Paeth,
                        PngFilter::Adaptive,
                    ] {
                        let png = encode(&img, compression, filter, &Meta::default()).unwrap();
                        let mut reader = png::Decoder::new(std::io::Cursor::new(png))
                            .read_info()
                            .unwrap();
                        let mut got = vec![0; want.len()];
                        reader.next_frame(&mut got).unwrap();
                        assert_eq!(got, want, "{channels} {depth:?} {compression:?} {filter:?}");
                    }
                }
            }
        }
    }

    /// cICP and cLLI as PNG (third edition) lays them out, straight after
    /// IHDR, each with its CRC.
    #[test]
    fn cicp_and_clli_are_laid_out_as_the_specification_says() {
        // The specification's CRC-32, bit by bit.
        fn crc(bytes: &[u8]) -> [u8; 4] {
            let mut c = u32::MAX;
            for &b in bytes {
                c ^= u32::from(b);
                for _ in 0..8 {
                    c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
                }
            }
            (!c).to_be_bytes()
        }
        let img = Image {
            width: 1,
            height: 1,
            channels: 3,
            depth: Depth::Eight,
            data: vec![1, 2, 3],
            meta: Meta::default(),
        };
        let meta = Meta {
            cicp: Some(Cicp {
                primaries: 9,
                transfer: 16,
                matrix: 9,
                full_range: true,
            }),
            peak_nits: Some(1000.0),
            frame_average_nits: Some(400.0),
            ..Meta::default()
        };
        let png = encode(&img, PngCompression::Fast, PngFilter::NoFilter, &meta).unwrap();
        // Primaries, transfer, the identity matrix (RGB), full range; then
        // MaxCLL and MaxFALL in 0.0001 cd/m².
        let mut want = Vec::new();
        for (kind, data) in [
            (b"cICP", vec![9, 16, 0, 1]),
            (
                b"cLLI",
                [10_000_000u32.to_be_bytes(), 4_000_000u32.to_be_bytes()].concat(),
            ),
        ] {
            want.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let body = [&kind[..], &data].concat();
            want.extend_from_slice(&body);
            want.extend_from_slice(&crc(&body));
        }
        assert_eq!(&png[33..33 + want.len()], &want[..]);
    }
}
