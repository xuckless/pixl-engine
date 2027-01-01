//! PNG decoding. Keeps the file's native colour type and bit depth — PIXL does
//! not inflate everything to RGBA8 the way a convenience API would.

use crate::color::Cicp;
use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::{self, Meta};
use crate::request::{Depth, InputFormat};
use crate::source_info::PngInfo;

/// [`decode_png`], refusing a frame the cap does not admit from its IHDR,
/// before the output buffer is allocated.
pub(crate) fn decode_png_capped(data: &[u8], cap: Cap<'_>) -> Result<Image, PixlError> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    // Expand palette, sub-byte greyscale and tRNS into real samples; leave 16-bit
    // at 16-bit and never invent an alpha channel that wasn't there.
    decoder.set_transformations(png::Transformations::EXPAND);

    let mut reader = decoder
        .read_info()
        .map_err(|e| PixlError::decode(InputFormat::Png, e))?;

    cap.check(
        u64::from(reader.info().width),
        u64::from(reader.info().height),
    )?;
    if reader.info().animation_control.is_some() {
        return Err(PixlError::unsupported(
            "animated png",
            "this file is an animation; this call reads one picture and will not silently pick a frame",
        ));
    }
    let meta = png_meta(data, reader.info())?;

    let size = reader.output_buffer_size().ok_or_else(|| {
        PixlError::decode(
            InputFormat::Png,
            "the decoded image would not fit in memory on this platform",
        )
    })?;
    let mut buf = vec![0u8; size];
    let frame = reader
        .next_frame(&mut buf)
        .map_err(|e| PixlError::decode(InputFormat::Png, e))?;
    buf.truncate(frame.buffer_size());

    let channels = frame.color_type.samples() as u8;
    let depth = match frame.bit_depth {
        png::BitDepth::Sixteen => Depth::Sixteen,
        _ => Depth::Eight,
    };

    // PNG stores 16-bit samples big-endian; the rest of PIXL works in native order.
    if depth == Depth::Sixteen && cfg!(target_endian = "little") {
        for pair in buf.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }

    super::complete(
        Image {
            width: frame.width,
            height: frame.height,
            channels,
            depth,
            data: buf,
            meta,
        },
        InputFormat::Png,
    )
}

/// What the file says about its own encoding, from the header the decoder has
/// already parsed.
pub(crate) fn png_info(info: &png::Info<'_>) -> PngInfo {
    PngInfo {
        bit_depth: info.bit_depth as u8,
        color_type: format!("{:?}", info.color_type),
        interlaced: info.interlaced,
        has_palette: info.palette.is_some(),
    }
}

/// The largest XMP packet inflated from a compressed iTXt chunk: the png
/// crate's own chunk limit, far past any real packet.
const MAX_XMP_BYTES: usize = 64 << 20;

/// `eXIf` and `iTXt` may follow the image data, which `read_info` stops at.
/// When one does, every chunk of the two kinds is parsed again, ahead of an
/// empty `IDAT` behind a fixed 1×1 header, so no image data is inflated.
fn late_text(data: &[u8]) -> Result<Option<png::Info<'static>>, PixlError> {
    // Signature, then `IHDR`: 1×1, 8-bit grey.
    let mut head =
        b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\0\0\x01\0\0\0\x01\x08\0\0\0\0\x3a\x7e\x9b\x55".to_vec();
    let (mut at, mut past_image, mut late) = (8usize, false, false);
    while let Some(header) = data.get(at..at.saturating_add(8)) {
        let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let end = at.saturating_add(length).saturating_add(12);
        let Some(chunk) = data.get(at..end) else {
            break;
        };
        match &header[4..] {
            b"IEND" => break,
            b"IDAT" => past_image = true,
            b"eXIf" | b"iTXt" => {
                late |= past_image;
                head.extend_from_slice(chunk);
            }
            _ => {}
        }
        at = end;
    }
    if !late {
        return Ok(None);
    }
    head.extend_from_slice(b"\0\0\0\0IDAT\x35\xaf\x06\x1e");
    let reader = png::Decoder::new(std::io::Cursor::new(head))
        .read_info()
        .map_err(|e| PixlError::decode(InputFormat::Png, e))?;
    Ok(Some(reader.info().clone()))
}

/// What a PNG says about itself: `info` is the header pass's, `data` the
/// file, for the chunks after the image.
pub(crate) fn png_meta(data: &[u8], info: &png::Info<'_>) -> Result<Meta, PixlError> {
    let late = late_text(data)?;
    let text = late.as_ref().unwrap_or(info);
    let exif = text
        .exif_metadata
        .as_ref()
        .map(|b| metadata::tiff_from_jpeg_app1(b).to_vec())
        .filter(|b| !b.is_empty());
    let icc = info
        .icc_profile
        .as_ref()
        .map(|b| b.to_vec())
        .filter(|b| !b.is_empty());
    let xmp = text
        .utf8_text
        .iter()
        .find(|c| c.keyword == "XML:com.adobe.xmp")
        .map(|chunk| {
            let mut chunk = chunk.clone();
            chunk
                .decompress_text_with_limit(MAX_XMP_BYTES)
                .and_then(|()| chunk.get_text())
                .map(String::into_bytes)
                .map_err(|e| {
                    PixlError::metadata(
                        "png",
                        format!(
                            "the XMP iTXt chunk does not inflate within {MAX_XMP_BYTES} bytes: {e}"
                        ),
                    )
                })
        })
        .transpose()?;

    // A `cICP` chunk is the modern, unambiguous way a PNG states its colour.
    let cicp = info.coding_independent_code_points.map(|c| Cicp {
        primaries: c.color_primaries,
        transfer: c.transfer_function,
        matrix: c.matrix_coefficients,
        full_range: c.is_video_full_range_image,
    });

    // Luminance signalling from the PNG third edition chunks. `cLLI` states the
    // content's own peak in units of 0.0001 cd/m²; `mDCV` states the mastering
    // display's, which is the fallback HDR tooling uses when MaxCLL is absent.
    let peak_nits = info
        .content_light_level
        .map(|c| c.max_content_light_level as f32 / 10_000.0)
        .filter(|n| *n > 0.0)
        .or_else(|| {
            info.mastering_display_color_volume
                .map(|m| m.max_luminance as f32 / 10_000.0)
                .filter(|n| *n > 0.0)
        });

    let frame_average_nits = info
        .content_light_level
        .map(|c| c.max_frame_average_light_level as f32 / 10_000.0)
        .filter(|n| *n > 0.0);

    Ok(Meta {
        exif,
        icc,
        xmp,
        cicp,
        // PNG has no standard IPTC chunk.
        iptc: None,
        peak_nits,
        frame_average_nits,
        linear_hdr: false,
        chroma_siting: None,
        camera_planes: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Source;
    use std::io::Write;

    fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut crc = flate2::Crc::new();
        crc.update(kind);
        crc.update(data);
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        out.extend_from_slice(&crc.sum().to_be_bytes());
        out
    }

    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(data).unwrap();
        z.finish().unwrap()
    }

    /// A PNG of `lines` (filtered scanlines, filter byte included), with the
    /// chunks before and after its one `IDAT`.
    fn png(
        (width, height, depth, colour, interlace): (u32, u32, u8, u8, u8),
        before: &[Vec<u8>],
        lines: &[u8],
        after: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut header = [width.to_be_bytes(), height.to_be_bytes()].concat();
        header.extend_from_slice(&[depth, colour, 0, 0, interlace]);
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        out.extend(chunk(b"IHDR", &header));
        out.extend(before.concat());
        out.extend(chunk(b"IDAT", &zlib(lines)));
        out.extend(after.concat());
        out.extend(chunk(b"IEND", &[]));
        out
    }

    fn native16(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }

    /// The expansion the PNG specification states for each colour type: what
    /// a decode returns, and what a probe must say it returns.
    #[test]
    fn every_colour_type_probes_as_it_decodes() {
        const PLTE: &[u8] = &[10, 20, 30, 40, 50, 60];
        let plte = || chunk(b"PLTE", PLTE);
        let trns = |d: &[u8]| chunk(b"tRNS", d);
        type Row = ((u32, u8, u8), Vec<Vec<u8>>, Vec<u8>, u8, Depth, Vec<u8>);
        let rows: Vec<Row> = vec![
            (
                (8, 1, 0),
                vec![],
                vec![0b1010_0101],
                1,
                Depth::Eight,
                vec![255, 0, 255, 0, 0, 255, 0, 255],
            ),
            (
                (4, 2, 0),
                vec![],
                vec![0b0001_1011],
                1,
                Depth::Eight,
                vec![0, 85, 170, 255],
            ),
            (
                (2, 4, 0),
                vec![],
                vec![0x3c],
                1,
                Depth::Eight,
                vec![51, 204],
            ),
            (
                (2, 8, 0),
                vec![],
                vec![7, 200],
                1,
                Depth::Eight,
                vec![7, 200],
            ),
            (
                (2, 16, 0),
                vec![],
                vec![0x12, 0x34, 0xab, 0xcd],
                1,
                Depth::Sixteen,
                native16(&[0x1234, 0xabcd]),
            ),
            (
                (2, 8, 0),
                vec![trns(&[0, 7])],
                vec![7, 200],
                2,
                Depth::Eight,
                vec![7, 0, 200, 255],
            ),
            (
                (2, 8, 2),
                vec![trns(&[0, 1, 0, 2, 0, 3])],
                vec![1, 2, 3, 4, 5, 6],
                4,
                Depth::Eight,
                vec![1, 2, 3, 0, 4, 5, 6, 255],
            ),
            (
                (2, 8, 3),
                vec![plte()],
                vec![0, 1],
                3,
                Depth::Eight,
                PLTE.to_vec(),
            ),
            (
                (2, 8, 3),
                vec![plte(), trns(&[128])],
                vec![0, 1],
                4,
                Depth::Eight,
                vec![10, 20, 30, 128, 40, 50, 60, 255],
            ),
            (
                (2, 8, 4),
                vec![],
                vec![5, 6, 7, 8],
                2,
                Depth::Eight,
                vec![5, 6, 7, 8],
            ),
            (
                (1, 16, 6),
                vec![],
                vec![0, 1, 0, 2, 0, 3, 0, 4],
                4,
                Depth::Sixteen,
                native16(&[1, 2, 3, 4]),
            ),
        ];
        for ((width, depth, colour), before, row, channels, out_depth, want) in rows {
            let lines = [vec![0], row].concat();
            let file = png((width, 1, depth, colour, 0), &before, &lines, &[]);
            let case = format!(
                "colour type {colour} at {depth} bits, {} chunks",
                before.len()
            );
            let img = decode_png_capped(&file, Cap::NONE).unwrap();
            assert_eq!((img.channels, img.depth), (channels, out_depth), "{case}");
            assert_eq!(img.data, want, "{case}");
            let info = crate::probe(Source::Bytes(file)).unwrap();
            assert_eq!((info.channels, info.depth), (channels, out_depth), "{case}");
            assert_eq!(info.png.map(|p| p.bit_depth), Some(depth), "{case}");
        }
    }

    #[test]
    fn adam7_passes_land_where_the_specification_puts_them() {
        let mut lines = Vec::new();
        // (x start, y start, x step, y step) of the seven passes.
        for (x0, y0, dx, dy) in [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ] {
            for y in (y0..8u8).step_by(dy) {
                lines.push(0);
                lines.extend((x0..8u8).step_by(dx).map(|x| y * 8 + x));
            }
        }
        let img = decode_png_capped(&png((8, 8, 8, 0, 1), &[], &lines, &[]), Cap::NONE).unwrap();
        assert_eq!(img.data, (0..64).collect::<Vec<u8>>());
    }

    /// cICP is four code points; cLLI and mDCV state cd/m² in units of
    /// 0.0001 (PNG third edition).
    #[test]
    fn colour_chunks_read_as_the_specification_states_them() {
        let grey = |before: &[Vec<u8>]| {
            decode_png_capped(&png((1, 1, 8, 2, 0), before, &[0, 1, 2, 3], &[]), Cap::NONE)
                .unwrap()
                .meta
        };
        let light = [10_000_000u32.to_be_bytes(), 4_000_000u32.to_be_bytes()].concat();
        let meta = grey(&[chunk(b"cICP", &[9, 16, 0, 1]), chunk(b"cLLI", &light)]);
        let cicp = meta.cicp.unwrap();
        assert_eq!(
            (cicp.primaries, cicp.transfer, cicp.matrix, cicp.full_range),
            (9, 16, 0, true)
        );
        assert_eq!(
            (meta.peak_nits, meta.frame_average_nits),
            (Some(1000.0), Some(400.0))
        );

        let mut mastering = vec![0u8; 16];
        mastering.extend_from_slice(&40_000_000u32.to_be_bytes());
        mastering.extend_from_slice(&50u32.to_be_bytes());
        assert_eq!(grey(&[chunk(b"mDCV", &mastering)]).peak_nits, Some(4000.0));
    }

    /// A TIFF block stating Orientation 6, big-endian.
    const EXIF: &[u8] = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";

    fn xmp_chunk(packet: &[u8]) -> Vec<u8> {
        let mut data = b"XML:com.adobe.xmp\0\x01\0\0\0".to_vec();
        data.extend(zlib(packet));
        chunk(b"iTXt", &data)
    }

    #[test]
    fn metadata_after_the_image_data_is_read() {
        let prefixed = [b"Exif\0\0".as_slice(), EXIF].concat();
        for exif in [EXIF, &prefixed] {
            let file = png(
                (1, 1, 8, 0, 0),
                &[],
                &[0, 9],
                &[chunk(b"eXIf", exif), xmp_chunk(b"<x:xmpmeta/>")],
            );
            let meta = decode_png_capped(&file, Cap::NONE).unwrap().meta;
            assert_eq!(meta.exif.as_deref(), Some(EXIF));
            assert_eq!(meta.xmp.as_deref(), Some(b"<x:xmpmeta/>".as_slice()));
            let info = crate::probe(Source::Bytes(file)).unwrap();
            assert_eq!(info.orientation, Some(6));
            assert!(info.has_xmp);
        }
    }

    #[test]
    fn an_xmp_packet_is_inflated_no_further_than_its_maximum() {
        let file = |n: usize| png((1, 1, 8, 0, 0), &[xmp_chunk(&vec![b' '; n])], &[0, 9], &[]);
        let at = decode_png_capped(&file(MAX_XMP_BYTES), Cap::NONE).unwrap();
        assert_eq!(at.meta.xmp.map(|x| x.len()), Some(MAX_XMP_BYTES));
        for refused in [
            decode_png_capped(&file(MAX_XMP_BYTES + 1), Cap::NONE).err(),
            crate::probe(Source::Bytes(file(MAX_XMP_BYTES + 1))).err(),
        ] {
            assert!(
                matches!(refused, Some(PixlError::Metadata { .. })),
                "{refused:?}"
            );
        }
    }

    #[test]
    fn an_animated_png_is_refused() {
        // acTL: two frames, played forever.
        let actl = chunk(b"acTL", &[0, 0, 0, 2, 0, 0, 0, 0]);
        let file = png((1, 1, 8, 0, 0), &[actl], &[0, 9], &[]);
        match decode_png_capped(&file, Cap::NONE) {
            Err(PixlError::Unsupported { operation, .. }) => assert_eq!(operation, "animated png"),
            other => panic!("{:?}", other.map(|i| i.width)),
        }
    }
}
