//! JPEG decoding via libjpeg-turbo.

use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::{self, Meta};
use crate::request::{DecodeReduce, Depth, InputFormat, Subsampling};
use crate::source_info::{self, JpegInfo};

/// The most scans a JPEG may carry. Every scan is a pass over the whole
/// frame, so a file of tiny repeated scans multiplies the decode time past
/// what the pixel cap bounds, with no cancel inside it. Progressive encoders
/// write about ten.
const MAX_SCANS: usize = 500;

/// Refuses a JPEG with more than [`MAX_SCANS`] scans, walking the markers as
/// libjpeg does (stray bytes and fill bytes skipped, stop at `EOI`). Run
/// before libjpeg-turbo is given a file to decode.
pub(crate) fn check_scans(data: &[u8]) -> Result<(), PixlError> {
    let (mut at, mut scans) = (2usize, 0usize);
    while let Some(skip) = data
        .get(at..)
        .and_then(|rest| rest.iter().position(|&b| b == 0xFF))
    {
        at += skip + 1;
        while data.get(at) == Some(&0xFF) {
            at += 1;
        }
        let Some(&marker) = data.get(at) else {
            break;
        };
        at += 1;
        match marker {
            // A stuffed byte and the markers with no segment.
            0x00 | 0x01 | 0xD0..=0xD8 => {}
            0xD9 => break,
            _ => {
                scans += usize::from(marker == 0xDA);
                if scans > MAX_SCANS {
                    return Err(PixlError::decode(
                        InputFormat::Jpeg,
                        format!("more than {MAX_SCANS} scans"),
                    ));
                }
                let Some(length) = data.get(at..at + 2) else {
                    break;
                };
                at += usize::from(u16::from_be_bytes([length[0], length[1]]));
            }
        }
    }
    Ok(())
}

/// [`decode_jpeg_capped`] at the caller's reduction (OBS-1): `None` is the
/// full-size decode, unchanged; `Some` is libjpeg-turbo's scaled inverse DCT,
/// `ceil(w / d) × ceil(h / d)`, refused by `decode_reduce` for a lossless
/// JPEG (which libjpeg-turbo cannot scale). The cap holds the frame that is
/// decoded, the reduced one.
pub(crate) fn decode_jpeg_reduced(
    data: &[u8],
    cap: Cap<'_>,
    reduce: Option<DecodeReduce>,
) -> Result<Image, PixlError> {
    let Some(reduce) = reduce else {
        return decode_jpeg_capped(data, cap);
    };
    let mut decompressor = turbojpeg::Decompressor::new()
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("turbojpeg: {e}")))?;
    let header = decompressor
        .read_header(data)
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("turbojpeg header: {e}")))?;
    if header.is_lossless {
        return Err(PixlError::invalid(
            "decode_reduce",
            "this JPEG is lossless (SOF3), which has no DCT to scale — set decode_reduce to None",
        ));
    }
    let factor = match reduce {
        DecodeReduce::Half => turbojpeg::ScalingFactor::ONE_HALF,
        DecodeReduce::Quarter => turbojpeg::ScalingFactor::ONE_QUARTER,
        DecodeReduce::Eighth => turbojpeg::ScalingFactor::ONE_EIGHTH,
    };
    let scaled = header.scaled(factor);
    cap.check(scaled.width as u64, scaled.height as u64)?;
    check_scans(data)?;
    decompressor
        .set_scaling_factor(factor)
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("turbojpeg: {e}")))?;

    let (format, channels) = if header.subsamp == turbojpeg::Subsamp::Gray {
        (turbojpeg::PixelFormat::GRAY, 1u8)
    } else {
        (turbojpeg::PixelFormat::RGB, 3u8)
    };
    let pitch = scaled.width * channels as usize;
    let mut out = turbojpeg::Image {
        pixels: vec![0u8; pitch * scaled.height],
        width: scaled.width,
        pitch,
        height: scaled.height,
        format,
    };
    decompressor
        .decompress(data, out.as_deref_mut())
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("turbojpeg: {e}")))?;

    super::complete(
        Image {
            width: scaled.width as u32,
            height: scaled.height as u32,
            channels,
            depth: Depth::Eight,
            data: out.pixels,
            meta: jpeg_meta(data)?,
        },
        InputFormat::Jpeg,
    )
}

/// Decode a JPEG, refusing a frame the cap does not admit before
/// libjpeg-turbo allocates it.
pub(crate) fn decode_jpeg_capped(data: &[u8], cap: Cap<'_>) -> Result<Image, PixlError> {
    let header = turbojpeg::read_header(data)
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("turbojpeg header: {e}")))?;
    cap.check(header.width as u64, header.height as u64)?;
    check_scans(data)?;

    // Keep greyscale greyscale; everything else comes out as interleaved RGB.
    let (format, channels) = if header.subsamp == turbojpeg::Subsamp::Gray {
        (turbojpeg::PixelFormat::GRAY, 1u8)
    } else {
        (turbojpeg::PixelFormat::RGB, 3u8)
    };

    let decoded = turbojpeg::decompress(data, format)
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("turbojpeg: {e}")))?;

    let width = decoded.width as u32;
    let height = decoded.height as u32;
    let row = width as usize * channels as usize;
    let pixels = super::strip_padding(&decoded.pixels, decoded.pitch, row, height as usize);

    super::complete(
        Image {
            width,
            height,
            channels,
            depth: Depth::Eight,
            data: pixels,
            meta: jpeg_meta(data)?,
        },
        InputFormat::Jpeg,
    )
}

/// One packet from a main XMP packet and its extended one, which is a second
/// XML document: the extension's `rdf:Description` elements go to the end of
/// the main `rdf:RDF`, each with the namespaces the extension's outer
/// elements declared, and the main packet's `HasExtendedXMP` is dropped. A
/// scanner over machine-written packets, like the gain map's.
fn merge_extended_xmp(main: &[u8], extended: &[u8], guid: &[u8]) -> Result<Vec<u8>, String> {
    fn text(b: &[u8]) -> Result<&str, String> {
        std::str::from_utf8(b).map_err(|e| format!("an XMP packet is not UTF-8: {e}"))
    }
    let (main, extended, guid) = (text(main)?, text(extended)?, text(guid)?);
    let no_rdf = |which: &str| format!("the {which} XMP packet has no rdf:RDF element to merge");

    let open = extended
        .find("<rdf:RDF")
        .ok_or_else(|| no_rdf("extended"))?;
    let body_at = open
        + extended[open..]
            .find('>')
            .ok_or_else(|| no_rdf("extended"))?
        + 1;
    let body_end = extended
        .rfind("</rdf:RDF>")
        .filter(|&e| e >= body_at)
        .ok_or_else(|| no_rdf("extended"))?;
    // `xmlns:p="uri"` on the elements around the body.
    let mut outer = &extended[..body_at];
    let mut namespaces: Vec<(&str, &str)> = Vec::new();
    while let Some(i) = outer.find("xmlns:") {
        let from = &outer[i..];
        let quote_at = from
            .find(['"', '\''])
            .ok_or_else(|| "an unquoted XMP namespace".to_string())?;
        let quote = &from[quote_at..=quote_at];
        let end = quote_at
            + 1
            + from[quote_at + 1..]
                .find(quote)
                .ok_or_else(|| "an unclosed XMP namespace".to_string())?
            + 1;
        let name = from[..quote_at].trim_end_matches(['=', ' ', '\t', '\r', '\n']);
        // A prefix declared twice keeps the inner declaration: one start
        // tag may not state it twice.
        match namespaces.iter_mut().find(|(n, _)| *n == name) {
            Some(outer_one) => outer_one.1 = &from[..end],
            None => namespaces.push((name, &from[..end])),
        }
        outer = &from[end..];
    }

    const DESCRIPTION: &str = "<rdf:Description";
    let mut parts = extended[body_at..body_end].split(DESCRIPTION);
    let mut body = parts.next().unwrap_or_default().to_string();
    for part in parts {
        body.push_str(DESCRIPTION);
        let tag = &part[..part.find('>').unwrap_or(part.len())];
        for (name, declaration) in &namespaces {
            // `rdf` is in scope in the main packet's own rdf:RDF.
            if *name != "xmlns:rdf" && !tag.contains(&format!("{name}=")) {
                body.push(' ');
                body.push_str(declaration);
            }
        }
        body.push_str(part);
    }

    let mut main = main.to_string();
    // The property names a packet that is no longer apart: an attribute
    // (`p:HasExtendedXMP="guid"`) or an element.
    let at = main
        .find("HasExtendedXMP")
        .ok_or_else(|| "the main XMP packet names no HasExtendedXMP".to_string())?;
    let start = main[..at]
        .rfind([' ', '\t', '\r', '\n', '<'])
        .ok_or_else(|| "a malformed HasExtendedXMP".to_string())?;
    let value = at
        + main[at..]
            .find(guid)
            .ok_or_else(|| "HasExtendedXMP states another GUID".to_string())?
        + guid.len();
    let end = if main[start..].starts_with('<') {
        value
            + main[value..]
                .find('>')
                .ok_or_else(|| "a malformed HasExtendedXMP".to_string())?
            + 1
    } else {
        // The closing quote.
        value + 1
    };
    if !main.is_char_boundary(end) {
        return Err("a malformed HasExtendedXMP".to_string());
    }
    main.replace_range(start..end, "");
    let close = main.rfind("</rdf:RDF>").ok_or_else(|| no_rdf("main"))?;
    main.insert_str(close, &body);
    Ok(main.into_bytes())
}

/// Pull EXIF, ICC and XMP out of a JPEG's APP segments.
///
/// JPEG has no CICP equivalent — colour is either an ICC profile in APP2 or
/// nothing, in which case sRGB is the documented assumption.
pub fn jpeg_meta(data: &[u8]) -> Result<Meta, PixlError> {
    use img_parts::jpeg::Jpeg;
    use img_parts::{ImageEXIF, ImageICC};

    let jpeg = Jpeg::from_bytes(img_parts::Bytes::copy_from_slice(data))
        .map_err(|e| PixlError::metadata("jpeg", e))?;

    let exif = jpeg
        .exif()
        .map(|b| metadata::tiff_from_jpeg_app1(&b).to_vec())
        .filter(|b| !b.is_empty());
    let icc = jpeg
        .icc_profile()
        .map(|b| b.to_vec())
        .filter(|b| !b.is_empty());

    // img-parts has no XMP accessor; XMP lives in an APP1 segment behind its own
    // namespace identifier.
    let mut xmp = jpeg
        .segments()
        .iter()
        .filter(|s| s.marker() == 0xE1)
        .find_map(|s| {
            s.contents()
                .strip_prefix(metadata::JPEG_XMP_PREFIX)
                .map(<[u8]>::to_vec)
        });

    // A packet too large for one segment continues in extended-XMP APP1
    // segments (GUID, total length, offset, chunk). Reassemble it onto the
    // main packet by offset — dropping it, as before, kept the main
    // packet's HasExtendedXMP GUID pointing at data PIXL never carried.
    let exts: Vec<&[u8]> = jpeg
        .segments()
        .iter()
        .filter(|s| s.marker() == 0xE1)
        .filter_map(|s| s.contents().strip_prefix(metadata::JPEG_XMP_EXT_PREFIX))
        .collect();
    if !exts.is_empty() {
        let bad = |detail: String| PixlError::metadata("jpeg", detail);
        let main = xmp.take().ok_or_else(|| {
            bad("extended XMP segments with no main XMP packet to continue".into())
        })?;
        let mut chunks: Vec<(u32, &[u8])> = Vec::with_capacity(exts.len());
        let (mut guid, mut full_len) = (None, None);
        for c in &exts {
            let Some(chunk) = c.get(40..) else {
                return Err(bad(
                    "an extended XMP segment too short for its header".into()
                ));
            };
            let this_guid = &c[..32];
            let this_full = u32::from_be_bytes([c[32], c[33], c[34], c[35]]);
            let offset = u32::from_be_bytes([c[36], c[37], c[38], c[39]]);
            match guid {
                None => {
                    guid = Some(this_guid);
                    full_len = Some(this_full);
                }
                Some(g) if g == this_guid && full_len == Some(this_full) => {}
                _ => {
                    return Err(bad(
                        "extended XMP segments disagree on their GUID or total length".into(),
                    ));
                }
            }
            chunks.push((offset, chunk));
        }
        let Some((guid, full_len)) = guid.zip(full_len) else {
            return Err(bad("extended XMP segments carried no chunk".into()));
        };
        if !main.windows(32).any(|w| w == guid) {
            return Err(bad(format!(
                "extended XMP segments name GUID {} the main packet does not state (HasExtendedXMP)",
                String::from_utf8_lossy(guid)
            )));
        }
        chunks.sort_by_key(|&(offset, _)| offset);
        let mut extended = Vec::new();
        let mut covered = 0u64;
        for (offset, chunk) in &chunks {
            if u64::from(*offset) != covered {
                return Err(bad(format!(
                    "extended XMP chunks gap or overlap at offset {offset} ({} covered)",
                    covered
                )));
            }
            covered += chunk.len() as u64;
            extended.extend_from_slice(chunk);
        }
        if covered != u64::from(full_len) {
            return Err(bad(format!(
                "extended XMP chunks carry {covered} bytes of the {full_len} stated"
            )));
        }
        xmp = Some(merge_extended_xmp(&main, &extended, guid).map_err(bad)?);
    }

    // IPTC lives in an APP13 Photoshop resource block, behind other resources
    // Photoshop keeps for itself; only the IIM stream is lifted out.
    let iptc = jpeg
        .segments()
        .iter()
        .filter(|s| s.marker() == 0xED)
        .find_map(|s| {
            s.contents()
                .strip_prefix(metadata::PHOTOSHOP_PREFIX)
                .and_then(metadata::iptc_from_photoshop_block)
        });

    Ok(Meta {
        exif,
        icc,
        xmp,
        cicp: None,
        iptc,
        peak_nits: None,
        frame_average_nits: None,
        linear_hdr: false,
        chroma_siting: None,
        camera_planes: None,
    })
}

// ── Encoding record ───────────────────────────────────────────────────────────

/// What the file says about its own encoding: quantisation tables (and the
/// quality that produced them, when one did), subsampling, scan structure,
/// Huffman optimisation and restart interval. Walks the segments before the
/// first scan; for a progressive file, tables defined between later scans are
/// not inspected, which only matters for `optimized_huffman` (libjpeg always
/// optimises progressive output anyway).
pub(crate) fn jpeg_info(data: &[u8]) -> Result<JpegInfo, PixlError> {
    use img_parts::jpeg::Jpeg;

    let header = turbojpeg::read_header(data)
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("turbojpeg header: {e}")))?;
    // 4:4:0, 4:1:1 and 4:4:1 decode fine but no `Encode::Jpeg` writes them, so
    // they are reported as no representable subsampling rather than refused —
    // a probe must never fail because of an encoding the sink cannot reproduce.
    let subsampling = match header.subsamp {
        turbojpeg::Subsamp::None => Some(Subsampling::None),
        turbojpeg::Subsamp::Sub2x1 => Some(Subsampling::Half),
        turbojpeg::Subsamp::Sub2x2 => Some(Subsampling::Quarter),
        turbojpeg::Subsamp::Gray => Some(Subsampling::Grey),
        _ => None,
    };

    let jpeg = Jpeg::from_bytes(img_parts::Bytes::copy_from_slice(data))
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("segment walk: {e}")))?;

    // Quantisation tables by id, as read (zigzag order).
    let mut tables: Vec<(u8, [u16; 64])> = Vec::new();
    let mut progressive = false;
    // The frame header: its component count and each one's table.
    let mut frame: Option<&[u8]> = None;
    let mut optimized_huffman = false;
    let mut restart_interval = 0u16;

    for segment in jpeg.segments() {
        let body: &[u8] = segment.contents();
        match segment.marker() {
            0xDB => tables.extend(read_dqt(body)?),
            // SOF0 baseline, SOF1 extended sequential, SOF2 progressive, and the
            // arithmetic / lossless / hierarchical frames. Byte 5 is the
            // component count in every one of them.
            0xC2 | 0xC6 | 0xCA | 0xCE => {
                progressive = true;
                frame = Some(body);
            }
            0xC0 | 0xC1 | 0xC3 | 0xC5 | 0xC7 | 0xC9 | 0xCB | 0xCD | 0xCF => {
                frame = Some(body);
            }
            0xC4 if !dht_is_standard(body)? => optimized_huffman = true,
            0xDD => {
                restart_interval = body
                    .get(0..2)
                    .map(|b| u16::from_be_bytes([b[0], b[1]]))
                    .ok_or_else(|| {
                        PixlError::decode(InputFormat::Jpeg, "a DRI segment shorter than 2 bytes")
                    })?;
            }
            _ => {}
        }
    }

    let components = frame.and_then(|f| f.get(5).copied()).ok_or_else(|| {
        PixlError::decode(
            InputFormat::Jpeg,
            "no frame header (SOFn) before the first scan",
        )
    })?;
    // A lossless JPEG has no quantisation tables and no DCT quality: its
    // record states none (empty luma, no quality), never a refusal — a probe
    // must not fail on an encoding the sink cannot reproduce, and the
    // decode-side refusal of a reduced decode names `decode_reduce`.
    let luma = if header.is_lossless {
        [0u16; 64]
    } else {
        tables
            .iter()
            .find(|(id, _)| *id == 0)
            .map(|(_, t)| source_info::unzigzag(t))
            .ok_or_else(|| {
                PixlError::decode(InputFormat::Jpeg, "no quantisation table with id 0 (luma)")
            })?
    };
    let chroma = tables
        .iter()
        .find(|(id, _)| *id == 1)
        .map(|(_, t)| source_info::unzigzag(t));
    // libjpeg writes tables 0 and 1 only. A file with a third table was not made
    // by scaling the standard pair, whatever its first two tables look like.
    let quality = if header.is_lossless || tables.iter().any(|(id, _)| *id > 1) {
        None
    } else {
        // Exact only when each component quantises with the table an
        // encode at that quality would give it: the first with K.1, every
        // other with one K.2 table. After the frame header's six bytes, a
        // component is three, its table last.
        let used: Vec<Option<[u16; 64]>> = frame
            .and_then(|f| f.get(6..))
            .unwrap_or_default()
            .as_chunks::<3>()
            .0
            .iter()
            .take(usize::from(components))
            .map(|c| {
                tables
                    .iter()
                    .find(|(id, _)| *id == c[2])
                    .map(|(_, t)| source_info::unzigzag(t))
            })
            .collect();
        match used.split_first() {
            Some((Some(y), rest)) if rest.iter().all(|t| t.is_some() && *t == rest[0]) => {
                source_info::invert_quality(y, rest.first().and_then(Option::as_ref))
            }
            _ => None,
        }
    };

    Ok(JpegInfo {
        quality,
        luma_quant_table: if header.is_lossless {
            Vec::new()
        } else {
            luma.to_vec()
        },
        chroma_quant_table: chroma.map(|t| t.to_vec()),
        subsampling,
        progressive,
        optimized_huffman,
        restart_interval,
        components,
    })
}

/// The tables in one DQT segment, each `(id, entries in zigzag order)`. A
/// segment may hold several; each is one precision/id byte then 64 entries of
/// one byte (8-bit tables) or two (16-bit).
pub(crate) fn read_dqt(body: &[u8]) -> Result<Vec<(u8, [u16; 64])>, PixlError> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while let Some(&pq_tq) = body.get(at) {
        let wide = pq_tq >> 4 != 0;
        let id = pq_tq & 0x0F;
        let width = if wide { 2 } else { 1 };
        let entries = body.get(at + 1..at + 1 + 64 * width).ok_or_else(|| {
            PixlError::decode(
                InputFormat::Jpeg,
                format!(
                    "DQT table {id} is truncated ({} bytes left)",
                    body.len() - at - 1
                ),
            )
        })?;
        let mut table = [0u16; 64];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = if wide {
                u16::from_be_bytes([entries[2 * i], entries[2 * i + 1]])
            } else {
                entries[i] as u16
            };
        }
        out.push((id, table));
        at += 1 + 64 * width;
    }
    Ok(out)
}

/// Whether every table in one DHT segment is an Annex K.3 standard table.
fn dht_is_standard(body: &[u8]) -> Result<bool, PixlError> {
    let mut at = 0usize;
    while let Some(&tc_th) = body.get(at) {
        let bits = body.get(at + 1..at + 17).ok_or_else(|| {
            PixlError::decode(
                InputFormat::Jpeg,
                "a DHT table shorter than its 16 length counts",
            )
        })?;
        let count: usize = bits.iter().map(|&b| b as usize).sum();
        let values = body.get(at + 17..at + 17 + count).ok_or_else(|| {
            PixlError::decode(
                InputFormat::Jpeg,
                format!("a DHT table claims {count} symbols but the segment ends first"),
            )
        })?;
        if !source_info::is_standard_huffman(tc_th >> 4, tc_th & 0x0F, bits, values) {
            return Ok(false);
        }
        at += 17 + count;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal baseline JPEG header: SOI, one DQT holding the standard tables
    /// scaled for `quality`, SOF0 for three components, the standard DHTs, an
    /// optional DRI, and an SOS with a byte of entropy data.
    fn synthetic(quality: u8, restart: Option<u16>) -> Vec<u8> {
        fn segment(marker: u8, payload: &[u8]) -> Vec<u8> {
            let mut s = vec![0xFF, marker];
            s.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
            s.extend_from_slice(payload);
            s
        }
        let zigzag = |natural: [u16; 64]| -> Vec<u8> {
            source_info::ZIGZAG_TO_NATURAL
                .iter()
                .map(|&n| natural[n] as u8)
                .collect()
        };
        let mut dqt = vec![0x00];
        dqt.extend(zigzag(source_info::scaled_table(
            &source_info::STD_LUMA_QUANT,
            quality,
        )));
        dqt.push(0x01);
        dqt.extend(zigzag(source_info::scaled_table(
            &source_info::STD_CHROMA_QUANT,
            quality,
        )));
        let sof = [8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1];
        let mut dht = Vec::new();
        for t in source_info::STD_HUFFMAN.iter() {
            dht.push(t.class << 4 | t.id);
            dht.extend_from_slice(&t.bits);
            dht.extend_from_slice(t.values);
        }
        let mut file = vec![0xFF, 0xD8];
        file.extend(segment(0xDB, &dqt));
        file.extend(segment(0xC0, &sof));
        file.extend(segment(0xC4, &dht));
        if let Some(r) = restart {
            file.extend(segment(0xDD, &r.to_be_bytes()));
        }
        file.extend(segment(0xDA, &[3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0]));
        file.extend_from_slice(&[0x00, 0xFF, 0xD9]);
        file
    }

    #[test]
    fn a_header_with_standard_tables_reports_its_quality_and_restart_interval() {
        let info = jpeg_info(&synthetic(85, Some(4))).unwrap();
        assert_eq!(info.quality, Some(85));
        assert_eq!(info.subsampling, Some(Subsampling::Quarter));
        assert!(!info.progressive);
        assert!(!info.optimized_huffman);
        assert_eq!(info.restart_interval, 4);
        assert_eq!(info.components, 3);
        assert_eq!(
            info.luma_quant_table,
            source_info::scaled_table(&source_info::STD_LUMA_QUANT, 85).to_vec()
        );
        assert_eq!(
            info.chroma_quant_table.as_deref(),
            Some(&source_info::scaled_table(&source_info::STD_CHROMA_QUANT, 85)[..])
        );
    }

    #[test]
    fn chroma_quantised_with_the_luma_table_states_no_quality() {
        let mut file = synthetic(80, None);
        let sof = file.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap() + 4;
        // Cb's and Cr's table selectors: bytes 11 and 14 of the frame header.
        assert_eq!((file[sof + 11], file[sof + 14]), (1, 1));
        file[sof + 11] = 0;
        file[sof + 14] = 0;
        assert_eq!(jpeg_info(&file).unwrap().quality, None);
    }

    #[test]
    fn a_patched_quantisation_entry_and_a_non_standard_dht_are_both_noticed() {
        let mut file = synthetic(50, None);
        // The first DQT entry after the marker, length and Pq/Tq byte is the
        // DC term; bump it.
        let dqt = file.windows(2).position(|w| w == [0xFF, 0xDB]).unwrap();
        file[dqt + 5] += 1;
        let info = jpeg_info(&file).unwrap();
        assert_eq!(info.quality, None);
        assert_eq!(info.restart_interval, 0);

        // Swap one Huffman symbol in the first DHT: still a valid table, no
        // longer the standard one.
        let mut file = synthetic(50, None);
        let dht = file.windows(2).position(|w| w == [0xFF, 0xC4]).unwrap();
        file.swap(dht + 21, dht + 22);
        assert!(jpeg_info(&file).unwrap().optimized_huffman);
    }

    #[test]
    fn a_jpeg_is_held_to_its_scan_maximum() {
        // An SOS segment with an empty header, then a stuffed 0xFF of data.
        let scan: &[u8] = &[0xFF, 0xDA, 0x00, 0x02, 0x11, 0xFF, 0x00];
        let stream = |n: usize| [&[0xFF, 0xD8][..], &scan.repeat(n), &[0xFF, 0xD9]].concat();
        assert!(check_scans(&stream(MAX_SCANS)).is_ok());
        assert!(check_scans(&stream(MAX_SCANS + 1)).is_err());
        // Bytes inside another segment, and past EOI, are not scans.
        let mut app = vec![0xFF, 0xD8, 0xFF, 0xE1];
        let payload = scan.repeat(MAX_SCANS + 1);
        app.extend_from_slice(&(payload.len() as u16 + 2).to_be_bytes());
        app.extend_from_slice(&payload);
        app.extend_from_slice(&[0xFF, 0xD9]);
        app.extend(scan.repeat(MAX_SCANS + 1));
        assert!(check_scans(&app).is_ok());
        // A decode refuses before libjpeg-turbo is given the file.
        let mut file = encoded(16, 16, false, false);
        file.truncate(file.len() - 2);
        file.extend(scan.repeat(MAX_SCANS));
        file.extend_from_slice(&[0xFF, 0xD9]);
        let detail = decode_jpeg_capped(&file, Cap::NONE)
            .err()
            .map(|e| e.to_string());
        assert!(detail.is_some_and(|d| d.contains("scans")));
    }

    // ── The reduced decode (OBS-1) ──────────────────────────────────────────

    /// A smooth `w × h` picture as a JPEG: RGB at 4:2:0, or grey.
    fn encoded(w: usize, h: usize, grey: bool, lossless: bool) -> Vec<u8> {
        let ch = if grey { 1 } else { 3 };
        let mut px = vec![0u8; w * h * ch];
        for y in 0..h {
            for x in 0..w {
                for c in 0..ch {
                    px[(y * w + x) * ch + c] = ((x * 255 / w.max(1)) as u8)
                        .wrapping_add((y * 97 / h.max(1) + c * 40) as u8);
                }
            }
        }
        let mut comp = turbojpeg::Compressor::new().unwrap();
        comp.set_quality(92).unwrap();
        comp.set_subsamp(if grey {
            turbojpeg::Subsamp::Gray
        } else {
            turbojpeg::Subsamp::Sub2x2
        })
        .unwrap();
        if lossless {
            comp.set_lossless(true).unwrap();
        }
        comp.compress_to_vec(turbojpeg::Image {
            pixels: &px[..],
            width: w,
            pitch: w * ch,
            height: h,
            format: if grey {
                turbojpeg::PixelFormat::GRAY
            } else {
                turbojpeg::PixelFormat::RGB
            },
        })
        .unwrap()
    }

    #[test]
    fn a_reduced_decode_is_ceil_of_each_side_over_the_denominator() {
        for grey in [false, true] {
            let file = encoded(37, 21, grey, false);
            for r in [
                DecodeReduce::Half,
                DecodeReduce::Quarter,
                DecodeReduce::Eighth,
            ] {
                let img = decode_jpeg_reduced(&file, Cap::NONE, Some(r)).unwrap();
                assert_eq!(
                    (img.width, img.height),
                    (r.side(37), r.side(21)),
                    "{r:?} grey {grey}"
                );
                assert_eq!(img.channels, if grey { 1 } else { 3 });
                assert_eq!(img.data.len(), img.expected_len());
            }
            assert_eq!(
                (DecodeReduce::Eighth.side(37), DecodeReduce::Eighth.side(21)),
                (5, 3)
            );
        }
    }

    #[test]
    fn no_reduction_is_the_full_decode_byte_for_byte() {
        let file = encoded(64, 40, false, false);
        let full = decode_jpeg_capped(&file, Cap::NONE).unwrap();
        let none = decode_jpeg_reduced(&file, Cap::NONE, None).unwrap();
        assert_eq!((none.width, none.height), (64, 40));
        assert_eq!(none.data, full.data);
    }

    #[test]
    fn an_eighth_is_close_to_the_full_decode_averaged_over_each_block() {
        let (w, h) = (128usize, 96usize);
        let file = encoded(w, h, true, false);
        let full = decode_jpeg_capped(&file, Cap::NONE).unwrap();
        let eighth = decode_jpeg_reduced(&file, Cap::NONE, Some(DecodeReduce::Eighth)).unwrap();
        assert_eq!((eighth.width, eighth.height), (16, 12));
        let mut worst = 0f64;
        for by in 0..h / 8 {
            for bx in 0..w / 8 {
                let mut sum = 0u32;
                for y in 0..8 {
                    for x in 0..8 {
                        sum += u32::from(full.data[(by * 8 + y) * w + bx * 8 + x]);
                    }
                }
                let mean = f64::from(sum) / 64.0;
                let got = f64::from(eighth.data[by * (w / 8) + bx]);
                worst = worst.max((mean - got).abs());
            }
        }
        // The DC term is the block's mean, rounded once.
        assert!(worst <= 2.0, "worst block differs by {worst}");
    }

    #[test]
    fn a_lossless_jpeg_is_refused_by_decode_reduce() {
        let file = encoded(16, 16, false, true);
        match decode_jpeg_reduced(&file, Cap::NONE, Some(DecodeReduce::Half)) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "decode_reduce"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_cap_holds_the_reduced_frame() {
        let file = encoded(80, 80, false, false);
        let limits = crate::limits::Limits {
            max_pixels: 20 * 20,
            max_side: 20,
        };
        let cap = Cap::new(Some(&limits), "source");
        assert!(matches!(
            decode_jpeg_reduced(&file, cap, None),
            Err(PixlError::TooLarge { .. })
        ));
        assert!(matches!(
            decode_jpeg_reduced(&file, cap, Some(DecodeReduce::Half)),
            Err(PixlError::TooLarge { .. })
        ));
        let img = decode_jpeg_reduced(&file, cap, Some(DecodeReduce::Quarter)).unwrap();
        assert_eq!((img.width, img.height), (20, 20));
    }

    #[test]
    fn extended_xmp_is_reassembled_onto_the_main_packet_by_offset() {
        fn app1(contents: &[u8]) -> Vec<u8> {
            let mut s = vec![0xFF, 0xE1];
            s.extend_from_slice(&((contents.len() + 2) as u16).to_be_bytes());
            s.extend_from_slice(contents);
            s
        }
        fn ext(guid: &[u8], full: u32, offset: u32, chunk: &[u8]) -> Vec<u8> {
            let mut c = crate::metadata::JPEG_XMP_EXT_PREFIX.to_vec();
            c.extend_from_slice(guid);
            c.extend_from_slice(&full.to_be_bytes());
            c.extend_from_slice(&offset.to_be_bytes());
            c.extend_from_slice(chunk);
            app1(&c)
        }
        let guid = b"0123456789abcdef0123456789abcdef";
        let mut main = crate::metadata::JPEG_XMP_PREFIX.to_vec();
        main.extend_from_slice(b"<x:xmpmeta><rdf:RDF><rdf:Description xmpNote:HasExtendedXMP=\"");
        main.extend_from_slice(guid);
        main.extend_from_slice(b"\" a=\"1\"/></rdf:RDF></x:xmpmeta>");
        // The extension is a document of its own; its chunks come out of
        // file order.
        let second = b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"r\" xmlns:d=\"depth\"><rdf:Description d:v=\"2\"/></rdf:RDF></x:xmpmeta>";
        let (head, tail) = second.split_at(40);
        let full = second.len() as u32;
        let mut file = vec![0xFF, 0xD8];
        file.extend(app1(&main));
        file.extend(ext(guid, full, 40, tail));
        file.extend(ext(guid, full, 0, head));
        file.extend_from_slice(&[0xFF, 0xD9]);
        let meta = jpeg_meta(&file).unwrap();
        let xmp = meta.xmp.expect("the joined packet");
        // One root, the extension's description inside it with its
        // namespaces, and no HasExtendedXMP.
        assert_eq!(
            String::from_utf8_lossy(&xmp),
            "<x:xmpmeta><rdf:RDF><rdf:Description a=\"1\"/><rdf:Description xmlns:x=\"adobe:ns:meta/\" xmlns:d=\"depth\" d:v=\"2\"/></rdf:RDF></x:xmpmeta>"
        );

        // A GUID the main packet does not state refuses, never joins.
        let mut file = vec![0xFF, 0xD8];
        file.extend(app1(&main));
        file.extend(ext(b"fedcba9876543210fedcba9876543210", 5, 0, b"HELLO"));
        file.extend_from_slice(&[0xFF, 0xD9]);
        assert!(matches!(jpeg_meta(&file), Err(PixlError::Metadata { .. })));
    }
}
