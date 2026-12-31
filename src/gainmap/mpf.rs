//! The Multi-Picture Format index (CIPA DC-007): how a JPEG says that more
//! images follow its own, and where.
//!
//! An APP2 segment `MPF\0`, then a small TIFF structure (header, one IFD with
//! MPFVersion 0xB000, NumberOfImages 0xB001 and MPEntry 0xB002), then one
//! 16-byte entry per image: attributes, size, offset — the offset counted
//! from the TIFF header's first byte, 0 for the first image — and two
//! dependent-image fields. Read in either byte order; written big-endian with
//! exactly libultrahdr v2.0.2's layout (`multipictureformat.cpp`).

use crate::error::PixlError;

pub(crate) const SIGNATURE: &[u8] = b"MPF\0";

/// One APP segment before the first SOS: its marker, where its body starts
/// in the file, and the body.
pub(crate) struct Segment<'a> {
    pub marker: u8,
    pub body_at: usize,
    pub body: &'a [u8],
}

/// Every marker segment of a JPEG up to its first SOS, with positions. Stops
/// (without error) at anything malformed — the decoders have already accepted
/// the file, so a gain map simply is not found.
pub(crate) fn segments(data: &[u8]) -> Vec<Segment<'_>> {
    let mut out = Vec::new();
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return out;
    }
    let mut p = 2usize;
    while p + 4 <= data.len() {
        if data[p] != 0xFF {
            break;
        }
        let marker = data[p + 1];
        if marker == 0xD8 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            p += 2;
            continue;
        }
        if marker == 0xFF {
            p += 1;
            continue;
        }
        let len = u16::from_be_bytes([data[p + 2], data[p + 3]]) as usize;
        if len < 2 || p + 2 + len > data.len() {
            break;
        }
        out.push(Segment {
            marker,
            body_at: p + 4,
            body: &data[p + 4..p + 2 + len],
        });
        if marker == 0xDA {
            break;
        }
        p += 2 + len;
    }
    out
}

/// One image the index lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Entry {
    pub attributes: u32,
    pub size: u32,
    /// Where the image starts, in the file.
    pub start: usize,
}

fn bad(detail: impl std::fmt::Display) -> PixlError {
    PixlError::metadata("gain map", format!("MPF index: {detail}"))
}

/// The images an MPF APP2 lists, with absolute positions. `body_at` is where
/// the segment body (from `MPF\0`) starts in the file.
pub(crate) fn parse(body: &[u8], body_at: usize) -> Result<Vec<Entry>, PixlError> {
    let tiff = body
        .strip_prefix(SIGNATURE)
        .ok_or_else(|| bad("no MPF signature"))?;
    let tiff_at = body_at + SIGNATURE.len();
    let be = match tiff.get(..4) {
        Some([0x4D, 0x4D, 0x00, 0x2A]) => true,
        Some([0x49, 0x49, 0x2A, 0x00]) => false,
        _ => return Err(bad("no TIFF header")),
    };
    let u16_at = |o: usize| -> Result<u16, PixlError> {
        let b = tiff
            .get(o..)
            .and_then(|t| t.get(..2))
            .ok_or_else(|| bad("truncated"))?;
        Ok(if be {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    };
    let u32_at = |o: usize| -> Result<u32, PixlError> {
        let b = tiff
            .get(o..)
            .and_then(|t| t.get(..4))
            .ok_or_else(|| bad("truncated"))?;
        Ok(if be {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let ifd = u32_at(4)? as usize;
    let count = u16_at(ifd)? as usize;
    let (mut entries_at, mut entries_len) = (None, 0usize);
    for i in 0..count {
        let e = ifd.saturating_add(2 + 12 * i);
        if u16_at(e)? == 0xB002 {
            entries_len = u32_at(e.saturating_add(4))? as usize;
            entries_at = Some(u32_at(e.saturating_add(8))? as usize);
        }
    }
    let at = entries_at.ok_or_else(|| bad("no MPEntry tag"))?;
    // The entries lie in the segment before anything is sized by the count,
    // which the file states in 32 bits.
    tiff.get(at..)
        .and_then(|t| t.get(..entries_len))
        .ok_or_else(|| bad("truncated"))?;
    let mut out = Vec::with_capacity(entries_len / 16);
    for k in 0..entries_len / 16 {
        let e = at + 16 * k;
        let offset = u32_at(e + 8)? as usize;
        out.push(Entry {
            attributes: u32_at(e)?,
            size: u32_at(e + 4)?,
            // The first image's offset is 0: it starts at the file's start.
            start: if offset == 0 {
                0
            } else {
                tiff_at.saturating_add(offset)
            },
        });
    }
    Ok(out)
}

/// The bytes of the second image an MPF index in `data` lists — the gain map
/// in an UltraHDR or Apple JPEG. `None` when there is no index or only one
/// image.
pub(crate) fn second_image(data: &[u8]) -> Result<Option<&[u8]>, PixlError> {
    let Some(seg) = segments(data)
        .into_iter()
        .find(|s| s.marker == 0xE2 && s.body.starts_with(SIGNATURE))
    else {
        return Ok(None);
    };
    let entries = parse(seg.body, seg.body_at)?;
    let Some(e) = entries.get(1) else {
        return Ok(None);
    };
    let image = data
        .get(e.start..e.start.saturating_add(e.size as usize))
        .ok_or_else(|| bad("the second image lies outside the file"))?;
    if !image.starts_with(&[0xFF, 0xD8]) {
        return Err(bad("the second image does not start with a JPEG SOI"));
    }
    Ok(Some(image))
}

/// The MPF APP2 body for a primary image of `primary_size` bytes followed by
/// a gain map of `map_size` bytes. `tiff_at` is where the TIFF header (the
/// byte after `MPF\0`) will sit in the file: the map's offset is counted from
/// there. Always 86 bytes, so a writer can reserve its place first.
pub(crate) fn serialize(primary_size: u32, map_size: u32, tiff_at: u32) -> Vec<u8> {
    let mut b = Vec::with_capacity(SIZE);
    b.extend_from_slice(SIGNATURE);
    b.extend_from_slice(&[0x4D, 0x4D, 0x00, 0x2A]);
    b.extend_from_slice(&8u32.to_be_bytes());
    b.extend_from_slice(&3u16.to_be_bytes());
    // MPFVersion "0100".
    b.extend_from_slice(&0xB000u16.to_be_bytes());
    b.extend_from_slice(&7u16.to_be_bytes());
    b.extend_from_slice(&4u32.to_be_bytes());
    b.extend_from_slice(b"0100");
    // NumberOfImages 2.
    b.extend_from_slice(&0xB001u16.to_be_bytes());
    b.extend_from_slice(&4u16.to_be_bytes());
    b.extend_from_slice(&1u32.to_be_bytes());
    b.extend_from_slice(&2u32.to_be_bytes());
    // MPEntry: 32 bytes, right after this IFD and its next-IFD offset.
    b.extend_from_slice(&0xB002u16.to_be_bytes());
    b.extend_from_slice(&7u16.to_be_bytes());
    b.extend_from_slice(&32u32.to_be_bytes());
    let entries = (b.len() - SIGNATURE.len() + 4 + 4) as u32;
    b.extend_from_slice(&entries.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    // The primary: baseline JPEG, representative image.
    b.extend_from_slice(&0x0003_0000u32.to_be_bytes());
    b.extend_from_slice(&primary_size.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&[0, 0, 0, 0]);
    // The gain map.
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&map_size.to_be_bytes());
    let map_start = primary_size;
    b.extend_from_slice(&(map_start - tiff_at).to_be_bytes());
    b.extend_from_slice(&[0, 0, 0, 0]);
    debug_assert_eq!(b.len(), SIZE);
    b
}

/// The size of the body [`serialize`] writes.
pub(crate) const SIZE: usize = 86;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_is_read_back_where_it_says() {
        let body = serialize(1000, 300, 400);
        assert_eq!(body.len(), SIZE);
        // The body starts 396 bytes into the file, so its TIFF header at 400.
        let entries = parse(&body, 396).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!((entries[0].size, entries[0].start), (1000, 0));
        assert_eq!((entries[1].size, entries[1].start), (300, 1000));
    }

    /// A little-endian index built by hand (CIPA DC-007 § 5.2): the header,
    /// one IFD entry (MPEntry), two 16-byte entries.
    fn little(count: u32) -> Vec<u8> {
        let mut b = b"MPF\0II*\0".to_vec();
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&0xB002u16.to_le_bytes());
        b.extend_from_slice(&7u16.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&26u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        for v in [0x0003_0000, 500, 0, 0, 0, 70, 480, 0u32] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn a_little_endian_index_reads_and_a_false_count_is_refused() {
        let entries = parse(&little(32), 20).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!((entries[0].size, entries[0].start), (500, 0));
        // The TIFF header is at 24: the offset counts from there.
        assert_eq!((entries[1].size, entries[1].start), (70, 504));
        for count in [33, 48, u32::MAX] {
            let refused = parse(&little(count), 20).unwrap_err().to_string();
            assert!(refused.contains("truncated"), "{count}: {refused}");
        }
    }

    /// The fixture libultrahdr wrote: its index finds the second SOI.
    #[test]
    fn the_libultrahdr_fixtures_second_image_is_found() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/images/ultrahdr_test.jpg"
        );
        let data = std::fs::read(path).unwrap();
        let second = second_image(&data).unwrap().expect("an MPF index");
        assert_eq!(&second[..2], &[0xFF, 0xD8]);
        // It is what follows the primary's end.
        let start = data.len() - second.len();
        assert_eq!(&data[start - 2..start], &[0xFF, 0xD9]);
    }
}
