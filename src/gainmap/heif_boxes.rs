//! The HEIF boxes a gain map lives in, which libheif (up to 1.23) neither
//! reads nor writes: the `tmap` derived-image item (ISO 21496-1's binding),
//! its `dimg` references to the base and the gain map, its data in `idat` or
//! the file, and — on the way out — the `altr` entity group and the hidden
//! flag that make the gain map an alternative rather than a second picture.
//!
//! A walk over ISO BMFF boxes: every read is bounds-checked, and anything
//! malformed is "no gain map" on the way in and an error on the way out.

use crate::error::PixlError;

/// A box: its type, where it starts, where its payload starts, where it ends.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoxAt {
    pub kind: [u8; 4],
    pub start: usize,
    pub payload: usize,
    pub end: usize,
}

/// The header of the box at `at` of `data[..to]`: its type, its payload's
/// start and its end. `None` for anything that does not fit: no room for a
/// header, a size below the header's own length, or an end past `to`. A
/// size is compared with the room left, never added to `at` first: a 64-bit
/// `largesize` near `u64::MAX` would wrap the sum backwards.
pub(crate) fn box_header(data: &[u8], at: usize, to: usize) -> Option<([u8; 4], usize, usize)> {
    let room = to.checked_sub(at)?;
    let head = data.get(at..at.checked_add(8)?)?;
    let (size, header) = match u32::from_be_bytes([head[0], head[1], head[2], head[3]]) {
        0 => (room as u64, 8),
        1 => (u64::from_be_bytes(*data.get(at + 8..)?.first_chunk()?), 16),
        s => (u64::from(s), 8),
    };
    if size < header || size > room as u64 {
        return None;
    }
    let kind = [head[4], head[5], head[6], head[7]];
    Some((kind, at + header as usize, at + size as usize))
}

/// The boxes between `from` and `to` in `data`.
pub(crate) fn boxes(data: &[u8], from: usize, to: usize) -> Vec<BoxAt> {
    let mut out = Vec::new();
    let mut at = from;
    while let Some((kind, payload, end)) = box_header(data, at, to) {
        out.push(BoxAt {
            kind,
            start: at,
            payload,
            end,
        });
        at = end;
    }
    out
}

fn be16(d: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(*d.get(at..)?.first_chunk()?))
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(*d.get(at..)?.first_chunk()?))
}

fn be_n(d: &[u8], at: usize, n: usize) -> Option<u64> {
    let bytes = d.get(at..at + n)?;
    Some(bytes.iter().fold(0u64, |v, b| (v << 8) | *b as u64))
}

/// The `meta` box's children, and where `meta` itself sits.
fn meta(data: &[u8]) -> Option<(BoxAt, Vec<BoxAt>)> {
    let m = boxes(data, 0, data.len())
        .into_iter()
        .find(|b| &b.kind == b"meta")?;
    // A FullBox: version and flags before the children.
    Some((m, boxes(data, m.payload + 4, m.end)))
}

fn child<'a>(children: &'a [BoxAt], kind: &[u8; 4]) -> Option<&'a BoxAt> {
    children.iter().find(|b| &b.kind == kind)
}

/// Item types by ID (`iinf` → `infe` version 2 or 3).
fn item_types(data: &[u8], iinf: &BoxAt) -> Option<Vec<(u32, [u8; 4], usize)>> {
    let version = *data.get(iinf.payload)?;
    let first = iinf.payload + 4 + if version == 0 { 2 } else { 4 };
    let mut out = Vec::new();
    for b in boxes(data, first, iinf.end) {
        if &b.kind != b"infe" {
            continue;
        }
        let v = *data.get(b.payload)?;
        let at = b.payload + 4;
        let (id, type_at) = match v {
            2 => (be16(data, at)? as u32, at + 4),
            3 => (be32(data, at)?, at + 6),
            _ => continue,
        };
        let kind: [u8; 4] = *data.get(type_at..)?.first_chunk()?;
        // Where the infe's flags are, for setting `hidden`.
        out.push((id, kind, b.payload + 1));
    }
    Some(out)
}

/// `(from, [to…])` of every reference of type `kind` (`iref`).
fn references(data: &[u8], iref: &BoxAt, kind: &[u8; 4]) -> Option<Vec<(u32, Vec<u32>)>> {
    let version = *data.get(iref.payload)?;
    let wide = version != 0;
    let mut out = Vec::new();
    for b in boxes(data, iref.payload + 4, iref.end) {
        if &b.kind != kind {
            continue;
        }
        let mut at = b.payload;
        let id = |at: usize| {
            if wide {
                be32(data, at)
            } else {
                be16(data, at).map(u32::from)
            }
        };
        let step = if wide { 4 } else { 2 };
        let from = id(at)?;
        at += step;
        let n = be16(data, at)? as usize;
        at += 2;
        let mut to = Vec::with_capacity(n);
        for _ in 0..n {
            to.push(id(at)?);
            at += step;
        }
        out.push((from, to));
    }
    Some(out)
}

/// One item's extents from `iloc`: construction method, base offset,
/// `(offset, length)` pairs.
struct Location {
    method: u8,
    base: u64,
    extents: Vec<(u64, u64)>,
}

fn locations(data: &[u8], iloc: &BoxAt) -> Option<Vec<(u32, Location)>> {
    let version = *data.get(iloc.payload)?;
    let mut at = iloc.payload + 4;
    let sizes = *data.get(at)?;
    let more = *data.get(at + 1)?;
    let (offset_size, length_size) = ((sizes >> 4) as usize, (sizes & 15) as usize);
    let base_size = (more >> 4) as usize;
    let index_size = if version == 1 || version == 2 {
        (more & 15) as usize
    } else {
        0
    };
    at += 2;
    let count = if version < 2 {
        let n = be16(data, at)? as usize;
        at += 2;
        n
    } else {
        let n = be32(data, at)? as usize;
        at += 4;
        n
    };
    // Not sized by `count`, which a version 2 box states in 32 bits.
    let mut out = Vec::new();
    for _ in 0..count {
        let id = if version < 2 {
            let v = be16(data, at)? as u32;
            at += 2;
            v
        } else {
            let v = be32(data, at)?;
            at += 4;
            v
        };
        let method = if version == 1 || version == 2 {
            let v = (be16(data, at)? & 15) as u8;
            at += 2;
            v
        } else {
            0
        };
        at += 2; // data_reference_index
        let base = be_n(data, at, base_size)?;
        at += base_size;
        let n = be16(data, at)? as usize;
        at += 2;
        // Extents of no width consume nothing, so a few bytes could state
        // 65 535 of them per item; only one of them means anything (the
        // whole file).
        if n > 1 && index_size + offset_size + length_size == 0 {
            return None;
        }
        let mut extents = Vec::with_capacity(n);
        for _ in 0..n {
            at += index_size;
            let off = be_n(data, at, offset_size)?;
            at += offset_size;
            let len = be_n(data, at, length_size)?;
            at += length_size;
            extents.push((off, len));
        }
        out.push((
            id,
            Location {
                method,
                base,
                extents,
            },
        ));
    }
    Some(out)
}

/// An item's bytes, gathered from its `iloc` extents: in the file
/// (construction method 0) or in `idat` (method 1).
fn item_data(data: &[u8], children: &[BoxAt], item: u32) -> Option<Vec<u8>> {
    let (_, loc) = locations(data, child(children, b"iloc")?)?
        .into_iter()
        .find(|(id, _)| *id == item)?;
    let idat = child(children, b"idat");
    let mut bytes = Vec::new();
    for (off, len) in &loc.extents {
        let from = usize::try_from(loc.base.checked_add(*off)?).ok()?;
        let len = usize::try_from(*len).ok()?;
        let src = match loc.method {
            0 => data.get(from..from.checked_add(len)?)?,
            1 => {
                let idat = idat?;
                let from = idat.payload.checked_add(from)?;
                data.get(from..from.checked_add(len)?)?
            }
            _ => return None,
        };
        // Extents that overlap could repeat the file 65 535 times over; an
        // item is never longer than the file that holds it.
        if src.len() > data.len() - bytes.len() {
            return None;
        }
        bytes.extend_from_slice(src);
    }
    Some(bytes)
}

/// The images `item` is described by (`auxl`), each with its auxiliary type.
#[cfg(any(not(feature = "libheif"), test))]
pub(crate) fn auxiliaries(data: &[u8], item: u32) -> Vec<(u32, String)> {
    let of = || {
        let (_, children) = meta(data)?;
        references(data, child(&children, b"iref")?, b"auxl")
    };
    of().unwrap_or_default()
        .into_iter()
        .filter(|(_, to)| to.contains(&item))
        .filter_map(|(aux, _)| {
            // A full box, then the type as a string.
            let kind = crate::decode::heif::item_properties(data, aux)?
                .into_iter()
                .find_map(|(kind, p)| (kind == *b"auxC").then(|| c_string(p.get(4..)?))?)?;
            Some((aux, kind))
        })
        .collect()
}

/// The metadata items that describe `item` (`cdsc`), in the file's order.
#[cfg(any(not(feature = "libheif"), test))]
pub(crate) fn metadata_of(data: &[u8], item: u32) -> Vec<crate::decode::heif::Block> {
    let of = || {
        let (_, children) = meta(data)?;
        let items = item_types(data, child(&children, b"iinf")?)?;
        let described = references(data, child(&children, b"iref")?, b"cdsc")?;
        Some(
            items
                .into_iter()
                .filter(|(id, ..)| {
                    described
                        .iter()
                        .any(|(from, to)| from == id && to.contains(&item))
                })
                .filter_map(|(id, kind, flags)| {
                    // The item type is after the flags, the ID (4 bytes in a
                    // version 3 entry) and the protection index; the name and
                    // the content type are strings after it.
                    let wide = data.get(flags - 1) == Some(&3);
                    let name = data.get(flags + (if wide { 13 } else { 11 })..)?;
                    let content = name.get(name.iter().position(|&b| b == 0)? + 1..);
                    Some(crate::decode::heif::Block {
                        kind: String::from_utf8_lossy(&kind).into_owned(),
                        content_type: match &kind {
                            b"mime" => c_string(content?)?,
                            _ => String::new(),
                        },
                        data: item_data(data, &children, id)?,
                    })
                })
                .collect(),
        )
    };
    of().unwrap_or_default()
}

/// The text before the first zero byte.
#[cfg(any(not(feature = "libheif"), test))]
fn c_string(bytes: &[u8]) -> Option<String> {
    let end = bytes.iter().position(|&b| b == 0)?;
    String::from_utf8(bytes[..end].to_vec()).ok()
}

/// A `grid` derived-image item: its layout, and the item of its first tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Grid {
    pub columns: u32,
    pub rows: u32,
    /// The picture the grid shows, which may be smaller than its tiles
    /// together.
    pub width: u32,
    pub height: u32,
    /// The tile at column 0, row 0.
    pub first_tile: u32,
}

/// `item` as a grid: `None` when it is not a `grid` item, or when its boxes
/// do not describe one completely (as many `dimg` references as it has
/// cells, and the ImageGrid payload of ISO/IEC 23008-12 § 6.6.2.3).
pub(crate) fn grid_of(data: &[u8], item: u32) -> Option<Grid> {
    let (_, children) = meta(data)?;
    let items = item_types(data, child(&children, b"iinf")?)?;
    items
        .iter()
        .find(|(id, kind, _)| *id == item && kind == b"grid")?;
    let dimg = references(data, child(&children, b"iref")?, b"dimg")?;
    let (_, tiles) = dimg.into_iter().find(|(from, _)| *from == item)?;
    let payload = item_data(data, &children, item)?;
    // version, flags (bit 0: 32-bit sizes), rows − 1, columns − 1, the
    // output width and height.
    let (rows, columns) = (*payload.get(2)? as u32 + 1, *payload.get(3)? as u32 + 1);
    let (width, height) = if payload.get(1)? & 1 == 0 {
        (be16(&payload, 4)? as u32, be16(&payload, 6)? as u32)
    } else {
        (be32(&payload, 4)?, be32(&payload, 8)?)
    };
    if tiles.len() != (rows * columns) as usize {
        return None;
    }
    Some(Grid {
        columns,
        rows,
        width,
        height,
        first_tile: *tiles.first()?,
    })
}

/// A `tmap` gain map in a HEIF file.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Tmap {
    pub tmap_id: u32,
    /// The base rendition (the primary image).
    pub base_id: u32,
    /// The gain map image.
    pub map_id: u32,
    /// The item's data: a version byte, then the ISO 21496-1 metadata.
    pub data: Vec<u8>,
}

/// The file's `tmap` item, if it has one: its `dimg` references (base first,
/// then the gain map) and its data. `None` for a file without one, or whose
/// boxes do not describe one completely.
pub(crate) fn find_tmap(data: &[u8]) -> Option<Tmap> {
    let (_, children) = meta(data)?;
    let items = item_types(data, child(&children, b"iinf")?)?;
    let (tmap_id, _, _) = *items.iter().find(|(_, k, _)| k == b"tmap")?;
    let dimg = references(data, child(&children, b"iref")?, b"dimg")?;
    let (_, to) = dimg.into_iter().find(|(from, _)| *from == tmap_id)?;
    let [base_id, map_id] = <[u32; 2]>::try_from(to).ok()?;
    let bytes = item_data(data, &children, tmap_id)?;
    Some(Tmap {
        tmap_id,
        base_id,
        map_id,
        data: bytes,
    })
}

fn surgery(detail: impl std::fmt::Display) -> PixlError {
    PixlError::encode("heif gain map", detail)
}

/// Make the file libheif wrote a gain-map file, in place of what libheif
/// has no API for:
///
/// * the gain map item's `infe` gets the hidden flag (bit 0 of its flags) —
///   a gain map is not a picture to show on its own — and the `tmap`'s
///   loses the one libheif gives every item it adds;
/// * a `grpl` box with one `altr` group `[tmap, base]` goes at the end of
///   `meta` — the tone-mapped rendition first, the base as its fallback;
/// * `meta` (and nothing else) grows by that box, so every construction
///   method 0 `iloc` offset at or past the insertion point moves by its size,
///   written back at its stored width.
pub(crate) fn finish_gain_map_file(
    data: Vec<u8>,
    tmap_id: u32,
    base_id: u32,
    map_id: u32,
) -> Result<Vec<u8>, PixlError> {
    let mut data = data;
    let (meta_box, children) = meta(&data).ok_or_else(|| surgery("no meta box"))?;
    if meta_box.payload - meta_box.start != 8 {
        return Err(surgery("a 64-bit meta box"));
    }
    // Hidden flag on the map's infe: flags are the 3 bytes after the version.
    let items = item_types(
        &data,
        child(&children, b"iinf").ok_or_else(|| surgery("no iinf"))?,
    )
    .ok_or_else(|| surgery("an unreadable iinf"))?;
    let (_, _, flags_at) = items
        .iter()
        .find(|(id, _, _)| *id == map_id)
        .ok_or_else(|| surgery(format!("no infe for the gain map item {map_id}")))?;
    data[flags_at + 2] |= 1;
    // libheif hides every item `heif_context_add_item` adds, as it would a
    // metadata item; the tmap is the rendition the group offers first.
    let (_, _, tmap_flags_at) = items
        .iter()
        .find(|(id, _, _)| *id == tmap_id)
        .ok_or_else(|| surgery(format!("no infe for the tmap item {tmap_id}")))?;
    data[tmap_flags_at + 2] &= !1;
    if child(&children, b"grpl").is_some() {
        return Err(surgery("the file already has a grpl box"));
    }
    // The group: an EntityToGroupBox 'altr', version 0, a group ID no item
    // uses, two entities.
    let group_id = items.iter().map(|(id, _, _)| *id).max().unwrap_or(0) + 1;
    let mut altr = Vec::with_capacity(28);
    altr.extend_from_slice(&28u32.to_be_bytes());
    altr.extend_from_slice(b"altr");
    altr.extend_from_slice(&[0, 0, 0, 0]);
    altr.extend_from_slice(&group_id.to_be_bytes());
    altr.extend_from_slice(&2u32.to_be_bytes());
    altr.extend_from_slice(&tmap_id.to_be_bytes());
    altr.extend_from_slice(&base_id.to_be_bytes());
    let mut grpl = Vec::with_capacity(8 + altr.len());
    grpl.extend_from_slice(&((8 + altr.len()) as u32).to_be_bytes());
    grpl.extend_from_slice(b"grpl");
    grpl.extend_from_slice(&altr);
    let insert_at = meta_box.end;
    let grow = grpl.len() as u64;
    // Shift file offsets before splicing, while positions are still the
    // original's.
    let iloc = *child(&children, b"iloc").ok_or_else(|| surgery("no iloc"))?;
    shift_iloc(&mut data, &iloc, insert_at as u64, grow)?;
    let new_meta = (meta_box.end - meta_box.start) as u64 + grow;
    let size = u32::try_from(new_meta).map_err(|_| surgery("meta outgrew 32 bits"))?;
    data[meta_box.start..meta_box.start + 4].copy_from_slice(&size.to_be_bytes());
    data.splice(insert_at..insert_at, grpl);
    Ok(data)
}

/// Add `grow` to every construction method 0 extent offset (plus its item's
/// base offset) that points at or past `from`.
fn shift_iloc(data: &mut [u8], iloc: &BoxAt, from: u64, grow: u64) -> Result<(), PixlError> {
    let version = data[iloc.payload];
    let mut at = iloc.payload + 4;
    let sizes = data[at];
    let more = data[at + 1];
    let (offset_size, length_size) = ((sizes >> 4) as usize, (sizes & 15) as usize);
    let base_size = (more >> 4) as usize;
    let index_size = if version == 1 || version == 2 {
        (more & 15) as usize
    } else {
        0
    };
    at += 2;
    let count = if version < 2 {
        let n = be16(data, at).ok_or_else(|| surgery("iloc"))? as usize;
        at += 2;
        n
    } else {
        let n = be32(data, at).ok_or_else(|| surgery("iloc"))? as usize;
        at += 4;
        n
    };
    let write = |data: &mut [u8], at: usize, width: usize, v: u64| -> Result<(), PixlError> {
        if width < 8 && v >> (8 * width) != 0 {
            return Err(surgery(format!(
                "an iloc offset no longer fits {width} bytes"
            )));
        }
        for i in 0..width {
            data[at + i] = (v >> (8 * (width - 1 - i))) as u8;
        }
        Ok(())
    };
    for _ in 0..count {
        at += if version < 2 { 2 } else { 4 };
        let method = if version == 1 || version == 2 {
            let v = (be16(data, at).ok_or_else(|| surgery("iloc"))? & 15) as u8;
            at += 2;
            v
        } else {
            0
        };
        at += 2;
        let base_at = at;
        let base = be_n(data, at, base_size).ok_or_else(|| surgery("iloc"))?;
        at += base_size;
        let n = be16(data, at).ok_or_else(|| surgery("iloc"))? as usize;
        at += 2;
        let mut extents = Vec::with_capacity(n);
        for _ in 0..n {
            at += index_size;
            extents.push(at);
            at += offset_size + length_size;
        }
        if method != 0 {
            continue;
        }
        if base_size > 0 && base >= from {
            write(data, base_at, base_size, base + grow)?;
            continue;
        }
        for e in extents {
            let off = be_n(data, e, offset_size).ok_or_else(|| surgery("iloc"))?;
            if base + off >= from {
                if offset_size == 0 {
                    return Err(surgery("an iloc extent with no offset field to move"));
                }
                write(data, e, offset_size, off + grow)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
    fn the_iphones_tmap_is_found_with_its_items_and_data() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/heic/IMG_1941.heic");
        let data = std::fs::read(path).unwrap();
        let t = find_tmap(&data).expect("a tmap item");
        assert_eq!((t.tmap_id, t.base_id, t.map_id), (100, 49, 94));
        assert_eq!(t.data.len(), 62, "the tmap payload in idat");
        assert_eq!(t.data[0], 0, "version 0");
        let m = crate::gainmap::iso::parse(&t.data[1..]).unwrap();
        assert!((m.alternate_headroom - 2.294922).abs() < 1e-6);
    }

    /// The walk iOS reads with, held to what libheif reads of an iPhone's file.
    #[test]
    #[cfg(feature = "libheif")]
    fn the_boxes_name_the_metadata_and_the_apple_map_as_libheif_does() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/images/iphone_gainmap.heic"
        );
        let data = std::fs::read(path).unwrap();
        let meta = crate::decode::heif::header(&data).unwrap().meta;
        let exif = metadata_of(&data, 7)
            .into_iter()
            .find(|b| b.kind == "Exif")
            .expect("an Exif item");
        assert_eq!(
            Some(crate::metadata::tiff_from_offset_block(&exif.data)),
            meta.exif.as_deref()
        );
        assert!(auxiliaries(&data, 7).contains(&(10, crate::gainmap::apple::AUX_TYPE.to_string())));
    }

    fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    }

    /// Sizes a hostile file states (ISO/IEC 14496-12 § 4.2): each walker
    /// stops at the box, after the one good box before it.
    #[test]
    fn a_hostile_box_size_ends_the_walk() {
        let large = |size: u64| [&[0, 0, 0, 1][..], b"free", &size.to_be_bytes()].concat();
        let sized = |size: u32| [&size.to_be_bytes()[..], b"free", &[0; 8]].concat();
        for (name, tail) in [
            // The size that wraps `end` back onto the box before.
            ("wraps back", large(u64::MAX - 7)),
            ("u64::MAX", large(u64::MAX)),
            ("largesize below its header", large(15)),
            ("largesize past the end", large(17)),
            ("largesize cut short", large(16)[..12].to_vec()),
            ("size below the header", sized(7)),
            ("size past the end", sized(17)),
            ("no header", vec![0; 7]),
        ] {
            let data = [boxed(b"free", &[]), tail].concat();
            assert_eq!(boxes(&data, 0, data.len()).len(), 1, "{name}");
            assert_eq!(crate::decode::heif::boxes(&data).len(), 1, "{name}");
            assert_eq!(find_tmap(&data), None, "{name}");
        }
        // Size 0: to the end of what holds it.
        let data = [boxed(b"free", &[]), sized(0)].concat();
        assert_eq!(boxes(&data, 0, data.len()).len(), 2);
        assert_eq!(boxes(&data, 0, data.len())[1].end, data.len());
    }

    /// An `iloc` whose extents take no bytes, or repeat the file, gives no
    /// item data.
    #[test]
    fn an_iloc_cannot_ask_for_more_than_the_file() {
        let meta_of = |iloc: &[u8]| {
            let data = boxed(b"meta", &[&[0; 4][..], &boxed(b"iloc", iloc)].concat());
            let (_, children) = meta(&data).unwrap();
            item_data(&data, &children, 1)
        };
        // Version 0, one item (ID 1), 4-byte offsets and lengths.
        let item = |extents: &[(u32, u32)]| {
            let mut b = vec![0, 0, 0, 0, 0x44, 0, 0, 1, 0, 1, 0, 0];
            b.extend_from_slice(&(extents.len() as u16).to_be_bytes());
            for (off, len) in extents {
                b.extend_from_slice(&off.to_be_bytes());
                b.extend_from_slice(&len.to_be_bytes());
            }
            b
        };
        assert_eq!(meta_of(&item(&[(0, 4)])).map(|d| d.len()), Some(4));
        assert_eq!(meta_of(&item(&[(0, 30), (0, 30)])), None, "repeated");
        // All widths zero, 65 535 extents.
        let zero = [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0xFF, 0xFF];
        assert_eq!(meta_of(&zero), None);
        // Version 2 states the item count in 32 bits.
        let count = [2, 0, 0, 0, 0x44, 0, 0xFF, 0xFF, 0xFF, 0xFF];
        assert_eq!(meta_of(&count), None);
    }

    #[test]
    fn a_file_without_a_tmap_has_none() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/images/heic_test.heic");
        assert_eq!(find_tmap(&std::fs::read(path).unwrap()), None);
    }
}
