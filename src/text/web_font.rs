//! WOFF 1.0 and WOFF 2.0 (W3C Recommendations) unpacked to the OpenType face
//! inside. Written from the specifications; Brotli's own decoder is the
//! `brotli-decompressor` crate.
//!
//! What comes out is one plain font: the face the caller named, its tables
//! sorted by tag. A WOFF 2.0 file's `glyf`, `loca` and `hmtx` are usually
//! stored transformed, and are rebuilt here. A collection's other faces are
//! read past, not built. The table checksums are left at zero: nothing that
//! reads this font looks at them, and the bytes never leave the engine.

use std::io::Read;

use crate::error::PixlError;

/// What a font file is. The caller says; nothing is recognised by its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FontFormat {
    /// An OpenType or TrueType file, or a collection of them, as it is.
    OpenType,
    /// WOFF 1.0. `max_bytes` is the most the unpacked font may take, checked
    /// before anything is unpacked. At least 1.
    Woff {
        /// The most bytes the unpacked font may take, at least 1.
        max_bytes: u64,
    },
    /// WOFF 2.0, a collection's faces included. `max_bytes` as for `Woff`:
    /// it holds the decompressed tables and, apart from them, the font
    /// rebuilt from them.
    Woff2 {
        /// The most bytes of tables, and of rebuilt font, at least 1.
        max_bytes: u64,
    },
}

type Tag = [u8; 4];

const GLYF: Tag = *b"glyf";
const LOCA: Tag = *b"loca";
const HMTX: Tag = *b"hmtx";

fn broken(what: impl std::fmt::Display) -> PixlError {
    PixlError::invalid("bytes", format!("not a readable web font: {what}"))
}

/// `max_bytes` as a size of this machine.
fn budget(max_bytes: u64) -> Result<usize, PixlError> {
    if max_bytes == 0 {
        return Err(PixlError::invalid("format.max_bytes", "must be at least 1"));
    }
    Ok(usize::try_from(max_bytes).unwrap_or(usize::MAX))
}

fn too_large(most: usize) -> PixlError {
    PixlError::invalid(
        "format.max_bytes",
        format!("the font unpacks to more than {most} bytes"),
    )
}

/// Big-endian reads that never pass the end.
struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], PixlError> {
        if n > self.data.len() {
            return Err(broken("it ends early"));
        }
        let (head, tail) = self.data.split_at(n);
        self.data = tail;
        Ok(head)
    }

    fn part(&mut self, n: usize) -> Result<Reader<'a>, PixlError> {
        Ok(Reader {
            data: self.take(n)?,
        })
    }

    fn u8(&mut self) -> Result<u8, PixlError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, PixlError> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, PixlError> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn size(&mut self) -> Result<usize, PixlError> {
        usize::try_from(self.u32()?).map_err(|_| broken("a length is too large"))
    }

    fn tag(&mut self) -> Result<Tag, PixlError> {
        Ok(self.u32()?.to_be_bytes())
    }

    /// WOFF2 section 6.1.1, 255UInt16.
    fn short(&mut self) -> Result<u16, PixlError> {
        Ok(match self.u8()? {
            253 => self.u16()?,
            254 => u16::from(self.u8()?) + 506,
            255 => u16::from(self.u8()?) + 253,
            code => u16::from(code),
        })
    }

    /// WOFF2 section 4.1, UIntBase128: at most five bytes, no leading zero.
    fn base128(&mut self) -> Result<usize, PixlError> {
        let mut value: u32 = 0;
        for i in 0..5 {
            let b = self.u8()?;
            if (i == 0 && b == 0x80) || value > u32::MAX >> 7 {
                return Err(broken("a table length is not written as it must be"));
            }
            value = (value << 7) | u32::from(b & 0x7F);
            if b & 0x80 == 0 {
                return usize::try_from(value).map_err(|_| broken("a length is too large"));
            }
        }
        Err(broken("a table length has more than five bytes"))
    }
}

/// One plain font of `tables`.
fn assemble(
    flavor: u32,
    mut tables: Vec<(Tag, Vec<u8>)>,
    most: usize,
) -> Result<Vec<u8>, PixlError> {
    tables.sort_by_key(|(tag, _)| *tag);
    if tables.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(broken("it holds a table twice"));
    }
    // The directory's own search fields hold no more than 4095.
    let count = match tables.len() {
        0 => return Err(broken("it holds no table")),
        n @ 1..=4095 => n as u16,
        _ => return Err(broken("it has too many tables")),
    };
    let head = 12 + 16 * tables.len();
    let size = tables
        .iter()
        .try_fold(head, |at, (_, t)| {
            at.checked_add(t.len())?.checked_next_multiple_of(4)
        })
        .filter(|&n| n <= most && u32::try_from(n).is_ok())
        .ok_or_else(|| too_large(most))?;
    let log = count.ilog2() as u16;
    let range = 16 << log;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(&flavor.to_be_bytes());
    for v in [count, range, log, count * 16 - range] {
        out.extend_from_slice(&v.to_be_bytes());
    }
    let mut at = head;
    for (tag, t) in &tables {
        out.extend_from_slice(tag);
        // The checksum, then where the table lies: both fit, as `size` does.
        for v in [0, at as u32, t.len() as u32] {
            out.extend_from_slice(&v.to_be_bytes());
        }
        at = (at + t.len()).next_multiple_of(4);
    }
    for (_, t) in &tables {
        out.extend_from_slice(t);
        out.resize(out.len().next_multiple_of(4), 0);
    }
    Ok(out)
}

/// Exactly `size` bytes of `from`, which must end there.
fn inflate(from: impl Read, size: usize, how: &str) -> Result<Vec<u8>, PixlError> {
    let mut out = Vec::with_capacity(size);
    from.take(size as u64 + 1)
        .read_to_end(&mut out)
        .map_err(|e| broken(format!("its {how} data is damaged: {e}")))?;
    match out.len() == size {
        true => Ok(out),
        false => Err(broken(format!(
            "its {how} data is not of the size it states"
        ))),
    }
}

/// The header both versions begin with, past the signature: the flavor and
/// the number of tables. The file must be as long as it says.
fn header(
    r: &mut Reader,
    len: usize,
    signature: &[u8; 4],
    name: &str,
) -> Result<(u32, u16), PixlError> {
    if r.tag()? != *signature {
        return Err(PixlError::invalid(
            "format",
            format!("the bytes are not {name}"),
        ));
    }
    let flavor = r.u32()?;
    if r.size()? != len {
        return Err(broken("it is not as long as it states"));
    }
    let tables = r.u16()?;
    if r.u16()? != 0 {
        return Err(broken("a reserved field is set"));
    }
    Ok((flavor, tables))
}

/// WOFF 1.0: each table stored, or compressed by itself with zlib.
pub(super) fn woff(bytes: &[u8], max_bytes: u64) -> Result<Vec<u8>, PixlError> {
    let most = budget(max_bytes)?;
    let mut r = Reader { data: bytes };
    let (flavor, count) = header(&mut r, bytes.len(), b"wOFF", "WOFF 1.0")?;
    // The unpacked size, which the tables state again; the version; the
    // metadata's and the private block's places, which are not read.
    r.take(4 + 4 + 12 + 8)?;
    let mut entries = Vec::with_capacity(usize::from(count));
    let mut total = 0usize;
    for _ in 0..count {
        let (tag, offset, stored, size) = (r.tag()?, r.size()?, r.size()?, r.size()?);
        r.take(4)?;
        let end = offset.checked_add(stored);
        let part = end
            .and_then(|end| bytes.get(offset..end))
            .ok_or_else(|| broken("a table lies outside the file"))?;
        if stored > size {
            return Err(broken("a table is larger stored than unpacked"));
        }
        total = total
            .checked_add(size)
            .filter(|&t| t <= most)
            .ok_or_else(|| too_large(most))?;
        entries.push((tag, part, size));
    }
    let tables = entries
        .into_iter()
        .map(|(tag, part, size)| {
            Ok((
                tag,
                match part.len() == size {
                    true => part.to_vec(),
                    false => inflate(flate2::read::ZlibDecoder::new(part), size, "zlib")?,
                },
            ))
        })
        .collect::<Result<Vec<_>, PixlError>>()?;
    assemble(flavor, tables, most)
}

/// WOFF2 section 4.1's known table tags, by index.
const KNOWN: [&[u8; 4]; 63] = [
    b"cmap", b"head", b"hhea", b"hmtx", b"maxp", b"name", b"OS/2", b"post", b"cvt ", b"fpgm",
    b"glyf", b"loca", b"prep", b"CFF ", b"VORG", b"EBDT", b"EBLC", b"gasp", b"hdmx", b"kern",
    b"LTSH", b"PCLT", b"VDMX", b"vhea", b"vmtx", b"BASE", b"GDEF", b"GPOS", b"GSUB", b"EBSC",
    b"JSTF", b"MATH", b"CBDT", b"CBLC", b"COLR", b"CPAL", b"SVG ", b"sbix", b"acnt", b"avar",
    b"bdat", b"bloc", b"bsln", b"cvar", b"fdsc", b"feat", b"fmtx", b"fvar", b"gvar", b"hsty",
    b"just", b"lcar", b"mort", b"morx", b"opbd", b"prop", b"trak", b"Zapf", b"Silf", b"Glat",
    b"Gloc", b"Feat", b"Sill",
];

/// One table of the directory, and where it lies in the unpacked stream.
struct Entry {
    tag: Tag,
    transformed: bool,
    at: usize,
    len: usize,
}

/// WOFF 2.0: every table in one Brotli stream, some of them transformed.
/// The face `index`.
pub(super) fn woff2(bytes: &[u8], index: u32, max_bytes: u64) -> Result<Vec<u8>, PixlError> {
    let most = budget(max_bytes)?;
    let mut r = Reader { data: bytes };
    let (flavor, count) = header(&mut r, bytes.len(), b"wOF2", "WOFF 2.0")?;
    // The unpacked size is a hint the specification tells readers not to rely on.
    r.take(4)?;
    let compressed = r.size()?;
    r.take(4 + 12 + 8)?;

    let mut entries = Vec::with_capacity(usize::from(count));
    let mut total = 0usize;
    for _ in 0..count {
        let flags = r.u8()?;
        let tag = match KNOWN.get(usize::from(flags & 0x3F)) {
            Some(tag) => **tag,
            None => r.tag()?,
        };
        let size = r.base128()?;
        // `glyf` and `loca` are transformed by version 0 and stored by 3;
        // `hmtx` is transformed by 1; every other table is only ever stored.
        let transformed = match (tag, flags >> 6) {
            (GLYF | LOCA, 0) | (HMTX, 1) => true,
            (GLYF | LOCA, 3) => false,
            (GLYF | LOCA, _) => return Err(broken("a table's transform is unknown")),
            (_, 0) => false,
            _ => return Err(broken("a table's transform is unknown")),
        };
        let len = match transformed {
            true => r.base128()?,
            false => size,
        };
        if tag == LOCA && transformed && len != 0 {
            return Err(broken("its transformed loca table is not empty"));
        }
        entries.push(Entry {
            tag,
            transformed,
            at: total,
            len,
        });
        total = total
            .checked_add(len)
            .filter(|&t| t <= most)
            .ok_or_else(|| too_large(most))?;
    }

    let (flavor, face) = match flavor.to_be_bytes() == *b"ttcf" {
        true => collection_face(&mut r, index, entries.len())?,
        false if index == 0 => (flavor, (0..entries.len()).collect()),
        false => return Err(no_face(index)),
    };
    let stream = inflate(
        brotli_decompressor::Decompressor::new(r.take(compressed)?, 4096),
        total,
        "Brotli",
    )?;
    let of = |i: usize| -> &[u8] { &stream[entries[i].at..entries[i].at + entries[i].len] };
    let find = |tag: Tag| face.iter().copied().find(|&i| entries[i].tag == tag);

    // The outlines first: the other two transforms are told by them.
    let (glyf, loca) = (find(GLYF), find(LOCA));
    if glyf.map(|i| entries[i].transformed) != loca.map(|i| entries[i].transformed) {
        return Err(broken(
            "only one of its glyf and loca tables is transformed",
        ));
    }
    let outlines = glyf
        .filter(|&i| entries[i].transformed)
        .map(|i| outlines(of(i), most))
        .transpose()?;
    let hmtx = match find(HMTX).filter(|&i| entries[i].transformed) {
        None => None,
        Some(i) => {
            let shapes = outlines
                .as_ref()
                .ok_or_else(|| broken("its hmtx table is transformed and its glyf table is not"))?;
            let hhea = find(*b"hhea")
                .map(of)
                .ok_or_else(|| broken("it has no hhea table"))?;
            let metrics = Reader {
                data: hhea.get(34..).unwrap_or(&[]),
            }
            .u16()?;
            Some(metrics_table(of(i), usize::from(metrics), &shapes.left)?)
        }
    };

    let mut size = 0usize;
    let mut tables = Vec::with_capacity(face.len());
    let (mut glyf_made, mut loca_made) = match outlines {
        Some(o) => (Some(o.glyf), Some(o.loca)),
        None => (None, None),
    };
    let mut hmtx_made = hmtx;
    for &i in &face {
        let entry = &entries[i];
        let made = match entry.tag {
            GLYF => glyf_made.take(),
            LOCA => loca_made.take(),
            HMTX => hmtx_made.take(),
            _ => None,
        };
        let table = match (entry.transformed, made) {
            (true, Some(table)) => table,
            (true, None) => return Err(broken("it holds a table twice")),
            (false, _) => of(i).to_vec(),
        };
        size = size
            .checked_add(table.len())
            .filter(|&s| s <= most)
            .ok_or_else(|| too_large(most))?;
        tables.push((entry.tag, table));
    }
    assemble(flavor, tables, most)
}

fn no_face(index: u32) -> PixlError {
    PixlError::invalid("index", format!("the file has no face {index}"))
}

/// WOFF2 section 4.2: the flavor and the tables of the collection's face
/// `index`. Every face is read, for the compressed data begins after them.
fn collection_face(
    r: &mut Reader,
    index: u32,
    tables: usize,
) -> Result<(u32, Vec<usize>), PixlError> {
    r.take(4)?;
    let faces = r.short()?;
    let mut found = None;
    for face in 0..u32::from(faces) {
        let count = r.short()?;
        let flavor = r.u32()?;
        let own = (0..count)
            .map(|_| {
                let i = usize::from(r.short()?);
                match i < tables {
                    true => Ok(i),
                    false => Err(broken("a face names a table that is not there")),
                }
            })
            .collect::<Result<Vec<_>, PixlError>>()?;
        if face == index {
            found = Some((flavor, own));
        }
    }
    found.ok_or_else(|| no_face(index))
}

/// The tables a transformed `glyf` becomes, and each glyph's left edge.
struct Outlines {
    glyf: Vec<u8>,
    loca: Vec<u8>,
    left: Vec<i16>,
}

/// The seven streams of a transformed `glyf` (WOFF2 section 5.1).
struct Streams<'a> {
    points: Reader<'a>,
    flags: Reader<'a>,
    coordinates: Reader<'a>,
    composites: Reader<'a>,
    boxes: Reader<'a>,
    instructions: Reader<'a>,
}

fn bit(bits: &[u8], i: usize) -> bool {
    bits.get(i / 8).is_some_and(|b| b & (0x80 >> (i % 8)) != 0)
}

fn outlines(table: &[u8], most: usize) -> Result<Outlines, PixlError> {
    let mut r = Reader { data: table };
    r.take(2)?;
    let options = r.u16()?;
    let count = usize::from(r.u16()?);
    let long = r.u16()? != 0;
    let mut sizes = [0usize; 7];
    for size in &mut sizes {
        *size = r.size()?;
    }
    let mut contours = r.part(sizes[0])?;
    let points = r.part(sizes[1])?;
    let flags = r.part(sizes[2])?;
    let coordinates = r.part(sizes[3])?;
    let composites = r.part(sizes[4])?;
    let mut boxes = r.part(sizes[5])?;
    let has_box = boxes.take(count.div_ceil(32) * 4)?;
    let instructions = r.part(sizes[6])?;
    let overlaps: &[u8] = match options & 1 {
        0 => &[],
        _ => r.take(count.div_ceil(8))?,
    };
    let mut s = Streams {
        points,
        flags,
        coordinates,
        composites,
        boxes,
        instructions,
    };

    let mut glyf = Vec::new();
    let mut offsets = Vec::with_capacity(count + 1);
    let mut left = Vec::with_capacity(count);
    offsets.push(0);
    for i in 0..count {
        let start = glyf.len();
        let stated = bit(has_box, i);
        match contours.u16()? {
            0 if stated => return Err(broken(format!("glyph {i} is empty and has a box"))),
            0 => {}
            0xFFFF if !stated => {
                return Err(broken(format!("glyph {i} is composite and has no box")));
            }
            0xFFFF => composite(&mut s, &mut glyf)?,
            n if n > 0x7FFF => return Err(broken(format!("glyph {i} has a bad contour count"))),
            n => simple(&mut s, usize::from(n), stated, bit(overlaps, i), &mut glyf)?,
        }
        left.push(match glyf.get(start + 2..start + 4) {
            Some(b) => i16::from_be_bytes([b[0], b[1]]),
            None => 0,
        });
        glyf.resize(glyf.len().next_multiple_of(4), 0);
        if glyf.len() > most {
            return Err(too_large(most));
        }
        offsets.push(glyf.len());
    }
    let mut loca = Vec::with_capacity(offsets.len() * if long { 4 } else { 2 });
    for at in offsets {
        match long {
            true => loca.extend_from_slice(
                &u32::try_from(at)
                    .map_err(|_| broken("its glyphs take more than 4 GB"))?
                    .to_be_bytes(),
            ),
            false => loca.extend_from_slice(
                &u16::try_from(at / 2)
                    .map_err(|_| broken("its glyphs do not fit the short loca it states"))?
                    .to_be_bytes(),
            ),
        }
    }
    Ok(Outlines { glyf, loca, left })
}

/// A composite glyph: its component records as they are, a box, and the
/// instructions the last record announces.
fn composite(s: &mut Streams, out: &mut Vec<u8>) -> Result<(), PixlError> {
    const WORDS: u16 = 1;
    const ONE_SCALE: u16 = 1 << 3;
    const MORE: u16 = 1 << 5;
    const TWO_SCALES: u16 = 1 << 6;
    const MATRIX: u16 = 1 << 7;
    const INSTRUCTIONS: u16 = 1 << 8;

    let all = s.composites.data;
    let mut flags = MORE;
    let mut instructed = false;
    while flags & MORE != 0 {
        flags = s.composites.u16()?;
        instructed |= flags & INSTRUCTIONS != 0;
        let arguments = if flags & WORDS != 0 { 4 } else { 2 };
        let scale = match () {
            _ if flags & ONE_SCALE != 0 => 2,
            _ if flags & TWO_SCALES != 0 => 4,
            _ if flags & MATRIX != 0 => 8,
            _ => 0,
        };
        s.composites.take(2 + arguments + scale)?;
    }
    out.extend_from_slice(&0xFFFFu16.to_be_bytes());
    out.extend_from_slice(s.boxes.take(8)?);
    out.extend_from_slice(&all[..all.len() - s.composites.data.len()]);
    if instructed {
        let n = s.coordinates.short()?;
        out.extend_from_slice(&n.to_be_bytes());
        out.extend_from_slice(s.instructions.take(usize::from(n))?);
    }
    Ok(())
}

/// One point's move and whether it is on the curve: a flag byte and up to
/// four more, as WOFF2 section 5.2's table says.
fn moved(flags: &mut Reader, more: &mut Reader) -> Result<(i32, i32, bool), PixlError> {
    let flag = flags.u8()?;
    let code = i32::from(flag & 0x7F);
    let mut byte = || more.u8().map(i32::from);
    // Bit 0 of the code is the sign of x (of y where only y moves), bit 1 of y.
    let signed = |bit: i32, v: i32| if code & bit != 0 { v } else { -v };
    let (dx, dy) = match code {
        0..=9 => (0, signed(1, (code / 2) * 256 + byte()?)),
        10..=19 => (signed(1, ((code - 10) / 2) * 256 + byte()?), 0),
        20..=83 => {
            let (k, b) = (code - 20, byte()?);
            (
                signed(1, 1 + 16 * (k / 16) + b / 16),
                signed(2, 1 + 16 * (k / 4 % 4) + b % 16),
            )
        }
        84..=119 => {
            let (k, x, y) = (code - 84, byte()?, byte()?);
            (
                signed(1, 1 + 256 * (k / 12) + x),
                signed(2, 1 + 256 * (k / 4 % 3) + y),
            )
        }
        120..=123 => {
            let (a, b, c) = (byte()?, byte()?, byte()?);
            (signed(1, a * 16 + b / 16), signed(2, (b % 16) * 256 + c))
        }
        _ => {
            let (a, b, c, d) = (byte()?, byte()?, byte()?, byte()?);
            (signed(1, a * 256 + b), signed(2, c * 256 + d))
        }
    };
    Ok((dx, dy, flag & 0x80 == 0))
}

fn simple(
    s: &mut Streams,
    contours: usize,
    stated_box: bool,
    overlaps: bool,
    out: &mut Vec<u8>,
) -> Result<(), PixlError> {
    const ON: u8 = 1;
    const X_SHORT: u8 = 1 << 1;
    const Y_SHORT: u8 = 1 << 2;
    const X_SAME: u8 = 1 << 4;
    const Y_SAME: u8 = 1 << 5;
    const OVERLAP: u8 = 1 << 6;

    let mut ends = Vec::with_capacity(contours * 2);
    let mut count = 0usize;
    for _ in 0..contours {
        count += usize::from(s.points.short()?);
        let last = count
            .checked_sub(1)
            .and_then(|n| u16::try_from(n).ok())
            .ok_or_else(|| broken("a contour's points cannot be counted"))?;
        ends.extend_from_slice(&last.to_be_bytes());
    }
    // Each point takes a flag byte, so what is allocated is no more than is there.
    if count > s.flags.data.len() {
        return Err(broken("it ends early"));
    }
    let (mut flags, mut xs, mut ys) = (
        Vec::with_capacity(count),
        Vec::with_capacity(count * 2),
        Vec::with_capacity(count * 2),
    );
    let (mut x, mut y) = (0i32, 0i32);
    let mut bounds = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    // A move in as few bytes as TrueType has for it, and what its flag says.
    let packed = |v: i32, short: u8, same: u8, to: &mut Vec<u8>| -> Result<u8, PixlError> {
        Ok(match v {
            0 => same,
            1..=255 => {
                to.push(v as u8);
                short | same
            }
            -255..=-1 => {
                to.push(-v as u8);
                short
            }
            _ => {
                let v = i16::try_from(v).map_err(|_| broken("a point moves too far"))?;
                to.extend_from_slice(&v.to_be_bytes());
                0
            }
        })
    };
    for i in 0..count {
        let (dx, dy, on) = moved(&mut s.flags, &mut s.coordinates)?;
        (x, y) = (x + dx, y + dy);
        bounds = [
            bounds[0].min(x),
            bounds[1].min(y),
            bounds[2].max(x),
            bounds[3].max(y),
        ];
        flags.push(
            if on { ON } else { 0 }
                | if overlaps && i == 0 { OVERLAP } else { 0 }
                | packed(dx, X_SHORT, X_SAME, &mut xs)?
                | packed(dy, Y_SHORT, Y_SAME, &mut ys)?,
        );
    }
    let n = s.coordinates.short()?;
    let instructions = s.instructions.take(usize::from(n))?;

    // `contours` came from 16 bits, below 0x8000.
    out.extend_from_slice(&(contours as u16).to_be_bytes());
    match stated_box {
        true => out.extend_from_slice(s.boxes.take(8)?),
        false => {
            for v in bounds {
                let v = i16::try_from(v).map_err(|_| broken("a point lies too far out"))?;
                out.extend_from_slice(&v.to_be_bytes());
            }
        }
    }
    out.extend_from_slice(&ends);
    out.extend_from_slice(&n.to_be_bytes());
    out.extend_from_slice(instructions);
    out.extend_from_slice(&flags);
    out.extend_from_slice(&xs);
    out.extend_from_slice(&ys);
    Ok(())
}

/// A transformed `hmtx` (WOFF2 section 5.4): the side bearings it leaves out
/// are the glyphs' left edges.
fn metrics_table(table: &[u8], metrics: usize, left: &[i16]) -> Result<Vec<u8>, PixlError> {
    let mut r = Reader { data: table };
    let flags = r.u8()?;
    if flags & !3 != 0 || flags == 0 {
        return Err(broken("its hmtx transform is unknown"));
    }
    if metrics == 0 || metrics > left.len() {
        return Err(broken(
            "its hhea table counts more metrics than there are glyphs",
        ));
    }
    let mut advances = r.part(metrics * 2)?;
    let (own, rest) = left.split_at(metrics);
    let mut bearings = |omitted: bool, from: &[i16]| -> Result<Vec<u16>, PixlError> {
        from.iter()
            .map(|&edge| match omitted {
                true => Ok(edge as u16),
                false => r.u16(),
            })
            .collect()
    };
    let own = bearings(flags & 1 != 0, own)?;
    let rest = bearings(flags & 2 != 0, rest)?;
    let mut out = Vec::with_capacity(metrics * 4 + rest.len() * 2);
    for bearing in own {
        out.extend_from_slice(advances.take(2)?);
        out.extend_from_slice(&bearing.to_be_bytes());
    }
    for bearing in rest {
        out.extend_from_slice(&bearing.to_be_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_variable_length_numbers_read_as_the_specification_writes_them() {
        // Section 6.1.1: 506 has three spellings.
        for bytes in [&[255u8, 253][..], &[254, 0], &[253, 1, 250]] {
            assert_eq!(Reader { data: bytes }.short().unwrap(), 506);
        }
        // Section 4.1: 63 is one byte, 2^32 - 1 five; a leading zero is refused.
        assert_eq!(Reader { data: &[0x3F] }.base128().unwrap(), 63);
        let most = [0x8F, 0xFF, 0xFF, 0xFF, 0x7F];
        assert_eq!(Reader { data: &most }.base128().unwrap(), 0xFFFF_FFFF);
        assert!(
            Reader {
                data: &[0x80, 0x3F]
            }
            .base128()
            .is_err()
        );
    }

    /// A transformed glyf of an empty glyph and a triangle (10, 0), (110, 0),
    /// (110, 300), by hand.
    fn triangle() -> Vec<u8> {
        let mut t = vec![0, 0, 0, 0, 0, 2, 0, 0];
        for size in [4u32, 1, 3, 5, 0, 4, 0] {
            t.extend_from_slice(&size.to_be_bytes());
        }
        t.extend_from_slice(&[0, 0, 0, 1]); // contours
        t.push(3); // points
        t.extend_from_slice(&[11, 11, 3]); // +x, +x, +y with 256 added
        t.extend_from_slice(&[10, 100, 44, 0]); // the moves, no instructions
        t.push(0); // spare: read by nothing
        t.extend_from_slice(&[0; 4]); // no stated box
        t
    }

    #[test]
    fn a_transformed_glyph_and_its_metrics_are_rebuilt() {
        let o = outlines(&triangle(), 1 << 16).unwrap();
        let glyph = [
            0, 1, 0, 10, 0, 0, 0, 110, 1, 44, // one contour; the box
            0, 2, 0, 0, // the last point; no instructions
            0x33, 0x33, 0x11, // on the curve: x short, y short and nought
            10, 100, 1, 44, // the moves
            0, 0, 0,
        ];
        assert_eq!(o.glyf, glyph);
        assert_eq!(o.loca, [0, 0, 0, 0, 0, 12]);
        assert_eq!(o.left, [0, 10]);
        // One advance for both glyphs, every bearing left out.
        assert_eq!(
            metrics_table(&[3, 2, 88], 1, &o.left).unwrap(),
            [2, 88, 0, 0, 0, 10]
        );
        assert!(outlines(&triangle(), 8).is_err(), "the bound holds");
    }

    #[test]
    fn a_woff_unpacks_to_its_tables() {
        let mut f = b"wOFF".to_vec();
        f.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        f.extend_from_slice(&68u32.to_be_bytes());
        f.extend_from_slice(&[0, 1, 0, 0]);
        f.resize(44, 0);
        f.extend_from_slice(b"test");
        for v in [64u32, 4, 4, 0] {
            f.extend_from_slice(&v.to_be_bytes());
        }
        f.extend_from_slice(&[1, 2, 3, 4]);
        let font = woff(&f, 64).unwrap();
        assert_eq!(font[4..12], [0, 1, 0, 16, 0, 0, 0, 0]);
        assert_eq!(
            font[12..],
            [
                b't', b'e', b's', b't', 0, 0, 0, 0, 0, 0, 0, 28, 0, 0, 0, 4, 1, 2, 3, 4
            ]
        );
        assert!(woff(&f, 3).is_err(), "the bound holds");
    }
}
