//! What a font's own programs may ask for. ttf-parser bounds only how deep a
//! composite glyph, a charstring's subroutines and a COLR paint graph go, not
//! how wide, and nothing can stop it once started: a font under 1 KB may ask
//! for billions of contours. So every glyph's work is counted once, when the
//! font is read, the way ttf-parser would do it, and a font with a glyph over
//! the budget is refused before it reaches the shaper or an outline.

use std::cell::OnceCell;
use std::collections::HashMap;

use rustybuzz::ttf_parser::{self, Face, GlyphId, Tag};

use crate::error::PixlError;

/// The most steps (points, charstring tokens, paint nodes) one glyph may
/// take. The busiest glyphs of real fonts, layered colour emoji and
/// ornaments, take tens of thousands; this leaves them twenty times that and
/// keeps a glyph's outline under a few tens of megabytes.
const MAX_GLYPH_WORK: u64 = 1 << 20;

/// The most steps counting a whole font may take. A full CJK font of 65,535
/// glyphs takes tens of millions.
const MAX_FONT_WORK: u64 = 1 << 28;

/// The nesting at which ttf-parser gives up on composite glyphs, on
/// subroutine calls and on paints.
const COMPOSITE_DEPTH: u8 = 32;
const SUBR_DEPTH: u8 = 10;
const PAINT_DEPTH: u8 = 64;

/// The straight pieces a gradient stop becomes (`text::colour`).
const STOP_WORK: u64 = 16;

/// The glyphs whose names are read to follow a `seac`: fonts that compose
/// letters so hold a few hundred.
const NAMED_GLYPHS: u16 = 4096;

/// A count over its budget, a graph that loops, or one that cannot be counted.
#[derive(Debug)]
struct Over;

/// What the font has been counted for so far.
#[derive(Default)]
struct Spent(u64);

impl Spent {
    /// Add `n` to a glyph's `total` and to the font's.
    fn add(&mut self, total: &mut u64, n: u64) -> Result<(), Over> {
        *total = total.saturating_add(n);
        self.0 = self.0.saturating_add(n);
        if *total > MAX_GLYPH_WORK || self.0 > MAX_FONT_WORK {
            return Err(Over);
        }
        Ok(())
    }
}

/// A node of a graph counted once.
#[derive(Clone, Copy)]
enum Seen {
    Visiting,
    Done(u64),
}

fn refuse(glyph: u16) -> PixlError {
    PixlError::invalid(
        "bytes",
        format!(
            "glyph {glyph} takes more than {MAX_GLYPH_WORK} steps to draw, loops, or the font takes more than {MAX_FONT_WORK} in all"
        ),
    )
}

fn u16_at(d: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(*d.get(at..)?.first_chunk()?))
}

fn u24_at(d: &[u8], at: usize) -> Option<usize> {
    let [a, b, c] = *d.get(at..)?.first_chunk()?;
    Some(usize::from(a) << 16 | usize::from(b) << 8 | usize::from(c))
}

fn u32_at(d: &[u8], at: usize) -> Option<usize> {
    usize::try_from(u32::from_be_bytes(*d.get(at..)?.first_chunk()?)).ok()
}

/// Refuse a face with a glyph over its budget: its outlines (`glyf`, else
/// `CFF `, else `CFF2`, as ttf-parser picks) and its COLR paints.
pub(super) fn face(face: &Face<'_>) -> Result<(), PixlError> {
    let table = |tag: &[u8; 4]| face.raw_face().table(Tag::from_bytes(tag));
    let mut spent = Spent::default();
    let outlines = if face.tables().glyf.is_some() {
        glyf(face, &mut spent)?
    } else if let (Some(t), Some(data)) = (face.tables().cff, table(b"CFF ")) {
        cff_costs(&t, data, &mut spent)?
    } else if let Some(data) = table(b"CFF2") {
        cff2_costs(data, &mut spent)?
    } else {
        Vec::new()
    };
    match table(b"COLR") {
        Some(data) => Colr::check(data, &outlines, &mut spent),
        None => Ok(()),
    }
}

/// Refuse a bare CFF program (a PDF's) with a glyph over its budget. One
/// ttf-parser cannot read draws nothing.
pub(crate) fn cff(data: &[u8]) -> Result<(), PixlError> {
    match ttf_parser::cff::Table::parse(data) {
        Some(t) => cff_costs(&t, data, &mut Spent::default()).map(drop),
        None => Ok(()),
    }
}

// --- glyf -----------------------------------------------------------------

struct Glyf<'a> {
    glyf: &'a [u8],
    loca: &'a [u8],
    long: bool,
    seen: HashMap<u16, Seen>,
}

fn glyf(face: &Face<'_>, spent: &mut Spent) -> Result<Vec<u64>, PixlError> {
    let table = |tag: &[u8; 4]| {
        face.raw_face()
            .table(Tag::from_bytes(tag))
            .unwrap_or_default()
    };
    let mut g = Glyf {
        glyf: table(b"glyf"),
        loca: table(b"loca"),
        long: matches!(
            face.tables().head.index_to_location_format,
            ttf_parser::head::IndexToLocationFormat::Long
        ),
        seen: HashMap::new(),
    };
    (0..face.number_of_glyphs())
        .map(|id| g.cost(id, 0, spent).map_err(|Over| refuse(id)))
        .collect()
}

impl<'a> Glyf<'a> {
    fn glyph(&self, id: u16) -> Option<&'a [u8]> {
        let i = usize::from(id);
        let at = |i: usize| {
            if self.long {
                u32_at(self.loca, i * 4)
            } else {
                u16_at(self.loca, i * 2).map(|v| usize::from(v) * 2)
            }
        };
        let (from, to) = (at(i)?, at(i + 1)?);
        self.glyf.get(from..to).filter(|d| !d.is_empty())
    }

    /// Its points, or its components' and one for each.
    fn cost(&mut self, id: u16, depth: u8, spent: &mut Spent) -> Result<u64, Over> {
        if depth >= COMPOSITE_DEPTH {
            return Err(Over);
        }
        match self.seen.get(&id) {
            Some(Seen::Visiting) => return Err(Over),
            Some(Seen::Done(n)) => return Ok(*n),
            None => {}
        }
        self.seen.insert(id, Seen::Visiting);
        let mut total = 0;
        if let Some(d) = self.glyph(id) {
            let contours = u16_at(d, 0).map_or(0, |v| v as i16);
            if contours > 0 {
                let last = u16_at(d, 10 + 2 * (contours as usize - 1));
                spent.add(&mut total, last.map_or(0, |v| u64::from(v) + 1))?;
            } else if contours < 0 {
                let mut at = 10;
                while let (Some(flags), Some(child)) = (u16_at(d, at), u16_at(d, at + 2)) {
                    spent.add(&mut total, 1)?;
                    let n = self.cost(child, depth + 1, spent)?;
                    total = total.saturating_add(n);
                    if total > MAX_GLYPH_WORK {
                        return Err(Over);
                    }
                    // ttf-parser reads offsets only when they are x, y.
                    let words = if flags & 0x0001 != 0 { 4 } else { 2 };
                    let offsets = if flags & 0x0002 != 0 { words } else { 0 };
                    let scale = if flags & 0x0080 != 0 {
                        8
                    } else if flags & 0x0040 != 0 {
                        4
                    } else if flags & 0x0008 != 0 {
                        2
                    } else {
                        0
                    };
                    if flags & 0x0020 == 0 {
                        break;
                    }
                    at += 4 + offsets + scale;
                }
            }
        }
        self.seen.insert(id, Seen::Done(total));
        Ok(total)
    }
}

// --- CFF and CFF2 ---------------------------------------------------------

/// A CFF INDEX.
#[derive(Clone, Copy, Default)]
struct Index<'a> {
    offsets: &'a [u8],
    size: usize,
    count: usize,
    data: &'a [u8],
}

impl<'a> Index<'a> {
    /// The INDEX at `at`, its count `wide` (CFF2) or not, and where it ends.
    fn read(d: &'a [u8], at: usize, wide: bool) -> Option<(Index<'a>, usize)> {
        let (count, at) = if wide {
            (u32_at(d, at)?, at + 4)
        } else {
            (usize::from(u16_at(d, at)?), at + 2)
        };
        if count == 0 || count == u32::MAX as usize {
            return Some((Index::default(), at));
        }
        let size = usize::from(*d.get(at)?);
        if !(1..=4).contains(&size) {
            return None;
        }
        let from = at + 1;
        let to = from.checked_add(count.checked_add(1)?.checked_mul(size)?)?;
        let mut index = Index {
            offsets: d.get(from..to)?,
            size,
            count,
            data: &[],
        };
        // ttf-parser takes an INDEX whose last offset is 0 as empty and
        // reads on from here.
        let Some(len) = index.offset(count) else {
            return Some((Index::default(), to));
        };
        let end = to.checked_add(len)?;
        index.data = d.get(to..end)?;
        Some((index, end))
    }

    fn offset(&self, i: usize) -> Option<usize> {
        let at = i.checked_mul(self.size)?;
        let bytes = self.offsets.get(at..at.checked_add(self.size)?)?;
        let n = bytes.iter().fold(0usize, |n, b| n << 8 | usize::from(*b));
        n.checked_sub(1)
    }

    fn get(&self, i: usize) -> Option<&'a [u8]> {
        if i >= self.count {
            return None;
        }
        self.data.get(self.offset(i)?..self.offset(i + 1)?)
    }

    /// The subroutine a call of `n` names.
    fn subroutine(&self, n: f32) -> Option<&'a [u8]> {
        let bias: i64 = match self.count {
            0..=1239 => 107,
            1240..=33899 => 1131,
            _ => 32768,
        };
        self.get(usize::try_from((n as i64).checked_add(bias)?).ok()?)
    }
}

/// A DICT's operators (two-byte ones as 1200 + the second), in order, each
/// with the operands before it; none when one of them is not a number.
type Dict = Vec<(u16, Vec<f64>)>;

fn dict(d: &[u8]) -> Dict {
    let mut out = Vec::new();
    let mut operands = Vec::new();
    let mut readable = true;
    let mut i = 0;
    while let Some(&b) = d.get(i) {
        i += 1;
        let byte = |i: usize| d.get(i).copied().map(i32::from);
        let number = match b {
            28 => {
                i += 2;
                u16_at(d, i - 2).map(|v| f64::from(v as i16))
            }
            29 => {
                i += 4;
                u32_at(d, i - 4).map(|v| f64::from(v as u32 as i32))
            }
            30 => real(d, &mut i),
            32..=246 => Some(f64::from(i32::from(b) - 139)),
            247..=250 => {
                i += 1;
                byte(i - 1).map(|v| f64::from((i32::from(b) - 247) * 256 + v + 108))
            }
            251..=254 => {
                i += 1;
                byte(i - 1).map(|v| f64::from(-(i32::from(b) - 251) * 256 - v - 108))
            }
            _ => {
                let op = if b == 12 {
                    i += 1;
                    1200 + byte(i - 1).unwrap_or(0) as u16
                } else {
                    u16::from(b)
                };
                let before = std::mem::take(&mut operands);
                out.push((op, if readable { before } else { Vec::new() }));
                readable = true;
                continue;
            }
        };
        match number {
            // ttf-parser keeps at most 513 operands.
            Some(v) if operands.len() < 513 => operands.push(v),
            Some(_) => {}
            None => readable = false,
        }
    }
    out
}

/// A DICT's real number: nibbles from `i` up to an 0xf.
fn real(d: &[u8], i: &mut usize) -> Option<f64> {
    let mut text = String::new();
    let mut readable = true;
    'number: while let Some(&n) = d.get(*i) {
        *i += 1;
        for nibble in [n >> 4, n & 0x0f] {
            match nibble {
                0..=9 => text.push(char::from(b'0' + nibble)),
                10 => text.push('.'),
                11 => text.push('E'),
                12 => text.push_str("E-"),
                14 => text.push('-'),
                15 => break 'number,
                _ => readable = false,
            }
        }
    }
    // ttf-parser reads 64 characters of one.
    let n = text.parse::<f64>().ok();
    n.filter(|_| readable && text.len() <= 64)
}

/// Which of an operator's occurrences ttf-parser reads.
#[derive(Clone, Copy)]
enum Pick {
    First,
    Last,
}

fn operands(d: &Dict, op: u16, pick: Pick) -> Option<&[f64]> {
    let mut of = d.iter().filter(|e| e.0 == op);
    let found = match pick {
        Pick::First => of.next(),
        Pick::Last => of.next_back(),
    };
    found.map(|e| e.1.as_slice())
}

fn whole(v: f64) -> Option<usize> {
    usize::try_from(v as i32).ok()
}

fn offset_of(d: &Dict, op: u16, pick: Pick) -> Option<usize> {
    match operands(d, op, pick)? {
        [v] => whole(*v),
        _ => None,
    }
}

/// A font or top DICT's Private DICT and its local subroutines.
fn local_subrs<'a>(
    data: &'a [u8],
    of: &Dict,
    private: Pick,
    subrs: Pick,
    wide: bool,
) -> Option<Index<'a>> {
    let &[size, offset] = operands(of, 18, private)? else {
        return None;
    };
    let (size, offset) = (whole(size)?, whole(offset)?);
    let private = dict(data.get(offset..offset.checked_add(size)?)?);
    let at = offset.checked_add(offset_of(&private, 19, subrs)?)?;
    Index::read(data, at, wide).map(|(i, _)| i)
}

#[derive(Clone, Copy)]
enum Format<'a> {
    /// `table` reads `seac` components by name.
    One {
        table: &'a ttf_parser::cff::Table<'a>,
    },
    /// The regions a `blend` of each `vsindex` has.
    Two {
        data: &'a [u8],
        store: Option<usize>,
    },
}

struct Charstrings<'a> {
    format: Format<'a>,
    glyphs: Index<'a>,
    global: Index<'a>,
    local: Index<'a>,
    /// The first glyphs by name, `None` for a name two share; read for the
    /// first `seac`.
    names: OnceCell<HashMap<&'a str, Option<u16>>>,
}

/// Why a walk stopped short.
enum Halt {
    /// `endchar`, or an error ttf-parser stops at too.
    End,
    Over,
}

impl From<Over> for Halt {
    fn from(_: Over) -> Self {
        Halt::Over
    }
}

/// A charstring's run: its stack (`None`: a value `blend` moves with the
/// variation coordinates), stems and regions.
#[derive(Default)]
struct Walk {
    stack: Vec<Option<f32>>,
    stems: usize,
    regions: usize,
    total: u64,
}

impl<'a> Charstrings<'a> {
    fn regions(&self, vsindex: usize) -> usize {
        let Format::Two {
            data,
            store: Some(store),
        } = self.format
        else {
            return 0;
        };
        // The store follows its own length.
        let store = store.saturating_add(2);
        u32_at(data, store.saturating_add(8 + 4 * vsindex))
            .and_then(|at| u16_at(data, store.checked_add(at)?.checked_add(4)?))
            .map_or(0, usize::from)
    }

    fn glyph(&self, i: usize, spent: &mut Spent) -> Result<u64, Over> {
        let mut walk = Walk {
            regions: self.regions(0),
            ..Walk::default()
        };
        let code = self.glyphs.get(i).unwrap_or_default();
        match self.walk(code, 0, &mut walk, spent) {
            Ok(()) | Err(Halt::End) => Ok(walk.total),
            Err(Halt::Over) => Err(Over),
        }
    }

    fn walk(&self, code: &[u8], depth: u8, w: &mut Walk, spent: &mut Spent) -> Result<(), Halt> {
        let two = matches!(self.format, Format::Two { .. });
        let most = if two { 513 } else { 48 };
        let mut i = 0;
        while let Some(&op) = code.get(i) {
            i += 1;
            spent.add(&mut w.total, 1)?;
            let byte = |i: usize| code.get(i).copied().ok_or(Halt::End);
            let number = match op {
                28 => {
                    i += 2;
                    Some(f32::from(u16_at(code, i - 2).ok_or(Halt::End)? as i16))
                }
                32..=246 => Some(f32::from(op) - 139.0),
                247..=250 => {
                    i += 1;
                    Some((f32::from(op) - 247.0) * 256.0 + f32::from(byte(i - 1)?) + 108.0)
                }
                251..=254 => {
                    i += 1;
                    Some(-(f32::from(op) - 251.0) * 256.0 - f32::from(byte(i - 1)?) - 108.0)
                }
                255 => {
                    i += 4;
                    let v = u32_at(code, i - 4).ok_or(Halt::End)? as u32 as i32;
                    Some(v as f32 / 65536.0)
                }
                _ => None,
            };
            if let Some(n) = number {
                if w.stack.len() == most {
                    return Err(Halt::End);
                }
                w.stack.push(Some(n));
                continue;
            }
            match op {
                // Stems, then the hint masks that hold a bit for each.
                1 | 3 | 18 | 23 => w.stems += w.stack.len() / 2,
                19 | 20 => {
                    w.stems += w.stack.len() / 2;
                    i += w.stems.div_ceil(8);
                }
                4..=8 | 21 | 22 | 24..=27 | 30 | 31 => {}
                10 | 29 => {
                    let subrs = if op == 10 { &self.local } else { &self.global };
                    if depth == SUBR_DEPTH {
                        return Err(Halt::End);
                    }
                    // A call whose target moves with the variation cannot
                    // be counted.
                    let n = w.stack.pop().ok_or(Halt::End)?.ok_or(Halt::Over)?;
                    let next = subrs.subroutine(n).ok_or(Halt::End)?;
                    self.walk(next, depth + 1, w, spent)?;
                    continue;
                }
                11 if !two => return Ok(()),
                12 => {
                    i += 1;
                    if !(34..=37).contains(&byte(i - 1)?) {
                        return Err(Halt::End);
                    }
                }
                14 if !two => {
                    if let Format::One { table } = self.format
                        && matches!(w.stack.len(), 4 | 5)
                    {
                        self.seac(table, depth, w, spent)?;
                    }
                    // ttf-parser stops here or, after a composed letter, goes
                    // on in the caller: counting the caller's rest covers both.
                    w.stack.clear();
                    return Ok(());
                }
                15 if two => {
                    let n = w.stack.pop().flatten().ok_or(Halt::End)?;
                    w.regions = self.regions(n as usize);
                }
                16 if two => {
                    // A count that moves cannot be followed, and ttf-parser
                    // panics on a `blend` of an empty stack.
                    let n = w.stack.pop().flatten().ok_or(Halt::Over)? as usize;
                    let len = n.saturating_mul(w.regions + 1);
                    let start = w.stack.len().checked_sub(len).ok_or(Halt::End)?;
                    spent.add(&mut w.total, len as u64)?;
                    w.stack.truncate(start + n);
                    if w.regions > 0 {
                        w.stack[start..].fill(None);
                    }
                    continue;
                }
                _ => return Err(Halt::End),
            }
            w.stack.clear();
        }
        Ok(())
    }

    /// An `endchar` that composes an accented letter from two glyphs.
    fn seac(
        &self,
        table: &'a ttf_parser::cff::Table<'a>,
        depth: u8,
        w: &mut Walk,
        spent: &mut Spent,
    ) -> Result<(), Halt> {
        if depth == SUBR_DEPTH {
            return Err(Halt::End);
        }
        // A CID-keyed program composes nothing this way, and its glyphs
        // cannot be found by name.
        if table.glyph_cid(GlyphId(0)).is_some() {
            return Err(Halt::Over);
        }
        let mut code = || -> Result<u8, Halt> {
            let n = w.stack.pop().flatten().ok_or(Halt::End)?;
            u8::try_from(n as i32).map_err(|_| Halt::End)
        };
        let (accent, base) = (code()?, code()?);
        w.stack.clear();
        for code in [base, accent] {
            let glyph = self.standard_glyph(table, code)?;
            let glyph = self.glyphs.get(usize::from(glyph)).ok_or(Halt::End)?;
            match self.walk(glyph, depth + 1, w, spent) {
                Ok(()) | Err(Halt::End) => {}
                Err(Halt::Over) => return Err(Halt::Over),
            }
        }
        Ok(())
    }

    /// The glyph ttf-parser takes for `code` of StandardEncoding.
    fn standard_glyph(&self, table: &'a ttf_parser::cff::Table<'a>, code: u8) -> Result<u16, Halt> {
        // A code with no name is glyph 0.
        let Some(name) = crate::graph::lower::pdf::standard_name(code) else {
            return Ok(0);
        };
        let names = self.names.get_or_init(|| {
            let mut names = HashMap::new();
            for g in 0..table.number_of_glyphs().min(NAMED_GLYPHS) {
                if let Some(name) = table.glyph_name(GlyphId(g)) {
                    names
                        .entry(name)
                        .and_modify(|v| *v = None)
                        .or_insert(Some(g));
                }
            }
            names
        });
        match names.get(name) {
            Some(Some(g)) => Ok(*g),
            Some(None) => Err(Halt::Over),
            None if table.number_of_glyphs() > NAMED_GLYPHS => Err(Halt::Over),
            None => Err(Halt::End),
        }
    }
}

fn cff_costs(
    table: &ttf_parser::cff::Table<'_>,
    data: &[u8],
    spent: &mut Spent,
) -> Result<Vec<u64>, PixlError> {
    let read = || {
        let header = usize::from(*data.get(2)?).max(4);
        let (_, at) = Index::read(data, header, false)?;
        let (tops, at) = Index::read(data, at, false)?;
        let (_, at) = Index::read(data, at, false)?;
        let (global, _) = Index::read(data, at, false)?;
        let top = dict(tops.get(0)?);
        let (glyphs, _) = Index::read(data, offset_of(&top, 17, Pick::Last)?, false)?;
        Some((top, glyphs, global))
    };
    let Some((top, glyphs, global)) = read() else {
        return Ok(Vec::new());
    };
    // A CID-keyed font states its local subroutines for each font DICT.
    let fonts = top.iter().any(|e| e.0 == 1230).then(|| {
        let array = offset_of(&top, 1236, Pick::Last).and_then(|at| Index::read(data, at, false));
        let select = offset_of(&top, 1237, Pick::Last).and_then(|at| data.get(at..));
        (
            array.map(|(i, _)| i).unwrap_or_default(),
            select.unwrap_or_default(),
        )
    });
    if fonts.is_some_and(|(_, select)| !in_order(select)) {
        return Err(PixlError::invalid(
            "bytes",
            "the CFF FDSelect ranges are not in rising glyph order",
        ));
    }
    let mut chars = Charstrings {
        format: Format::One { table },
        glyphs,
        global,
        local: match fonts {
            Some(_) => Index::default(),
            None => local_subrs(data, &top, Pick::Last, Pick::Last, false).unwrap_or_default(),
        },
        names: OnceCell::new(),
    };
    let mut locals: HashMap<u8, Index<'_>> = HashMap::new();
    let count = u16::try_from(glyphs.count).unwrap_or(u16::MAX);
    (0..count)
        .map(|g| {
            if let Some((array, select)) = fonts {
                chars.local = fd_of(select, g).map_or_else(Index::default, |fd| {
                    *locals.entry(fd).or_insert_with(|| {
                        let font = array.get(usize::from(fd)).map(dict);
                        font.and_then(|f| local_subrs(data, &f, Pick::First, Pick::Last, false))
                            .unwrap_or_default()
                    })
                });
            }
            chars.glyph(usize::from(g), spent).map_err(|Over| refuse(g))
        })
        .collect()
}

/// Whether a format 3 FDSelect's ranges rise, so halving finds the range
/// ttf-parser's walk does.
fn in_order(select: &[u8]) -> bool {
    if select.first() != Some(&3) {
        return true;
    }
    let n = u16_at(select, 1).map_or(0, usize::from);
    (1..n).all(|i| u16_at(select, 3 * i) <= u16_at(select, 3 + 3 * i))
}

/// The font DICT of glyph `g` in an FDSelect of format 0 or 3.
fn fd_of(select: &[u8], g: u16) -> Option<u8> {
    match select.first()? {
        0 => select.get(1 + usize::from(g)).copied(),
        3 => {
            // Ranges of (first glyph, font DICT), then the sentinel: found by
            // halving, the firsts rising.
            let n = usize::from(u16_at(select, 1)?);
            let first = |i: usize| u16_at(select, 3 + 3 * i);
            let (mut lo, mut hi) = (0, n);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if first(mid)? <= g {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            select.get(5 + 3 * lo.checked_sub(1)?).copied()
        }
        _ => None,
    }
}

fn cff2_costs(data: &[u8], spent: &mut Spent) -> Result<Vec<u64>, PixlError> {
    let read = || {
        let header = usize::from(*data.get(2)?).max(5);
        let len = usize::from(u16_at(data, 3)?);
        let top = dict(data.get(header..header.checked_add(len)?)?);
        let (global, _) = Index::read(data, header + len, true)?;
        let (glyphs, _) = Index::read(data, offset_of(&top, 17, Pick::Last)?, true)?;
        Some((top, glyphs, global))
    };
    let Some((top, glyphs, global)) = read() else {
        return Ok(Vec::new());
    };
    // ttf-parser takes every glyph's subroutines from the first font DICT
    // that has some.
    let local = offset_of(&top, 1236, Pick::Last)
        .and_then(|at| Index::read(data, at, true))
        .and_then(|(fonts, _)| {
            (0..fonts.count).find_map(|i| {
                local_subrs(data, &dict(fonts.get(i)?), Pick::First, Pick::First, true)
            })
        });
    let chars = Charstrings {
        format: Format::Two {
            data,
            store: offset_of(&top, 24, Pick::Last),
        },
        glyphs,
        global,
        local: local.unwrap_or_default(),
        names: OnceCell::new(),
    };
    let count = u16::try_from(glyphs.count).unwrap_or(u16::MAX);
    (0..count)
        .map(|g| chars.glyph(usize::from(g), spent).map_err(|Over| refuse(g)))
        .collect()
}

// --- COLR -----------------------------------------------------------------

struct Colr<'a> {
    data: &'a [u8],
    outlines: &'a [u64],
    /// `(glyph, paint)` of the version 1 glyphs, by glyph.
    glyphs: Vec<(u16, usize)>,
    /// `(glyph, first layer, layers)` of the version 0 glyphs, by glyph.
    base: Vec<(u16, u16, u16)>,
    layer_records: usize,
    /// The version 1 layer list.
    layers: usize,
    seen: HashMap<usize, Seen>,
}

impl Colr<'_> {
    fn check(data: &[u8], outlines: &[u64], spent: &mut Spent) -> Result<(), PixlError> {
        let header = || {
            Some((
                usize::from(u16_at(data, 2)?),
                u32_at(data, 4)?,
                u32_at(data, 8)?,
            ))
        };
        let Some((v0, records, layer_records)) = header() else {
            return Ok(());
        };
        let v1 = u16_at(data, 0).is_some_and(|v| v > 0);
        let stated = |at: usize| u32_at(data, at).filter(|v| v1 && *v > 0);
        // ttf-parser reads the glyph list at whatever offset is stated, 0
        // included, and the layer list only at a stated one.
        let list = match v1 {
            true => u32_at(data, 14).unwrap_or(data.len()),
            false => data.len(),
        };
        let count = u32_at(data, list).unwrap_or(0).min(data.len() / 6);
        let glyphs = (0..count)
            .filter_map(|i| {
                let at = list.checked_add(4 + 6 * i)?;
                Some((u16_at(data, at)?, list.checked_add(u32_at(data, at + 2)?)?))
            })
            .collect();
        let base = (0..v0)
            .map_while(|i| {
                let at = records.saturating_add(6 * i);
                Some((
                    u16_at(data, at)?,
                    u16_at(data, at.saturating_add(2))?,
                    u16_at(data, at.saturating_add(4))?,
                ))
            })
            .collect();
        let mut c = Colr {
            data,
            outlines,
            glyphs,
            base,
            layer_records,
            layers: stated(18).unwrap_or(data.len()),
            seen: HashMap::new(),
        };
        // Both lists are looked up by halving, here and by ttf-parser.
        if !(c.glyphs.windows(2).all(|w| w[0].0 < w[1].0)
            && c.base.windows(2).all(|w| w[0].0 < w[1].0))
        {
            return Err(PixlError::invalid(
                "bytes",
                "the COLR base glyphs are not in rising glyph order",
            ));
        }
        for i in 0..c.glyphs.len() {
            let (glyph, paint) = c.glyphs[i];
            c.paint(paint, 0, spent).map_err(|Over| refuse(glyph))?;
        }
        for &record in &c.base {
            c.layered(record, &mut 0, spent)
                .map_err(|Over| refuse(record.0))?;
        }
        Ok(())
    }

    /// The work of a version 0 glyph's layers, added to `total`.
    fn layered(
        &self,
        (_, first, n): (u16, u16, u16),
        total: &mut u64,
        spent: &mut Spent,
    ) -> Result<(), Over> {
        for layer in usize::from(first)..usize::from(first) + usize::from(n) {
            let at = self.layer_records.saturating_add(4 * layer);
            let Some(of) = u16_at(self.data, at) else {
                break;
            };
            spent.add(total, 1 + self.outline(of))?;
        }
        Ok(())
    }

    fn outline(&self, glyph: u16) -> u64 {
        self.outlines.get(usize::from(glyph)).copied().unwrap_or(0)
    }

    /// The work of the paint at `at` and all it draws.
    fn paint(&mut self, at: usize, depth: u8, spent: &mut Spent) -> Result<u64, Over> {
        match self.seen.get(&at) {
            Some(Seen::Visiting) => return Err(Over),
            Some(Seen::Done(n)) => return Ok(*n),
            None => {}
        }
        if depth >= PAINT_DEPTH {
            return Err(Over);
        }
        self.seen.insert(at, Seen::Visiting);
        let d = self.data;
        let child = |from: usize| u24_at(d, from).and_then(|o| at.checked_add(o));
        let mut next: Vec<usize> = Vec::new();
        let mut total = 0;
        spent.add(&mut total, 1)?;
        match d.get(at).copied() {
            // Layers of the layer list.
            Some(1) => {
                let n = d.get(at + 1).copied().unwrap_or(0);
                if let Some(first) = u32_at(d, at + 2) {
                    next.extend((0..usize::from(n)).filter_map(|i| {
                        let record = self.layers.checked_add(4 + 4 * first.checked_add(i)?)?;
                        self.layers.checked_add(u32_at(d, record)?)
                    }));
                }
            }
            // Gradients, by their colour line's stops.
            Some(4..=9) => {
                let stops = child(at + 1).and_then(|line| u16_at(d, line.checked_add(1)?));
                spent.add(&mut total, STOP_WORK * u64::from(stops.unwrap_or(0)))?;
            }
            Some(10) => {
                let outline = u16_at(d, at + 4).map_or(0, |g| self.outline(g));
                spent.add(&mut total, outline)?;
                next.extend(child(at + 1));
            }
            // Another glyph: its version 1 paint, else its version 0 layers.
            Some(11) => {
                if let Some(g) = u16_at(d, at + 1) {
                    if let Ok(i) = self.glyphs.binary_search_by_key(&g, |r| r.0) {
                        next.push(self.glyphs[i].1);
                    } else if let Ok(i) = self.base.binary_search_by_key(&g, |r| r.0) {
                        self.layered(self.base[i], &mut total, spent)?;
                    }
                }
            }
            Some(12..=31) => next.extend(child(at + 1)),
            Some(32) => next.extend([child(at + 1), child(at + 5)].into_iter().flatten()),
            _ => {}
        }
        for paint in next {
            // What a child costs is the parent's too, counted for the font
            // only once.
            total = total.saturating_add(self.paint(paint, depth + 1, spent)?);
            if total > MAX_GLYPH_WORK {
                return Err(Over);
            }
        }
        self.seen.insert(at, Seen::Done(total));
        Ok(total)
    }
}
