//! JBIG2 decoding (ITU-T T.88) as a PDF's `JBIG2Decode` holds it: segments
//! with no file header, the shared ones in a stream of their own. Generic,
//! refinement, symbol, text, pattern and halftone segments, coded
//! arithmetically, by MMR or with Huffman tables.

use std::collections::HashMap;
use std::rc::Rc;

use super::ccitt::{self, FaxParams, Scheme};
use super::huffman::{Bits, Codes, Table, symbol_codes};
use super::mq::{Context, Mq};

/// The most pixels one bitmap may have, and all of a stream's together.
const MAX_PIXELS: usize = 1 << 28;
/// The most symbols, patterns or instances one segment may state.
const MAX_COUNT: usize = 1 << 20;
/// The most symbols and patterns all of a stream's segments may keep for later
/// ones: a dictionary hands on those it imports, so the lists can double.
const MAX_HELD: usize = 1 << 22;

/// One byte a pixel, 1 where black.
#[derive(Debug, Clone, PartialEq)]
struct Bitmap {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

impl Bitmap {
    fn new(w: usize, h: usize, fill: u8, budget: &mut usize) -> Result<Bitmap, String> {
        // A bitmap with no area still has rows or columns that decoders walk.
        let n = w.max(1).checked_mul(h.max(1)).filter(|n| *n <= *budget);
        *budget -= n.ok_or(TOO_LARGE)?;
        Ok(Bitmap {
            w,
            h,
            px: vec![fill; w * h],
        })
    }

    fn get(&self, x: i64, y: i64) -> u8 {
        if x < 0 || y < 0 || x >= self.w as i64 || y >= self.h as i64 {
            0
        } else {
            self.px[y as usize * self.w + x as usize]
        }
    }

    fn cut(
        &self,
        x: i64,
        y: i64,
        w: usize,
        h: usize,
        budget: &mut usize,
    ) -> Result<Bitmap, String> {
        let mut out = Bitmap::new(w, h, 0, budget)?;
        for (k, p) in out.px.iter_mut().enumerate() {
            *p = self.get(x + (k % w) as i64, y + (k / w) as i64);
        }
        Ok(out)
    }

    /// Lay `b` at `(x, y)` by operator `op` (T.88 §7.4.1.5).
    fn lay(&mut self, b: &Bitmap, x: i64, y: i64, op: u8) {
        if b.w == 0 {
            return;
        }
        for j in 0..b.h as i64 {
            for i in 0..b.w as i64 {
                let (u, v) = (x.saturating_add(i), y.saturating_add(j));
                if u < 0 || v < 0 || u >= self.w as i64 || v >= self.h as i64 {
                    continue;
                }
                let d = &mut self.px[v as usize * self.w + u as usize];
                let s = b.px[j as usize * b.w + i as usize];
                *d = match op {
                    0 => *d | s,
                    1 => *d & s,
                    2 => *d ^ s,
                    3 => 1 ^ *d ^ s,
                    _ => s,
                };
            }
        }
    }
}

struct Bytes<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.data.len());
        let end = end.ok_or("a JBIG2 segment ends early")?;
        let out = &self.data[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn uint(&mut self, n: usize) -> Result<u32, String> {
        Ok(self.take(n)?.iter().fold(0, |v, b| v << 8 | u32::from(*b)))
    }
    /// `n` adaptive pixels, each a signed x and y.
    fn pixels(&mut self, n: usize) -> Result<Vec<(i64, i64)>, String> {
        let b = self.take(2 * n)?;
        let of = |v: u8| i64::from(v as i8);
        Ok(b.as_chunks::<2>()
            .0
            .iter()
            .map(|p| (of(p[0]), of(p[1])))
            .collect())
    }
    fn rest(&mut self) -> &'a [u8] {
        let out = &self.data[self.at..];
        self.at = self.data.len();
        out
    }
}

fn count(n: u32) -> Result<usize, String> {
    Some(n as usize)
        .filter(|n| *n <= MAX_COUNT)
        .ok_or_else(|| format!("a JBIG2 segment of {n} items"))
}

/// The bits that number `n` things.
fn code_length(n: usize) -> u32 {
    n.next_power_of_two().trailing_zeros()
}

// ── Generic regions (§6.2) ──────────────────────────────────────────────────

/// By template: the fixed pixels in the order of their context bits (from bit
/// 0; `None` is the next adaptive one), and the context of a repeated line.
type Template = (&'static [Option<(i64, i64)>], usize);

const TEMPLATES: [Template; 4] = [
    (
        &[
            Some((-1, 0)),
            Some((-2, 0)),
            Some((-3, 0)),
            Some((-4, 0)),
            None,
            Some((2, -1)),
            Some((1, -1)),
            Some((0, -1)),
            Some((-1, -1)),
            Some((-2, -1)),
            None,
            None,
            Some((1, -2)),
            Some((0, -2)),
            Some((-1, -2)),
            None,
        ],
        0x9B25,
    ),
    (
        &[
            Some((-1, 0)),
            Some((-2, 0)),
            Some((-3, 0)),
            None,
            Some((2, -1)),
            Some((1, -1)),
            Some((0, -1)),
            Some((-1, -1)),
            Some((-2, -1)),
            Some((2, -2)),
            Some((1, -2)),
            Some((0, -2)),
            Some((-1, -2)),
        ],
        0x0795,
    ),
    (
        &[
            Some((-1, 0)),
            Some((-2, 0)),
            None,
            Some((1, -1)),
            Some((0, -1)),
            Some((-1, -1)),
            Some((-2, -1)),
            Some((1, -2)),
            Some((0, -2)),
            Some((-1, -2)),
        ],
        0x00E5,
    ),
    (
        &[
            Some((-1, 0)),
            Some((-2, 0)),
            Some((-3, 0)),
            Some((-4, 0)),
            None,
            Some((1, -1)),
            Some((0, -1)),
            Some((-1, -1)),
            Some((-2, -1)),
            Some((-3, -1)),
        ],
        0x0195,
    ),
];

/// How a generic region is coded arithmetically.
#[derive(Clone)]
struct Generic {
    template: usize,
    adaptive: Vec<(i64, i64)>,
    /// A line equal to the one above may say so in one symbol.
    typical: bool,
}

impl Generic {
    fn adaptive_count(template: usize) -> usize {
        if template == 0 { 4 } else { 1 }
    }

    fn contexts() -> Vec<Context> {
        vec![Context::START; 1 << 16]
    }

    fn decode(
        &self,
        mq: &mut Mq,
        cx: &mut [Context],
        (w, h): (usize, usize),
        skip: Option<&Bitmap>,
        budget: &mut usize,
    ) -> Result<Bitmap, String> {
        let (fixed, repeat) = TEMPLATES[self.template];
        let mut own = self.adaptive.iter();
        let near: Vec<(i64, i64)> = fixed
            .iter()
            .filter_map(|p| p.or_else(|| own.next().copied()))
            .collect();
        let mut out = Bitmap::new(w, h, 0, budget)?;
        let mut same = false;
        for y in 0..h {
            if self.typical {
                same ^= mq.bit(&mut cx[repeat]) == 1;
                if same {
                    if y > 0 {
                        out.px.copy_within((y - 1) * w..y * w, y * w);
                    }
                    continue;
                }
            }
            for x in 0..w {
                if skip.is_some_and(|s| s.px[y * w + x] == 1) {
                    continue;
                }
                let at = near.iter().enumerate().fold(0, |c, (k, (dx, dy))| {
                    c | usize::from(out.get(x as i64 + dx, y as i64 + dy)) << k
                });
                out.px[y * w + x] = mq.bit(&mut cx[at]);
            }
        }
        Ok(out)
    }
}

/// An MMR-coded bitmap and the bytes it took.
fn mmr(data: &[u8], (w, h): (usize, usize), budget: &mut usize) -> Result<(Bitmap, usize), String> {
    let mut out = Bitmap::new(w, h, 0, budget)?;
    let (px, read) = ccitt::decode(
        data,
        &FaxParams {
            scheme: Scheme::Group4,
            columns: w,
            rows: h,
            byte_align: false,
        },
    );
    out.px = px;
    Ok((out, read))
}

// ── Refinement (§6.3) ───────────────────────────────────────────────────────

/// How a bitmap is coded as the correction of another.
#[derive(Clone)]
struct Refine {
    /// Template 0's adaptive pixels: one of the new bitmap, one of the old.
    /// Empty for template 1.
    adaptive: Vec<(i64, i64)>,
    typical: bool,
}

impl Refine {
    fn contexts() -> Vec<Context> {
        vec![Context::START; 1 << 13]
    }

    /// `from` lies at `(dx, dy)` in the new bitmap.
    fn decode(
        &self,
        mq: &mut Mq,
        cx: &mut [Context],
        (w, h): (usize, usize),
        from: &Bitmap,
        (dx, dy): (i64, i64),
        budget: &mut usize,
    ) -> Result<Bitmap, String> {
        #[allow(clippy::type_complexity)]
        let (new, old, repeat): (Vec<(i64, i64)>, Vec<(i64, i64)>, usize) =
            match self.adaptive.as_slice() {
                [a, b] => (
                    vec![(-1, 0), (1, -1), (0, -1), *a],
                    vec![
                        (1, 1),
                        (0, 1),
                        (-1, 1),
                        (1, 0),
                        (0, 0),
                        (-1, 0),
                        (1, -1),
                        (0, -1),
                        *b,
                    ],
                    0x100,
                ),
                _ => (
                    vec![(-1, 0), (1, -1), (0, -1), (-1, -1)],
                    vec![(1, 1), (0, 1), (1, 0), (0, 0), (-1, 0), (0, -1)],
                    0x80,
                ),
            };
        let mut out = Bitmap::new(w, h, 0, budget)?;
        let mut same = false;
        for y in 0..h as i64 {
            if self.typical {
                same ^= mq.bit(&mut cx[repeat]) == 1;
            }
            for x in 0..w as i64 {
                let (u, v) = (x - dx, y - dy);
                let here = from.get(u, v);
                let even =
                    same && (-1..=1).all(|j| (-1..=1).all(|i| from.get(u + i, v + j) == here));
                let d = if even {
                    here
                } else {
                    let a = new.iter().map(|(i, j)| out.get(x + i, y + j));
                    let b = old.iter().map(|(i, j)| from.get(u + i, v + j));
                    let at = a
                        .chain(b)
                        .enumerate()
                        .fold(0, |c, (k, p)| c | usize::from(p) << k);
                    mq.bit(&mut cx[at])
                };
                out.px[y as usize * w + x as usize] = d;
            }
        }
        Ok(out)
    }
}

// ── Integers (Annex A) ──────────────────────────────────────────────────────

struct Integer(Vec<Context>);

impl Integer {
    fn new() -> Integer {
        Integer(vec![Context::START; 512])
    }

    /// The next integer; `None` is the out-of-band mark.
    fn next(&mut self, mq: &mut Mq) -> Option<i64> {
        let mut before = 1usize;
        let mut bit = |mq: &mut Mq| {
            let d = mq.bit(&mut self.0[before]);
            before = if before < 256 {
                before << 1 | usize::from(d)
            } else {
                (before << 1 | usize::from(d)) & 511 | 256
            };
            i64::from(d)
        };
        let negative = bit(mq) == 1;
        const RANGES: [(u32, i64); 6] = [(2, 0), (4, 4), (6, 20), (8, 84), (12, 340), (32, 4436)];
        let mut k = 0;
        while k < 5 && bit(mq) == 1 {
            k += 1;
        }
        let (bits, from) = RANGES[k];
        let v = (0..bits).fold(0i64, |v, _| v << 1 | bit(mq)) + from;
        match (negative, v) {
            (false, v) => Some(v),
            (true, 0) => None,
            (true, v) => Some(-v),
        }
    }
}

/// A symbol's number.
struct Ids {
    bits: u32,
    cx: Vec<Context>,
}

impl Ids {
    fn new(symbols: usize) -> Ids {
        let bits = code_length(symbols);
        Ids {
            bits,
            cx: vec![Context::START; 1 << (bits + 1)],
        }
    }

    fn next(&mut self, mq: &mut Mq) -> usize {
        let v = (0..self.bits).fold(1usize, |v, _| v << 1 | usize::from(mq.bit(&mut self.cx[v])));
        v - (1 << self.bits)
    }
}

// ── Text regions (§6.4) ─────────────────────────────────────────────────────

/// How symbols are laid out.
struct Text {
    strips_log: u32,
    corner: u8,
    transposed: bool,
    op: u8,
    fill: u8,
    gap: i64,
    refine: Option<Refine>,
    instances: usize,
}

/// The integers of a text region that may be out of band or have a table of
/// their own, in the order a segment names their tables in.
#[derive(Clone, Copy)]
enum Number {
    /// The first symbol of a strip, from the one before.
    First,
    /// From one symbol to the next in a strip.
    Step,
    /// From one strip to the next.
    Strip,
    /// A refined symbol's change of width, of height, and its place.
    Width,
    Height,
    X,
    Y,
}

/// How a text region's numbers and refined symbols are coded.
trait TextCode {
    /// The next integer; `None` is the out-of-band mark.
    fn number(&mut self, what: Number) -> Result<Option<i64>, String>;
    /// A symbol's place within its strip of `1 << log` lines.
    fn within(&mut self, log: u32) -> Result<i64, String>;
    /// The next symbol's number.
    fn id(&mut self) -> Result<usize, String>;
    /// Whether the next symbol is refined.
    fn refined(&mut self) -> Result<bool, String>;
    /// `from` at `at`, refined to `size`.
    fn refine(
        &mut self,
        how: &Refine,
        cx: &mut [Context],
        size: (usize, usize),
        from: &Bitmap,
        at: (i64, i64),
        budget: &mut usize,
    ) -> Result<Bitmap, String>;

    /// An integer that may not be out of band.
    fn stated(&mut self, what: Number) -> Result<i64, String> {
        Ok(self.number(what)?.ok_or(NO_NUMBER)?)
    }
}

/// Text coded arithmetically; a symbol dictionary keeps one set of contexts
/// over all its aggregates.
struct Arithmetic<'a> {
    mq: Mq<'a>,
    /// By `Number`.
    numbers: [Integer; 7],
    within: Integer,
    refined: Integer,
    id: Ids,
}

impl<'a> Arithmetic<'a> {
    fn new(data: &'a [u8], symbols: usize) -> Arithmetic<'a> {
        Arithmetic {
            mq: Mq::new(data),
            numbers: std::array::from_fn(|_| Integer::new()),
            within: Integer::new(),
            refined: Integer::new(),
            id: Ids::new(symbols),
        }
    }
}

impl TextCode for Arithmetic<'_> {
    fn number(&mut self, what: Number) -> Result<Option<i64>, String> {
        Ok(self.numbers[what as usize].next(&mut self.mq))
    }
    fn within(&mut self, log: u32) -> Result<i64, String> {
        match log {
            0 => Ok(0),
            _ => Ok(self.within.next(&mut self.mq).ok_or(NO_NUMBER)?),
        }
    }
    fn id(&mut self) -> Result<usize, String> {
        Ok(self.id.next(&mut self.mq))
    }
    fn refined(&mut self) -> Result<bool, String> {
        Ok(self.refined.next(&mut self.mq).ok_or(NO_NUMBER)? != 0)
    }
    fn refine(
        &mut self,
        how: &Refine,
        cx: &mut [Context],
        size: (usize, usize),
        from: &Bitmap,
        at: (i64, i64),
        budget: &mut usize,
    ) -> Result<Bitmap, String> {
        how.decode(&mut self.mq, cx, size, from, at, budget)
    }
}

/// Text coded with Huffman tables. A refined symbol is a run of whole bytes,
/// coded arithmetically.
struct Huffman<'a> {
    bits: Bits<'a>,
    /// By `Number`.
    numbers: [Rc<Table>; 7],
    /// How many bytes a refined symbol takes.
    size: Rc<Table>,
    ids: SymbolIds,
}

#[allow(clippy::large_enum_variant)]
enum SymbolIds {
    Coded(Codes),
    /// A number of this many bits.
    Plain(u32),
}

impl TextCode for Huffman<'_> {
    fn number(&mut self, what: Number) -> Result<Option<i64>, String> {
        self.numbers[what as usize].next(&mut self.bits)
    }
    fn within(&mut self, log: u32) -> Result<i64, String> {
        self.bits.uint(log).map(i64::from)
    }
    fn id(&mut self) -> Result<usize, String> {
        match &self.ids {
            SymbolIds::Coded(codes) => codes.next(&mut self.bits),
            SymbolIds::Plain(n) => self.bits.uint(*n).map(|v| v as usize),
        }
    }
    fn refined(&mut self) -> Result<bool, String> {
        Ok(self.bits.bit()? == 1)
    }
    fn refine(
        &mut self,
        how: &Refine,
        cx: &mut [Context],
        size: (usize, usize),
        from: &Bitmap,
        at: (i64, i64),
        budget: &mut usize,
    ) -> Result<Bitmap, String> {
        let n = positive(self.size.next(&mut self.bits)?)?;
        let coded = self.bits.bytes(n)?;
        how.decode(&mut Mq::new(coded), cx, size, from, at, budget)
    }
}

/// A stated count or size.
fn positive(n: Option<i64>) -> Result<usize, String> {
    let n = n.and_then(|n| usize::try_from(n).ok());
    Ok(n.ok_or(NO_NUMBER)?)
}

const TOO_LARGE: &str = "JBIG2 bitmaps past the size this reader allows";
const NO_NUMBER: &str = "a JBIG2 segment whose numbers do not add up";

impl Text {
    fn decode(
        &self,
        code: &mut impl TextCode,
        refining: &mut [Context],
        (w, h): (usize, usize),
        symbols: &[Rc<Bitmap>],
        budget: &mut usize,
    ) -> Result<Bitmap, String> {
        let mut out = Bitmap::new(w, h, self.fill, budget)?;
        let strips = 1i64 << self.strips_log;
        let mut strip = -code.stated(Number::Strip)? * strips;
        let (mut first, mut done, mut laid) = (0i64, 0usize, 0usize);
        while done < self.instances {
            strip += code.stated(Number::Strip)? * strips;
            first += code.stated(Number::First)?;
            let mut s = first;
            loop {
                let t = strip + code.within(self.strips_log)?;
                let mut symbol = symbols.get(code.id()?).ok_or(NO_NUMBER)?.clone();
                if let Some(refine) = &self.refine
                    && code.refined()?
                {
                    let (rw, rh) = (code.stated(Number::Width)?, code.stated(Number::Height)?);
                    let (rx, ry) = (code.stated(Number::X)?, code.stated(Number::Y)?);
                    let size = |of: usize, by: i64| {
                        usize::try_from(of as i64 + by).map_err(|_| NO_NUMBER.to_string())
                    };
                    symbol = Rc::new(code.refine(
                        refine,
                        refining,
                        (size(symbol.w, rw)?, size(symbol.h, rh)?),
                        &symbol,
                        ((rw >> 1) + rx, (rh >> 1) + ry),
                        budget,
                    )?);
                }
                laid += symbol.px.len();
                if laid > MAX_PIXELS {
                    return Err(NO_NUMBER.into());
                }
                // Corners: 0 bottom left, 1 top left, 2 bottom right, 3 top right.
                let (bw, bh) = (symbol.w as i64 - 1, symbol.h as i64 - 1);
                let (right, bottom) = (self.corner >= 2, self.corner.is_multiple_of(2));
                let along = if self.transposed { bh } else { bw };
                let ahead = if self.transposed { bottom } else { right };
                if ahead {
                    s += along;
                }
                let (x, y) = if self.transposed { (t, s) } else { (s, t) };
                out.lay(
                    &symbol,
                    x - if right { bw } else { 0 },
                    y - if bottom { bh } else { 0 },
                    self.op,
                );
                if !ahead {
                    s += along;
                }
                done += 1;
                match code.number(Number::Step)? {
                    Some(d) if done < self.instances => s += d + self.gap,
                    _ => break,
                }
            }
        }
        Ok(out)
    }
}

impl Refine {
    /// A symbol made of `n` earlier ones (§6.5.8.2): one refined, or several
    /// laid out as text.
    fn aggregate(
        &self,
        code: &mut impl TextCode,
        refining: &mut [Context],
        size: (usize, usize),
        symbols: &[Rc<Bitmap>],
        n: usize,
        budget: &mut usize,
    ) -> Result<Bitmap, String> {
        if n == 1 {
            let from = symbols.get(code.id()?).ok_or(NO_NUMBER)?;
            let at = (code.stated(Number::X)?, code.stated(Number::Y)?);
            return code.refine(self, refining, size, from, at, budget);
        }
        let text = Text {
            strips_log: 0,
            corner: 1,
            transposed: false,
            op: 0,
            fill: 0,
            gap: 0,
            refine: Some(self.clone()),
            instances: Some(n).filter(|n| *n <= MAX_COUNT).ok_or(NO_NUMBER)?,
        };
        text.decode(code, refining, size, symbols, budget)
    }
}

// ── Segments (§7) ───────────────────────────────────────────────────────────

/// The symbols a dictionary hands on: runs of ones left out and handed on, in
/// turn, each as long as `next` says.
fn exported(
    symbols: &[Rc<Bitmap>],
    shown: usize,
    mut next: impl FnMut() -> Result<Option<i64>, String>,
) -> Result<Vec<Rc<Bitmap>>, String> {
    // `shown` is only stated: the list is kept, so it is no larger than it can be.
    let mut out = Vec::with_capacity(shown.min(symbols.len()));
    let (mut at, mut on) = (0usize, false);
    let mut still = 0;
    while at < symbols.len() {
        let end = at.checked_add(positive(next()?)?);
        let end = end.filter(|e| *e <= symbols.len()).ok_or(NO_NUMBER)?;
        // Two empty runs in a row go nowhere.
        still = if end == at { still + 1 } else { 0 };
        if still > 2 {
            return Err(NO_NUMBER.into());
        }
        if on {
            out.extend_from_slice(&symbols[at..end]);
        }
        on = !on;
        at = end;
    }
    Ok(out)
}

/// What a segment leaves for later ones.
enum Kept {
    Symbols {
        symbols: Vec<Rc<Bitmap>>,
        /// The contexts it ended with, when it says to keep them.
        contexts: Option<(Vec<Context>, Vec<Context>)>,
    },
    Patterns(Vec<Bitmap>),
    Region(Bitmap),
    /// A Huffman table of the file's own.
    Table(Rc<Table>),
}

/// A region's place and how it meets the page.
struct Region {
    size: (usize, usize),
    x: i64,
    y: i64,
    op: u8,
}

impl Region {
    fn read(b: &mut Bytes) -> Result<Region, String> {
        let (w, h) = (b.uint(4)? as usize, b.uint(4)? as usize);
        let (x, y) = (i64::from(b.uint(4)? as i32), i64::from(b.uint(4)? as i32));
        Ok(Region {
            size: (w, h),
            x,
            y,
            op: b.uint(1)? as u8 & 7,
        })
    }
}

struct Decoder {
    kept: HashMap<u32, Kept>,
    page: Bitmap,
    budget: usize,
    /// The symbols and patterns kept so far.
    held: usize,
}

/// Picks a segment's Huffman tables: each choice is the number of a printed
/// table or the next of the file's own.
struct Choice {
    flags: u32,
    own: std::vec::IntoIter<Rc<Table>>,
}

impl Choice {
    /// The table the next bits of the flags choose: one of `printed`, or by
    /// all ones the file's. One bit for a single printed table, else two.
    fn next(&mut self, printed: &[usize]) -> Result<Rc<Table>, String> {
        let bits = if printed.len() == 1 { 1 } else { 2 };
        let choice = self.flags & ((1 << bits) - 1);
        self.flags >>= bits;
        if choice == (1 << bits) - 1 {
            return Ok(self
                .own
                .next()
                .ok_or("a JBIG2 segment that names no Huffman table")?);
        }
        let n = printed.get(choice as usize);
        let n = n.ok_or("a JBIG2 segment with a reserved Huffman table")?;
        Ok(Rc::new(Table::standard(*n)))
    }
}

/// The page in `data`, one byte a pixel, 1 where black, `w × h` as the image
/// states. `globals` holds the segments it shares with others. The error says
/// what is not read.
pub fn decode(globals: &[u8], data: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    let mut budget = MAX_PIXELS;
    let page = Bitmap::new(w, h, 0, &mut budget)?;
    let mut d = Decoder {
        kept: HashMap::new(),
        page,
        budget,
        held: 0,
    };
    d.segments(globals)?;
    d.segments(data)?;
    Ok(d.page.px)
}

impl Decoder {
    fn segments(&mut self, data: &[u8]) -> Result<(), String> {
        let mut b = Bytes { data, at: 0 };
        while b.at < data.len() {
            let number = b.uint(4)?;
            let flags = b.uint(1)?;
            let mut referred = b.uint(1)? >> 5;
            if referred == 7 {
                b.at -= 1;
                referred = b.uint(4)? & 0x1FFF_FFFF;
                b.take((referred as usize + 8) / 8)?;
            }
            let size = match number {
                0..=256 => 1,
                257..=65_536 => 2,
                _ => 4,
            };
            let to = (0..count(referred)?)
                .map(|_| b.uint(size))
                .collect::<Result<Vec<_>, _>>()?;
            b.take(if flags & 0x40 != 0 { 4 } else { 1 })?;
            let body = match b.uint(4)? {
                // Unknown: only a generic region may, and then it is the last.
                u32::MAX => b.rest(),
                n => b.take(n as usize)?,
            };
            let mut b = Bytes { data: body, at: 0 };
            match flags & 63 {
                0 => {
                    let made = self.symbols(&mut b, &to)?;
                    self.hold(number, made)?;
                }
                kind @ (4 | 6 | 7) => {
                    let r = Region::read(&mut b)?;
                    let made = self.text(&mut b, &r, &to)?;
                    self.put(number, r, made, kind == 4);
                }
                16 => {
                    let made = self.patterns(&mut b)?;
                    self.hold(number, made)?;
                }
                kind @ (20 | 22 | 23) => {
                    let r = Region::read(&mut b)?;
                    let made = self.halftone(&mut b, &r, &to)?;
                    self.put(number, r, made, kind == 20);
                }
                kind @ (36 | 38 | 39) => {
                    let r = Region::read(&mut b)?;
                    let made = self.generic(&mut b, &r)?;
                    self.put(number, r, made, kind == 36);
                }
                kind @ (40 | 42 | 43) => {
                    let r = Region::read(&mut b)?;
                    let made = self.refined(&mut b, &r, &to)?;
                    self.put(number, r, made, kind == 40);
                }
                48 => {
                    b.take(16)?;
                    let fill = b.uint(1)? >> 2 & 1;
                    self.page.px.fill(fill as u8);
                }
                53 => {
                    let table = Kept::Table(Rc::new(Table::read(body)?));
                    self.kept.insert(number, table);
                }
                // Ends of pages, stripes and files, profiles, comments.
                _ => {}
            }
        }
        Ok(())
    }

    fn put(&mut self, number: u32, r: Region, made: Bitmap, later: bool) {
        if later {
            self.kept.insert(number, Kept::Region(made));
        } else {
            self.page.lay(&made, r.x, r.y, r.op);
        }
    }

    /// Keep a segment's symbols or patterns, counting them and the contexts.
    fn hold(&mut self, number: u32, made: Kept) -> Result<(), String> {
        let (items, bytes) = match &made {
            Kept::Symbols { symbols, contexts } => (
                symbols.len(),
                contexts.as_ref().map_or(0, |(a, b)| {
                    (a.len() + b.len()) * std::mem::size_of::<Context>()
                }),
            ),
            Kept::Patterns(p) => (p.len(), 0),
            Kept::Region(_) | Kept::Table(_) => (0, 0),
        };
        self.held += items;
        if self.held > MAX_HELD {
            return Err(format!("JBIG2 segments keeping over {MAX_HELD} symbols"));
        }
        self.budget = self.budget.checked_sub(bytes).ok_or(TOO_LARGE)?;
        self.kept.insert(number, made);
        Ok(())
    }

    /// The symbols of every dictionary in `to`, in order.
    fn symbols_of(&self, to: &[u32]) -> Result<Vec<Rc<Bitmap>>, String> {
        let mut out = Vec::new();
        for n in to {
            match self.kept.get(n) {
                Some(Kept::Symbols { symbols, .. }) => {
                    if out.len() + symbols.len() > MAX_COUNT {
                        return Err(format!(
                            "a JBIG2 segment importing over {MAX_COUNT} symbols"
                        ));
                    }
                    out.extend_from_slice(symbols);
                }
                Some(Kept::Patterns(_) | Kept::Region(_) | Kept::Table(_)) | None => {}
            }
        }
        Ok(out)
    }

    /// The Huffman tables in `to`, in order, chosen from by `flags`.
    fn choice(&self, flags: u32, to: &[u32]) -> Choice {
        let own = to.iter().filter_map(|n| match self.kept.get(n) {
            Some(Kept::Table(t)) => Some(t.clone()),
            Some(Kept::Symbols { .. } | Kept::Patterns(_) | Kept::Region(_)) | None => None,
        });
        Choice {
            flags,
            own: own.collect::<Vec<_>>().into_iter(),
        }
    }

    fn generic(&mut self, b: &mut Bytes, r: &Region) -> Result<Bitmap, String> {
        let flags = b.uint(1)? as usize;
        if flags & 1 != 0 {
            return Ok(mmr(b.rest(), r.size, &mut self.budget)?.0);
        }
        let template = flags >> 1 & 3;
        let g = Generic {
            template,
            adaptive: b.pixels(Generic::adaptive_count(template))?,
            typical: flags & 8 != 0,
        };
        g.decode(
            &mut Mq::new(b.rest()),
            &mut Generic::contexts(),
            r.size,
            None,
            &mut self.budget,
        )
    }

    fn refined(&mut self, b: &mut Bytes, r: &Region, to: &[u32]) -> Result<Bitmap, String> {
        let flags = b.uint(1)?;
        let refine = Refine {
            adaptive: if flags & 1 == 0 {
                b.pixels(2)?
            } else {
                Vec::new()
            },
            typical: flags & 2 != 0,
        };
        let referred = to.iter().find_map(|n| match self.kept.get(n) {
            Some(Kept::Region(b)) => Some(b),
            Some(Kept::Patterns(_) | Kept::Symbols { .. } | Kept::Table(_)) | None => None,
        });
        let under;
        let from = match referred {
            Some(b) => b,
            None => {
                let (w, h) = r.size;
                under = self.page.cut(r.x, r.y, w, h, &mut self.budget)?;
                &under
            }
        };
        refine.decode(
            &mut Mq::new(b.rest()),
            &mut Refine::contexts(),
            r.size,
            from,
            (0, 0),
            &mut self.budget,
        )
    }

    fn text(&mut self, b: &mut Bytes, r: &Region, to: &[u32]) -> Result<Bitmap, String> {
        let flags = b.uint(2)?;
        let tables = if flags & 1 != 0 {
            let mut c = self.choice(b.uint(2)?, to);
            let (first, step, strip) = (
                c.next(&[6, 7])?,
                c.next(&[8, 9, 10])?,
                c.next(&[11, 12, 13])?,
            );
            let (width, height) = (c.next(&[14, 15])?, c.next(&[14, 15])?);
            let (x, y) = (c.next(&[14, 15])?, c.next(&[14, 15])?);
            Some(([first, step, strip, width, height, x, y], c.next(&[1])?))
        } else {
            None
        };
        let refine = if flags & 2 != 0 {
            Some(Refine {
                adaptive: if flags >> 15 & 1 == 0 {
                    b.pixels(2)?
                } else {
                    Vec::new()
                },
                typical: false,
            })
        } else {
            None
        };
        let text = Text {
            strips_log: flags >> 2 & 3,
            corner: (flags >> 4 & 3) as u8,
            transposed: flags & 0x40 != 0,
            op: (flags >> 7 & 3) as u8,
            fill: (flags >> 9 & 1) as u8,
            // Five bits, signed.
            gap: i64::from(((flags >> 10 & 31) as i8) << 3 >> 3),
            refine,
            instances: count(b.uint(4)?)?,
        };
        let symbols = self.symbols_of(to)?;
        let (data, mut refining) = (b.rest(), Refine::contexts());
        match tables {
            None => text.decode(
                &mut Arithmetic::new(data, symbols.len()),
                &mut refining,
                r.size,
                &symbols,
                &mut self.budget,
            ),
            Some((numbers, size)) => {
                let mut bits = Bits::new(data);
                let ids = SymbolIds::Coded(symbol_codes(&mut bits, symbols.len())?);
                let mut code = Huffman {
                    bits,
                    numbers,
                    size,
                    ids,
                };
                text.decode(&mut code, &mut refining, r.size, &symbols, &mut self.budget)
            }
        }
    }

    fn symbols(&mut self, b: &mut Bytes, to: &[u32]) -> Result<Kept, String> {
        let flags = b.uint(2)?;
        let tables = if flags & 1 != 0 {
            let mut c = self.choice(flags >> 2, to);
            Some((
                c.next(&[4, 5])?,
                c.next(&[2, 3])?,
                c.next(&[1])?,
                c.next(&[1])?,
            ))
        } else {
            None
        };
        let template = (flags >> 10 & 3) as usize;
        let generic = Generic {
            template,
            adaptive: match tables {
                Some(_) => Vec::new(),
                None => b.pixels(Generic::adaptive_count(template))?,
            },
            typical: false,
        };
        let refine = if flags & 2 != 0 {
            Some(Refine {
                adaptive: if flags >> 12 & 1 == 0 {
                    b.pixels(2)?
                } else {
                    Vec::new()
                },
                typical: false,
            })
        } else {
            None
        };
        let (shown, new) = (count(b.uint(4)?)?, count(b.uint(4)?)?);
        let mut symbols = self.symbols_of(to)?;
        let all = symbols.len() + new;
        let last = to.iter().rev().find_map(|n| match self.kept.get(n) {
            Some(Kept::Symbols { contexts, .. }) => contexts.clone(),
            Some(Kept::Patterns(_) | Kept::Region(_) | Kept::Table(_)) | None => None,
        });
        let (mut plain, mut refining) = match last.filter(|_| flags >> 8 & 1 == 1) {
            Some(c) => c,
            None => (Generic::contexts(), Refine::contexts()),
        };
        let data = b.rest();
        let out = match tables {
            None => {
                let mut code = Arithmetic::new(data, all);
                let [mut dh, mut dw, mut inst, mut run] = std::array::from_fn(|_| Integer::new());
                let (mut height, mut classes) = (0i64, 0usize);
                while symbols.len() < all {
                    // Past its end the coder never stops: empty classes do.
                    classes += 1;
                    if classes > MAX_COUNT {
                        return Err(NO_NUMBER.into());
                    }
                    height += dh.next(&mut code.mq).ok_or(NO_NUMBER)?;
                    let mut width = 0i64;
                    while let Some(d) = dw.next(&mut code.mq) {
                        if symbols.len() == all {
                            return Err(NO_NUMBER.into());
                        }
                        width += d;
                        let size = (positive(Some(width))?, positive(Some(height))?);
                        let made = match &refine {
                            None => {
                                let budget = &mut self.budget;
                                generic.decode(&mut code.mq, &mut plain, size, None, budget)?
                            }
                            Some(refine) => {
                                let n = positive(inst.next(&mut code.mq))?;
                                let budget = &mut self.budget;
                                refine.aggregate(
                                    &mut code,
                                    &mut refining,
                                    size,
                                    &symbols,
                                    n,
                                    budget,
                                )?
                            }
                        };
                        symbols.push(Rc::new(made));
                    }
                }
                exported(&symbols, shown, || Ok(run.next(&mut code.mq)))?
            }
            Some((dh, dw, bytes, inst)) => {
                let standard = |n: usize| Rc::new(Table::standard(n));
                let mut code = Huffman {
                    bits: Bits::new(data),
                    // What an aggregate is coded with (§6.5.8.2).
                    numbers: [6, 8, 11, 15, 15, 15, 15].map(standard),
                    size: standard(1),
                    ids: SymbolIds::Plain(code_length(all).max(1)),
                };
                let mut height = 0i64;
                while symbols.len() < all {
                    height += dh.next(&mut code.bits)?.ok_or(NO_NUMBER)?;
                    let tall = positive(Some(height))?;
                    let (mut width, mut wide, mut widths) = (0i64, 0usize, Vec::new());
                    while let Some(d) = dw.next(&mut code.bits)? {
                        if symbols.len() + widths.len() == all {
                            return Err(NO_NUMBER.into());
                        }
                        width += d;
                        let w = positive(Some(width))?;
                        match &refine {
                            None => {
                                wide = wide.checked_add(w).ok_or(NO_NUMBER)?;
                                widths.push(w);
                            }
                            Some(refine) => {
                                let n = positive(inst.next(&mut code.bits)?)?;
                                let size = (w, tall);
                                let budget = &mut self.budget;
                                let made = refine.aggregate(
                                    &mut code,
                                    &mut refining,
                                    size,
                                    &symbols,
                                    n,
                                    budget,
                                )?;
                                symbols.push(Rc::new(made));
                            }
                        }
                    }
                    if refine.is_some() {
                        continue;
                    }
                    // One bitmap holds the class's symbols side by side.
                    let row = match positive(bytes.next(&mut code.bits)?)? {
                        0 => {
                            let line = wide.div_ceil(8);
                            let size = line.checked_mul(tall).ok_or(NO_NUMBER)?;
                            let packed = code.bits.bytes(size)?;
                            let mut row = Bitmap::new(wide, tall, 0, &mut self.budget)?;
                            for (k, p) in row.px.iter_mut().enumerate() {
                                let (x, y) = (k % wide, k / wide);
                                *p = packed[y * line + x / 8] >> (7 - x % 8) & 1;
                            }
                            row
                        }
                        n => mmr(code.bits.bytes(n)?, (wide, tall), &mut self.budget)?.0,
                    };
                    let mut x = 0;
                    for w in widths {
                        let budget = &mut self.budget;
                        symbols.push(Rc::new(row.cut(x as i64, 0, w, tall, budget)?));
                        x += w;
                    }
                }
                let run = Table::standard(1);
                exported(&symbols, shown, || run.next(&mut code.bits))?
            }
        };
        Ok(Kept::Symbols {
            symbols: out,
            contexts: (flags >> 9 & 1 == 1).then_some((plain, refining)),
        })
    }

    fn patterns(&mut self, b: &mut Bytes) -> Result<Kept, String> {
        let flags = b.uint(1)? as usize;
        let (w, h) = (b.uint(1)? as usize, b.uint(1)? as usize);
        let n = count(b.uint(4)?)? + 1;
        let template = flags >> 1 & 3;
        let size = (n * w, h);
        let all = if flags & 1 != 0 {
            mmr(b.rest(), size, &mut self.budget)?.0
        } else {
            let g = halftone_pixels(template, -(w as i64), 0);
            g.decode(
                &mut Mq::new(b.rest()),
                &mut Generic::contexts(),
                size,
                None,
                &mut self.budget,
            )?
        };
        let budget = &mut self.budget;
        let patterns = (0..n).map(|k| all.cut((k * w) as i64, 0, w, h, budget));
        Ok(Kept::Patterns(patterns.collect::<Result<_, _>>()?))
    }

    fn halftone(&mut self, b: &mut Bytes, r: &Region, to: &[u32]) -> Result<Bitmap, String> {
        let flags = b.uint(1)? as usize;
        let (gw, gh) = (b.uint(4)? as usize, b.uint(4)? as usize);
        let (gx, gy) = (i64::from(b.uint(4)? as i32), i64::from(b.uint(4)? as i32));
        let (rx, ry) = (i64::from(b.uint(2)?), i64::from(b.uint(2)?));
        let patterns = to.iter().find_map(|n| match self.kept.get(n) {
            Some(Kept::Patterns(p)) => Some(p),
            Some(Kept::Symbols { .. } | Kept::Region(_) | Kept::Table(_)) | None => None,
        });
        let patterns = patterns.ok_or("a JBIG2 halftone with no patterns")?;
        let (pw, ph) = (patterns[0].w as i64, patterns[0].h as i64);
        let place = |m: usize, n: usize| {
            let (m, n) = (m as i64, n as i64);
            ((gx + m * ry + n * rx) >> 8, (gy + m * rx - n * ry) >> 8)
        };
        let mut budget = self.budget;
        let mut skip = None;
        if flags & 8 != 0 {
            let mut s = Bitmap::new(gw, gh, 0, &mut budget)?;
            for (k, v) in s.px.iter_mut().enumerate() {
                let (x, y) = place(k / gw, k % gw);
                let out =
                    x + pw <= 0 || y + ph <= 0 || x >= r.size.0 as i64 || y >= r.size.1 as i64;
                *v = u8::from(out);
            }
            skip = Some(s);
        }
        let template = flags >> 1 & 3;
        let coded = b.rest();
        let g = halftone_pixels(template, if template <= 1 { 3 } else { 2 }, -1);
        let (mut mq, mut cx, mut from) = (Mq::new(coded), Generic::contexts(), 0);
        let mut grey = vec![0usize; Bitmap::new(gw, gh, 0, &mut budget)?.px.len()];
        let mut above = vec![0u8; grey.len()];
        for _ in 0..code_length(patterns.len()) {
            let plane = if flags & 1 != 0 {
                let (plane, read) = mmr(&coded[from..], (gw, gh), &mut budget)?;
                from += read;
                plane
            } else {
                g.decode(&mut mq, &mut cx, (gw, gh), skip.as_ref(), &mut budget)?
            };
            // Gray-coded: each plane is the change from the one above.
            for ((v, a), p) in grey.iter_mut().zip(&mut above).zip(&plane.px) {
                *a ^= p;
                *v = *v << 1 | usize::from(*a);
            }
        }
        if grey.len().saturating_mul((pw * ph) as usize) > MAX_PIXELS {
            return Err(NO_NUMBER.into());
        }
        let mut out = Bitmap::new(r.size.0, r.size.1, (flags >> 7 & 1) as u8, &mut budget)?;
        for (k, v) in grey.iter().enumerate() {
            let (x, y) = place(k / gw, k % gw);
            let p = &patterns[(*v).min(patterns.len() - 1)];
            out.lay(p, x, y, (flags >> 4 & 7) as u8);
        }
        self.budget = budget;
        Ok(out)
    }
}

/// The generic coding patterns and halftones use, its first adaptive pixel at
/// `(x, y)`.
fn halftone_pixels(template: usize, x: i64, y: i64) -> Generic {
    let all = [(x, y), (-3, -1), (2, -2), (-2, -2)];
    Generic {
        template,
        adaptive: all[..Generic::adaptive_count(template)].to_vec(),
        typical: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ITU-T T.88 Annex H.1: the file without its header. Pages 1 and 2 hold
    /// one picture, coded with Huffman tables and MMR, then arithmetically;
    /// page 3 is its text region again, by refinement and aggregation.
    #[test]
    fn the_standards_three_pages_agree() -> Result<(), String> {
        let file = include_bytes!("../../tests/vectors/pdf/t88-annex-h.jb2");
        let globals = &file[0x0D..0x30];
        let one = decode(globals, &file[0x30..0x190], 64, 56)?;
        let two = decode(globals, &file[0x190..0x2AA], 64, 56)?;
        assert_eq!(one, two);
        // The text region lies at (4, 1), 37 x 8.
        let text: Vec<u8> = one
            .chunks(64)
            .skip(1)
            .take(8)
            .flat_map(|r| r[4..41].to_vec())
            .collect();
        assert!(text.contains(&1));
        assert_eq!(decode(&[], &file[0x2AA..], 37, 8)?, text);
        Ok(())
    }

    /// A segment on page 1, referring to none.
    fn segment(kind: u8, body: &[u8]) -> Vec<u8> {
        let mut out = vec![0, 0, 0, 0, kind, 0, 1];
        out.extend((body.len() as u32).to_be_bytes());
        out.extend_from_slice(body);
        out
    }

    /// A region of `w` x `h` at the origin, then `rest`.
    fn region(w: u32, h: u32, rest: &[u8]) -> Vec<u8> {
        let mut out = [w, h, 0, 0].map(u32::to_be_bytes).concat();
        out.push(0);
        out.extend_from_slice(rest);
        out
    }

    #[test]
    fn a_region_past_the_budget_is_refused_before_it_is_made() {
        // Refinement of the page itself, template 1.
        let whole = segment(42, &region(u32::MAX, u32::MAX, &[1]));
        // Generic, typical prediction: one decision a row, and no pixels.
        let flat = segment(
            38,
            &region(0, u32::MAX, &[8, 3, 0xFF, 0xFD, 0xFF, 2, 0xFE, 0xFE, 0xFE]),
        );
        for data in [whole, flat] {
            assert_eq!(decode(&[], &data, 8, 8), Err(TOO_LARGE.to_string()));
        }
    }

    #[test]
    fn the_symbols_and_contexts_kept_are_bounded() -> Result<(), String> {
        let mut d = Decoder {
            kept: HashMap::new(),
            page: Bitmap::new(1, 1, 0, &mut 1)?,
            budget: MAX_PIXELS,
            held: 0,
        };
        let one = Rc::new(Bitmap::new(1, 1, 0, &mut 1)?);
        let full = || Kept::Symbols {
            symbols: vec![one.clone(); MAX_COUNT],
            contexts: None,
        };
        // A dictionary that states a million symbols and has none holds no room.
        let none = exported(&[], MAX_COUNT, || Ok(None))?;
        assert_eq!(none.capacity(), 0);
        d.hold(0, full())?;
        assert!(d.symbols_of(&[0]).is_ok());
        assert!(d.symbols_of(&[0, 0]).is_err());
        for n in 1..MAX_HELD / MAX_COUNT {
            d.hold(n as u32, full())?;
        }
        assert!(d.hold(9, full()).is_err());
        d.held = 0;
        let keeping = || Kept::Symbols {
            symbols: Vec::new(),
            contexts: Some((Generic::contexts(), Refine::contexts())),
        };
        let kept = (0..10_000)
            .take_while(|n| d.hold(*n, keeping()).is_ok())
            .count();
        let each =
            (Generic::contexts().len() + Refine::contexts().len()) * std::mem::size_of::<Context>();
        assert_eq!(kept, MAX_PIXELS / each);
        Ok(())
    }
}
