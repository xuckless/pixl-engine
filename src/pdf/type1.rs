//! Type 1 font programs (Adobe Type 1 Font Format, 1990): the encrypted part
//! undone, the charstrings by glyph name, and each one's outline. Hints are
//! passed over; the engine fills outlines without them.

use std::collections::HashMap;

use super::object::is_space;

/// The most glyphs and subroutines one program may hold.
const MAX_GLYPHS: usize = 1 << 16;
/// The deepest call and the most segments one glyph may make.
const MAX_CALLS: usize = 10;
const MAX_SEGMENTS: usize = 1 << 16;
/// The most operators and operands one glyph may run, its subroutines' each
/// time they are called.
const MAX_STEPS: usize = 1 << 16;

/// One step of an outline, in glyph space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Segment {
    Move([f64; 2]),
    Line([f64; 2]),
    Cubic([f64; 2], [f64; 2], [f64; 2]),
    Close,
}

/// A font program: its glyphs by name.
#[derive(Debug, Clone, Default)]
pub struct Type1 {
    glyphs: HashMap<String, Vec<u8>>,
    subrs: Vec<Vec<u8>>,
    /// The program's own encoding, by code; empty when it is the standard one.
    pub encoding: HashMap<u8, String>,
    /// Glyph space to text space.
    pub matrix: [f64; 6],
}

fn undo(data: &[u8], mut r: u16, skip: usize) -> Vec<u8> {
    let mut out: Vec<u8> = data
        .iter()
        .map(|c| {
            let p = c ^ (r >> 8) as u8;
            r = (u16::from(*c).wrapping_add(r))
                .wrapping_mul(52_845)
                .wrapping_add(22_719);
            p
        })
        .collect();
    out.drain(..skip.min(out.len()));
    out
}

/// The program without its PFB segment heads.
fn unpacked(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut rest = data;
    while let [0x80, 1 | 2, a, b, c, d, more @ ..] = rest {
        let n = u32::from_le_bytes([*a, *b, *c, *d]) as usize;
        let (part, after) = more.split_at(n.min(more.len()));
        out.extend_from_slice(part);
        rest = after;
    }
    if out.is_empty() { data.to_vec() } else { out }
}

struct Words<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Words<'a> {
    /// The next word; `/` starts one and brackets stand alone.
    fn next(&mut self) -> Option<&'a [u8]> {
        while self.data.get(self.at).is_some_and(|b| is_space(*b)) {
            self.at += 1;
        }
        let from = self.at;
        let first = *self.data.get(from)?;
        self.at += 1;
        if b"[]{}()".contains(&first) {
            return Some(&self.data[from..self.at]);
        }
        while self
            .data
            .get(self.at)
            .is_some_and(|b| !is_space(*b) && !b"/[]{}()".contains(b))
        {
            self.at += 1;
        }
        Some(&self.data[from..self.at])
    }

    fn number(&mut self) -> Option<f64> {
        std::str::from_utf8(self.next()?).ok()?.parse().ok()
    }

    /// `n` bytes after the one space that follows `RD`.
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let from = self.at.checked_add(1)?;
        let out = self.data.get(from..from.checked_add(n)?)?;
        self.at = from + n;
        Some(out)
    }
}

impl Type1 {
    /// Read a program; `None` when it has no glyphs.
    pub fn parse(data: &[u8]) -> Option<Type1> {
        let data = unpacked(data);
        let mark = b"eexec";
        let split = data.windows(mark.len()).position(|w| w == mark)? + mark.len();
        let (clear, mut coded) = data.split_at(split);
        while let [b, rest @ ..] = coded {
            if !is_space(*b) {
                break;
            }
            coded = rest;
        }
        let private = if coded.iter().take(4).all(u8::is_ascii_hexdigit) {
            undo(&super::filter::ascii_hex(coded), 55_665, 4)
        } else {
            undo(coded, 55_665, 4)
        };
        let mut font = Type1 {
            matrix: [0.001, 0.0, 0.0, 0.001, 0.0, 0.0],
            ..Type1::default()
        };
        font.head(clear);
        font.private(&private);
        (!font.glyphs.is_empty()).then_some(font)
    }

    fn head(&mut self, data: &[u8]) {
        let mut w = Words { data, at: 0 };
        while let Some(word) = w.next() {
            match word {
                b"/FontMatrix" => {
                    w.next();
                    let m: Vec<f64> = (0..6).map_while(|_| w.number()).collect();
                    if let Ok(m) = <[f64; 6]>::try_from(m)
                        && m.iter().all(|v| v.is_finite())
                        && m[0] * m[3] != m[1] * m[2]
                    {
                        self.matrix = m;
                    }
                }
                // dup 65 /A put
                b"dup" => {
                    let code = w.number();
                    let after = w.at;
                    let name = w.next();
                    if let (Some(code), Some([b'/', name @ ..])) = (code, name) {
                        if (0.0..=255.0).contains(&code) {
                            let name = String::from_utf8_lossy(name).into_owned();
                            self.encoding.insert(code as u8, name);
                        }
                    } else {
                        w.at = after;
                    }
                }
                _ => {}
            }
        }
    }

    fn private(&mut self, data: &[u8]) {
        let mut w = Words { data, at: 0 };
        let mut skip = 4usize;
        while let Some(word) = w.next() {
            match word {
                b"/lenIV" => skip = w.number().map_or(4, |n| n.max(0.0) as usize),
                // dup 5 23 RD …
                b"dup" => {
                    let after = w.at;
                    let (index, n) = (w.number(), w.number());
                    let reads = matches!(w.next(), Some(b"RD" | b"-|"));
                    match (index, n, reads) {
                        (Some(i), Some(n), true) if i >= 0.0 && i < MAX_GLYPHS as f64 => {
                            let Some(code) = w.bytes(n.max(0.0) as usize) else {
                                return;
                            };
                            let i = i as usize;
                            if self.subrs.len() <= i {
                                self.subrs.resize(i + 1, Vec::new());
                            }
                            self.subrs[i] = undo(code, 4_330, skip);
                        }
                        _ => w.at = after,
                    }
                }
                // /A 145 RD …
                [b'/', name @ ..] => {
                    let after = w.at;
                    let n = w.number();
                    match (n, w.next()) {
                        (Some(n), Some(b"RD" | b"-|")) if self.glyphs.len() < MAX_GLYPHS => {
                            let Some(code) = w.bytes(n.max(0.0) as usize) else {
                                return;
                            };
                            let name = String::from_utf8_lossy(name).into_owned();
                            self.glyphs.insert(name, undo(code, 4_330, skip));
                        }
                        _ => w.at = after,
                    }
                }
                _ => {}
            }
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.glyphs.contains_key(name)
    }

    /// Glyph `name`'s outline, as far as its program can be read; `standard`
    /// names the code an accented glyph's parts are given by.
    pub fn outline(
        &self,
        name: &str,
        standard: &dyn Fn(u8) -> Option<&'static str>,
    ) -> Vec<Segment> {
        let mut pen = Pen {
            font: self,
            standard,
            stack: Vec::new(),
            given: Vec::new(),
            flex: None,
            at: [0.0; 2],
            side: 0.0,
            open: false,
            steps: 0,
            out: Vec::new(),
        };
        if let Some(code) = self.glyphs.get(name) {
            pen.run(code, 0);
        }
        pen.close();
        pen.out
    }
}

/// A program and each of its glyphs' outlines.
#[cfg(fuzzing)]
pub fn fuzz(data: &[u8]) {
    if let Some(font) = Type1::parse(data) {
        for name in font.glyphs.keys().take(256) {
            let _ = font.outline(name, &|_| None);
        }
    }
}

/// A charstring being run.
struct Pen<'a> {
    font: &'a Type1,
    standard: &'a dyn Fn(u8) -> Option<&'static str>,
    stack: Vec<f64>,
    /// What `callothersubr` leaves for `pop`.
    given: Vec<f64>,
    /// The points of a flex being gathered.
    flex: Option<Vec<[f64; 2]>>,
    at: [f64; 2],
    side: f64,
    open: bool,
    steps: usize,
    out: Vec<Segment>,
}

/// Whether the glyph goes on.
type Goes = Option<()>;

impl Pen<'_> {
    fn close(&mut self) {
        if std::mem::take(&mut self.open) {
            self.out.push(Segment::Close);
        }
    }

    fn go(&mut self, dx: f64, dy: f64) -> [f64; 2] {
        self.at = [self.at[0] + dx, self.at[1] + dy];
        self.at
    }

    fn move_by(&mut self, dx: f64, dy: f64) {
        let p = self.go(dx, dy);
        match &mut self.flex {
            Some(points) => points.push(p),
            None => {
                self.close();
                self.out.push(Segment::Move(p));
                self.open = true;
            }
        }
    }

    fn line_by(&mut self, dx: f64, dy: f64) {
        let p = self.go(dx, dy);
        self.out.push(Segment::Line(p));
    }

    fn curve_by(&mut self, d: [f64; 6]) {
        let a = self.go(d[0], d[1]);
        let b = self.go(d[2], d[3]);
        let c = self.go(d[4], d[5]);
        self.out.push(Segment::Cubic(a, b, c));
    }

    /// The stack's numbers from the bottom, 0 where there is none.
    fn args<const N: usize>(&mut self) -> [f64; N] {
        let mut out = [0.0; N];
        for (o, v) in out.iter_mut().zip(self.stack.drain(..)) {
            *o = v;
        }
        out
    }

    fn run(&mut self, code: &[u8], depth: usize) -> Goes {
        if depth > MAX_CALLS {
            return None;
        }
        let mut bytes = code.iter().copied();
        while let Some(v) = bytes.next() {
            self.steps += 1;
            if self.steps > MAX_STEPS || self.out.len() > MAX_SEGMENTS || self.stack.len() > 64 {
                return None;
            }
            match v {
                32..=246 => self.stack.push(f64::from(v) - 139.0),
                247..=250 => {
                    let w = f64::from(bytes.next()?);
                    self.stack.push((f64::from(v) - 247.0) * 256.0 + w + 108.0);
                }
                251..=254 => {
                    let w = f64::from(bytes.next()?);
                    self.stack.push(-(f64::from(v) - 251.0) * 256.0 - w - 108.0);
                }
                255 => {
                    let mut n = 0i32;
                    for _ in 0..4 {
                        n = n << 8 | i32::from(bytes.next()?);
                    }
                    self.stack.push(f64::from(n));
                }
                // Stems, and the pen up after a closed contour.
                1 | 3 => self.stack.clear(),
                4 => {
                    let [y] = self.args();
                    self.move_by(0.0, y);
                }
                5 => {
                    let [x, y] = self.args();
                    self.line_by(x, y);
                }
                6 => {
                    let [x] = self.args();
                    self.line_by(x, 0.0);
                }
                7 => {
                    let [y] = self.args();
                    self.line_by(0.0, y);
                }
                8 => {
                    let d = self.args();
                    self.curve_by(d);
                }
                9 => {
                    self.stack.clear();
                    self.close();
                }
                10 => {
                    let n = self.stack.pop()?;
                    let font = self.font;
                    self.run(font.subrs.get(n.max(0.0) as usize)?, depth + 1)?;
                }
                11 => return Some(()),
                13 => {
                    let [side, _] = self.args();
                    self.side = side;
                    self.at = [side, 0.0];
                }
                14 => return None,
                21 => {
                    let [x, y] = self.args();
                    self.move_by(x, y);
                }
                22 => {
                    let [x] = self.args();
                    self.move_by(x, 0.0);
                }
                30 => {
                    let [a, b, c, d] = self.args();
                    self.curve_by([0.0, a, b, c, d, 0.0]);
                }
                31 => {
                    let [a, b, c, d] = self.args();
                    self.curve_by([a, 0.0, b, c, 0.0, d]);
                }
                12 => self.escape(bytes.next()?, depth)?,
                _ => return None,
            }
        }
        Some(())
    }

    fn escape(&mut self, op: u8, depth: usize) -> Goes {
        match op {
            // Hints for three stems and dots.
            0..=2 => self.stack.clear(),
            6 => {
                // An accented letter: a base and an accent, by standard codes.
                let [side, x, y, base, accent] = self.args();
                let (font, own) = (self.font, self.side);
                for (code, from) in [(base, [0.0, 0.0]), (accent, [own - side + x, y])] {
                    let name = (self.standard)(code as u8)?;
                    let part = font.glyphs.get(name)?;
                    let kept = std::mem::take(&mut self.out);
                    self.stack.clear();
                    self.run(part, depth + 1);
                    self.close();
                    let part = std::mem::replace(&mut self.out, kept);
                    let on = |p: [f64; 2]| [p[0] + from[0], p[1] + from[1]];
                    self.out.extend(part.into_iter().map(|s| match s {
                        Segment::Move(p) => Segment::Move(on(p)),
                        Segment::Line(p) => Segment::Line(on(p)),
                        Segment::Cubic(a, b, c) => Segment::Cubic(on(a), on(b), on(c)),
                        Segment::Close => Segment::Close,
                    }));
                }
                return None;
            }
            7 => {
                let [x, y, _, _] = self.args();
                self.side = x;
                self.at = [x, y];
            }
            12 => {
                let (b, a) = (self.stack.pop()?, self.stack.pop()?);
                self.stack.push(a / b);
            }
            16 => self.other()?,
            17 => self.stack.push(self.given.pop().unwrap_or(0.0)),
            33 => {
                let [x, y] = self.args();
                self.at = [x, y];
            }
            _ => return None,
        }
        Some(())
    }

    /// `callothersubr`: 0 to 2 make a flex, 3 changes hints.
    fn other(&mut self) -> Goes {
        let (which, n) = (self.stack.pop()?, self.stack.pop()?);
        let from = self.stack.len().checked_sub(n.max(0.0) as usize)?;
        let args = self.stack.split_off(from);
        match which as i64 {
            1 => self.flex = Some(Vec::new()),
            2 => {}
            0 => {
                // The first of seven points is where the curves would meet flat.
                if let Some([_, a, b, c, d, e, f]) = self.flex.take().as_deref() {
                    self.out.push(Segment::Cubic(*a, *b, *c));
                    self.out.push(Segment::Cubic(*d, *e, *f));
                }
                self.given = vec![self.at[1], self.at[0]];
            }
            3 => self.given = vec![3.0],
            _ => self.given = args.into_iter().rev().collect(),
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Type 1 cipher (Adobe Type 1 Font Format §7), four bytes ahead.
    fn hidden(plain: &[u8], mut r: u16) -> Vec<u8> {
        [0; 4]
            .iter()
            .chain(plain)
            .map(|p| {
                let c = p ^ (r >> 8) as u8;
                r = u16::from(c)
                    .wrapping_add(r)
                    .wrapping_mul(52_845)
                    .wrapping_add(22_719);
                c
            })
            .collect()
    }

    /// A charstring: each number, then its operator.
    fn charstring(ops: &[(&[i32], &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (numbers, op) in ops {
            for n in *numbers {
                out.push(255);
                out.extend(n.to_be_bytes());
            }
            out.extend_from_slice(op);
        }
        out
    }

    fn program(glyphs: &[(&str, Vec<u8>)]) -> Option<Type1> {
        let mut private = b"dup /Private\n".to_vec();
        for (name, code) in glyphs {
            let code = hidden(code, 4_330);
            private.extend(format!("/{name} {} RD ", code.len()).bytes());
            private.extend(code);
            private.extend_from_slice(b" ND\n");
        }
        let mut font = b"%!\ncurrentfile eexec\n".to_vec();
        font.extend(hidden(&private, 55_665));
        Type1::parse(&font)
    }

    /// A square, a flex (§8.3) and an accented letter (`seac`).
    #[test]
    fn outlines_by_hand() {
        use Segment::{Close, Cubic, Line, Move};
        let square = charstring(&[
            (&[10, 500], &[13]),
            (&[0, 0], &[21]),
            (&[100], &[6]),
            (&[100], &[7]),
            (&[-100], &[6]),
            (&[], &[9, 14]),
        ]);
        let mut flex: Vec<(&[i32], &[u8])> =
            vec![(&[0, 500], &[13]), (&[100, 0], &[21]), (&[0, 1], &[12, 16])];
        // The reference point, then the two curves' six.
        let steps: [&[i32]; 7] = [
            &[50, 0],
            &[-40, 10],
            &[20, 10],
            &[20, 0],
            &[20, 0],
            &[20, -10],
            &[10, -10],
        ];
        for step in steps {
            flex.push((step, &[21]));
            flex.push((&[0, 2], &[12, 16]));
        }
        flex.push((
            &[50, 200, 0, 3, 0],
            &[12, 16, 12, 17, 12, 17, 12, 33, 9, 14],
        ));
        let line = |side: i32, long: i32| {
            charstring(&[
                (&[side, 500], &[13]),
                (&[0, 0], &[21]),
                (&[long], &[6]),
                (&[], &[9, 14]),
            ])
        };
        let accented = charstring(&[(&[20, 500], &[13]), (&[5, 100, 200, 65, 194], &[12, 6])]);
        let font = program(&[
            ("square", square),
            ("flex", charstring(&flex)),
            ("A", line(20, 50)),
            ("acute", line(5, 10)),
            ("Aacute", accented),
        ])
        .unwrap();
        let standard = |code: u8| match code {
            65 => Some("A"),
            194 => Some("acute"),
            _ => None,
        };
        let rows: [(&str, &[Segment]); 3] = [
            (
                "square",
                &[
                    Move([10.0, 0.0]),
                    Line([110.0, 0.0]),
                    Line([110.0, 100.0]),
                    Line([10.0, 100.0]),
                    Close,
                ],
            ),
            (
                "flex",
                &[
                    Move([100.0, 0.0]),
                    Cubic([110.0, 10.0], [130.0, 20.0], [150.0, 20.0]),
                    Cubic([170.0, 20.0], [190.0, 10.0], [200.0, 0.0]),
                    Close,
                ],
            ),
            (
                "Aacute",
                // The accent's origin is at adx - asb + sbx.
                &[
                    Move([20.0, 0.0]),
                    Line([70.0, 0.0]),
                    Close,
                    Move([120.0, 200.0]),
                    Line([130.0, 200.0]),
                    Close,
                ],
            ),
        ];
        for (name, want) in rows {
            assert_eq!(font.outline(name, &standard), want, "{name}");
        }
    }
}
