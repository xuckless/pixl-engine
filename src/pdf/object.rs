//! PDF objects and their lexer/parser (ISO 32000-1 §7.3). Pure, no graph
//! types, no panics: every index is checked and nesting is capped, because
//! the bytes are untrusted.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::PixlError;

/// The deepest array/dictionary nesting one object may have.
pub const MAX_NESTING: usize = 64;

/// An indirect object's number and generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjId {
    pub num: u32,
    pub r#gen: u16,
}

/// A dictionary: names to objects.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Dict(pub HashMap<String, Object>);

/// A stream: its dictionary and the still-encoded bytes between `stream`
/// and `endstream`.
#[derive(Debug, Clone, PartialEq)]
pub struct Stream {
    pub dict: Dict,
    pub raw: Arc<[u8]>,
}

/// One PDF object.
#[derive(Debug, Clone, PartialEq)]
pub enum Object {
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    Str(Vec<u8>),
    Name(String),
    Array(Vec<Object>),
    Dict(Dict),
    Stream(Arc<Stream>),
    Ref(ObjId),
}

impl Dict {
    pub fn get(&self, key: &str) -> Option<&Object> {
        self.0.get(key)
    }
}

impl Object {
    /// A number as `f64` (integers included).
    pub fn num(&self) -> Option<f64> {
        match self {
            Object::Int(i) => Some(*i as f64),
            Object::Real(r) => Some(*r),
            _ => None,
        }
    }
    pub fn int(&self) -> Option<i64> {
        match self {
            Object::Int(i) => Some(*i),
            Object::Real(r) if r.fract() == 0.0 && r.abs() < 9.0e15 => Some(*r as i64),
            _ => None,
        }
    }
    pub fn name(&self) -> Option<&str> {
        match self {
            Object::Name(n) => Some(n),
            _ => None,
        }
    }
    pub fn array(&self) -> Option<&[Object]> {
        match self {
            Object::Array(a) => Some(a),
            _ => None,
        }
    }
    /// The dictionary of a dictionary or a stream.
    pub fn dict(&self) -> Option<&Dict> {
        match self {
            Object::Dict(d) => Some(d),
            Object::Stream(s) => Some(&s.dict),
            _ => None,
        }
    }
}

pub fn is_space(b: u8) -> bool {
    matches!(b, 0 | 9 | 10 | 12 | 13 | 32)
}

pub fn is_delim(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
    )
}

fn bad(pos: usize, msg: &str) -> PixlError {
    PixlError::invalid("source", format!("malformed PDF at byte {pos}: {msg}"))
}

/// A token of a content stream: an operand, or an operator keyword.
#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    Operand(Object),
    Keyword(String),
}

/// A lexer over a byte slice with a position.
pub struct Lexer<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(data: &'a [u8], pos: usize) -> Lexer<'a> {
        Lexer { data, pos }
    }

    pub fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    /// Skip white space and comments.
    pub fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if is_space(b) {
                self.pos += 1;
            } else if b == b'%' {
                while let Some(c) = self.peek() {
                    if c == b'\n' || c == b'\r' {
                        break;
                    }
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn regular_run(&mut self) -> &'a [u8] {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if is_space(b) || is_delim(b) {
                break;
            }
            self.pos += 1;
        }
        &self.data[start..self.pos]
    }

    /// The next keyword (a run of regular characters), or `None` at the end.
    pub fn keyword(&mut self) -> Option<String> {
        self.skip_ws();
        let run = self.regular_run();
        (!run.is_empty()).then(|| String::from_utf8_lossy(run).into_owned())
    }

    /// One object. `refs` allows `N G R`; a content stream states `false`.
    pub fn object(&mut self, refs: bool, depth: usize) -> Result<Object, PixlError> {
        match self.token(refs, depth)? {
            Some(Token::Operand(o)) => Ok(o),
            Some(Token::Keyword(k)) => Err(bad(self.pos, &format!("unexpected keyword `{k}`"))),
            None => Err(bad(self.pos, "unexpected end of data")),
        }
    }

    /// The next token: an operand or a keyword; `None` at the end of data.
    pub fn token(&mut self, refs: bool, depth: usize) -> Result<Option<Token>, PixlError> {
        if depth > MAX_NESTING {
            return Err(bad(self.pos, "objects nested too deeply"));
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Ok(None);
        };
        let op = |o| Ok(Some(Token::Operand(o)));
        match b {
            b'/' => {
                self.pos += 1;
                op(Object::Name(self.name()))
            }
            b'(' => {
                self.pos += 1;
                op(Object::Str(self.literal_string()?))
            }
            b'<' if self.data.get(self.pos + 1) == Some(&b'<') => {
                self.pos += 2;
                let mut map = HashMap::new();
                loop {
                    self.skip_ws();
                    match self.peek() {
                        Some(b'>') if self.data.get(self.pos + 1) == Some(&b'>') => {
                            self.pos += 2;
                            break;
                        }
                        Some(b'/') => {
                            self.pos += 1;
                            let key = self.name();
                            let value = self.object(refs, depth + 1)?;
                            map.insert(key, value);
                        }
                        Some(_) => return Err(bad(self.pos, "a dictionary key is not a name")),
                        None => return Err(bad(self.pos, "a dictionary is not closed")),
                    }
                }
                op(Object::Dict(Dict(map)))
            }
            b'<' => {
                self.pos += 1;
                op(Object::Str(self.hex_string()))
            }
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    match self.peek() {
                        Some(b']') => {
                            self.pos += 1;
                            break;
                        }
                        Some(_) => items.push(self.object(refs, depth + 1)?),
                        None => return Err(bad(self.pos, "an array is not closed")),
                    }
                }
                op(Object::Array(items))
            }
            b')' | b']' | b'>' | b'{' | b'}' => {
                self.pos += 1;
                Ok(Some(Token::Keyword((b as char).to_string())))
            }
            b'+' | b'-' | b'.' | b'0'..=b'9' => {
                let run = self.regular_run();
                let Some(n) = parse_number(run) else {
                    // `-` alone or a number-like keyword.
                    return Ok(Some(Token::Keyword(
                        String::from_utf8_lossy(run).into_owned(),
                    )));
                };
                if refs
                    && let Object::Int(num) = n
                    && let Some(r) = self.try_reference(num)
                {
                    return op(Object::Ref(r));
                }
                op(n)
            }
            _ => {
                let run = self.regular_run();
                if run.is_empty() {
                    self.pos += 1;
                    return Err(bad(self.pos, "an unreadable byte"));
                }
                match run {
                    b"true" => op(Object::Bool(true)),
                    b"false" => op(Object::Bool(false)),
                    b"null" => op(Object::Null),
                    _ => Ok(Some(Token::Keyword(
                        String::from_utf8_lossy(run).into_owned(),
                    ))),
                }
            }
        }
    }

    /// After an integer: `G R` makes it a reference; restores the position otherwise.
    fn try_reference(&mut self, num: i64) -> Option<ObjId> {
        let save = self.pos;
        self.skip_ws();
        let g = self.regular_run();
        let r#gen = std::str::from_utf8(g)
            .ok()
            .and_then(|t| t.parse::<u16>().ok());
        if let (Some(r#gen), true) = (r#gen, num >= 0 && num <= i64::from(u32::MAX)) {
            self.skip_ws();
            if self.peek() == Some(b'R') {
                let r = self.regular_run();
                if r == b"R" {
                    return Some(ObjId {
                        num: num as u32,
                        r#gen,
                    });
                }
            }
        }
        self.pos = save;
        None
    }

    fn name(&mut self) -> String {
        let run = self.regular_run();
        let mut out = Vec::with_capacity(run.len());
        let mut i = 0;
        while i < run.len() {
            if run[i] == b'#' && i + 2 < run.len() {
                let h = std::str::from_utf8(&run[i + 1..i + 3])
                    .ok()
                    .and_then(|t| u8::from_str_radix(t, 16).ok());
                if let Some(v) = h {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
            out.push(run[i]);
            i += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    fn literal_string(&mut self) -> Result<Vec<u8>, PixlError> {
        let mut out = Vec::new();
        let mut depth = 1usize;
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'(' => {
                    depth += 1;
                    out.push(b);
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(out);
                    }
                    out.push(b);
                }
                b'\\' => {
                    let Some(e) = self.peek() else { break };
                    self.pos += 1;
                    match e {
                        b'n' => out.push(10),
                        b'r' => out.push(13),
                        b't' => out.push(9),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'\r' => {
                            if self.peek() == Some(b'\n') {
                                self.pos += 1;
                            }
                        }
                        b'\n' => {}
                        b'0'..=b'7' => {
                            let mut v = u32::from(e - b'0');
                            for _ in 0..2 {
                                match self.peek() {
                                    Some(d @ b'0'..=b'7') => {
                                        v = v * 8 + u32::from(d - b'0');
                                        self.pos += 1;
                                    }
                                    _ => break,
                                }
                            }
                            out.push((v & 0xFF) as u8);
                        }
                        other => out.push(other),
                    }
                }
                _ => out.push(b),
            }
        }
        Err(bad(self.pos, "a string is not closed"))
    }

    fn hex_string(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut hi: Option<u8> = None;
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b'>' {
                break;
            }
            let v = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => continue,
            };
            match hi.take() {
                Some(h) => out.push(h << 4 | v),
                None => hi = Some(v),
            }
        }
        if let Some(h) = hi {
            out.push(h << 4);
        }
        out
    }
}

fn parse_number(run: &[u8]) -> Option<Object> {
    let t = std::str::from_utf8(run).ok()?;
    if t.is_empty() || t == "+" || t == "-" || t == "." {
        return None;
    }
    if let Ok(i) = t.parse::<i64>() {
        return Some(Object::Int(i));
    }
    // Real numbers: PDF forbids exponents; tolerate a leading `+`/`.5`/`-.5`/`4.`
    let r = t.parse::<f64>().ok()?;
    (r.is_finite() && !t.contains(['e', 'E', 'n', 'N', 'i', 'I'])).then_some(Object::Real(r))
}
