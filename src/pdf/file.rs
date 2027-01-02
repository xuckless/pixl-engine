//! A PDF file as objects: header, cross-reference tables and streams, object
//! streams, the page tree. The bytes are untrusted: every offset, length and
//! index is checked, nesting and counts are capped, and a damaged cross
//! reference is repaired by scanning (and reported, never silent). An
//! encrypted file is opened with the caller's password as its objects are read.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::crypt::{PdfEncryption, Security};
use super::filter::{self, Decoded};
use super::object::{Dict, Lexer, ObjId, Object, Stream};
use crate::error::PixlError;

/// The most cross-reference entries one file may declare.
pub const MAX_OBJECTS: usize = 4_000_000;
/// The most pages one file is read for.
pub const MAX_PAGES: usize = 20_000;
/// The longest reference chain followed.
const MAX_REF_CHAIN: usize = 32;
/// The deepest page tree.
const MAX_TREE_DEPTH: usize = 64;
/// The stream bytes searched and copied, as a multiple of the file's size, and
/// an allowance over it. Streams that do not overlap take at most twice their
/// size; the rest is for objects read again after a failure.
const STREAM_WORK: usize = 4;
const STREAM_SPARE: usize = 16 << 20;
/// The furthest past a stream's `/Length` its `endstream` is looked for.
const END_SLACK: usize = 1024;

fn bad(msg: impl Into<String>) -> PixlError {
    PixlError::invalid("source", format!("PDF: {}", msg.into()))
}

#[derive(Debug, Clone, Copy)]
enum Entry {
    Free,
    Offset(usize),
    InStream { stream: u32, index: u32 },
}

/// One page with its inherited attributes resolved.
#[derive(Debug, Clone)]
pub struct Page {
    /// The page dictionary itself.
    pub dict: Dict,
    /// `[x0, y0, x1, y1]`, normalised so `x0 < x1`, `y0 < y1`.
    pub media_box: [f64; 4],
    /// The crop box (the media box when none is stated).
    pub crop_box: [f64; 4],
    /// Clockwise degrees, a multiple of 90, `0..360`.
    pub rotate: i32,
    /// The inherited resource dictionary, shared by the pages that inherit it.
    pub resources: Arc<Dict>,
    /// Default user space units per point (`UserUnit`, 1 when none).
    pub user_unit: f64,
}

/// A parsed PDF.
pub struct PdfFile {
    data: Vec<u8>,
    xref: HashMap<u32, Entry>,
    trailer: Dict,
    cache: HashMap<u32, Object>,
    objstms: HashMap<u32, Arc<Vec<(u32, Object)>>>,
    /// The objects being read, each needed by the one before it (a stream's
    /// `/Length`, the stream an object lies in).
    reading: Vec<u32>,
    /// After a repair, where each object found starts, in order: an object is
    /// read no further than the next one.
    stops: Vec<usize>,
    /// The stream bytes that may still be searched and copied.
    stream_left: usize,
    /// The keys of an encrypted file.
    security: Option<Security>,
    /// Whether the cross reference was damaged and objects were found by
    /// scanning instead.
    pub repaired: bool,
}

impl PdfFile {
    /// [`PdfFile::open_with`] and no password.
    #[cfg(test)]
    pub fn open(bytes: &[u8]) -> Result<PdfFile, PixlError> {
        PdfFile::open_with(bytes, None)
    }

    /// Parse `bytes`. Refused by `source` when it is not a PDF or its
    /// structure cannot be read even by scanning, and by `password` when an
    /// encrypted file is given none or a wrong one, or another file is given
    /// one.
    pub fn open_with(bytes: &[u8], password: Option<&str>) -> Result<PdfFile, PixlError> {
        let head = find(bytes, b"%PDF-", 0, 1024)
            .ok_or_else(|| bad("no `%PDF-` header in the first 1024 bytes: this is not a PDF"))?;
        let mut f = PdfFile {
            data: bytes[head..].to_vec(),
            xref: HashMap::new(),
            trailer: Dict::default(),
            cache: HashMap::new(),
            objstms: HashMap::new(),
            reading: Vec::new(),
            stops: Vec::new(),
            stream_left: 0,
            security: None,
            repaired: false,
        };
        f.stream_left = f.stream_work();
        let read = f.read_xref();
        // Before the catalog is asked for: in an encrypted file it may lie in
        // a stream only the key opens.
        if read.is_err() || f.unlock(password).is_err() || f.root().is_err() {
            f.rebuild(password)?;
        }
        Ok(f)
    }

    /// How an encrypted file was opened.
    pub fn encryption(&self) -> Option<&PdfEncryption> {
        self.security.as_ref().map(|s| &s.report)
    }

    /// Take the key from the trailer's `/Encrypt` and `password`, and forget
    /// what was read without it.
    fn unlock(&mut self, password: Option<&str>) -> Result<(), PixlError> {
        let refused = |why: &str| Err(PixlError::invalid("password", why));
        let Some(entry) = self.trailer.get("Encrypt").cloned() else {
            return match password {
                Some(_) => refused("the PDF is not encrypted: state no password"),
                None => Ok(()),
            };
        };
        let Some(password) = password else {
            return refused(
                "the PDF is encrypted (its trailer has /Encrypt): state its user or owner password, an empty one too",
            );
        };
        let own = match &entry {
            Object::Ref(r) => Some(r.num),
            _ => None,
        };
        let Object::Dict(mut d) = self.resolve(&entry)? else {
            return Err(bad("/Encrypt is not a dictionary"));
        };
        for v in d.0.values_mut() {
            *v = self.resolve(v)?;
        }
        if let Some(Object::Dict(cf)) = d.0.get_mut("CF") {
            for v in cf.0.values_mut() {
                *v = self.resolve(v)?;
            }
        }
        let first = match self.trailer.get("ID").cloned() {
            Some(ids) => match self.resolve(&ids)? {
                Object::Array(a) => a.into_iter().next(),
                _ => None,
            },
            None => None,
        };
        let id = match first {
            Some(Object::Str(s)) => s,
            _ => Vec::new(),
        };
        let security = Security::open(&d, &id, password, own)?;
        self.cache.clear();
        self.objstms.clear();
        self.stream_left = self.stream_work();
        self.security = Some(security);
        Ok(())
    }

    fn stream_work(&self) -> usize {
        self.data
            .len()
            .saturating_mul(STREAM_WORK)
            .saturating_add(STREAM_SPARE)
    }

    fn spend(&mut self, n: usize) -> Result<(), PixlError> {
        self.stream_left = self
            .stream_left
            .checked_sub(n)
            .ok_or_else(|| bad("its streams overlap: they hold many times more than the file"))?;
        Ok(())
    }

    /// Where an object at `offset` must end.
    fn stop_after(&self, offset: usize) -> usize {
        let next = self.stops.partition_point(|s| *s <= offset);
        self.stops.get(next).copied().unwrap_or(self.data.len())
    }

    pub(crate) fn root(&mut self) -> Result<Dict, PixlError> {
        let r = self
            .trailer
            .get("Root")
            .cloned()
            .ok_or_else(|| bad("the trailer names no /Root"))?;
        match self.resolve(&r)? {
            Object::Dict(d) => Ok(d),
            _ => Err(bad("/Root is not a dictionary")),
        }
    }

    // ── Cross reference ──────────────────────────────────────────────────────

    fn read_xref(&mut self) -> Result<(), PixlError> {
        let tail_from = self.data.len().saturating_sub(2048);
        let sx = rfind(&self.data, b"startxref", tail_from).ok_or_else(|| bad("no `startxref`"))?;
        let mut lx = Lexer::new(&self.data, sx + 9);
        let mut offset = match lx.object(false, 0)? {
            Object::Int(o) if o >= 0 => o as usize,
            _ => return Err(bad("`startxref` is not followed by an offset")),
        };
        let mut seen = HashSet::new();
        let mut first = true;
        loop {
            if !seen.insert(offset) || seen.len() > 1024 {
                return Err(bad("the cross-reference chain loops"));
            }
            let trailer = self.read_xref_at(offset)?;
            if first {
                self.trailer = trailer.clone();
                first = false;
            }
            if let Some(Object::Int(x)) = trailer.get("XRefStm")
                && *x >= 0
            {
                // A hybrid file: the stream's entries sit below the table's.
                let _ = self.read_xref_at(*x as usize)?;
            }
            match trailer.get("Prev").and_then(Object::int) {
                Some(p) if p >= 0 => offset = p as usize,
                _ => break,
            }
        }
        if self.xref.len() > MAX_OBJECTS {
            return Err(bad("more cross-reference entries than this reader takes"));
        }
        Ok(())
    }

    fn read_xref_at(&mut self, offset: usize) -> Result<Dict, PixlError> {
        if offset >= self.data.len() {
            return Err(bad("a cross-reference offset is past the end of the file"));
        }
        let mut lx = Lexer::new(&self.data, offset);
        lx.skip_ws();
        if self.data[lx.pos..].starts_with(b"xref") {
            lx.pos += 4;
            let mut entries: Vec<(u32, Entry)> = Vec::new();
            loop {
                lx.skip_ws();
                if self.data[lx.pos.min(self.data.len())..].starts_with(b"trailer") {
                    lx.pos += 7;
                    break;
                }
                let start = lx
                    .object(false, 0)?
                    .int()
                    .ok_or_else(|| bad("an xref subsection start is not a number"))?;
                let count = lx
                    .object(false, 0)?
                    .int()
                    .ok_or_else(|| bad("an xref subsection count is not a number"))?;
                if start < 0
                    || count < 0
                    || count as usize > MAX_OBJECTS
                    || start as usize > MAX_OBJECTS
                {
                    return Err(bad("an xref subsection is out of range"));
                }
                for i in 0..count as usize {
                    let off = lx
                        .object(false, 0)?
                        .int()
                        .ok_or_else(|| bad("an xref entry's offset is not a number"))?;
                    let _gen = lx.object(false, 0)?;
                    let kind = lx
                        .keyword()
                        .ok_or_else(|| bad("an xref entry has no n/f"))?;
                    let num = (start as usize + i) as u32;
                    entries.push((
                        num,
                        match (kind.as_str(), usize::try_from(off)) {
                            ("n", Ok(o)) => Entry::Offset(o),
                            _ => Entry::Free,
                        },
                    ));
                }
                if entries.len() > MAX_OBJECTS {
                    return Err(bad("more cross-reference entries than this reader takes"));
                }
            }
            let trailer = match lx.object(true, 0)? {
                Object::Dict(d) => d,
                _ => return Err(bad("the trailer is not a dictionary")),
            };
            for (n, e) in entries {
                self.xref.entry(n).or_insert(e);
            }
            return Ok(trailer);
        }
        // A cross-reference stream.
        let (_, obj) = self.parse_indirect_at(offset, None)?;
        let Object::Stream(s) = obj else {
            return Err(bad(
                "the cross-reference offset names neither `xref` nor a stream",
            ));
        };
        let d = self.decode_stream(&s)?;
        let w: Vec<usize> = s
            .dict
            .get("W")
            .and_then(Object::array)
            .map(|a| {
                a.iter()
                    .filter_map(|o| o.int())
                    .filter(|v| (0..=8).contains(v))
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();
        if w.len() != 3 {
            return Err(bad("a cross-reference stream's /W is not three widths"));
        }
        let size =
            s.dict
                .get("Size")
                .and_then(Object::int)
                .filter(|v| *v >= 0)
                .ok_or_else(|| bad("a cross-reference stream has no /Size"))? as usize;
        let index: Vec<i64> = match s.dict.get("Index").and_then(Object::array) {
            Some(a) => a.iter().filter_map(Object::int).collect(),
            None => vec![0, size as i64],
        };
        let rec = w[0] + w[1] + w[2];
        if rec == 0 {
            return Err(bad("a cross-reference stream's /W states no bytes"));
        }
        let field = |b: &[u8]| b.iter().fold(0u64, |a, &x| a << 8 | u64::from(x));
        let mut pos = 0usize;
        for pair in index.as_chunks::<2>().0 {
            let (start, count) = (pair[0], pair[1]);
            if start < 0 || count < 0 || start.saturating_add(count) > MAX_OBJECTS as i64 {
                return Err(bad("a cross-reference stream's /Index is out of range"));
            }
            for i in 0..count as usize {
                let Some(r) = d.data.get(pos..pos + rec) else {
                    break;
                };
                pos += rec;
                let kind = if w[0] == 0 { 1 } else { field(&r[..w[0]]) };
                let (f2, f3) = (field(&r[w[0]..w[0] + w[1]]), field(&r[w[0] + w[1]..]));
                let e = match kind {
                    0 => Entry::Free,
                    1 => Entry::Offset(f2 as usize),
                    2 => Entry::InStream {
                        stream: f2 as u32,
                        index: f3 as u32,
                    },
                    _ => continue,
                };
                self.xref.entry((start as usize + i) as u32).or_insert(e);
            }
        }
        Ok(s.dict.clone())
    }

    /// Repair: find every `N G obj` by scanning, and the trailer by its
    /// keyword or by the catalog object.
    fn rebuild(&mut self, password: Option<&str>) -> Result<(), PixlError> {
        self.security = None;
        self.xref.clear();
        self.cache.clear();
        self.objstms.clear();
        self.stream_left = self.stream_work();
        self.trailer = Dict::default();
        self.repaired = true;
        let d = &self.data;
        let mut found: Vec<(u32, usize)> = Vec::new();
        let mut i = 0usize;
        while let Some(at) = find(d, b"obj", i, d.len()) {
            i = at + 3;
            let after_ok = d.get(at + 3).is_none_or(|b| !b.is_ascii_alphanumeric());
            if !after_ok || at == 0 || &d[at.saturating_sub(3)..at] == b"end" {
                continue;
            }
            // Walk back over ` G ` and `N `.
            let mut p = at;
            let back_digits = |p: &mut usize| -> Option<(usize, usize)> {
                while *p > 0 && super::object::is_space(d[*p - 1]) {
                    *p -= 1;
                }
                let end = *p;
                while *p > 0 && d[*p - 1].is_ascii_digit() {
                    *p -= 1;
                }
                (end > *p).then_some((*p, end))
            };
            let Some(_gen) = back_digits(&mut p) else {
                continue;
            };
            let Some((ns, ne)) = back_digits(&mut p) else {
                continue;
            };
            let Some(num) = std::str::from_utf8(&d[ns..ne])
                .ok()
                .and_then(|t| t.parse::<u32>().ok())
            else {
                continue;
            };
            found.push((num, ns));
            if found.len() > MAX_OBJECTS {
                return Err(bad("more objects than this reader takes"));
            }
        }
        self.stops = found.iter().map(|(_, off)| *off).collect();
        for (n, off) in found {
            self.xref.insert(n, Entry::Offset(off));
        }
        // Trailers by keyword (the last with a /Root wins).
        // The last dictionary that names `/Encrypt`: its key and `/ID` hold.
        let mut sealed: Option<Dict> = None;
        let mut at = 0usize;
        while let Some(t) = find(&self.data, b"trailer", at, self.data.len()) {
            at = t + 7;
            // No further than the next trailer or object.
            let next = find(&self.data, b"trailer", at, self.data.len());
            let end = next.unwrap_or(self.data.len()).min(self.stop_after(t));
            let mut lx = Lexer::new(&self.data[..end], at);
            if let Ok(Object::Dict(td)) = lx.object(true, 0) {
                if td.get("Encrypt").is_some() {
                    sealed = Some(td.clone());
                }
                if td.get("Root").is_some() {
                    self.trailer = td;
                }
            }
        }
        // Objects, in the file's order so that the later definition wins:
        // cross-reference streams carry the trailer; catalogs name the root;
        // object streams hold more objects.
        let mut nums: Vec<(usize, u32)> = self
            .xref
            .iter()
            .filter_map(|(n, e)| match e {
                Entry::Offset(off) => Some((*off, *n)),
                Entry::Free | Entry::InStream { .. } => None,
            })
            .collect();
        nums.sort_unstable();
        let mut catalog: Option<u32> = None;
        let mut xref_trailer: Option<Dict> = None;
        let mut objstms = Vec::new();
        for (off, n) in nums {
            if let Ok(o) = self.get(n)
                && let Some(dd) = o.dict()
            {
                match dd.get("Type").and_then(Object::name) {
                    Some("Catalog") => catalog = Some(n),
                    Some("XRef") => {
                        if dd.get("Encrypt").is_some() {
                            sealed = Some(dd.clone());
                        }
                        if dd.get("Root").is_some() {
                            xref_trailer = Some(dd.clone());
                        }
                    }
                    Some("ObjStm") => objstms.push((off, n)),
                    _ => {}
                }
            }
        }
        if self.trailer.get("Root").is_none() {
            self.trailer = xref_trailer.unwrap_or_default();
        }
        if let Some(sealed) = sealed {
            for key in ["Encrypt", "ID"] {
                if let Some(v) = sealed.get(key) {
                    self.trailer.0.insert(key.into(), v.clone());
                }
            }
        }
        self.unlock(password)?;
        for (off, n) in objstms {
            if let Ok(list) = self.load_objstm(n) {
                for (i, (inner, _)) in list.iter().enumerate() {
                    // An object written after the stream stays.
                    let newer = matches!(self.xref.get(inner), Some(Entry::Offset(o)) if *o > off);
                    if *inner != n && !newer {
                        self.cache.remove(inner);
                        self.xref.insert(
                            *inner,
                            Entry::InStream {
                                stream: n,
                                index: i as u32,
                            },
                        );
                    }
                }
            }
        }
        if self.trailer.get("Root").is_none()
            && let Some(c) = catalog
        {
            self.trailer
                .0
                .insert("Root".into(), Object::Ref(ObjId { num: c, r#gen: 0 }));
        }
        self.root()
            .map(|_| ())
            .map_err(|_| bad("no catalog could be found, even by scanning the whole file"))
    }

    // ── Objects ──────────────────────────────────────────────────────────────

    /// Parse the indirect object at `offset` (checking its number against
    /// `expect` when given).
    fn parse_indirect_at(
        &mut self,
        offset: usize,
        expect: Option<u32>,
    ) -> Result<(ObjId, Object), PixlError> {
        if offset >= self.data.len() {
            return Err(bad("an object offset is past the end of the file"));
        }
        let stop = self.stop_after(offset);
        let mut lx = Lexer::new(&self.data[..stop], offset);
        let num = lx
            .object(false, 0)?
            .int()
            .ok_or_else(|| bad(format!("no object number at byte {offset}")))?;
        let r#gen = lx
            .object(false, 0)?
            .int()
            .ok_or_else(|| bad(format!("no generation at byte {offset}")))?;
        if lx.keyword().as_deref() != Some("obj") {
            return Err(bad(format!("`obj` expected at byte {offset}")));
        }
        if expect.is_some_and(|e| i64::from(e) != num) {
            return Err(bad(format!(
                "the object at byte {offset} is {num}, not the one asked for"
            )));
        }
        let id = ObjId {
            num: u32::try_from(num).map_err(|_| bad("an object number is out of range"))?,
            r#gen: u16::try_from(r#gen).unwrap_or(0),
        };
        let mut obj = lx.object(true, 0)?;
        // Neither the `/Encrypt` dictionary nor a cross-reference stream is
        // sealed.
        let xref = obj
            .dict()
            .and_then(|d| d.get("Type"))
            .and_then(Object::name)
            == Some("XRef");
        if let Some(s) = &self.security
            && s.own != Some(id.num)
            && !xref
        {
            s.open_strings(id, &mut obj);
        }
        let Object::Dict(dict) = obj else {
            return Ok((id, obj));
        };
        lx.skip_ws();
        if lx.keyword().as_deref() != Some("stream") {
            return Ok((id, Object::Dict(dict)));
        }
        let mut p = lx.pos;
        match (self.data.get(p), self.data.get(p + 1)) {
            (Some(b'\r'), Some(b'\n')) => p += 2,
            (Some(b'\n'), _) | (Some(b'\r'), _) => p += 1,
            _ => {}
        }
        let declared = match dict.get("Length") {
            Some(Object::Int(n)) if *n >= 0 => Some(*n as usize),
            Some(Object::Ref(r)) => {
                let r = *r;
                match self.get(r.num) {
                    Ok(Object::Int(n)) if n >= 0 => Some(n as usize),
                    _ => None,
                }
            }
            _ => None,
        };
        let ends_ok = |len: usize| {
            let e = p.checked_add(len).filter(|e| *e <= self.data.len());
            e.is_some_and(|e| {
                let near = e.saturating_add(END_SLACK).min(self.data.len());
                let mut l = Lexer::new(&self.data[..near], e);
                l.skip_ws();
                self.data[l.pos..].starts_with(b"endstream")
            })
        };
        let len = match declared.filter(|l| ends_ok(*l)) {
            Some(l) => l,
            None => {
                let end = find(&self.data, b"endstream", p, stop);
                self.spend(end.unwrap_or(stop).saturating_sub(p))?;
                let end = end.ok_or_else(|| bad("a stream has no `endstream`"))?;
                let mut e = end;
                if e > p && self.data[e - 1] == b'\n' {
                    e -= 1;
                }
                if e > p && self.data[e - 1] == b'\r' {
                    e -= 1;
                }
                e - p
            }
        };
        self.spend(len)?;
        let mut raw: Arc<[u8]> = Arc::from(&self.data[p..p + len]);
        if self.security.is_some() && !xref {
            let filters = self.filters(&dict)?;
            if let Some(s) = &self.security
                && s.own != Some(id.num)
            {
                let method = s.stream_method(&dict, &filters)?;
                raw = s.open_bytes(method, id, &raw).into();
            }
        }
        Ok((id, Object::Stream(Arc::new(Stream { dict, raw }))))
    }

    /// The object numbered `num` (`Null` for a free or unknown number).
    pub fn get(&mut self, num: u32) -> Result<Object, PixlError> {
        if let Some(o) = self.cache.get(&num) {
            return Ok(o.clone());
        }
        if self.reading.contains(&num) || self.reading.len() >= MAX_REF_CHAIN {
            return Err(bad(format!(
                "reading object {num} needs itself, or a chain past 32"
            )));
        }
        self.reading.push(num);
        let obj = self.read(num);
        self.reading.pop();
        let obj = obj?;
        self.cache.insert(num, obj.clone());
        Ok(obj)
    }

    fn read(&mut self, num: u32) -> Result<Object, PixlError> {
        Ok(match self.xref.get(&num).copied() {
            None | Some(Entry::Free) => Object::Null,
            Some(Entry::Offset(off)) => self.parse_indirect_at(off, Some(num))?.1,
            Some(Entry::InStream { stream, index }) => {
                let list = self.load_objstm(stream)?;
                match list.get(index as usize) {
                    Some((n, o)) if *n == num => o.clone(),
                    _ => list
                        .iter()
                        .find(|(n, _)| *n == num)
                        .map(|(_, o)| o.clone())
                        .unwrap_or(Object::Null),
                }
            }
        })
    }

    fn load_objstm(&mut self, num: u32) -> Result<Arc<Vec<(u32, Object)>>, PixlError> {
        if let Some(l) = self.objstms.get(&num) {
            return Ok(l.clone());
        }
        let Object::Stream(s) = self.get(num)? else {
            return Err(bad(format!("object {num} is not an object stream")));
        };
        let d = self.decode_stream(&s)?;
        let n = s
            .dict
            .get("N")
            .and_then(Object::int)
            .filter(|v| (0..=MAX_OBJECTS as i64).contains(v))
            .ok_or_else(|| bad("an object stream has no usable /N"))? as usize;
        let first = s
            .dict
            .get("First")
            .and_then(Object::int)
            .filter(|v| *v >= 0)
            .ok_or_else(|| bad("an object stream has no /First"))? as usize;
        let mut lx = Lexer::new(&d.data, 0);
        let mut pairs = Vec::with_capacity(n.min(65536));
        for _ in 0..n {
            let (Some(a), Some(b)) = (lx.object(false, 0)?.int(), lx.object(false, 0)?.int())
            else {
                return Err(bad("an object stream's header is not number pairs"));
            };
            pairs.push((a, b));
        }
        // The objects lie in the order of their offsets (§7.5.7), so each is
        // read no further than the next one starts.
        if pairs.windows(2).any(|p| p[1].1 <= p[0].1) {
            return Err(bad("an object stream's offsets do not increase"));
        }
        let place = |b: i64| {
            usize::try_from(b)
                .ok()
                .and_then(|b| first.checked_add(b))
                .ok_or_else(|| bad("an object stream offset overflows"))
        };
        let mut out = Vec::with_capacity(pairs.len());
        for (i, (a, b)) in pairs.iter().enumerate() {
            let end = match pairs.get(i + 1) {
                Some((_, next)) => place(*next)?.min(d.data.len()),
                None => d.data.len(),
            };
            let at = place(*b)?.min(end);
            let mut lo = Lexer::new(&d.data[..end], at);
            let o = lo.object(true, 0).unwrap_or(Object::Null);
            out.push((u32::try_from(*a).unwrap_or(u32::MAX), o));
        }
        let arc = Arc::new(out);
        self.objstms.insert(num, arc.clone());
        Ok(arc)
    }

    /// `o` with references followed (a chain of at most 32).
    pub fn resolve(&mut self, o: &Object) -> Result<Object, PixlError> {
        let mut cur = o.clone();
        for _ in 0..MAX_REF_CHAIN {
            match cur {
                Object::Ref(r) => cur = self.get(r.num)?,
                other => return Ok(other),
            }
        }
        Err(bad("a reference chain is longer than 32: it loops"))
    }

    /// `dict[key]`, resolved; `None` when absent or null.
    pub fn get_key(&mut self, dict: &Dict, key: &str) -> Result<Option<Object>, PixlError> {
        match dict.get(key) {
            None => Ok(None),
            Some(o) => match self.resolve(o)? {
                Object::Null => Ok(None),
                other => Ok(Some(other)),
            },
        }
    }

    /// `dict[key][name]` as written there. The dictionary between is read where
    /// it lies, not copied: a page asks it once an operator.
    pub fn entry(
        &mut self,
        dict: &Dict,
        key: &str,
        name: &str,
    ) -> Result<Option<Object>, PixlError> {
        let mut num = match dict.get(key) {
            Some(Object::Dict(d)) => return Ok(d.get(name).cloned()),
            Some(Object::Ref(r)) => r.num,
            _ => return Ok(None),
        };
        for _ in 0..MAX_REF_CHAIN {
            if !self.cache.contains_key(&num) {
                self.get(num)?;
            }
            match self.cache.get(&num) {
                Some(Object::Ref(r)) => num = r.num,
                Some(Object::Dict(d)) => return Ok(d.get(name).cloned()),
                _ => return Ok(None),
            }
        }
        Err(bad("a reference chain is longer than 32: it loops"))
    }

    /// A number array resolved to `f64`s (elements may be references).
    pub fn numbers(&mut self, o: &Object) -> Result<Vec<f64>, PixlError> {
        let Object::Array(a) = self.resolve(o)? else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(a.len().min(4096));
        for e in a.iter().take(1 << 20) {
            if let Some(n) = self.resolve(e)?.num() {
                out.push(n);
            }
        }
        Ok(out)
    }

    // ── Streams ──────────────────────────────────────────────────────────────

    /// A stream's filter chain with its parameters.
    pub fn filters(&mut self, dict: &Dict) -> Result<Vec<(String, Dict)>, PixlError> {
        let f = match self.get_key(dict, "Filter")?.or(self
            .get_key(dict, "F")?
            .filter(|o| matches!(o, Object::Name(_) | Object::Array(_))))
        {
            Some(Object::Name(n)) => vec![n],
            Some(Object::Array(a)) => a
                .iter()
                .filter_map(|o| self.resolve(o).ok())
                .filter_map(|o| o.name().map(str::to_string))
                .collect(),
            _ => Vec::new(),
        };
        let parms = match self
            .get_key(dict, "DecodeParms")?
            .or(self.get_key(dict, "DP")?)
        {
            Some(Object::Dict(d)) => vec![d],
            Some(Object::Array(a)) => {
                let mut v = Vec::new();
                for o in &a {
                    v.push(match self.resolve(o)? {
                        Object::Dict(d) => d,
                        _ => Dict::default(),
                    });
                }
                v
            }
            _ => Vec::new(),
        };
        Ok(f.into_iter()
            .enumerate()
            .map(|(i, n)| (n, parms.get(i).cloned().unwrap_or_default()))
            .collect())
    }

    /// Decode a stream's filters; an image codec stops the chain
    /// ([`Decoded::stopped_at`]).
    pub fn decode_stream(&mut self, s: &Stream) -> Result<Decoded, PixlError> {
        let filters = self.filters(&s.dict)?;
        filter::decode(&s.raw, &filters)
    }

    /// A stream's fully decoded bytes; refused by `source` when an image
    /// codec is in the chain.
    pub fn stream_bytes(&mut self, s: &Stream) -> Result<Vec<u8>, PixlError> {
        let d = self.decode_stream(s)?;
        match d.stopped_at {
            None => Ok(d.data),
            Some(f) => Err(bad(format!(
                "the stream uses {}, which is not a data filter",
                f.filter
            ))),
        }
    }

    // ── Pages ────────────────────────────────────────────────────────────────

    /// Every page in order, with inherited attributes.
    pub fn pages(&mut self) -> Result<Vec<Page>, PixlError> {
        let root = self.root()?;
        let pages = self
            .get_key(&root, "Pages")?
            .ok_or_else(|| bad("the catalog has no /Pages"))?;
        let mut walk = Walk::default();
        let root_ref = root.get("Pages").cloned().unwrap_or(Object::Null);
        self.walk_pages(&root_ref, pages, &Inherited::default(), 0, &mut walk)?;
        Ok(walk.pages)
    }

    fn walk_pages(
        &mut self,
        from: &Object,
        node: Object,
        inherited: &Inherited,
        depth: usize,
        walk: &mut Walk,
    ) -> Result<(), PixlError> {
        if depth > MAX_TREE_DEPTH {
            return Err(bad("the page tree is nested deeper than 64 levels"));
        }
        if let Object::Ref(r) = from
            && !walk.seen.insert(r.num)
        {
            return Err(bad("the page tree loops"));
        }
        let Object::Dict(d) = node else {
            return Ok(());
        };
        let mut inh = inherited.clone();
        if let Some(v) = d.get("Resources") {
            inh.resources = self.resources(v, walk)?;
        }
        if let Some(v) = d.get("MediaBox") {
            inh.media = self.rectangle(v)?;
        }
        if let Some(v) = d.get("CropBox") {
            inh.crop = self.rectangle(v)?;
        }
        if let Some(v) = d.get("Rotate") {
            inh.rotate = self.resolve(v)?.int().unwrap_or(0);
        }
        let kids = self.get_key(&d, "Kids")?;
        let is_node = d.get("Type").and_then(Object::name) == Some("Pages") || kids.is_some();
        if is_node {
            let Some(Object::Array(kids)) = kids else {
                return Ok(());
            };
            for k in kids {
                if walk.pages.len() >= MAX_PAGES {
                    return Err(bad(format!("more than {MAX_PAGES} pages")));
                }
                let n = self.resolve(&k)?;
                self.walk_pages(&k, n, &inh, depth + 1, walk)?;
            }
            return Ok(());
        }
        let media = inh.media.unwrap_or([0.0, 0.0, 612.0, 792.0]);
        let user_unit = match self.get_key(&d, "UserUnit")? {
            Some(o) => o.num().filter(|u| u.is_finite() && *u > 0.0).unwrap_or(1.0),
            None => 1.0,
        };
        walk.pages.push(Page {
            dict: d,
            media_box: media,
            crop_box: inh.crop.unwrap_or(media),
            rotate: inh.rotate.rem_euclid(360) as i32 / 90 * 90,
            resources: inh.resources,
            user_unit,
        });
        Ok(())
    }

    /// The `/Resources` a node states, resolved once however many name it.
    fn resources(&mut self, v: &Object, walk: &mut Walk) -> Result<Arc<Dict>, PixlError> {
        let num = match v {
            Object::Ref(r) => Some(r.num),
            _ => None,
        };
        if let Some(d) = num.and_then(|n| walk.resources.get(&n)) {
            return Ok(d.clone());
        }
        let d = Arc::new(match self.resolve(v)? {
            Object::Dict(d) => d,
            _ => Dict::default(),
        });
        if let Some(n) = num {
            walk.resources.insert(n, d.clone());
        }
        Ok(d)
    }

    /// A box as `[x0, y0, x1, y1]`, normalised.
    fn rectangle(&mut self, o: &Object) -> Result<Option<[f64; 4]>, PixlError> {
        let v = self.numbers(o)?;
        Ok((v.len() >= 4).then(|| {
            [
                v[0].min(v[2]),
                v[1].min(v[3]),
                v[0].max(v[2]),
                v[1].max(v[3]),
            ]
        }))
    }

    /// The page's content: its `/Contents` streams decoded and joined.
    pub fn page_content(&mut self, page: &Page) -> Result<Vec<u8>, PixlError> {
        let Some(c) = self.get_key(&page.dict, "Contents")? else {
            return Ok(Vec::new());
        };
        let list = match c {
            Object::Array(a) => a,
            other => vec![other],
        };
        let mut out = Vec::new();
        for item in list.iter().take(65_536) {
            if let Object::Stream(s) = self.resolve(item)? {
                out.extend(self.stream_bytes(&s)?);
                out.push(b'\n');
                if out.len() > filter::MAX_DECODED {
                    return Err(bad(
                        "a page's content is larger than the decoded-stream cap",
                    ));
                }
            }
        }
        Ok(out)
    }
}

/// The attributes pages inherit, as the nearest ancestor states them.
#[derive(Debug, Clone, Default)]
struct Inherited {
    resources: Arc<Dict>,
    media: Option<[f64; 4]>,
    crop: Option<[f64; 4]>,
    rotate: i64,
}

/// What a walk of the page tree has seen.
#[derive(Default)]
struct Walk {
    seen: HashSet<u32>,
    /// Resource dictionaries by object number.
    resources: HashMap<u32, Arc<Dict>>,
    pages: Vec<Page>,
}

fn find(hay: &[u8], needle: &[u8], from: usize, to: usize) -> Option<usize> {
    let to = to.min(hay.len());
    if needle.is_empty() || from >= to || to - from < needle.len() {
        return None;
    }
    hay[from..to]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

fn rfind(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if hay.len() < needle.len() {
        return None;
    }
    (from..=hay.len() - needle.len())
        .rev()
        .find(|&i| &hay[i..i + needle.len()] == needle)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A file of a catalog (object 1) and `bodies` (objects 2 on), with no
    /// cross reference: it is read by scanning.
    pub(crate) fn built(bodies: &[&[u8]]) -> Vec<u8> {
        let mut out = b"%PDF-1.7\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n".to_vec();
        for (i, body) in bodies.iter().enumerate() {
            out.extend(format!("{} 0 obj", i + 2).bytes());
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        }
        out.extend_from_slice(b"trailer<</Root 1 0 R>>\n");
        out
    }

    fn stream(dict: &str, data: &str) -> Vec<u8> {
        format!("<<{dict}/Length {}>>stream\n{data}\nendstream", data.len()).into_bytes()
    }

    /// An object stream that holds `value` as object 9.
    fn holding(value: u32) -> Vec<u8> {
        stream("/Type/ObjStm/N 1/First 4", &format!("9 0 {value}"))
    }

    #[test]
    fn a_repair_lets_the_later_definition_win() -> Result<(), PixlError> {
        let bytes = built(&[&holding(1), &holding(2), &holding(3), &holding(4)]);
        // The order the objects are walked in once differed from run to run.
        for _ in 0..16 {
            let mut f = PdfFile::open(&bytes)?;
            assert!(f.repaired);
            assert_eq!(f.get(9)?, Object::Int(4));
        }
        // An object written after the stream that held it stays.
        let mut bytes = built(&[&holding(1)]);
        bytes.extend_from_slice(b"9 0 obj 7 endobj\n");
        assert_eq!(PdfFile::open(&bytes)?.get(9)?, Object::Int(7));
        Ok(())
    }

    #[test]
    fn streams_that_share_their_bytes_are_bounded() -> Result<(), PixlError> {
        // With no /Length, a stream ends before the next object.
        let open: &[u8] = b"<<>>stream\n";
        let mut bytes = built(&[open; 100]);
        bytes.extend_from_slice(b"500 0 obj<<>>stream\nab\nendstream\n");
        let mut f = PdfFile::open(&bytes)?;
        assert!(f.get(2).is_err());
        assert!(matches!(f.get(500)?, Object::Stream(s) if &s.raw[..] == b"ab"));
        // A /Length that reaches the one `endstream` from every object.
        let head = |n: usize, len: usize| format!("{n} 0 obj<</Length {len:9}>>stream\n");
        let (count, each) = (1000, head(1000, 0).len());
        let mut bytes = built(&[]);
        for i in 0..count {
            let rest = (count - i - 1) * each + 40_000;
            bytes.extend(head(1000 + i, rest).bytes());
        }
        bytes.extend(std::iter::repeat_n(b'x', 40_000));
        bytes.extend_from_slice(b"\nendstream\n");
        let mut f = PdfFile::open(&bytes)?;
        let held: usize = (1000..2000)
            .filter_map(|n| match f.get(n) {
                Ok(Object::Stream(s)) => Some(s.raw.len()),
                _ => None,
            })
            .sum();
        assert!(held <= STREAM_WORK * bytes.len() + STREAM_SPARE, "{held}");
        Ok(())
    }

    #[test]
    fn an_object_stream_offsets_increase() -> Result<(), PixlError> {
        let same = stream("/Type/ObjStm/N 2/First 8", "8 0 9 0 [1 2 3]");
        let mut f = PdfFile::open(&built(&[&same]))?;
        assert!(f.load_objstm(2).is_err());
        let two = stream("/Type/ObjStm/N 2/First 8", "8 0 9 2 5 6");
        let mut f = PdfFile::open(&built(&[&two]))?;
        assert_eq!((f.get(8)?, f.get(9)?), (Object::Int(5), Object::Int(6)));
        Ok(())
    }

    /// A file read through a cross-reference stream: a catalog, and the stream
    /// with `extra` in its dictionary and `index` as its `/Index`.
    fn with_xref_stream(extra: &str, index: &str) -> Vec<u8> {
        let mut out = b"%PDF-1.7\n".to_vec();
        let catalog = out.len() as u16;
        out.extend_from_slice(b"1 0 obj<</Type/Catalog>>endobj\n");
        let at = out.len();
        let mut data = vec![0, 0, 0, 1];
        data.extend(catalog.to_be_bytes());
        data.extend([1, 0, 9]);
        out.extend(
            format!(
                "2 0 obj<</Type/XRef/W[1 2 0]/Size 3/Root 1 0 R{extra}{index}/Length {}>>stream\n",
                data.len()
            )
            .bytes(),
        );
        out.extend(data);
        out.extend(format!("\nendstream endobj\nstartxref\n{at}\n%%EOF").bytes());
        out
    }

    #[test]
    fn a_cross_reference_stream_names_no_object_past_the_cap() -> Result<(), PixlError> {
        assert!(!PdfFile::open(&with_xref_stream("", "/Index[0 3]"))?.repaired);
        let past = with_xref_stream("", "/Index[0 2 4000000 1]");
        assert!(PdfFile::open(&past)?.repaired);
        Ok(())
    }

    #[test]
    fn an_encrypted_file_is_named_so() {
        // The catalog lies in a stream that only the key would open.
        let hidden = b"%PDF-1.7\n2 0 obj<</Type/XRef/Root 9 0 R/Encrypt<<>>>>endobj\n";
        let read = with_xref_stream("/Encrypt<<>>", "/Index[0 3]");
        for bytes in [&hidden[..], &read] {
            let e = PdfFile::open(bytes).err().map(|e| e.to_string());
            assert!(
                e.as_deref().is_some_and(|e| e.contains("encrypted")),
                "{e:?}"
            );
        }
    }

    /// A hybrid file: the table has the catalog, its `/XRefStm` an object the
    /// table does not list.
    #[test]
    fn a_hybrid_file_reads_both_tables() -> Result<(), PixlError> {
        let mut out = b"%PDF-1.7\n".to_vec();
        let catalog = out.len();
        out.extend_from_slice(b"1 0 obj<</Type/Catalog>>endobj\n");
        let hidden = out.len() as u16;
        out.extend_from_slice(b"3 0 obj 42 endobj\n");
        let stream_at = out.len();
        out.extend_from_slice(b"2 0 obj<</Type/XRef/W[1 2 0]/Size 4/Index[3 1]/Length 3>>stream\n");
        out.push(1);
        out.extend(hidden.to_be_bytes());
        out.extend_from_slice(b"\nendstream endobj\n");
        let table = out.len();
        out.extend(
            format!(
                "xref\n0 2\n0000000000 65535 f \n{catalog:010} 00000 n \ntrailer<</Root 1 0 R/XRefStm {stream_at}>>\nstartxref\n{table}\n%%EOF"
            )
            .bytes(),
        );
        let mut f = PdfFile::open(&out)?;
        assert!(!f.repaired);
        assert_eq!(f.get(3)?, Object::Int(42));
        Ok(())
    }

    #[test]
    fn pages_share_the_resources_they_inherit() -> Result<(), PixlError> {
        let leaf: &[u8] = b"<</Type/Page>>";
        let own: &[u8] = b"<</Type/Page/Resources 6 0 R/Rotate 90>>";
        let tree: &[u8] =
            b"<</Type/Pages/Kids[3 0 R 4 0 R 5 0 R 7 0 R]/Resources<</X 1>>/MediaBox[0 0 10 20]>>";
        let bytes = built(&[tree, leaf, leaf, own, b"<</Y 2>>", own]);
        let pages = PdfFile::open(&bytes)?.pages()?;
        assert!(Arc::ptr_eq(&pages[0].resources, &pages[1].resources));
        assert!(Arc::ptr_eq(&pages[2].resources, &pages[3].resources));
        assert_eq!(pages[2].resources.get("Y"), Some(&Object::Int(2)));
        assert_eq!(pages[2].media_box, [0.0, 0.0, 10.0, 20.0]);
        assert_eq!((pages[0].rotate, pages[2].rotate), (0, 90));
        Ok(())
    }
}
