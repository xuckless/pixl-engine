//! CMaps (ISO 32000-1 §9.7.5): how a composite font's string splits into codes
//! and which character of its collection (CID) each is. The two identity ones,
//! those a file embeds and those the caller gives by name: the data of the other
//! predefined ones (ISO 32000-2 table 116) is not in the crate, so one neither
//! the file nor the caller holds is refused by name. Also the `/ToUnicode` maps
//! (§9.10.3) and the Unicode encodings the `Uni*` CMaps' codes are written in.

use std::collections::{BTreeMap, HashMap};

use super::object::{Lexer, Object, Token};

/// The most codes and ranges one CMap may map.
const MAX_ENTRIES: usize = 1 << 20;
/// The most ranges of code lengths (real ones state a handful): every code of
/// a string is matched against them one by one.
const MAX_SPACES: usize = 256;
/// The longest code.
const MAX_BYTES: usize = 4;
/// The most CMaps that may stand under one another (`usecmap`).
const MAX_UNDER: usize = 8;

/// Codes of one length whose every byte lies between two.
#[derive(Debug, Clone, PartialEq)]
struct Space {
    low: Vec<u8>,
    high: Vec<u8>,
}

/// Codes of `bytes` bytes from `first` to `last`, counting up from `cid`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Run {
    bytes: usize,
    first: u32,
    last: u32,
    cid: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CMap {
    /// Text runs down the page.
    pub vertical: bool,
    spaces: Vec<Space>,
    /// By length and first code.
    runs: Vec<Run>,
    /// Single codes, by length and code.
    single: HashMap<(usize, u32), u32>,
    /// The CMap this one extends: it answers for the codes this one does not.
    under: Option<Box<CMap>>,
}

/// The number a code's bytes write.
pub(crate) fn value(code: &[u8]) -> u32 {
    code.iter().fold(0, |v, b| v << 8 | u32::from(*b))
}

impl CMap {
    /// The CMap `name`: an identity one, else the file `files` holds under it.
    /// The error names one that neither has.
    pub fn named(name: &str, files: &BTreeMap<String, Vec<u8>>) -> Result<CMap, String> {
        CMap::find(name, files, 0)
    }

    /// `named`, `deep` CMaps above it.
    fn find(name: &str, files: &BTreeMap<String, Vec<u8>>, deep: usize) -> Result<CMap, String> {
        let vertical = match name {
            "Identity-H" => false,
            "Identity-V" => true,
            _ => {
                let Some(data) = files.get(name) else {
                    return Err(format!(
                        "the CMap `{name}` (its data is not in PIXL: state its file in `cmaps`)"
                    ));
                };
                if deep >= MAX_UNDER {
                    return Err(format!("the CMap `{name}`, extended more than 8 deep"));
                }
                return CMap::read(data, None, files, deep)
                    .map_err(|why| format!("the CMap `{name}`: {why}"));
            }
        };
        Ok(CMap {
            vertical,
            spaces: vec![Space {
                low: vec![0; 2],
                high: vec![0xFF; 2],
            }],
            runs: vec![Run {
                bytes: 2,
                first: 0,
                last: 0xFFFF,
                cid: 0,
            }],
            single: HashMap::new(),
            under: None,
        })
    }

    /// The CMap file `data`, over `base` when it extends one; `files` holds
    /// those it may name in `usecmap`.
    pub fn parse(
        data: &[u8],
        base: Option<CMap>,
        files: &BTreeMap<String, Vec<u8>>,
    ) -> Result<CMap, String> {
        CMap::read(data, base, files, 0)
    }

    fn read(
        data: &[u8],
        base: Option<CMap>,
        files: &BTreeMap<String, Vec<u8>>,
        deep: usize,
    ) -> Result<CMap, String> {
        let mut out = CMap {
            vertical: false,
            spaces: Vec::new(),
            runs: Vec::new(),
            single: HashMap::new(),
            under: None,
        };
        if let Some(base) = base {
            out.over(base);
        }
        // `/WMode` wins over what the CMap under this one says, wherever in the
        // file it stands.
        let mut wmode = None;
        let mut lexer = Lexer::new(data, 0);
        let mut held: Vec<Object> = Vec::new();
        let damaged = |_| "a damaged CMap".to_string();
        while let Some(token) = lexer.token(false, 0).map_err(damaged)? {
            let word = match token {
                Token::Operand(o) => {
                    held.push(o);
                    if held.len() > MAX_ENTRIES {
                        return Err("a CMap of too many entries".into());
                    }
                    continue;
                }
                Token::Keyword(w) => w,
            };
            match (word.as_str(), held.as_slice()) {
                ("usecmap", [.., Object::Name(name)]) if out.under.is_none() => {
                    out.over(CMap::find(name, files, deep + 1)?);
                }
                ("def", [.., Object::Name(name), mode]) if name == "WMode" => {
                    wmode = Some(mode.int() == Some(1));
                }
                ("endcodespacerange", pairs) => {
                    for pair in pairs.as_chunks::<2>().0 {
                        let [Object::Str(low), Object::Str(high)] = pair else {
                            return Err("a CMap with a damaged range of codes".into());
                        };
                        if low.len() != high.len() || !(1..=MAX_BYTES).contains(&low.len()) {
                            return Err("a CMap with a damaged range of codes".into());
                        }
                        out.spaces.push(Space {
                            low: low.clone(),
                            high: high.clone(),
                        });
                    }
                }
                ("endcidrange", runs) => {
                    for run in runs.as_chunks::<3>().0 {
                        let [Object::Str(first), Object::Str(last), cid] = run else {
                            return Err("a CMap with a damaged range of characters".into());
                        };
                        out.runs.push(Run {
                            bytes: first.len(),
                            first: value(first),
                            last: value(last),
                            cid: number(cid)?,
                        });
                    }
                }
                ("endcidchar", singles) => {
                    for one in singles.as_chunks::<2>().0 {
                        let [Object::Str(code), cid] = one else {
                            return Err("a CMap with a damaged character".into());
                        };
                        out.single.insert((code.len(), value(code)), number(cid)?);
                    }
                }
                _ => {}
            }
            held.clear();
            if out.spaces.len() > MAX_SPACES || out.runs.len() + out.single.len() > MAX_ENTRIES {
                return Err("a CMap of too many entries".into());
            }
        }
        if out.spaces.is_empty() {
            return Err("a CMap that states no codes".into());
        }
        out.vertical = wmode.unwrap_or(out.vertical);
        out.runs.sort_by_key(|r| (r.bytes, r.first));
        Ok(out)
    }

    /// Extend `under`: its codes and direction, until this one says otherwise.
    fn over(&mut self, under: CMap) {
        self.vertical = under.vertical;
        self.spaces.extend(under.spaces.iter().cloned());
        self.under = Some(Box::new(under));
    }

    /// The CID of the code of `bytes` bytes, from this CMap or those under it.
    fn cid(&self, bytes: usize, code: u32) -> Option<u32> {
        if let Some(cid) = self.single.get(&(bytes, code)) {
            return Some(*cid);
        }
        let after = self
            .runs
            .partition_point(|r| (r.bytes, r.first) <= (bytes, code));
        let run = after.checked_sub(1).map(|k| self.runs[k]);
        run.filter(|r| r.bytes == bytes && code <= r.last)
            .map(|r| r.cid.saturating_add(code - r.first))
            .or_else(|| self.under.as_ref()?.cid(bytes, code))
    }

    /// The first code of `s`, which is not empty: how many bytes it takes and
    /// its CID, 0 when it has none.
    pub fn first(&self, s: &[u8]) -> (usize, u32) {
        let within = |space: &&Space| {
            s.len() >= space.low.len()
                && s.iter()
                    .zip(space.low.iter().zip(&space.high))
                    .all(|(b, (low, high))| (low..=high).contains(&b))
        };
        let Some(space) = self.spaces.iter().find(within) else {
            let shortest = self.spaces.iter().map(|s| s.low.len()).min().unwrap_or(1);
            return (shortest.min(s.len()), 0);
        };
        let bytes = space.low.len();
        (bytes, self.cid(bytes, value(&s[..bytes])).unwrap_or(0))
    }
}

fn number(o: &Object) -> Result<u32, String> {
    o.int()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| "a CMap with a damaged number".into())
}

/// The encoding a `Uni*` CMap's codes are written in: they are Unicode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Utf {
    U8,
    /// UCS-2 and UTF-16, big endian.
    U16,
    U32,
}

impl Utf {
    /// The encoding of the predefined CMap `name`, if its codes are Unicode.
    pub fn of_cmap(name: &str) -> Option<Utf> {
        let of = [
            ("-UCS2-", Utf::U16),
            ("-UTF16-", Utf::U16),
            ("-UTF8-", Utf::U8),
            ("-UTF32-", Utf::U32),
        ];
        let of = of.iter().find(|(part, _)| name.contains(part))?.1;
        name.starts_with("Uni").then_some(of)
    }

    /// The first character of one code's bytes.
    pub fn character(self, code: &[u8]) -> Option<char> {
        match self {
            Utf::U8 => std::str::from_utf8(code).ok()?.chars().next(),
            Utf::U16 => {
                let units = code.as_chunks::<2>().0.iter();
                let units = units.map(|p| u16::from_be_bytes(*p));
                char::decode_utf16(units).next()?.ok()
            }
            Utf::U32 => char::from_u32(value(code)),
        }
    }
}

/// A `/ToUnicode` map, by length and code: the codes that are one character.
/// One that is several (a ligature) is left out, as no one glyph is named.
pub fn to_unicode(data: &[u8]) -> Result<HashMap<(usize, u32), char>, String> {
    let mut out = HashMap::new();
    let mut lexer = Lexer::new(data, 0);
    let mut held: Vec<Object> = Vec::new();
    let damaged = |_| "a damaged /ToUnicode map".to_string();
    // The UTF-16 a destination string holds.
    let units = |o: &Object| match o {
        Object::Str(s) => Some(
            s.as_chunks::<2>()
                .0
                .iter()
                .map(|p| u16::from_be_bytes(*p))
                .collect::<Vec<u16>>(),
        ),
        _ => None,
    };
    let one = |units: Vec<u16>| {
        let mut all = char::decode_utf16(units);
        match (all.next(), all.next()) {
            (Some(Ok(c)), None) => Some(c),
            _ => None,
        }
    };
    let mut left = MAX_ENTRIES;
    while let Some(token) = lexer.token(false, 0).map_err(damaged)? {
        let word = match token {
            Token::Operand(o) => {
                held.push(o);
                if held.len() > MAX_ENTRIES {
                    return Err("a /ToUnicode map of too many entries".into());
                }
                continue;
            }
            Token::Keyword(w) => w,
        };
        match word.as_str() {
            "endbfchar" => {
                for [code, to] in held.as_chunks::<2>().0 {
                    let (Object::Str(code), Some(to)) = (code, units(to)) else {
                        return Err("a damaged /ToUnicode map".into());
                    };
                    left = left
                        .checked_sub(1)
                        .ok_or("a /ToUnicode map of too many entries")?;
                    if let Some(c) = one(to) {
                        out.insert((code.len(), value(code)), c);
                    }
                }
            }
            "endbfrange" => {
                for [low, high, to] in held.as_chunks::<3>().0 {
                    let (Object::Str(low), Object::Str(high)) = (low, high) else {
                        return Err("a damaged /ToUnicode map".into());
                    };
                    let (first, last) = (value(low), value(high));
                    let count = last.checked_sub(first).filter(|n| *n <= 0xFFFF);
                    let count = count.ok_or("a /ToUnicode range of over 65536 codes")? + 1;
                    left = left
                        .checked_sub(count as usize)
                        .ok_or("a /ToUnicode map of too many entries")?;
                    let start = units(to);
                    for k in 0..count {
                        // An array states each; a string counts up in its last unit.
                        let to = match (to, &start) {
                            (Object::Array(each), _) => each.get(k as usize).and_then(units),
                            (_, Some(start)) => {
                                let mut next = start.clone();
                                if let Some(end) = next.last_mut() {
                                    *end = end.wrapping_add(k as u16);
                                }
                                Some(next)
                            }
                            _ => None,
                        };
                        if let Some(c) = to.and_then(one) {
                            out.insert((low.len(), first + k), c);
                        }
                    }
                }
            }
            _ => {}
        }
        held.clear();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cmap_of_one_and_two_byte_codes() -> Result<(), String> {
        let none = BTreeMap::new();
        let text = b"/WMode 1 def
            2 begincodespacerange <00> <80> <8140> <9FFC> endcodespacerange
            2 begincidrange <20> <7E> 1 <8140> <817E> 633 endcidrange
            1 begincidchar <80> 97 endcidchar";
        let map = CMap::parse(text, None, &none)?;
        assert!(map.vertical);
        assert_eq!(map.first(b"!!"), (1, 2));
        assert_eq!(map.first(&[0x81, 0x42, 0x20]), (2, 635));
        assert_eq!(map.first(&[0x80]), (1, 97));
        // In no range of codes: the shortest code, and no character.
        assert_eq!(map.first(&[0xFF, 0x20]), (1, 0));
        Ok(())
    }

    #[test]
    fn a_cmap_of_too_many_ranges_is_refused() {
        let none = BTreeMap::new();
        let block = "1 begincodespacerange <00> <FF> endcodespacerange ";
        assert!(CMap::parse(block.repeat(MAX_SPACES).as_bytes(), None, &none).is_ok());
        assert!(CMap::parse(block.repeat(MAX_SPACES + 1).as_bytes(), None, &none).is_err());
    }

    /// A vertical CMap over a horizontal one: its own characters win, over a
    /// range of the other's too, and the rest are the other's.
    #[test]
    fn a_named_cmap_extends_another_by_name() -> Result<(), String> {
        let across = b"1 begincodespacerange <0000> <FFFF> endcodespacerange
            1 begincidrange <0100> <01FF> 500 endcidrange";
        let down = b"/Across usecmap /WMode 1 def
            1 begincidrange <0110> <0111> 900 endcidrange";
        let files = BTreeMap::from([
            ("Across".to_string(), across.to_vec()),
            ("Down".to_string(), down.to_vec()),
            ("Loop".to_string(), b"/Loop usecmap".to_vec()),
        ]);
        let map = CMap::named("Down", &files)?;
        assert!(map.vertical);
        for (code, cid) in [(0x0100, 500), (0x0111, 901), (0x0112, 518), (0x0200, 0)] {
            assert_eq!(map.first(&u16::to_be_bytes(code)), (2, cid), "{code:04x}");
        }
        assert!(!CMap::named("Across", &files)?.vertical);
        for name in ["Loop", "Absent"] {
            let why = CMap::named(name, &files).err().unwrap_or_default();
            assert!(why.contains(name), "{why}");
        }
        Ok(())
    }

    #[test]
    fn unicode_is_read_from_a_to_unicode_map_and_from_uni_codes() -> Result<(), String> {
        let map = to_unicode(
            b"1 beginbfchar <01> <00660069> endbfchar
            2 beginbfrange <0010> <0012> <0041> <0020> <0021> [<D840DC00> <0062>] endbfrange",
        )?;
        for (key, c) in [
            ((1, 1), None),
            ((2, 0x10), Some('A')),
            ((2, 0x12), Some('C')),
            ((2, 0x20), Some('\u{20000}')),
            ((2, 0x21), Some('b')),
        ] {
            assert_eq!(map.get(&key).copied(), c, "{key:?}");
        }
        for (name, code, c) in [
            ("UniJIS-UTF16-H", &[0xD8, 0x40, 0xDC, 0x00][..], '\u{20000}'),
            ("UniGB-UCS2-V", &[0x4E, 0x2D], '中'),
            ("UniKS-UTF8-H", &[0xED, 0x95, 0x9C], '한'),
            ("UniCNS-UTF32-H", &[0, 0, 0x4E, 0x2D], '中'),
        ] {
            assert_eq!(
                Utf::of_cmap(name).and_then(|u| u.character(code)),
                Some(c),
                "{name}"
            );
        }
        assert_eq!(Utf::of_cmap("90ms-RKSJ-H"), None);
        Ok(())
    }
}
