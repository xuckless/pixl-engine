//! CMaps (ISO 32000-1 §9.7.5): how a composite font's string splits into codes
//! and which character of its collection (CID) each is. The two identity ones
//! and those a file embeds; the other predefined ones are tables a file only
//! names, and are refused by name.

use std::collections::HashMap;

use super::object::{Lexer, Object, Token};

/// The most codes and ranges one CMap may map.
const MAX_ENTRIES: usize = 1 << 20;
/// The most ranges of code lengths (real ones state a handful): every code of
/// a string is matched against them one by one.
const MAX_SPACES: usize = 256;
/// The longest code.
const MAX_BYTES: usize = 4;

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
}

fn value(code: &[u8]) -> u32 {
    code.iter().fold(0, |v, b| v << 8 | u32::from(*b))
}

impl CMap {
    /// The predefined CMap `name`; the error names one that is not read.
    pub fn named(name: &str) -> Result<CMap, String> {
        let vertical = match name {
            "Identity-H" => false,
            "Identity-V" => true,
            _ => {
                return Err(format!(
                    "the CMap `{name}` (of the predefined ones only the identity ones are read)"
                ));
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
        })
    }

    /// The CMap file `data`, over `base` when it extends one.
    pub fn parse(data: &[u8], base: Option<CMap>) -> Result<CMap, String> {
        let mut out = base.unwrap_or(CMap {
            vertical: false,
            spaces: Vec::new(),
            runs: Vec::new(),
            single: HashMap::new(),
        });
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
                ("usecmap", [.., Object::Name(name)]) if out.spaces.is_empty() => {
                    out = CMap::named(name)?;
                }
                ("def", [.., Object::Name(name), mode]) if name == "WMode" => {
                    out.vertical = mode.int() == Some(1);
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
        out.runs.sort_by_key(|r| (r.bytes, r.first));
        Ok(out)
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
        let code = value(&s[..bytes]);
        if let Some(cid) = self.single.get(&(bytes, code)) {
            return (bytes, *cid);
        }
        let after = self
            .runs
            .partition_point(|r| (r.bytes, r.first) <= (bytes, code));
        let run = after.checked_sub(1).map(|k| self.runs[k]);
        let run = run.filter(|r| r.bytes == bytes && code <= r.last);
        (
            bytes,
            run.map_or(0, |r| r.cid.saturating_add(code - r.first)),
        )
    }
}

fn number(o: &Object) -> Result<u32, String> {
    o.int()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| "a CMap with a damaged number".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cmap_of_one_and_two_byte_codes() -> Result<(), String> {
        let text = b"/WMode 1 def
            2 begincodespacerange <00> <80> <8140> <9FFC> endcodespacerange
            2 begincidrange <20> <7E> 1 <8140> <817E> 633 endcidrange
            1 begincidchar <80> 97 endcidchar";
        let map = CMap::parse(text, None)?;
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
        let block = "1 begincodespacerange <00> <FF> endcodespacerange ";
        assert!(CMap::parse(block.repeat(MAX_SPACES).as_bytes(), None).is_ok());
        assert!(CMap::parse(block.repeat(MAX_SPACES + 1).as_bytes(), None).is_err());
    }
}
