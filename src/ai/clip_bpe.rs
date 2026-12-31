//! CLIP's byte-level BPE tokenizer, as SAM 3's text encoder is fed
//! (`sam3/model/tokenizer_ve.py`, facebookresearch/sam3 at
//! `2345a4ad109ac29c569da749c91d84f10dc08c40`, from OpenAI's CLIP): the
//! merges file `bpe_simple_vocab_16e6.txt.gz` (the caller's, beside the
//! model), 49 408 tokens, `<start_of_text>` 49 406 and `<end_of_text>`
//! 49 407, zero-padded to the context length.
//!
//! Cleaning is SAM 3's `lower`: HTML entities unescaped twice, the ends
//! trimmed, every run of whitespace one space, lower case. Upstream also runs
//! `ftfy.fix_text`, which repairs mojibake (text decoded with the wrong
//! codec); PIXL takes Rust's `&str`, already valid UTF-8, and does not
//! repair it, so a prompt with mojibake in it tokenizes as written. Prompts
//! are short noun phrases ("red car"), where the two agree.

use std::collections::HashMap;
use std::io::Read;

use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::error::PixlError;

/// The vocabulary and merges, loaded once per file.
#[derive(Debug, Clone)]
pub struct ClipBpe {
    encoder: HashMap<String, i64>,
    ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    pub sot: i64,
    pub eot: i64,
}

/// The merge lines CLIP keeps: `merges[1 .. 49152 − 256 − 2 + 1]`.
const MERGES: usize = 49152 - 256 - 2;

/// The most bytes read of a merges file, gzipped or not. CLIP's is about
/// 1.4 MB gzipped and a few MB as text, and it ships beside a third-party
/// model, so a gzip bomb stops here and not when memory runs out.
const MAX_BPE_BYTES: u64 = 32 << 20;

/// All of `r`, unless it holds more than [`MAX_BPE_BYTES`]: then `None`.
fn read_capped(r: impl Read) -> std::io::Result<Option<Vec<u8>>> {
    let mut out = Vec::new();
    r.take(MAX_BPE_BYTES + 1).read_to_end(&mut out)?;
    Ok((out.len() as u64 <= MAX_BPE_BYTES).then_some(out))
}

fn too_big(field: &str) -> PixlError {
    PixlError::invalid(
        field,
        format!("holds more than {MAX_BPE_BYTES} bytes, which no merges file of CLIP's does"),
    )
}

/// GPT-2's reversible byte → printable character map, and its characters
/// in the map's own order (printable bytes first), which is the
/// vocabulary's.
fn bytes_to_unicode() -> ([char; 256], Vec<char>) {
    let mut bs: Vec<u32> = (u32::from(b'!')..=u32::from(b'~'))
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = [' '; 256];
    let mut order = Vec::with_capacity(256);
    for (b, c) in bs.iter().zip(cs) {
        let c = char::from_u32(c).unwrap_or(' ');
        out[*b as usize] = c;
        order.push(c);
    }
    (out, order)
}

impl ClipBpe {
    /// From the gzipped merges file's bytes.
    pub fn from_gz(gz: &[u8], field: &str) -> Result<ClipBpe, PixlError> {
        let broken = |e: &dyn std::fmt::Display| {
            PixlError::invalid(field, format!("not a gzipped BPE merges file: {e}"))
        };
        let bytes = read_capped(flate2::read::GzDecoder::new(gz))
            .map_err(|e| broken(&e))?
            .ok_or_else(|| too_big(field))?;
        let text = String::from_utf8(bytes).map_err(|e| broken(&e))?;
        let lines: Vec<&str> = text.split('\n').collect();
        if lines.len() < MERGES + 1 {
            return Err(PixlError::invalid(
                field,
                format!(
                    "holds {} lines; CLIP's merges file has at least {}",
                    lines.len(),
                    MERGES + 1
                ),
            ));
        }
        // Each merge line is two symbols; any other line is refused by its
        // number (1-based, as an editor shows it), never read as a merge
        // with an empty half.
        let merges: Vec<(String, String)> = lines[1..=MERGES]
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let mut it = l.split_whitespace();
                match (it.next(), it.next(), it.next()) {
                    (Some(a), Some(b), None) => Ok((a.to_string(), b.to_string())),
                    _ => Err(PixlError::invalid(
                        field,
                        format!("line {} is not a merge (two symbols): `{l}`", i + 2),
                    )),
                }
            })
            .collect::<Result<_, _>>()?;
        let (byte_encoder, order) = bytes_to_unicode();
        let mut vocab: Vec<String> = order.iter().map(|c| c.to_string()).collect();
        vocab.extend(order.iter().map(|c| format!("{c}</w>")));
        vocab.extend(merges.iter().map(|(a, b)| format!("{a}{b}")));
        vocab.push("<start_of_text>".to_string());
        vocab.push("<end_of_text>".to_string());
        let encoder: HashMap<String, i64> = vocab
            .into_iter()
            .enumerate()
            .map(|(i, t)| (t, i as i64))
            .collect();
        let ranks = merges
            .into_iter()
            .enumerate()
            .map(|(i, m)| (m, i))
            .collect();
        let sot = encoder.get("<start_of_text>").copied().unwrap_or(49406);
        let eot = encoder.get("<end_of_text>").copied().unwrap_or(49407);
        Ok(ClipBpe {
            encoder,
            ranks,
            byte_encoder,
            sot,
            eot,
        })
    }

    /// From the file at `path`.
    pub fn load(path: &str, field: &str) -> Result<ClipBpe, PixlError> {
        let bytes = std::fs::File::open(path)
            .and_then(read_capped)
            .map_err(|e| PixlError::io(path, e))?
            .ok_or_else(|| too_big(field))?;
        ClipBpe::from_gz(&bytes, field)
    }

    /// SAM 3's `lower` cleaning (above).
    pub fn clean(text: &str) -> String {
        let t = unescape(&unescape(text));
        t.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
    }

    /// The pieces CLIP's pattern cuts: `'s|'t|'re|'ve|'m|'ll|'d`, a run of
    /// letters, one digit, or a run of anything else that is not
    /// whitespace (case-insensitively; the text is lower case by then).
    /// Letters are `\p{L}`, the General_Category, so a vowel sign or tone
    /// mark is "anything else", as upstream's pattern has it.
    fn pieces(text: &str) -> Vec<String> {
        let cs: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        let letter = |c: char| c.general_category_group() == GeneralCategoryGroup::Letter;
        let other = |c: char| !c.is_whitespace() && !letter(c) && !c.is_numeric();
        while i < cs.len() {
            let c = cs[i];
            if c.is_whitespace() {
                i += 1;
                continue;
            }
            if c == '\'' {
                let rest: String = cs[i + 1..cs.len().min(i + 3)].iter().collect();
                let hit = ["re", "ve", "ll"]
                    .iter()
                    .find(|s| rest.starts_with(*s))
                    .map(|s| s.len())
                    .or_else(|| {
                        rest.chars()
                            .next()
                            .filter(|c| matches!(c, 's' | 't' | 'm' | 'd'))
                            .map(|_| 1)
                    });
                if let Some(n) = hit {
                    out.push(cs[i..=i + n].iter().collect());
                    i += n + 1;
                    continue;
                }
            }
            let start = i;
            if letter(c) {
                while i < cs.len() && letter(cs[i]) {
                    i += 1;
                }
            } else if c.is_numeric() {
                i += 1;
            } else {
                while i < cs.len() && other(cs[i]) {
                    i += 1;
                }
                if i == start {
                    i += 1;
                }
            }
            out.push(cs[start..i].iter().collect());
        }
        out
    }

    /// One piece, merged by rank; the last symbol carries `</w>`.
    fn bpe(&self, piece: &str) -> Vec<String> {
        let chars: Vec<char> = piece.chars().collect();
        let Some((last, head)) = chars.split_last() else {
            return Vec::new();
        };
        let mut word: Vec<String> = head.iter().map(|c| c.to_string()).collect();
        word.push(format!("{last}</w>"));
        while word.len() > 1 {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.ranks.get(&(word[i].clone(), word[i + 1].clone()))
                    && best.is_none_or(|(br, _)| r < br)
                {
                    best = Some((r, i));
                }
            }
            let Some((r, _)) = best else {
                break;
            };
            // Merge every occurrence of that pair, left to right.
            let mut merged = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len()
                    && self
                        .ranks
                        .get(&(word[i].clone(), word[i + 1].clone()))
                        .is_some_and(|&x| x == r)
                {
                    merged.push(format!("{}{}", word[i], word[i + 1]));
                    i += 2;
                } else {
                    merged.push(word[i].clone());
                    i += 1;
                }
            }
            word = merged;
        }
        word
    }

    /// The tokens of `text`, without the start and end markers. A symbol the
    /// vocabulary lacks (none can, for a merges file CLIP's) is refused.
    pub fn encode(&self, text: &str) -> Result<Vec<i64>, PixlError> {
        let mut out = Vec::new();
        for piece in ClipBpe::pieces(&ClipBpe::clean(text)) {
            let mapped: String = piece
                .bytes()
                .map(|b| self.byte_encoder[b as usize])
                .collect();
            for sym in self.bpe(&mapped) {
                match self.encoder.get(&sym) {
                    Some(&id) => out.push(id),
                    None => {
                        return Err(PixlError::invalid(
                            "prompt.text",
                            format!("`{sym}` is not in the tokenizer's vocabulary"),
                        ));
                    }
                }
            }
        }
        Ok(out)
    }

    /// `[sot] + encode(text) + [eot]`, zero-padded to `context`: what SAM
    /// 3's text encoder takes. A prompt that does not fit is refused by
    /// `prompt.text`, never cut (upstream cuts it, keeping the first tokens).
    pub fn tokens(&self, text: &str, context: usize) -> Result<Vec<i64>, PixlError> {
        let mut t = vec![self.sot];
        t.extend(self.encode(text)?);
        t.push(self.eot);
        if t.len() > context {
            return Err(PixlError::invalid(
                "prompt.text",
                format!(
                    "is {} tokens with the start and end markers; the text encoder takes {context} — shorten the phrase",
                    t.len()
                ),
            ));
        }
        t.resize(context, 0);
        Ok(t)
    }
}

/// Python's `html.unescape` for the entities a prompt carries: the five
/// named ones, `&nbsp;`, and numeric references.
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest.find(';').filter(|&e| e <= 10);
        let decoded = end.and_then(|e| {
            let ent = &rest[1..e];
            let c = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                _ => ent
                    .strip_prefix("#x")
                    .or_else(|| ent.strip_prefix("#X"))
                    .and_then(|h| u32::from_str_radix(h, 16).ok())
                    .or_else(|| ent.strip_prefix('#').and_then(|d| d.parse().ok()))
                    .and_then(char::from_u32),
            };
            c.map(|c| (c, e))
        });
        match decoded {
            Some((c, e)) => {
                out.push(c);
                rest = &rest[e + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SAM 3's own tokenizer (Python, at the commit above) on twelve prompts,
    /// held in `tests/models/sam3_tokens.json`; the merges file comes from
    /// `tests/models/fetch.sh`.
    #[test]
    fn the_tokens_are_sam3s() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/models");
        let bpe = ClipBpe::load(
            &dir.join("bpe_simple_vocab_16e6.txt.gz").to_string_lossy(),
            "bpe",
        )
        .expect("bpe_simple_vocab_16e6.txt.gz: run tests/models/fetch.sh");
        assert_eq!((bpe.sot, bpe.eot), (49406, 49407));
        let cases: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("sam3_tokens.json")).unwrap()).unwrap();
        for c in cases.as_array().unwrap() {
            let text = c["text"].as_str().unwrap();
            let want: Vec<i64> = c["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            if want.last() == Some(&bpe.eot) && !want.contains(&0) {
                // Upstream cut this one to 32; PIXL refuses it, and its
                // tokens are upstream's up to the cut.
                assert!(
                    matches!(bpe.tokens(text, 32), Err(PixlError::InvalidRequest { ref field, .. }) if field == "prompt.text"),
                    "{text:?}"
                );
                let whole = bpe.tokens(text, 256).unwrap();
                assert_eq!(&whole[..31], &want[..31], "{text:?}");
                continue;
            }
            assert_eq!(bpe.tokens(text, 32).unwrap(), want, "{text:?}");
        }
    }

    #[test]
    fn marks_are_not_letters_as_in_clips_pattern() {
        // The Unicode General_Category of each: Devanagari क त ब are Lo, the
        // vowel signs ि ा are Mc; Thai ก is Lo, ี and ่ are Mn.
        for (text, want) in [
            ("किताब", &["क", "ि", "त", "ा", "ब"][..]),
            ("กี่", &["ก", "ี่"]),
            ("dog's 12", &["dog", "'s", "1", "2"]),
        ] {
            assert_eq!(ClipBpe::pieces(text), want, "{text}");
        }
    }

    #[test]
    fn a_gzip_bomb_is_refused_by_the_field() {
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::copy(&mut std::io::repeat(b'a').take(MAX_BPE_BYTES + 1), &mut gz).unwrap();
        let bomb = gz.finish().unwrap();
        match ClipBpe::from_gz(&bomb, "tokenizer") {
            Err(PixlError::InvalidRequest { field, detail }) => {
                assert_eq!(field, "tokenizer");
                assert!(detail.contains("more than"), "{detail}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn unescape_takes_entities_twice_as_upstream_does() {
        assert_eq!(ClipBpe::clean("  Dog &amp;amp;  Cat "), "dog & cat");
        assert_eq!(unescape("&#65;&#x42;&lt;&bogus;"), "AB<&bogus;");
    }
}
