//! A pure PDF reader (ISO 32000-1): objects, cross references, filters, the
//! page tree, content-stream tokens and functions. No graph types and no
//! panics on untrusted bytes: every offset, length and index is checked,
//! nesting and counts are capped, and a damaged file is refused by `source`
//! (or repaired by scanning, reported through [`PdfFile::repaired`]). What
//! the graph makes of a page is `crate::graph::lower::pdf`; the supported
//! subset is `docs/engine/import.md`.

pub mod ccitt;
pub mod cipher;
pub mod cmap;
pub mod crypt;
pub mod file;
pub mod filter;
pub mod function;
pub mod huffman;
pub mod jbig2;
pub mod jpx;
pub mod mq;
pub mod object;
pub mod type1;

/// The parsers a fuzzer reaches without a PDF around them.
#[cfg(fuzzing)]
pub mod fuzz {
    pub use super::type1::fuzz as type1;

    /// The first bytes state the page's size and where the globals end.
    pub fn jbig2(data: &[u8]) {
        let [w, h, split, rest @ ..] = data else {
            return;
        };
        let (globals, data) = rest.split_at(usize::from(*split).min(rest.len()));
        let _ = super::jbig2::decode(globals, data, usize::from(*w) * 8, usize::from(*h) * 8);
    }

    pub fn jpx(data: &[u8]) {
        let _ = super::jpx::decode(data, &|w, h| w.saturating_mul(h) <= 1 << 22);
    }

    /// The map, then its first codes over its own bytes; the bytes as a
    /// `/ToUnicode` map too.
    pub fn cmap(data: &[u8]) {
        let _ = super::cmap::to_unicode(data);
        if let Ok(map) = super::cmap::CMap::parse(data, None, &Default::default()) {
            let mut at = 0;
            while at < data.len().min(1 << 12) {
                at += map.first(&data[at..]).0.max(1);
            }
        }
    }
}

pub use file::{Page, PdfFile};
pub use object::{Dict, Lexer, Object, Stream, Token};
