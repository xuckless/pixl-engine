//! Where a word may be broken: Liang's algorithm over the caller's patterns
//! (F. M. Liang, "Word Hy-phen-a-tion by Com-put-er", 1983). The patterns are
//! a language's and carry their own licence, so the engine ships none: TeX's
//! `hyph-*.pat.txt` and `hyph-*.hyp.txt` are read as they are.
//!
//! [`Hyphenator::hyphenate`] puts soft hyphens (U+00AD) into a text before it
//! is shaped. Layout breaks a line at one when it helps, and shows the font's
//! hyphen there.

use std::collections::HashMap;

use crate::error::PixlError;

const SOFT_HYPHEN: char = '\u{ad}';

/// One language's patterns.
#[derive(Debug, Clone, PartialEq)]
pub struct Hyphenator {
    /// Letters (`.` is a word's edge) to the value before each and after the
    /// last.
    patterns: HashMap<String, Vec<u8>>,
    /// Words whose breaks are stated: the letters before each.
    exceptions: HashMap<String, Vec<usize>>,
    /// The letters of the longest pattern.
    longest: usize,
}

/// `c` in lower case where that is one character, as patterns are written.
fn lower(c: char) -> char {
    let mut l = c.to_lowercase();
    match (l.next(), l.next()) {
        (Some(one), None) => one,
        _ => c,
    }
}

/// The zero-width joiner and non-joiner: inside a word, not letters of it.
fn is_joiner(c: char) -> bool {
    matches!(c, '\u{200c}' | '\u{200d}')
}

/// What a word is written with: letters, the combining marks on them (a
/// virama is not alphabetic) and joiners.
fn is_letter(c: char) -> bool {
    c.is_alphabetic() || is_joiner(c) || unicode_bidi::bidi_class(c) == unicode_bidi::BidiClass::NSM
}

/// The entries of a pattern file: apart by white space, `%` to the line's end
/// a comment.
fn entries(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .map(|l| l.split('%').next().unwrap_or_default())
        .flat_map(str::split_whitespace)
}

impl Hyphenator {
    /// Read `patterns` (`.ach4 a1b2c`: digits between letters, odd to allow a
    /// break and even to forbid one, the highest wins) and `exceptions`
    /// (`ta-ble`: broken there and nowhere else; may be empty). Refused by
    /// `patterns` or `exceptions`, naming the entry.
    pub fn parse(patterns: &str, exceptions: &str) -> Result<Hyphenator, PixlError> {
        let mut read = HashMap::new();
        let mut longest = 0;
        for entry in entries(patterns) {
            let (mut letters, mut values) = (String::new(), vec![0u8]);
            for c in entry.chars() {
                match (c.to_digit(10), values.last_mut()) {
                    (Some(d), Some(last)) => *last = d as u8,
                    _ if c == '.' || is_letter(c) || matches!(c, '\'' | '\u{2019}' | '-') => {
                        letters.push(lower(c));
                        values.push(0);
                    }
                    _ => {
                        return Err(PixlError::invalid(
                            "patterns",
                            format!("{entry:?} holds {c:?}: a pattern is letters, digits and ."),
                        ));
                    }
                }
            }
            longest = longest.max(values.len() - 1);
            read.insert(letters, values);
        }
        if read.is_empty() {
            return Err(PixlError::invalid("patterns", "holds no pattern"));
        }
        let mut stated = HashMap::new();
        for entry in entries(exceptions) {
            let (mut letters, mut breaks, mut count) = (String::new(), Vec::new(), 0);
            for c in entry.chars() {
                if c == '-' {
                    breaks.push(count);
                } else if is_letter(c) {
                    letters.push(lower(c));
                    count += 1;
                } else {
                    return Err(PixlError::invalid(
                        "exceptions",
                        format!("{entry:?} holds {c:?}: an exception is letters and hyphens"),
                    ));
                }
            }
            stated.insert(letters, breaks);
        }
        Ok(Hyphenator {
            patterns: read,
            exceptions: stated,
            longest,
        })
    }

    /// How many letters come before each break of `word`, letters only.
    fn breaks(&self, word: &[char]) -> Vec<usize> {
        let letters: Vec<char> = word.iter().copied().map(lower).collect();
        if let Some(stated) = self.exceptions.get(&letters.iter().collect::<String>()) {
            return stated.clone();
        }
        let edged: Vec<char> = std::iter::once('.')
            .chain(letters)
            .chain(std::iter::once('.'))
            .collect();
        let mut best = vec![0u8; edged.len() + 1];
        let mut key = String::new();
        for from in 0..edged.len() {
            key.clear();
            for c in edged[from..].iter().take(self.longest) {
                key.push(*c);
                let values = self.patterns.get(&key).into_iter().flatten();
                for (b, v) in best[from..].iter_mut().zip(values) {
                    *b = (*b).max(*v);
                }
            }
        }
        (1..word.len()).filter(|k| best[k + 1] % 2 == 1).collect()
    }

    /// `text` with a soft hyphen at every break of every word that leaves at
    /// least `before` letters ahead of it and `after` behind (each at least 1,
    /// joiners not counted).
    /// A word is a run of letters and their marks and joiners; one that already holds a soft hyphen is
    /// left as it is.
    pub fn hyphenate(&self, text: &str, before: usize, after: usize) -> String {
        let (before, after) = (before.max(1), after.max(1));
        let mut out = String::with_capacity(text.len() + text.len() / 4);
        let in_word = |c: char| is_letter(c) || c == SOFT_HYPHEN;
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            let word = in_word(first);
            let end = rest
                .find(|c: char| in_word(c) != word)
                .unwrap_or(rest.len());
            let (run, left) = rest.split_at(end);
            rest = left;
            if !word || run.contains(SOFT_HYPHEN) {
                out.push_str(run);
                continue;
            }
            let letters: Vec<char> = run.chars().collect();
            let breaks = self.breaks(&letters);
            let all = letters.iter().filter(|c| !is_joiner(**c)).count();
            let mut ahead = 0;
            for (i, c) in letters.iter().enumerate() {
                if ahead >= before && ahead + after <= all && breaks.contains(&i) {
                    out.push(SOFT_HYPHEN);
                }
                out.push(*c);
                ahead += usize::from(!is_joiner(*c));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worked example of Liang's thesis and of The TeXbook, appendix H.
    #[test]
    fn the_texbook_breaks_hyphenation() {
        let patterns = "hy3ph he2n hena4 hen5at 1na n2at 1tio 2io % a comment";
        let h = Hyphenator::parse(patterns, "ta-ble").unwrap();
        assert_eq!(h.hyphenate("Hyphenation", 2, 3), "Hy\u{ad}phen\u{ad}ation");
        assert_eq!(
            h.hyphenate("a table, tables", 2, 3),
            "a ta\u{ad}ble, tables"
        );
        assert_eq!(h.hyphenate("table", 2, 4), "table");
    }

    /// TeX's Indic patterns hold viramas, which are not letters: the word is
    /// whole around them and its joiners do not count.
    #[test]
    fn a_virama_is_inside_its_word() {
        // Break after a virama.
        let h = Hyphenator::parse("\u{94d}1", "").unwrap();
        let word = "\u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940}";
        assert_eq!(
            h.hyphenate(word, 1, 1),
            "\u{939}\u{93f}\u{928}\u{94d}\u{ad}\u{926}\u{940}"
        );
        let joined = "\u{928}\u{94d}\u{200d}\u{926}";
        let h = Hyphenator::parse("\u{200d}1", "").unwrap();
        // Two letters and marks ahead, one behind: the joiner is not a third.
        assert_eq!(h.hyphenate(joined, 3, 1), joined);
        assert_eq!(
            h.hyphenate(joined, 2, 1),
            "\u{928}\u{94d}\u{200d}\u{ad}\u{926}"
        );
        assert!(Hyphenator::parse("2\u{94d}2 1\u{200c}", "\u{928}\u{94d}-\u{926}").is_ok());
    }
}
