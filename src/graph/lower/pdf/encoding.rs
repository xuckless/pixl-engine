//! Codes, glyph names and characters: PDF's predefined simple encodings
//! (ISO 32000-1 Annex D).

/// The glyph names of the predefined encodings, with their characters.
#[rustfmt::skip]
const NAMES: &[(&str, char)] = &[
    ("space", '\u{20}'), ("exclam", '\u{21}'), ("quotedbl", '\u{22}'), ("numbersign", '\u{23}'),
    ("dollar", '\u{24}'), ("percent", '\u{25}'), ("ampersand", '\u{26}'),
    ("quotesingle", '\u{27}'), ("parenleft", '\u{28}'), ("parenright", '\u{29}'),
    ("asterisk", '\u{2A}'), ("plus", '\u{2B}'), ("comma", '\u{2C}'), ("hyphen", '\u{2D}'),
    ("period", '\u{2E}'), ("slash", '\u{2F}'), ("zero", '\u{30}'), ("one", '\u{31}'),
    ("two", '\u{32}'), ("three", '\u{33}'), ("four", '\u{34}'), ("five", '\u{35}'),
    ("six", '\u{36}'), ("seven", '\u{37}'), ("eight", '\u{38}'), ("nine", '\u{39}'),
    ("colon", '\u{3A}'), ("semicolon", '\u{3B}'), ("less", '\u{3C}'), ("equal", '\u{3D}'),
    ("greater", '\u{3E}'), ("question", '\u{3F}'), ("at", '\u{40}'), ("bracketleft", '\u{5B}'),
    ("backslash", '\u{5C}'), ("bracketright", '\u{5D}'), ("asciicircum", '\u{5E}'),
    ("underscore", '\u{5F}'), ("grave", '\u{60}'), ("braceleft", '\u{7B}'), ("bar", '\u{7C}'),
    ("braceright", '\u{7D}'), ("asciitilde", '\u{7E}'), ("exclamdown", '\u{A1}'),
    ("cent", '\u{A2}'), ("sterling", '\u{A3}'), ("currency", '\u{A4}'), ("yen", '\u{A5}'),
    ("brokenbar", '\u{A6}'), ("section", '\u{A7}'), ("dieresis", '\u{A8}'),
    ("copyright", '\u{A9}'), ("ordfeminine", '\u{AA}'), ("guillemotleft", '\u{AB}'),
    ("logicalnot", '\u{AC}'), ("registered", '\u{AE}'), ("macron", '\u{AF}'),
    ("degree", '\u{B0}'), ("plusminus", '\u{B1}'), ("twosuperior", '\u{B2}'),
    ("threesuperior", '\u{B3}'), ("acute", '\u{B4}'), ("mu", '\u{B5}'), ("paragraph", '\u{B6}'),
    ("periodcentered", '\u{B7}'), ("cedilla", '\u{B8}'), ("onesuperior", '\u{B9}'),
    ("ordmasculine", '\u{BA}'), ("guillemotright", '\u{BB}'), ("onequarter", '\u{BC}'),
    ("onehalf", '\u{BD}'), ("threequarters", '\u{BE}'), ("questiondown", '\u{BF}'),
    ("Agrave", '\u{C0}'), ("Aacute", '\u{C1}'), ("Acircumflex", '\u{C2}'), ("Atilde", '\u{C3}'),
    ("Adieresis", '\u{C4}'), ("Aring", '\u{C5}'), ("AE", '\u{C6}'), ("Ccedilla", '\u{C7}'),
    ("Egrave", '\u{C8}'), ("Eacute", '\u{C9}'), ("Ecircumflex", '\u{CA}'),
    ("Edieresis", '\u{CB}'), ("Igrave", '\u{CC}'), ("Iacute", '\u{CD}'),
    ("Icircumflex", '\u{CE}'), ("Idieresis", '\u{CF}'), ("Eth", '\u{D0}'), ("Ntilde", '\u{D1}'),
    ("Ograve", '\u{D2}'), ("Oacute", '\u{D3}'), ("Ocircumflex", '\u{D4}'), ("Otilde", '\u{D5}'),
    ("Odieresis", '\u{D6}'), ("multiply", '\u{D7}'), ("Oslash", '\u{D8}'), ("Ugrave", '\u{D9}'),
    ("Uacute", '\u{DA}'), ("Ucircumflex", '\u{DB}'), ("Udieresis", '\u{DC}'),
    ("Yacute", '\u{DD}'), ("Thorn", '\u{DE}'), ("germandbls", '\u{DF}'), ("agrave", '\u{E0}'),
    ("aacute", '\u{E1}'), ("acircumflex", '\u{E2}'), ("atilde", '\u{E3}'),
    ("adieresis", '\u{E4}'), ("aring", '\u{E5}'), ("ae", '\u{E6}'), ("ccedilla", '\u{E7}'),
    ("egrave", '\u{E8}'), ("eacute", '\u{E9}'), ("ecircumflex", '\u{EA}'),
    ("edieresis", '\u{EB}'), ("igrave", '\u{EC}'), ("iacute", '\u{ED}'),
    ("icircumflex", '\u{EE}'), ("idieresis", '\u{EF}'), ("eth", '\u{F0}'), ("ntilde", '\u{F1}'),
    ("ograve", '\u{F2}'), ("oacute", '\u{F3}'), ("ocircumflex", '\u{F4}'), ("otilde", '\u{F5}'),
    ("odieresis", '\u{F6}'), ("divide", '\u{F7}'), ("oslash", '\u{F8}'), ("ugrave", '\u{F9}'),
    ("uacute", '\u{FA}'), ("ucircumflex", '\u{FB}'), ("udieresis", '\u{FC}'),
    ("yacute", '\u{FD}'), ("thorn", '\u{FE}'), ("ydieresis", '\u{FF}'), ("minus", '\u{2212}'),
    ("bullet", '\u{2022}'), ("endash", '\u{2013}'), ("emdash", '\u{2014}'),
    ("quoteleft", '\u{2018}'), ("quoteright", '\u{2019}'), ("quotesinglbase", '\u{201A}'),
    ("quotedblleft", '\u{201C}'), ("quotedblright", '\u{201D}'), ("quotedblbase", '\u{201E}'),
    ("dagger", '\u{2020}'), ("daggerdbl", '\u{2021}'), ("ellipsis", '\u{2026}'),
    ("perthousand", '\u{2030}'), ("guilsinglleft", '\u{2039}'), ("guilsinglright", '\u{203A}'),
    ("fraction", '\u{2044}'), ("Euro", '\u{20AC}'), ("trademark", '\u{2122}'),
    ("florin", '\u{192}'), ("fi", '\u{FB01}'), ("fl", '\u{FB02}'), ("dotlessi", '\u{131}'),
    ("Lslash", '\u{141}'), ("lslash", '\u{142}'), ("OE", '\u{152}'), ("oe", '\u{153}'),
    ("Scaron", '\u{160}'), ("scaron", '\u{161}'), ("Ydieresis", '\u{178}'),
    ("Zcaron", '\u{17D}'), ("zcaron", '\u{17E}'), ("circumflex", '\u{2C6}'),
    ("caron", '\u{2C7}'), ("breve", '\u{2D8}'), ("dotaccent", '\u{2D9}'), ("ring", '\u{2DA}'),
    ("ogonek", '\u{2DB}'), ("tilde", '\u{2DC}'), ("hungarumlaut", '\u{2DD}'),
    ("notequal", '\u{2260}'), ("infinity", '\u{221E}'), ("lessequal", '\u{2264}'),
    ("greaterequal", '\u{2265}'), ("partialdiff", '\u{2202}'), ("summation", '\u{2211}'),
    ("product", '\u{220F}'), ("pi", '\u{3C0}'), ("integral", '\u{222B}'), ("Omega", '\u{3A9}'),
    ("radical", '\u{221A}'), ("approxequal", '\u{2248}'), ("Delta", '\u{394}'),
    ("lozenge", '\u{25CA}'),
];

/// Where StandardEncoding is not ASCII.
#[rustfmt::skip]
const STANDARD: &[(u8, &str)] = &[
    (0x27, "quoteright"), (0x60, "quoteleft"), (0xA1, "exclamdown"), (0xA2, "cent"),
    (0xA3, "sterling"), (0xA4, "fraction"), (0xA5, "yen"), (0xA6, "florin"), (0xA7, "section"),
    (0xA8, "currency"), (0xA9, "quotesingle"), (0xAA, "quotedblleft"), (0xAB, "guillemotleft"),
    (0xAC, "guilsinglleft"), (0xAD, "guilsinglright"), (0xAE, "fi"), (0xAF, "fl"),
    (0xB1, "endash"), (0xB2, "dagger"), (0xB3, "daggerdbl"), (0xB4, "periodcentered"),
    (0xB6, "paragraph"), (0xB7, "bullet"), (0xB8, "quotesinglbase"), (0xB9, "quotedblbase"),
    (0xBA, "quotedblright"), (0xBB, "guillemotright"), (0xBC, "ellipsis"), (0xBD, "perthousand"),
    (0xBF, "questiondown"), (0xC1, "grave"), (0xC2, "acute"), (0xC3, "circumflex"),
    (0xC4, "tilde"), (0xC5, "macron"), (0xC6, "breve"), (0xC7, "dotaccent"), (0xC8, "dieresis"),
    (0xCA, "ring"), (0xCB, "cedilla"), (0xCD, "hungarumlaut"), (0xCE, "ogonek"), (0xCF, "caron"),
    (0xD0, "emdash"), (0xE1, "AE"), (0xE3, "ordfeminine"), (0xE8, "Lslash"), (0xE9, "Oslash"),
    (0xEA, "OE"), (0xEB, "ordmasculine"), (0xF1, "ae"), (0xF5, "dotlessi"), (0xF8, "lslash"),
    (0xF9, "oslash"), (0xFA, "oe"), (0xFB, "germandbls"),
];

/// MacRomanEncoding from 0x80 on; an empty name is no glyph.
#[rustfmt::skip]
const MAC: [&str; 128] = [
    "Adieresis", "Aring", "Ccedilla", "Eacute", "Ntilde", "Odieresis", "Udieresis", "aacute",
    "agrave", "acircumflex", "adieresis", "atilde", "aring", "ccedilla", "eacute", "egrave",
    "ecircumflex", "edieresis", "iacute", "igrave", "icircumflex", "idieresis", "ntilde",
    "oacute", "ograve", "ocircumflex", "odieresis", "otilde", "uacute", "ugrave", "ucircumflex",
    "udieresis", "dagger", "degree", "cent", "sterling", "section", "bullet", "paragraph",
    "germandbls", "registered", "copyright", "trademark", "acute", "dieresis", "notequal", "AE",
    "Oslash", "infinity", "plusminus", "lessequal", "greaterequal", "yen", "mu", "partialdiff",
    "summation", "product", "pi", "integral", "ordfeminine", "ordmasculine", "Omega", "ae",
    "oslash", "questiondown", "exclamdown", "logicalnot", "radical", "florin", "approxequal",
    "Delta", "guillemotleft", "guillemotright", "ellipsis", "space", "Agrave", "Atilde",
    "Otilde", "OE", "oe", "endash", "emdash", "quotedblleft", "quotedblright", "quoteleft",
    "quoteright", "divide", "lozenge", "ydieresis", "Ydieresis", "fraction", "currency",
    "guilsinglleft", "guilsinglright", "fi", "fl", "daggerdbl", "periodcentered",
    "quotesinglbase", "quotedblbase", "perthousand", "Acircumflex", "Ecircumflex", "Aacute",
    "Edieresis", "Egrave", "Iacute", "Icircumflex", "Idieresis", "Igrave", "Oacute",
    "Ocircumflex", "", "Ograve", "Uacute", "Ucircumflex", "Ugrave", "dotlessi", "circumflex",
    "tilde", "macron", "breve", "dotaccent", "ring", "cedilla", "hungarumlaut", "ogonek",
    "caron",
];

/// A predefined encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Base {
    Standard,
    Mac,
    WinAnsi,
}

impl Base {
    pub(super) fn named(name: &str) -> Option<Base> {
        match name {
            "StandardEncoding" => Some(Base::Standard),
            "MacRomanEncoding" => Some(Base::Mac),
            "WinAnsiEncoding" => Some(Base::WinAnsi),
            _ => None,
        }
    }

    /// The glyph name at `code`.
    pub(super) fn name(self, code: u8) -> Option<&'static str> {
        let own = match self {
            Base::Standard => STANDARD.iter().find(|(c, _)| *c == code).map(|(_, n)| *n),
            Base::Mac if code >= 0x80 => Some(MAC[usize::from(code) - 0x80]),
            Base::WinAnsi if code >= 0x80 => return winansi(code).and_then(name_of),
            Base::Mac | Base::WinAnsi => None,
        };
        own.filter(|n| !n.is_empty())
            .or_else(|| name_of(char::from(code)).filter(|_| (0x20..0x7F).contains(&code)))
    }
}

/// The glyph name of `c`, when it is one of the predefined encodings'.
fn name_of(c: char) -> Option<&'static str> {
    const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    if let Some(at) = LETTERS.find(c) {
        return Some(&LETTERS[at..at + 1]);
    }
    NAMES.iter().find(|(_, u)| *u == c).map(|(n, _)| *n)
}

/// Windows code page 1252 to Unicode (the 0x80..0x9F block differs from
/// Latin-1).
fn winansi(code: u8) -> Option<char> {
    const HIGH: [u32; 32] = [
        0x20AC, 0x2022, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160,
        0x2039, 0x0152, 0x2022, 0x017D, 0x2022, 0x2022, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022,
        0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x2022, 0x017E, 0x0178,
    ];
    match code {
        0x80..=0x9F => char::from_u32(HIGH[usize::from(code) - 0x80]),
        // A space that does not break, and a soft hyphen, are drawn as plain ones.
        0xA0 => Some(' '),
        0xAD => Some('-'),
        _ => Some(char::from(code)),
    }
}

/// The character a glyph is named for: `uniXXXX`, `uXXXX..`, a single letter
/// or one of the predefined encodings' names, any `.suffix` left out.
pub(super) fn character(name: &str) -> Option<char> {
    let name = name.split('.').next().filter(|n| !n.is_empty())?;
    let hex = |h: &str| u32::from_str_radix(h, 16).ok().and_then(char::from_u32);
    let is_hex = |h: &&str| h.bytes().all(|b| b.is_ascii_hexdigit());
    if let Some(h) = name
        .strip_prefix("uni")
        .filter(|h| h.len() == 4)
        .filter(is_hex)
    {
        return hex(h);
    }
    let long = |h: &&str| (4..=6).contains(&h.len());
    if let Some(h) = name.strip_prefix('u').filter(long).filter(is_hex) {
        return hex(h);
    }
    let mut chars = name.chars();
    if let (Some(c), None) = (chars.next(), chars.next())
        && c.is_ascii_alphabetic()
    {
        return Some(c);
    }
    NAMES.iter().find(|(n, _)| *n == name).map(|(_, c)| *c)
}

/// PDFDocEncoding (ISO 32000-2, table D.2) where it is not Latin-1: the bytes
/// from 0x18 and from 0x80. U+FFFD is a byte it leaves undefined.
const DOC_LOW: &str = "\u{2D8}\u{2C7}\u{2C6}\u{2D9}\u{2DD}\u{2DB}\u{2DA}\u{2DC}";
const DOC_HIGH: &str = "\u{2022}\u{2020}\u{2021}\u{2026}\u{2014}\u{2013}\u{192}\u{2044}\
\u{2039}\u{203A}\u{2212}\u{2030}\u{201E}\u{201C}\u{201D}\u{2018}\u{2019}\u{201A}\u{2122}\
\u{FB01}\u{FB02}\u{141}\u{152}\u{160}\u{178}\u{17D}\u{131}\u{142}\u{153}\u{161}\u{17E}\
\u{FFFD}\u{20AC}";

/// A text string (§7.9.2.2): UTF-16BE or UTF-8 by its mark, else
/// PDFDocEncoding.
pub(super) fn text_string(bytes: &[u8]) -> String {
    match bytes {
        [0xFE, 0xFF, rest @ ..] => {
            let units = rest.as_chunks::<2>().0.iter();
            char::decode_utf16(units.map(|p| u16::from_be_bytes(*p)))
                .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
                .collect()
        }
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        _ => {
            let of = |b: u8| {
                let special = match b {
                    0x18..=0x1F => DOC_LOW.chars().nth(usize::from(b - 0x18)),
                    0x80..=0xA0 => DOC_HIGH.chars().nth(usize::from(b - 0x80)),
                    0x7F | 0xAD => Some(char::REPLACEMENT_CHARACTER),
                    _ => None,
                };
                special.unwrap_or(char::from(b))
            };
            bytes.iter().map(|b| of(*b)).collect()
        }
    }
}
