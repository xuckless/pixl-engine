//! The standard security handler (ISO 32000-2 §7.6), revisions 2 to 6: the
//! file key from the password the caller states, and what it opens. What the
//! file permits is reported, never enforced.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256, Sha384, Sha512};

use super::cipher::{Aes, rc4};
use super::object::{Dict, ObjId, Object};
use crate::error::PixlError;

/// Which of the file's two passwords opened it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PdfAccess {
    User,
    Owner,
}

/// What a file's `/P` lets a reader do. PIXL reports it and enforces nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PdfPermission {
    Print,
    Modify,
    Copy,
    Annotate,
    FillForms,
    Accessibility,
    Assemble,
    PrintHighQuality,
}

/// Each permission's bit of `/P`, counted from 1 (table 22).
const PERMISSIONS: [(u32, PdfPermission); 8] = [
    (3, PdfPermission::Print),
    (4, PdfPermission::Modify),
    (5, PdfPermission::Copy),
    (6, PdfPermission::Annotate),
    (9, PdfPermission::FillForms),
    (10, PdfPermission::Accessibility),
    (11, PdfPermission::Assemble),
    (12, PdfPermission::PrintHighQuality),
];

/// How an encrypted file was opened.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PdfEncryption {
    /// The standard handler's revision, 2 to 6.
    pub revision: u8,
    /// The password that opened it (the owner's, where both are the same).
    pub opened_as: PdfAccess,
    /// What `/P` permits.
    pub permits: Vec<PdfPermission>,
}

/// What fills a password to 32 bytes (algorithm 2).
const PAD: [u8; 32] = [
    0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08,
    0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80, 0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A,
];

/// PDFDocEncoding from 0x80 to 0x9E (annex D); 0xA0 is the euro sign, and the
/// rest above 0xA0 is Latin-1.
pub const PDF_DOC_HIGH: [char; 31] = [
    '\u{2022}', '\u{2020}', '\u{2021}', '\u{2026}', '\u{2014}', '\u{2013}', '\u{192}', '\u{2044}',
    '\u{2039}', '\u{203a}', '\u{2212}', '\u{2030}', '\u{201e}', '\u{201c}', '\u{201d}', '\u{2018}',
    '\u{2019}', '\u{201a}', '\u{2122}', '\u{fb01}', '\u{fb02}', '\u{141}', '\u{152}', '\u{160}',
    '\u{178}', '\u{17d}', '\u{131}', '\u{142}', '\u{153}', '\u{161}', '\u{17e}',
];

fn bad(msg: impl Into<String>) -> PixlError {
    PixlError::invalid("source", format!("PDF encryption: {}", msg.into()))
}

fn wrong() -> PixlError {
    PixlError::invalid(
        "password",
        "it is neither the file's user password nor its owner password",
    )
}

/// How one crypt filter seals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// `Identity`: not sealed.
    Clear,
    Rc4,
    Aes128,
    Aes256,
}

/// An opened file's keys.
pub struct Security {
    key: Vec<u8>,
    strings: Method,
    streams: Method,
    /// The crypt filters a stream may name.
    filters: HashMap<String, Method>,
    /// Whether metadata streams are sealed too.
    metadata: bool,
    /// The `/Encrypt` object, whose own strings are never sealed.
    pub own: Option<u32>,
    pub report: PdfEncryption,
}

/// R2 to R4 read a password in PDFDocEncoding.
fn pdf_doc(password: &str) -> Result<Vec<u8>, PixlError> {
    password
        .chars()
        .map(|c| match c {
            '\0'..='\u{7f}' | '\u{a1}'..='\u{ff}' => Ok(c as u8),
            '\u{20ac}' => Ok(0xA0),
            _ => PDF_DOC_HIGH
                .iter()
                .position(|h| *h == c)
                .map(|i| 0x80 + i as u8)
                .ok_or_else(|| {
                    PixlError::invalid(
                        "password",
                        format!("{c:?} is not in PDFDocEncoding, which this file's revision reads"),
                    )
                }),
        })
        .collect()
}

fn padded(password: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    let n = password.len().min(32);
    out[..n].copy_from_slice(&password[..n]);
    out[n..].copy_from_slice(&PAD[..32 - n]);
    out
}

fn turned(key: &[u8], by: u8) -> Vec<u8> {
    key.iter().map(|k| k ^ by).collect()
}

/// What revisions 2 to 4 state about their key.
struct Old<'a> {
    revision: u8,
    /// The key's length in bytes.
    n: usize,
    o: &'a [u8],
    u: &'a [u8],
    p: u32,
    id: &'a [u8],
    metadata: bool,
}

impl Old<'_> {
    /// Algorithm 2, and then 4 or 5 to check it: the file key of the padded
    /// user password, or `None` when it is not that.
    fn user(&self, password: [u8; 32]) -> Option<Vec<u8>> {
        let mut m = password.to_vec();
        m.extend_from_slice(self.o);
        m.extend_from_slice(&self.p.to_le_bytes());
        m.extend_from_slice(self.id);
        if self.revision >= 4 && !self.metadata {
            m.extend_from_slice(&[0xFF; 4]);
        }
        let mut hash = md5::compute(&m).0;
        if self.revision >= 3 {
            for _ in 0..50 {
                hash = md5::compute(&hash[..self.n]).0;
            }
        }
        let key = hash[..self.n].to_vec();
        let right = if self.revision == 2 {
            rc4(&key, &PAD) == self.u[..32]
        } else {
            let mut x = md5::compute([&PAD[..], self.id].concat()).0.to_vec();
            for i in 0..20 {
                x = rc4(&turned(&key, i), &x);
            }
            x == self.u[..16]
        };
        right.then_some(key)
    }

    /// Algorithm 7: the owner password opens `/O`, which holds the user's.
    fn owner(&self, password: &[u8]) -> Option<Vec<u8>> {
        let mut hash = md5::compute(padded(password)).0;
        if self.revision >= 3 {
            for _ in 0..50 {
                hash = md5::compute(hash).0;
            }
        }
        let key = &hash[..self.n];
        let mut user = self.o.to_vec();
        if self.revision == 2 {
            user = rc4(key, &user);
        } else {
            for i in (0..20).rev() {
                user = rc4(&turned(key, i), &user);
            }
        }
        self.user(padded(&user))
    }
}

/// The hash of revisions 5 and 6 (algorithm 2.B).
fn hardened(revision: u8, password: &[u8], salt: &[u8], user: &[u8]) -> Vec<u8> {
    let mut k = Sha256::digest([password, salt, user].concat()).to_vec();
    if revision == 6 {
        let mut rounds = 0usize;
        loop {
            let block = [password, &k, user].concat().repeat(64);
            let mut iv = [0; 16];
            iv.copy_from_slice(&k[16..32]);
            let e = Aes::new(&k[..16]).seal(iv, &block);
            // The first 16 bytes as one number, modulo 3: 256 is 1 modulo 3.
            k = match e[..16].iter().map(|&b| u32::from(b)).sum::<u32>() % 3 {
                0 => Sha256::digest(&e).to_vec(),
                1 => Sha384::digest(&e).to_vec(),
                _ => Sha512::digest(&e).to_vec(),
            };
            rounds += 1;
            if rounds >= 64 && usize::from(e[e.len() - 1]) + 32 <= rounds {
                break;
            }
        }
    }
    k.truncate(32);
    k
}

fn string<'a>(d: &'a Dict, key: &str, least: usize) -> Result<&'a [u8], PixlError> {
    match d.get(key) {
        Some(Object::Str(s)) if s.len() >= least => Ok(s),
        _ => Err(bad(format!("/{key} is not a string of {least} bytes"))),
    }
}

fn int(d: &Dict, key: &str) -> Result<i64, PixlError> {
    d.get(key)
        .and_then(Object::int)
        .ok_or_else(|| bad(format!("/{key} is not a number")))
}

impl Security {
    /// The handler `d` states (its values, and `/CF`'s, with no references),
    /// opened with `password`; `id` is the trailer's first `/ID` string.
    pub fn open(
        d: &Dict,
        id: &[u8],
        password: &str,
        own: Option<u32>,
    ) -> Result<Security, PixlError> {
        if d.get("Filter").and_then(Object::name) != Some("Standard") {
            return Err(bad(
                "the file uses a security handler other than the standard one",
            ));
        }
        let (v, r) = (int(d, "V")?, int(d, "R")?);
        let revision = match (v, r) {
            (1 | 2, 2 | 3) | (4, 4) | (5, 5 | 6) => r as u8,
            _ => return Err(bad(format!("/V {v} with /R {r} is not read"))),
        };
        // `/P` is a signed 32-bit number, which some writers state unsigned.
        let p = int(d, "P")? as u32;
        let metadata = v < 4 || d.get("EncryptMetadata") != Some(&Object::Bool(false));

        let mut filters = HashMap::from([("Identity".to_string(), Method::Clear)]);
        let (strings, streams) = if v < 4 {
            (Method::Rc4, Method::Rc4)
        } else {
            if let Some(Object::Dict(cf)) = d.get("CF") {
                for (name, filter) in &cf.0 {
                    let cfm = filter
                        .dict()
                        .and_then(|f| f.get("CFM"))
                        .and_then(Object::name);
                    let method = match (v, cfm) {
                        (4, Some("V2")) => Method::Rc4,
                        (4, Some("AESV2")) => Method::Aes128,
                        (5, Some("AESV3")) => Method::Aes256,
                        _ => {
                            return Err(bad(format!(
                                "the crypt filter {name} has /CFM {cfm:?}, which /V {v} does not take"
                            )));
                        }
                    };
                    filters.insert(name.clone(), method);
                }
            }
            let named = |key: &str| {
                let name = d.get(key).and_then(Object::name).unwrap_or("Identity");
                filters
                    .get(name)
                    .copied()
                    .ok_or_else(|| bad(format!("/{key} names {name}, which /CF does not define")))
            };
            (named("StrF")?, named("StmF")?)
        };

        let (key, opened_as) = if revision >= 5 {
            // SASLprep is not applied: the password's UTF-8 as it is stated.
            let pw = &password.as_bytes()[..password.len().min(127)];
            let (o, u) = (string(d, "O", 48)?, string(d, "U", 48)?);
            // A hash (32 bytes), a validation salt and a key salt (8 each).
            let opens = |held: &[u8], under: &[u8], sealed: &str| -> Result<_, PixlError> {
                if hardened(revision, pw, &held[32..40], under) != held[..32] {
                    return Ok(None);
                }
                let key = hardened(revision, pw, &held[40..48], under);
                let sealed = string(d, sealed, 32)?;
                Ok(Some(Aes::new(&key).open([0; 16], &sealed[..32])))
            };
            match opens(o, &u[..48], "OE")? {
                Some(key) => (key, PdfAccess::Owner),
                None => (opens(u, &[], "UE")?.ok_or_else(wrong)?, PdfAccess::User),
            }
        } else {
            let bits = match v {
                1 => 40,
                4 => 128,
                _ => d.get("Length").and_then(Object::int).unwrap_or(40),
            };
            if !(40..=128).contains(&bits) || bits % 8 != 0 {
                return Err(bad(format!("/Length {bits} is not 40 to 128 bits")));
            }
            let old = Old {
                revision,
                n: if revision == 2 { 5 } else { bits as usize / 8 },
                o: &string(d, "O", 32)?[..32],
                u: string(d, "U", 32)?,
                p,
                id,
                metadata,
            };
            let pw = pdf_doc(password)?;
            match old.owner(&pw) {
                Some(key) => (key, PdfAccess::Owner),
                None => (old.user(padded(&pw)).ok_or_else(wrong)?, PdfAccess::User),
            }
        };

        Ok(Security {
            key,
            strings,
            streams,
            filters,
            metadata,
            own,
            report: PdfEncryption {
                revision,
                opened_as,
                permits: PERMISSIONS
                    .iter()
                    .filter(|(bit, _)| p & (1 << (bit - 1)) != 0)
                    .map(|(_, permission)| *permission)
                    .collect(),
            },
        })
    }

    /// How the stream with `dict` and these `filters` is sealed: by its own
    /// `Crypt` filter, else as the file states.
    pub fn stream_method(
        &self,
        dict: &Dict,
        filters: &[(String, Dict)],
    ) -> Result<Method, PixlError> {
        if let Some((_, parms)) = filters.iter().find(|(name, _)| name == "Crypt") {
            let name = parms
                .get("Name")
                .and_then(Object::name)
                .unwrap_or("Identity");
            return self.filters.get(name).copied().ok_or_else(|| {
                bad(format!(
                    "a stream names the crypt filter {name}, which /CF does not define"
                ))
            });
        }
        let clear = !self.metadata && dict.get("Type").and_then(Object::name) == Some("Metadata");
        Ok(if clear { Method::Clear } else { self.streams })
    }

    /// `data` of object `id`, opened (algorithms 1 and 1.A). AES data is its
    /// initialisation vector, then whole blocks, padded as PKCS #7 pads.
    pub fn open_bytes(&self, method: Method, id: ObjId, data: &[u8]) -> Vec<u8> {
        let object_key = |salt: &[u8]| {
            let mut m = self.key.clone();
            m.extend_from_slice(&id.num.to_le_bytes()[..3]);
            m.extend_from_slice(&id.r#gen.to_le_bytes());
            m.extend_from_slice(salt);
            let mut key = md5::compute(&m).0.to_vec();
            key.truncate((self.key.len() + 5).min(16));
            key
        };
        let aes = |key: &[u8]| {
            let Some((iv, body)) = data.split_first_chunk::<16>() else {
                return Vec::new();
            };
            let mut out = Aes::new(key).open(*iv, body);
            // Damaged padding is left where it is.
            if let Some(&n) = out.last()
                && (1..=16).contains(&n)
                && usize::from(n) <= out.len()
            {
                out.truncate(out.len() - usize::from(n));
            }
            out
        };
        match method {
            Method::Clear => data.to_vec(),
            Method::Rc4 => rc4(&object_key(b""), data),
            Method::Aes128 => aes(&object_key(b"sAlT")),
            Method::Aes256 => aes(&self.key),
        }
    }

    /// Open every string in `o`, which the parser nested no deeper than
    /// [`super::object::MAX_NESTING`].
    pub fn open_strings(&self, id: ObjId, o: &mut Object) {
        match o {
            Object::Str(s) => *s = self.open_bytes(self.strings, id, s),
            Object::Array(a) => a.iter_mut().for_each(|o| self.open_strings(id, o)),
            Object::Dict(d) => d.0.values_mut().for_each(|o| self.open_strings(id, o)),
            Object::Null
            | Object::Bool(_)
            | Object::Int(_)
            | Object::Real(_)
            | Object::Name(_)
            | Object::Stream(_)
            | Object::Ref(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::file::PdfFile;
    use super::*;

    const ID: [u8; 16] = [3; 16];
    const P: i32 = -44;

    /// One way a file is sealed. A password is given as it is stated and as
    /// its bytes in PDFDocEncoding.
    struct Case {
        v: u8,
        r: u8,
        bits: usize,
        method: Method,
        metadata: bool,
        user: (&'static str, &'static [u8]),
        owner: (&'static str, &'static [u8]),
    }

    fn md5_of(data: &[u8]) -> Vec<u8> {
        md5::compute(data).0.to_vec()
    }

    fn fill(password: &[u8]) -> Vec<u8> {
        [password, &PAD[..]].concat()[..32].to_vec()
    }

    /// RC4 twenty times, the key's bytes under 0 to 19 (algorithms 3 and 5).
    fn twenty(key: &[u8], data: &[u8]) -> Vec<u8> {
        (0..20u8).fold(data.to_vec(), |x, i| {
            rc4(&key.iter().map(|k| k ^ i).collect::<Vec<u8>>(), &x)
        })
    }

    /// The file key and the `/Encrypt` entries that hold it.
    fn entries(c: &Case) -> (Vec<u8>, String) {
        let hex = |b: &[u8]| b.iter().map(|b| format!("{b:02x}")).collect::<String>();
        if c.r >= 5 {
            let key = vec![7u8; 32];
            let sealed = |pw: &str, salts: [u8; 2], under: &[u8]| {
                let (check, wrap) = ([salts[0]; 8], [salts[1]; 8]);
                let mut held = hardened(c.r, pw.as_bytes(), &check, under);
                held.extend_from_slice(&check);
                held.extend_from_slice(&wrap);
                let opener = hardened(c.r, pw.as_bytes(), &wrap, under);
                (held, Aes::new(&opener).seal([0; 16], &key))
            };
            let (u, ue) = sealed(c.user.0, [1, 2], &[]);
            let (o, oe) = sealed(c.owner.0, [4, 5], &u);
            let text = format!(
                "/O<{}>/U<{}>/OE<{}>/UE<{}>",
                hex(&o),
                hex(&u),
                hex(&oe),
                hex(&ue)
            );
            return (key, text);
        }
        let n = c.bits / 8;
        let stretched = |mut h: Vec<u8>, take: usize| {
            if c.r >= 3 {
                for _ in 0..50 {
                    h = md5_of(&h[..take]);
                }
            }
            h[..n].to_vec()
        };
        // Algorithm 3: /O.
        let okey = stretched(md5_of(&fill(c.owner.1)), 16);
        let o = if c.r == 2 {
            rc4(&okey, &fill(c.user.1))
        } else {
            twenty(&okey, &fill(c.user.1))
        };
        // Algorithm 2: the file key.
        let mut m = [&fill(c.user.1)[..], &o, &P.to_le_bytes(), &ID].concat();
        if c.r >= 4 && !c.metadata {
            m.extend_from_slice(&[0xFF; 4]);
        }
        let key = stretched(md5_of(&m), n);
        // Algorithms 4 and 5: /U.
        let u = if c.r == 2 {
            rc4(&key, &PAD)
        } else {
            let mut u = twenty(&key, &md5_of(&[&PAD[..], &ID].concat()));
            u.resize(32, 0);
            u
        };
        let text = format!("/O<{}>/U<{}>", hex(&o), hex(&u));
        (key, text)
    }

    /// `data` of object `num`, sealed (algorithms 1 and 1.A).
    fn seal(c: &Case, key: &[u8], num: u32, data: &[u8]) -> Vec<u8> {
        let object_key = |salt: &[u8]| {
            let m = [key, &num.to_le_bytes()[..3], &[0, 0], salt].concat();
            md5_of(&m)[..(key.len() + 5).min(16)].to_vec()
        };
        let aes = |key: &[u8]| {
            let pad = 16 - data.len() % 16;
            let mut plain = data.to_vec();
            plain.resize(data.len() + pad, pad as u8);
            [vec![9; 16], Aes::new(key).seal([9; 16], &plain)].concat()
        };
        match c.method {
            Method::Clear => data.to_vec(),
            Method::Rc4 => rc4(&object_key(b""), data),
            Method::Aes128 => aes(&object_key(b"sAlT")),
            Method::Aes256 => aes(key),
        }
    }

    /// A file sealed as `c` states: a content stream (4), a string (5), a
    /// metadata stream (7), a stream under the `Identity` filter (8) and an
    /// object stream (9) that holds object 10. With `table` it has a cross
    /// reference (which cannot name object 10); without, it is read by
    /// scanning.
    fn file(c: &Case, table: bool) -> Vec<u8> {
        let (key, held) = entries(c);
        let stream = |num: u32, dict: &str, data: Vec<u8>| {
            let head = format!("<<{dict}/Length {}>>stream\n", data.len());
            (
                num,
                [head.into_bytes(), data, b"\nendstream".to_vec()].concat(),
            )
        };
        let text = |num: u32, s: &[u8]| {
            seal(c, &key, num, s)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        let filter = match c.method {
            Method::Clear | Method::Rc4 => "V2",
            Method::Aes128 => "AESV2",
            Method::Aes256 => "AESV3",
        };
        let named = if c.v >= 4 {
            format!("/CF<</StdCF<</CFM/{filter}>>>>/StmF/StdCF/StrF/StdCF")
        } else {
            String::new()
        };
        let metadata = if c.metadata {
            seal(c, &key, 7, b"<x/>")
        } else {
            b"<x/>".to_vec()
        };
        let objects = [
            (1, b"<</Type/Catalog/Pages 2 0 R>>".to_vec()),
            (2, b"<</Type/Pages/Kids[]/Count 0>>".to_vec()),
            stream(4, "", seal(c, &key, 4, b"0 0 20 20 re f")),
            (5, format!("<</Title<{}>>>", text(5, b"a title")).into_bytes()),
            (
                6,
                format!(
                    "<</Filter/Standard/V {}/R {}/Length {}/P {P}/EncryptMetadata {}{named}{held}>>",
                    c.v, c.r, c.bits, c.metadata
                )
                .into_bytes(),
            ),
            stream(7, "/Type/Metadata", metadata),
            stream(8, "/Filter/Crypt/DecodeParms<</Name/Identity>>", b"plain".to_vec()),
            stream(
                9,
                "/Type/ObjStm/N 1/First 5",
                seal(c, &key, 9, b"10 0 (inside)"),
            ),
        ];
        let mut out = b"%PDF-1.7\n".to_vec();
        let mut at = Vec::new();
        for (num, body) in &objects {
            at.push((*num, out.len()));
            out.extend(format!("{num} 0 obj").bytes());
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        }
        let trailer =
            "trailer<</Root 1 0 R/Encrypt 6 0 R/ID[<03030303030303030303030303030303><00>]>>\n";
        if table {
            let start = out.len();
            out.extend_from_slice(b"xref\n0 1\n0000000000 65535 f \n");
            for (num, offset) in at {
                out.extend(format!("{num} 1\n{offset:010} 00000 n \n").bytes());
            }
            out.extend_from_slice(trailer.as_bytes());
            out.extend(format!("startxref\n{start}\n%%EOF").bytes());
        } else {
            out.extend_from_slice(trailer.as_bytes());
        }
        out
    }

    fn held(f: &mut PdfFile, num: u32) -> Vec<u8> {
        match f.get(num).unwrap() {
            Object::Stream(s) => f.stream_bytes(&s).unwrap(),
            Object::Str(s) => s,
            Object::Dict(d) => match d.get("Title") {
                Some(Object::Str(s)) => s.clone(),
                other => panic!("no title: {other:?}"),
            },
            other => panic!("object {num} is {other:?}"),
        }
    }

    #[test]
    fn each_revision_opens_with_either_password_and_no_other() -> Result<(), PixlError> {
        let case = |v, r, bits, method, metadata| Case {
            v,
            r,
            bits,
            method,
            metadata,
            user: ("user", b"user"),
            owner: ("owner", b"owner"),
        };
        for c in [
            case(1, 2, 40, Method::Rc4, true),
            case(2, 3, 128, Method::Rc4, true),
            case(4, 4, 128, Method::Rc4, true),
            case(4, 4, 128, Method::Aes128, true),
            case(4, 4, 128, Method::Aes128, false),
            case(5, 5, 256, Method::Aes256, true),
            case(5, 6, 256, Method::Aes256, false),
            Case {
                user: ("", b""),
                ..case(2, 3, 56, Method::Rc4, true)
            },
            // PDFDocEncoding: a with two dots is E4, the euro sign A0.
            Case {
                user: ("p\u{e4}\u{20ac}", b"p\xe4\xa0"),
                ..case(2, 3, 128, Method::Rc4, true)
            },
        ] {
            let name = format!("V{} R{} {:?} {}", c.v, c.r, c.method, c.metadata);
            for table in [false, true] {
                let bytes = file(&c, table);
                for (password, access) in
                    [(c.user.0, PdfAccess::User), (c.owner.0, PdfAccess::Owner)]
                {
                    let mut f = PdfFile::open_with(&bytes, Some(password))?;
                    assert_eq!(f.repaired, !table, "{name}");
                    let report = f.encryption().unwrap();
                    assert_eq!((report.revision, report.opened_as), (c.r, access), "{name}");
                    use PdfPermission::*;
                    // -44 is ...11010100: bits 3, 5 and 9 to 12.
                    assert_eq!(
                        report.permits,
                        [
                            Print,
                            Copy,
                            FillForms,
                            Accessibility,
                            Assemble,
                            PrintHighQuality
                        ],
                        "{name}"
                    );
                    assert_eq!(held(&mut f, 4), b"0 0 20 20 re f", "{name}");
                    assert_eq!(held(&mut f, 5), b"a title", "{name}");
                    assert_eq!(held(&mut f, 7), b"<x/>", "{name}");
                    assert_eq!(held(&mut f, 8), b"plain", "{name}");
                    if !table {
                        assert_eq!(held(&mut f, 10), b"inside", "{name}");
                    }
                }
                for password in [Some("wrong"), None] {
                    let e = PdfFile::open_with(&bytes, password).err().unwrap();
                    assert!(e.to_string().contains("password"), "{name}: {e}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_password_for_a_file_that_has_none_is_refused() {
        let bytes = super::super::file::tests::built(&[b"<</Type/Pages/Kids[]>>"]);
        let e = PdfFile::open_with(&bytes, Some("")).err().unwrap();
        assert!(e.to_string().contains("password"), "{e}");
    }
}
