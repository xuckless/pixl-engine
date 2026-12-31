//! A DNG's TIFF structure, walked without copying anything.
//!
//! Classic TIFF and BigTIFF, either byte order (DNG allows both). Every
//! directory reachable from the header is read — IFD0's chain, each
//! SubIFD, recursively, and the Exif IFD — and every entry keeps where its
//! value lies, not the value: the raw image's offsets, an embedded original
//! or a preview are read in place, when asked for. An entry whose value
//! lies past the end of the file is dropped on its own; the directory it is
//! in, and the rest of the file, still read.

use crate::error::PixlError;
use crate::request::InputFormat;
use std::collections::HashSet;

/// At most this many entries in one directory, this many directories in one
/// chain, and SubIFDs this deep: far beyond any DNG, few enough that a
/// corrupt file cannot make the walker run on.
const MAX_ENTRIES: u64 = 4096;
const MAX_CHAIN: usize = 64;
const MAX_DEPTH: usize = 4;
/// At most this many directories are tried in a file, chain, SubIFD and
/// Exif offsets together, the ones that fail to read among them: a real DNG
/// holds a few dozen at most, and without it one SubIFDs array makes the
/// walk quadratic and a few MB of file gigabytes of directories.
const MAX_DIRECTORIES: usize = 256;

const SUB_IFDS: u16 = 330;
/// A DCP's magic: the bytes `RC`, read in the file's own byte order.
const DCP_MAGIC: u16 = 0x4352;
const EXIF_IFD: u16 = 34665;

pub(crate) fn err(detail: impl std::fmt::Display) -> PixlError {
    PixlError::decode(InputFormat::Raw, format!("DNG: {detail}"))
}

/// One directory entry: its tag, TIFF type, count and where its value's
/// bytes start in the file.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Entry {
    pub tag: u16,
    pub kind: u16,
    pub count: u64,
    pub at: usize,
}

impl Entry {
    /// The value's length in bytes.
    pub(crate) fn len(&self) -> usize {
        (self.count as usize).saturating_mul(element_size(self.kind).unwrap_or(1))
    }
}

/// Where a directory was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    /// The `n`th directory of the main chain (IFD0 is 0).
    Chain(usize),
    /// A SubIFD.
    Sub,
    /// The Exif IFD.
    Exif,
}

/// One directory and its entries, in the order written.
#[derive(Debug, Clone)]
pub(crate) struct Ifd {
    pub place: Place,
    pub entries: Vec<Entry>,
}

impl Ifd {
    pub(crate) fn get(&self, tag: u16) -> Option<&Entry> {
        self.entries.iter().find(|e| e.tag == tag)
    }
}

/// The size of one element of a TIFF type; `None` for a type TIFF and
/// BigTIFF do not define.
pub(crate) fn element_size(kind: u16) -> Option<usize> {
    Some(match kind {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => return None,
    })
}

/// A TIFF-structured file.
pub(crate) struct Tiff<'a> {
    pub data: &'a [u8],
    /// Big-endian ("MM").
    pub big: bool,
    pub bigtiff: bool,
    pub ifds: Vec<Ifd>,
}

impl<'a> Tiff<'a> {
    /// Walk every directory of `data`.
    pub(crate) fn parse(data: &'a [u8]) -> Result<Tiff<'a>, PixlError> {
        Tiff::parse_with(data, false)
    }

    /// Walk a DNG Camera Profile (`.dcp`, E21): classic TIFF whose magic is
    /// `RC` (`IIRC` or `MMCR`) in place of 42. Accepted on this path alone:
    /// a DNG is never read as a profile, nor a profile as a DNG.
    pub(crate) fn parse_dcp(data: &'a [u8]) -> Result<Tiff<'a>, PixlError> {
        Tiff::parse_with(data, true)
    }

    fn parse_with(data: &'a [u8], dcp: bool) -> Result<Tiff<'a>, PixlError> {
        let big = match data.get(..2) {
            Some(b"II") => false,
            Some(b"MM") => true,
            _ => return Err(err("no TIFF byte-order mark")),
        };
        let mut tiff = Tiff {
            data,
            big,
            bigtiff: false,
            ifds: Vec::new(),
        };
        let first = match tiff.u16(2)? {
            DCP_MAGIC if dcp => u64::from(tiff.u32(4)?),
            m if dcp => {
                return Err(err(format!(
                    "TIFF magic {m}: a camera profile's is 0x4352 (`IIRC` or `MMCR`)"
                )));
            }
            42 => u64::from(tiff.u32(4)?),
            43 => {
                if tiff.u16(4)? != 8 || tiff.u16(6)? != 0 {
                    return Err(err("a BigTIFF header with an offset size other than 8"));
                }
                tiff.bigtiff = true;
                tiff.u64(8)?
            }
            m => return Err(err(format!("TIFF magic {m}"))),
        };
        let mut seen = HashSet::new();
        let mut next = first;
        for n in 0..MAX_CHAIN {
            if next == 0 {
                break;
            }
            let Ok(at) = usize::try_from(next) else { break };
            if !seen.insert(at) {
                break;
            }
            // A broken link ends the chain; IFD0 itself must read.
            let (ifd, following) = match tiff.directory(at, Place::Chain(n)) {
                Ok(v) => v,
                Err(e) if n == 0 => return Err(e),
                Err(_) => break,
            };
            // The parent before its children: IFD0 stays first.
            tiff.ifds.push(ifd.clone());
            tiff.children(&ifd, 0, &mut seen);
            next = following;
        }
        // A header pointing at offset 0 (or nowhere addressable) leaves the
        // chain empty: there is no IFD0 for `root` to be.
        if tiff.ifds.is_empty() {
            return Err(err(format!(
                "the header points at no first directory (offset {first})"
            )));
        }
        Ok(tiff)
    }

    /// The SubIFDs and Exif IFD `ifd` points at, recursively.
    fn children(&mut self, ifd: &Ifd, depth: usize, seen: &mut HashSet<usize>) {
        if depth >= MAX_DEPTH {
            return;
        }
        let mut pointed = Vec::new();
        for (tag, place) in [(SUB_IFDS, Place::Sub), (EXIF_IFD, Place::Exif)] {
            if let Some(e) = ifd.get(tag) {
                let count = e.count.min(MAX_DIRECTORIES as u64);
                for offset in self.uints(&Entry { count, ..*e }).unwrap_or_default() {
                    pointed.push((offset, place));
                }
            }
        }
        for (offset, place) in pointed {
            let Ok(at) = usize::try_from(offset) else {
                continue;
            };
            if seen.len() >= MAX_DIRECTORIES {
                return;
            }
            if at == 0 || !seen.insert(at) {
                continue;
            }
            if let Ok((child, _)) = self.directory(at, place) {
                self.ifds.push(child.clone());
                if place == Place::Sub {
                    self.children(&child, depth + 1, seen);
                }
            }
        }
    }

    /// The directory at `at`, and the offset of the next in its chain.
    fn directory(&self, at: usize, place: Place) -> Result<(Ifd, u64), PixlError> {
        let (count, entry_size, first) = if self.bigtiff {
            (self.u64(at)?, 20, at + 8)
        } else {
            (u64::from(self.u16(at)?), 12, at + 2)
        };
        if count > MAX_ENTRIES {
            return Err(err(format!("a directory claims {count} entries")));
        }
        let mut entries = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let p = first + entry_size * i;
            let tag = self.u16(p)?;
            let kind = self.u16(p + 2)?;
            let (n, inline_at, inline_len) = if self.bigtiff {
                (self.u64(p + 4)?, p + 12, 8)
            } else {
                (u64::from(self.u32(p + 4)?), p + 8, 4)
            };
            let Some(size) = element_size(kind) else {
                continue;
            };
            let Some(len) = n.checked_mul(size as u64) else {
                continue;
            };
            let value_at = if len <= inline_len {
                inline_at as u64
            } else if self.bigtiff {
                self.u64(inline_at)?
            } else {
                u64::from(self.u32(inline_at)?)
            };
            // A value past the end of the file drops this entry alone.
            let fits = value_at
                .checked_add(len)
                .is_some_and(|end| end <= self.data.len() as u64);
            if !fits {
                continue;
            }
            entries.push(Entry {
                tag,
                kind,
                count: n,
                at: value_at as usize,
            });
        }
        let next_at = first + entry_size * count as usize;
        let next = if self.bigtiff {
            self.u64(next_at).unwrap_or(0)
        } else {
            u64::from(self.u32(next_at).unwrap_or(0))
        };
        Ok((Ifd { place, entries }, next))
    }

    pub(crate) fn bytes_at(&self, at: usize, len: usize) -> Result<&'a [u8], PixlError> {
        at.checked_add(len)
            .and_then(|end| self.data.get(at..end))
            .ok_or_else(|| err("a value points past the end of the file"))
    }
    pub(crate) fn u16(&self, at: usize) -> Result<u16, PixlError> {
        let b: [u8; 2] = self.bytes_at(at, 2)?.try_into().map_err(err)?;
        Ok(if self.big {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }
    pub(crate) fn u32(&self, at: usize) -> Result<u32, PixlError> {
        let b: [u8; 4] = self.bytes_at(at, 4)?.try_into().map_err(err)?;
        Ok(if self.big {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }
    pub(crate) fn u64(&self, at: usize) -> Result<u64, PixlError> {
        let b: [u8; 8] = self.bytes_at(at, 8)?.try_into().map_err(err)?;
        Ok(if self.big {
            u64::from_be_bytes(b)
        } else {
            u64::from_le_bytes(b)
        })
    }

    /// An entry's value bytes, as stored.
    pub(crate) fn bytes(&self, e: &Entry) -> &'a [u8] {
        // Checked when the directory was read.
        &self.data[e.at..e.at + e.len()]
    }

    /// An unsigned integer entry's values (BYTE, SHORT, LONG, LONG8, IFD,
    /// IFD8); `None` for another type.
    pub(crate) fn uints(&self, e: &Entry) -> Option<Vec<u64>> {
        let n = e.count as usize;
        let size = element_size(e.kind)?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let at = e.at + i * size;
            out.push(match e.kind {
                1 | 7 => u64::from(self.data[at]),
                3 => u64::from(self.u16(at).ok()?),
                4 | 13 => u64::from(self.u32(at).ok()?),
                16 | 18 => self.u64(at).ok()?,
                _ => return None,
            });
        }
        Some(out)
    }

    /// Any numeric entry's values as `f64` (the integers, the rationals,
    /// FLOAT and DOUBLE); `None` for another type, or a rational with a zero
    /// denominator.
    pub(crate) fn reals(&self, e: &Entry) -> Option<Vec<f64>> {
        let n = e.count as usize;
        let size = element_size(e.kind)?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let at = e.at + i * size;
            out.push(match e.kind {
                1 | 7 => f64::from(self.data[at]),
                6 => f64::from(self.data[at] as i8),
                3 => f64::from(self.u16(at).ok()?),
                8 => f64::from(self.u16(at).ok()? as i16),
                4 | 13 => f64::from(self.u32(at).ok()?),
                9 => f64::from(self.u32(at).ok()? as i32),
                16 | 18 => self.u64(at).ok()? as f64,
                17 => self.u64(at).ok()? as i64 as f64,
                5 => {
                    let (n, d) = (self.u32(at).ok()?, self.u32(at + 4).ok()?);
                    if d == 0 {
                        return None;
                    }
                    f64::from(n) / f64::from(d)
                }
                10 => {
                    let (n, d) = (self.u32(at).ok()? as i32, self.u32(at + 4).ok()? as i32);
                    if d == 0 {
                        return None;
                    }
                    f64::from(n) / f64::from(d)
                }
                11 => f64::from(f32::from_bits(self.u32(at).ok()?)),
                12 => f64::from_bits(self.u64(at).ok()?),
                _ => return None,
            });
        }
        Some(out)
    }

    /// An ASCII (or BYTE) entry's first string, trimmed; `None` when empty.
    pub(crate) fn text(&self, e: &Entry) -> Option<String> {
        if !matches!(e.kind, 1 | 2 | 7) {
            return None;
        }
        let b = self.bytes(e);
        let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
        let s = String::from_utf8_lossy(&b[..end]).trim().to_string();
        (!s.is_empty()).then_some(s)
    }

    /// IFD0.
    pub(crate) fn root(&self) -> &Ifd {
        // `parse` fails unless IFD0 was read, and it is pushed first.
        &self.ifds[0]
    }

    /// The first number of `tag` in `ifd`.
    pub(crate) fn number(&self, ifd: &Ifd, tag: u16) -> Option<f64> {
        ifd.get(tag)
            .and_then(|e| self.reals(e))
            .and_then(|v| v.first().copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header whose first directory is at offset 0 has no IFD0: refused,
    /// never an index past an empty list (found by the `raw_probe` fuzzer).
    #[test]
    fn a_header_with_no_first_directory_is_refused() {
        for header in [&b"MM\0*\0\0\0\0"[..], &b"II*\0\0\0\0\0"[..]] {
            let mut data = header.to_vec();
            data.resize(64, 0);
            assert!(Tiff::parse(&data).is_err(), "{header:?}");
        }
    }

    /// A little-endian TIFF: IFD0 with a SubIFD and an entry whose value
    /// lies past the end of the file.
    fn file() -> Vec<u8> {
        let mut b = b"II\x2a\0\x08\0\0\0".to_vec();
        // IFD0 at 8: 3 entries.
        b.extend_from_slice(&3u16.to_le_bytes());
        b.extend_from_slice(&[0xFE, 0, 4, 0, 1, 0, 0, 0, 1, 0, 0, 0]); // NewSubfileType 1
        b.extend_from_slice(&[0x4A, 0x01, 4, 0, 1, 0, 0, 0]); // SubIFDs → 50
        b.extend_from_slice(&50u32.to_le_bytes());
        b.extend_from_slice(&[0x0F, 0x01, 2, 0, 200, 0, 0, 0, 0xFF, 0xFF, 0, 0]); // Make, past the end
        b.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(b.len(), 50);
        // SubIFD at 50: 1 entry.
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&[0x00, 0x01, 3, 0, 1, 0, 0, 0, 0x34, 0x12, 0, 0]); // ImageWidth
        b.extend_from_slice(&0u32.to_le_bytes());
        b
    }

    #[test]
    fn every_directory_is_found_and_a_bad_entry_drops_alone() {
        let data = file();
        let t = Tiff::parse(&data).unwrap();
        assert_eq!(t.ifds.len(), 2);
        assert_eq!(
            t.root().entries.len(),
            2,
            "the Make past the end is dropped"
        );
        assert_eq!(t.number(t.root(), 254), Some(1.0));
        let sub = &t.ifds[1];
        assert_eq!(sub.place, Place::Sub);
        assert_eq!(t.number(sub, 256), Some(4660.0));
    }

    /// A SubIFDs array of 10 000 distinct offsets, each a readable (empty)
    /// directory: the walk stops at the cap on directories.
    #[test]
    fn the_directories_of_a_file_are_bounded() {
        let n = 10_000u32;
        let mut b = b"II\x2a\0\x08\0\0\0".to_vec();
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&[0x4A, 0x01, 4, 0]);
        b.extend_from_slice(&n.to_le_bytes());
        b.extend_from_slice(&26u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(b.len(), 26);
        let first = 26 + 4 * n;
        for i in 0..n {
            b.extend_from_slice(&(first + 6 * i).to_le_bytes());
        }
        b.resize((first + 6 * n) as usize, 0);
        assert_eq!(Tiff::parse(&b).unwrap().ifds.len(), MAX_DIRECTORIES);
    }

    #[test]
    fn a_truncated_file_is_an_error_or_less_never_a_panic() {
        let data = file();
        for cut in 0..data.len() {
            let _ = Tiff::parse(&data[..cut]);
        }
    }
}
