//! EXIF as a TIFF directory: reading one out of a TIFF file and writing one
//! into a TIFF file.
//!
//! Every other container carries EXIF as an opaque blob, which PIXL copies
//! verbatim. TIFF is different: the file's own IFD0 *is* the EXIF, with the
//! camera fields in an `Exif` sub-IFD and GPS in another. Moving that in or out
//! means re-serialising directories and rebasing every offset.
//!
//! - **Reading** is this module's own ([`read`]): an EXIF blob is a TIFF header
//!   and directories with no image in them, which the `tiff` crate's decoder
//!   refuses (it wants IFD0 to describe an image). The reader walks IFD0 and
//!   the Exif and GPS sub-IFDs it points at, keeps every entry's type and count
//!   exactly, and brings the value bytes to native byte order by the type's
//!   element size — the one change a TIFF writer has to make, since it writes
//!   in its own order.
//! - **Writing** is the `tiff` crate's encoder: the sub-IFDs as extra
//!   directories, every entry through `write_entry_bytes` with the type it was
//!   read with.
//!
//! What is carried is exactly what the EXIF standard puts in IFD0 (make, model,
//! orientation, resolution, software, dates, artist, copyright…) plus the whole
//! `Exif` and `GPS` sub-IFDs. Image-structure tags — dimensions, strips,
//! compression, the ICC/XMP/IPTC payloads — describe the *file*, not the
//! photograph, and each sink writes its own. A MakerNote travels verbatim, as
//! every EXIF rewriter that does not parse it carries it; absolute offsets
//! inside one may point elsewhere afterwards.
//!
//! A RAW's EXIF is built here too ([`blob_from_fields`]), from the entries
//! LibRaw's parser walked past (`crate::raw::exif`), each brought to native
//! order by [`field_from_stored`].

use std::io::{Cursor, Seek, Write};

use tiff::Directory;
use tiff::encoder::{DirectoryEncoder, TiffEncoder, TiffKindStandard};
use tiff::tags::{Tag, Type};

use crate::error::PixlError;

const EXIF_IFD: u16 = 0x8769;
const GPS_IFD: u16 = 0x8825;
/// Interoperability IFD pointer, inside the Exif IFD. A dangling offset once
/// the directory is rewritten, so it is never copied.
const INTEROP_IFD: u16 = 0xA005;

/// The IFD0 tags that belong to the photograph rather than to the file layout
/// (EXIF 2.32, table 4, plus the Windows and rating fields cameras write).
const IFD0_TAGS: &[u16] = &[
    0x010E, // ImageDescription
    0x010F, // Make
    0x0110, // Model
    0x0112, // Orientation
    0x011A, // XResolution
    0x011B, // YResolution
    0x0128, // ResolutionUnit
    0x0131, // Software
    0x0132, // DateTime
    0x013B, // Artist
    0x013C, // HostComputer
    0x013E, // WhitePoint
    0x013F, // PrimaryChromaticities
    0x0211, // YCbCrCoefficients
    0x0213, // YCbCrPositioning
    0x0214, // ReferenceBlackWhite
    0x4746, // Rating
    0x4749, // RatingPercent
    0x8298, // Copyright
    0x9C9B, // XPTitle
    0x9C9C, // XPComment
    0x9C9D, // XPAuthor
    0x9C9E, // XPKeywords
    0x9C9F, // XPSubject
];

/// At most this many entries are read from one directory: far more than any
/// EXIF holds, few enough that a corrupt count cannot make the reader walk
/// megabytes of nonsense.
const MAX_ENTRIES: usize = 4096;

/// The value bytes [`read`] copies, over all three directories, are at most
/// this many times the data's length. Entries may share bytes and a sub-IFD
/// pointer may name IFD0 again, so without a total a small file asks for
/// thousands of times its size. A real EXIF's values hardly overlap, so the
/// total stays near the data's own length.
const VALUE_BYTES_PER_INPUT_BYTE: usize = 4;

fn err(detail: impl std::fmt::Display) -> PixlError {
    PixlError::metadata("exif", detail)
}

/// One directory entry: its tag, its TIFF field type and its value, the bytes
/// in native byte order. The count is `bytes.len()` over the type's size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    pub tag: u16,
    /// The TIFF field type code (1 BYTE, 2 ASCII, 3 SHORT, 4 LONG, 5 RATIONAL,
    /// 7 UNDEFINED, …).
    pub kind: u16,
    pub bytes: Vec<u8>,
}

impl Field {
    /// The value's first element as a number, for the integer and rational
    /// types; `None` for the others or an empty value.
    pub fn number(&self) -> Option<f64> {
        let u32_at = |i: usize| -> Option<u32> {
            Some(u32::from_ne_bytes(
                self.bytes.get(i..i + 4)?.try_into().ok()?,
            ))
        };
        match self.kind {
            1 | 7 => self.bytes.first().map(|&b| f64::from(b)),
            3 => Some(f64::from(u16::from_ne_bytes(
                self.bytes.get(..2)?.try_into().ok()?,
            ))),
            4 | 13 => u32_at(0).map(f64::from),
            5 => {
                let (n, d) = (u32_at(0)?, u32_at(4)?);
                (d != 0).then(|| f64::from(n) / f64::from(d))
            }
            _ => None,
        }
    }

    /// An ASCII value's first string, trimmed; `None` for another type or an
    /// empty string.
    pub fn text(&self) -> Option<String> {
        if self.kind != 2 {
            return None;
        }
        let end = self
            .bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.bytes.len());
        let text = String::from_utf8_lossy(&self.bytes[..end])
            .trim()
            .to_string();
        (!text.is_empty()).then_some(text)
    }
}

/// What an EXIF blob (or a TIFF file's first directory) holds: IFD0's entries
/// and the Exif and GPS sub-IFDs it points at, each in the order written.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Exif {
    pub root: Vec<Field>,
    pub exif: Option<Vec<Field>>,
    pub gps: Option<Vec<Field>>,
}

impl Exif {
    /// The entry for `tag` in `fields`.
    pub fn find(fields: &[Field], tag: u16) -> Option<&Field> {
        fields.iter().find(|f| f.tag == tag)
    }
}

/// The size of one element of a TIFF field type, and the unit its bytes are
/// swapped in (a rational is two LONGs). `None` for a type TIFF 6 and BigTIFF
/// do not define, whose size cannot be known.
fn element(kind: u16) -> Option<(usize, usize)> {
    Some(match kind {
        1 | 2 | 6 | 7 => (1, 1),
        3 | 8 => (2, 2),
        4 | 9 | 11 | 13 => (4, 4),
        5 | 10 => (8, 4),
        12 | 16 | 17 | 18 => (8, 8),
        _ => return None,
    })
}

/// A TIFF structure's byte order, and the reads it needs.
struct Reader<'a> {
    data: &'a [u8],
    big: bool,
    /// Value bytes copied so far.
    held: usize,
}

impl<'a> Reader<'a> {
    fn bytes(&self, at: usize, len: usize) -> Result<&'a [u8], PixlError> {
        at.checked_add(len)
            .and_then(|end| self.data.get(at..end))
            .ok_or_else(|| err("an entry points past the end of the data"))
    }
    fn u16(&self, at: usize) -> Result<u16, PixlError> {
        let b: [u8; 2] = self.bytes(at, 2)?.try_into().map_err(err)?;
        Ok(if self.big {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }
    fn u32(&self, at: usize) -> Result<u32, PixlError> {
        let b: [u8; 4] = self.bytes(at, 4)?.try_into().map_err(err)?;
        Ok(if self.big {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }

    /// The entries of the directory at `offset`. An entry of a type with no
    /// defined size is skipped.
    fn directory(&mut self, offset: usize) -> Result<Vec<Field>, PixlError> {
        let count = usize::from(self.u16(offset)?);
        if count > MAX_ENTRIES {
            return Err(err(format!("a directory claims {count} entries")));
        }
        let mut fields = Vec::with_capacity(count);
        for i in 0..count {
            let at = offset + 2 + 12 * i;
            let tag = self.u16(at)?;
            let kind = self.u16(at + 2)?;
            let n = self.u32(at + 4)? as usize;
            let Some((size, unit)) = element(kind) else {
                continue;
            };
            let len = n
                .checked_mul(size)
                .ok_or_else(|| err("an entry's size overflows"))?;
            let value_at = if len <= 4 {
                at + 8
            } else {
                self.u32(at + 8)? as usize
            };
            let value = self.bytes(value_at, len)?;
            self.held = self.held.saturating_add(len);
            if self.held > self.data.len().saturating_mul(VALUE_BYTES_PER_INPUT_BYTE) {
                return Err(err(format!(
                    "the entries' values add up to more than {VALUE_BYTES_PER_INPUT_BYTE} times the data: they overlap"
                )));
            }
            let mut bytes = value.to_vec();
            // To native order, one swap unit at a time.
            if self.big != cfg!(target_endian = "big") && unit > 1 {
                for chunk in bytes.chunks_exact_mut(unit) {
                    chunk.reverse();
                }
            }
            fields.push(Field { tag, kind, bytes });
        }
        Ok(fields)
    }

    /// The directory a pointer entry in `fields` names, if there is one.
    fn sub_directory(
        &mut self,
        fields: &[Field],
        tag: u16,
    ) -> Result<Option<Vec<Field>>, PixlError> {
        let Some(pointer) = Exif::find(fields, tag) else {
            return Ok(None);
        };
        let offset = match (pointer.kind, pointer.bytes.len()) {
            (4 | 13, 4) => u32::from_ne_bytes(pointer.bytes[..4].try_into().map_err(err)?),
            _ => return Err(err(format!("tag {tag:#06x} is not a directory pointer"))),
        };
        self.directory(offset as usize).map(Some)
    }
}

/// Read a TIFF-structured buffer (an EXIF blob or a classic TIFF file): IFD0
/// and the Exif and GPS sub-IFDs. A further IFD in the chain (a thumbnail) and
/// pointers inside the sub-IFDs (Interoperability, a MakerNote's own) are not
/// followed.
pub fn read(data: &[u8]) -> Result<Exif, PixlError> {
    let big = match data.get(..2) {
        Some(b"II") => false,
        Some(b"MM") => true,
        _ => return Err(err("no TIFF byte-order mark")),
    };
    let mut r = Reader { data, big, held: 0 };
    if r.u16(2)? != 42 {
        return Err(err("not a classic TIFF structure (magic 42)"));
    }
    let root = r.directory(r.u32(4)? as usize)?;
    let exif = r.sub_directory(&root, EXIF_IFD)?;
    let gps = r.sub_directory(&root, GPS_IFD)?;
    Ok(Exif { root, exif, gps })
}

/// An entry as a file stores it, in its byte order (`big`), brought to
/// native order by its type's element size. `None` for a type with no
/// defined size, or bytes that are not a whole number of elements.
pub(crate) fn field_from_stored(tag: u16, kind: u16, bytes: &[u8], big: bool) -> Option<Field> {
    let (size, unit) = element(kind)?;
    if !bytes.len().is_multiple_of(size) {
        return None;
    }
    let mut bytes = bytes.to_vec();
    if big != cfg!(target_endian = "big") && unit > 1 {
        for chunk in bytes.chunks_exact_mut(unit) {
            chunk.reverse();
        }
    }
    Some(Field { tag, kind, bytes })
}

/// Whether a TIFF-structured file reads as an ordinary image rather than a
/// camera RAW: IFD0 is a full-resolution image (NewSubfileType absent or 0)
/// of an ordinary photometric interpretation (white- or black-is-zero, RGB,
/// palette, CMYK, YCbCr), with no SubIFDs and no DNGVersion, and the file is
/// not a CR2 ("CR" after the header). Every TIFF-rooted camera format keeps
/// its mosaic in a SubIFD, a later IFD or a CFA directory, or says DNG; an
/// image PIXL (or anything else) wrote looks like this. `probe` tries the
/// TIFF decoder first for such a file, so a camera's Make in its IFD0 does
/// not make LibRaw claim it.
pub(crate) fn looks_like_plain_tiff(data: &[u8]) -> bool {
    if data.get(8..10) == Some(b"CR") {
        return false;
    }
    let Ok(exif) = read(data) else {
        return false;
    };
    let number = |tag: u16| Exif::find(&exif.root, tag).and_then(Field::number);
    number(254).unwrap_or(0.0) == 0.0
        && number(262).is_some_and(|p| [0.0, 1.0, 2.0, 3.0, 5.0, 6.0].contains(&p))
        && Exif::find(&exif.root, 330).is_none()
        && Exif::find(&exif.root, 50706).is_none()
}

/// The photograph's own IFD0 entries.
fn photographic(root: &[Field]) -> impl Iterator<Item = &Field> {
    root.iter()
        .filter(|f| IFD0_TAGS.contains(&f.tag) && !f.bytes.is_empty())
}

/// Write one entry into a directory with the type it was read with.
pub(crate) fn put<W: Write + Seek>(
    dir: &mut DirectoryEncoder<'_, W, TiffKindStandard>,
    field: &Field,
) -> Result<(), PixlError> {
    let Some(kind) = Type::from_u16(field.kind) else {
        return Ok(());
    };
    let entry = dir.write_entry_bytes(kind, &field.bytes).map_err(err)?;
    dir.extend_from(&Directory::from_iter([(
        Tag::from_u16_exhaustive(field.tag),
        entry,
    )]));
    Ok(())
}

/// Write a sub-IFD's entries as an extra directory, and return its offset.
/// A pointer to a further IFD inside it is dropped rather than left dangling.
fn write_sub<W: Write + Seek>(
    encoder: &mut TiffEncoder<W>,
    fields: Option<&Vec<Field>>,
) -> Result<Option<u32>, PixlError> {
    let Some(fields) = fields else {
        return Ok(None);
    };
    let kept: Vec<&Field> = fields
        .iter()
        .filter(|f| !matches!(f.tag, EXIF_IFD | GPS_IFD | INTEROP_IFD) && !f.bytes.is_empty())
        .collect();
    if kept.is_empty() {
        return Ok(None);
    }
    let mut dir = encoder.extra_directory().map_err(err)?;
    for field in kept {
        put(&mut dir, field)?;
    }
    let offset = dir.finish_with_offsets().map_err(err)?;
    u32::try_from(offset.pointer.0)
        .map(Some)
        .map_err(|_| err("a sub-IFD lies past 4 GB"))
}

/// An EXIF blob's sub-IFDs, already written into a TIFF being encoded, and
/// the IFD0 entries still to go into its image directory
/// ([`TiffExif::write_root`]). The sub-IFDs go first because the image
/// directory, once open, borrows the encoder until it is finished.
pub struct TiffExif {
    root: Vec<Field>,
    exif: Option<u32>,
    gps: Option<u32>,
}

impl TiffExif {
    /// Write the photograph's IFD0 entries and the sub-IFD pointers into the
    /// image directory.
    pub fn write_root<W: Write + Seek>(
        &self,
        dir: &mut DirectoryEncoder<'_, W, TiffKindStandard>,
    ) -> Result<(), PixlError> {
        for field in photographic(&self.root) {
            put(dir, field)?;
        }
        if let Some(offset) = self.exif {
            dir.write_tag(Tag::ExifDirectory, offset).map_err(err)?;
        }
        if let Some(offset) = self.gps {
            dir.write_tag(Tag::GpsDirectory, offset).map_err(err)?;
        }
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.exif.is_none() && self.gps.is_none() && photographic(&self.root).next().is_none()
    }
}

/// Write an EXIF blob's Exif and GPS sub-IFDs into a TIFF being encoded, and
/// keep its IFD0 entries for [`TiffExif::write_root`]. Must run before the
/// image directory is opened.
pub fn into_tiff<W: Write + Seek>(
    blob: &[u8],
    encoder: &mut TiffEncoder<W>,
) -> Result<TiffExif, PixlError> {
    write_exif(read(blob)?, encoder)
}

pub(crate) fn write_exif<W: Write + Seek>(
    exif: Exif,
    encoder: &mut TiffEncoder<W>,
) -> Result<TiffExif, PixlError> {
    let sub_exif = write_sub(encoder, exif.exif.as_ref())?;
    let gps = write_sub(encoder, exif.gps.as_ref())?;
    Ok(TiffExif {
        root: exif.root,
        exif: sub_exif,
        gps,
    })
}

/// Lift the EXIF out of a TIFF file as a standalone blob — the same shape a
/// JPEG's APP1 or a HEIF's `Exif` item carries. `None` when the file has no
/// photographic metadata at all, which is most non-camera TIFFs.
pub fn blob_from_tiff(data: &[u8]) -> Option<Vec<u8>> {
    blob_from_fields(read(data).ok()?)
}

/// An EXIF blob holding `exif`'s photographic IFD0 entries and its Exif and
/// GPS sub-IFDs, written with the `tiff` crate's encoder. `None` when there
/// is nothing photographic to write.
pub(crate) fn blob_from_fields(exif: Exif) -> Option<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut out).ok()?;
    let lifted = write_exif(exif, &mut encoder).ok()?;
    if lifted.is_empty() {
        return None;
    }
    let mut root = encoder.image_directory().ok()?;
    lifted.write_root(&mut root).ok()?;
    root.finish().ok()?;
    Some(out.into_inner())
}

/// What an EXIF blob records about the lens and the shot, read from its
/// Exif sub-IFD. `None` when it cannot be parsed or states none of it.
pub(crate) fn shot_lens(blob: &[u8]) -> Option<crate::source_info::ShotLens> {
    let exif = read(blob).ok()?.exif?;
    let text = |t: u16| Exif::find(&exif, t).and_then(Field::text);
    let number = |t: u16| -> Option<f32> {
        let v = Exif::find(&exif, t)?.number()?;
        // EXIF writes 0 for "unknown" in all of these.
        (v.is_finite() && v > 0.0).then_some(v as f32)
    };
    crate::source_info::ShotLens {
        make: text(0xA433),
        model: text(0xA434),
        focal_mm: number(0x920A),
        focal_35mm: number(0xA405),
        f_number: number(0x829D),
        focus_distance_m: number(0x9206),
    }
    .if_any()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entries that share their bytes, and pointers back at IFD0, may not
    /// ask for many times the data.
    #[test]
    fn overlapping_values_are_refused_before_they_are_copied() {
        let entry = |tag: u16, kind: u16, count: u32, value: u32| {
            let mut e = Vec::new();
            e.extend_from_slice(&tag.to_le_bytes());
            e.extend_from_slice(&kind.to_le_bytes());
            e.extend_from_slice(&count.to_le_bytes());
            e.extend_from_slice(&value.to_le_bytes());
            e
        };
        let len = 4096u32;
        let mut b = b"II\x2a\0\x08\0\0\0".to_vec();
        b.extend_from_slice(&5u16.to_le_bytes());
        // Three UNDEFINED entries of the whole data, and both sub-IFDs IFD0
        // itself: nine copies of it.
        for tag in [0x010E, 0x010F, 0x0110] {
            b.extend(entry(tag, 7, len, 0));
        }
        b.extend(entry(EXIF_IFD, 4, 1, 8));
        b.extend(entry(GPS_IFD, 4, 1, 8));
        b.resize(len as usize, 0);
        assert!(matches!(read(&b), Err(PixlError::Metadata { .. })));
    }

    /// A big-endian EXIF blob, written by hand as a camera's APP1 would carry
    /// it: Make, Orientation 6 and an Exif pointer in IFD0; FNumber (a
    /// RATIONAL) and ExposureTime in the Exif IFD.
    fn big_endian_blob() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"MM\0\x2a\0\0\0\x08");
        // IFD0 at 8: three entries.
        b.extend_from_slice(&3u16.to_be_bytes());
        let make_at = 8 + 2 + 3 * 12 + 4; // 50
        let exif_at = make_at + 6; // 56
        b.extend_from_slice(&[0x01, 0x0F, 0, 2]);
        b.extend_from_slice(&5u32.to_be_bytes());
        b.extend_from_slice(&(make_at as u32).to_be_bytes());
        b.extend_from_slice(&[0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0]);
        b.extend_from_slice(&[0x87, 0x69, 0, 4, 0, 0, 0, 1]);
        b.extend_from_slice(&(exif_at as u32).to_be_bytes());
        b.extend_from_slice(&0u32.to_be_bytes());
        b.extend_from_slice(b"PIXL\0\0"); // Make, padded to a word
        // Exif IFD at 56: two entries.
        b.extend_from_slice(&2u16.to_be_bytes());
        let rationals_at = exif_at + 2 + 2 * 12 + 4;
        b.extend_from_slice(&[0x82, 0x9A, 0, 5, 0, 0, 0, 1]);
        b.extend_from_slice(&(rationals_at as u32).to_be_bytes());
        b.extend_from_slice(&[0x82, 0x9D, 0, 5, 0, 0, 0, 1]);
        b.extend_from_slice(&(rationals_at as u32 + 8).to_be_bytes());
        b.extend_from_slice(&0u32.to_be_bytes());
        b.extend_from_slice(&1u32.to_be_bytes());
        b.extend_from_slice(&250u32.to_be_bytes());
        b.extend_from_slice(&28u32.to_be_bytes());
        b.extend_from_slice(&10u32.to_be_bytes());
        b
    }

    #[test]
    fn a_big_endian_blob_is_read_in_native_order() {
        let exif = read(&big_endian_blob()).unwrap();
        assert_eq!(
            Exif::find(&exif.root, 0x010F)
                .and_then(Field::text)
                .as_deref(),
            Some("PIXL")
        );
        assert_eq!(
            Exif::find(&exif.root, 0x0112).and_then(Field::number),
            Some(6.0)
        );
        let sub = exif.exif.expect("Exif sub-IFD");
        assert_eq!(Exif::find(&sub, 0x829D).and_then(Field::number), Some(2.8));
        assert_eq!(
            Exif::find(&sub, 0x829A).and_then(Field::number),
            Some(1.0 / 250.0)
        );
        assert!(exif.gps.is_none());
    }

    #[test]
    fn a_blob_survives_being_merged_into_a_directory_and_lifted_back_out() {
        let blob = big_endian_blob();
        assert!(crate::metadata::looks_like_tiff(&blob));

        // Merge into a "file" that also has image-structure tags of its own.
        let mut out = Cursor::new(Vec::new());
        let mut encoder = TiffEncoder::new(&mut out).unwrap();
        let merged = into_tiff(&blob, &mut encoder).unwrap();
        let mut root = encoder.image_directory().unwrap();
        root.write_tag(Tag::ImageWidth, 1u32).unwrap();
        merged.write_root(&mut root).unwrap();
        root.finish().unwrap();
        let file = out.into_inner();

        let lifted = blob_from_tiff(&file).expect("the file now carries EXIF");
        let back = read(&lifted).unwrap();
        assert!(
            Exif::find(&back.root, 0x0100).is_none(),
            "image-structure tags stay with the file"
        );
        assert_eq!(crate::metadata::orientation(&lifted), Some(6));
        // Every value means what it meant, entry for entry (the pointer is
        // where the rewritten Exif IFD now sits, so it is left out).
        let source = read(&blob).unwrap();
        let photo = |e: &Exif| -> Vec<Field> {
            e.root
                .iter()
                .filter(|f| f.tag != EXIF_IFD)
                .cloned()
                .collect()
        };
        assert_eq!(photo(&back), photo(&source));
        assert_eq!(back.exif, source.exif);
    }

    #[test]
    fn a_tiff_without_photographic_tags_yields_no_exif() {
        let mut out = Cursor::new(Vec::new());
        let mut encoder = TiffEncoder::new(&mut out).unwrap();
        let mut root = encoder.image_directory().unwrap();
        root.write_tag(Tag::ImageWidth, 1u32).unwrap();
        root.write_tag(Tag::ImageLength, 1u32).unwrap();
        root.finish().unwrap();
        assert_eq!(blob_from_tiff(&out.into_inner()), None);
        assert_eq!(blob_from_tiff(b"not a tiff"), None);
    }

    #[test]
    fn a_corrupt_blob_is_an_error_not_a_panic() {
        let blob = big_endian_blob();
        for cut in 0..blob.len() {
            let _ = read(&blob[..cut]);
        }
        let mut huge = blob.clone();
        huge[8..10].copy_from_slice(&u16::MAX.to_be_bytes());
        assert!(read(&huge).is_err());
    }
}
