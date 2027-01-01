//! A RAW's EXIF, from the entries LibRaw's parser walked past.
//!
//! The shim keeps every entry of the file's IFDs, its Exif IFD and its GPS
//! IFD, with the value bytes as stored (`Handle::exif`). LibRaw marks where
//! an entry came from in the bits above the tag:
//!
//! - an IFD: `(n + 1) << 20`, or `0x30000` for a Panasonic RW2's IFD0;
//! - the Exif IFD: nothing (a plain tag);
//! - GPS: `0x50000`.
//!
//! Everything else LibRaw reports (Kodak's `0x20000`, Interop's `0x40000`,
//! Sony SR2's `0x60000`, CR3's whole-makernote `0x70000`, CTMD's `0x80000`)
//! the shim has already dropped. An entry can be met twice — a camera that
//! writes its EXIF in the raw container and again inside its preview JPEG —
//! and the first one wins.
//!
//! What is written for a developed frame is the photograph's IFD0 tags, the
//! Exif IFD and GPS, without the Orientation tag (the pixels are already
//! turned) and without the MakerNote: a camera's makernote holds offsets
//! into the RAW file it came from (Canon's absolute ones break once moved),
//! can run to hundreds of kilobytes (more than a JPEG's EXIF segment
//! holds), and a developed frame is not that file. A CR3's comes as a block
//! of its own and is not met at all. A DNG keeps a makernote where the DNG
//! specification puts it (`DNGPrivateData`).

use crate::exif::{self, Exif, Field};
use crate::libraw_sys::PixlRawInfo;
use crate::source_info::ShotLens;

use super::libraw::{self, Handle};

/// IFD0's Orientation: never written for a developed frame, whose pixels
/// are already turned.
const ORIENTATION: u16 = 0x0112;
/// The Exif IFD's MakerNote: never written for a developed frame.
const MAKER_NOTE: u16 = 0x927C;
const MAKE: u16 = 0x010F;
const MODEL: u16 = 0x0110;

/// The entries a file's EXIF holds, in native byte order.
#[derive(Debug, Default, Clone)]
pub(crate) struct Captured {
    pub root: Vec<Field>,
    pub exif: Vec<Field>,
    pub gps: Vec<Field>,
    /// The Exif IFD's MakerNote as stored, for a DNG's DNGPrivateData.
    pub maker_note: Option<MakerNote>,
}

/// A camera's MakerNote, its bytes as the file stores them, the file's byte
/// order and where it lay (relative to the TIFF header): what DNG's
/// "Adobe MakN" private data records so a reader can rebase its offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MakerNote {
    pub bytes: Vec<u8>,
    pub big_endian: bool,
    pub offset: u64,
}

/// Where a captured entry came from.
#[derive(Debug, PartialEq, Eq)]
enum Ifd {
    Root,
    Exif,
    Gps,
}

fn ifd_of(tag: u32) -> Option<Ifd> {
    match ((tag >> 16) & 0xf, tag >> 20) {
        (0, 0) => Some(Ifd::Exif),
        (0, _) | (3, 0) => Some(Ifd::Root),
        (5, 0) => Some(Ifd::Gps),
        _ => None,
    }
}

impl Captured {
    /// Sort the shim's entries into IFD0, Exif and GPS; the first of each tag
    /// wins.
    pub(crate) fn from_handle(handle: &Handle<'_>) -> Captured {
        let mut out = Captured::default();
        for entry in handle.exif() {
            let Some(ifd) = ifd_of(entry.tag) else {
                continue;
            };
            let tag = (entry.tag & 0xffff) as u16;
            if ifd == Ifd::Exif && tag == MAKER_NOTE && out.maker_note.is_none() {
                out.maker_note = Some(MakerNote {
                    bytes: entry.bytes.to_vec(),
                    big_endian: entry.big_endian,
                    offset: entry.offset,
                });
            }
            let Some(field) =
                exif::field_from_stored(tag, entry.kind, entry.bytes, entry.big_endian)
            else {
                continue;
            };
            let list = match ifd {
                Ifd::Root => &mut out.root,
                Ifd::Exif => &mut out.exif,
                Ifd::Gps => &mut out.gps,
            };
            if !list.iter().any(|f| f.tag == tag) {
                list.push(field);
            }
        }
        out
    }

    /// The EXIF blob of a developed frame: the camera's own entries, with no
    /// Orientation tag. Make and Model are the camera's strings; LibRaw's
    /// (normalised) names stand in only where the file has none. When the
    /// file carries no Exif IFD at all (a CRW, an old format), the shot's
    /// numbers LibRaw parsed are written instead.
    pub(crate) fn blob(&self, info: &PixlRawInfo) -> Option<Vec<u8>> {
        let mut root: Vec<Field> = self.root.clone();
        for (tag, value) in [
            (MAKE, libraw::c_text(&info.make)),
            (MODEL, libraw::c_text(&info.model)),
        ] {
            if Exif::find(&root, tag).is_none() && !value.is_empty() {
                root.push(ascii(tag, &value));
            }
        }
        let exif: Vec<Field> = if self.exif.is_empty() {
            parsed_shot(info)
        } else {
            self.exif.clone()
        };
        developed(Exif {
            root,
            exif: (!exif.is_empty()).then_some(exif),
            gps: (!self.gps.is_empty()).then(|| self.gps.clone()),
        })
    }

    /// What the file records about the lens and the shot: the Exif IFD's
    /// entries, and LibRaw's parsed values where the file has none.
    pub(crate) fn shot_lens(&self, info: &PixlRawInfo) -> Option<ShotLens> {
        let e = self.blob(info).as_deref().and_then(exif::shot_lens);
        let e = e.as_ref();
        let text = |s: String| Some(s).filter(|s| !s.is_empty());
        let positive = |v: f32| (v.is_finite() && v > 0.0).then_some(v);
        ShotLens {
            make: e
                .and_then(|l| l.make.clone())
                .or_else(|| text(libraw::c_text(&info.lens_make))),
            model: e
                .and_then(|l| l.model.clone())
                .or_else(|| text(libraw::c_text(&info.lens))),
            focal_mm: e
                .and_then(|l| l.focal_mm)
                .or_else(|| positive(info.focal_len)),
            focal_35mm: e.and_then(|l| l.focal_35mm),
            f_number: e
                .and_then(|l| l.f_number)
                .or_else(|| positive(info.aperture)),
            focus_distance_m: e.and_then(|l| l.focus_distance_m),
        }
        .if_any()
    }
}

/// The EXIF blob of a developed frame from a file's own entries: without
/// the Orientation tag (the pixels are turned) or the MakerNote (it belongs
/// to the RAW), with an ExifVersion where the Exif IFD states none.
pub(crate) fn developed(exif: Exif) -> Option<Vec<u8>> {
    let root: Vec<Field> = exif
        .root
        .into_iter()
        .filter(|f| f.tag != ORIENTATION)
        .collect();
    let mut sub: Vec<Field> = exif
        .exif
        .unwrap_or_default()
        .into_iter()
        .filter(|f| f.tag != MAKER_NOTE)
        .collect();
    if !sub.is_empty() && Exif::find(&sub, 0x9000).is_none() {
        // ExifVersion, which a reader wants beside the rest.
        sub.push(Field {
            tag: 0x9000,
            kind: 7,
            bytes: b"0230".to_vec(),
        });
    }
    exif::blob_from_fields(Exif {
        root,
        exif: (!sub.is_empty()).then_some(sub),
        gps: exif.gps.filter(|g| !g.is_empty()),
    })
}

fn ascii(tag: u16, text: &str) -> Field {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    Field {
        tag,
        kind: 2,
        bytes,
    }
}

fn rational(tag: u16, n: u32, d: u32) -> Field {
    let mut bytes = n.to_ne_bytes().to_vec();
    bytes.extend_from_slice(&d.to_ne_bytes());
    Field {
        tag,
        kind: 5,
        bytes,
    }
}

/// An Exif IFD made of what LibRaw parsed, for a file that carries none:
/// exposure time, f-number, ISO, focal length, the lens's name.
fn parsed_shot(info: &PixlRawInfo) -> Vec<Field> {
    let mut out = Vec::new();
    let positive = |v: f32| v.is_finite() && v > 0.0;
    // A value whose rational would not fit a u32 is left out rather than
    // written saturated (Pass 98): a subnormal shutter made 1/t infinite.
    let fits = |v: f32| v.is_finite() && v.round() <= u32::MAX as f32;
    if positive(info.shutter) && fits(1.0 / info.shutter) && fits(info.shutter * 10.0) {
        out.push(if info.shutter < 1.0 {
            rational(0x829A, 1, (1.0 / info.shutter).round().max(1.0) as u32)
        } else {
            rational(0x829A, (info.shutter * 10.0).round() as u32, 10)
        });
    }
    if positive(info.aperture) && fits(info.aperture * 10.0) {
        out.push(rational(0x829D, (info.aperture * 10.0).round() as u32, 10));
    }
    if positive(info.iso_speed) && info.iso_speed <= 65535.0 {
        out.push(Field {
            tag: 0x8827,
            kind: 3,
            bytes: (info.iso_speed.round() as u16).to_ne_bytes().to_vec(),
        });
    }
    if positive(info.focal_len) && fits(info.focal_len * 10.0) {
        out.push(rational(0x920A, (info.focal_len * 10.0).round() as u32, 10));
    }
    let lens = libraw::c_text(&info.lens);
    if !lens.is_empty() {
        out.push(ascii(0xA434, &lens));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// LibRaw's parsed numbers as TIFF rationals, and what does not fit
    /// left out.
    #[test]
    fn the_parsed_shot_writes_librarys_numbers() {
        // SAFETY: PixlRawInfo is numbers and arrays of numbers; all zero is
        // a value of it.
        let mut info: PixlRawInfo = unsafe { std::mem::zeroed() };
        (info.shutter, info.aperture) = (0.004, 2.8);
        (info.iso_speed, info.focal_len) = (400.0, 50.0);
        for (to, from) in info.lens.iter_mut().zip(b"L1") {
            *to = *from as std::os::raw::c_char;
        }
        assert_eq!(
            parsed_shot(&info),
            [
                rational(0x829A, 1, 250),
                rational(0x829D, 28, 10),
                Field {
                    tag: 0x8827,
                    kind: 3,
                    bytes: 400u16.to_ne_bytes().to_vec()
                },
                rational(0x920A, 500, 10),
                ascii(0xA434, "L1"),
            ]
        );
        info.shutter = 2.5;
        assert_eq!(parsed_shot(&info)[0], rational(0x829A, 25, 10));
        // 1 / a subnormal is infinite, and 1e9 s in tenths passes a u32.
        for shutter in [f32::from_bits(1), 1e9] {
            info.shutter = shutter;
            assert!(parsed_shot(&info).iter().all(|f| f.tag != 0x829A));
        }
    }

    /// A developed frame's EXIF holds the file's own Make, Model and
    /// exposure time (read here from the CR2's directories, which are TIFF),
    /// no Orientation or MakerNote, and an ExifVersion.
    #[cfg_attr(not(feature = "raw"), ignore = "needs raw")]
    #[test]
    fn a_fixtures_developed_exif_is_the_files_own() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/images/raw_test.CR2");
        let data = std::fs::read(path).expect("tests/images/raw_test.CR2");
        let file = exif::read(&data).unwrap();
        let handle = Handle::open(&data, 0).unwrap();
        let blob = Captured::from_handle(&handle)
            .blob(&handle.info().unwrap())
            .unwrap();
        let out = exif::read(&blob).unwrap();
        for tag in [MAKE, MODEL] {
            assert!(Exif::find(&file.root, tag).is_some());
            assert_eq!(Exif::find(&out.root, tag), Exif::find(&file.root, tag));
        }
        assert!(Exif::find(&out.root, ORIENTATION).is_none());
        let (want, got) = (file.exif.unwrap(), out.exif.unwrap());
        assert!(Exif::find(&want, 0x829A).is_some());
        assert_eq!(Exif::find(&got, 0x829A), Exif::find(&want, 0x829A));
        assert!(Exif::find(&got, 0x9000).is_some());
        assert!(Exif::find(&got, MAKER_NOTE).is_none());
        assert_eq!(out.gps.is_some(), file.gps.is_some_and(|g| !g.is_empty()));
    }

    #[test]
    fn libraws_tag_flags_name_the_directory() {
        assert_eq!(ifd_of(0x829A), Some(Ifd::Exif));
        assert_eq!(ifd_of(0x10_010F), Some(Ifd::Root));
        assert_eq!(ifd_of(0x20_0110), Some(Ifd::Root));
        assert_eq!(ifd_of(0x3_010F), Some(Ifd::Root));
        assert_eq!(ifd_of(0x5_0002), Some(Ifd::Gps));
        // Kodak, Interop, SR2, CR3's CMT3 and CTMD are not EXIF directories.
        for tag in [0x2_0001, 0x4_0001, 0x6_7200, 0x7_927C, 0x18_927C] {
            assert_eq!(ifd_of(tag), None, "{tag:#x}");
        }
    }
}
