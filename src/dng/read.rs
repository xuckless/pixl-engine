//! PIXL's own DNG reader, written from the DNG specification 1.7.1.0.
//!
//! **The raw image** is the one directory (IFD0, or a SubIFD at any depth)
//! whose NewSubfileType is 0 and whose PhotometricInterpretation is CFA
//! (32803) or LinearRaw (34892); a file holding two is refused by name.
//! Strips and tiles, decoded tile by tile on the caller's threads:
//!
//! - **1, uncompressed**: 8, 16 or 32-bit float samples in the file's byte
//!   order, or any other depth up to 16 packed most significant bit first,
//!   each row starting on a byte (the spec's FillOrder 1);
//! - **7, lossless JPEG** (`super::ljpeg`), whose frame need only hold the
//!   tile's samples, in any width, height and component count;
//! - **8, deflate**, with the TIFF horizontal predictor (2), its X2 and X4
//!   forms (34892, 34893) and the floating-point predictors (3, 34894,
//!   34895: byte planes, most significant first, differenced across the row
//!   with a step of the samples per pixel times 1, 2 or 4), integer or
//!   16, 24 and 32-bit float samples;
//! - **34892, lossy JPEG** (libjpeg-turbo, 8-bit), and **52546, JPEG XL**
//!   (libjxl, integers at the codestream's bit depth or 16-bit floats).
//!
//! Floating-point samples stay floats ([`SampleData::F32`]); nothing is
//! requantised.
//!
//! **Levels** (chapter 5): the LinearizationTable maps each stored integer
//! (a value past its end takes its last entry); black is BlackLevel, a
//! pattern of BlackLevelRepeatDim per sample whose origin is the ActiveArea's
//! top-left corner, plus BlackLevelDeltaH per active column and
//! BlackLevelDeltaV per active row; the scale is `1 / (WhiteLevel − the
//! plane's largest black)`, the largest black found the DNG SDK's way (each
//! pattern phase plus the largest deltas in its row and column phase).
//! [`Sensor`]'s white is stated per position as `black + (WhiteLevel −
//! largest black)`, so `(v − black) / (white − black)` is the spec's scale.
//!
//! **Colour** (chapter 6): XYZ → camera = AnalogBalance × CameraCalibration
//! × ColorMatrix per illuminant (one, two, or DNG 1.6's three), the
//! calibration only when CameraCalibrationSignature equals
//! ProfileCalibrationSignature (both absent counts as equal); an illuminant
//! of 255 takes its temperature from IlluminantData's chromaticity (a
//! spectral IlluminantData leaves its matrix out). The as-shot neutral is
//! AsShotNeutral, or AsShotWhiteXY through the matrix at its temperature.
//!
//! **Geometry**: the CFA pattern's origin is the ActiveArea's top-left
//! corner, as the black pattern's is; DefaultCropOrigin is relative to it.
//! [`Sensor`] holds both tiles anchored at the stored image's `(0, 0)`.
//!
//! **Interleaved storage**: RowInterleaveFactor and ColumnInterleaveFactor
//! (DNG 1.7's way of storing a mosaic's colour planes together for JPEG
//! XL) are undone over the whole stored image after its tiles are placed,
//! field by field as [`field_order`] states.
//!
//! **Refused by name**: staggered CFA layouts and sub-tile blocks (storage
//! layouts PIXL does not undo), signed or
//! 32-bit integer samples, a bit depth the compression does not allow, and
//! a BackwardVersion newer than 1.7. Opcode lists are reported
//! (`DngInfo`), never run.

use std::borrow::Cow;
use std::io::Read;

use super::container::{Ifd, Place, Tiff, err};
use super::ljpeg;
use super::opcode::{self, opcode_ids, opcodes};
use crate::color::mask::MaskBounds;
use crate::demosaic::Cfa;
use crate::error::PixlError;
use crate::exif::{Exif, Field};
use crate::image::Image;
use crate::limits::{Cap, Limits};
use crate::metadata::Meta;
use crate::raw::profile;
use crate::raw::sensor::{
    Area, CameraMatrix, Illuminant, Layout, Levels, SampleData, Samples, Sensor,
};
use crate::request::{Depth, DngOpcodeLine, DngOpcodes};
use crate::source_info::{DngCell, DngGeometry, DngInfo};

/// What `RawReport::decoder` names.
pub(crate) const READER: &str = "PIXL DNG reader (DNG 1.7.1)";

pub(crate) mod tag {
    pub const NEW_SUBFILE_TYPE: u16 = 254;
    pub const IMAGE_WIDTH: u16 = 256;
    pub const IMAGE_LENGTH: u16 = 257;
    pub const BITS_PER_SAMPLE: u16 = 258;
    pub const COMPRESSION: u16 = 259;
    pub const PHOTOMETRIC: u16 = 262;
    pub const MAKE: u16 = 271;
    pub const MODEL: u16 = 272;
    pub const STRIP_OFFSETS: u16 = 273;
    pub const ORIENTATION: u16 = 274;
    pub const SAMPLES_PER_PIXEL: u16 = 277;
    pub const ROWS_PER_STRIP: u16 = 278;
    pub const STRIP_BYTE_COUNTS: u16 = 279;
    pub const PLANAR_CONFIGURATION: u16 = 284;
    pub const PREDICTOR: u16 = 317;
    pub const TILE_WIDTH: u16 = 322;
    pub const TILE_LENGTH: u16 = 323;
    pub const TILE_OFFSETS: u16 = 324;
    pub const TILE_BYTE_COUNTS: u16 = 325;
    pub const SAMPLE_FORMAT: u16 = 339;
    pub const JPEG_TABLES: u16 = 347;
    pub const CFA_REPEAT_PATTERN_DIM: u16 = 33421;
    pub const CFA_PATTERN: u16 = 33422;
    pub const DNG_VERSION: u16 = 50706;
    pub const DNG_BACKWARD_VERSION: u16 = 50707;
    pub const UNIQUE_CAMERA_MODEL: u16 = 50708;
    pub const CFA_PLANE_COLOR: u16 = 50710;
    pub const CFA_LAYOUT: u16 = 50711;
    pub const LINEARIZATION_TABLE: u16 = 50712;
    pub const BLACK_LEVEL_REPEAT_DIM: u16 = 50713;
    pub const BLACK_LEVEL: u16 = 50714;
    pub const BLACK_LEVEL_DELTA_H: u16 = 50715;
    pub const BLACK_LEVEL_DELTA_V: u16 = 50716;
    pub const WHITE_LEVEL: u16 = 50717;
    pub const DEFAULT_SCALE: u16 = 50718;
    pub const DEFAULT_CROP_ORIGIN: u16 = 50719;
    pub const DEFAULT_CROP_SIZE: u16 = 50720;
    pub const COLOR_MATRIX: [u16; 3] = [50721, 50722, 52531];
    pub const CAMERA_CALIBRATION: [u16; 3] = [50723, 50724, 52530];
    pub const ANALOG_BALANCE: u16 = 50727;
    pub const AS_SHOT_NEUTRAL: u16 = 50728;
    pub const AS_SHOT_WHITE_XY: u16 = 50729;
    pub const NOISE_PROFILE: u16 = 51041;
    pub const BASELINE_EXPOSURE: u16 = 50730;
    pub const DNG_PRIVATE_DATA: u16 = 50740;
    pub const CALIBRATION_ILLUMINANT: [u16; 3] = [50778, 50779, 52529];
    pub const ILLUMINANT_DATA: [u16; 3] = [52533, 52534, 52535];
    pub const ORIGINAL_RAW_FILE_NAME: u16 = 50827;
    pub const ORIGINAL_RAW_FILE_DATA: u16 = 50828;
    pub const ACTIVE_AREA: u16 = 50829;
    pub const CAMERA_CALIBRATION_SIGNATURE: u16 = 50931;
    pub const PROFILE_CALIBRATION_SIGNATURE: u16 = 50932;
    pub const FORWARD_MATRIX: [u16; 3] = [50964, 50965, 52532];
    pub const PREVIEW_COLOR_SPACE: u16 = 50970;
    pub const ORIGINAL_RAW_FILE_DIGEST: u16 = 50973;
    pub const SUB_TILE_BLOCK_SIZE: u16 = 50974;
    pub const ROW_INTERLEAVE_FACTOR: u16 = 50975;
    pub const OPCODE_LIST: [u16; 3] = [51008, 51009, 51022];
    pub const COLUMN_INTERLEAVE_FACTOR: u16 = 52547;
}

const CFA: u16 = 32803;
const LINEAR_RAW: u16 = 34892;
/// A tile's codestream may frame more than its place (a padded or
/// whole-strip frame is cut to it), up to this many times the image's first
/// tile or strip, and never less than the floor: the bound holds before a
/// codestream's own stated size is allocated.
const CODESTREAM_OVERSIZE: usize = 4;
const CODESTREAM_FLOOR_SAMPLES: usize = 1 << 16;

fn unsupported(detail: impl std::fmt::Display) -> PixlError {
    PixlError::unsupported("raw decode", format!("a DNG {detail}"))
}

/// Whether `data` is a DNG: a TIFF structure whose IFD0 states a DNGVersion.
pub(crate) fn is_dng(data: &[u8]) -> bool {
    Tiff::parse(data).is_ok_and(|t| t.root().get(tag::DNG_VERSION).is_some())
}

/// A DNG's structure, read without decoding a sample.
pub(crate) struct Dng<'a> {
    pub tiff: Tiff<'a>,
    /// The raw image's directory, an index into `tiff.ifds`.
    raw: usize,
    pub version: [u8; 4],
}

/// How the raw image's samples are stored.
#[derive(Debug, Clone)]
struct Storage {
    width: usize,
    height: usize,
    spp: usize,
    bits: u32,
    float: bool,
    compression: u16,
    /// Compression 7 holding a baseline (DCT) JPEG rather than a lossless
    /// one: 8-bit YCbCr or grey, as the spec tells them apart.
    baseline: bool,
    predictor: u16,
    /// Each strip or tile: its place in the image, its decoded size, and
    /// its bytes in the file.
    tiles: Vec<TileRef>,
    jpeg_tables: Option<(usize, usize)>,
    /// RowInterleaveFactor and ColumnInterleaveFactor: the stored image's
    /// rows and columns in that many fields ([`field_order`]), `(1, 1)`
    /// for an image stored as it lies.
    interleave: (usize, usize),
}

/// The order an image of `n` rows (or columns) is stored in under an
/// interleave factor of `factor`: entry `i` is the image's row stored at
/// position `i`. Field `f` holds rows `f, f + factor, f + 2·factor, …`,
/// the fields one after another (the DNG SDK's row-interleaved image);
/// `factor` 1 is the identity.
pub(crate) fn field_order(n: usize, factor: usize) -> Vec<usize> {
    let factor = factor.max(1);
    (0..factor).flat_map(|f| (f..n).step_by(factor)).collect()
}

#[derive(Debug, Clone, Copy)]
struct TileRef {
    x: usize,
    y: usize,
    /// The size the tile decodes to (a tile's full size; a strip's rows).
    width: usize,
    height: usize,
    offset: usize,
    len: usize,
}

/// The raw image's size and depth, as `probe` reports it.
pub(crate) struct Geometry {
    pub width: u32,
    pub height: u32,
    pub spp: u8,
    pub bits: u8,
    /// Colours: CFAPlaneColor's count for a CFA, the samples per pixel for
    /// LinearRaw.
    pub planes: usize,
}

/// One decoded image of a directory, interleaved.
pub(crate) struct Raster {
    pub width: usize,
    pub height: usize,
    pub spp: usize,
    pub data: SampleData<'static>,
}

impl<'a> Dng<'a> {
    /// Read `data`'s directories and find its raw image.
    pub(crate) fn parse(data: &'a [u8]) -> Result<Dng<'a>, PixlError> {
        let tiff = Tiff::parse(data)?;
        let root = tiff.root();
        let version = root
            .get(tag::DNG_VERSION)
            .and_then(|e| tiff.uints(e))
            .filter(|v| v.len() == 4)
            .ok_or_else(|| err("IFD0 states no DNGVersion"))?;
        let version: [u8; 4] = std::array::from_fn(|i| version[i] as u8);
        if let Some(back) = root
            .get(tag::DNG_BACKWARD_VERSION)
            .and_then(|e| tiff.uints(e))
            .filter(|v| v.len() == 4)
            && (back[0], back[1]) > (1, 7)
        {
            return Err(unsupported(format!(
                "that asks for a reader of DNG {}.{}.{}.{} or later (PIXL reads 1.7.1)",
                back[0], back[1], back[2], back[3]
            )));
        }
        let candidates: Vec<usize> = tiff
            .ifds
            .iter()
            .enumerate()
            .filter(|(_, ifd)| ifd.place != Place::Exif)
            .filter(|(_, ifd)| tiff.number(ifd, tag::NEW_SUBFILE_TYPE).unwrap_or(0.0) == 0.0)
            .filter(|(_, ifd)| {
                matches!(
                    tiff.number(ifd, tag::PHOTOMETRIC).map(|p| p as u16),
                    Some(CFA | LINEAR_RAW)
                )
            })
            .map(|(i, _)| i)
            .collect();
        let raw = match candidates.as_slice() {
            [one] => *one,
            [] => {
                return Err(err(
                    "no raw image (no directory with NewSubfileType 0 and a CFA or LinearRaw photometric interpretation)",
                ));
            }
            many => {
                return Err(PixlError::unsupported(
                    "raw frames",
                    format!(
                        "this DNG holds {} raw images; PIXL will not pick one silently",
                        many.len()
                    ),
                ));
            }
        };
        Ok(Dng { tiff, raw, version })
    }

    pub(crate) fn raw_ifd(&self) -> &Ifd {
        &self.tiff.ifds[self.raw]
    }

    fn root(&self) -> &Ifd {
        self.tiff.root()
    }

    fn number(&self, ifd: &Ifd, tag: u16) -> Option<f64> {
        self.tiff.number(ifd, tag)
    }

    fn reals(&self, ifd: &Ifd, tag: u16) -> Option<Vec<f64>> {
        ifd.get(tag).and_then(|e| self.tiff.reals(e))
    }

    fn uints(&self, ifd: &Ifd, tag: u16) -> Option<Vec<u64>> {
        ifd.get(tag).and_then(|e| self.tiff.uints(e))
    }

    /// The EXIF orientation IFD0 states (1 when absent or out of range);
    /// it applies to every image in the file.
    pub(crate) fn orientation(&self) -> u16 {
        self.number(self.root(), tag::ORIENTATION)
            .map(|v| v as u16)
            .filter(|v| (1..=8).contains(v))
            .unwrap_or(1)
    }

    /// The camera as PIXL's camera database knows a DNG's: its IFD0 Make
    /// and Model.
    pub(crate) fn camera_name(&self) -> Option<crate::raw::database::CameraName> {
        let (make, model, _) = self.camera();
        crate::raw::database::CameraName::new(
            crate::source_info::CameraNameForm::Exif,
            make.as_deref().unwrap_or(""),
            model.as_deref().unwrap_or(""),
        )
    }

    /// The camera's Make and Model (IFD0's), and UniqueCameraModel.
    pub(crate) fn camera(&self) -> (Option<String>, Option<String>, Option<String>) {
        let text = |t: u16| self.root().get(t).and_then(|e| self.tiff.text(e));
        (
            text(tag::MAKE),
            text(tag::MODEL),
            text(tag::UNIQUE_CAMERA_MODEL),
        )
    }

    /// An IFD0 entry as a field in native byte order.
    pub(crate) fn field(&self, ifd: &Ifd, tag: u16) -> Option<Field> {
        let e = ifd.get(tag)?;
        crate::exif::field_from_stored(tag, e.kind, self.tiff.bytes(e), self.tiff.big)
    }

    /// An entry's bytes as stored.
    pub(crate) fn stored(&self, ifd: &Ifd, tag: u16) -> Option<&'a [u8]> {
        ifd.get(tag).map(|e| self.tiff.bytes(e))
    }

    /// What `probe` reports about the file as a DNG.
    pub(crate) fn info(&self) -> DngInfo {
        let raw = self.raw_ifd();
        let compression = self
            .number(raw, tag::COMPRESSION)
            .map(|c| c as u16)
            .unwrap_or(1);
        let opcodes = |i: usize| -> Vec<u32> {
            self.stored(raw, tag::OPCODE_LIST[i])
                .map(opcode_ids)
                .unwrap_or_default()
        };
        let v = self.version;
        DngInfo {
            version: format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]),
            compression: compression_name(compression).to_string(),
            linear: self.number(raw, tag::PHOTOMETRIC) == Some(f64::from(LINEAR_RAW)),
            floating_point: self.number(raw, tag::SAMPLE_FORMAT) == Some(3.0),
            // A BaselineExposure that is not a number reads as none.
            baseline_exposure: self
                .number(self.root(), tag::BASELINE_EXPOSURE)
                .map(|v| v as f32)
                .filter(|v| v.is_finite()),
            has_forward_matrix: tag::FORWARD_MATRIX
                .iter()
                .any(|&t| self.root().get(t).is_some()),
            opcodes1: opcodes(0),
            opcodes2: opcodes(1),
            opcodes3: opcodes(2),
            opcode_list3: self
                .stored(raw, tag::OPCODE_LIST[2])
                .map(opcode::describe)
                .unwrap_or_default(),
            geometry: self.frame_geometry().ok(),
        }
    }

    /// The raw image's stored size, samples per pixel, bit depth and colour
    /// planes, read without decoding.
    pub(crate) fn geometry(&self) -> Result<Geometry, PixlError> {
        let raw = self.raw_ifd();
        let s = self.storage(raw)?;
        let planes = if self.number(raw, tag::PHOTOMETRIC) == Some(f64::from(CFA)) {
            self.uints(raw, tag::CFA_PLANE_COLOR)
                .map(|p| p.len())
                .unwrap_or(3)
        } else {
            s.spp
        };
        Ok(Geometry {
            width: s.width as u32,
            height: s.height as u32,
            spp: s.spp as u8,
            bits: s.bits.min(32) as u8,
            planes,
        })
    }

    /// Refuse photosites that are not square (DefaultScale other than 1:1),
    /// which a develop would stretch: PIXL does not resample a mosaic.
    pub(crate) fn refuse_non_square(&self) -> Result<(), PixlError> {
        match self.reals(self.raw_ifd(), tag::DEFAULT_SCALE).as_deref() {
            // Negated form: NaN comparisons are false, so `> 1e-9` let a
            // mistyped FLOAT/DOUBLE DefaultScale of NaN pass as square.
            Some([h, v]) if !((h - 1.0).abs() <= 1e-9 && (v - 1.0).abs() <= 1e-9) => {
                Err(unsupported(format!(
                    "whose photosites are not square (DefaultScale {h}:{v}); PIXL does not \
                     resample a mosaic — use RawMode::EmbeddedPreview"
                )))
            }
            _ => Ok(()),
        }
    }

    /// How a directory's samples are stored.
    fn storage(&self, ifd: &Ifd) -> Result<Storage, PixlError> {
        let width = self.number(ifd, tag::IMAGE_WIDTH).unwrap_or(0.0) as usize;
        let height = self.number(ifd, tag::IMAGE_LENGTH).unwrap_or(0.0) as usize;
        if width == 0 || height == 0 || width > 1 << 17 || height > 1 << 17 {
            return Err(err(format!("an image of {width}×{height}")));
        }
        let spp = self.number(ifd, tag::SAMPLES_PER_PIXEL).unwrap_or(1.0) as usize;
        if !(1..=4).contains(&spp) {
            return Err(unsupported(format!("image of {spp} samples per pixel")));
        }
        let bits = self.uints(ifd, tag::BITS_PER_SAMPLE).unwrap_or(vec![1]);
        let Some(&first) = bits.first() else {
            return Err(err("a BitsPerSample with no values"));
        };
        if bits.iter().any(|&b| b != first) {
            return Err(unsupported(format!(
                "image whose samples differ in depth ({bits:?})"
            )));
        }
        let bits = first as u32;
        let format = self.number(ifd, tag::SAMPLE_FORMAT).unwrap_or(1.0) as u16;
        let float = match format {
            1 => false,
            3 => true,
            other => {
                return Err(unsupported(format!(
                    "image of SampleFormat {other} (signed integers)"
                )));
            }
        };
        if spp > 1 && self.number(ifd, tag::PLANAR_CONFIGURATION).unwrap_or(1.0) != 1.0 {
            return Err(unsupported(
                "image stored plane by plane (PlanarConfiguration 2)",
            ));
        }
        let compression = self.number(ifd, tag::COMPRESSION).unwrap_or(1.0) as u16;
        let predictor = self.number(ifd, tag::PREDICTOR).unwrap_or(1.0) as u16;
        let jpeg_tables = ifd.get(tag::JPEG_TABLES).map(|e| (e.at, e.len()));

        let tiles: Vec<TileRef> = if let (Some(tw), Some(th), Some(offsets), Some(counts)) = (
            self.number(ifd, tag::TILE_WIDTH),
            self.number(ifd, tag::TILE_LENGTH),
            self.uints(ifd, tag::TILE_OFFSETS),
            self.uints(ifd, tag::TILE_BYTE_COUNTS),
        ) {
            let (tw, th) = (tw as usize, th as usize);
            if tw == 0 || th == 0 || tw > 1 << 16 || th > 1 << 16 {
                return Err(err(format!("tiles of {tw}×{th}")));
            }
            let across = width.div_ceil(tw);
            let down = height.div_ceil(th);
            if offsets.len() < across * down || counts.len() < across * down {
                return Err(err(format!(
                    "{} tile offsets for {across}×{down} tiles",
                    offsets.len().min(counts.len())
                )));
            }
            (0..across * down)
                .map(|i| TileRef {
                    x: (i % across) * tw,
                    y: (i / across) * th,
                    width: tw,
                    height: th,
                    offset: offsets[i] as usize,
                    len: counts[i] as usize,
                })
                .collect()
        } else {
            let offsets = self
                .uints(ifd, tag::STRIP_OFFSETS)
                .ok_or_else(|| err("an image with neither strips nor tiles"))?;
            let counts = self
                .uints(ifd, tag::STRIP_BYTE_COUNTS)
                .ok_or_else(|| err("strips with no byte counts"))?;
            let rows = self
                .number(ifd, tag::ROWS_PER_STRIP)
                .map(|r| r as usize)
                .filter(|&r| r > 0)
                .unwrap_or(height)
                .min(height);
            let n = height.div_ceil(rows);
            if offsets.len() < n || counts.len() < n {
                return Err(err(format!(
                    "{} strips for {n}",
                    offsets.len().min(counts.len())
                )));
            }
            (0..n)
                .map(|i| TileRef {
                    x: 0,
                    y: i * rows,
                    width,
                    height: rows.min(height - i * rows),
                    offset: offsets[i] as usize,
                    len: counts[i] as usize,
                })
                .collect()
        };
        for t in &tiles {
            if t.offset
                .checked_add(t.len)
                .is_none_or(|end| end > self.tiff.data.len())
            {
                return Err(err("a strip or tile lies past the end of the file"));
            }
        }
        let photometric = self.number(ifd, tag::PHOTOMETRIC).unwrap_or(0.0) as u16;
        let factor = |t: u16, n: usize, what: &str| -> Result<usize, PixlError> {
            match self.number(ifd, t) {
                None => Ok(1),
                Some(f) if f >= 1.0 && f.fract() == 0.0 && f as usize <= n => Ok(f as usize),
                Some(f) => Err(err(format!(
                    "a {what} of {f} for {n} {}",
                    if t == tag::ROW_INTERLEAVE_FACTOR {
                        "rows"
                    } else {
                        "columns"
                    }
                ))),
            }
        };
        let interleave = (
            factor(tag::ROW_INTERLEAVE_FACTOR, height, "RowInterleaveFactor")?,
            factor(
                tag::COLUMN_INTERLEAVE_FACTOR,
                width,
                "ColumnInterleaveFactor",
            )?,
        );
        Ok(Storage {
            width,
            height,
            spp,
            bits,
            float,
            compression,
            baseline: compression == 7 && bits == 8 && matches!(photometric, 1 | 6),
            predictor,
            tiles,
            jpeg_tables,
            interleave,
        })
    }

    /// Refuse a directory's image `cap` does not admit (Pass 58): its
    /// stored size, and each strip's or tile's, each of which is decoded
    /// into a buffer of its own. Nothing is decoded.
    pub(crate) fn check_size(&self, ifd: &Ifd, cap: Cap<'_>) -> Result<(), PixlError> {
        let s = self.storage(ifd)?;
        cap.check(s.width as u64, s.height as u64)?;
        if let Some(t) = s.tiles.first() {
            cap.check(t.width as u64, t.height as u64)?;
        }
        Ok(())
    }

    /// Decode a directory's image, tile by tile on `threads` threads, in
    /// tile order (each tile's samples are its own, so the result does not
    /// depend on the count).
    pub(crate) fn raster(&self, ifd: &Ifd, threads: usize) -> Result<Raster, PixlError> {
        let s = self.storage(ifd)?;
        self.raster_of(&s, threads)
    }

    fn raster_of(&self, s: &Storage, threads: usize) -> Result<Raster, PixlError> {
        let s = s.clone();
        check_compression(&s)?;
        let total = s.width * s.height * s.spp;
        let mut out = if s.float {
            SampleData::F32(vec![0f32; total])
        } else {
            SampleData::U16(Cow::Owned(vec![0u16; total]))
        };
        let tables = s.jpeg_tables.map(|(at, len)| &self.tiff.data[at..at + len]);
        // A batch of tiles at a time bounds what is held twice.
        let batch = threads.max(1) * 4;
        for chunk in s.tiles.chunks(batch) {
            let decoded = crate::par::map_ranges_min(
                chunk.len(),
                1,
                &crate::par::Threads::Scoped(threads as u32),
                |first, count| {
                    chunk[first..first + count]
                        .iter()
                        .map(|t| decode_tile(self.tiff.data, &s, t, tables, self.tiff.big))
                        .collect::<Vec<_>>()
                },
            );
            for (t, d) in chunk.iter().zip(decoded.into_iter().flatten()) {
                place(&mut out, &s, t, d?)?;
            }
        }
        if s.interleave != (1, 1) {
            out = deinterleave(out, &s);
        }
        // A float raster must hold numbers (Pass 98): read as they stand,
        // never zeroed or clamped for the caller.
        if let SampleData::F32(v) = &out {
            let bytes: &[u8] = bytemuck::cast_slice(v);
            crate::sanity::file_f32(
                crate::request::InputFormat::Raw,
                bytes,
                s.spp,
                s.width as u32,
                threads,
            )?;
        }
        Ok(Raster {
            width: s.width,
            height: s.height,
            spp: s.spp,
            data: out,
        })
    }

    /// The raw image, decoded and linearised, as a [`Sensor`], with a
    /// report line per opcode of OpcodeList1 and OpcodeList2.
    ///
    /// With `opcodes` (a develop), the two lists run as [`DngOpcodes`]
    /// says, in the reader over the whole frame (Pass 60; `opcode` states
    /// each opcode): OpcodeList1 on the values as stored, before the
    /// LinearizationTable; OpcodeList2 on linear reference values, which
    /// leaves the frame in floats, black 0 and white 1. The value maps
    /// (MapTable, MapPolynomial) run under `Skip` too: they say what the
    /// stored values mean, as a LinearizationTable does. Every opcode is
    /// decided before a sample is touched, so a refusal costs no decode
    /// work after the raster's. Without `opcodes` (the DNG writer) nothing
    /// runs, and the writer copies the lists.
    pub(crate) fn sensor(
        &self,
        threads: usize,
        opcodes: Option<DngOpcodes>,
    ) -> Result<(Sensor<'static>, Vec<DngOpcodeLine>), PixlError> {
        let raw = self.raw_ifd();
        if self
            .uints(raw, tag::SUB_TILE_BLOCK_SIZE)
            .is_some_and(|v| v.iter().any(|&b| b != 1))
        {
            return Err(unsupported("stored in sub-tile blocks (SubTileBlockSize)"));
        }
        let photometric = self.number(raw, tag::PHOTOMETRIC).unwrap_or(0.0) as u16;
        let storage = self.storage(raw)?;
        let mut raster = self.raster_of(&storage, threads)?;
        let (width, height, spp) = (raster.width, raster.height, raster.spp);
        // ── the active area ──────────────────────────────────────────────────
        let full = Area {
            x: 0,
            y: 0,
            width,
            height,
        };
        let active = self.active_area(raw, full)?;

        // ── the layout ───────────────────────────────────────────────────────
        let (layout, planes) = match (photometric, spp) {
            (CFA, 1) => {
                let (cfa, planes) = self.cfa(raw, active)?;
                (Layout::Cfa(cfa), planes)
            }
            (CFA, n) => return Err(unsupported(format!("CFA image of {n} samples per pixel"))),
            (_, 1) => (Layout::Mono, 1),
            (_, n @ (3 | 4)) => (Layout::Linear { channels: n }, n),
            (_, n) => {
                return Err(unsupported(format!(
                    "LinearRaw image of {n} samples per pixel"
                )));
            }
        };

        // ── the opcode lists, decided before a sample is touched ──────────────
        let bayer =
            matches!(&layout, Layout::Cfa(c) if c.layout() == Some(crate::demosaic::Layout::Bayer));
        let integer_source = !raster.data_is_float();
        let list = |i: usize| self.stored(raw, tag::OPCODE_LIST[i]).unwrap_or(&[]);
        let (plan1, plan2) = match opcodes {
            Some(o) => (
                opcode::plan(1, list(0), o.list1, bayer, !integer_source)?,
                opcode::plan(2, list(1), o.list2, bayer, true)?,
            ),
            None => (Vec::new(), Vec::new()),
        };

        // ── OpcodeList1, on the values as stored ─────────────────────────────
        let (mut lines, trim1) = if opcode::any_runs(&plan1) {
            let frame = opcode::Frame {
                width,
                spp,
                view: full,
                float: !integer_source,
                integer_source,
            };
            let (lines, view) = opcode::run(1, plan1, &mut raster.data, frame, threads)?;
            (lines, (view != full).then_some(view))
        } else {
            (opcode::lines(plan1), None)
        };

        // ── linearisation ────────────────────────────────────────────────────
        if let Some(table) = self.uints(raw, tag::LINEARIZATION_TABLE) {
            let SampleData::U16(data) = &mut raster.data else {
                return Err(unsupported(
                    "with a LinearizationTable over floating-point samples",
                ));
            };
            let table: Vec<u16> = table.iter().map(|&v| v.min(65535) as u16).collect();
            if let Some(&last) = table.last() {
                crate::par::for_each_run(data.to_mut(), 1, threads, |_, run| {
                    for v in run {
                        *v = table.get(usize::from(*v)).copied().unwrap_or(last);
                    }
                });
            }
        }

        // ── levels ───────────────────────────────────────────────────────────
        let (black, white) = self.levels(
            raw,
            spp,
            active,
            (width, height),
            raster.data_is_float(),
            storage.bits,
        )?;

        // ── the default crop ─────────────────────────────────────────────────
        let crop = self.default_crop(raw, active)?;

        // ── colour ───────────────────────────────────────────────────────────
        let DngColour {
            mut matrices,
            mut analog_balance,
            mut neutral,
        } = self.colour(planes);
        // NoiseProfile: one `[S, O]` for every plane, or one per plane (in
        // the raw directory, or IFD0).
        let mut noise_profile = self
            .reals(raw, tag::NOISE_PROFILE)
            .or_else(|| self.reals(self.root(), tag::NOISE_PROFILE))
            .filter(|v| v.len() == 2 || v.len() == 2 * planes)
            .map(|v| {
                v.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| [p[0], p[1]])
                    .collect::<Vec<_>>()
            });
        if let Some(perm) = rgb_order(&self.plane_colours(raw, &layout)) {
            // A red/green/blue camera whose planes are stored in another
            // order: the mosaic was relabelled red, green, blue; so are the
            // camera's side of every matrix (the colour matrices' rows, the
            // calibrations' rows and columns, the forward matrices' columns),
            // the balance and the neutral, and each matrix is built again
            // from its relabelled parts.
            let permute = |v: &mut Vec<f64>| {
                let old = v.clone();
                for (code, &plane) in perm.iter().enumerate() {
                    v[code] = old[plane];
                }
            };
            if let Some(b) = &mut analog_balance {
                permute(b);
            }
            if let Some(n) = &mut neutral {
                permute(n);
            }
            if let Some(p) = noise_profile.as_mut().filter(|p| p.len() == perm.len()) {
                let old = p.clone();
                for (code, &plane) in perm.iter().enumerate() {
                    p[code] = old[plane];
                }
            }
            for m in &mut matrices {
                let rows = m.color_matrix.clone();
                for (code, &plane) in perm.iter().enumerate() {
                    m.color_matrix[code] = rows[plane];
                }
                m.calibration = m
                    .calibration
                    .map(|c| std::array::from_fn(|r| std::array::from_fn(|k| c[perm[r]][perm[k]])));
                m.forward = m
                    .forward
                    .map(|f| std::array::from_fn(|r| std::array::from_fn(|k| f[r][perm[k]])));
                let cc = m.calibration.map(|c| c.concat());
                m.xyz_to_camera =
                    profile::bake(&m.color_matrix, cc.as_deref(), analog_balance.as_deref());
            }
        }

        let per_pixel = spp;
        let mut sensor = Sensor {
            width,
            height,
            samples: Samples {
                data: raster.data,
                per_pixel,
                stride: width * per_pixel,
            },
            layout,
            active,
            crop,
            black,
            white,
            matrices,
            analog_balance,
            as_shot_neutral: neutral,
            noise_profile,
            decoder: READER.to_string(),
            camera: self.camera_name(),
        };

        if let Some(view) = trim1 {
            trim(&mut sensor, view)?;
        }

        // ── OpcodeList2, on linear reference values ──────────────────────────
        if opcode::any_runs(&plan2) {
            // The levels are held before they are divided by (Pass 98):
            // after this they read 0 and 1, and the later check would pass.
            crate::raw_scene::check_levels(&sensor)?;
            normalise(&mut sensor, threads);
            let frame = opcode::Frame {
                width: sensor.width,
                spp,
                view: sensor.active,
                float: true,
                integer_source,
            };
            let (lines2, view) = opcode::run(2, plan2, &mut sensor.samples.data, frame, threads)?;
            lines.extend(lines2);
            if view != sensor.active {
                trim(&mut sensor, view)?;
            }
        } else {
            lines.extend(opcode::lines(plan2));
        }
        Ok((sensor, lines))
    }

    /// The ActiveArea of the stored image `full` (all of it when the file
    /// states none), refused when it does not lie inside.
    fn active_area(&self, raw: &Ifd, full: Area) -> Result<Area, PixlError> {
        let active = match self.reals(raw, tag::ACTIVE_AREA).as_deref() {
            Some([top, left, bottom, right]) => {
                let (t, l, b, r) = (
                    *top as usize,
                    *left as usize,
                    *bottom as usize,
                    *right as usize,
                );
                Area {
                    x: l,
                    y: t,
                    width: r.saturating_sub(l),
                    height: b.saturating_sub(t),
                }
            }
            _ => full,
        };
        if !active.inside(full) {
            return Err(err(format!(
                "the ActiveArea {active:?} is not inside the {}×{} image",
                full.width, full.height
            )));
        }
        Ok(active)
    }

    /// The default crop in stored photosites (DefaultCropOrigin is relative
    /// to the ActiveArea), rounded and held inside it; `None` when there is
    /// none or it is the active area.
    fn default_crop(&self, raw: &Ifd, active: Area) -> Result<Option<Area>, PixlError> {
        Ok(
            match (
                self.reals(raw, tag::DEFAULT_CROP_ORIGIN).as_deref(),
                self.reals(raw, tag::DEFAULT_CROP_SIZE).as_deref(),
            ) {
                (origin, Some([w, h])) => {
                    let (ox, oy) = match origin {
                        Some([x, y]) => (x.round().max(0.0) as usize, y.round().max(0.0) as usize),
                        _ => (0, 0),
                    };
                    let x0 = active.x.saturating_add(ox);
                    let y0 = active.y.saturating_add(oy);
                    let x1 = x0
                        .saturating_add(w.round().max(0.0) as usize)
                        .min(active.x + active.width);
                    let y1 = y0
                        .saturating_add(h.round().max(0.0) as usize)
                        .min(active.y + active.height);
                    if x1 <= x0 || y1 <= y0 {
                        return Err(err("the DefaultCrop lies outside the ActiveArea"));
                    }
                    let c = Area {
                        x: x0,
                        y: y0,
                        width: x1 - x0,
                        height: y1 - y0,
                    };
                    (c != active).then_some(c)
                }
                _ => None,
            },
        )
    }

    /// Where the developed frame and OpcodeList3's image lie in the stored
    /// image, read without decoding (Pass 61): the stored size, the active
    /// area, the default crop as the develop keeps it, the half-size cell,
    /// the planes' colours and the orientation.
    pub(crate) fn frame_geometry(&self) -> Result<DngGeometry, PixlError> {
        let raw = self.raw_ifd();
        let s = self.storage(raw)?;
        let full = Area {
            x: 0,
            y: 0,
            width: s.width,
            height: s.height,
        };
        let active = self.active_area(raw, full)?;
        let crop = self.default_crop(raw, active)?;
        let photometric = self.number(raw, tag::PHOTOMETRIC).unwrap_or(0.0) as u16;
        let layout = match (photometric, s.spp) {
            (CFA, 1) => Layout::Cfa(self.cfa(raw, active)?.0),
            (_, 1) => Layout::Mono,
            (_, n) => Layout::Linear { channels: n },
        };
        let plane_colours = match &layout {
            Layout::Cfa(_) => self.plane_colours(raw, &layout),
            Layout::Mono => vec![1],
            Layout::Linear { channels } => (0..*channels as u8).collect(),
        };
        let bounds = |a: Area| MaskBounds {
            x: a.x as u32,
            y: a.y as u32,
            width: a.width as u32,
            height: a.height as u32,
        };
        Ok(DngGeometry {
            stored_width: s.width as u32,
            stored_height: s.height as u32,
            active_area: bounds(active),
            default_crop: crop.map(bounds),
            cell: crate::raw::bands::cell_grid_of(&layout).map(|g| DngCell {
                size: g.k as u32,
                x: g.ox as u32,
                y: g.oy as u32,
            }),
            plane_colours,
            orientation: self.orientation(),
        })
    }

    /// Where the developed frame lies after the opcode lists' TrimBounds
    /// under `opcodes` — the stored size, active area, default crop and
    /// half-size cell of the sensor [`Dng::sensor`] builds, read from the
    /// tags alone and in that sensor's coordinates: what a plan states for
    /// a develop of this file. Mirrors `sensor`'s two trims (List1 over the
    /// stored image, List2 over the active area it leaves).
    #[allow(clippy::type_complexity)]
    pub(crate) fn trimmed_geometry(
        &self,
        opcodes: crate::request::DngOpcodes,
    ) -> Result<
        (
            Area,
            Area,
            Option<Area>,
            Option<crate::raw::bands::CellGrid>,
            u16,
        ),
        PixlError,
    > {
        let raw = self.raw_ifd();
        let s = self.storage(raw)?;
        let full = Area {
            x: 0,
            y: 0,
            width: s.width,
            height: s.height,
        };
        let active = self.active_area(raw, full)?;
        let crop = self.default_crop(raw, active)?;
        let photometric = self.number(raw, tag::PHOTOMETRIC).unwrap_or(0.0) as u16;
        let layout = match (photometric, s.spp) {
            (CFA, 1) => Layout::Cfa(self.cfa(raw, active)?.0),
            (_, 1) => Layout::Mono,
            (_, n) => Layout::Linear { channels: n },
        };
        let bayer =
            matches!(&layout, Layout::Cfa(c) if c.layout() == Some(crate::demosaic::Layout::Bayer));
        let integer_source = !s.float;
        let list = |i: usize| self.stored(raw, tag::OPCODE_LIST[i]).unwrap_or(&[]);
        let inside = |a: Area, rect: Area| -> Option<Area> {
            let (x0, y0) = (a.x.max(rect.x), a.y.max(rect.y));
            let (x1, y1) = (
                (a.x + a.width).min(rect.x + rect.width),
                (a.y + a.height).min(rect.y + rect.height),
            );
            (x1 > x0 && y1 > y0).then(|| Area {
                x: x0 - rect.x,
                y: y0 - rect.y,
                width: x1 - x0,
                height: y1 - y0,
            })
        };
        let shifted = |layout: Layout, x: usize, y: usize| match layout {
            Layout::Cfa(cfa) => Layout::Cfa(cfa.shifted(x, y)),
            other => other,
        };
        // OpcodeList1 over the stored image, then OpcodeList2 over the
        // active area it leaves, as in `sensor`.
        let plan1 = opcode::plan(1, list(0), opcodes.list1, bayer, !integer_source)?;
        let view = opcode::trimmed_view(&plan1, 1, full)?;
        let (mut size, mut active, mut crop, mut layout) = if view != full {
            let a = inside(active, view)
                .ok_or_else(|| err("a TrimBounds leaves none of the ActiveArea"))?;
            let c = crop.and_then(|c| inside(c, view)).filter(|c| *c != a);
            (view, a, c, shifted(layout, view.x, view.y))
        } else {
            (full, active, crop, layout)
        };
        let plan2 = opcode::plan(2, list(1), opcodes.list2, bayer, true)?;
        let view2 = opcode::trimmed_view(&plan2, 2, active)?;
        if view2 != active {
            let a = inside(active, view2)
                .ok_or_else(|| err("a TrimBounds leaves none of the ActiveArea"))?;
            crop = crop.and_then(|c| inside(c, view2)).filter(|c| *c != a);
            layout = shifted(layout, view2.x, view2.y);
            active = a;
            size = view2;
        }
        let cell = crate::raw::bands::cell_grid_of(&layout);
        Ok((size, active, crop, cell, self.orientation()))
    }

    /// Whether the raw image has both a LinearizationTable and an
    /// OpcodeList1, whose opcodes act on the values before the table maps
    /// them.
    pub(crate) fn opcodes_before_linearization(&self) -> bool {
        let raw = self.raw_ifd();
        raw.get(tag::LINEARIZATION_TABLE).is_some()
            && self
                .stored(raw, tag::OPCODE_LIST[0])
                .is_some_and(|l| !opcodes(l).is_empty())
    }

    /// A CFA's plane colours as the file orders them; `None` for LinearRaw.
    /// The writer keeps the order, so the source's per-plane tags still
    /// mean what they meant.
    pub(crate) fn cfa_plane_colours(&self) -> Option<Vec<u8>> {
        let raw = self.raw_ifd();
        (self.number(raw, tag::PHOTOMETRIC) == Some(f64::from(CFA)))
            .then(|| self.plane_colours(raw, &Layout::Cfa(placeholder_cfa())))
    }

    /// The colour codes of the raw image's planes (CFAPlaneColor; red,
    /// green, blue by default), for a CFA.
    fn plane_colours(&self, raw: &Ifd, layout: &Layout) -> Vec<u8> {
        match layout {
            Layout::Cfa(_) => self
                .uints(raw, tag::CFA_PLANE_COLOR)
                .map(|v| v.iter().map(|&c| c as u8).collect())
                .unwrap_or_else(|| vec![0, 1, 2]),
            _ => Vec::new(),
        }
    }

    /// The raw image's filter, if PIXL demosaics it (Bayer, X-Trans), read
    /// without decoding: what `probe` reports. `None` for LinearRaw or
    /// another filter.
    pub(crate) fn cfa_layout(&self) -> Option<crate::demosaic::Layout> {
        let raw = self.raw_ifd();
        if self.number(raw, tag::PHOTOMETRIC) != Some(f64::from(CFA)) {
            return None;
        }
        let origin = Area {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
        let (cfa, planes) = self.cfa(raw, origin).ok()?;
        (planes == 3).then(|| cfa.layout()).flatten()
    }

    /// The colour filter array, as a tile anchored at the stored image's
    /// `(0, 0)` (the file's is anchored at the ActiveArea's corner), and how
    /// many colours it holds.
    fn cfa(&self, raw: &Ifd, active: Area) -> Result<(Cfa, usize), PixlError> {
        if self.number(raw, tag::CFA_LAYOUT).unwrap_or(1.0) != 1.0 {
            return Err(unsupported(
                "with a staggered colour filter array (CFALayout other than 1)",
            ));
        }
        let dims = self
            .uints(raw, tag::CFA_REPEAT_PATTERN_DIM)
            .filter(|d| d.len() == 2)
            .ok_or_else(|| err("a CFA image with no CFARepeatPatternDim"))?;
        let (rows, cols) = (dims[0] as usize, dims[1] as usize);
        // Checked: header dims are u64s cast to usize, and the product is
        // the guard — a wrapping product (2^32 × 2^32 as LONG8) must refuse
        // here, not walk off an empty pattern below.
        let cells = rows.checked_mul(cols).filter(|&c| (1..=64).contains(&c));
        let Some(cells) = cells else {
            return Err(unsupported(format!("CFA pattern of {cols}×{rows}")));
        };
        let pattern = self
            .uints(raw, tag::CFA_PATTERN)
            .filter(|p| p.len() == cells)
            .ok_or_else(|| err("a CFAPattern that is not CFARepeatPatternDim's size"))?;
        let planes = self.plane_colours(raw, &Layout::Cfa(placeholder_cfa()));
        if !(1..=4).contains(&planes.len()) {
            return Err(unsupported(format!(
                "CFA of {} colour planes",
                planes.len()
            )));
        }
        let rgb = rgb_order(&planes);
        // The colour index of each cell: its plane, or for a red/green/blue
        // camera its colour (0 red, 1 green, 2 blue) whatever the planes'
        // order.
        let mut index = Vec::with_capacity(rows * cols);
        for &code in &pattern {
            let plane = planes
                .iter()
                .position(|&p| u64::from(p) == code)
                .ok_or_else(|| {
                    err(format!(
                        "CFAPattern names colour {code}, which CFAPlaneColor does not"
                    ))
                })?;
            index.push(if rgb.is_some() {
                planes[plane]
            } else {
                plane as u8
            });
        }
        let mut tile = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let pr = (r as i64 - active.y as i64).rem_euclid(rows as i64) as usize;
                let pc = (c as i64 - active.x as i64).rem_euclid(cols as i64) as usize;
                tile.push(index[pr * cols + pc]);
            }
        }
        let letters = if rgb.is_some() {
            *b"RGBE"
        } else {
            let mut l = *b"RGBE";
            for (i, &p) in planes.iter().enumerate() {
                l[i] = match p {
                    0 => b'R',
                    1 => b'G',
                    2 => b'B',
                    3 => b'C',
                    4 => b'M',
                    5 => b'Y',
                    6 => b'W',
                    _ => b'?',
                };
            }
            l
        };
        let cfa = Cfa::with_letters(cols, rows, tile, letters)
            .ok_or_else(|| unsupported("colour filter array PIXL cannot represent"))?;
        Ok((cfa, planes.len()))
    }

    /// Black and white per position and sample, as chapter 5 computes them.
    fn levels(
        &self,
        raw: &Ifd,
        spp: usize,
        active: Area,
        (width, height): (usize, usize),
        float: bool,
        bits: u32,
    ) -> Result<(Levels, Levels), PixlError> {
        let (br, bc) = match self.uints(raw, tag::BLACK_LEVEL_REPEAT_DIM).as_deref() {
            Some([r, c]) if *r > 0 && *c > 0 => (*r as usize, *c as usize),
            Some(_) => return Err(err("a BlackLevelRepeatDim with a zero")),
            None => (1, 1),
        };
        // Checked, as the CFA dims above: the product bounds the pattern
        // allocation below, so it may not wrap.
        let Some(cells) = br.checked_mul(bc).filter(|&c| c <= 4096) else {
            return Err(err(format!("a {bc}×{br} black-level pattern")));
        };
        let pattern = match self.reals(raw, tag::BLACK_LEVEL) {
            Some(v) if v.len() == cells * spp => v,
            // One value for every position and sample.
            Some(v) if v.len() == 1 => vec![v[0]; cells * spp],
            Some(v) if v.len() == spp && cells == 1 => v,
            Some(v) => {
                return Err(err(format!(
                    "{} BlackLevel values for a {bc}×{br} pattern of {spp} samples",
                    v.len()
                )));
            }
            None => vec![0.0; cells * spp],
        };
        let delta = |t: u16, len: usize| -> Result<Option<Vec<f64>>, PixlError> {
            match self.reals(raw, t) {
                Some(v) if v.len() == len => Ok(Some(v)),
                Some(v) => Err(err(format!(
                    "{} black-level deltas for {len} active rows or columns",
                    v.len()
                ))),
                None => Ok(None),
            }
        };
        let dh = delta(tag::BLACK_LEVEL_DELTA_H, active.width)?;
        let dv = delta(tag::BLACK_LEVEL_DELTA_V, active.height)?;
        let whites = match self.reals(raw, tag::WHITE_LEVEL) {
            Some(v) if v.len() == spp => v,
            Some(v) if v.len() == 1 => vec![v[0]; spp],
            Some(v) => {
                return Err(err(format!(
                    "{} WhiteLevel values for {spp} samples",
                    v.len()
                )));
            }
            None if float => vec![1.0; spp],
            None => vec![((1u64 << bits.min(32)) - 1) as f64; spp],
        };

        // Every level a number that survives `f32` (Pass 98): a NaN black
        // was dropped by `max` below and passed the range check, and a
        // DOUBLE beyond f32's range becomes infinite once cast.
        for (name, v) in [
            ("BlackLevel", Some(&pattern)),
            ("BlackLevelDeltaH", dh.as_ref()),
            ("BlackLevelDeltaV", dv.as_ref()),
            ("WhiteLevel", Some(&whites)),
        ] {
            if let Some(bad) = v.and_then(|v| v.iter().find(|x| !(**x as f32).is_finite())) {
                return Err(err(format!(
                    "a {name} of {bad}, which is not a number PIXL can hold"
                )));
            }
        }

        // The largest delta in each phase of the pattern, as the DNG SDK's
        // MaxBlackLevel takes them.
        let phase_max = |d: &Option<Vec<f64>>, period: usize| -> Vec<f64> {
            let mut m = vec![0.0f64; period];
            if let Some(d) = d {
                for (i, &v) in d.iter().enumerate() {
                    let p = &mut m[i % period];
                    *p = if i < period { v } else { p.max(v) };
                }
            }
            m
        };
        let (mh, mv) = (phase_max(&dh, bc), phase_max(&dv, br));

        // The tile, anchored at the stored image's (0, 0).
        let mut black = Vec::with_capacity(cells * spp);
        for r in 0..br {
            for c in 0..bc {
                let pr = (r as i64 - active.y as i64).rem_euclid(br as i64) as usize;
                let pc = (c as i64 - active.x as i64).rem_euclid(bc as i64) as usize;
                for s in 0..spp {
                    black.push(pattern[(pr * bc + pc) * spp + s]);
                }
            }
        }
        let mut white = Vec::with_capacity(black.len());
        for s in 0..spp {
            let mut max = f64::NEG_INFINITY;
            for pr in 0..br {
                for pc in 0..bc {
                    max = max.max(pattern[(pr * bc + pc) * spp + s] + mv[pr] + mh[pc]);
                }
            }
            let range = whites[s] - max;
            if range.is_nan() || range <= 0.0 {
                return Err(err(format!(
                    "the WhiteLevel {} is not above the largest black {max}",
                    whites[s]
                )));
            }
            white.push(whites[s] - max);
        }
        let white: Vec<f32> = black
            .chunks_exact(spp)
            .flat_map(|px| px.iter().zip(&white).map(|(b, range)| (b + range) as f32))
            .collect();
        let black: Vec<f32> = black.iter().map(|&v| v as f32).collect();
        // Deltas by stored row and column; zero outside the active area.
        let along = |d: Option<Vec<f64>>, len: usize, start: usize| -> Option<Vec<f32>> {
            d.map(|d| {
                let mut v = vec![0f32; len];
                for (i, x) in d.into_iter().enumerate() {
                    v[start + i] = x as f32;
                }
                v
            })
        };
        let rows = along(dv, height, active.y);
        let cols = along(dh, width, active.x);
        Ok((
            Levels {
                width: bc,
                height: br,
                samples: spp,
                values: black,
                rows: rows.clone(),
                cols: cols.clone(),
            },
            Levels {
                width: bc,
                height: br,
                samples: spp,
                values: white,
                rows,
                cols,
            },
        ))
    }

    /// The camera's matrices (XYZ → camera, `n` rows, per illuminant, as
    /// chapter 6 builds them, with the parts they were built from), the
    /// analog balance that took part, and its as-shot neutral. Read from
    /// IFD0 without decoding anything.
    pub(crate) fn colour(&self, n: usize) -> DngColour {
        let root = self.root();
        if n < 3 {
            return DngColour::default();
        }
        let text = |t: u16| {
            root.get(t)
                .and_then(|e| self.tiff.text(e))
                .unwrap_or_default()
        };
        let calibrate =
            text(tag::CAMERA_CALIBRATION_SIGNATURE) == text(tag::PROFILE_CALIBRATION_SIGNATURE);
        let balance = self
            .reals(root, tag::ANALOG_BALANCE)
            .filter(|b| b.len() == n && b.iter().all(|v| v.is_finite() && *v > 0.0));
        let mut out = Vec::new();
        let stated = (0..3)
            .filter(|&i| root.get(tag::COLOR_MATRIX[i]).is_some())
            .count();
        for i in 0..3 {
            let Some(cm) = self
                .reals(root, tag::COLOR_MATRIX[i])
                .filter(|m| m.len() == 3 * n)
            else {
                continue;
            };
            let code = self
                .number(root, tag::CALIBRATION_ILLUMINANT[i])
                .map(|c| c as u32)
                .unwrap_or(0);
            let (illuminant, kelvin) = match code {
                255 => {
                    let Some(xy) = self.illuminant_xy(i) else {
                        continue;
                    };
                    (Illuminant::Other, crate::raw_scene::kelvin_of(xy))
                }
                c => {
                    let Some(ill) = Illuminant::from_exif(c) else {
                        continue;
                    };
                    match ill.kelvin() {
                        Some(k) => (ill, k),
                        // An unknown light can only stand alone.
                        None if stated == 1 => (ill, 6500.0),
                        None => continue,
                    }
                }
            };
            let color_matrix: Vec<[f64; 3]> = cm
                .as_chunks::<3>()
                .0
                .iter()
                .map(|r| [r[0], r[1], r[2]])
                .collect();
            let cc = if calibrate {
                self.reals(root, tag::CAMERA_CALIBRATION[i])
                    .filter(|c| c.len() == n * n)
            } else {
                None
            };
            let m = profile::bake(&color_matrix, cc.as_deref(), balance.as_deref());
            // A three-colour camera's forward matrix: 3 × 3, finite.
            let forward = self
                .reals(root, tag::FORWARD_MATRIX[i])
                .filter(|f| n == 3 && f.len() == 9 && f.iter().all(|v| v.is_finite()))
                .map(|f| [[f[0], f[1], f[2]], [f[3], f[4], f[5]], [f[6], f[7], f[8]]]);
            if m.iter().flatten().all(|v| v.is_finite()) && m.iter().flatten().any(|v| *v != 0.0) {
                out.push(CameraMatrix {
                    illuminant,
                    kelvin,
                    xy: (illuminant == Illuminant::Other)
                        .then(|| self.illuminant_xy(i))
                        .flatten(),
                    xyz_to_camera: m,
                    color_matrix,
                    calibration: cc
                        .as_deref()
                        .filter(|_| n == 3)
                        .map(|c| [[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]]),
                    forward,
                    source: profile::parts(
                        &(i + 1).to_string(),
                        cc.is_some(),
                        balance.is_some(),
                        forward.is_some(),
                    ),
                });
            }
        }
        out.sort_by(|a, b| {
            a.kelvin
                .total_cmp(&b.kelvin)
                .then(a.illuminant.cmp(&b.illuminant))
        });
        // Every colour matrix has its forward matrix, or the forward path
        // is not taken (chapter 6: the forward matrices come as a set).
        if !out.iter().all(|m| m.forward.is_some()) {
            for m in &mut out {
                if m.forward.take().is_some() {
                    m.source = m.source.split("; ").next().unwrap_or_default().to_string();
                }
            }
        }

        let neutral = if let Some(v) = self
            .reals(root, tag::AS_SHOT_NEUTRAL)
            .filter(|v| v.len() == n && v.iter().all(|x| x.is_finite() && *x > 0.0))
        {
            Some(v)
        } else if let Some([x, y]) = self.reals(root, tag::AS_SHOT_WHITE_XY).as_deref() {
            neutral_of_xy(&out, [*x, *y])
        } else {
            None
        };
        DngColour {
            matrices: out,
            analog_balance: balance,
            neutral,
        }
    }

    /// IlluminantData `i`'s chromaticity; `None` when absent, malformed or
    /// spectral.
    fn illuminant_xy(&self, i: usize) -> Option<[f64; 2]> {
        let e = self.root().get(tag::ILLUMINANT_DATA[i])?;
        let b = self.tiff.bytes(e);
        let at = e.at;
        let kind = self.tiff.u16(at).ok()?;
        if kind != 0 || b.len() < 18 {
            return None;
        }
        let rational = |o: usize| -> Option<f64> {
            let (n, d) = (self.tiff.u32(at + o).ok()?, self.tiff.u32(at + o + 4).ok()?);
            (d != 0).then(|| f64::from(n) / f64::from(d))
        };
        let (x, y) = (rational(2)?, rational(10)?);
        (x > 0.0 && y > 0.0 && x + y < 1.0).then_some([x, y])
    }

    /// The developed frame's EXIF: IFD0's photographic tags, the Exif IFD
    /// (with any EXIF tags a TIFF/EP-style file put in IFD0 itself) and
    /// GPS, without Orientation or MakerNote.
    pub(crate) fn exif_fields(&self) -> Exif {
        let mut exif = crate::exif::read(self.tiff.data).unwrap_or_default();
        let lifted: Vec<Field> = exif
            .root
            .iter()
            .filter(|f| is_exif_ifd_tag(f.tag))
            .cloned()
            .collect();
        if !lifted.is_empty() {
            let sub = exif.exif.get_or_insert_with(Vec::new);
            for f in lifted {
                if Exif::find(sub, f.tag).is_none() {
                    sub.push(f);
                }
            }
        }
        exif
    }

    /// The preview directories (NewSubfileType 1, outside the EXIF), in the
    /// order [`Dng::preview`] tries them: the largest area first.
    fn preview_candidates(&self) -> Vec<(&Ifd, usize, usize)> {
        let mut candidates: Vec<(&Ifd, usize, usize)> = self
            .tiff
            .ifds
            .iter()
            .filter(|ifd| ifd.place != Place::Exif)
            .filter(|ifd| self.number(ifd, tag::NEW_SUBFILE_TYPE) == Some(1.0))
            .filter_map(|ifd| {
                let w = self.number(ifd, tag::IMAGE_WIDTH)? as usize;
                let h = self.number(ifd, tag::IMAGE_LENGTH)? as usize;
                Some((ifd, w, h))
            })
            .collect();
        candidates.sort_by_key(|(_, w, h)| std::cmp::Reverse(w * h));
        candidates
    }

    /// The previews as `probe` reports them (OBS-1), in [`Dng::preview`]'s
    /// order, read from their directories without decoding a sample: what
    /// they are stored as, their upright size (turned by the frame's
    /// orientation, as `preview` is), their length, and whether `preview`
    /// has a decoder for their depth, layout and colour space. None is
    /// reducible: PIXL's DNG reader has no reduced decode.
    pub(crate) fn preview_list(&self) -> Vec<crate::source_info::RawPreview> {
        use crate::source_info::{RawPreview, RawPreviewFormat};
        let orientation = self.orientation();
        self.preview_candidates()
            .into_iter()
            .map(|(ifd, w, h)| {
                let photometric = self.number(ifd, tag::PHOTOMETRIC).unwrap_or(0.0) as u16;
                let space = self.number(ifd, tag::PREVIEW_COLOR_SPACE).unwrap_or(0.0) as u16;
                let storage = self.storage(ifd).ok();
                let format = match storage.as_ref().map(|s| s.compression) {
                    Some(7 | 34892) => RawPreviewFormat::Jpeg,
                    Some(52546) => RawPreviewFormat::JpegXl,
                    Some(_) => RawPreviewFormat::Bitmap,
                    None => RawPreviewFormat::Other,
                };
                let bytes = storage
                    .as_ref()
                    .map_or(0, |s| s.tiles.iter().map(|t| t.len as u64).sum());
                let decodable = storage.as_ref().is_some_and(|s| {
                    s.bits == 8
                        && !s.float
                        && matches!(photometric, 1 | 2 | 6)
                        && matches!((space, s.spp), (0 | 2 | 3, 3) | (0 | 1, 1))
                });
                RawPreview::upright(
                    format,
                    (
                        u32::try_from(w).unwrap_or(u32::MAX),
                        u32::try_from(h).unwrap_or(u32::MAX),
                    ),
                    orientation,
                    bytes,
                    decodable,
                    false,
                )
            })
            .collect()
    }

    /// The largest preview PIXL decodes (a JPEG, a JPEG XL or 8-bit RGB or
    /// grey), not yet turned, with its colour description.
    pub(crate) fn preview(&self, threads: usize, cap: Cap<'_>) -> Result<Image, PixlError> {
        let mut last = None;
        for (ifd, _, _) in self.preview_candidates() {
            let photometric = self.number(ifd, tag::PHOTOMETRIC).unwrap_or(0.0) as u16;
            let space = self.number(ifd, tag::PREVIEW_COLOR_SPACE).unwrap_or(0.0) as u16;
            let decoded = match self.storage(ifd) {
                Ok(s) if s.bits == 8 && !s.float && matches!(photometric, 1 | 2 | 6) => {
                    // The preview PIXL would decode, refused rather than
                    // passed over for a smaller one.
                    self.check_size(ifd, cap)?;
                    self.raster(ifd, threads)
                }
                Ok(s) => Err(PixlError::unsupported(
                    "raw embedded preview",
                    format!(
                        "a {}-bit preview of photometric interpretation {photometric}",
                        s.bits
                    ),
                )),
                Err(e) => Err(e),
            };
            let raster = match decoded {
                Ok(r) if matches!(r.spp, 1 | 3) => r,
                Ok(r) => {
                    last = Some(format!("a preview of {} samples per pixel", r.spp));
                    continue;
                }
                Err(e) => {
                    last = Some(e.to_string());
                    continue;
                }
            };
            let meta = match (space, raster.spp) {
                (0 | 2, 3) => Meta {
                    cicp: Some(crate::color::Cicp::SRGB),
                    ..Meta::default()
                },
                (3, 3) => Meta {
                    icc: Some(crate::color::cms::icc_bytes(
                        &crate::color::cms::profile_for(&crate::color::ColourSpaceRef::AdobeRgb)?,
                    )?),
                    ..Meta::default()
                },
                (0 | 1, 1) => Meta {
                    icc: Some(crate::color::cms::icc_bytes(
                        &crate::color::cms::profile_for(
                            &crate::color::ColourSpaceRef::GenericGray22,
                        )?,
                    )?),
                    ..Meta::default()
                },
                (other, n) => {
                    last = Some(format!(
                        "a {n}-channel preview in PreviewColorSpace {other}, which PIXL has no description for"
                    ));
                    continue;
                }
            };
            let SampleData::U16(data) = raster.data else {
                continue;
            };
            return Ok(Image {
                width: raster.width as u32,
                height: raster.height as u32,
                channels: raster.spp as u8,
                depth: Depth::Eight,
                data: data.iter().map(|&v| v.min(255) as u8).collect(),
                meta,
            });
        }
        Err(PixlError::unsupported(
            "raw embedded preview",
            match last {
                Some(why) => format!("no preview in this DNG can be decoded (the last: {why})"),
                None => "this DNG carries no preview — use RawMode::Develop".to_string(),
            },
        ))
    }
}

impl Raster {
    fn data_is_float(&self) -> bool {
        matches!(self.data, SampleData::F32(_))
    }
}

/// The permutation taking a red/green/blue camera's planes to red, green,
/// blue: for each colour, its plane. `None` unless the planes are exactly
/// red, green and blue in some order.
fn rgb_order(planes: &[u8]) -> Option<[usize; 3]> {
    if planes.len() != 3 {
        return None;
    }
    let mut perm = [0usize; 3];
    for code in 0..3u8 {
        perm[usize::from(code)] = planes.iter().position(|&p| p == code)?;
    }
    Some(perm)
}

/// A tile standing for "a CFA" where only the layout's kind matters.
fn placeholder_cfa() -> Cfa {
    Cfa::one_cell()
}

/// A DNG's colour as chapter 6 builds it ([`Dng::colour`]).
#[derive(Default)]
pub(crate) struct DngColour {
    /// The usable matrices, sorted by temperature, then light-source code.
    pub matrices: Vec<CameraMatrix>,
    /// AnalogBalance, where it took part (one per colour, positive).
    pub analog_balance: Option<Vec<f64>>,
    /// AsShotNeutral, or AsShotWhiteXY through the matrices.
    pub neutral: Option<Vec<f64>>,
}

/// The camera neutral of a white stated as xy, through the matrix at its
/// temperature (chapter 6: `XYZtoCamera · XYZ`, `Y = 1`).
fn neutral_of_xy(matrices: &[CameraMatrix], xy: [f64; 2]) -> Option<Vec<f64>> {
    let three = crate::raw_scene::camera_matrices(matrices);
    if three.is_empty() || xy[1].is_nan() || xy[1] <= 0.0 {
        return None;
    }
    let kelvin = crate::raw_scene::kelvin_of(xy);
    let m = crate::raw_scene::interpolated(&three, kelvin);
    let xyz = [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]];
    let n = crate::raw_scene::apply3(&m, xyz);
    n.iter()
        .all(|v| v.is_finite() && *v > 0.0)
        .then(|| n.to_vec())
}

/// The EXIF tags that belong in the Exif IFD (EXIF 2.32's), which a
/// TIFF/EP-style DNG may carry in IFD0 instead.
fn is_exif_ifd_tag(t: u16) -> bool {
    matches!(
        t,
        0x829A | 0x829D | 0x8822 | 0x8824 | 0x8827 | 0x8828 | 0x8830..=0x8835
    ) || ((0x9000..=0x9292).contains(&t) && t != 0x927C)
        || ((0xA000..=0xA4FF).contains(&t) && t != 0xA005)
        || t == 0xA500
}

/// A compression code's name.
pub(crate) fn compression_name(c: u16) -> &'static str {
    match c {
        1 => "uncompressed",
        7 => "lossless JPEG",
        8 => "deflate",
        34892 => "lossy JPEG",
        52546 => "JPEG XL",
        _ => "another compression",
    }
}

/// The frame in linear reference values, `(v − black) / (white − black)` as
/// floats, its levels black 0 and white 1: where OpcodeList2 runs.
pub(crate) fn normalise(s: &mut Sensor<'static>, threads: usize) {
    let full = Area {
        x: 0,
        y: 0,
        width: s.width,
        height: s.height,
    };
    let channels = s.channels();
    let values = crate::raw_scene::scale(s, full, true, threads);
    s.samples = Samples {
        data: SampleData::F32(values),
        per_pixel: channels,
        stride: s.width * channels,
    };
    s.black = Levels::tile(1, 1, channels, vec![0.0; channels]);
    s.white = Levels::tile(1, 1, channels, vec![1.0; channels]);
}

/// Cut the frame to `rect` (stored coordinates): what a TrimBounds leaves
/// of it. The colour filter array and the levels are re-anchored at the
/// new corner; the active area and the default crop keep what lies inside.
fn trim(s: &mut Sensor<'static>, rect: Area) -> Result<(), PixlError> {
    let spp = s.samples.per_pixel;
    let (stride, row) = (s.samples.stride, rect.width * spp);
    let rows = rect.y..rect.y + rect.height;
    let at = |r: usize| r * stride + rect.x * spp;
    s.samples.data = match &s.samples.data {
        SampleData::U16(d) => SampleData::U16(Cow::Owned(
            rows.flat_map(|r| d[at(r)..at(r) + row].iter().copied())
                .collect(),
        )),
        SampleData::F32(d) => SampleData::F32(
            rows.flat_map(|r| d[at(r)..at(r) + row].iter().copied())
                .collect(),
        ),
    };
    s.samples.stride = row;
    s.width = rect.width;
    s.height = rect.height;
    if let Layout::Cfa(cfa) = &s.layout {
        s.layout = Layout::Cfa(cfa.shifted(rect.x, rect.y));
    }
    let inside = |a: Area| -> Option<Area> {
        let (x0, y0) = (a.x.max(rect.x), a.y.max(rect.y));
        let x1 = (a.x + a.width).min(rect.x + rect.width);
        let y1 = (a.y + a.height).min(rect.y + rect.height);
        (x1 > x0 && y1 > y0).then(|| Area {
            x: x0 - rect.x,
            y: y0 - rect.y,
            width: x1 - x0,
            height: y1 - y0,
        })
    };
    s.active = inside(s.active).ok_or_else(|| err("a TrimBounds leaves none of the ActiveArea"))?;
    let active = s.active;
    s.crop = s.crop.and_then(inside).filter(|c| *c != active);
    s.black = shift_levels(&s.black, rect.x, rect.y);
    s.white = shift_levels(&s.white, rect.x, rect.y);
    Ok(())
}

/// Levels anchored at stored `(x, y)` instead of `(0, 0)`.
fn shift_levels(l: &Levels, x: usize, y: usize) -> Levels {
    let mut values = Vec::with_capacity(l.values.len());
    for r in 0..l.height {
        for c in 0..l.width {
            let i = (((r + y) % l.height) * l.width + (c + x) % l.width) * l.samples;
            values.extend_from_slice(&l.values[i..i + l.samples]);
        }
    }
    let from = |v: &Vec<f32>, k: usize| v.get(k..).unwrap_or(&[]).to_vec();
    Levels {
        width: l.width,
        height: l.height,
        samples: l.samples,
        values,
        rows: l.rows.as_ref().map(|v| from(v, y)),
        cols: l.cols.as_ref().map(|v| from(v, x)),
    }
}

/// The image an interleaved raster stores (RowInterleaveFactor,
/// ColumnInterleaveFactor), each sample moved to its row and column.
fn deinterleave(stored: SampleData<'static>, s: &Storage) -> SampleData<'static> {
    let rows = field_order(s.height, s.interleave.0);
    let cols = field_order(s.width, s.interleave.1);
    fn moved<T: Copy + Default>(
        v: &[T],
        rows: &[usize],
        cols: &[usize],
        w: usize,
        spp: usize,
    ) -> Vec<T> {
        let mut out = vec![T::default(); v.len()];
        for (i, &r) in rows.iter().enumerate() {
            let line = &v[i * w * spp..(i + 1) * w * spp];
            let dst = &mut out[r * w * spp..(r + 1) * w * spp];
            for (j, &c) in cols.iter().enumerate() {
                dst[c * spp..(c + 1) * spp].copy_from_slice(&line[j * spp..(j + 1) * spp]);
            }
        }
        out
    }
    match stored {
        SampleData::U16(v) => SampleData::U16(Cow::Owned(moved(&v, &rows, &cols, s.width, s.spp))),
        SampleData::F32(v) => SampleData::F32(moved(&v, &rows, &cols, s.width, s.spp)),
    }
}

/// Refuse a compression, sample depth or predictor this reader does not take.
fn check_compression(s: &Storage) -> Result<(), PixlError> {
    let ok_int = |b: u32| (1..=16).contains(&b);
    match (s.compression, s.float) {
        (7, false) if s.baseline => {}
        (1, false) if ok_int(s.bits) => {}
        (1, true) if matches!(s.bits, 16 | 32) => {}
        (7, false) if (2..=16).contains(&s.bits) => {}
        (8, false) if matches!(s.bits, 8 | 16) => {}
        (8, true) if matches!(s.bits, 16 | 24 | 32) => {}
        (34892, false) if s.bits == 8 => {}
        (52546, false) if (8..=16).contains(&s.bits) => {}
        (52546, true) if s.bits == 16 => {}
        (c, float) => {
            return Err(unsupported(format!(
                "image of {} {}-bit samples compressed {} ({c})",
                if float { "floating-point" } else { "integer" },
                s.bits,
                compression_name(c)
            )));
        }
    }
    let predictors: &[u16] = match (s.compression, s.float) {
        (8, false) => &[1, 2, 34892, 34893],
        (8, true) => &[1, 3, 34894, 34895],
        _ => &[1, s.predictor],
    };
    if !predictors.contains(&s.predictor) {
        return Err(unsupported(format!(
            "image with predictor {} under {} compression",
            s.predictor,
            compression_name(s.compression)
        )));
    }
    Ok(())
}

/// A decoded tile, `width × height × spp`.
enum TileData {
    U16(Vec<u16>),
    F32(Vec<f32>),
}

fn decode_tile(
    data: &[u8],
    s: &Storage,
    t: &TileRef,
    tables: Option<&[u8]>,
    big: bool,
) -> Result<TileData, PixlError> {
    let bytes = &data[t.offset..t.offset + t.len];
    let need = t.width * t.height * s.spp;
    // The rows of this tile or strip that lie on the image: each must be
    // stored.
    let visible_rows = t.height.min(s.height - t.y);
    let nominal = s.tiles.first().map_or(0, |f| f.width * f.height * s.spp);
    let max_samples = need
        .max(nominal)
        .saturating_mul(CODESTREAM_OVERSIZE)
        .max(CODESTREAM_FLOOR_SAMPLES);
    match s.compression {
        1 => unpack(bytes, t.width, t.height, visible_rows, s, big),
        7 if !s.baseline => {
            let frame = ljpeg::decode(bytes, max_samples)?;
            // The frame's own geometry against the TIFF tile's, as the
            // lossy-JPEG and JPEG XL branches below check theirs: a flat
            // copy at the tile's stride would scramble the rows of a tile
            // whose codestream states different dimensions.
            let visible_w = t.width.min(s.width - t.x);
            let visible_h = t.height.min(s.height - t.y);
            // Row-packed tiles state half the width at twice the components
            // (a Pixel DNG's 128x256x2 for a 256x256x1 tile): each frame row
            // then holds exactly the tile row's samples, interleaved, and
            // the flat copy is the tile. Anything else is a scramble.
            let packed = frame.height == t.height
                && frame.width * frame.components == t.width * s.spp
                && frame.samples.len() >= need;
            if packed {
                let mut v = frame.samples;
                v.truncate(need);
                return Ok(TileData::U16(v));
            }
            if frame.components != s.spp || frame.width < visible_w || frame.height < visible_h {
                return Err(err(format!(
                    "a {}×{}×{} lossless JPEG tile where {}×{}×{} belongs",
                    frame.width, frame.height, frame.components, t.width, t.height, s.spp
                )));
            }
            let mut v = vec![0u16; need];
            for row in 0..t.height.min(frame.height) {
                for col in 0..t.width.min(frame.width) {
                    for k in 0..s.spp {
                        v[(row * t.width + col) * s.spp + k] =
                            frame.samples[(row * frame.width + col) * s.spp + k];
                    }
                }
            }
            Ok(TileData::U16(v))
        }
        8 => {
            let mut raw = Vec::new();
            flate2::read::ZlibDecoder::new(bytes)
                .take((need * 4 + 16) as u64)
                .read_to_end(&mut raw)
                .map_err(|e| err(format!("a deflate tile: {e}")))?;
            inflate_predicted(raw, t.width, t.height, visible_rows, s, big)
        }
        7 | 34892 => {
            let joined;
            let jpeg = match tables {
                Some(tb) if tb.len() > 4 && bytes.len() > 2 => {
                    // Abbreviated tiles: the tables' stream without its EOI,
                    // then the tile without its SOI.
                    joined = [&tb[..tb.len() - 2], &bytes[2..]].concat();
                    &joined[..]
                }
                _ => bytes,
            };
            let limits = Limits {
                max_pixels: (max_samples / s.spp) as u64,
                max_side: u32::MAX,
            };
            let cap = Cap::new(Some(&limits), "a DNG tile");
            let img = crate::decode::jpeg::decode_jpeg_capped(jpeg, cap)
                .map_err(|e| err(format!("a lossy JPEG tile: {e}")))?;
            let (w, h, c) = (
                img.width as usize,
                img.height as usize,
                img.channels as usize,
            );
            if c != s.spp || w < t.width.min(s.width - t.x) || h < t.height.min(s.height - t.y) {
                return Err(err(format!(
                    "a {w}×{h}×{c} JPEG tile where {}×{}×{} belongs",
                    t.width, t.height, s.spp
                )));
            }
            // Out to the tile's own size (a JPEG may be the tile's visible part).
            let mut v = vec![0u16; need];
            for row in 0..t.height.min(h) {
                for col in 0..t.width.min(w) {
                    for k in 0..c {
                        v[(row * t.width + col) * c + k] =
                            u16::from(img.data[(row * w + col) * c + k]);
                    }
                }
            }
            Ok(TileData::U16(v))
        }
        52546 => {
            let tile = crate::decode::jxl::decode_tile(bytes, max_samples)
                .map_err(|e| err(format!("a JPEG XL tile: {e}")))?;
            let visible_w = t.width.min(s.width - t.x);
            let visible_h = t.height.min(s.height - t.y);
            if tile.channels != s.spp || tile.width < visible_w || tile.height < visible_h {
                return Err(err(format!(
                    "a {}×{}×{} JPEG XL tile where {}×{}×{} belongs",
                    tile.width, tile.height, tile.channels, t.width, t.height, s.spp
                )));
            }
            let (w, c) = (tile.width, tile.channels);
            match tile.samples {
                crate::decode::jxl::TileSamples::U16(src) => {
                    let mut v = vec![0u16; need];
                    for row in 0..t.height.min(tile.height) {
                        for col in 0..t.width.min(w) {
                            for k in 0..c {
                                v[(row * t.width + col) * c + k] = src[(row * w + col) * c + k];
                            }
                        }
                    }
                    Ok(TileData::U16(v))
                }
                crate::decode::jxl::TileSamples::F32(src) => {
                    let mut v = vec![0f32; need];
                    for row in 0..t.height.min(tile.height) {
                        for col in 0..t.width.min(w) {
                            for k in 0..c {
                                v[(row * t.width + col) * c + k] = src[(row * w + col) * c + k];
                            }
                        }
                    }
                    Ok(TileData::F32(v))
                }
            }
        }
        c => Err(unsupported(format!(
            "compressed {} ({c})",
            compression_name(c)
        ))),
    }
}

/// Uncompressed samples.
fn unpack(
    bytes: &[u8],
    w: usize,
    h: usize,
    need_rows: usize,
    s: &Storage,
    big: bool,
) -> Result<TileData, PixlError> {
    let per_row = w * s.spp;
    let row_bytes = (per_row * s.bits as usize).div_ceil(8);
    // The last strip may hold only the rows the image has left.
    let rows = (bytes.len() / row_bytes.max(1)).min(h);
    if rows < need_rows {
        return Err(err(format!(
            "a strip or tile of {rows} rows where the image needs {need_rows}"
        )));
    }
    if s.float {
        let mut v = vec![0f32; per_row * h];
        let size = (s.bits / 8) as usize;
        for (i, o) in v.iter_mut().take(per_row * rows).enumerate() {
            let b = &bytes[i * size..(i + 1) * size];
            *o = match (size, big) {
                (2, false) => half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32(),
                (2, true) => half::f16::from_bits(u16::from_be_bytes([b[0], b[1]])).to_f32(),
                (_, false) => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                (_, true) => f32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            };
        }
        return Ok(TileData::F32(v));
    }
    let mut v = vec![0u16; per_row * h];
    match s.bits {
        8 => {
            for (o, &b) in v.iter_mut().zip(&bytes[..per_row * rows]) {
                *o = u16::from(b);
            }
        }
        16 => {
            for (o, b) in v
                .iter_mut()
                .zip(bytes[..2 * per_row * rows].as_chunks::<2>().0)
            {
                *o = if big {
                    u16::from_be_bytes(*b)
                } else {
                    u16::from_le_bytes(*b)
                };
            }
        }
        bits => {
            // Packed most significant bit first, each row from a byte.
            for row in 0..rows {
                let line = &bytes[row * row_bytes..(row + 1) * row_bytes];
                let mut acc = 0u64;
                let mut have = 0u32;
                let mut at = 0usize;
                for o in &mut v[row * per_row..(row + 1) * per_row] {
                    while have < bits {
                        acc = (acc << 8) | u64::from(line[at]);
                        at += 1;
                        have += 8;
                    }
                    have -= bits;
                    *o = ((acc >> have) & ((1u64 << bits) - 1)) as u16;
                }
            }
        }
    }
    Ok(TileData::U16(v))
}

/// A deflated tile's bytes, its predictor undone.
fn inflate_predicted(
    raw: Vec<u8>,
    w: usize,
    h: usize,
    need_rows: usize,
    s: &Storage,
    big: bool,
) -> Result<TileData, PixlError> {
    let per_row = w * s.spp;
    let size = (s.bits / 8) as usize;
    let row_bytes = per_row * size;
    let rows = (raw.len() / row_bytes.max(1)).min(h);
    if rows < need_rows {
        return Err(err(format!(
            "a deflate tile of {rows} rows where the image needs {need_rows}"
        )));
    }
    let factor = match s.predictor {
        34892 | 34894 => 2,
        34893 | 34895 => 4,
        _ => 1,
    };
    let step = s.spp * factor;
    if s.float {
        let mut v = vec![0f32; per_row * h];
        let mut line = vec![0u8; row_bytes];
        for row in 0..rows {
            line.copy_from_slice(&raw[row * row_bytes..(row + 1) * row_bytes]);
            let predicted = matches!(s.predictor, 3 | 34894 | 34895);
            if predicted {
                for i in step..row_bytes {
                    line[i] = line[i].wrapping_add(line[i - step]);
                }
            }
            for (j, o) in v[row * per_row..(row + 1) * per_row].iter_mut().enumerate() {
                // Byte planes, most significant first; or the file's order.
                let b: [u8; 4] = std::array::from_fn(|k| {
                    if k >= size {
                        0
                    } else if predicted {
                        line[k * per_row + j]
                    } else if big {
                        line[j * size + k]
                    } else {
                        line[j * size + size - 1 - k]
                    }
                });
                *o = match size {
                    2 => half::f16::from_bits(u16::from_be_bytes([b[0], b[1]])).to_f32(),
                    3 => fp24([b[0], b[1], b[2]]),
                    _ => f32::from_be_bytes(b),
                };
            }
        }
        return Ok(TileData::F32(v));
    }
    let mut v = vec![0u16; per_row * h];
    for row in 0..rows {
        let line = &mut v[row * per_row..(row + 1) * per_row];
        let src = &raw[row * row_bytes..(row + 1) * row_bytes];
        for (j, o) in line.iter_mut().enumerate() {
            *o = match (size, big) {
                (1, _) => u16::from(src[j]),
                (_, false) => u16::from_le_bytes([src[2 * j], src[2 * j + 1]]),
                (_, true) => u16::from_be_bytes([src[2 * j], src[2 * j + 1]]),
            };
        }
        if s.predictor != 1 {
            for i in step..per_row {
                line[i] = if size == 1 {
                    u16::from((line[i] as u8).wrapping_add(line[i - step] as u8))
                } else {
                    line[i].wrapping_add(line[i - step])
                };
            }
        }
    }
    Ok(TileData::U16(v))
}

/// DNG's 24-bit float (1 sign bit, 7 exponent bits biased by 63, 16
/// mantissa bits) as an `f32`, as the DNG SDK's `DNG_FP24ToFloat` reads it.
fn fp24(b: [u8; 3]) -> f32 {
    let sign = u32::from(b[0] >> 7);
    let mut exponent = i32::from(b[0] & 0x7F);
    let mut mantissa = (u32::from(b[1]) << 8) | u32::from(b[2]);
    if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign << 31);
        }
        // Denormal: renormalise.
        while mantissa & 0x10000 == 0 {
            mantissa <<= 1;
            exponent -= 1;
        }
        exponent += 1;
        mantissa &= !0x10000;
    } else if exponent == 127 {
        return f32::from_bits((sign << 31) | 0x7F80_0000 | (mantissa << 7));
    }
    let exponent = (exponent + 128 - 64) as u32;
    f32::from_bits((sign << 31) | (exponent << 23) | (mantissa << 7))
}

/// Copy a decoded tile into the image, cut to the image's edge.
fn place(
    out: &mut SampleData<'static>,
    s: &Storage,
    t: &TileRef,
    d: TileData,
) -> Result<(), PixlError> {
    let rows = t.height.min(s.height.saturating_sub(t.y));
    let cols = t.width.min(s.width.saturating_sub(t.x));
    let n = cols * s.spp;
    match (out, d) {
        (SampleData::U16(out), TileData::U16(d)) => {
            let out = out.to_mut();
            for r in 0..rows {
                let dst = ((t.y + r) * s.width + t.x) * s.spp;
                let src = r * t.width * s.spp;
                out[dst..dst + n].copy_from_slice(&d[src..src + n]);
            }
        }
        (SampleData::F32(out), TileData::F32(d)) => {
            for r in 0..rows {
                let dst = ((t.y + r) * s.width + t.x) * s.spp;
                let src = r * t.width * s.spp;
                out[dst..dst + n].copy_from_slice(&d[src..src + n]);
            }
        }
        // A JPEG XL tile states its own sample type.
        _ => {
            return Err(err(format!(
                "a tile of {} samples in an image of {} samples",
                if s.float { "integer" } else { "floating-point" },
                if s.float { "floating-point" } else { "integer" }
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::Cancel;

    #[test]
    fn fp24_reads_as_the_dng_sdk_reads_it() {
        // 1.0: exponent 63, mantissa 0.
        assert_eq!(fp24([63, 0, 0]), 1.0);
        assert_eq!(fp24([0x80 | 64, 0x80, 0]), -3.0);
        assert_eq!(fp24([0, 0, 0]), 0.0);
        assert!(fp24([127, 0, 0]).is_infinite());
        // The smallest denormal, 2^-78.
        assert_eq!(fp24([0, 0, 1]), 2f32.powi(-62 - 16));
    }

    #[test]
    fn opcode_lists_name_their_opcodes() {
        let mut list = 2u32.to_be_bytes().to_vec();
        for (id, len) in [(9u32, 8u32), (1, 0)] {
            list.extend_from_slice(&id.to_be_bytes());
            list.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 0]);
            list.extend_from_slice(&len.to_be_bytes());
            list.extend(std::iter::repeat_n(0u8, len as usize));
        }
        assert_eq!(opcode_ids(&list), vec![9, 1]);
        assert_eq!(opcode_ids(&list[..10]), Vec::<u32>::new());
    }

    /// A minimal little-endian TIFF with one CFA directory: the tags
    /// `storage()` reads, plus the ones `Dng::parse` selects the raw IFD by.
    /// `bits` is `(count, value)` for BitsPerSample (type SHORT).
    fn tiff_with_bits(bits: (u32, u16)) -> Vec<u8> {
        const BYTE: u16 = 1;
        const SHORT: u16 = 3;
        const CFA: u16 = 32803;
        let short = |v: u16| {
            let mut b = [0u8; 4];
            b[..2].copy_from_slice(&v.to_le_bytes());
            b
        };
        let long = |v: u32| v.to_le_bytes();
        let entries: [(u16, u16, u32, [u8; 4]); 10] = [
            (254, 4, 1, long(0)),                // NewSubfileType
            (256, 4, 1, long(2)),                // ImageWidth
            (257, 4, 1, long(2)),                // ImageLength
            (258, SHORT, bits.0, short(bits.1)), // BitsPerSample
            (262, SHORT, 1, short(CFA)),         // PhotometricInterpretation
            (273, 4, 1, long(0)),                // StripOffsets (storage checks bounds only)
            (277, SHORT, 1, short(1)),           // SamplesPerPixel
            (278, 4, 1, long(2)),                // RowsPerStrip
            (279, 4, 1, long(0)),                // StripByteCounts
            (50706, BYTE, 4, [1, 4, 0, 0]),      // DNGVersion
        ];
        let mut out = Vec::new();
        out.extend_from_slice(b"II\x2a\x00\x08\x00\x00\x00");
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, value) in entries {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&value);
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out
    }

    #[test]
    fn a_bits_per_sample_with_no_values_is_an_error_not_a_panic() {
        // Count 0: `uints` returns an empty vec, the absent-tag default does
        // not apply, and indexing it used to panic on the probe path.
        let empty = tiff_with_bits((0, 0));
        let dng = Dng::parse(&empty).unwrap();
        let refused = dng.storage(dng.raw_ifd());
        assert!(
            refused.is_err(),
            "count-0 BitsPerSample must refuse: {refused:?}"
        );
        let plain = tiff_with_bits((1, 16));
        let dng = Dng::parse(&plain).unwrap();
        assert_eq!(dng.storage(dng.raw_ifd()).unwrap().bits, 16);
    }

    #[test]
    fn pattern_dims_whose_product_wraps_are_refused() {
        // CFARepeatPatternDim and BlackLevelRepeatDim as LONG8 [2^32, 2^32]:
        // the products wrap to 0 (release) or panic (overflow-checked), and
        // the guards that bound the patterns below must refuse instead.
        const LONG8: u16 = 16;
        let short = |v: u16| {
            let mut b = [0u8; 4];
            b[..2].copy_from_slice(&v.to_le_bytes());
            b
        };
        let long = |v: u32| v.to_le_bytes();
        let data_at = 8 + 2 + 13 * 12 + 4;
        let entries: [(u16, u16, u32, [u8; 4]); 13] = [
            (254, 4, 1, long(0)),
            (256, 4, 1, long(2)),
            (257, 4, 1, long(2)),
            (258, 3, 1, short(16)),
            (262, 3, 1, short(CFA)),
            (273, 4, 1, long(0)),
            (277, 3, 1, short(1)),
            (278, 4, 1, long(2)),
            (279, 4, 1, long(0)),
            (33421, LONG8, 2, long(data_at as u32)), // CFARepeatPatternDim
            (33422, 1, 0, [0; 4]),                   // CFAPattern, count 0
            (50706, 1, 4, [1, 4, 0, 0]),             // DNGVersion
            (50713, LONG8, 2, long(data_at as u32)), // BlackLevelRepeatDim
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"II\x2a\x00\x08\x00\x00\x00");
        bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, value) in entries {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&ty.to_le_bytes());
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend_from_slice(&value);
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(bytes.len(), data_at);
        for _ in 0..2 {
            bytes.extend_from_slice(&(1u64 << 32).to_le_bytes());
        }
        let dng = Dng::parse(&bytes).unwrap();
        assert!(dng.cfa_layout().is_none(), "wrapping CFA dims must refuse");
        let area = Area {
            x: 0,
            y: 0,
            width: 2,
            height: 2,
        };
        assert!(
            dng.levels(dng.raw_ifd(), 1, area, (2, 2), false, 16)
                .is_err(),
            "wrapping black-level dims must refuse"
        );
    }

    #[test]
    fn a_lossless_jpeg_tile_is_checked_against_its_tiff_tile() {
        fn storage(spp: usize) -> Storage {
            Storage {
                width: 4,
                height: 3,
                spp,
                bits: 16,
                float: false,
                compression: 7,
                baseline: false,
                predictor: 1,
                tiles: Vec::new(),
                jpeg_tables: None,
                interleave: (1, 1),
            }
        }
        fn tile(data: &[u8], spp: usize) -> Result<Vec<u16>, PixlError> {
            let t = TileRef {
                x: 0,
                y: 0,
                width: 4,
                height: 3,
                offset: 0,
                len: data.len(),
            };
            match decode_tile(data, &storage(spp), &t, None, false)? {
                TileData::U16(v) => Ok(v),
                TileData::F32(_) => unreachable!("integer tile"),
            }
        }
        let samples: Vec<u16> = (0..12).map(|i| i * 100 + 7).collect();
        // Exact geometry: the samples, as they lie.
        let exact = ljpeg::encode(&samples, 4, 3, 1, 1);
        assert_eq!(tile(&exact, 1).unwrap(), samples);
        // An oversized frame contributes its top-left tile, as the lossy
        // JPEG branch takes a JPEG larger than the tile's visible part.
        let big: Vec<u16> = (0..48).map(|i| i * 10).collect();
        let cropped = tile(&ljpeg::encode(&big, 8, 6, 1, 1), 1).unwrap();
        assert_eq!(&cropped[..4], &big[..4]);
        assert_eq!(&cropped[4..8], &big[8..12]);
        // Same sample count, transposed geometry: refused, not scrambled
        // at the TIFF tile's stride.
        for (w, h) in [(6, 2), (2, 6)] {
            let wrong = ljpeg::encode(&samples, w, h, 1, 1);
            assert!(tile(&wrong, 1).is_err(), "{w}×{h} into a 4×3 tile");
        }
        // Wrong component count at the tile's own width: refused.
        let two: Vec<u16> = (0..24).collect();
        assert!(tile(&ljpeg::encode(&two, 4, 3, 2, 1), 1).is_err());
        // Row-packed (a Pixel DNG's 128x256x2 for a 256x256x1 tile): each
        // frame row is the tile row interleaved; the flat copy is exact.
        let packed_src: Vec<u16> = (0..12).map(|i| i * 7 + 1).collect();
        assert_eq!(
            tile(&ljpeg::encode(&packed_src, 2, 3, 2, 1), 1).unwrap(),
            packed_src
        );
    }

    #[test]
    fn a_nan_default_scale_is_not_square() {
        // (NaN - 1).abs() > 1e-9 is false, so the refusal must be the
        // negated form: anything not within tolerance of 1:1 refuses,
        // NaN included (a mistyped FLOAT/DOUBLE DefaultScale).
        let short = |v: u16| {
            let mut b = [0u8; 4];
            b[..2].copy_from_slice(&v.to_le_bytes());
            b
        };
        let long = |v: u32| v.to_le_bytes();
        let data_at = 8 + 2 + 11 * 12 + 4;
        let entries: [(u16, u16, u32, [u8; 4]); 11] = [
            (254, 4, 1, long(0)),
            (256, 4, 1, long(2)),
            (257, 4, 1, long(2)),
            (258, 3, 1, short(16)),
            (262, 3, 1, short(CFA)),
            (273, 4, 1, long(0)),
            (277, 3, 1, short(1)),
            (278, 4, 1, long(2)),
            (279, 4, 1, long(0)),
            (50706, 1, 4, [1, 4, 0, 0]),
            (50718, 12, 2, long(data_at as u32)), // DefaultScale, DOUBLE
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"II\x2a\x00\x08\x00\x00\x00");
        bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, value) in entries {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&ty.to_le_bytes());
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend_from_slice(&value);
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(bytes.len(), data_at);
        bytes.extend_from_slice(&f64::NAN.to_le_bytes());
        bytes.extend_from_slice(&1.0f64.to_le_bytes());
        let dng = Dng::parse(&bytes).unwrap();
        assert!(dng.refuse_non_square().is_err());
    }

    #[test]
    fn rgb_planes_in_any_order_are_put_back_in_order() {
        assert_eq!(rgb_order(&[0, 1, 2]), Some([0, 1, 2]));
        assert_eq!(rgb_order(&[2, 1, 0]), Some([2, 1, 0]));
        assert_eq!(rgb_order(&[3, 5, 1, 4]), None);
        assert_eq!(rgb_order(&[0, 1, 1]), None);
    }

    /// A DNG of one raw directory in a SubIFD, from the TIFF 6.0 and BigTIFF
    /// layouts: either byte order. `raw` is (tag, type, values), a DOUBLE as
    /// its bits and a RATIONAL as numerator, denominator pairs; `chunks` are
    /// the strips, or the tiles of `tile`, as stored.
    fn made(
        big: bool,
        bigtiff: bool,
        raw: &[(u16, u16, Vec<u64>)],
        chunks: &[Vec<u8>],
        tile: Option<(u64, u64)>,
    ) -> Vec<u8> {
        let int = |v: u64, size: usize| -> Vec<u8> {
            if big {
                v.to_be_bytes()[8 - size..].to_vec()
            } else {
                v.to_le_bytes()[..size].to_vec()
            }
        };
        let wide = if bigtiff { 8 } else { 4 };
        let long = if bigtiff { 16 } else { 4 };
        let mut out = if big { b"MM".to_vec() } else { b"II".to_vec() };
        if bigtiff {
            out.extend([int(43, 2), int(8, 2), int(0, 2), int(0, 8)].concat());
        } else {
            out.extend([int(42, 2), int(0, 4)].concat());
        }
        let offsets: Vec<u64> = chunks
            .iter()
            .map(|c| {
                let at = out.len() as u64;
                out.extend_from_slice(c);
                at
            })
            .collect();
        let lengths: Vec<u64> = chunks.iter().map(|c| c.len() as u64).collect();
        let mut entries = raw.to_vec();
        match tile {
            Some((w, h)) => entries.extend([
                (322, 4, vec![w]),
                (323, 4, vec![h]),
                (324, long, offsets),
                (325, long, lengths),
            ]),
            None => entries.extend([(273, long, offsets), (279, long, lengths)]),
        }
        let dir = |out: &mut Vec<u8>, mut entries: Vec<(u16, u16, Vec<u64>)>| -> u64 {
            entries.sort_by_key(|e| e.0);
            let mut body = int(entries.len() as u64, if bigtiff { 8 } else { 2 });
            for (tag, kind, values) in &entries {
                let (size, count) = match kind {
                    1 => (1, values.len()),
                    3 => (2, values.len()),
                    4 => (4, values.len()),
                    5 => (4, values.len() / 2),
                    _ => (8, values.len()),
                };
                let mut bytes: Vec<u8> = values.iter().flat_map(|&v| int(v, size)).collect();
                body.extend([int(u64::from(*tag), 2), int(u64::from(*kind), 2)].concat());
                body.extend(int(count as u64, wide));
                if bytes.len() > wide {
                    let at = out.len() as u64;
                    out.extend_from_slice(&bytes);
                    bytes = int(at, wide);
                }
                bytes.resize(wide, 0);
                body.extend(bytes);
            }
            body.extend(int(0, wide));
            let at = out.len() as u64;
            out.extend(body);
            at
        };
        let sub = dir(&mut out, entries);
        let ifd0 = dir(
            &mut out,
            vec![
                (254, 4, vec![1]),
                (330, if bigtiff { 18 } else { 4 }, vec![sub]),
                (50706, 1, vec![1, 4, 0, 0]),
            ],
        );
        let at = if bigtiff { 8 } else { 4 };
        out[at..at + wide].copy_from_slice(&int(ifd0, wide));
        out
    }

    /// The raw directory's tags for `w × h × spp` LinearRaw.
    fn linear_tags(
        w: u64,
        h: u64,
        spp: u64,
        bits: u64,
        compression: u64,
    ) -> Vec<(u16, u16, Vec<u64>)> {
        vec![
            (254, 4, vec![0]),
            (256, 4, vec![w]),
            (257, 4, vec![h]),
            (258, 3, vec![bits; spp as usize]),
            (259, 3, vec![compression]),
            (262, 3, vec![34892]),
            (277, 3, vec![spp]),
            (284, 3, vec![1]),
        ]
    }

    /// The samples of a file's raw image, floats as their bits.
    fn samples(file: &[u8]) -> Result<Vec<u32>, PixlError> {
        let dng = Dng::parse(file)?;
        Ok(match dng.raster(dng.raw_ifd(), 2)?.data {
            SampleData::U16(v) => v.iter().map(|&x| u32::from(x)).collect(),
            SampleData::F32(v) => v.iter().map(|x| x.to_bits()).collect(),
        })
    }

    fn zlib(bytes: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(bytes).unwrap();
        z.finish().unwrap()
    }

    /// Sample `i` of a test image: its bits as stored (in `bits` bits) and
    /// the value it reads as.
    fn stored_sample(i: u64, bits: u64, float: bool) -> (u64, u32) {
        let v = (i as f32 - 40.0) * 0.173 + 1.0 / (i as f32 + 1.0);
        match (float, bits) {
            (false, _) => {
                let v = (i * 40_503 + 7) % (1 << bits);
                (v, v as u32)
            }
            (true, 16) => {
                let h = half::f16::from_f32(v);
                (u64::from(h.to_bits()), h.to_f32().to_bits())
            }
            (true, 24) => {
                // DNG's FP24: sign, exponent biased by 63, 16 mantissa bits.
                let (s, e, m) = (i & 1, 40 + i % 40, (i * 977) & 0xFFFF);
                let x = (1.0 + m as f64 / 65536.0) * 2f64.powi(e as i32 - 63);
                let x = if s == 1 { -x } else { x };
                ((s << 23) | (e << 16) | m, (x as f32).to_bits())
            }
            _ => (u64::from(v.to_bits()), v.to_bits()),
        }
    }

    /// One tile's samples, predicted as TIFF Technical Note 3 and TIFF 6.0
    /// section 14 say, in the file's byte order.
    fn predicted(
        tile: &[u64],
        per_row: usize,
        spp: usize,
        bits: u64,
        float: bool,
        predictor: u64,
        big: bool,
    ) -> Vec<u8> {
        let size = (bits / 8) as usize;
        let stride = spp
            * match predictor {
                34892 | 34894 => 2,
                34893 | 34895 => 4,
                _ => 1,
            };
        let mut out = Vec::new();
        for row in tile.chunks(per_row) {
            let ordered = |v: u64| -> Vec<u8> {
                if big {
                    v.to_be_bytes()[8 - size..].to_vec()
                } else {
                    v.to_le_bytes()[..size].to_vec()
                }
            };
            if float && predictor != 1 {
                // Byte planes, most significant first, then differenced.
                let mut line = vec![0u8; per_row * size];
                for (j, &v) in row.iter().enumerate() {
                    for k in 0..size {
                        line[k * per_row + j] = (v >> (8 * (size - 1 - k))) as u8;
                    }
                }
                for i in (stride..line.len()).rev() {
                    line[i] = line[i].wrapping_sub(line[i - stride]);
                }
                out.extend(line);
                continue;
            }
            let mut line = row.to_vec();
            if predictor != 1 {
                for i in (stride..per_row).rev() {
                    line[i] = line[i].wrapping_sub(line[i - stride]) & ((1 << bits) - 1);
                }
            }
            out.extend(line.iter().flat_map(|&v| ordered(v)));
        }
        out
    }

    #[test]
    fn deflated_tiles_read_back_at_every_depth_predictor_and_byte_order() {
        const FLOAT: &[u64] = &[1, 3, 34894, 34895];
        const INT: &[u64] = &[1, 2, 34892, 34893];
        let cases = [
            (true, 16, FLOAT),
            (true, 24, FLOAT),
            (true, 32, FLOAT),
            (false, 8, INT),
            (false, 16, INT),
        ];
        // Two tiles across and down, the right and bottom ones cut.
        let (w, h, tw, th) = (23u64, 5u64, 16u64, 3u64);
        for (float, bits, predictors) in cases {
            for (&predictor, spp, big) in predictors
                .iter()
                .flat_map(|p| [(p, 1u64, false), (p, 3, false), (p, 1, true), (p, 3, true)])
            {
                let image: Vec<(u64, u32)> = (0..w * h * spp)
                    .map(|i| stored_sample(i, bits, float))
                    .collect();
                let chunks: Vec<Vec<u8>> = (0..4)
                    .map(|t| {
                        let (x0, y0) = ((t % 2) * tw, (t / 2) * th);
                        let mut tile = vec![0u64; (tw * th * spp) as usize];
                        for y in y0..(y0 + th).min(h) {
                            for x in x0..(x0 + tw).min(w) {
                                for k in 0..spp {
                                    tile[(((y - y0) * tw + x - x0) * spp + k) as usize] =
                                        image[((y * w + x) * spp + k) as usize].0;
                                }
                            }
                        }
                        zlib(&predicted(
                            &tile,
                            (tw * spp) as usize,
                            spp as usize,
                            bits,
                            float,
                            predictor,
                            big,
                        ))
                    })
                    .collect();
                let mut tags = linear_tags(w, h, spp, bits, 8);
                tags.push((317, 3, vec![predictor]));
                tags.push((339, 3, vec![if float { 3 } else { 1 }; spp as usize]));
                let file = made(big, false, &tags, &chunks, Some((tw, th)));
                let expected: Vec<u32> = image.iter().map(|&(_, v)| v).collect();
                assert_eq!(
                    samples(&file).unwrap(),
                    expected,
                    "float {float} {bits}-bit predictor {predictor} spp {spp} big {big}"
                );
            }
        }
    }

    #[test]
    fn a_strip_shorter_than_its_rows_is_refused() {
        // Five rows in strips of two: the last strip holds one.
        let values: Vec<u16> = (0..20).map(|i| i * 11).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let whole: Vec<Vec<u8>> = bytes.chunks(16).map(<[u8]>::to_vec).collect();
        for compression in [1u64, 8] {
            let stored = |strips: &[Vec<u8>]| {
                let strips: Vec<Vec<u8>> = strips
                    .iter()
                    .map(|s| if compression == 8 { zlib(s) } else { s.clone() })
                    .collect();
                let mut tags = linear_tags(4, 5, 1, 16, compression);
                tags.push((278, 4, vec![2]));
                made(false, false, &tags, &strips, None)
            };
            let expected: Vec<u32> = values.iter().map(|&v| u32::from(v)).collect();
            assert_eq!(samples(&stored(&whole)).unwrap(), expected);
            let mut short = whole.clone();
            short[0].truncate(8);
            assert!(samples(&stored(&short)).is_err(), "{compression}");
        }
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn a_codestream_far_larger_than_its_tile_is_refused_before_it_is_decoded() {
        // 400 x 300 greys in a 4 x 3 tile: past the 65 536-sample floor.
        let grey = vec![128u8; 400 * 300];
        let jpeg = turbojpeg::compress(
            turbojpeg::Image {
                pixels: grey.as_slice(),
                width: 400,
                pitch: 400,
                height: 300,
                format: turbojpeg::PixelFormat::GRAY,
            },
            90,
            turbojpeg::Subsamp::Gray,
        )
        .unwrap();
        let lossless = ljpeg::encode(&vec![7u16; 400 * 300], 400, 300, 1, 1);
        for (compression, bits, stream) in [(34892u64, 8u64, jpeg.to_vec()), (7, 16, lossless)] {
            let tags = linear_tags(4, 3, 1, bits, compression);
            let file = made(false, false, &tags, &[stream], Some((4, 3)));
            let refused = samples(&file).unwrap_err().to_string();
            assert!(
                refused.contains("admits") || refused.contains("pixels"),
                "{compression}: {refused}"
            );
        }
    }

    /// Interleaved storage from its definition: field `f` of the rows holds
    /// rows `f, f + n, ...`, the fields one after another, columns alike.
    #[test]
    fn interleaved_rows_and_columns_are_read_back_in_place() {
        fn fields(n: u64, factor: u64) -> Vec<u64> {
            let mut order = Vec::new();
            for f in 0..factor {
                let mut at = f;
                while at < n {
                    order.push(at);
                    at += factor;
                }
            }
            order
        }
        let (w, h) = (7u64, 5u64);
        for (rows, cols) in [(2u64, 2u64), (3, 1), (1, 3), (5, 7)] {
            for (float, bits) in [(false, 16u64), (true, 32)] {
                let image: Vec<(u64, u32)> =
                    (0..w * h).map(|i| stored_sample(i, bits, float)).collect();
                let stored: Vec<u8> = fields(h, rows)
                    .iter()
                    .flat_map(|&y| fields(w, cols).into_iter().map(move |x| y * w + x))
                    .flat_map(|i| image[i as usize].0.to_le_bytes()[..(bits / 8) as usize].to_vec())
                    .collect();
                let mut tags = linear_tags(w, h, 1, bits, 1);
                tags.push((339, 3, vec![if float { 3 } else { 1 }]));
                tags.push((tag::ROW_INTERLEAVE_FACTOR, 3, vec![rows]));
                tags.push((tag::COLUMN_INTERLEAVE_FACTOR, 3, vec![cols]));
                let file = made(false, false, &tags, &[stored], None);
                let expected: Vec<u32> = image.iter().map(|&(_, v)| v).collect();
                assert_eq!(samples(&file).unwrap(), expected, "{rows} x {cols}");
            }
        }
        // 0, a fraction (RATIONAL 3/2) and a factor past the size.
        for (kind, values) in [(3u16, vec![0u64]), (5, vec![3, 2]), (3, vec![6])] {
            let mut tags = linear_tags(w, h, 1, 16, 1);
            tags.push((tag::ROW_INTERLEAVE_FACTOR, kind, values.clone()));
            let file = made(false, false, &tags, &[vec![0; 70]], None);
            assert!(samples(&file).is_err(), "{values:?}");
        }
    }

    #[test]
    fn a_bigtiff_dng_reads_as_its_classic_tiff_does() {
        let values: Vec<u16> = (0..6 * 4).map(|i| i * 2_111).collect();
        for big in [false, true] {
            let strips: Vec<Vec<u8>> = values
                .chunks(12)
                .map(|c| {
                    c.iter()
                        .flat_map(|&v| {
                            if big {
                                v.to_be_bytes()
                            } else {
                                v.to_le_bytes()
                            }
                        })
                        .collect()
                })
                .collect();
            let mut tags = linear_tags(6, 4, 1, 16, 1);
            tags.push((278, 4, vec![2]));
            // Longer than 4 bytes, within BigTIFF's inline 8.
            tags.push((tag::ACTIVE_AREA, 3, vec![0, 1, 4, 5]));
            let classic = made(big, false, &tags, &strips, None);
            let wide = made(big, true, &tags, &strips, None);
            let expected: Vec<u32> = values.iter().map(|&v| u32::from(v)).collect();
            assert_eq!(samples(&classic).unwrap(), expected);
            assert_eq!(samples(&wide).unwrap(), expected);
            let active = |f: &[u8]| {
                let g = Dng::parse(f).unwrap().frame_geometry().unwrap();
                (g.active_area.x, g.active_area.width, g.active_area.height)
            };
            assert_eq!(active(&classic), (1, 4, 4));
            assert_eq!(active(&wide), (1, 4, 4));
            for cut in 0..wide.len() {
                let _ = samples(&wide[..cut]);
            }
        }
    }

    #[test]
    fn a_default_crop_origin_past_every_integer_is_refused() {
        let mut tags = linear_tags(4, 4, 1, 16, 1);
        tags.push((tag::ACTIVE_AREA, 3, vec![1, 1, 4, 4]));
        tags.push((tag::DEFAULT_CROP_ORIGIN, 12, vec![1e300f64.to_bits(); 2]));
        tags.push((tag::DEFAULT_CROP_SIZE, 3, vec![2, 2]));
        let file = made(false, false, &tags, &[vec![0; 32]], None);
        let dng = Dng::parse(&file).unwrap();
        assert!(dng.frame_geometry().is_err());
    }

    /// PIXL's reader against LibRaw's own reading of a DNG: every
    /// active-area sample, the matrices and the neutral.
    #[cfg_attr(not(feature = "raw"), ignore = "needs raw")]
    #[test]
    fn the_reader_agrees_with_libraw() {
        let fixture = |dir: &str, name: &str| {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(dir)
                .join(name);
            std::fs::read(&path)
                .unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
        };
        let mut files: Vec<(&str, Vec<u8>)> = [
            "pentax_kx.DNG",
            "leica_m9.DNG",
            "leica_monochrom.DNG",
            "iphone12pro_proraw.DNG",
            "sigma_fp_12bit.DNG",
        ]
        .map(|n| (n, fixture("tests/raws", n)))
        .into();
        // PIXL's own DNGs of two camera files.
        for name in ["raw_test.CR2", "xtrans_test.RAF"] {
            let options = crate::dng::write::Options {
                compression: crate::request::DngCompression::Lossless,
                predictor: 1,
                embed_original: false,
                preview: false,
                thumbnail: false,
                crop: crate::request::DngCrop::None,
                apply_scaling: false,
            };
            let (dng, _) = crate::raw::to_dng(
                &fixture("tests/images", name),
                "",
                &options,
                0,
                4,
                Cancel::NONE,
                Cap::NONE,
            )
            .unwrap();
            files.push((name, dng));
        }
        let near = |a: f64, b: f64| (a - b).abs() <= 2e-6 * a.abs().max(1.0);
        for (name, data) in files {
            let mut handle = crate::raw::open(&data, 0).unwrap();
            crate::raw::unpack(&mut handle, Cancel::NONE).unwrap();
            let theirs = Sensor::from_libraw(&handle, &data, false).unwrap();
            let (ours, _) = Dng::parse(&data).unwrap().sensor(2, None).unwrap();
            // LibRaw's own table for the K-x drops 43 columns at the right that
            // the file's ActiveArea holds.
            let dropped = if name == "pentax_kx.DNG" { 43 } else { 0 };
            let held = Area {
                width: theirs.active.width + dropped,
                ..theirs.active
            };
            assert_eq!(ours.active, held, "{name}");
            assert_eq!(ours.channels(), theirs.channels(), "{name}");
            let a = theirs.active;
            for row in a.y..a.y + a.height {
                for col in a.x..a.x + a.width {
                    for k in 0..ours.channels() {
                        let (x, y) = (ours.sample(row, col, k), theirs.sample(row, col, k));
                        assert!(x == y, "{name} at {col},{row},{k}: {x} against {y}");
                    }
                }
            }
            assert_eq!(ours.matrices.len(), theirs.matrices.len(), "{name}");
            for (m, n) in ours.matrices.iter().zip(&theirs.matrices) {
                let pairs = m.xyz_to_camera.iter().flatten();
                assert!(
                    pairs
                        .zip(n.xyz_to_camera.iter().flatten())
                        .all(|(&x, &y)| near(x, y)),
                    "{name}: {:?} against {:?}",
                    m.xyz_to_camera,
                    n.xyz_to_camera
                );
            }
            match (&ours.as_shot_neutral, &theirs.as_shot_neutral) {
                (Some(x), Some(y)) => assert!(
                    x.len() == y.len() && x.iter().zip(y).all(|(&x, &y)| near(x, y)),
                    "{name}: {x:?} against {y:?}"
                ),
                (x, y) => assert_eq!(x, y, "{name}"),
            }
        }
    }
}
