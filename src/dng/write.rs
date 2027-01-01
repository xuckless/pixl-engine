//! PIXL's own DNG writer (DNG specification 1.7.1.0), on the `tiff` crate's
//! encoder: every directory is written with `extra_directory` (the raw
//! image's and the preview's SubIFDs, the Exif and GPS IFDs) or
//! `image_directory` (IFD0), every tag through `write_entry_bytes` from
//! native-order bytes, every strip and tile with `write_data`.
//!
//! **`Encode::Dng`**, from any frame PIXL reads (LibRaw's, or a DNG's
//! through PIXL's reader), as a [`Frame`]:
//!
//! - **the raw image**: 16-bit (or a float frame's 32-bit floats) in 256 ×
//!   256 tiles, uncompressed or lossless JPEG (`super::ljpeg`) with the
//!   caller's predictor — two components for a two-wide colour filter
//!   array, so the predictors work across like colours, one per sample
//!   otherwise — or lossless JPEG XL (DNG 1.7), one codestream per tile,
//!   the image stored in `interleave` fields each way so a mosaic's
//!   colour planes lie together. `DngCrop::None` stores the whole sensor and states its
//!   ActiveArea; `ActiveArea` and `Best` store the active area, `Best` with
//!   the camera's DefaultCrop.
//! - **levels**: BlackLevel per position and sample as a repeating pattern
//!   anchored at the active area's corner, folded to its smallest period
//!   and refused above the DNG SDK's 8 × 8; BlackLevelDeltaH/V where the
//!   source states them; WhiteLevel per sample, `the largest black + the
//!   smallest range (white − black)` over the pattern, so a reader's
//!   `1 / (WhiteLevel − largest black)` is PIXL's own scale wherever the
//!   range is one value (a camera whose colours clip at different levels
//!   gets the lowest: a clipped colour never reads as unclipped).
//!   `apply_scaling` writes `(v − black) / (white − black)` instead, 0 to
//!   65535 and clipped (floats unclipped, white 1.0).
//! - **colour**: the frame's matrices as ColorMatrix1–3 with their
//!   CalibrationIlluminants, coolest first; AsShotNeutral as exact ratios
//!   of the camera's multipliers where the frame has them. A DNG source's
//!   own colour and profile tags (calibration, analog balance, forward
//!   matrices, hue/saturation and look tables, tone curve, …: none holds
//!   an offset) are copied verbatim instead, and its opcode lists and
//!   noise profile with the raw image when the stored area and scaling are
//!   unchanged (refused by `encode.crop` / `encode.apply_scaling`
//!   otherwise: their rectangles and values would be wrong). A
//!   LinearizationTable is never written: the reader has applied it.
//! - **identity**: UniqueCameraModel, the camera's Make and Model and its
//!   photographic IFD0 tags, Orientation, the Exif and GPS IFDs (no
//!   MakerNote there), Software. The camera's MakerNote travels as
//!   DNGPrivateData in Adobe's "MakN" form (byte order and original
//!   offset, so a reader can rebase it), MakerNoteSafety 0 (PIXL cannot
//!   vouch for its offsets); a DNG source's DNGPrivateData verbatim.
//! - **`embed_original`**: OriginalRawFileData as the spec lays it out
//!   (big-endian; the data fork's length, an index of `blocks + 1` offsets
//!   from the fork's start, each 64 KiB block zlib-compressed, then the
//!   resource fork and the sidecar's blocks, all empty) with its MD5 as
//!   OriginalRawFileDigest and OriginalRawFileName.
//! - **`preview`**: PIXL's `Develop` (every toggle on, the default crop) as
//!   a 1024-pixel sRGB JPEG in a SubIFD, and **`thumbnail`** a 256-pixel
//!   RGB one in IFD0; both unturned, since IFD0's Orientation applies to
//!   every image in the file. Without a thumbnail the raw image is IFD0.
//!
//! **`Encode::LinearDng`** ([`linear`]): a rendered frame as LinearRaw.

use std::io::{Cursor, Seek, Write};

use tiff::encoder::{DirectoryEncoder, TiffEncoder, TiffKindStandard};

use super::ljpeg;
use super::read::tag;
use crate::cancel::Cancel;
use crate::color::Cicp;
use crate::error::PixlError;
use crate::exif::{Exif, Field};
use crate::image::Image;
use crate::metadata::Meta;
use crate::raw::exif::MakerNote;
use crate::raw::sensor::{Area, Illuminant, Layout, SampleData, Sensor};
use crate::request::{
    DngCompression, DngCrop, DngWritten, LinearDngCompression, Resampler, Subsampling,
};

const ENCODER: &str = "dng";
/// Tile size, both ways.
const TILE: usize = 256;
/// The largest black-level pattern the DNG SDK reads (`kMaxBlackPattern`).
const MAX_BLACK_REPEAT: usize = 8;
const PREVIEW_SIDE: u32 = 1024;
const THUMBNAIL_SIDE: u32 = 256;
const PREVIEW_QUALITY: u8 = 90;

fn fail(detail: impl std::fmt::Display) -> PixlError {
    PixlError::encode(ENCODER, detail)
}

fn tiff_err(e: tiff::TiffError) -> PixlError {
    fail(e)
}

// ── fields, in native byte order ────────────────────────────────────────────

fn field(tag: u16, kind: u16, bytes: Vec<u8>) -> Field {
    Field { tag, kind, bytes }
}
fn short(tag: u16, v: &[u16]) -> Field {
    field(tag, 3, v.iter().flat_map(|x| x.to_ne_bytes()).collect())
}
fn long(tag: u16, v: &[u32]) -> Field {
    field(tag, 4, v.iter().flat_map(|x| x.to_ne_bytes()).collect())
}
fn byte(tag: u16, v: &[u8]) -> Field {
    field(tag, 1, v.to_vec())
}
fn ascii(tag: u16, s: &str) -> Field {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    field(tag, 2, b)
}
fn rational(tag: u16, v: &[(u32, u32)]) -> Field {
    field(
        tag,
        5,
        v.iter()
            .flat_map(|(n, d)| n.to_ne_bytes().into_iter().chain(d.to_ne_bytes()))
            .collect(),
    )
}
fn srational(tag: u16, v: &[(i32, i32)]) -> Field {
    field(
        tag,
        10,
        v.iter()
            .flat_map(|(n, d)| n.to_ne_bytes().into_iter().chain(d.to_ne_bytes()))
            .collect(),
    )
}

/// `v` as a signed rational: exact wherever a denominator of `2^k`,
/// `k ≤ 30`, holds it (every `f32`, and every `f64` with that few
/// fractional bits), else rounded at the finest power-of-two denominator
/// the numerator fits.
pub(crate) fn to_srational(v: f64) -> (i32, i32) {
    if !v.is_finite() {
        return (0, 1);
    }
    for k in 0..=30 {
        let d = f64::from(1u32 << k);
        let n = v * d;
        if n.abs() > f64::from(i32::MAX) {
            break;
        }
        if n.fract() == 0.0 {
            return (n as i32, 1 << k);
        }
    }
    let mut k = 30;
    while k > 0 && (v * f64::from(1u32 << k)).abs() > f64::from(i32::MAX) {
        k -= 1;
    }
    let n = (v * f64::from(1u32 << k))
        .round()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX));
    (n as i32, 1 << k)
}

/// Refuse a value the writer would store as a rational it cannot hold
/// (Pass 98): not a number (written as 0/1) or past `±2^31` (saturated).
fn rationals_fit(s: &Sensor<'_>) -> Result<(), PixlError> {
    let fits = |v: f64| v.is_finite() && v.abs() < f64::from(i32::MAX);
    let mut named: Vec<(&str, Vec<f64>)> = vec![
        (
            "ColorMatrix",
            s.matrices
                .iter()
                .flat_map(|m| m.xyz_to_camera.iter().flatten().copied())
                .collect(),
        ),
        (
            "AsShotNeutral",
            s.as_shot_neutral.clone().unwrap_or_default(),
        ),
    ];
    for (name, l) in [("BlackLevel", &s.black), ("WhiteLevel", &s.white)] {
        let mut v: Vec<f64> = l.values.iter().map(|&x| f64::from(x)).collect();
        v.extend(l.rows.iter().flatten().map(|&x| f64::from(x)));
        v.extend(l.cols.iter().flatten().map(|&x| f64::from(x)));
        named.push((name, v));
    }
    for (name, v) in named {
        if let Some(bad) = v.into_iter().find(|&v| !fits(v)) {
            return Err(fail(format!(
                "the {name} value {bad} is not a rational a DNG can hold"
            )));
        }
    }
    Ok(())
}

/// `v ≥ 0` as an unsigned rational, as [`to_srational`].
pub(crate) fn to_rational(v: f64) -> (u32, u32) {
    let (n, d) = to_srational(v.max(0.0) / 2.0);
    // Halved and doubled back: the unsigned range is twice the signed one.
    ((n as u32).saturating_mul(2), d as u32)
}

/// `a / b` for two `f32` values, exactly: both scaled by the same power of
/// two to integers. `None` when they cannot both be brought to `u32`.
pub(crate) fn ratio(a: f32, b: f32) -> Option<(u32, u32)> {
    if !(a > 0.0 && b > 0.0 && a.is_finite() && b.is_finite()) {
        return None;
    }
    let (a, b) = (f64::from(a), f64::from(b));
    for k in -30i32..=30 {
        let s = 2f64.powi(k);
        let (n, d) = (a * s, b * s);
        if n.fract() == 0.0
            && d.fract() == 0.0
            && n <= f64::from(u32::MAX)
            && d <= f64::from(u32::MAX)
        {
            let (mut n, mut d) = (n as u64, d as u64);
            let g = gcd(n, d);
            n /= g;
            d /= g;
            return Some((n as u32, d as u32));
        }
    }
    None
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

// ── what is written ─────────────────────────────────────────────────────────

/// Where the original file comes from, for `embed_original`.
pub(crate) enum Original<'a> {
    /// A camera file: its name and bytes.
    Camera {
        name: String,
        bytes: &'a [u8],
    },
    /// A DNG source's own embedded original (OriginalRawFileName, Data and
    /// Digest as it stores them), when it carries one.
    Embedded(Vec<Field>),
    None,
}

/// A frame to write, and everything about it that is not samples.
pub(crate) struct Frame<'a> {
    pub sensor: &'a Sensor<'a>,
    /// The EXIF orientation of the frame as stored.
    pub orientation: u16,
    pub unique_model: String,
    /// The camera's Make and Model where its EXIF has none.
    pub make: Option<String>,
    pub model: Option<String>,
    /// The camera's EXIF: IFD0's photographic tags, the Exif IFD (its
    /// MakerNote is left out here) and GPS.
    pub exif: Exif,
    pub maker_note: Option<MakerNote>,
    /// A DNG source's CFAPlaneColor, in its order; `None` writes the planes
    /// in the sensor's colour order.
    pub plane_colours: Option<Vec<u8>>,
    /// A DNG source's DNGPrivateData, as stored.
    pub private_data: Option<Vec<u8>>,
    /// A DNG source's colour and profile tags, copied verbatim; empty for
    /// a camera file, whose matrices come from the sensor.
    pub profile: Vec<Field>,
    /// A DNG source's raw-image tags that hold for the same stored area and
    /// scaling (opcode lists, noise profile, …).
    pub raw_tags: Vec<Field>,
    /// The as-shot neutral as exact ratios, when the camera's multipliers
    /// give them.
    pub as_shot: Option<Vec<(u32, u32)>>,
    pub original: Original<'a>,
    /// What is already known not to travel, for the report.
    pub notes: Vec<String>,
}

/// `Encode::Dng`'s knobs.
pub(crate) struct Options {
    pub compression: DngCompression,
    pub predictor: u8,
    pub embed_original: bool,
    pub preview: bool,
    pub thumbnail: bool,
    pub crop: DngCrop,
    pub apply_scaling: bool,
}

/// The IFD0 tags a DNG source's colour and profile are made of, none of
/// which holds an offset: copied verbatim by [`Frame::profile`].
pub(crate) const PROFILE_TAGS: &[u16] = &[
    50721, 50722, 52531, // ColorMatrix1–3
    50723, 50724, 52530, // CameraCalibration1–3
    50725, 50726, 52538, // ReductionMatrix1–3
    50727, // AnalogBalance
    50728, 50729, // AsShotNeutral, AsShotWhiteXY
    50730, 50731, 50732,
    50734, // BaselineExposure, BaselineNoise, BaselineSharpness, LinearResponseLimit
    50735, 50736, 50739, // CameraSerialNumber, LensInfo, ShadowScale
    50741, // MakerNoteSafety
    50778, 50779, 52529, // CalibrationIlluminant1–3
    52533, 52534, 52535, // IlluminantData1–3
    50831, 50832, 50833,
    50834, // AsShotICCProfile, AsShotPreProfileMatrix, CurrentICCProfile, CurrentPreProfileMatrix
    50879, // ColorimetricReference
    50931, 50932, // CameraCalibrationSignature, ProfileCalibrationSignature
    50934, 50936, 50937, 50938, 50939, 50940, 50941,
    50942, // the camera profile's name, tables, curve, policy, copyright
    50964, 50965, 52532, // ForwardMatrix1–3
    50981, 50982, 51107, 51108, 51109,
    51110, // look table, encodings, BaselineExposureOffset, DefaultBlackRender
    52537, 52543, 52544, 52551,
    52552, // HueSatMapData3, RGBTables, ProfileGainTableMap2, ProfileDynamicRange, ProfileGroupName
    50709, // LocalizedCameraModel
];

/// The raw-image tags a DNG source carries over unchanged with the same
/// stored area and scaling.
pub(crate) const RAW_TAGS: &[u16] = &[
    51008, 51009, 51022, // OpcodeList1–3
    51041, // NoiseProfile
    50718, 50780, // DefaultScale, BestQualityScale
    50733, 50737, 50738, // BayerGreenSplit, ChromaBlurRadius, AntiAliasStrength
    50830, // MaskedAreas
    51125, // DefaultUserCrop
    52525, // ProfileGainTableMap
];

/// Whether `tag` is one of the opcode lists.
pub(crate) fn is_opcode_list(t: u16) -> bool {
    tag::OPCODE_LIST.contains(&t)
}

// ── Encode::Dng ─────────────────────────────────────────────────────────────

/// Write `f` as a DNG.
pub(crate) fn write(
    f: &Frame<'_>,
    o: &Options,
    threads: usize,
    cancel: Cancel,
) -> Result<(Vec<u8>, DngWritten), PixlError> {
    let s = f.sensor;
    let spp = s.channels();
    let colours = s.colours();
    let float = s.is_float();
    let mut notes = f.notes.clone();
    rationals_fit(s)?;

    let profile_has_matrix = f.profile.iter().any(|x| x.tag == tag::COLOR_MATRIX[0]);
    if colours > 1 && s.matrices.is_empty() && !profile_has_matrix {
        return Err(PixlError::invalid(
            "encode",
            "this camera has no colour matrix (LibRaw's table holds none for it), and a DNG must state its ColorMatrix1 — use a pixel encoding with RawMode::Develop and calibrate off",
        ));
    }
    if float && o.compression == DngCompression::Lossless {
        return Err(PixlError::invalid(
            "encode.compression",
            "lossless JPEG holds integers, and this frame's samples are floating point — use DngCompression::Uncompressed",
        ));
    }
    let interleave = jxl_interleave(s, o.compression)?;

    // ── what is stored ─────────────────────────────────────────────────────
    let full = Area {
        x: 0,
        y: 0,
        width: s.width,
        height: s.height,
    };
    let stored = match o.crop {
        DngCrop::None => full,
        DngCrop::ActiveArea | DngCrop::Best => s.active,
    };
    let opcode_lists = f.raw_tags.iter().filter(|t| is_opcode_list(t.tag)).count();
    if opcode_lists > 0 && stored != full {
        return Err(PixlError::invalid(
            "encode.crop",
            "this DNG carries opcode lists whose rectangles are the stored image's — set crop to DngCrop::None to keep the stored image as it is",
        ));
    }
    if opcode_lists > 0 && o.apply_scaling {
        return Err(PixlError::invalid(
            "encode.apply_scaling",
            "this DNG carries opcode lists that act on its values as stored — set apply_scaling to false",
        ));
    }
    let raw_tags: Vec<Field> = if stored == full && !o.apply_scaling {
        f.raw_tags.clone()
    } else {
        // What still holds of them: the noise profile is in normalised
        // values, the scales are the photosites' own.
        f.raw_tags
            .iter()
            .filter(|t| matches!(t.tag, 51041 | 50718 | 50780 | 50737 | 50738))
            .cloned()
            .collect()
    };
    if raw_tags.len() < f.raw_tags.len() {
        notes.push(
            "the source's masked areas, user crop or gain table map hold the source's coordinates, and are left out with the stored area changed".to_string(),
        );
    }

    // ── samples and levels ─────────────────────────────────────────────────
    // Levels a scale divides by are held first (Pass 98): the reader's
    // develop checks them, and the writer scales by them too.
    if o.apply_scaling {
        crate::raw_scene::check_levels(s)?;
    }
    let samples = stored_samples(s, stored, o.apply_scaling, threads);
    cancel.check("encode")?;
    let levels = if o.apply_scaling {
        OutLevels::unit(spp, float)
    } else {
        out_levels(s)?
    };
    let mut raw = Vec::new();
    raw.push(long(tag::NEW_SUBFILE_TYPE, &[0]));
    raw.push(long(tag::IMAGE_WIDTH, &[stored.width as u32]));
    raw.push(long(tag::IMAGE_LENGTH, &[stored.height as u32]));
    raw.push(short(
        tag::BITS_PER_SAMPLE,
        &vec![if float { 32 } else { 16 }; spp],
    ));
    raw.push(short(tag::SAMPLES_PER_PIXEL, &[spp as u16]));
    raw.push(short(tag::PLANAR_CONFIGURATION, &[1]));
    if float {
        raw.push(short(tag::SAMPLE_FORMAT, &vec![3; spp]));
    }
    match &s.layout {
        Layout::Cfa(cfa) => {
            raw.push(short(tag::PHOTOMETRIC, &[32803]));
            let (cw, ch) = cfa.size();
            let mut codes = Vec::with_capacity(colours);
            for c in 0..colours {
                codes.push(code_of(cfa.letter(c), colours)?);
            }
            if (1..codes.len()).any(|i| codes[..i].contains(&codes[i])) {
                return Err(PixlError::invalid(
                    "encode",
                    format!(
                        "this sensor's colour filter array (`{}`) tells two colours of one name apart, which CFAPlaneColor cannot state",
                        cfa.name()
                    ),
                ));
            }
            // The pattern's origin is the active area's corner.
            let mut pattern = Vec::with_capacity(cw * ch);
            for r in 0..ch {
                for c in 0..cw {
                    pattern.push(codes[cfa.colour(s.active.y + r, s.active.x + c)]);
                }
            }
            raw.push(short(tag::CFA_REPEAT_PATTERN_DIM, &[ch as u16, cw as u16]));
            raw.push(byte(tag::CFA_PATTERN, &pattern));
            // CFAPattern names colour codes, so the planes' order is
            // CFAPlaneColor's alone.
            raw.push(byte(
                tag::CFA_PLANE_COLOR,
                f.plane_colours.as_deref().unwrap_or(&codes),
            ));
            raw.push(short(tag::CFA_LAYOUT, &[1]));
        }
        Layout::Mono | Layout::Linear { .. } => raw.push(short(tag::PHOTOMETRIC, &[34892])),
    }
    if interleave > 1 {
        raw.push(short(tag::ROW_INTERLEAVE_FACTOR, &[interleave as u16]));
        raw.push(short(tag::COLUMN_INTERLEAVE_FACTOR, &[interleave as u16]));
    }
    levels.fields(&mut raw);
    let white_level = levels.white.iter().map(|&w| w as f32).collect();
    // The geometry inside the stored image.
    if stored == full && s.active != full {
        let a = s.active;
        raw.push(long(
            tag::ACTIVE_AREA,
            &[
                a.y as u32,
                a.x as u32,
                (a.y + a.height) as u32,
                (a.x + a.width) as u32,
            ],
        ));
    }
    if let (DngCrop::None | DngCrop::Best, Some(c)) = (o.crop, s.crop) {
        raw.push(long(
            tag::DEFAULT_CROP_ORIGIN,
            &[(c.x - s.active.x) as u32, (c.y - s.active.y) as u32],
        ));
        raw.push(long(
            tag::DEFAULT_CROP_SIZE,
            &[c.width as u32, c.height as u32],
        ));
    }
    raw.extend(raw_tags.iter().cloned());

    // ── the tiles ──────────────────────────────────────────────────────────
    let components = match (&s.layout, o.compression) {
        (Layout::Cfa(cfa), DngCompression::Lossless) if cfa.size().0 == 2 => 2,
        _ => spp,
    };
    let compression = if float {
        TileCompression::None
    } else {
        match o.compression {
            DngCompression::Uncompressed => TileCompression::None,
            DngCompression::Lossless => TileCompression::Ljpeg {
                predictor: o.predictor,
                components,
            },
            DngCompression::JxlLossless { effort, .. } => TileCompression::Jxl { effort },
        }
    };
    let tiles = encode_tiles(
        &samples,
        stored.width,
        stored.height,
        spp,
        compression,
        interleave,
        threads,
        cancel,
    )?;
    raw.push(short(tag::COMPRESSION, &[compression.code()]));

    // ── previews ───────────────────────────────────────────────────────────
    let rendering = if o.preview || o.thumbnail {
        Some(render(s, threads, cancel)?)
    } else {
        None
    };
    let preview = match (&rendering, o.preview) {
        (Some(r), true) => {
            let img = fit(r.clone(), PREVIEW_SIDE)?;
            let jpeg = crate::encode::jpeg::encode(
                &img,
                PREVIEW_QUALITY,
                Subsampling::Yuv420,
                true,
                &Meta::default(),
            )?;
            Some((img.width, img.height, jpeg))
        }
        _ => None,
    };
    let thumbnail = match (&rendering, o.thumbnail) {
        (Some(r), true) => Some(fit(r.clone(), THUMBNAIL_SIDE)?),
        _ => None,
    };
    drop(rendering);
    cancel.check("encode")?;

    // ── IFD0 ───────────────────────────────────────────────────────────────
    let mut root = Vec::new();
    let mut version = [1u8, 4, 0, 0];
    let mut matrices = Vec::new();
    if f.profile.is_empty() {
        let usable: Vec<_> = s
            .matrices
            .iter()
            .filter(|m| m.illuminant != Illuminant::Other)
            .collect();
        if usable.len() < s.matrices.len() {
            notes.push(
                "a matrix calibrated under a light stated only by its chromaticity is left out"
                    .to_string(),
            );
        }
        // Coolest first, the DNG convention (the sensor sorts them so).
        let usable: Vec<_> = match usable.len() {
            0..=3 => usable,
            _ => vec![usable[0], usable[usable.len() - 1]],
        };
        for (i, m) in usable.iter().enumerate() {
            let values: Vec<(i32, i32)> = m
                .xyz_to_camera
                .iter()
                .flatten()
                .map(|&v| to_srational(v))
                .collect();
            root.push(srational(tag::COLOR_MATRIX[i], &values));
            root.push(short(
                tag::CALIBRATION_ILLUMINANT[i],
                &[m.illuminant.exif_code()],
            ));
            matrices.push(format!("{:?}", m.illuminant));
        }
        if usable.len() == 3 {
            version = [1, 6, 0, 0];
        }
        let neutral = f.as_shot.clone().or_else(|| {
            s.as_shot_neutral
                .as_ref()
                .map(|n| n.iter().map(|&v| to_rational(v)).collect())
        });
        if let Some(n) = neutral {
            root.push(rational(tag::AS_SHOT_NEUTRAL, &n));
        }
    } else {
        root.extend(f.profile.iter().cloned());
        for (i, &t) in tag::COLOR_MATRIX.iter().enumerate() {
            if f.profile.iter().any(|x| x.tag == t) {
                matrices.push(format!("ColorMatrix{}", i + 1));
            }
        }
        if f.profile.iter().any(|x| x.tag == 52531) {
            version = [1, 6, 0, 0];
        }
    }
    // JPEG XL tiles and ColumnInterleaveFactor are DNG 1.7's: a reader
    // older than that cannot read the raw image, so the file says so.
    let jxl = matches!(compression, TileCompression::Jxl { .. });
    if jxl {
        version = [1, 7, 0, 0];
    }
    root.push(byte(tag::DNG_VERSION, &version));
    root.push(byte(
        tag::DNG_BACKWARD_VERSION,
        &if jxl {
            [1, 7, 0, 0]
        } else if float {
            [1, 4, 0, 0]
        } else {
            [1, 1, 0, 0]
        },
    ));
    root.push(ascii(tag::UNIQUE_CAMERA_MODEL, &f.unique_model));
    root.push(short(tag::ORIENTATION, &[f.orientation.clamp(1, 8)]));
    root.push(ascii(0x0131, &software()));
    let mut maker_note = false;
    if let Some(p) = &f.private_data {
        root.push(byte(tag::DNG_PRIVATE_DATA, p));
        maker_note = true;
    } else if let Some(m) = &f.maker_note {
        root.push(byte(tag::DNG_PRIVATE_DATA, &private_maker_note(m)?));
        if !f.profile.iter().any(|x| x.tag == 50741) {
            root.push(short(50741, &[0]));
        }
        maker_note = true;
    }
    let mut original_embedded = false;
    if o.embed_original {
        match &f.original {
            Original::Camera { name, bytes } => {
                let data = original_raw_file_data(bytes, threads)?;
                let digest = md5::compute(&data).0;
                if !name.is_empty() {
                    root.push(ascii(tag::ORIGINAL_RAW_FILE_NAME, name));
                }
                root.push(field(tag::ORIGINAL_RAW_FILE_DATA, 7, data));
                root.push(byte(tag::ORIGINAL_RAW_FILE_DIGEST, &digest));
                original_embedded = true;
            }
            Original::Embedded(fields) => {
                root.extend(fields.iter().cloned());
                original_embedded = true;
            }
            Original::None => {
                return Err(PixlError::invalid(
                    "encode.embed_original",
                    "this DNG carries no original raw file to embed (a DNG is its own original) — set embed_original to false",
                ));
            }
        }
    } else if let Original::Camera { name, .. } = &f.original
        && !name.is_empty()
    {
        root.push(ascii(tag::ORIGINAL_RAW_FILE_NAME, name));
    }
    cancel.check("encode")?;

    // The camera's EXIF: its IFD0 tags beside the DNG's (Orientation and
    // Software are the DNG's own), Make and Model where it has none.
    let mut exif = f.exif.clone();
    exif.root.retain(|x| x.tag != 0x0112 && x.tag != 0x0131);
    for (t, v) in [(0x010F, &f.make), (0x0110, &f.model)] {
        if let (None, Some(v)) = (Exif::find(&exif.root, t), v) {
            exif.root.push(ascii(t, v));
        }
    }
    if let Some(e) = &mut exif.exif {
        e.retain(|x| x.tag != 0x927C);
    }

    let compression_name = compression.describe(float, interleave);
    let bytes = assemble(Assembly {
        raw,
        tiles,
        root,
        exif,
        preview,
        thumbnail,
    })?;
    if o.apply_scaling {
        notes.push("apply_scaling: black and white rescaled to 0 and 65535 (1.0 for floats), values outside clipped".to_string());
    }
    Ok((
        bytes,
        DngWritten {
            compression: compression_name,
            width: stored.width as u32,
            height: stored.height as u32,
            samples_per_pixel: spp as u8,
            floating_point: float,
            white_level,
            black_repeat: vec![levels.repeat.0 as u32, levels.repeat.1 as u32],
            baseline_exposure: 0.0,
            matrices,
            preview: o.preview,
            thumbnail: o.thumbnail,
            original_embedded,
            maker_note,
            opcode_lists: raw_tags.iter().filter(|t| is_opcode_list(t.tag)).count() as u32,
            notes,
        },
    ))
}

/// `DngCompression::JxlLossless`'s interleave factor once it is held to
/// the frame (1 for every other compression): the frame must be integers
/// in one or three samples (a JPEG XL tile's colour channels), and a
/// factor past 1 must be its colour filter array's repeat, square.
fn jxl_interleave(s: &Sensor<'_>, compression: DngCompression) -> Result<usize, PixlError> {
    let DngCompression::JxlLossless { interleave, .. } = compression else {
        return Ok(1);
    };
    if s.is_float() {
        return Err(PixlError::invalid(
            "encode.compression",
            "PIXL writes a DNG's JPEG XL tiles as integers, and this frame's samples are floating point — use DngCompression::Uncompressed",
        ));
    }
    if !matches!(s.channels(), 1 | 3) {
        return Err(PixlError::invalid(
            "encode.compression",
            format!(
                "a JPEG XL tile holds one or three colour channels, and this frame has {} samples per pixel — use DngCompression::Lossless",
                s.channels()
            ),
        ));
    }
    let interleave = usize::from(interleave);
    if interleave == 1 {
        return Ok(1);
    }
    match &s.layout {
        Layout::Cfa(cfa) if cfa.size() == (interleave, interleave) => Ok(interleave),
        Layout::Cfa(cfa) => Err(PixlError::invalid(
            "encode.compression.interleave",
            format!(
                "an interleave of {interleave} must be this colour filter array's repeat, and `{}` repeats every {} × {} — set it to 1, or to the repeat where it is square",
                cfa.name(),
                cfa.size().1,
                cfa.size().0
            ),
        )),
        Layout::Mono | Layout::Linear { .. } => Err(PixlError::invalid(
            "encode.compression.interleave",
            "an interleave past 1 groups a colour filter array's planes, and this frame has none — set it to 1",
        )),
    }
}

fn software() -> String {
    format!("PIXL {}", env!("CARGO_PKG_VERSION"))
}

/// The TIFF/EP colour code of a filter colour's letter.
fn code_of(letter: u8, colours: usize) -> Result<u8, PixlError> {
    Ok(match letter {
        b'R' => 0,
        b'G' => 1,
        b'B' => 2,
        b'C' => 3,
        b'M' => 4,
        b'Y' => 5,
        b'W' => 6,
        other => {
            return Err(PixlError::invalid(
                "encode",
                format!(
                    "this {colours}-colour sensor has a filter colour `{}` that CFAPattern has no code for",
                    other as char
                ),
            ));
        }
    })
}

/// Adobe's "MakN" DNGPrivateData: `Adobe\0`, `MakN`, the count of what
/// follows (big-endian), the original file's byte order, the MakerNote's
/// original offset (big-endian) and the MakerNote.
fn private_maker_note(m: &MakerNote) -> Result<Vec<u8>, PixlError> {
    let count = u32::try_from(m.bytes.len() + 6).map_err(|_| fail("a MakerNote past 4 GB"))?;
    let offset = u32::try_from(m.offset).unwrap_or(0);
    let mut out = b"Adobe\0MakN".to_vec();
    out.extend_from_slice(&count.to_be_bytes());
    out.extend_from_slice(if m.big_endian { b"MM" } else { b"II" });
    out.extend_from_slice(&offset.to_be_bytes());
    out.extend_from_slice(&m.bytes);
    Ok(out)
}

/// OriginalRawFileData: the data fork in 64 KiB zlib blocks behind its
/// length and an index of offsets from the fork's start; the resource fork,
/// file type and creator, and the sidecar's four blocks, all zero.
fn original_raw_file_data(bytes: &[u8], threads: usize) -> Result<Vec<u8>, PixlError> {
    use std::io::Write as _;
    const BLOCK: usize = 65536;
    let length = u32::try_from(bytes.len()).map_err(|_| fail("an original file past 4 GB"))?;
    let blocks: Vec<&[u8]> = bytes.chunks(BLOCK).collect();
    let compressed: Vec<Vec<u8>> = crate::par::map_ranges_min(
        blocks.len(),
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            blocks[first..first + count]
                .iter()
                .map(|b| {
                    let mut z = flate2::write::ZlibEncoder::new(
                        Vec::with_capacity(b.len()),
                        flate2::Compression::default(),
                    );
                    z.write_all(b).and_then(|_| z.finish())
                })
                .collect::<Vec<_>>()
        },
    )
    .into_iter()
    .flatten()
    .collect::<Result<_, _>>()
    .map_err(|e| fail(format!("compressing the original: {e}")))?;
    let mut out = length.to_be_bytes().to_vec();
    if length > 0 {
        let mut at = 4 + 4 * (compressed.len() + 1);
        out.extend_from_slice(&(at as u32).to_be_bytes());
        for c in &compressed {
            at += c.len();
            out.extend_from_slice(&(at as u32).to_be_bytes());
        }
        for c in &compressed {
            out.extend_from_slice(c);
        }
    }
    out.extend_from_slice(&[0; 28]);
    Ok(out)
}

/// The samples of `area`, every channel (not the padding samples a source
/// keeps per photosite): as stored, or scaled.
fn stored_samples(s: &Sensor<'_>, area: Area, scale: bool, threads: usize) -> SampleData<'static> {
    let channels = s.channels();
    let row_len = area.width * channels;
    let n = row_len * area.height;
    let value = |row: usize, col: usize, k: usize| -> f32 {
        let v = s.sample(row, col, k);
        if scale {
            let (b, w) = (s.black.at(row, col, k), s.white.at(row, col, k));
            (v - b) / (w - b)
        } else {
            v
        }
    };
    if s.is_float() {
        let mut out = vec![0f32; n];
        crate::par::for_each_run_min(
            &mut out,
            row_len,
            crate::par::min_rows(row_len),
            &crate::par::Threads::Scoped(threads as u32),
            |first, rows| {
                for (j, line) in rows.chunks_exact_mut(row_len).enumerate() {
                    let row = area.y + first + j;
                    for (i, o) in line.iter_mut().enumerate() {
                        *o = value(row, area.x + i / channels, i % channels);
                    }
                }
            },
        );
        SampleData::F32(out)
    } else {
        let mut out = vec![0u16; n];
        crate::par::for_each_run_min(
            &mut out,
            row_len,
            crate::par::min_rows(row_len),
            &crate::par::Threads::Scoped(threads as u32),
            |first, rows| {
                for (j, line) in rows.chunks_exact_mut(row_len).enumerate() {
                    let row = area.y + first + j;
                    for (i, o) in line.iter_mut().enumerate() {
                        let v = value(row, area.x + i / channels, i % channels);
                        *o = if scale {
                            (v.clamp(0.0, 1.0) * 65535.0).round() as u16
                        } else {
                            v as u16
                        };
                    }
                }
            },
        );
        SampleData::U16(std::borrow::Cow::Owned(out))
    }
}

/// The levels a DNG states: the black pattern (rows × columns × samples,
/// from the active area's corner), its deltas and the white per sample.
struct OutLevels {
    repeat: (usize, usize),
    black: Vec<f64>,
    delta_h: Option<Vec<f64>>,
    delta_v: Option<Vec<f64>>,
    white: Vec<f64>,
    float: bool,
}

impl OutLevels {
    /// After `apply_scaling`: black 0, white the full range.
    fn unit(spp: usize, float: bool) -> OutLevels {
        OutLevels {
            repeat: (1, 1),
            black: vec![0.0; spp],
            delta_h: None,
            delta_v: None,
            white: vec![if float { 1.0 } else { 65535.0 }; spp],
            float,
        }
    }

    fn fields(&self, out: &mut Vec<Field>) {
        let (rows, cols) = self.repeat;
        out.push(short(
            tag::BLACK_LEVEL_REPEAT_DIM,
            &[rows as u16, cols as u16],
        ));
        if self
            .black
            .iter()
            .all(|v| v.fract() == 0.0 && *v >= 0.0 && *v <= f64::from(u32::MAX))
        {
            out.push(long(
                tag::BLACK_LEVEL,
                &self.black.iter().map(|&v| v as u32).collect::<Vec<_>>(),
            ));
        } else {
            out.push(rational(
                tag::BLACK_LEVEL,
                &self
                    .black
                    .iter()
                    .map(|&v| to_rational(v))
                    .collect::<Vec<_>>(),
            ));
        }
        if let Some(h) = &self.delta_h {
            out.push(srational(
                tag::BLACK_LEVEL_DELTA_H,
                &h.iter().map(|&v| to_srational(v)).collect::<Vec<_>>(),
            ));
        }
        if let Some(v) = &self.delta_v {
            out.push(srational(
                tag::BLACK_LEVEL_DELTA_V,
                &v.iter().map(|&x| to_srational(x)).collect::<Vec<_>>(),
            ));
        }
        // A float image's white is 1.0 unless stated.
        if !(self.float && self.white.iter().all(|&w| w == 1.0)) {
            out.push(long(
                tag::WHITE_LEVEL,
                &self
                    .white
                    .iter()
                    .map(|&w| w.round() as u32)
                    .collect::<Vec<_>>(),
            ));
        }
    }
}

/// The sensor's levels as the DNG states them.
fn out_levels(s: &Sensor<'_>) -> Result<OutLevels, PixlError> {
    let (b, w) = (&s.black, &s.white);
    let spp = s.channels();
    let (bw, bh) = (b.width, b.height);
    let at = |lv: &crate::raw::sensor::Levels, r: usize, c: usize, k: usize| -> f64 {
        f64::from(lv.values[((r % lv.height) * lv.width + c % lv.width) * lv.samples + k])
    };
    // The pattern from the active area's corner, at its smallest period.
    let pattern = |r: usize, c: usize, k: usize| at(b, s.active.y + r, s.active.x + c, k);
    let period = |len: usize, same: &dyn Fn(usize, usize) -> bool| -> usize {
        (1..=len)
            .filter(|p| len.is_multiple_of(*p))
            .find(|&p| (0..len).all(|i| same(i, i % p)))
            .unwrap_or(len)
    };
    let rows = period(bh, &|i, j| {
        (0..bw).all(|c| (0..spp).all(|k| pattern(i, c, k) == pattern(j, c, k)))
    });
    let cols = period(bw, &|i, j| {
        (0..bh).all(|r| (0..spp).all(|k| pattern(r, i, k) == pattern(r, j, k)))
    });
    if rows > MAX_BLACK_REPEAT || cols > MAX_BLACK_REPEAT {
        return Err(PixlError::invalid(
            "encode",
            format!(
                "this sensor's black level repeats over {cols}×{rows} photosites, more than the {MAX_BLACK_REPEAT}×{MAX_BLACK_REPEAT} a DNG reader takes — set apply_scaling to true"
            ),
        ));
    }
    let mut black = Vec::with_capacity(rows * cols * spp);
    for r in 0..rows {
        for c in 0..cols {
            for k in 0..spp {
                black.push(pattern(r, c, k));
            }
        }
    }
    let delta = |d: &Option<Vec<f32>>, start: usize, len: usize| -> Option<Vec<f64>> {
        d.as_ref().map(|d| {
            d[start..start + len]
                .iter()
                .map(|&v| f64::from(v))
                .collect()
        })
    };
    let delta_h = delta(&b.cols, s.active.x, s.active.width);
    let delta_v = delta(&b.rows, s.active.y, s.active.height);
    // Each phase's largest delta, as a reader takes them.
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
    let (mh, mv) = (phase_max(&delta_h, cols), phase_max(&delta_v, rows));
    // The smallest range white − black over both tiles' common period.
    let lr = lcm(bh, w.height);
    let lc = lcm(bw, w.width);
    let mut white = Vec::with_capacity(spp);
    for k in 0..spp {
        let mut largest = f64::NEG_INFINITY;
        for r in 0..rows {
            for c in 0..cols {
                largest = largest.max(black[(r * cols + c) * spp + k] + mv[r] + mh[c]);
            }
        }
        let mut range = f64::INFINITY;
        for r in 0..lr {
            for c in 0..lc {
                range = range.min(at(w, r, c, k) - at(b, r, c, k));
            }
        }
        white.push(largest + range);
    }
    if s.is_float() && white.iter().any(|v| v.fract() != 0.0) {
        return Err(PixlError::invalid(
            "encode.apply_scaling",
            "this floating-point frame's white level is not a whole number, which WhiteLevel cannot state — set apply_scaling to true",
        ));
    }
    Ok(OutLevels {
        repeat: (rows, cols),
        black,
        delta_h,
        delta_v,
        white,
        float: s.is_float(),
    })
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a as u64, b as u64) as usize * b
}

// ── tiles ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
enum TileCompression {
    None,
    Ljpeg {
        predictor: u8,
        components: usize,
    },
    /// Deflate with the floating-point predictor (floats only).
    Deflate,
    /// Lossless JPEG XL, one codestream per tile (integers only).
    Jxl {
        effort: u8,
    },
}

impl TileCompression {
    /// `DngWritten.compression`: the tiles' compression as written, for
    /// both writers (`float`: 32-bit float samples; `interleave`: the
    /// stored image's fields each way, 1 for none).
    fn describe(self, float: bool, interleave: usize) -> String {
        match self {
            TileCompression::None if float => "uncompressed, 32-bit float".to_string(),
            TileCompression::None => "uncompressed".to_string(),
            TileCompression::Ljpeg {
                predictor,
                components,
            } => format!("lossless JPEG, predictor {predictor}, {components} component(s)"),
            TileCompression::Deflate => "deflate, floating-point predictor".to_string(),
            TileCompression::Jxl { effort } if interleave > 1 => format!(
                "JPEG XL lossless, effort {effort}, interleaved {interleave} × {interleave}"
            ),
            TileCompression::Jxl { effort } => {
                format!("JPEG XL lossless, effort {effort}, not interleaved")
            }
        }
    }
}

impl TileCompression {
    fn code(self) -> u16 {
        match self {
            TileCompression::None => 1,
            TileCompression::Ljpeg { .. } => 7,
            TileCompression::Deflate => 8,
            TileCompression::Jxl { .. } => 52546,
        }
    }
}

/// Every 256 × 256 tile of a `width × height × spp` image, encoded on
/// `threads` threads, in tile order (each tile is its own codestream, so
/// the bytes do not depend on the count). With `interleave` past 1 the
/// image is stored in that many fields both ways
/// ([`super::read::field_order`], the reader's inverse) and tiled as
/// stored. A tile past the stored image's edge repeats its last column
/// and row.
#[expect(clippy::too_many_arguments)]
fn encode_tiles(
    samples: &SampleData<'_>,
    width: usize,
    height: usize,
    spp: usize,
    compression: TileCompression,
    interleave: usize,
    threads: usize,
    cancel: Cancel,
) -> Result<Vec<Vec<u8>>, PixlError> {
    let across = width.div_ceil(TILE);
    let down = height.div_ceil(TILE);
    let n = across * down;
    // The whole stored image split into fields (the DNG SDK's
    // row-interleaved image), as the reader takes it back. Not yet checked
    // against an Adobe-written JPEG XL DNG, which may interleave within each
    // tile instead: 1 is the one layout stated as safe for other readers.
    let order = Order {
        rows: super::read::field_order(height, interleave),
        cols: super::read::field_order(width, interleave),
    };
    let mut out = Vec::with_capacity(n);
    let batch = threads.max(1) * 8;
    for start in (0..n).step_by(batch) {
        cancel.check("encode")?;
        let count = batch.min(n - start);
        let done = crate::par::map_ranges_min(
            count,
            1,
            &crate::par::Threads::Scoped(threads as u32),
            |first, k| {
                (start + first..start + first + k)
                    .map(|i| {
                        let (tx, ty) = ((i % across) * TILE, (i / across) * TILE);
                        tile(samples, &order, spp, tx, ty, compression)
                    })
                    .collect::<Vec<_>>()
            },
        );
        for t in done.into_iter().flatten() {
            out.push(t?);
        }
    }
    Ok(out)
}

/// The image's row and column stored at each position.
struct Order {
    rows: Vec<usize>,
    cols: Vec<usize>,
}

fn tile(
    samples: &SampleData<'_>,
    order: &Order,
    spp: usize,
    tx: usize,
    ty: usize,
    compression: TileCompression,
) -> Result<Vec<u8>, PixlError> {
    let (width, height) = (order.cols.len(), order.rows.len());
    let index = |r: usize, c: usize, k: usize| {
        let (r, c) = ((ty + r).min(height - 1), (tx + c).min(width - 1));
        (order.rows[r] * width + order.cols[c]) * spp + k
    };
    match samples {
        SampleData::U16(d) => {
            let mut t = Vec::with_capacity(TILE * TILE * spp);
            for r in 0..TILE {
                for c in 0..TILE {
                    for k in 0..spp {
                        t.push(d[index(r, c, k)]);
                    }
                }
            }
            Ok(match compression {
                TileCompression::Ljpeg {
                    predictor,
                    components,
                } => ljpeg::encode(&t, TILE * spp / components, TILE, components, predictor),
                TileCompression::Jxl { effort } => jxl_tile(&t, spp, effort)?,
                _ => t.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            })
        }
        SampleData::F32(d) => {
            let mut t = Vec::with_capacity(TILE * TILE * spp);
            for r in 0..TILE {
                for c in 0..TILE {
                    for k in 0..spp {
                        t.push(d[index(r, c, k)]);
                    }
                }
            }
            Ok(match compression {
                TileCompression::Deflate => deflate_floats(&t, TILE * spp, spp),
                _ => t.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            })
        }
    }
}

/// One `TILE × TILE × spp` tile of 16-bit samples as a lossless JPEG XL
/// codestream: 16 bits per sample, `spp` (1 or 3) colour channels, no
/// colour conversion, encoded on one thread (the tiles are the
/// parallelism).
fn jxl_tile(t: &[u16], spp: usize, effort: u8) -> Result<Vec<u8>, PixlError> {
    let img = Image {
        width: TILE as u32,
        height: TILE as u32,
        channels: spp as u8,
        depth: crate::request::Depth::Sixteen,
        data: t.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        meta: Meta::default(),
    };
    crate::encode::jxl::encode_pixels(
        &img,
        crate::encode::jxl::Mode::Lossless,
        effort,
        1,
        &Meta::default(),
    )
}

/// Floats with the floating-point predictor (TIFF Technical Note 3): each
/// row's samples as big-endian byte planes, the most significant first,
/// each byte less the one `spp` before it; then deflated.
fn deflate_floats(t: &[f32], row_len: usize, spp: usize) -> Vec<u8> {
    use std::io::Write as _;
    let mut planes = vec![0u8; t.len() * 4];
    for (row, src) in t.chunks_exact(row_len).enumerate() {
        let line = &mut planes[row * row_len * 4..(row + 1) * row_len * 4];
        for (j, v) in src.iter().enumerate() {
            for (k, b) in v.to_be_bytes().into_iter().enumerate() {
                line[k * row_len + j] = b;
            }
        }
        for i in (spp..line.len()).rev() {
            line[i] = line[i].wrapping_sub(line[i - spp]);
        }
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    // Writing into a Vec cannot fail.
    let _ = z.write_all(&planes);
    z.finish().unwrap_or_default()
}

// ── previews ────────────────────────────────────────────────────────────────

/// PIXL's `Develop` of the frame, every toggle on, the default crop, as
/// 16-bit sRGB (a monochrome frame's grey in three channels), unturned.
fn render(s: &Sensor<'_>, threads: usize, cancel: Cancel) -> Result<Image, PixlError> {
    let img = crate::raw::develop::develop(
        s,
        crate::raw::develop::DevelopOptions {
            scaling: true,
            demosaic: matches!(s.layout, Layout::Cfa(_)),
            white_balance: s.as_shot_neutral.is_some() && s.colours() > 1,
            calibrate: s.colours() > 1,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: crate::request::RawResolution::Full,
        },
        &crate::request::CameraColour::Container,
        crate::framing::Orientation::Normal,
        threads,
        cancel,
    )?;
    if img.channels == 3 {
        return Ok(img);
    }
    let data = img
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|v| [v[0], v[1], v[0], v[1], v[0], v[1]])
        .collect();
    Ok(Image {
        channels: 3,
        data,
        ..img
    })
}

/// `img` (16-bit) fitted inside `side` × `side` (never enlarged), as
/// 8-bit.
fn fit(img: Image, side: u32) -> Result<Image, PixlError> {
    let longest = img.width.max(img.height);
    let img = if longest > side {
        let scale = f64::from(side) / f64::from(longest);
        let w = ((f64::from(img.width) * scale).round() as u32).max(1);
        let h = ((f64::from(img.height) * scale).round() as u32).max(1);
        crate::resize::resize(img, w, h, Resampler::Lanczos3)?
    } else {
        img
    };
    let data = img
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| ((u32::from(u16::from_ne_bytes([v[0], v[1]])) * 255 + 32767) / 65535) as u8)
        .collect();
    Ok(Image {
        depth: crate::request::Depth::Eight,
        data,
        meta: Meta::default(),
        ..img
    })
}

// ── the file ────────────────────────────────────────────────────────────────

struct Assembly {
    /// The raw image's tags (no offsets) and its encoded tiles.
    raw: Vec<Field>,
    tiles: Vec<Vec<u8>>,
    /// IFD0's own tags.
    root: Vec<Field>,
    /// The camera's EXIF: photographic IFD0 tags, Exif and GPS IFDs.
    exif: Exif,
    /// A JPEG preview: width, height, bytes.
    preview: Option<(u32, u32, Vec<u8>)>,
    /// An 8-bit RGB thumbnail; with one, the raw image is a SubIFD.
    thumbnail: Option<Image>,
}

type Dir<'a, W> = DirectoryEncoder<'a, W, TiffKindStandard>;

fn put_all<W: Write + Seek>(dir: &mut Dir<'_, W>, fields: &[Field]) -> Result<(), PixlError> {
    for f in fields {
        crate::exif::put(dir, f).map_err(|e| fail(e.to_string()))?;
    }
    Ok(())
}

/// Write the tiles, then their tags and the image's.
fn put_image<W: Write + Seek>(
    dir: &mut Dir<'_, W>,
    fields: &[Field],
    tiles: &[Vec<u8>],
) -> Result<(), PixlError> {
    let mut offsets = Vec::with_capacity(tiles.len());
    let mut counts = Vec::with_capacity(tiles.len());
    for t in tiles {
        let at = dir.write_data(&t[..]).map_err(tiff_err)?;
        offsets.push(u32::try_from(at).map_err(|_| fail("the DNG passes 4 GB"))?);
        counts.push(t.len() as u32);
    }
    put_all(dir, fields)?;
    put_all(
        dir,
        &[
            long(tag::TILE_WIDTH, &[TILE as u32]),
            long(tag::TILE_LENGTH, &[TILE as u32]),
            long(tag::TILE_OFFSETS, &offsets),
            long(tag::TILE_BYTE_COUNTS, &counts),
        ],
    )
}

/// A strip of bytes and its tags.
fn put_strip<W: Write + Seek>(
    dir: &mut Dir<'_, W>,
    fields: &[Field],
    rows: u32,
    bytes: &[u8],
) -> Result<(), PixlError> {
    let at = dir.write_data(bytes).map_err(tiff_err)?;
    let at = u32::try_from(at).map_err(|_| fail("the DNG passes 4 GB"))?;
    put_all(dir, fields)?;
    put_all(
        dir,
        &[
            long(tag::STRIP_OFFSETS, &[at]),
            long(tag::ROWS_PER_STRIP, &[rows]),
            long(tag::STRIP_BYTE_COUNTS, &[bytes.len() as u32]),
        ],
    )
}

fn assemble(a: Assembly) -> Result<Vec<u8>, PixlError> {
    let mut out = Cursor::new(Vec::new());
    let mut enc = TiffEncoder::new(&mut out).map_err(tiff_err)?;
    let mut subs: Vec<u32> = Vec::new();
    if a.thumbnail.is_some() {
        let mut dir = enc.extra_directory().map_err(tiff_err)?;
        put_image(&mut dir, &a.raw, &a.tiles)?;
        subs.push(pointer(
            dir.finish_with_offsets().map_err(tiff_err)?.pointer.0,
        )?);
    }
    if let Some((w, h, jpeg)) = &a.preview {
        let mut dir = enc.extra_directory().map_err(tiff_err)?;
        put_strip(
            &mut dir,
            &[
                long(tag::NEW_SUBFILE_TYPE, &[1]),
                long(tag::IMAGE_WIDTH, &[*w]),
                long(tag::IMAGE_LENGTH, &[*h]),
                short(tag::BITS_PER_SAMPLE, &[8, 8, 8]),
                short(tag::COMPRESSION, &[7]),
                short(tag::PHOTOMETRIC, &[6]),
                short(tag::SAMPLES_PER_PIXEL, &[3]),
                short(tag::PLANAR_CONFIGURATION, &[1]),
                short(530, &[2, 2]), // YCbCrSubSampling: 4:2:0
                ascii(50966, "PIXL"),
                ascii(50967, env!("CARGO_PKG_VERSION")),
                long(tag::PREVIEW_COLOR_SPACE, &[2]),
            ],
            *h,
            jpeg,
        )?;
        subs.push(pointer(
            dir.finish_with_offsets().map_err(tiff_err)?.pointer.0,
        )?);
    }
    let lifted = crate::exif::write_exif(a.exif, &mut enc).map_err(|e| fail(e.to_string()))?;
    let mut dir = enc.image_directory().map_err(tiff_err)?;
    match &a.thumbnail {
        Some(t) => put_strip(
            &mut dir,
            &[
                long(tag::NEW_SUBFILE_TYPE, &[1]),
                long(tag::IMAGE_WIDTH, &[t.width]),
                long(tag::IMAGE_LENGTH, &[t.height]),
                short(tag::BITS_PER_SAMPLE, &[8, 8, 8]),
                short(tag::COMPRESSION, &[1]),
                short(tag::PHOTOMETRIC, &[2]),
                short(tag::SAMPLES_PER_PIXEL, &[3]),
                short(tag::PLANAR_CONFIGURATION, &[1]),
            ],
            t.height,
            &t.data,
        )?,
        None => put_image(&mut dir, &a.raw, &a.tiles)?,
    }
    // The camera's photographic tags first: the DNG's own win.
    lifted
        .write_root(&mut dir)
        .map_err(|e| fail(e.to_string()))?;
    put_all(&mut dir, &a.root)?;
    if !subs.is_empty() {
        put_all(&mut dir, &[long(330, &subs)])?;
    }
    dir.finish().map_err(tiff_err)?;
    Ok(out.into_inner())
}

fn pointer(at: u64) -> Result<u32, PixlError> {
    u32::try_from(at).map_err(|_| fail("the DNG passes 4 GB"))
}

// ── Encode::LinearDng ───────────────────────────────────────────────────────

/// The primaries a linear DNG can state for a linear description of its
/// pixels: CICP transfer 8 with primaries 1, 9 or 12 (sRGB/BT.709, BT.2020,
/// Display P3), or PIXL's linear PixlRGB profile (a Scene frame's, the
/// working space); `None` for anything else.
pub(crate) fn linear_primaries(cicp: Option<Cicp>, icc: Option<&[u8]>) -> Option<[[f64; 2]; 3]> {
    if icc.is_some_and(crate::color::cms::is_linear_pixlrgb) {
        return Some(crate::color::pixlrgb::PRIMARIES_XY);
    }
    cicp.filter(|c| c.transfer == 8 && matches!(c.primaries, 1 | 9 | 12))
        .and_then(|c| crate::color::hdr::primaries_of_code(c.primaries))
}

/// The rendered frame `img` as a linear DNG: LinearRaw, three samples,
/// ColorMatrix1 = XYZ → its primaries at D65, AsShotNeutral 1, 1, 1; the
/// EXIF and XMP `meta` carries (the metadata policy's), Orientation the
/// EXIF's own (the pixels are as the other sinks write them). `described`
/// is the conversion's own description of the pixels (its ICC profile and
/// CICP).
pub(crate) fn linear(
    img: &Image,
    compression: LinearDngCompression,
    meta: &Meta,
    described: &Meta,
    threads: usize,
) -> Result<(Vec<u8>, DngWritten), PixlError> {
    use crate::request::Depth;
    let Some(primaries) = linear_primaries(described.cicp, described.icc.as_deref()) else {
        return Err(PixlError::invalid(
            "colour",
            "a linear DNG holds linear light in primaries its ColorMatrix1 states, and this frame is described otherwise — convert to ColourSpaceRef::LinearSrgb or LinearPixlRgb, or keep a linear PixlRGB frame (RawMode::Scene) with ColourPolicy::Preserve",
        ));
    };
    if img.channels != 3 {
        return Err(PixlError::invalid(
            "pixel.channels",
            format!(
                "a linear DNG holds three channels, and the frame has {}",
                img.channels
            ),
        ));
    }
    let float = match (img.depth, compression) {
        (Depth::Sixteen, LinearDngCompression::Deflate)
        | (Depth::F32, LinearDngCompression::Lossless { .. }) => {
            return Err(PixlError::invalid(
                "encode.compression",
                format!("{compression:?} does not store {:?} samples", img.depth),
            ));
        }
        (Depth::Sixteen, _) => false,
        (Depth::F32, _) => true,
        (d, _) => {
            return Err(PixlError::invalid(
                "pixel.depth",
                format!(
                    "a linear DNG stores 16-bit or 32-bit float samples, and the frame is {d:?}"
                ),
            ));
        }
    };
    let (w, h) = (img.width as usize, img.height as usize);
    let (samples, exponent) = if float {
        let mut v: Vec<f32> = crate::resize::f32_samples(&img.data);
        if v.iter().any(|x| !x.is_finite()) {
            return Err(PixlError::invalid(
                "pixel.depth",
                "the frame holds a sample that is not a finite number, which a DNG cannot store",
            ));
        }
        let max = v.iter().fold(0f32, |a, &b| a.max(b));
        let k = if max > 1.0 {
            max.log2().ceil() as i32
        } else {
            0
        };
        if k > 0 {
            let s = 2f32.powi(-k);
            for x in &mut v {
                *x *= s;
            }
        }
        (SampleData::F32(v), k)
    } else {
        let v: Vec<u16> = img
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes([c[0], c[1]]))
            .collect();
        (SampleData::U16(std::borrow::Cow::Owned(v)), 0)
    };
    let tc = match compression {
        LinearDngCompression::Uncompressed => TileCompression::None,
        LinearDngCompression::Lossless { predictor } => TileCompression::Ljpeg {
            predictor,
            components: 3,
        },
        LinearDngCompression::Deflate => TileCompression::Deflate,
    };
    let tiles = encode_tiles(&samples, w, h, 3, tc, 1, threads, Cancel::of(None))?;

    let mut raw = vec![
        long(tag::NEW_SUBFILE_TYPE, &[0]),
        long(tag::IMAGE_WIDTH, &[w as u32]),
        long(tag::IMAGE_LENGTH, &[h as u32]),
        short(tag::BITS_PER_SAMPLE, &[if float { 32 } else { 16 }; 3]),
        short(tag::COMPRESSION, &[tc.code()]),
        short(tag::PHOTOMETRIC, &[34892]),
        short(tag::SAMPLES_PER_PIXEL, &[3]),
        short(tag::PLANAR_CONFIGURATION, &[1]),
    ];
    if float {
        raw.push(short(tag::SAMPLE_FORMAT, &[3, 3, 3]));
    } else {
        raw.push(long(tag::WHITE_LEVEL, &[65535, 65535, 65535]));
    }
    if matches!(tc, TileCompression::Deflate) {
        raw.push(short(tag::PREDICTOR, &[3]));
    }

    // XYZ → the primaries, at D65.
    let rgb_to_xyz = crate::color::hdr::rgb_to_xyz(primaries);
    let xyz_to_rgb = crate::color::hdr::invert(&rgb_to_xyz);
    let exif = meta
        .exif
        .as_deref()
        .and_then(|b| crate::exif::read(b).ok())
        .unwrap_or_default();
    let text = |t: u16| Exif::find(&exif.root, t).and_then(Field::text);
    let orientation = Exif::find(&exif.root, 0x0112)
        .and_then(Field::number)
        .map(|v| v as u16)
        .filter(|v| (1..=8).contains(v))
        .unwrap_or(1);
    let unique = match (text(0x010F), text(0x0110)) {
        (Some(make), Some(model)) if model.starts_with(&make) => format!("PIXL render of {model}"),
        (Some(make), Some(model)) => format!("PIXL render of {make} {model}"),
        (None, Some(model)) => format!("PIXL render of {model}"),
        _ => "PIXL render".to_string(),
    };
    let mut root = vec![
        byte(tag::DNG_VERSION, &[1, 4, 0, 0]),
        byte(
            tag::DNG_BACKWARD_VERSION,
            &if float { [1, 4, 0, 0] } else { [1, 1, 0, 0] },
        ),
        ascii(tag::UNIQUE_CAMERA_MODEL, &unique),
        short(tag::ORIENTATION, &[orientation]),
        ascii(0x0131, &software()),
        srational(
            tag::COLOR_MATRIX[0],
            &xyz_to_rgb
                .iter()
                .flatten()
                .map(|&v| to_srational(v))
                .collect::<Vec<_>>(),
        ),
        short(tag::CALIBRATION_ILLUMINANT[0], &[21]),
        rational(tag::AS_SHOT_NEUTRAL, &[(1, 1), (1, 1), (1, 1)]),
        srational(tag::BASELINE_EXPOSURE, &[(exponent, 1)]),
    ];
    if let Some(xmp) = &meta.xmp {
        root.push(byte(700, xmp));
    }
    let mut exif = exif;
    exif.root.retain(|x| x.tag != 0x0112 && x.tag != 0x0131);
    let bytes = assemble(Assembly {
        raw,
        tiles,
        root,
        exif,
        preview: None,
        thumbnail: None,
    })?;
    Ok((
        bytes,
        DngWritten {
            compression: tc.describe(float, 1),
            width: w as u32,
            height: h as u32,
            samples_per_pixel: 3,
            floating_point: float,
            white_level: vec![if float { 1.0 } else { 65535.0 }; 3],
            black_repeat: vec![1, 1],
            baseline_exposure: exponent as f32,
            matrices: vec!["D65".to_string()],
            preview: false,
            thumbnail: false,
            original_embedded: false,
            maker_note: false,
            opcode_lists: 0,
            notes: Vec::new(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rationals_are_exact_where_a_power_of_two_holds_them() {
        assert_eq!(to_srational(0.5), (1, 2));
        assert_eq!(to_srational(-3.0), (-3, 1));
        let v = f64::from(0.8458f32);
        let (n, d) = to_srational(v);
        assert_eq!(f64::from(n) / f64::from(d), v);
        let (n, d) = to_rational(2.25);
        assert_eq!(f64::from(n) / f64::from(d), 2.25);
        // Not exact: rounded at the finest denominator that fits.
        let (n, d) = to_srational(0.1);
        assert!((f64::from(n) / f64::from(d) - 0.1).abs() < 1e-9);
    }

    #[test]
    fn multiplier_ratios_are_exact() {
        assert_eq!(ratio(2034.0, 1024.0), Some((1017, 512)));
        let (n, d) = ratio(1.987_654_3, 1.0).unwrap();
        assert_eq!(n as f64 / d as f64, f64::from(1.987_654_3f32));
        assert_eq!(ratio(0.0, 1.0), None);
    }

    #[test]
    fn the_original_files_forks_are_laid_out_as_the_spec_says() {
        let bytes: Vec<u8> = (0..200_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let data = original_raw_file_data(&bytes, 3).unwrap();
        let be = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(be(0), bytes.len());
        let blocks = bytes.len().div_ceil(65536);
        let mut back = Vec::new();
        for b in 0..blocks {
            let (start, end) = (be(4 + 4 * b), be(8 + 4 * b));
            let mut z = flate2::read::ZlibDecoder::new(&data[start..end]);
            std::io::Read::read_to_end(&mut z, &mut back).unwrap();
        }
        assert_eq!(back, bytes);
        let end = be(4 + 4 * blocks);
        assert_eq!(&data[end..], &[0u8; 28][..]);
    }
}
