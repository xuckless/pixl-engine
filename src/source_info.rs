//! Per-format records on [`SourceInfo`](crate::request::SourceInfo): what a
//! file says about its *own encoding*, as opposed to its pixels or metadata.
//!
//! Each record is filled by `probe` for the source's own format only; the other
//! five stay `None`. They exist so that [`crate::suggest_encode`] can propose
//! the `Encode` that reproduces the source's encoding — and so the caller can
//! see, before any conversion, what the file states and what it does not.
//!
//! The pure helpers here (Annex K tables, the quality inversion, the `hvcC` and
//! `av1C` parsers) read bytes the decoders hand them; nothing in this module
//! touches a file or a decoder.

use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::request::{Chroma, Subsampling, TiffCompression};

// ── Records ───────────────────────────────────────────────────────────────────

/// What a JPEG says about its own encoding.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct JpegInfo {
    /// The libjpeg quality that produced the quantisation tables, recovered
    /// by inverting `jpeg_quality_scaling`: it is `Some(q)` only when every one
    /// of the 64 entries of the table the first component names — and of the
    /// one table every other component names — is exactly the Annex K luma
    /// and chroma table scaled for `q`. Any other table
    /// (Photoshop's, mozjpeg's tuned ones, a hand-edited one) is `None`, because
    /// `Encode::Jpeg` cannot write custom tables and a nearest guess would be a
    /// decision.
    pub quality: Option<u8>,
    /// Quantisation table 0, 64 entries in **natural (row-major) order** — the
    /// file's zigzag order has been undone, so index `r * 8 + c` is row `r`,
    /// column `c`, and index 0 is the DC term. Empty in a lossless JPEG (SOF3),
    /// which has no quantisation tables.
    pub luma_quant_table: Vec<u16>,
    /// Quantisation table 1 in the same order, when the file has one. Absent in
    /// a greyscale JPEG.
    pub chroma_quant_table: Option<Vec<u16>>,
    /// Chroma sampling as libjpeg-turbo reads it. `None` when the file uses a
    /// sampling `Encode::Jpeg` cannot write (4:1:1, 4:4:0 or 4:4:1); the file
    /// still decodes and converts, it just has no same-format encode.
    pub subsampling: Option<Subsampling>,
    /// A progressive (SOF2) scan structure. `Encode::Jpeg` has no progressive
    /// knob and the choice does not affect the pixels, so a suggestion for a
    /// progressive source is a baseline encode.
    pub progressive: bool,
    /// True when any DHT table differs from the Annex K.3 standard tables — the
    /// mark of an encoder that optimised its Huffman tables. Does not affect the
    /// pixels. Only the tables before the first scan are inspected.
    pub optimized_huffman: bool,
    /// The DRI restart interval in MCUs, 0 when the file has none.
    pub restart_interval: u16,
    /// Component count from the frame header: 1 for greyscale, 3 for YCbCr.
    pub components: u8,
}

/// Which codec a HEIF-family file carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum HeifCodec {
    /// HEVC, in a `hvcC` property — a HEIC.
    Hevc,
    /// AV1, in an `av1C` property — an AVIF.
    Av1,
}

/// What a HEIC or AVIF says about its own encoding. Neither codec records the
/// quality it was encoded at, so a same-format suggestion is never possible;
/// these are the parameters the caller does not have to guess.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HeifInfo {
    /// Which video codec coded the picture.
    pub codec: HeifCodec,
    /// Chroma sampling from `hvcC` `chromaFormat` or the `av1C` subsampling
    /// flags. `None` for a monochrome bitstream, which neither HEIF encoder
    /// writes.
    pub chroma: Option<Chroma>,
    /// Bits per luma sample as the codec configuration states it: 8, 10 or 12.
    pub bit_depth: u8,
    /// The RGB ↔ Y/Cb/Cr matrix the primary item's `nclx` box states. `None`
    /// when it states none (no `nclx` box — readers then assume BT.601, but
    /// the file did not say so) or one no HEIF sink writes.
    pub matrix: Option<crate::request::YCbCrMatrix>,
    /// The layout, when the primary item is a `grid` of coded tiles rather
    /// than one coded image (every iPhone HEIC; an AVIF written with
    /// `AvifTiling::Grid`). The codec, chroma and bit depth above are then
    /// its first tile's.
    pub grid: Option<HeifGrid>,
    /// Where the subsampled chroma sits, as the reader places it: what the
    /// stream states, or the centre it assumes where it states nothing.
    /// `None` for 4:4:4 and monochrome.
    pub chroma_siting: Option<ChromaSiting>,
}

/// A HEIF grid's layout: `columns × rows` tiles of `tile_width ×
/// tile_height`, showing the picture's own size (the last column and row
/// may reach past it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HeifGrid {
    /// Tiles across, at least 1.
    pub columns: u32,
    /// Tiles down, at least 1.
    pub rows: u32,
    /// One tile's width in pixels.
    pub tile_width: u32,
    /// One tile's height in pixels.
    pub tile_height: u32,
}

/// Where a chroma sample sits among the luma samples it covers: H.273's
/// chroma sample location types, for 4:2:0. In luma samples from the first
/// luma sample of its 2 × 2 block, x then y: `Left` (0, ½) is type 0,
/// `Centre` (½, ½) 1, `TopLeft` (0, 0) 2, `Top` (½, 0) 3, `BottomLeft`
/// (0, 1) 4, `Bottom` (½, 1) 5. For 4:2:2 only the horizontal offset means
/// anything. AV1's `CSP_VERTICAL` is `Left`, its `CSP_COLOCATED` `TopLeft`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ChromaLocation {
    /// H.273 type 0: level with the left column, midway between the rows.
    Left,
    /// H.273 type 1: at the centre of the 2 × 2 block.
    Centre,
    /// H.273 type 2: on the top-left luma sample.
    TopLeft,
    /// H.273 type 3: level with the top row, midway between the columns.
    Top,
    /// H.273 type 4: on the bottom-left luma sample.
    BottomLeft,
    /// H.273 type 5: level with the bottom row, midway between the columns.
    Bottom,
}

impl ChromaLocation {
    /// The offsets in luma samples, x then y.
    pub(crate) fn offsets(self) -> (f32, f32) {
        match self {
            ChromaLocation::Left => (0.0, 0.5),
            ChromaLocation::Centre => (0.5, 0.5),
            ChromaLocation::TopLeft => (0.0, 0.0),
            ChromaLocation::Top => (0.5, 0.0),
            ChromaLocation::BottomLeft => (0.0, 1.0),
            ChromaLocation::Bottom => (0.5, 1.0),
        }
    }

    /// H.273's type: 0–5; `None` for any other.
    pub(crate) fn from_type(t: u32) -> Option<ChromaLocation> {
        Some(match t {
            0 => ChromaLocation::Left,
            1 => ChromaLocation::Centre,
            2 => ChromaLocation::TopLeft,
            3 => ChromaLocation::Top,
            4 => ChromaLocation::BottomLeft,
            5 => ChromaLocation::Bottom,
            _ => return None,
        })
    }
}

/// How a subsampled picture's chroma siting was determined, the way
/// [`crate::color::ColourSource`] tells a stated colour from an assumed one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ChromaSiting {
    /// The stream states it: an HEVC VUI `chroma_sample_loc_type` (4:2:0),
    /// or AV1's `chroma_sample_position` (vertical or colocated).
    Stated(ChromaLocation),
    /// The stream states none (an HEVC stream without a VUI chroma
    /// location, 4:2:2, AV1's "unknown"), and the reader takes the centre
    /// of each block: what Apple's encoder writes and Core Image reads, and
    /// what libheif's own encoder writes (decided 2026-10-03,
    /// measured against macOS 27.0, where H.265's default, `Left`, is 13–28
    /// codes from Core Image on every iPhone file). Always `Centre`.
    Assumed(ChromaLocation),
}

impl ChromaSiting {
    /// The location the reader samples at.
    pub fn location(self) -> ChromaLocation {
        match self {
            ChromaSiting::Stated(l) | ChromaSiting::Assumed(l) => l,
        }
    }
}

/// What a PNG says about its own encoding. PNG is lossless, so every one of
/// these is reproduced by any `Encode::Png`; they are reported for the record.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PngInfo {
    /// Bits per sample in the file: 1, 2, 4, 8 or 16.
    pub bit_depth: u8,
    /// The `png` crate's name for the colour type: `Grayscale`, `Rgb`,
    /// `Indexed`, `GrayscaleAlpha` or `Rgba`.
    pub color_type: String,
    /// Adam7 interlacing. Does not affect the pixels; PIXL's sink writes
    /// non-interlaced.
    pub interlaced: bool,
    /// A `PLTE` chunk is present. A palette PNG decodes to truecolour and
    /// PIXL's PNG sink writes truecolour — the same pixels, a different (and
    /// usually larger) file.
    pub has_palette: bool,
}

/// What a WebP says about its own encoding.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WebpInfo {
    /// A `VP8L` bitstream (lossless) rather than `VP8 ` (lossy). False for an
    /// animation, whose frames are not inspected.
    pub lossless: bool,
    /// The bitstream or container declares an alpha channel.
    pub has_alpha: bool,
    /// An animation. PIXL refuses to convert one, and so refuses to suggest an
    /// encode for one.
    pub animated: bool,
}

/// What a JPEG XL says about its own encoding.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct JxlInfo {
    /// The file carries JPEG reconstruction data (`Encode::JpegFromJxl` can
    /// recover the original JPEG byte-for-byte).
    pub has_jpeg_reconstruction: bool,
    /// The codestream's `uses_original_profile` flag: the decoder must return
    /// samples in the original colour encoding rather than a decoder-chosen one.
    pub uses_original_profile: bool,
    /// Whether the file was encoded losslessly. libjxl's basic info has no
    /// lossless flag; what a lossless (Modular, distance 0) encode does that a
    /// lossy VarDCT encode does not is set `uses_original_profile`, because
    /// lossless is meaningless in a colour space the encoder chose. So
    /// `Some(true)` when that flag is set, and `None` — unknown, not "lossy" —
    /// otherwise: a lossy encoder *may* set the flag too (PIXL's own does not),
    /// and the file states nothing about its distance either way.
    pub lossless: Option<bool>,
}

/// What a DNG says about itself, read by PIXL's DNG reader without decoding
/// a sample. Reported, never acted on: what a develop does with OpcodeList1
/// and 2 is `RawMode`'s `dng_opcodes`, and OpcodeList3 is the caller's to
/// pass as a lens correction.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DngInfo {
    /// DNGVersion, as `"1.4.0.0"`.
    pub version: String,
    /// The raw image's compression: `"uncompressed"`, `"lossless JPEG"`,
    /// `"deflate"`, `"lossy JPEG"` or `"JPEG XL"`.
    pub compression: String,
    /// PhotometricInterpretation LinearRaw: every photosite carries every
    /// colour (a monochrome sensor, or a frame already demosaiced).
    pub linear: bool,
    /// The samples are floating point (SampleFormat 3).
    pub floating_point: bool,
    /// BaselineExposure, in stops: how far the camera would have a renderer
    /// move the exposure. `None` when absent or not a number.
    pub baseline_exposure: Option<f32>,
    /// Whether the camera profile carries ForwardMatrix tags.
    pub has_forward_matrix: bool,
    /// The opcode IDs of OpcodeList1, 2 and 3, in order (1 WarpRectilinear,
    /// 3 FixVignetteRadial, 9 GainMap, …; the spec's chapter 7).
    pub opcodes1: Vec<u32>,
    /// The opcode IDs of OpcodeList2, in order.
    pub opcodes2: Vec<u32>,
    /// The opcode IDs of OpcodeList3, in order.
    pub opcodes3: Vec<u32>,
    /// OpcodeList3's opcodes with their parameters (Pass 60): the lens
    /// corrections the file states for after the demosaic.
    pub opcode_list3: Vec<DngOpcode>,
    /// Where the developed frame and OpcodeList3's image lie in the stored
    /// image (Pass 61); `None` when the tags that say so do not read (a
    /// develop refuses such a file too).
    pub geometry: Option<DngGeometry>,
}

/// How a RAW's embedded preview is stored ([`RawPreview::format`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RawPreviewFormat {
    /// A baseline JPEG: a camera format's JPEG preview, or a DNG preview
    /// directory compressed as JPEG (Compression 7 or 34892).
    Jpeg,
    /// Samples as they lie (a camera's PPM, a Kodak thumbnail, a DNG
    /// preview stored uncompressed or deflated).
    Bitmap,
    /// A JPEG XL preview (a camera's, or a DNG's Compression 52546).
    JpegXl,
    /// A layout PIXL has no decoder for (a 16-bit PPM, a layered, Rollei or
    /// Foveon bitmap, a format LibRaw does not name).
    Other,
}

/// One preview a RAW carries, as `probe` reads it from the container
/// without decoding a pixel (OBS-1). [`SourceInfo::raw_previews`] lists
/// them in the order `RawMode::EmbeddedPreview` tries them: it decodes the
/// first that is `decodable`, moving to the next only when that one's bytes
/// fail to decode.
///
/// [`SourceInfo::raw_previews`]: crate::SourceInfo::raw_previews
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RawPreview {
    /// How the preview is stored.
    pub format: RawPreviewFormat,
    /// The frame `RawMode::EmbeddedPreview` makes of it, upright: the stored
    /// size turned by `orientation` (the sides swapped for 5–8). A camera
    /// format's JPEG is sized by its own header, read in place at the
    /// offset the container lists (not decoded, not copied out; LibRaw's
    /// listing when the header cannot be read), a camera's bitmap by the
    /// bitmap LibRaw unpacks, a DNG's preview by its directory.
    pub width: u32,
    /// The height of that upright frame, in pixels.
    pub height: u32,
    /// The EXIF orientation (1–8) `EmbeddedPreview` turns it by: the
    /// preview's own directory's when it states one, else the frame's.
    pub orientation: u16,
    /// Its stored length in the file, bytes.
    pub bytes: u64,
    /// `EmbeddedPreview` accepts it as it accepts a preview before decoding
    /// it: a camera format's JPEG whose header parses, a camera's bitmap
    /// LibRaw unpacks as 8-bit grey or RGB with all its bytes, a DNG
    /// preview whose colour space is described. A preview that is not
    /// decodable is passed over; one that is can still fail in its
    /// entropy-coded data, and `EmbeddedPreview` then tries the next.
    pub decodable: bool,
    /// `ConvertRequest::decode_reduce` can decode it reduced: a camera
    /// format's decodable JPEG preview that is not lossless. A DNG's
    /// previews are read by PIXL's DNG reader, which has no reduced decode.
    pub reducible: bool,
}

impl RawPreview {
    /// A stored `width × height` preview turned by EXIF `orientation`.
    pub(crate) fn upright(
        format: RawPreviewFormat,
        (width, height): (u32, u32),
        orientation: u16,
        bytes: u64,
        decodable: bool,
        reducible: bool,
    ) -> RawPreview {
        let (width, height) = if (5..=8).contains(&orientation) {
            (height, width)
        } else {
            (width, height)
        };
        RawPreview {
            format,
            width,
            height,
            orientation,
            bytes,
            decodable,
            reducible,
        }
    }
}

/// Where a DNG's developed frame and OpcodeList3's image lie in the stored
/// raw image, read without decoding: what [`crate::dng_lens_correction`]
/// carries the opcodes' geometry from. In stored photosites.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DngGeometry {
    /// The stored raw image's width in photosites.
    pub stored_width: u32,
    /// The stored raw image's height in photosites.
    pub stored_height: u32,
    /// The ActiveArea (the whole image when the file states none):
    /// OpcodeList3's image, the spec's demosaiced stage-3 image.
    pub active_area: MaskBounds,
    /// The default crop as the develop keeps it (rounded, held inside the
    /// active area): `DngCrop::Best`'s frame. `None` when the file states
    /// none or it is the active area.
    pub default_crop: Option<MaskBounds>,
    /// `RawResolution::Cell`'s cell, `None` when the colour filter array
    /// has none.
    pub cell: Option<DngCell>,
    /// Each colour plane's colour (0 red, 1 green, 2 blue: CFAPlaneColor's
    /// codes), in the order the file stores the planes and a per-plane
    /// opcode lists its coefficient sets. A LinearRaw image's samples are
    /// its planes, in order; a monochrome sensor has one.
    pub plane_colours: Vec<u8>,
    /// IFD0's Orientation (1–8), which the develop turns the frame by.
    pub orientation: u16,
}

/// The half-size develop's cell: `size × size` photosites, the first at
/// stored `(x, y)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DngCell {
    /// The cell's side in photosites.
    pub size: u32,
    /// The first cell's left edge, in stored photosites.
    pub x: u32,
    /// The first cell's top edge, in stored photosites.
    pub y: u32,
}

/// One opcode of a DNG's opcode list, as the file states it (DNG 1.7.1
/// chapter 7).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DngOpcode {
    /// The opcode's number in the specification.
    pub id: u32,
    /// The specification's name, `"WarpRectilinear"`, or `"opcode 99"`.
    pub name: String,
    /// The DNG version the opcode was defined in, as the file states it
    /// (`"1.3.0.0"`).
    pub version: String,
    /// Flag bit 0: a reader may leave it out.
    pub optional: bool,
    /// Flag bit 1: a preview may skip it.
    pub preview_may_skip: bool,
    /// Its parameters; `None` for an opcode PIXL does not know, or whose
    /// parameters do not read (`problem` says how).
    pub params: Option<DngOpcodeParams>,
    /// Why its parameters did not read; `None` when they did or PIXL does not
    /// know the opcode.
    pub problem: Option<String>,
}

/// An opcode's parameters, in the specification's terms and units. Areas,
/// points and rectangles are in the image the list acts on (the stored
/// image for OpcodeList1, the active area for OpcodeList2, the developed
/// frame for OpcodeList3); an optical centre is a fraction of that image
/// from its top-left pixel (0.5, 0.5 its centre).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum DngOpcodeParams {
    /// 1: per plane (one set for every plane, or one each) the radial
    /// `k_r0..k_r3` and tangential `k_t0, k_t1` coefficients.
    WarpRectilinear {
        /// One `[k_r0, k_r1, k_r2, k_r3, k_t0, k_t1]` per plane, or one for
        /// all.
        planes: Vec<[f64; 6]>,
        /// The optical centre `[x, y]`, as fractions of the image.
        centre: [f64; 2],
    },
    /// 2: per plane the radial `k_r0..k_r3`, on the angle.
    WarpFisheye {
        /// One `[k_r0, k_r1, k_r2, k_r3]` per plane, or one for all.
        planes: Vec<[f64; 4]>,
        /// The optical centre `[x, y]`, as fractions of the image.
        centre: [f64; 2],
    },
    /// 3: the gain `1 + k0 r² + k1 r⁴ + … + k4 r¹⁰`.
    FixVignetteRadial {
        /// `k0` to `k4` of the gain polynomial.
        k: [f64; 5],
        /// The optical centre `[x, y]`, as fractions of the image.
        centre: [f64; 2],
    },
    /// 4: photosites holding `constant` are bad; `bayer_phase` is the
    /// colour of the image's top-left photosite (0 red, 1 green on a red
    /// row, 2 green on a blue row, 3 blue).
    FixBadPixelsConstant {
        /// The stored value that marks a bad photosite.
        constant: u32,
        /// The top-left photosite's colour, 0..=3.
        bayer_phase: u32,
    },
    /// 5: bad points `[row, column]` and rectangles `[top, left, bottom,
    /// right]` (bottom and right exclusive).
    FixBadPixelsList {
        /// The top-left photosite's colour, 0..=3, as for
        /// `FixBadPixelsConstant`.
        bayer_phase: u32,
        /// Bad photosites, each `[row, column]`.
        points: Vec<[u32; 2]>,
        /// Bad rectangles, each `[top, left, bottom, right]`, bottom and
        /// right exclusive.
        rects: Vec<[u32; 4]>,
    },
    /// 6: `[top, left, bottom, right]`.
    TrimBounds {
        /// The part of the image kept, `[top, left, bottom, right]` in
        /// photosites.
        rect: [u32; 4],
    },
    /// 7: a table of 16-bit values indexed by the 16-bit value.
    MapTable {
        /// The samples it acts on.
        area: DngOpcodeArea,
        /// Output values, indexed by the stored 16-bit value.
        table: Vec<u16>,
    },
    /// 8: a polynomial of the value in `0..=1`, the constant term first.
    MapPolynomial {
        /// The samples it acts on.
        area: DngOpcodeArea,
        /// The polynomial's coefficients, constant term first.
        coefficients: Vec<f64>,
    },
    /// 9: a grid of gains.
    GainMap(DngGainMap),
    /// 10–13: one value per affected row (`per_row`) or column, added
    /// (`scale: false`) or multiplied.
    PerRowOrColumn {
        /// The samples it acts on.
        area: DngOpcodeArea,
        /// One value per affected row rather than per column.
        per_row: bool,
        /// Multiply by the value rather than add it.
        scale: bool,
        /// The value for each affected row or column, in order.
        values: Vec<f32>,
    },
    /// 14: per plane the radial `k_r0..k_r14`, tangential `k_t0, k_t1` and
    /// the valid radii; `reciprocal_radial` divides by the radial term.
    WarpRectilinear2 {
        /// The coefficients per plane, or one set for all.
        planes: Vec<DngWarpRectilinear2Plane>,
        /// The optical centre `[x, y]`, as fractions of the image.
        centre: [f64; 2],
        /// Divide by the radial term instead of multiplying by it.
        reciprocal_radial: bool,
    },
}

/// The rectangle, planes and pitch opcodes 7–13 act on: rows `top..bottom`
/// and columns `left..right` of the list's image (bottom and right
/// exclusive), every `row_pitch`-th row and `col_pitch`-th column from the
/// corner, planes `plane..plane + planes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DngOpcodeArea {
    /// First row affected.
    pub top: u32,
    /// First column affected.
    pub left: u32,
    /// The row after the last one affected.
    pub bottom: u32,
    /// The column after the last one affected.
    pub right: u32,
    /// First plane affected, from 0.
    pub plane: u32,
    /// How many planes are affected.
    pub planes: u32,
    /// Every `row_pitch`-th row from `top`.
    pub row_pitch: u32,
    /// Every `col_pitch`-th column from `left`.
    pub col_pitch: u32,
}

/// A GainMap's grid: `points_v × points_h` points per map plane, the first
/// at `origin` and `spacing` apart, both in fractions of the image's height
/// and width; `gains[(v × points_h + h) × map_planes + plane]`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DngGainMap {
    /// The samples the gains apply to.
    pub area: DngOpcodeArea,
    /// Grid points down.
    pub points_v: u32,
    /// Grid points across.
    pub points_h: u32,
    /// Distance between points down, as a fraction of the image's height.
    pub spacing_v: f64,
    /// Distance between points across, as a fraction of the image's width.
    pub spacing_h: f64,
    /// The first point's position down, as a fraction of the image's height.
    pub origin_v: f64,
    /// The first point's position across, as a fraction of the image's width.
    pub origin_h: f64,
    /// Gain planes stored at each point.
    pub map_planes: u32,
    /// Linear multipliers, indexed `(v × points_h + h) × map_planes + plane`.
    pub gains: Vec<f32>,
}

/// One plane's WarpRectilinear2 coefficients.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DngWarpRectilinear2Plane {
    /// Radial coefficients `k_r0..k_r14`.
    pub radial: [f64; 15],
    /// Tangential coefficients `k_t0, k_t1`.
    pub tangential: [f64; 2],
    /// The smallest normalised radius the model holds for.
    pub min_valid_radius: f64,
    /// The largest normalised radius the model holds for.
    pub max_valid_radius: f64,
}

/// What a TIFF says about its own encoding.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TiffInfo {
    /// The compression scheme, mapped onto what `Encode::Tiff` can write.
    /// `None` for a scheme it cannot (PackBits, JPEG, CCITT, …); see
    /// `compression_tag` for which.
    pub compression: Option<TiffCompression>,
    /// Tag 259 as written: 1 none, 5 LZW, 8/32946 Deflate, 32773 PackBits,
    /// 7 JPEG, and so on.
    pub compression_tag: u16,
    /// Tag 317: 1 for none, 2 for horizontal differencing, 3 for floating-point
    /// differencing. 1 when the tag is absent. Not a knob on `Encode::Tiff`,
    /// which writes without a predictor; it does not affect the pixels.
    pub predictor: u16,
    /// Tag 284 == 2: each sample plane stored separately. PIXL's sink writes
    /// interleaved; the pixels are the same.
    pub planar: bool,
}

/// A white point, stated three ways that say the same thing: CIE 1931 `xy`,
/// and the correlated colour temperature and tint the `WhiteBalance` grade
/// operation takes — the daylight locus from 4000 K, the Planckian locus
/// below it, and the offset from the locus in CIE 1960 `Δuv`, positive toward
/// green. So a host can show a RAW's as-shot white on the same temperature and
/// tint sliders its grade uses.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WhitePoint {
    /// CIE 1931 `x`.
    pub x: f32,
    /// CIE 1931 `y`.
    pub y: f32,
    /// Correlated colour temperature in kelvin.
    pub temperature_kelvin: f32,
    /// Offset from the locus in CIE 1960 `Δuv`, positive toward green.
    pub tint: f32,
}

/// The names a RAW states for its camera, and which versions of PIXL's
/// camera database hold it (`CameraColour::Pixl { version }`), so a host can
/// choose a RAW's camera colour without trying a develop.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CameraColourInfo {
    /// Which names these are.
    pub form: CameraNameForm,
    /// The camera's maker, in the `form` above.
    pub make: String,
    /// The camera's model name, in the `form` above.
    pub model: String,
    /// The versions of PIXL's camera database that hold this camera, oldest
    /// first; empty when none does (the file's own colour, `Container`, is
    /// then the only built-in one).
    pub pixl_versions: Vec<u32>,
    /// The camera as the newest of those versions names it; `None` when
    /// none holds it.
    pub pixl_camera: Option<String>,
    /// The white the camera balanced for, found through the newest of those
    /// versions' calibrations (`SourceInfo::as_shot_white` is found through
    /// the file's own): what `RawWhiteBalance::AsShot` develops with under
    /// `CameraColour::Pixl` of that version, and so where a host's
    /// temperature and tint start for it. `None` when no version holds the
    /// camera, or as `as_shot_white` is.
    pub as_shot_white: Option<WhitePoint>,
}

/// Which names a RAW's camera is known by. PIXL's camera database matches
/// them exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum CameraNameForm {
    /// A camera format's: LibRaw's own identification of the body, its
    /// normalised make and model (one name per body, whatever its market
    /// called it: a Digital Rebel XTi, a 400D and a Kiss Digital X are all
    /// `Canon` `EOS 400D`).
    LibRaw,
    /// A DNG's own Make and Model (IFD0), as the camera or the converter
    /// that wrote it states them.
    Exif,
}

/// What a file records about the lens and the shot: the fields a host needs
/// to look a lens correction up in its own database, and nothing computed —
/// a field the file does not state is `None` (a RAW's 35 mm-equivalent focal
/// length is EXIF 0xA405's when the camera wrote one, and never worked out
/// from a crop factor PIXL does not know).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ShotLens {
    /// EXIF `LensMake` (0xA433).
    pub make: Option<String>,
    /// EXIF `LensModel` (0xA434).
    pub model: Option<String>,
    /// EXIF `FocalLength` (0x920A), in millimetres.
    pub focal_mm: Option<f32>,
    /// EXIF `FocalLengthIn35mmFilm` (0xA405), in millimetres.
    pub focal_35mm: Option<f32>,
    /// EXIF `FNumber` (0x829D).
    pub f_number: Option<f32>,
    /// EXIF `SubjectDistance` (0x9206), in metres.
    pub focus_distance_m: Option<f32>,
}

impl ShotLens {
    /// `None` when the file states none of it.
    pub(crate) fn if_any(self) -> Option<ShotLens> {
        let any = self.make.is_some()
            || self.model.is_some()
            || self.focal_mm.is_some()
            || self.focal_35mm.is_some()
            || self.f_number.is_some()
            || self.focus_distance_m.is_some();
        any.then_some(self)
    }
}

// ── JPEG: Annex K tables and the quality inversion ────────────────────────────

/// ITU-T T.81 Annex K.1, the standard luminance quantisation table, in natural
/// (row-major) order. libjpeg's `std_luminance_quant_tbl`.
pub(crate) const STD_LUMA_QUANT: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, //
    12, 12, 14, 19, 26, 58, 60, 55, //
    14, 13, 16, 24, 40, 57, 69, 56, //
    14, 17, 22, 29, 51, 87, 80, 62, //
    18, 22, 37, 56, 68, 109, 103, 77, //
    24, 35, 55, 64, 81, 104, 113, 92, //
    49, 64, 78, 87, 103, 121, 120, 101, //
    72, 92, 95, 98, 112, 100, 103, 99,
];

/// Annex K.2, the standard chrominance table, natural order.
pub(crate) const STD_CHROMA_QUANT: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, //
    18, 21, 26, 66, 99, 99, 99, 99, //
    24, 26, 56, 99, 99, 99, 99, 99, //
    47, 66, 99, 99, 99, 99, 99, 99, //
    99, 99, 99, 99, 99, 99, 99, 99, //
    99, 99, 99, 99, 99, 99, 99, 99, //
    99, 99, 99, 99, 99, 99, 99, 99, //
    99, 99, 99, 99, 99, 99, 99, 99,
];

/// `jpeg_natural_order`: for each position in a zigzag-ordered table, the index
/// of that coefficient in natural (row-major) order.
pub(crate) const ZIGZAG_TO_NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, //
    17, 24, 32, 25, 18, 11, 4, 5, //
    12, 19, 26, 33, 40, 48, 41, 34, //
    27, 20, 13, 6, 7, 14, 21, 28, //
    35, 42, 49, 56, 57, 50, 43, 36, //
    29, 22, 15, 23, 30, 37, 44, 51, //
    58, 59, 52, 45, 38, 31, 39, 46, //
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Reorder a table read from a DQT segment (zigzag) into natural order.
pub(crate) fn unzigzag(zigzag: &[u16; 64]) -> [u16; 64] {
    let mut natural = [0u16; 64];
    for (z, &n) in ZIGZAG_TO_NATURAL.iter().enumerate() {
        natural[n] = zigzag[z];
    }
    natural
}

/// `jpeg_quality_scaling`: quality 1–100 to the percentage the basic table is
/// scaled by.
fn quality_scaling(quality: u8) -> u32 {
    let q = quality.clamp(1, 100) as u32;
    if q < 50 { 5000 / q } else { 200 - 2 * q }
}

/// `jpeg_add_quant_table` with `force_baseline` set, which is how libjpeg-turbo
/// builds the tables for a `jpeg_set_quality` call: integer arithmetic, and
/// every entry clamped to 1..=255.
pub(crate) fn scaled_table(basic: &[u16; 64], quality: u8) -> [u16; 64] {
    let scale = quality_scaling(quality);
    let mut out = [0u16; 64];
    for (o, &b) in out.iter_mut().zip(basic.iter()) {
        let scaled = (b as u32 * scale + 50) / 100;
        *o = scaled.clamp(1, 255) as u16;
    }
    out
}

/// The quality that produced these tables, or `None` when no quality does.
///
/// Exact or nothing: `Some(q)` requires all 64 luma entries to equal the K.1
/// table scaled for `q`, and, when a chroma table is given, all 64 of its
/// entries to equal the K.2 table scaled for the same `q`. Tables are in
/// natural order, as [`JpegInfo`] holds them.
pub(crate) fn invert_quality(luma: &[u16; 64], chroma: Option<&[u16; 64]>) -> Option<u8> {
    (1..=100u8).find(|&q| {
        scaled_table(&STD_LUMA_QUANT, q) == *luma
            && chroma.is_none_or(|c| scaled_table(&STD_CHROMA_QUANT, q) == *c)
    })
}

// ── JPEG: Annex K.3 standard Huffman tables ───────────────────────────────────

/// One Huffman table as it appears in a DHT segment: the 16 code-length counts
/// followed by the symbol values.
pub(crate) struct StdHuffman {
    pub class: u8,
    pub id: u8,
    pub bits: [u8; 16],
    pub values: &'static [u8],
}

const DC_VALUES: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const AC_LUMA_VALUES: &[u8] = &[
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

const AC_CHROMA_VALUES: &[u8] = &[
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// The four Annex K.3 tables libjpeg writes when Huffman optimisation is off:
/// DC and AC for table id 0 (luminance) and id 1 (chrominance).
pub(crate) const STD_HUFFMAN: [StdHuffman; 4] = [
    StdHuffman {
        class: 0,
        id: 0,
        bits: [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        values: DC_VALUES,
    },
    StdHuffman {
        class: 1,
        id: 0,
        bits: [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d],
        values: AC_LUMA_VALUES,
    },
    StdHuffman {
        class: 0,
        id: 1,
        bits: [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        values: DC_VALUES,
    },
    StdHuffman {
        class: 1,
        id: 1,
        bits: [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
        values: AC_CHROMA_VALUES,
    },
];

/// Whether a DHT table (class, id, 16 counts, values) is byte-identical to the
/// standard table of that class and id. A table id the standard does not define
/// is, by definition, not standard.
pub(crate) fn is_standard_huffman(class: u8, id: u8, bits: &[u8], values: &[u8]) -> bool {
    STD_HUFFMAN
        .iter()
        .any(|t| t.class == class && t.id == id && t.bits == bits && t.values == values)
}

// ── HEIF: codec configuration records ─────────────────────────────────────────

/// Chroma and luma depth from an `hvcC` (HEVCDecoderConfigurationRecord,
/// ISO/IEC 14496-15 §8.3.3.1): `chromaFormat` is the low two bits of byte 16
/// and `bitDepthLumaMinus8` the low three of byte 17.
pub(crate) fn parse_hvcc(payload: &[u8]) -> Result<(Option<Chroma>, u8), PixlError> {
    let Some((&fmt, &depth)) = payload.get(16).zip(payload.get(17)) else {
        return Err(PixlError::decode(
            crate::request::InputFormat::Heif,
            format!(
                "the hvcC record is {} bytes, too short to hold chromaFormat and bitDepthLumaMinus8",
                payload.len()
            ),
        ));
    };
    // chroma_format_idc 0 is monochrome, which neither HEIF encoder writes.
    let chroma = match fmt & 0b11 {
        1 => Some(Chroma::Yuv420),
        2 => Some(Chroma::Yuv422),
        3 => Some(Chroma::Yuv444),
        _ => None,
    };
    Ok((chroma, (depth & 0b111) + 8))
}

/// Chroma and depth from an `av1C` (AV1CodecConfigurationRecord, AV1-ISOBMFF
/// §2.3). Byte 2 holds, from the top bit down: seq_tier_0, high_bitdepth,
/// twelve_bit, monochrome, chroma_subsampling_x, chroma_subsampling_y, and the
/// two-bit chroma_sample_position.
pub(crate) fn parse_av1c(payload: &[u8]) -> Result<(Option<Chroma>, u8), PixlError> {
    let Some(&flags) = payload.get(2) else {
        return Err(PixlError::decode(
            crate::request::InputFormat::Heif,
            format!(
                "the av1C record is {} bytes, too short to hold the sequence flags",
                payload.len()
            ),
        ));
    };
    let high_bitdepth = flags & 0x40 != 0;
    let twelve_bit = flags & 0x20 != 0;
    let monochrome = flags & 0x10 != 0;
    let sub_x = flags & 0x08 != 0;
    let sub_y = flags & 0x04 != 0;
    // mono_chrome is a layout neither HEIF encoder writes.
    let chroma = match (monochrome, sub_x, sub_y) {
        (true, _, _) => None,
        (false, true, true) => Some(Chroma::Yuv420),
        (false, true, false) => Some(Chroma::Yuv422),
        (false, false, false) => Some(Chroma::Yuv444),
        (false, false, true) => {
            return Err(PixlError::decode(
                crate::request::InputFormat::Heif,
                "the av1C record says chroma_subsampling_x 0 with chroma_subsampling_y 1, which AV1 does not define",
            ));
        }
    };
    let depth = match (high_bitdepth, twelve_bit) {
        (false, _) => 8,
        (true, false) => 10,
        (true, true) => 12,
    };
    Ok((chroma, depth))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_jpeg_quality_inversion_is_exact_for_every_quality() {
        for q in 1..=100u8 {
            let luma = scaled_table(&STD_LUMA_QUANT, q);
            let chroma = scaled_table(&STD_CHROMA_QUANT, q);
            assert_eq!(
                invert_quality(&luma, Some(&chroma)),
                Some(q),
                "quality {q} did not invert to itself with a chroma table"
            );
            assert_eq!(
                invert_quality(&luma, None),
                Some(q),
                "quality {q} did not invert to itself from the luma table alone"
            );
        }

        // One entry off by one is not a scaling of the standard table at all.
        let mut nudged = scaled_table(&STD_LUMA_QUANT, 73);
        nudged[5] += 1;
        assert_eq!(invert_quality(&nudged, None), None);

        // And a chroma table from a different quality disqualifies the match.
        let luma = scaled_table(&STD_LUMA_QUANT, 73);
        let other = scaled_table(&STD_CHROMA_QUANT, 74);
        assert_eq!(invert_quality(&luma, Some(&other)), None);
    }

    #[test]
    fn unzigzagging_a_table_puts_the_dc_term_first_and_row_order_after() {
        // A zigzag table whose entry i is i: natural[n] must equal the zigzag
        // position that maps to n.
        let mut zigzag = [0u16; 64];
        for (i, z) in zigzag.iter_mut().enumerate() {
            *z = i as u16;
        }
        let natural = unzigzag(&zigzag);
        assert_eq!(natural[0], 0);
        assert_eq!(natural[1], 1, "row 0 column 1 is the second zigzag entry");
        assert_eq!(natural[8], 2, "row 1 column 0 is the third zigzag entry");
        assert_eq!(natural[63], 63);
        // Every index appears exactly once.
        let mut seen = natural;
        seen.sort_unstable();
        assert_eq!(seen, zigzag);
    }

    #[test]
    fn the_standard_huffman_tables_have_the_symbol_counts_their_lengths_claim() {
        for t in STD_HUFFMAN.iter() {
            let total: usize = t.bits.iter().map(|&b| b as usize).sum();
            assert_eq!(total, t.values.len(), "class {} id {}", t.class, t.id);
            assert!(is_standard_huffman(t.class, t.id, &t.bits, t.values));
        }
        assert!(!is_standard_huffman(0, 2, &STD_HUFFMAN[0].bits, DC_VALUES));
        assert!(!is_standard_huffman(0, 0, &STD_HUFFMAN[2].bits, DC_VALUES));
    }

    #[test]
    fn the_hvcc_and_av1c_boxes_decode_their_chroma_and_depth() {
        // hvcC: 23 bytes of configuration; byte 16 chromaFormat, 17 luma depth.
        let mut hvcc = [0xFFu8; 23];
        hvcc[16] = 0xFC | 1; // reserved bits set, chroma_format_idc 1
        hvcc[17] = 0xF8 | 2; // bitDepthLumaMinus8 = 2
        assert_eq!(parse_hvcc(&hvcc).unwrap(), (Some(Chroma::Yuv420), 10));
        hvcc[16] = 0xFC | 2;
        hvcc[17] = 0xF8;
        assert_eq!(parse_hvcc(&hvcc).unwrap(), (Some(Chroma::Yuv422), 8));
        hvcc[16] = 0xFC | 3;
        hvcc[17] = 0xF8 | 4;
        assert_eq!(parse_hvcc(&hvcc).unwrap(), (Some(Chroma::Yuv444), 12));
        hvcc[16] = 0xFC;
        assert_eq!(
            parse_hvcc(&hvcc).unwrap(),
            (None, 12),
            "monochrome is reported as no chroma, not as an error"
        );
        assert!(matches!(
            parse_hvcc(&hvcc[..10]),
            Err(PixlError::Decode { .. })
        ));

        // av1C: marker|version, profile|level, then the flag byte.
        let av1c = |flags: u8| [0x81u8, 0x00, flags, 0x00];
        // high_bitdepth, 4:2:0.
        assert_eq!(
            parse_av1c(&av1c(0x40 | 0x08 | 0x04)).unwrap(),
            (Some(Chroma::Yuv420), 10)
        );
        // twelve_bit with high_bitdepth, 4:2:2.
        assert_eq!(
            parse_av1c(&av1c(0x40 | 0x20 | 0x08)).unwrap(),
            (Some(Chroma::Yuv422), 12)
        );
        // 8-bit 4:4:4.
        assert_eq!(parse_av1c(&av1c(0x00)).unwrap(), (Some(Chroma::Yuv444), 8));
        // Monochrome is reported as no chroma.
        assert_eq!(parse_av1c(&av1c(0x10)).unwrap(), (None, 8));
        // sub_x 0 with sub_y 1 is not a layout AV1 defines.
        assert!(matches!(
            parse_av1c(&av1c(0x04)),
            Err(PixlError::Decode { .. })
        ));
        assert!(matches!(
            parse_av1c(&[0x81, 0x00]),
            Err(PixlError::Decode { .. })
        ));
    }
}
