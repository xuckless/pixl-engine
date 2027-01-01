//! The master cache (Pass 76): the master after the optics, held as a
//! lossless float JPEG XL with a `pixl` box recording how it was made, so a
//! render resumes there and writes the bytes a render from the original
//! writes.
//!
//! **The seam** is in the colour stage's float pass, after the ingest, the
//! lens and a tone map's tail, and before retouch, the grade, framing, the
//! resize and the egress. Everything before it runs once, when the cache is
//! made (`Encode::MasterCache`): the decode (a RAW's develop, its white
//! balance included), a gain map's apply, the orientation, the enhance
//! chain, the lens.
//!
//! **The picture** is the master's working buffer as it stands there:
//! linear light in the master's primaries (PixlRGB), `1.0` = 203 cd/m²,
//! unclamped, straight alpha beside it. It is stored as 32-bit floats,
//! losslessly (libjxl's modular coder returns every bit), with PIXL's linear
//! PixlRGB ICC profile (no CICP code names it) and an `intensity_target` of
//! 203, so another reader sees it as what it is.
//!
//! **A render from it** (`InputFormat::MasterCache`) is the request the
//! host sends for the original, with the cache as its source. Each field
//! that shaped the cache must be what it was ([`settings`]), and the engine
//! must be the version that made it; otherwise the render is refused as
//! `PixlError::StaleCache`, naming what changed. The render then resumes at
//! the seam with the original's metadata and description, so its colour
//! plan, and everything after, is the original's.
//!
//! **What it cannot check:** that the cache belongs to this original (the
//! request names only the cache; the host keys its caches by the source's
//! SHA-256, which [`MasterCacheInfo`] reads back), and the contents of a
//! file a field names by path (a model, a flat-field PNG): a field is held
//! by its value, and a path is a name.
//!
//! ## The `pixl` box, version 1
//!
//! Little-endian. A string is a `u32` byte length and UTF-8; a blob a `u32`
//! length and its bytes; an option a `u8` (0 none, 1 some) and the value.
//!
//! | Field | Layout |
//! |---|---|
//! | magic | `PXMC` |
//! | version | `u32`, 1 |
//! | engine version | string ([`crate::VERSION`]) |
//! | source SHA-256 | 32 bytes |
//! | source length | `u64` |
//! | original input | `u8`: JPEG 0, PNG 1, HEIF 2, JPEG XL 3, TIFF 4, WebP 5, RAW 6, PSD 7 |
//! | settings | `u32` count; each a string (the field) and the 32-byte SHA-256 of its value's `Debug` form |
//! | frame | `u32` width, `u32` height |
//! | source depth | `u8` bits: 8, 16 or 32 |
//! | source channels | `u8` |
//! | flags | `u8`: 1 the decoder turned the frame upright, 2 the lens warped, 4 pixels were synthesised |
//! | CICP | option of four `u8`: primaries, transfer, matrix, full range (0/1) |
//! | peak, frame average | option of an `f32` each, cd/m² |
//! | linear HDR | `u8` 0/1 |
//! | chroma siting | option of a `u8` kind (0 stated, 1 assumed) and a `u8` location: left 0, centre 1, top left 2, top 3, bottom left 4, bottom 5 |
//! | EXIF, ICC, XMP, IPTC | option of a blob each |
//! | checksum | 32-byte SHA-256 of everything above |
//!
//! Another version is refused by name, never guessed at, and a damaged box
//! is refused by its checksum. A setting's digest is of its `Debug` form,
//! which only the engine that made it has to reproduce: any other version
//! rebuilds the cache anyway.

use sha2::{Digest, Sha256};

use crate::color::Cicp;
use crate::color::apply::FloatFrame;
use crate::encode::jxl;
use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::Meta;
use crate::request::{ConvertRequest, Depth, InputFormat};
use crate::source_info::{ChromaLocation, ChromaSiting};

/// The box's type in the JPEG XL container.
pub(crate) const BOX_TYPE: [u8; 4] = *b"pixl";

const MAGIC: &[u8; 4] = b"PXMC";

/// The box layout this engine writes and reads.
pub const BOX_VERSION: u32 = 1;

/// The luminance the cache's `1.0` stands for, stated as the file's
/// `intensity_target`: the master's white.
const WHITE_NITS: f32 = crate::color::master::WHITE_NITS;

/// What a master cache says about itself: `SourceInfo::master_cache` from
/// `probe`, and `ConvertReport::master_cache` from the call that made it
/// or the render that resumed from it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MasterCacheInfo {
    /// The engine that made it. A render by any other version is refused
    /// (`StaleCache` on `engine`).
    pub engine_version: String,
    /// The original's SHA-256, lowercase hex, and its length: what a host
    /// checks a cache belongs to, which the engine cannot.
    pub source_sha256: String,
    /// The original's length in bytes.
    pub source_bytes: u64,
    /// The original's format.
    pub input: InputFormat,
    /// The frame the cache holds: the master after the optics.
    pub width: u32,
    /// In pixels.
    pub height: u32,
    /// Colour channels: 1 (grey) or 3 (RGB).
    pub channels: u8,
    /// The request fields that shaped it, each held to its value by a
    /// digest: a render whose field differs is refused, naming it.
    pub fields: Vec<String>,
    /// The original's decoder turned the frame upright, so a render resets
    /// its EXIF orientation tag.
    pub decoded_upright: bool,
}

/// The request fields that shape the frame before the seam (item 72), each
/// with its value's `Debug` form: what a cache records and a render from it
/// is held to. An inspection that outputs one plane reads `pixel.channels`
/// as the plane's, so it is not held there.
pub(crate) fn settings(request: &ConvertRequest) -> Vec<(String, String)> {
    let orientation = request
        .framing
        .as_ref()
        .map_or(crate::framing::Orientation::Normal, |f| f.orientation);
    let mut held = vec![
        ("raw", format!("{:?}", request.raw)),
        ("enhance", format!("{:?}", request.enhance)),
        ("lens", format!("{:?}", request.lens)),
        ("framing.orientation", format!("{orientation:?}")),
    ];
    if !request.outputs_plane() {
        held.push(("pixel.channels", format!("{:?}", request.pixel.channels)));
    }
    held.into_iter()
        .map(|(field, value)| (field.to_string(), value))
        .collect()
}

/// What a cache records about how it was made: the box's contents.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Made {
    pub engine_version: String,
    pub source_sha256: [u8; 32],
    pub source_bytes: u64,
    pub input: InputFormat,
    pub settings: Vec<(String, [u8; 32])>,
    pub width: u32,
    pub height: u32,
    pub source_depth: Depth,
    pub source_channels: u8,
    /// The decoder turned the frame upright (a HEIF's `irot`/`imir`), so a
    /// render resets the EXIF orientation as one from the original does.
    pub decoded_upright: bool,
    /// The lens resampled the frame (`LossReport::warps`).
    pub warped: bool,
    /// The enhance chain made pixels up (`LossReport::synthesised`).
    pub synthesised: bool,
    /// The frame's metadata at the seam: the original's blocks and
    /// description, its EXIF as decoded (a render resets the orientation
    /// tag where it states framing, or the decoder turned the frame).
    pub meta: Meta,
}

impl Made {
    pub(crate) fn info(&self, channels: u8) -> MasterCacheInfo {
        MasterCacheInfo {
            engine_version: self.engine_version.clone(),
            source_sha256: hex(&self.source_sha256),
            source_bytes: self.source_bytes,
            input: self.input,
            width: self.width,
            height: self.height,
            channels,
            fields: self.settings.iter().map(|(f, _)| f.clone()).collect(),
            decoded_upright: self.decoded_upright,
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The cache's file: the frame at the seam (`Depth::F32`, colour and alpha
/// interleaved) as a lossless float JPEG XL, and the box.
pub(crate) fn write(
    img: &Image,
    made: &Made,
    effort: u8,
    threads: u32,
) -> Result<Vec<u8>, PixlError> {
    if img.depth != Depth::F32 {
        return Err(PixlError::encode(
            "master-cache",
            format!("the frame at the seam is 32-bit float, not {:?}", img.depth),
        ));
    }
    let described = Meta {
        icc: Some(crate::color::cms::pixlrgb_icc(true)?),
        peak_nits: Some(WHITE_NITS),
        ..Meta::default()
    };
    let payload = encode_box(made);
    jxl::encode_with_boxes(
        img,
        jxl::Mode::Lossless,
        effort,
        threads,
        &described,
        &[(BOX_TYPE, &payload)],
    )
}

/// The frame of a cache whose record is `made` (already held to the
/// render): its picture decoded, held to the record's size, carrying the
/// record's metadata and source depth.
pub(crate) fn read_frame(
    data: &[u8],
    made: &Made,
    threads: usize,
    cap: Cap<'_>,
) -> Result<FloatFrame, PixlError> {
    let (img, _) = crate::decode::jxl::decode_with_box(data, threads, cap)?;
    if img.depth != Depth::F32 || (img.width, img.height) != (made.width, made.height) {
        return Err(PixlError::invalid(
            "source",
            format!(
                "the cache's picture is {} × {} at {:?}, and its record says {} × {} in 32-bit floats: it is damaged; make it again",
                img.width, img.height, img.depth, made.width, made.height
            ),
        ));
    }
    let mut frame = FloatFrame::from_f32_image(img, threads);
    frame.meta = made.meta.clone();
    frame.source_depth = made.source_depth;
    Ok(frame)
}

/// The record of a cache, without decoding its picture: what `probe` reads.
pub(crate) fn record(pixl: Option<&[u8]>) -> Result<Made, PixlError> {
    decode_box(pixl.ok_or_else(not_a_cache)?)
}

fn not_a_cache() -> PixlError {
    PixlError::invalid(
        "input",
        "this JPEG XL is not a PIXL master cache (it has no pixl box) — read it as InputFormat::Jxl",
    )
}

fn input_code(input: InputFormat) -> u8 {
    match input {
        InputFormat::Jpeg => 0,
        InputFormat::Png => 1,
        InputFormat::Heif => 2,
        InputFormat::Jxl => 3,
        InputFormat::Tiff => 4,
        InputFormat::WebP => 5,
        InputFormat::Raw => 6,
        InputFormat::Psd => 7,
        InputFormat::Gif => 8,
        // `Encode::MasterCache` refuses a cache as its source.
        InputFormat::MasterCache => u8::MAX,
    }
}

fn input_of(code: u8) -> Option<InputFormat> {
    Some(match code {
        0 => InputFormat::Jpeg,
        1 => InputFormat::Png,
        2 => InputFormat::Heif,
        3 => InputFormat::Jxl,
        4 => InputFormat::Tiff,
        5 => InputFormat::WebP,
        6 => InputFormat::Raw,
        7 => InputFormat::Psd,
        8 => InputFormat::Gif,
        _ => return None,
    })
}

const LOCATIONS: [ChromaLocation; 6] = [
    ChromaLocation::Left,
    ChromaLocation::Centre,
    ChromaLocation::TopLeft,
    ChromaLocation::Top,
    ChromaLocation::BottomLeft,
    ChromaLocation::Bottom,
];

fn encode_box(made: &Made) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.0.extend_from_slice(MAGIC);
    w.u32(BOX_VERSION);
    w.string(&made.engine_version);
    w.0.extend_from_slice(&made.source_sha256);
    w.u64(made.source_bytes);
    w.u8(input_code(made.input));
    w.u32(made.settings.len() as u32);
    for (field, digest) in &made.settings {
        w.string(field);
        w.0.extend_from_slice(digest);
    }
    w.u32(made.width);
    w.u32(made.height);
    w.u8(made.source_depth.bits() as u8);
    w.u8(made.source_channels);
    w.u8(u8::from(made.decoded_upright)
        | u8::from(made.warped) << 1
        | u8::from(made.synthesised) << 2);
    let m = &made.meta;
    w.option(m.cicp.as_ref(), |w, c| {
        w.u8(c.primaries);
        w.u8(c.transfer);
        w.u8(c.matrix);
        w.u8(u8::from(c.full_range));
    });
    w.option(m.peak_nits.as_ref(), |w, v| w.f32(*v));
    w.option(m.frame_average_nits.as_ref(), |w, v| w.f32(*v));
    w.u8(u8::from(m.linear_hdr));
    w.option(m.chroma_siting.as_ref(), |w, s| {
        let (kind, location) = match s {
            ChromaSiting::Stated(l) => (0, *l),
            ChromaSiting::Assumed(l) => (1, *l),
        };
        w.u8(kind);
        w.u8(LOCATIONS.iter().position(|l| *l == location).unwrap_or(0) as u8);
    });
    for blob in [&m.exif, &m.icc, &m.xmp, &m.iptc] {
        w.option(blob.as_ref(), |w, b| w.blob(b));
    }
    let checksum: [u8; 32] = Sha256::digest(&w.0).into();
    w.0.extend_from_slice(&checksum);
    w.0
}

fn decode_box(bytes: &[u8]) -> Result<Made, PixlError> {
    let damaged = |what: &str| {
        PixlError::invalid(
            "source",
            format!(
                "the master cache's record is damaged ({what}); make it again from the original"
            ),
        )
    };
    if bytes.len() < MAGIC.len() + 4 + 32 || &bytes[..4] != MAGIC {
        return Err(damaged("no PXMC record"));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != BOX_VERSION {
        return Err(PixlError::StaleCache {
            field: "engine".into(),
            detail: format!(
                "the cache's record is version {version} and this engine reads version {BOX_VERSION}; make it again from the original"
            ),
        });
    }
    let (body, checksum) = bytes.split_at(bytes.len() - 32);
    let expected: [u8; 32] = Sha256::digest(body).into();
    if checksum != expected {
        return Err(damaged("its checksum does not match"));
    }
    let mut r = Reader {
        at: crate::bytes::Cursor::new(body).at(8),
    };
    let read = |r: &mut Reader| -> Option<Made> {
        let engine_version = r.string()?;
        let source_sha256 = r.array()?;
        let source_bytes = r.u64()?;
        let input = input_of(r.u8()?)?;
        let count = r.u32()? as usize;
        let mut settings = Vec::with_capacity(count.min(64));
        for _ in 0..count {
            let field = r.string()?;
            settings.push((field, r.array()?));
        }
        let width = r.u32()?;
        let height = r.u32()?;
        let source_depth = match r.u8()? {
            8 => Depth::Eight,
            16 => Depth::Sixteen,
            32 => Depth::F32,
            _ => return None,
        };
        let source_channels = r.u8()?;
        let flags = r.u8()?;
        let cicp = r.option(|r| {
            Some(Cicp {
                primaries: r.u8()?,
                transfer: r.u8()?,
                matrix: r.u8()?,
                full_range: r.u8()? != 0,
            })
        })?;
        // Light levels that are not numbers make the record damaged: they
        // would reach every sink that states light (Pass 98).
        let peak_nits = r.option(|r| r.f32().filter(|v| v.is_finite()))?;
        let frame_average_nits = r.option(|r| r.f32().filter(|v| v.is_finite()))?;
        let linear_hdr = r.u8()? != 0;
        let chroma_siting = r.option(|r| {
            let kind = r.u8()?;
            let location = *LOCATIONS.get(r.u8()? as usize)?;
            match kind {
                0 => Some(ChromaSiting::Stated(location)),
                1 => Some(ChromaSiting::Assumed(location)),
                _ => None,
            }
        })?;
        let exif = r.option(Reader::blob)?;
        let icc = r.option(Reader::blob)?;
        let xmp = r.option(Reader::blob)?;
        let iptc = r.option(Reader::blob)?;
        (r.at.remaining() == 0).then_some(Made {
            engine_version,
            source_sha256,
            source_bytes,
            input,
            settings,
            width,
            height,
            source_depth,
            source_channels,
            decoded_upright: flags & 1 != 0,
            warped: flags & 2 != 0,
            synthesised: flags & 4 != 0,
            meta: Meta {
                exif,
                icc,
                xmp,
                cicp,
                iptc,
                peak_nits,
                frame_average_nits,
                linear_hdr,
                chroma_siting,
                // The camera's planes are the lens stage's, which runs
                // before the seam: nothing a render from the cache does
                // reads them, so the box does not hold them.
                camera_planes: None,
            },
        })
    };
    read(&mut r).ok_or_else(|| damaged("it does not parse"))
}

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn blob(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.0.extend_from_slice(b);
    }
    fn string(&mut self, s: &str) {
        self.blob(s.as_bytes());
    }
    fn option<T>(&mut self, v: Option<&T>, write: impl FnOnce(&mut Self, &T)) {
        match v {
            Some(v) => {
                self.u8(1);
                write(self, v);
            }
            None => self.u8(0),
        }
    }
}

struct Reader<'a> {
    at: crate::bytes::Cursor<'a>,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        self.at.take(n)
    }
    fn u8(&mut self) -> Option<u8> {
        self.at.u8()
    }
    fn u32(&mut self) -> Option<u32> {
        self.at.u32_le()
    }
    fn u64(&mut self) -> Option<u64> {
        self.at.u64_le()
    }
    fn f32(&mut self) -> Option<f32> {
        self.at.f32_le()
    }
    fn array(&mut self) -> Option<[u8; 32]> {
        self.at.take_array::<32>()
    }
    fn blob(&mut self) -> Option<Vec<u8>> {
        let n = self.u32()? as usize;
        self.take(n).map(<[u8]>::to_vec)
    }
    fn string(&mut self) -> Option<String> {
        String::from_utf8(self.blob()?).ok()
    }
    fn option<T>(&mut self, read: impl FnOnce(&mut Self) -> Option<T>) -> Option<Option<T>> {
        match self.u8()? {
            0 => Some(None),
            1 => read(self).map(Some),
            _ => None,
        }
    }
}

/// The SHA-256 of the original's bytes.
#[cfg(test)]
pub(crate) fn source_digest(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn made() -> Made {
        Made {
            engine_version: crate::VERSION.to_string(),
            source_sha256: source_digest(b"the original"),
            source_bytes: 12,
            input: InputFormat::Heif,
            settings: vec![("raw".into(), [7; 32]), ("lens".into(), [9; 32])],
            width: 30,
            height: 20,
            source_depth: Depth::Sixteen,
            source_channels: 4,
            decoded_upright: true,
            warped: false,
            synthesised: true,
            meta: Meta {
                exif: Some(b"MM\0*exif".to_vec()),
                icc: None,
                xmp: Some(b"<x:xmpmeta/>".to_vec()),
                cicp: Some(Cicp {
                    primaries: 12,
                    transfer: 13,
                    matrix: 0,
                    full_range: true,
                }),
                iptc: Some(Vec::new()),
                peak_nits: Some(582.5),
                frame_average_nits: None,
                linear_hdr: true,
                chroma_siting: Some(ChromaSiting::Assumed(ChromaLocation::Centre)),
                camera_planes: None,
            },
        }
    }

    #[test]
    fn the_record_reads_back_as_written() {
        let m = made();
        assert_eq!(decode_box(&encode_box(&m)).unwrap(), m);
        let bare = Made {
            meta: Meta::default(),
            settings: Vec::new(),
            ..m
        };
        assert_eq!(decode_box(&encode_box(&bare)).unwrap(), bare);
    }

    #[test]
    fn a_damaged_or_foreign_record_is_refused_by_name() {
        let bytes = encode_box(&made());
        let mut flipped = bytes.clone();
        flipped[20] ^= 1;
        assert!(matches!(
            decode_box(&flipped),
            Err(PixlError::InvalidRequest { ref field, .. }) if field == "source"
        ));
        let mut cut = bytes.clone();
        cut.truncate(40);
        assert!(decode_box(&cut).is_err());
        let mut later = bytes;
        later[4] = 2;
        assert!(matches!(
            decode_box(&later),
            Err(PixlError::StaleCache { ref field, .. }) if field == "engine"
        ));
    }
}
