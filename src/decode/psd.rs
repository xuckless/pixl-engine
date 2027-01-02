//! PSD/PSB decoding (8BPS versions 1 and 2).
//!
//! Semantics (layer-record parsing, PackBits RLE, ZIP, the hidden flag,
//! channel ids, group section dividers, user-mask channels, the merged
//! fallback) adapted from storytold/craft-psd (`crates/psd` in craft-libs,
//! MIT/Apache-2.0) into PIXL's decoder shape; the composite follows
//! PhotoCraft's `crates/color/src/blend.rs` W3C source-over-with-blend
//! formula. Nothing is vendored: this is a focused reader for the layouts
//! named below, and everything else is refused by [`PixlError::decode`]
//! naming the refused value.
//!
//! Layer records are stored bottom-to-top in the file (craft-psd's
//! `tree.rs`: "In the file, layers are stored bottom-to-top"), so the
//! records are first read as a tree (a bounding section divider opens a
//! group, its folder record closes it), which both the flat composite and
//! the layered reader walk.
//!
//! Supported: depths 8, 16 and 32 (float); colour modes RGB (3),
//! Grayscale (1), CMYK (4) and Lab (9), CMYK and Lab only as the layer tree,
//! converted to linear PixlRGB; 32-bit only RGB and grey. Compression
//! 0 Raw, 1 RLE (PackBits), 2 ZIP and 3 ZIP-with-prediction (per row:
//! differences of bytes at 8 bits and of words at 16; at 32 of bytes, the
//! floats' bytes then gathered back from their four planes). Samples are
//! big-endian in the file and native-endian out of `decode_planes`. A 16 or
//! 32-bit document keeps its layer records in the `Lr16` and `Lr32` blocks.
//! The flat composite reads 8-bit RGB and grey layers and refuses the rest
//! by name. Version 2 (PSB) length fields are 8 bytes where craft-psd's
//! `Reader::len_field(long)` widens them — the layer/mask section length,
//! the layer-info length, layer channel lengths, tagged-block lengths for
//! its `PSB_LONG_KEYS`, and the RLE row counts (u32) — while the
//! colour-mode, image-resources, layer-extra, mask and blending-ranges
//! lengths stay u32 in both versions. Refused by name: any other version,
//! depth, colour mode or compression, and an
//! unknown blend key. The merged image's first extra
//! channel is its alpha only under craft-psd's `merged_has_alpha` rules
//! (negative layer count, a merged-transparency global marker, or the
//! alpha-name rule); its samples are returned as stored — craft-psd's
//! white-matte removal for previews is not applied.

use std::io::Read as _;

use lcms2::{ColorSpaceSignature, Profile};

use super::psd_adjust;
pub(crate) use super::psd_adjust::PsdAdjust;
use super::psd_look::{self, EffectsIn, Patterns, tag};
pub(crate) use super::psd_look::{
    PsdColour, PsdEffect, PsdGradient, PsdKnockout, PsdPaint, PsdRamp, PsdRange,
};
use crate::color::grade::{BlendMode, dissolve_fraction};
use crate::document::VectorPath;
use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::Meta;
use crate::request::{Depth, InputFormat};

const FORMAT: InputFormat = InputFormat::Psd;

/// PSD's own dimension bounds per version (craft-psd `header.rs`:
/// `Version::max_dimension` — 30_000 for version 1, 300_000 for PSB).
const MAX_DIMENSION: u32 = 30_000;
const MAX_DIMENSION_PSB: u32 = 300_000;
/// The most layer records one file may declare. A file past this is a
/// program, not a layered picture; refusing here bounds the layer table
/// before any per-layer allocation.
const MAX_LAYERS: usize = 8_192;
/// The deepest groups may nest. Every level is a recursion in both readers,
/// the lowering and the render of its `Subgraph`, so an unbounded file would
/// overflow the stack; Photoshop itself stops at 10. It also keeps the graph's
/// JSON inside serde_json's recursion limit.
const MAX_GROUP_DEPTH: usize = 16;
/// The blend-range bytes of a channel that hides nothing ("Blend If" unset).
const OPEN_BLEND_RANGE: [u8; 4] = [0, 0, 255, 255];
/// Tagged-block keys whose length field is 8 bytes in PSB (craft-psd
/// `tagged.rs` `PSB_LONG_KEYS` / `uses_long_length`): the thirteen the
/// Adobe specification lists plus eight observed in real PSB files.
const PSB_LONG_KEYS: [[u8; 4]; 21] = [
    *b"LMsk", *b"Lr16", *b"Lr32", *b"Layr", *b"Mt16", *b"Mt32", *b"Mtrn", *b"Alph", *b"FMsk",
    *b"lnk2", *b"FEid", *b"FXid", *b"PxSD", *b"lnk3", *b"lnkE", *b"pths", *b"extd", *b"extn",
    *b"FELS", *b"cinf", *b"artd",
];

fn uses_long_block(is_psb: bool, key: &[u8; 4]) -> bool {
    is_psb && PSB_LONG_KEYS.contains(key)
}
/// Resource id of the ICC profile in the image-resource section.
const ICC_RESOURCE: u16 = 1039;
/// Resource id of the global light's angle.
const GLOBAL_ANGLE_RESOURCE: u16 = 1037;
/// Channel id of the transparency (alpha) mask in a layer.
const CHANNEL_TRANSPARENCY: i16 = -1;
/// Channel id of the user-supplied layer mask.
const CHANNEL_USER_MASK: i16 = -2;
/// Channel id of the real user-supplied layer mask.
const CHANNEL_REAL_USER_MASK: i16 = -3;
/// Layer flag bit 1: SET means hidden (craft-psd `layer.rs`:
/// `HIDDEN = 1 << 1`, `is_visible() = !flags.hidden()`). Hidden layers are
/// parsed and consumed, then skipped in the composite.
const FLAG_HIDDEN: u8 = 1 << 1;
/// Section-divider types (`lsct`/`lsdk` first u32; craft-psd
/// `tagged.rs` `SectionType`): 0 = other layer, 1 = open folder,
/// 2 = closed folder, 3 = bounding section divider (the hidden
/// `</Layer group>` record below a group's children in bottom-to-top
/// file order). No `LSec` key is modelled by craft-psd; neither is it here.
const SECTION_OPEN_FOLDER: u32 = 1;
const SECTION_CLOSED_FOLDER: u32 = 2;
const SECTION_BOUNDING: u32 = 3;
/// Image-resource ids naming the merged image's extra channels.
const ALPHA_NAMES_RESOURCE: u16 = 1006;
const UNICODE_ALPHA_NAMES_RESOURCE: u16 = 1045;
/// The name Photoshop gives the merged transparency among alpha names.
const TRANSPARENCY_NAME: &str = "Transparency";

pub(super) fn err(detail: impl std::fmt::Display) -> PixlError {
    PixlError::decode(FORMAT, detail)
}

/// A checked cursor over a slice. Every read that runs past the end is a
/// decode error naming what was wanted, never a panic.
pub(super) struct Reader<'a> {
    at: crate::bytes::Cursor<'a>,
}

impl<'a> Reader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Reader {
            at: crate::bytes::Cursor::new(data),
        }
    }

    fn pos(&self) -> usize {
        self.at.pos()
    }

    fn remaining(&self) -> usize {
        self.at.remaining()
    }

    pub(super) fn bytes(&mut self, n: usize, what: &str) -> Result<&'a [u8], PixlError> {
        let pos = self.at.pos();
        let remaining = self.at.remaining();
        if let Some(out) = self.at.take(n) {
            return Ok(out);
        }
        if pos.checked_add(n).is_none() {
            Err(err(format!(
                "truncated PSD: {what} runs past the end of the data"
            )))
        } else {
            Err(err(format!(
                "truncated PSD: {what} needs {n} bytes at offset {pos}, only {remaining} remain"
            )))
        }
    }

    pub(super) fn skip(&mut self, n: usize, what: &str) -> Result<(), PixlError> {
        self.bytes(n, what)?;
        Ok(())
    }

    /// The next `n` bytes as a sub-reader, advancing past them.
    fn sub(&mut self, n: usize, what: &str) -> Result<Reader<'a>, PixlError> {
        Ok(Reader::new(self.bytes(n, what)?))
    }

    pub(super) fn u8(&mut self, what: &str) -> Result<u8, PixlError> {
        Ok(self.bytes(1, what)?[0])
    }

    pub(super) fn u16(&mut self, what: &str) -> Result<u16, PixlError> {
        let b = self.bytes(2, what)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    pub(super) fn i16(&mut self, what: &str) -> Result<i16, PixlError> {
        Ok(self.u16(what)? as i16)
    }

    pub(super) fn u32(&mut self, what: &str) -> Result<u32, PixlError> {
        let b = self.bytes(4, what)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self, what: &str) -> Result<i32, PixlError> {
        Ok(self.u32(what)? as i32)
    }

    fn u64(&mut self, what: &str) -> Result<u64, PixlError> {
        let b = self.bytes(8, what)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// A version-parameterised length field (craft-psd `len_field`):
    /// u32 for PSD, u64 for PSB when `long`. Converted fallibly — a
    /// length past the address space is a decode error, never a wrap.
    fn len_field(&mut self, long: bool, what: &str) -> Result<usize, PixlError> {
        let v = if long {
            self.u64(what)?
        } else {
            u64::from(self.u32(what)?)
        };
        usize::try_from(v).map_err(|_| {
            err(format!(
                "{what} declares {v} bytes, more than fit in memory"
            ))
        })
    }

    fn array4(&mut self, what: &str) -> Result<[u8; 4], PixlError> {
        let b = self.bytes(4, what)?;
        Ok([b[0], b[1], b[2], b[3]])
    }
}

/// The colour modes read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Grey,
    Rgb,
    Cmyk,
    Lab,
}

/// The file header's facts PIXL acts on.
struct Header {
    mode: Mode,
    depth: Depth,
    channels: u16,
    width: u32,
    height: u32,
    /// Colour channels of the colour mode: 1, 3 or 4.
    colour_channels: usize,
    /// Version 2 (PSB): the widened u64 length fields.
    is_psb: bool,
}

impl Header {
    fn max_dimension(&self) -> u32 {
        if self.is_psb {
            MAX_DIMENSION_PSB
        } else {
            MAX_DIMENSION
        }
    }
}

fn parse_header(r: &mut Reader<'_>) -> Result<Header, PixlError> {
    let sig = r.array4("the 8BPS signature")?;
    if &sig != b"8BPS" {
        return Err(err(format!(
            "bad signature {:?}: a PSD starts with \"8BPS\"",
            String::from_utf8_lossy(&sig)
        )));
    }
    let version = r.u16("the PSD version")?;
    let is_psb = match version {
        1 => false,
        2 => true,
        other => {
            return Err(err(format!(
                "unsupported PSD version {other}: PIXL reads version 1 (PSD) and version 2 (PSB)"
            )));
        }
    };
    r.skip(6, "the reserved header bytes")?;
    let channels = r.u16("the channel count")?;
    let height = r.u32("the image height")?;
    let width = r.u32("the image width")?;
    let depth = r.u16("the bit depth")?;
    let colour_mode = r.u16("the colour mode")?;
    let depth = match depth {
        8 => Depth::Eight,
        16 => Depth::Sixteen,
        32 => Depth::F32,
        other => {
            return Err(err(format!(
                "unsupported depth {other}: PIXL reads 8, 16 and 32-bit PSD"
            )));
        }
    };
    let (mode, colour_channels) = match colour_mode {
        1 => (Mode::Grey, 1),
        3 => (Mode::Rgb, 3),
        4 => (Mode::Cmyk, 4),
        9 => (Mode::Lab, 3),
        other => {
            return Err(err(format!(
                "unsupported colour mode {other}: PIXL reads colour mode 1 (grayscale), 3 (RGB), 4 (CMYK) and 9 (Lab)"
            )));
        }
    };
    if depth == Depth::F32 && matches!(mode, Mode::Cmyk | Mode::Lab) {
        return Err(err(format!(
            "unsupported depth 32 in colour mode {colour_mode}: 32-bit PSD is RGB or grayscale"
        )));
    }
    if !(1..=56).contains(&channels) {
        return Err(err(format!(
            "channel count {channels} is out of range: a PSD carries 1 to 56 channels"
        )));
    }
    if usize::from(channels) < colour_channels {
        return Err(err(format!(
            "channel count {channels} is fewer than colour mode {colour_mode}'s {colour_channels} colour channels"
        )));
    }
    if width == 0 || height == 0 {
        return Err(err(format!(
            "image dimensions {width}x{height}: a PSD is at least 1x1"
        )));
    }
    let max_dimension = if is_psb {
        MAX_DIMENSION_PSB
    } else {
        MAX_DIMENSION
    };
    if width > max_dimension || height > max_dimension {
        return Err(err(format!(
            "image dimensions {width}x{height} exceed the {} limit of {max_dimension} on a side",
            if is_psb {
                "PSB (version 2)"
            } else {
                "PSD (version 1)"
            }
        )));
    }
    Ok(Header {
        mode,
        depth,
        channels,
        width,
        height,
        colour_channels,
        is_psb,
    })
}

/// What the sections before the layer records say: the ICC profile, where
/// the layer-and-mask section lies, and where the merged data starts.
struct Head<'a> {
    header: Header,
    icc: Option<Vec<u8>>,
    /// Extra-channel names (resources 1045, else 1006), for deciding
    /// whether the merged image's first extra channel is its transparency.
    alpha_names: Vec<String>,
    /// The layer-and-mask section's bytes (its contents, not its length).
    layer_section: &'a [u8],
    /// Offset of the merged image data's compression field.
    merged_at: usize,
    /// The global light's angle, when the file states one.
    global_angle: Option<f32>,
}

fn parse_head(data: &[u8]) -> Result<Head<'_>, PixlError> {
    let mut r = Reader::new(data);
    let header = parse_header(&mut r)?;

    let colour_mode_len = r.u32("the colour-mode data length")? as usize;
    r.skip(colour_mode_len, "the colour-mode data")?;

    let resources_len = r.u32("the image-resources length")? as usize;
    let mut res = r.sub(resources_len, "the image resources")?;
    let mut icc = None;
    let mut global_angle = None;
    let mut alpha_names: Vec<String> = Vec::new();
    let mut unicode_names: Option<Vec<String>> = None;
    while res.remaining() > 0 {
        let sig = res.array4("an image-resource signature")?;
        if &sig != b"8BIM" {
            return Err(err(format!(
                "bad image-resource signature {:?}: expected \"8BIM\"",
                String::from_utf8_lossy(&sig)
            )));
        }
        let id = res.u16("an image-resource id")?;
        let name_len = res.u8("an image-resource name length")? as usize;
        res.skip(name_len, "an image-resource name")?;
        // The name field (length byte + name) is padded to an even length.
        let name_field = 1 + name_len;
        // The pad byte may be the section's last byte; only its absence
        // mid-section is damage, and `bytes` refuses either way here,
        // so a resource ending exactly at the section end without its
        // pad is tolerated by checking what remains first.
        if name_field % 2 == 1 && res.remaining() > 0 {
            res.skip(1, "an image-resource name pad byte")?;
        }
        let size = res.u32("an image-resource size")? as usize;
        let body = res.bytes(size, "an image-resource body")?;
        if id == ICC_RESOURCE && !body.is_empty() {
            icc = Some(body.to_vec());
        }
        if id == GLOBAL_ANGLE_RESOURCE
            && let &[a, b, c, d] = body
        {
            global_angle = Some(i32::from_be_bytes([a, b, c, d]) as f32);
        }
        if id == UNICODE_ALPHA_NAMES_RESOURCE {
            unicode_names = Some(parse_unicode_names(body));
        } else if id == ALPHA_NAMES_RESOURCE && unicode_names.is_none() {
            alpha_names = parse_pascal_names(body);
        }
        if size % 2 == 1 && res.remaining() > 0 {
            res.skip(1, "an image-resource pad byte")?;
        }
    }

    // The layer/mask section length is the first widened field: u64 in PSB
    // (craft-psd `file.rs` `r.len_field(header.version.is_psb())`). The
    // colour-mode and image-resources lengths above stay u32 in both.
    let layer_section_len = r.len_field(header.is_psb, "the layer-and-mask section length")?;
    let layer_section = r.bytes(layer_section_len, "the layer-and-mask section")?;
    let merged_at = r.pos();
    if let Some(names) = unicode_names {
        alpha_names = names;
    }
    Ok(Head {
        header,
        icc,
        alpha_names,
        layer_section,
        merged_at,
        global_angle,
    })
}

pub(super) fn meta(icc: Option<Vec<u8>>) -> Meta {
    Meta {
        exif: None,
        icc,
        xmp: None,
        cicp: None,
        iptc: None,
        peak_nits: None,
        frame_average_nits: None,
        linear_hdr: false,
        chroma_siting: None,
        camera_planes: None,
    }
}

/// The layer info: the section's first block, or for a 16 or 32-bit document
/// the `Lr16` or `Lr32` block after it. `None` when there are no records.
fn layer_info(section: &[u8], is_psb: bool) -> Result<Option<&[u8]>, PixlError> {
    if section.is_empty() {
        return Ok(None);
    }
    let mut r = Reader::new(section);
    let info_len = r.len_field(is_psb, "the layer-info length")?;
    if info_len > 0 {
        return Ok(Some(r.bytes(info_len, "the layer info")?));
    }
    Ok(global_blocks(section, is_psb)
        .into_iter()
        .find(|(key, data)| matches!(key, b"Lr16" | b"Lr32" | b"Layr") && !data.is_empty())
        .map(|(_, data)| data))
}

/// The tagged blocks that follow the layer info and the global mask, each
/// padded to a multiple of 4. Damage ends the list.
fn global_blocks(section: &[u8], is_psb: bool) -> Vec<([u8; 4], &[u8])> {
    let mut blocks = Vec::new();
    let mut r = Reader::new(section);
    let Ok(info_len) = r.len_field(is_psb, "the layer-info length") else {
        return blocks;
    };
    if r.skip(info_len, "the layer info").is_err() {
        return blocks;
    }
    let Ok(mask_len) = r.u32("the global layer-mask length") else {
        return blocks;
    };
    if r.skip(mask_len as usize, "the global layer mask").is_err() {
        return blocks;
    }
    while r.remaining() >= 12 {
        let Ok(sig) = r.array4("a global block signature") else {
            break;
        };
        if &sig != b"8BIM" && &sig != b"8B64" {
            break;
        }
        let Ok(key) = r.array4("a global block key") else {
            break;
        };
        let Ok(len) = r.len_field(uses_long_block(is_psb, &key), "a global block length") else {
            break;
        };
        let Ok(data) = r.bytes(len, "a global block's data") else {
            break;
        };
        blocks.push((key, data));
        let pad = (4 - (len % 4)) % 4;
        if r.skip(pad, "a global block pad").is_err() {
            break;
        }
    }
    blocks
}

/// Whether the layer-and-mask section holds layer records at all, and so
/// whether the decode composites layers (always RGBA) or reads the merged
/// image. A present-but-empty layer-info section is the merged image.
fn has_layers(layer_section: &[u8], is_psb: bool) -> Result<bool, PixlError> {
    let Some(info) = layer_info(layer_section, is_psb)? else {
        return Ok(false);
    };
    if info.len() < 2 {
        return Ok(false);
    }
    let count = Reader::new(info).i16("the layer count")?;
    Ok(count.unsigned_abs() > 0)
}

/// Resource 1045: per name a u32 count of UTF-16BE code units, then the
/// units (craft-psd `alpha_channel_names`). Damage truncates the list.
fn parse_unicode_names(data: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    let mut at = 0usize;
    while let Some(len_bytes) = data.get(at..at + 4) {
        let len =
            u32::from_be_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
        at += 4;
        let Some(units) = len.checked_mul(2).and_then(|n| data.get(at..at + n)) else {
            break;
        };
        let units: Vec<u16> = units
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_be_bytes)
            .collect();
        names.push(
            String::from_utf16_lossy(&units)
                .trim_end_matches('\0')
                .to_string(),
        );
        at += units.len() * 2;
    }
    names
}

/// Resource 1006: concatenated Pascal strings (MacRoman; ASCII names such
/// as "Transparency" read the same, which is all the alpha decision needs).
fn parse_pascal_names(data: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    let mut at = 0usize;
    while let Some(&len) = data.get(at) {
        let len = len as usize;
        let Some(name) = data.get(at + 1..at + 1 + len) else {
            break;
        };
        names.push(name.iter().map(|&b| b as char).collect());
        at += 1 + len;
    }
    names
}

/// The layer count as stored, sign included: negative marks that the
/// merged image's first alpha channel is the merged transparency
/// (craft-psd `LayerInfo::merged_alpha`). Zero when there is no layer info.
fn signed_layer_count(layer_section: &[u8], is_psb: bool) -> i16 {
    let Ok(Some(info)) = layer_info(layer_section, is_psb) else {
        return 0;
    };
    Reader::new(info).i16("the layer count").unwrap_or(0)
}

/// Whether the layer-and-mask section's global blocks carry a
/// "Saving Merged Transparency" marker (`Mtrn`/`MTrn`/`Mt16`/`Mt32`).
fn global_merged_transparency_marker(layer_section: &[u8], is_psb: bool) -> bool {
    global_blocks(layer_section, is_psb)
        .iter()
        .any(|(key, _)| matches!(key, b"Mtrn" | b"MTrn" | b"Mt16" | b"Mt32"))
}

/// Whether the merged image's first extra channel is its transparency,
/// by craft-psd's `merged_has_alpha` rules trimmed to what this reader
/// parses: a negative layer count, a global merged-transparency marker,
/// or — with no layer records — alpha names that do not account for
/// every extra channel, or whose first name is "Transparency". A file
/// naming nothing and marking nothing therefore reads its extra channel
/// as alpha, as a plain RGBA writer intends.
fn merged_has_alpha(head: &Head<'_>) -> bool {
    let colour = head.header.colour_channels;
    let extra = usize::from(head.header.channels).saturating_sub(colour);
    if extra == 0 {
        return false;
    }
    if signed_layer_count(head.layer_section, head.header.is_psb) < 0 {
        return true;
    }
    if global_merged_transparency_marker(head.layer_section, head.header.is_psb) {
        return true;
    }
    // No layer records at all in this file: the names decide.
    if signed_layer_count(head.layer_section, head.header.is_psb) == 0 {
        let names = &head.alpha_names;
        return names.len() != extra || names.first().is_some_and(|n| n == TRANSPARENCY_NAME);
    }
    false
}

fn merged_channels_of(head: &Head<'_>) -> u8 {
    if merged_has_alpha(head) {
        (head.header.colour_channels + 1) as u8
    } else {
        head.header.colour_channels as u8
    }
}

/// What a layered file decodes to: RGBA, or grey+alpha so the file's grey
/// profile still describes the samples.
fn layered_channels(colour_channels: usize) -> u8 {
    if colour_channels == 1 { 2 } else { 4 }
}

/// Geometry and metadata without decoding pixels: the header's dimensions
/// and channel layout (through the same section walk the decoder uses),
/// and the ICC profile the image resources carry.
pub fn probe_psd(data: &[u8]) -> Result<(u32, u32, u8, Depth, u8, Meta), PixlError> {
    let head = parse_head(data)?;
    flat_mode(&head.header)?;
    let channels = if has_layers(head.layer_section, head.header.is_psb)? {
        layered_channels(head.header.colour_channels)
    } else {
        merged_channels_of(&head)
    };
    Ok((
        head.header.width,
        head.header.height,
        channels,
        head.header.depth,
        (head.header.depth.bytes() * 8) as u8,
        meta(head.icc),
    ))
}

/// The flat decode and the probe read RGB and grey: the other modes need a
/// conversion the layer tree makes.
fn flat_mode(header: &Header) -> Result<(), PixlError> {
    match header.mode {
        Mode::Grey | Mode::Rgb => Ok(()),
        Mode::Cmyk | Mode::Lab => Err(PixlError::unsupported(
            "psd colour mode",
            "a CMYK or Lab PSD is read with graph_from_psd",
        )),
    }
}

// ── Layer records ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
struct Rect {
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
}

impl Rect {
    fn read(r: &mut Reader<'_>) -> Result<Rect, PixlError> {
        Ok(Rect {
            top: r.i32("a layer rectangle top")?,
            left: r.i32("a layer rectangle left")?,
            bottom: r.i32("a layer rectangle bottom")?,
            right: r.i32("a layer rectangle right")?,
        })
    }

    /// `(width, height)`, refusing a negative or oversized rectangle;
    /// `max_dimension` is the document version's bound.
    fn size(self, max_dimension: u32) -> Result<(usize, usize), PixlError> {
        let w = i64::from(self.right) - i64::from(self.left);
        let h = i64::from(self.bottom) - i64::from(self.top);
        if w < 0 || h < 0 {
            return Err(err(format!(
                "malformed rectangle {}..{} x {}..{}: negative size",
                self.left, self.right, self.top, self.bottom
            )));
        }
        if w > i64::from(max_dimension) || h > i64::from(max_dimension) {
            return Err(err(format!(
                "rectangle {}x{} exceeds the limit of {max_dimension} on a side",
                w, h
            )));
        }
        Ok((w as usize, h as usize))
    }
}

/// The layer-mask record's facts the composite uses: its rectangle, the
/// value outside it, and whether the mask is disabled.
#[derive(Debug, Clone, Copy)]
struct MaskInfo {
    rect: Rect,
    default_colour: u8,
    /// The real mask's background (channel -3), when a real-mask record
    /// follows the 18-byte base record.
    real_background: Option<u8>,
    real_rect: Option<Rect>,
    disabled: bool,
    /// The mask channel was made by rendering other data (the vector mask).
    rendered: bool,
    /// The user mask's and the vector mask's density and feather.
    params: [MaskParams; 2],
}

/// A mask's density, `0..=1`, and feather in pixels.
#[derive(Debug, Clone, Copy)]
struct MaskParams {
    density: f32,
    feather: f32,
}

const WHOLE: MaskParams = MaskParams {
    density: 1.0,
    feather: 0.0,
};

/// The parameters at `at`: a flags byte, then the user mask's density and
/// feather and the vector mask's, each where its flag says.
fn mask_params(data: &[u8], at: usize) -> [MaskParams; 2] {
    let mut out = [WHOLE; 2];
    let Some(rest) = data.get(at..) else {
        return out;
    };
    let mut r = Reader::new(rest);
    let Ok(flags) = r.u8("mask parameter flags") else {
        return out;
    };
    for (i, params) in out.iter_mut().enumerate() {
        if flags & (1 << (2 * i)) != 0
            && let Ok(density) = r.u8("a mask density")
        {
            params.density = f32::from(density) / 255.0;
        }
        if flags & (2 << (2 * i)) != 0
            && let Ok(feather) = r.u64("a mask feather")
        {
            let feather = f64::from_bits(feather) as f32;
            if feather.is_finite() && feather > 0.0 {
                params.feather = feather;
            }
        }
    }
    out
}

/// Bytes the mask-parameter values occupy for parameter-flags byte `pf`
/// (craft-psd `mask_parameter_bytes`): bit0 a u8, bit1 an f64, bit2 a u8,
/// bit3 an f64.
fn mask_parameter_bytes(pf: u8) -> usize {
    usize::from(pf & 1 != 0)
        + 8 * usize::from(pf & 2 != 0)
        + usize::from(pf & 4 != 0)
        + 8 * usize::from(pf & 8 != 0)
}

/// The real mask's `(background, rect)` in a mask record of `flags`, by
/// craft-psd's order heuristic: without parameters, real fields follow
/// the 18-byte base record directly; with them, Photoshop's order (real
/// fields at 18, parameters at 36) is taken unless it does not fit or is
/// implausible while the spec's order (parameters at 18, real fields
/// after) fits and is plausible. Also where the parameters are, when there
/// are any.
fn real_mask_fields(data: &[u8], flags: u8) -> (Option<u8>, Option<Rect>, Option<usize>) {
    let at = |off: usize, params: Option<usize>| {
        let background = data.get(off + 1).copied();
        let rect = data
            .get(off + 2..off + 18)
            .and_then(|s| Rect::read(&mut Reader::new(s)).ok());
        (background, rect, params)
    };
    // Parameters at `pf_at`, then 0..=3 bytes of padding, and nothing else.
    let fits = |pf_at: usize| {
        data.get(pf_at).is_some_and(|&pf| {
            (pf_at + 1 + mask_parameter_bytes(pf)..=pf_at + 4 + mask_parameter_bytes(pf))
                .contains(&data.len())
        })
    };
    if flags & (1 << 4) == 0 {
        // No parameters: real fields at 18 when 18 more bytes are present.
        return if data.len() >= 36 {
            at(18, None)
        } else {
            (None, None, None)
        };
    }
    if fits(18) {
        return (None, None, Some(18));
    }
    if !fits(36) {
        return (None, None, None);
    }
    let known_flags = |pf: u8| pf & 0xF0 == 0;
    let background_ok = |off: usize| data.get(off + 1).is_some_and(|&bg| bg == 0 || bg == 255);
    let photoshop_plausible = background_ok(18) && data.get(36).is_some_and(|&pf| known_flags(pf));
    let spec_plausible = data.get(18).is_some_and(|&pf| {
        let real_at = 19 + mask_parameter_bytes(pf);
        known_flags(pf)
            && (real_at + 18..=real_at + 21).contains(&data.len())
            && background_ok(real_at)
    });
    if photoshop_plausible || !spec_plausible {
        at(18, Some(36))
    } else {
        at(19 + mask_parameter_bytes(data[18]), Some(18))
    }
}

fn parse_mask(data: &[u8]) -> Option<MaskInfo> {
    if data.len() < 18 {
        return None;
    }
    let mut r = Reader::new(data);
    let rect = Rect::read(&mut r).ok()?;
    let default_colour = *data.get(16)?;
    let flags = *data.get(17)?;
    // Real-mask fields (flags, background, rectangle: 18 bytes) may follow
    // the base record. When mask parameters are also present (flag bit 4),
    // Photoshop writes the real-mask fields first although the spec lists
    // parameters first; craft-psd's `real_before_parameters` heuristic
    // decides by which reading fits the record's length and is plausible
    // (a background of 0 or 255, parameter flags with no undefined bits).
    let (real_background, real_rect, params_at) = real_mask_fields(data, flags);
    Some(MaskInfo {
        rect,
        default_colour,
        real_background,
        real_rect,
        disabled: flags & (1 << 1) != 0,
        rendered: flags & (1 << 3) != 0,
        params: params_at.map_or([WHOLE; 2], |at| mask_params(data, at)),
    })
}

/// One channel's stored bytes: its id, its compression (None when the
/// stored length was 0), and the bytes after the compression field.
struct Channel<'a> {
    id: i16,
    compression: Option<u16>,
    data: &'a [u8],
}

struct Layer<'a> {
    rect: Rect,
    channels: Vec<Channel<'a>>,
    blend_key: [u8; 4],
    opacity: u8,
    flags: u8,
    mask: Option<MaskInfo>,
    /// Section-divider type (1 open folder, 2 closed folder, 3 bounding
    /// divider), when the layer carries an `lsct`/`lsdk` block.
    section: Option<u32>,
    /// The section divider's own blend key, when its block carries one
    /// (`8BIM` signature + key after the type).
    section_blend_key: Option<[u8; 4]>,
    /// The layer shows only inside the one below it.
    clipped: bool,
    /// The layers clipped to it blend with it before it blends with what is
    /// below (the `clbl` block; Photoshop's default).
    clips_as_group: bool,
    /// What an adjustment layer does, or the name of one that is not read.
    adjust: Option<Result<PsdAdjust, String>>,
    /// The Blend If ranges, as stored.
    ranges: &'a [u8],
    /// Every tagged block.
    tags: Vec<([u8; 4], &'a [u8])>,
}

impl Layer<'_> {
    fn channel(&self, id: i16) -> Option<&Channel<'_>> {
        self.channels.iter().find(|c| c.id == id)
    }

    fn hidden(&self) -> bool {
        self.flags & FLAG_HIDDEN != 0
    }

    /// The channel holding the user mask that applies: the real mask (-3)
    /// else -2, none when the mask record disables it.
    fn mask_channel(&self) -> Option<i16> {
        if self.mask.is_some_and(|m| m.disabled) {
            return None;
        }
        [CHANNEL_REAL_USER_MASK, CHANNEL_USER_MASK]
            .into_iter()
            .find(|&id| self.channel(id).is_some())
    }

    fn vector_block(&self) -> Option<&[u8]> {
        tag(&self.tags, b"vmsk").or_else(|| tag(&self.tags, b"vsms"))
    }

    /// The user mask beside a vector mask that is drawn from its path: not
    /// the channel that is the path's own rendering.
    fn tree_mask_channel(&self) -> Option<i16> {
        let rendering = self.vector_block().is_some() && self.mask.is_some_and(|m| m.rendered);
        self.mask_channel()
            .filter(|&id| !(rendering && id == CHANNEL_USER_MASK))
    }

    /// The block of a fill layer, by its key.
    fn fill_block(&self) -> Option<([u8; 4], &[u8])> {
        [*b"SoCo", *b"GdFl", *b"PtFl"]
            .into_iter()
            .find_map(|key| Some((key, tag(&self.tags, &key)?)))
    }

    /// The rectangle a channel's pixels cover: the layer rectangle for
    /// colour and transparency channels, the mask record's rectangle for a
    /// user mask (the real mask's rectangle for channel -3).
    fn channel_rect(&self, id: i16) -> Rect {
        match (id, self.mask) {
            (CHANNEL_USER_MASK, Some(m)) => m.rect,
            (CHANNEL_REAL_USER_MASK, Some(m)) => m.real_rect.unwrap_or(m.rect),
            _ => self.rect,
        }
    }
}

/// Read a Pascal string padded so its total field (length byte + bytes) is
/// a multiple of `align`; the bytes themselves are skipped, not kept.
fn skip_pascal(r: &mut Reader<'_>, align: usize, what: &str) -> Result<(), PixlError> {
    let n = r.u8(what)? as usize;
    r.skip(n, what)?;
    let total = 1 + n;
    let pad = (align - total % align) % align;
    r.skip(pad, what)
}

fn parse_layers<'a>(
    section: &'a [u8],
    is_psb: bool,
    cap: Cap<'_>,
) -> Result<Vec<Layer<'a>>, PixlError> {
    let Some(info) = layer_info(section, is_psb)? else {
        return Ok(Vec::new());
    };
    let mut info = Reader::new(info);
    let count = info.i16("the layer count")?;
    let n = count.unsigned_abs() as usize;
    if n > MAX_LAYERS {
        return Err(err(format!(
            "the file declares {n} layers, past the {MAX_LAYERS} layer limit — split the document"
        )));
    }

    // Records first; their channel data follows all of them.
    let mut layers: Vec<Layer<'a>> = Vec::with_capacity(n);
    let mut channel_lens: Vec<Vec<(i16, usize)>> = Vec::with_capacity(n);
    for _ in 0..n {
        let rect = Rect::read(&mut info)?;
        let (lw, lh) = rect.size(if is_psb {
            MAX_DIMENSION_PSB
        } else {
            MAX_DIMENSION
        })?;
        cap.check(lw as u64, lh as u64)?;
        let nch = info.u16("a layer's channel count")?;
        if nch > 64 {
            return Err(err(format!(
                "a layer declares {nch} channels: at most 64 are stored in a layer record"
            )));
        }
        let mut entries: Vec<(i16, usize)> = Vec::with_capacity(usize::from(nch));
        for _ in 0..nch {
            let id = info.i16("a layer channel id")?;
            // Channel lengths widen in PSB (craft-psd `layer.rs`:
            // `r.len_field(version.is_psb())` per channel entry).
            let len = info.len_field(is_psb, "a layer channel length")?;
            entries.push((id, len));
        }
        let sig = info.array4("a layer blend signature")?;
        if &sig != b"8BIM" {
            return Err(err(format!(
                "bad layer blend signature {:?}: expected \"8BIM\"",
                String::from_utf8_lossy(&sig)
            )));
        }
        let blend_key = info.array4("a layer blend key")?;
        let opacity = info.u8("a layer opacity")?;
        let clipping = info.u8("a layer clipping byte")?;
        let flags = info.u8("a layer flags byte")?;
        let _filler = info.u8("a layer filler byte")?;

        let extra_len = info.u32("a layer's extra-data length")? as usize;
        let mut extra = info.sub(extra_len, "a layer's extra data")?;
        let mask_len = extra.u32("a layer-mask length")? as usize;
        let mask_data = extra.bytes(mask_len, "a layer-mask record")?;
        let mask = parse_mask(mask_data);
        let ranges_len = extra.u32("a layer's blending-ranges length")? as usize;
        let ranges = extra.bytes(ranges_len, "a layer's blending ranges")?;
        skip_pascal(&mut extra, 4, "a layer name")?;

        // Tagged blocks to the end of the extra data: a section divider and
        // an adjustment are read here, the rest kept for the layer tree
        // (signature, key, length, data padded to an even length).
        let mut section_type = None;
        let mut section_blend_key = None;
        let mut adjust = None;
        let mut clips_as_group = true;
        let mut tags = Vec::new();
        while extra.remaining() >= 12 {
            let bsig = extra.array4("a tagged block signature")?;
            if &bsig != b"8BIM" && &bsig != b"8B64" {
                break;
            }
            let key = extra.array4("a tagged block key")?;
            let blen = extra.len_field(uses_long_block(is_psb, &key), "a tagged block length")?;
            let bdata = extra.bytes(blen, "a tagged block's data")?;
            if &key == b"clbl" {
                clips_as_group = bdata.first() != Some(&0);
            }
            tags.push((key, bdata));
            if adjust.is_none() {
                adjust = psd_adjust::read(&key, bdata)?;
            }
            if (&key == b"lsct" || &key == b"lsdk") && section_type.is_none() && bdata.len() >= 4 {
                section_type = Some(u32::from_be_bytes([bdata[0], bdata[1], bdata[2], bdata[3]]));
                if bdata.len() >= 12 && &bdata[4..8] == b"8BIM" {
                    section_blend_key = Some([bdata[8], bdata[9], bdata[10], bdata[11]]);
                }
            }
            if blen % 2 == 1 && extra.remaining() > 0 {
                extra.skip(1, "a tagged block pad byte")?;
            }
        }

        channel_lens.push(entries);
        layers.push(Layer {
            rect,
            channels: Vec::new(),
            blend_key,
            opacity,
            flags,
            mask,
            section: section_type,
            section_blend_key,
            clipped: clipping != 0,
            clips_as_group,
            adjust,
            ranges,
            tags,
        });
    }

    // Channel image data, in record order: compression, then the bytes.
    for (layer, entries) in layers.iter_mut().zip(channel_lens.iter()) {
        let mut channels = Vec::with_capacity(entries.len());
        for &(id, len) in entries {
            if len == 0 {
                channels.push(Channel {
                    id,
                    compression: None,
                    data: &[],
                });
                continue;
            }
            if len == 1 {
                return Err(err(format!(
                    "channel {id} of a layer declares length 1: a stored channel carries at least its 2-byte compression field"
                )));
            }
            let compression = info.u16("a layer channel's compression")?;
            let data = info.bytes(len - 2, "a layer channel's data")?;
            channels.push(Channel {
                id,
                compression: Some(compression),
                data,
            });
        }
        layer.channels = channels;
        // A mask's plane is decoded in full over its own rectangle.
        if let Some(id) = layer.mask_channel() {
            let (mw, mh) = layer.channel_rect(id).size(if is_psb {
                MAX_DIMENSION_PSB
            } else {
                MAX_DIMENSION
            })?;
            cap.check(mw as u64, mh as u64)?;
        }
    }
    Ok(layers)
}

// ── Channel codecs ────────────────────────────────────────────────────────────

fn plane_len(width: usize, height: usize, planes: usize) -> Result<usize, PixlError> {
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(planes))
        .ok_or_else(|| err("a channel plane's size overflows memory"))
}

/// Decode planar data (`planes` × `height` × `width` samples of `bytes`
/// bytes) under a PSD compression, native-endian out. RLE counts are
/// `planes * height` entries at the front of
/// `data` — u16 per row for PSD (version 1), u32 for PSB (craft-psd
/// `PlaneLayout::count_size`: `if version.is_psb() { 4 } else { 2 }`);
/// ZIP is a single zlib stream over all planes.
pub(super) fn decode_planes(
    compression: u16,
    data: &[u8],
    planes: usize,
    width: usize,
    height: usize,
    bytes: usize,
    is_psb: bool,
) -> Result<Vec<u8>, PixlError> {
    let row_bytes = plane_len(width, bytes, 1)?;
    let total = plane_len(row_bytes, height, planes)?;
    let mut out = match compression {
        0 => {
            if data.len() < total {
                return Err(err(format!(
                    "uncompressed channel data is truncated: {total} bytes are needed, {} remain",
                    data.len()
                )));
            }
            data[..total].to_vec()
        }
        1 => {
            let rows = planes
                .checked_mul(height)
                .ok_or_else(|| err("a channel plane's row count overflows memory"))?;
            let count_size = if is_psb { 4 } else { 2 };
            let table = rows
                .checked_mul(count_size)
                .ok_or_else(|| err("an RLE row-count table overflows memory"))?;
            if data.len() < table {
                return Err(err(format!(
                    "RLE data is truncated before its row-count table: {rows} rows need {table} bytes, {} remain",
                    data.len()
                )));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(total)
                .map_err(|_| err("not enough memory for the decoded channel data"))?;
            let mut payload = &data[table..];
            for row in 0..rows {
                let at = row * count_size;
                let count = if is_psb {
                    u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
                        as usize
                } else {
                    u16::from_be_bytes([data[at], data[at + 1]]) as usize
                };
                let row_data = payload.get(..count).ok_or_else(|| {
                    err(format!(
                        "RLE data is truncated in row {row}: it declares {count} bytes, {} remain",
                        payload.len()
                    ))
                })?;
                decode_packbits_row(row_data, row_bytes, &mut out)?;
                payload = &payload[count..];
            }
            out
        }
        2 | 3 => {
            let mut out = Vec::new();
            let mut limited = flate2::read::ZlibDecoder::new(data)
                .take(u64::try_from(total).unwrap_or(u64::MAX).saturating_add(1));
            limited
                .read_to_end(&mut out)
                .map_err(|e| err(format!("ZIP data does not inflate: {e}")))?;
            if out.len() < total {
                return Err(err(format!(
                    "ZIP data inflates to {} bytes, but the declared planes need {total}",
                    out.len()
                )));
            }
            if out.len() > total {
                return Err(err(format!(
                    "ZIP data inflates past the declared {total} bytes"
                )));
            }
            if compression == 3 {
                unpredict(&mut out, row_bytes, bytes);
            }
            out
        }
        other => {
            return Err(err(format!(
                "unsupported compression {other}: PIXL reads 0 (raw), 1 (RLE), 2 (ZIP) and 3 (ZIP with prediction)"
            )));
        }
    };
    match bytes {
        2 => {
            for w in out.as_chunks_mut::<2>().0 {
                *w = u16::from_be_bytes(*w).to_ne_bytes();
            }
        }
        4 => {
            for w in out.as_chunks_mut::<4>().0 {
                *w = u32::from_be_bytes(*w).to_ne_bytes();
            }
        }
        _ => {}
    }
    Ok(out)
}

/// One PackBits row decoded to exactly `width` bytes appended to `out`.
/// Strict: a packet that truncates or overflows the row is an error.
fn decode_packbits_row(src: &[u8], width: usize, out: &mut Vec<u8>) -> Result<(), PixlError> {
    let start = out.len();
    let mut i = 0usize;
    while out.len() - start < width {
        let &h = src
            .get(i)
            .ok_or_else(|| err("PackBits RLE row ended early"))?;
        i += 1;
        let h = h as i8;
        if h >= 0 {
            let len = h as usize + 1;
            let lit = src
                .get(i..i + len)
                .ok_or_else(|| err("PackBits RLE literal packet is truncated"))?;
            if out.len() - start + len > width {
                return Err(err("PackBits RLE literal packet overflows its row"));
            }
            out.extend_from_slice(lit);
            i += len;
        } else if h != -128 {
            let len = (1 - h as isize) as usize;
            let &b = src
                .get(i)
                .ok_or_else(|| err("PackBits RLE run packet is truncated"))?;
            i += 1;
            if out.len() - start + len > width {
                return Err(err("PackBits RLE run packet overflows its row"));
            }
            out.extend(std::iter::repeat_n(b, len));
        }
        // -128 is the no-op packet.
    }
    Ok(())
}

/// Reverse horizontal prediction row by row, the samples still big-endian
/// (craft-psd's `unpredict`): at 16 bits each word accumulates the one
/// before, else each byte does; a 32-bit row is then stored as its floats'
/// first bytes, then their second, and so on.
fn unpredict(data: &mut [u8], row_bytes: usize, bytes: usize) {
    if row_bytes == 0 {
        return;
    }
    for row in data.chunks_exact_mut(row_bytes) {
        if bytes == 2 {
            let mut sum = 0u16;
            for w in row.as_chunks_mut::<2>().0 {
                sum = sum.wrapping_add(u16::from_be_bytes(*w));
                *w = sum.to_be_bytes();
            }
            continue;
        }
        for i in 1..row.len() {
            row[i] = row[i].wrapping_add(row[i - 1]);
        }
        if bytes == 4 {
            let planes = row.to_vec();
            let n = row.len() / 4;
            for (i, w) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *w = [0, 1, 2, 3].map(|k| planes[k * n + i]);
            }
        }
    }
}

/// Sample `i` of native-endian `data`, `1.0` full scale.
fn sample(data: &[u8], i: usize, depth: Depth) -> f32 {
    match depth {
        Depth::Eight => f32::from(data[i]) / 255.0,
        Depth::Sixteen => f32::from(u16::from_ne_bytes([data[2 * i], data[2 * i + 1]])) / 65535.0,
        Depth::F32 => f32::from_ne_bytes([
            data[4 * i],
            data[4 * i + 1],
            data[4 * i + 2],
            data[4 * i + 3],
        ]),
    }
}

/// `n` samples at full scale.
fn full(depth: Depth, n: usize) -> Vec<u8> {
    match depth {
        Depth::Eight | Depth::Sixteen => vec![255; n * depth.bytes()],
        Depth::F32 => 1.0f32.to_ne_bytes().repeat(n),
    }
}

// ── Compositing ───────────────────────────────────────────────────────────────

/// The W3C source-over-with-blend formula (PhotoCraft's `composite`):
/// `αo = αs + αb(1−αs)`, `αo·Co = (1−αs)·αb·Cb + (1−αb)·αs·Cs + αs·αb·B(Cb,Cs)`,
/// with `αs` the effective source alpha (layer alpha × opacity × mask)
/// and the blend `B` in sRGB `0..=1` space. Dissolve selects per pixel:
/// a pixel whose `dissolve_fraction` is below `αs` takes the source fully
/// (alpha 1), the rest keep the backdrop (PhotoCraft's dissolve, Pixl's
/// noise). The result is held in `0..=1` for the next layer.
fn over(
    mode: BlendMode,
    backdrop: [f32; 4],
    source_rgb: [f32; 3],
    alpha_s: f32,
    global_pixel: u64,
) -> [f32; 4] {
    if alpha_s <= 0.0 {
        return backdrop;
    }
    if mode == BlendMode::Dissolve {
        return if dissolve_fraction(global_pixel) < alpha_s {
            [source_rgb[0], source_rgb[1], source_rgb[2], 1.0]
        } else {
            backdrop
        };
    }
    let ab = backdrop[3].clamp(0.0, 1.0);
    let blended = mode.apply_rgb(
        [
            backdrop[0].clamp(0.0, 1.0),
            backdrop[1].clamp(0.0, 1.0),
            backdrop[2].clamp(0.0, 1.0),
        ],
        source_rgb,
    );
    let ao = alpha_s + ab * (1.0 - alpha_s);
    if ao <= 0.0 {
        return [0.0; 4];
    }
    let mut out = [0.0f32; 4];
    for i in 0..3 {
        let premul = (1.0 - alpha_s) * ab * backdrop[i]
            + (1.0 - ab) * alpha_s * source_rgb[i]
            + alpha_s * ab * blended[i];
        out[i] = (premul / ao).clamp(0.0, 1.0);
    }
    out[3] = ao.clamp(0.0, 1.0);
    out
}

fn blend_mode_of(layer: &Layer<'_>) -> Result<BlendMode, PixlError> {
    BlendMode::from_psd_key(layer.blend_key).ok_or_else(|| {
        err(format!(
            "unknown layer blend key {:?}: PIXL reads the Photoshop blend keys it names (norm, mul , diss, …)",
            String::from_utf8_lossy(&layer.blend_key)
        ))
    })
}

/// A layer record's blend for a group folder, where `pass` (Pass Through)
/// has no Pixl `BlendMode`: it closes as Normal. True pass-through (the
/// children blending into the backdrop below the group) is the tree's
/// [`PsdGroupKind`].
fn folder_blend(layer: &Layer<'_>) -> Result<BlendMode, PixlError> {
    if &layer.blend_key == b"pass" {
        return Ok(BlendMode::Normal);
    }
    blend_mode_of(layer)
}

/// Decode one layer channel plane, or `None` when the layer does not carry
/// the channel. A stored length of 0 with a non-empty rectangle is damage
/// (craft-psd refuses it the same way).
fn channel_plane(
    layer: &Layer<'_>,
    id: i16,
    header: &Header,
) -> Result<Option<Vec<u8>>, PixlError> {
    let Some(ch) = layer.channel(id) else {
        return Ok(None);
    };
    let (w, h) = layer.channel_rect(id).size(header.max_dimension())?;
    let Some(compression) = ch.compression else {
        if w == 0 || h == 0 {
            return Ok(Some(Vec::new()));
        }
        return Err(err(format!(
            "channel {id} declares no data but its rectangle is {w}x{h}"
        )));
    };
    let bytes = header.depth.bytes();
    Ok(Some(decode_planes(
        compression,
        ch.data,
        1,
        w,
        h,
        bytes,
        header.is_psb,
    )?))
}

/// A layer's user mask: its plane, the rectangle the plane covers and the
/// coverage outside it. `None` when the layer has no mask or its record
/// disables it.
struct LayerMask {
    plane: Vec<u8>,
    depth: Depth,
    rect: Rect,
    default: u8,
}

impl LayerMask {
    /// The mask in channel `id`: -3 (the real mask) or -2.
    fn read(
        layer: &Layer<'_>,
        id: Option<i16>,
        header: &Header,
    ) -> Result<Option<LayerMask>, PixlError> {
        let Some(id) = id else {
            return Ok(None);
        };
        let Some(plane) = channel_plane(layer, id, header)? else {
            return Ok(None);
        };
        let default = match (id, layer.mask) {
            (CHANNEL_REAL_USER_MASK, Some(m)) => m.real_background.unwrap_or(m.default_colour),
            (_, Some(m)) => m.default_colour,
            (_, None) => 0,
        };
        Ok(Some(LayerMask {
            plane,
            depth: header.depth,
            rect: layer.channel_rect(id),
            default,
        }))
    }

    /// Coverage `0..=1` at document pixel `(x, y)`.
    fn at(&self, x: i32, y: i32, max_dimension: u32) -> Result<f32, PixlError> {
        let r = self.rect;
        let inside = x >= r.left && x < r.right && y >= r.top && y < r.bottom;
        if !inside {
            return Ok(f32::from(self.default) / 255.0);
        }
        let (mw, _) = r.size(max_dimension)?;
        let at = (y - r.top) as usize * mw + (x - r.left) as usize;
        Ok(sample(&self.plane, at, self.depth))
    }
}

/// A layer's colour planes and straight alpha, each `lw * lh` samples. A
/// missing colour channel is 0 (no ink for CMYK), a missing alpha opaque;
/// some writers store the alpha under the first extra channel id instead
/// of -1.
fn layer_planes(
    layer: &Layer<'_>,
    header: &Header,
    lw: usize,
    lh: usize,
) -> Result<(Vec<Vec<u8>>, Vec<u8>), PixlError> {
    let mut colour: Vec<Vec<u8>> = Vec::with_capacity(header.colour_channels);
    for id in 0..header.colour_channels as i16 {
        colour.push(
            channel_plane(layer, id, header)?.unwrap_or_else(|| match header.mode {
                Mode::Cmyk => full(header.depth, lw * lh),
                Mode::Grey | Mode::Rgb | Mode::Lab => {
                    vec![0u8; lw * lh * header.depth.bytes()]
                }
            }),
        );
    }
    let alpha = match channel_plane(layer, CHANNEL_TRANSPARENCY, header)? {
        Some(plane) => plane,
        None => channel_plane(layer, header.colour_channels as i16, header)?
            .unwrap_or_else(|| full(header.depth, lw * lh)),
    };
    Ok((colour, alpha))
}

/// How one layer picture is laid down.
#[derive(Clone, Copy)]
struct Lay {
    mode: BlendMode,
    /// `0..=1`.
    opacity: f32,
    /// Whether the record's own mask applies.
    masked: bool,
}

impl Lay {
    /// The picture as it is: what a clipping base shows its clipped layers.
    const PLAIN: Lay = Lay {
        mode: BlendMode::Normal,
        opacity: 1.0,
        masked: false,
    };

    fn of(layer: &Layer<'_>, mode: BlendMode) -> Lay {
        Lay {
            mode,
            opacity: f32::from(layer.opacity) / 255.0,
            masked: true,
        }
    }
}

/// Composite one ordinary layer onto `canvas` (straight-alpha f32 RGBA,
/// canvas-sized). Pixels outside the canvas are clipped; the mask, when
/// the layer carries one and it is not disabled, scales the alpha inside
/// its rectangle and takes the mask record's default colour outside it.
fn composite_layer(
    canvas: &mut [f32],
    head: &Head<'_>,
    layer: &Layer<'_>,
    lay: Lay,
) -> Result<(), PixlError> {
    let header = &head.header;
    let (width, height) = (header.width, header.height);
    let (colour_channels, max_dimension) = (header.colour_channels, header.max_dimension());
    let (lw, lh) = layer.rect.size(max_dimension)?;
    if lw == 0 || lh == 0 {
        return Ok(());
    }
    let w = width as usize;
    let (colour, alpha) = layer_planes(layer, header, lw, lh)?;
    let mask = if lay.masked {
        LayerMask::read(layer, layer.mask_channel(), header)?
    } else {
        None
    };

    let x0 = layer.rect.left.max(0);
    let y0 = layer.rect.top.max(0);
    let x1 = layer.rect.right.min(width as i32);
    let y1 = layer.rect.bottom.min(height as i32);
    if x1 <= x0 || y1 <= y0 {
        return Ok(());
    }
    for y in y0..y1 {
        for x in x0..x1 {
            let lx = (x - layer.rect.left) as usize;
            let ly = (y - layer.rect.top) as usize;
            let lp = ly * lw + lx;
            let src = |id: usize| f32::from(colour[id][lp]) / 255.0;
            let source_rgb = if colour_channels == 1 {
                let g = src(0);
                [g, g, g]
            } else {
                [src(0), src(1), src(2)]
            };
            let mut alpha_s = f32::from(alpha[lp]) / 255.0 * lay.opacity;
            if let Some(m) = &mask {
                alpha_s *= m.at(x, y, max_dimension)?;
            }
            let gp = y as usize * w + x as usize;
            let backdrop = [
                canvas[gp * 4],
                canvas[gp * 4 + 1],
                canvas[gp * 4 + 2],
                canvas[gp * 4 + 3],
            ];
            let out = over(lay.mode, backdrop, source_rgb, alpha_s, gp as u64);
            canvas[gp * 4..gp * 4 + 4].copy_from_slice(&out);
        }
    }
    Ok(())
}

fn new_canvas(width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
    let n = plane_len(width as usize, height as usize, 4)
        .map_err(|_| err("the canvas size overflows memory"))?;
    let mut canvas = Vec::new();
    canvas
        .try_reserve_exact(n)
        .map_err(|_| err("not enough memory for the composited canvas"))?;
    canvas.resize(n, 0.0);
    Ok(canvas)
}

// ── The layer tree's shape ───────────────────────────────────────────────────

/// One visible entry of the layer records, by index: what both readers walk,
/// so they cannot disagree on what is hidden, clipped or grouped.
enum TreeNode {
    Layer(usize),
    Adjustment(usize),
    Group {
        /// The folder record.
        folder: usize,
        kind: PsdGroupKind,
        children: Vec<TreeEntry>,
    },
}

struct TreeEntry {
    node: TreeNode,
    /// What shows only inside a layer or a group, bottom first.
    clipped: Vec<TreeNode>,
}

struct Tree {
    /// Bottom first.
    entries: Vec<TreeEntry>,
    notes: Vec<String>,
    /// The first visible layer whose only content is an adjustment or fill
    /// that is not read.
    unread: Option<(usize, String)>,
}

/// What a clipped layer is clipped to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Base {
    /// A layer or a group that is left out.
    Left,
    /// The last entry of the level.
    Last,
    /// An adjustment, which has no shape of its own.
    Adjustment,
}

/// A group being read, or the document.
struct Level {
    entries: Vec<TreeEntry>,
    base: Base,
}

fn tree_leaf(
    layer: &Layer<'_>,
    index: usize,
    max_dimension: u32,
    tree: &mut Tree,
) -> Result<Option<TreeNode>, PixlError> {
    if layer.hidden() {
        tree.notes
            .push(format!("layer {index} is hidden: left out"));
        return Ok(None);
    }
    let (lw, lh) = layer.rect.size(max_dimension)?;
    match &layer.adjust {
        Some(Ok(_)) => {
            blend_mode_of(layer)?;
            return Ok(Some(TreeNode::Adjustment(index)));
        }
        // A fill layer is made from its settings by the layer tree; the flat
        // composite needs pixels.
        Some(Err(name)) if (lw == 0 || lh == 0) && layer.fill_block().is_some() => {
            blend_mode_of(layer)?;
            tree.unread.get_or_insert((index, name.clone()));
            return Ok(Some(TreeNode::Layer(index)));
        }
        // One that keeps its pixels beside its settings is drawn from them.
        Some(Err(name)) if lw == 0 || lh == 0 => {
            tree.notes.push(format!(
                "layer {index} is {name}, which is not read: left out"
            ));
            tree.unread.get_or_insert((index, name.clone()));
            return Ok(None);
        }
        Some(Err(_)) | None => {}
    }
    if lw == 0 || lh == 0 {
        tree.notes
            .push(format!("layer {index} has no pixels: left out"));
        return Ok(None);
    }
    blend_mode_of(layer)?;
    Ok(Some(TreeNode::Layer(index)))
}

/// Read the records as their tree. Layer records are stored bottom to top: a
/// bounding divider opens a group, its folder record closes it and carries the
/// group's blend, opacity and mask. A hidden folder leaves out all it holds.
fn layer_tree(layers: &[Layer<'_>], max_dimension: u32) -> Result<Tree, PixlError> {
    let mut tree = Tree {
        entries: Vec::new(),
        notes: Vec::new(),
        unread: None,
    };
    let level = || Level {
        entries: Vec::new(),
        base: Base::Left,
    };
    let mut stack = vec![level()];
    // The bounding dividers of hidden folders: everything up to the folder
    // record is left out (their adjustments and fills do not count).
    let mut hidden: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut open: Vec<usize> = Vec::new();
    for (i, layer) in layers.iter().enumerate() {
        match layer.section {
            Some(SECTION_BOUNDING) => open.push(i),
            Some(SECTION_OPEN_FOLDER | SECTION_CLOSED_FOLDER) => {
                if let Some(b) = open.pop()
                    && layer.hidden()
                {
                    hidden.insert(b, i);
                }
            }
            _ => {}
        }
    }
    let mut skip_to = None;
    for (index, layer) in layers.iter().enumerate() {
        if let Some(folder) = skip_to {
            if index < folder {
                continue;
            }
            skip_to = None;
        } else if let Some(&folder) = hidden.get(&index) {
            tree.notes.push(format!(
                "group at layer {folder} is hidden: left out with its layers"
            ));
            if let Some(top) = stack.last_mut().filter(|_| !layers[folder].clipped) {
                top.base = Base::Left;
            }
            skip_to = Some(folder + 1);
            continue;
        }
        let divides = matches!(
            layer.section,
            Some(SECTION_BOUNDING | SECTION_OPEN_FOLDER | SECTION_CLOSED_FOLDER)
        );
        let base = stack.last().map_or(Base::Left, |l| l.base);
        if layer.clipped && base == Base::Left && !divides {
            tree.notes.push(format!(
                "layer {index} is clipped to one that is left out: left out with it"
            ));
            continue;
        }
        let node = match layer.section {
            Some(SECTION_BOUNDING) => {
                if stack.len() > MAX_GROUP_DEPTH {
                    return Err(PixlError::invalid(
                        "data",
                        format!("the file's groups nest past {MAX_GROUP_DEPTH} levels"),
                    ));
                }
                stack.push(level());
                continue;
            }
            Some(SECTION_OPEN_FOLDER | SECTION_CLOSED_FOLDER) => {
                // A hidden folder that reaches here was never opened.
                let Some(inside) = (stack.len() > 1).then(|| stack.pop()).flatten() else {
                    tree.notes.push(format!(
                        "layer {index} closes a group that was never opened: left out"
                    ));
                    continue;
                };
                let pass = &layer.blend_key == b"pass"
                    || layer
                        .section_blend_key
                        .as_ref()
                        .is_some_and(|k| k == b"pass");
                folder_blend(layer)?;
                Some(TreeNode::Group {
                    folder: index,
                    kind: if pass {
                        PsdGroupKind::PassThrough
                    } else {
                        PsdGroupKind::Isolated
                    },
                    children: inside.entries,
                })
            }
            _ => tree_leaf(layer, index, max_dimension, &mut tree)?,
        };
        let Some(top) = stack.last_mut() else {
            continue;
        };
        let Some(node) = node else {
            if !layer.clipped {
                top.base = Base::Left;
            }
            continue;
        };
        let on = if layer.clipped { Some(top.base) } else { None };
        match (on, top.entries.last_mut()) {
            (Some(Base::Last), Some(below)) => below.clipped.push(node),
            (Some(Base::Left), _) => tree.notes.push(format!(
                "group at layer {index} is clipped to one that is left out: left out with it"
            )),
            (on, _) => {
                if on.is_some() {
                    tree.notes.push(format!(
                        "layer {index} is clipped to an adjustment: placed unclipped"
                    ));
                } else {
                    top.base = match node {
                        TreeNode::Adjustment(_) => Base::Adjustment,
                        TreeNode::Layer(_) | TreeNode::Group { .. } => Base::Last,
                    };
                    if !layer.clips_as_group {
                        tree.notes.push(format!(
                            "layer {index} states that what is clipped to it blends with what is below it: it blends with the layer first"
                        ));
                    }
                }
                top.entries.push(TreeEntry {
                    node,
                    clipped: Vec::new(),
                });
            }
        }
    }
    // Dividers no folder closed: their layers join the group below.
    while stack.len() > 1 {
        if let Some(open) = stack.pop() {
            tree.notes.push(
                "a group was never closed: its layers are placed in the group below".to_string(),
            );
            if let Some(top) = stack.last_mut() {
                top.entries.extend(open.entries);
            }
        }
    }
    tree.entries = stack.pop().map(|l| l.entries).unwrap_or_default();
    Ok(tree)
}

// ── The flat composite ───────────────────────────────────────────────────────

/// The flat decode's walk of the tree: one layer's pixels held at a time,
/// and one canvas for every level that needs its own.
struct Flat<'a> {
    head: &'a Head<'a>,
    layers: &'a [Layer<'a>],
    cap: Cap<'a>,
    /// Canvases alive now.
    canvases: u64,
}

impl Flat<'_> {
    fn canvas(&mut self) -> Result<Vec<f32>, PixlError> {
        let (w, h) = (self.head.header.width, self.head.header.height);
        self.canvases += 1;
        self.cap
            .check_together(u64::from(w), u64::from(h), self.canvases)?;
        new_canvas(w, h)
    }

    /// `src` (a canvas) over `canvas` with the record's blend, opacity and mask.
    fn merge(
        &self,
        canvas: &mut [f32],
        src: &[f32],
        layer: &Layer<'_>,
        mode: BlendMode,
    ) -> Result<(), PixlError> {
        let header = &self.head.header;
        let mask = LayerMask::read(layer, layer.mask_channel(), header)?;
        let opacity = f32::from(layer.opacity) / 255.0;
        let w = header.width as usize;
        for (gp, (px, s)) in canvas
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<4>().0)
            .enumerate()
        {
            let mut a = s[3] * opacity;
            if let Some(m) = &mask {
                a *= m.at((gp % w) as i32, (gp / w) as i32, header.max_dimension())?;
            }
            let out = over(
                mode,
                [px[0], px[1], px[2], px[3]],
                [s[0], s[1], s[2]],
                a,
                gp as u64,
            );
            px.copy_from_slice(&out);
        }
        Ok(())
    }

    /// A pass-through group with opacity or a mask: the premultiplied mix of
    /// the backdrop before it and the result, by opacity × mask.
    fn mix(&self, before: &[f32], after: &mut [f32], folder: &Layer<'_>) -> Result<(), PixlError> {
        let header = &self.head.header;
        let mask = LayerMask::read(folder, folder.mask_channel(), header)?;
        let opacity = f32::from(folder.opacity) / 255.0;
        let w = header.width as usize;
        for (gp, (b, a)) in before
            .as_chunks::<4>()
            .0
            .iter()
            .zip(after.as_chunks_mut::<4>().0)
            .enumerate()
        {
            let mut t = opacity;
            if let Some(m) = &mask {
                t *= m.at((gp % w) as i32, (gp / w) as i32, header.max_dimension())?;
            }
            let alpha = b[3] + t * (a[3] - b[3]);
            for i in 0..3 {
                a[i] = if alpha > 0.0 {
                    (((1.0 - t) * b[3] * b[i] + t * a[3] * a[i]) / alpha).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
            a[3] = alpha;
        }
        Ok(())
    }

    fn draw(&mut self, canvas: &mut [f32], entries: &[TreeEntry]) -> Result<(), PixlError> {
        for entry in entries {
            self.node(canvas, &entry.node, &entry.clipped)?;
        }
        Ok(())
    }

    /// The node's own picture, unblended, into an empty `canvas`.
    fn picture(&mut self, canvas: &mut [f32], node: &TreeNode) -> Result<(), PixlError> {
        match node {
            TreeNode::Layer(i) => composite_layer(canvas, self.head, &self.layers[*i], Lay::PLAIN),
            TreeNode::Group { children, .. } => self.draw(canvas, children),
            TreeNode::Adjustment(i) => Err(adjustment_refused(*i)),
        }
    }

    fn node(
        &mut self,
        canvas: &mut [f32],
        node: &TreeNode,
        clipped: &[TreeNode],
    ) -> Result<(), PixlError> {
        let layers = self.layers;
        let (at, mode) = match node {
            TreeNode::Adjustment(i) => return Err(adjustment_refused(*i)),
            TreeNode::Layer(i) => {
                let mode = blend_mode_of(&layers[*i])?;
                if clipped.is_empty() {
                    return composite_layer(
                        canvas,
                        self.head,
                        &layers[*i],
                        Lay::of(&layers[*i], mode),
                    );
                }
                (*i, mode)
            }
            TreeNode::Group {
                folder,
                kind,
                children,
            } => {
                let layer = &layers[*folder];
                if children.is_empty() && clipped.is_empty() {
                    return Ok(());
                }
                if *kind == PsdGroupKind::PassThrough && clipped.is_empty() {
                    if layer.opacity == 255 && layer.mask_channel().is_none() {
                        return self.draw(canvas, children);
                    }
                    let mut before = self.canvas()?;
                    before.copy_from_slice(canvas);
                    self.draw(canvas, children)?;
                    self.mix(&before, canvas, layer)?;
                    self.canvases -= 1;
                    return Ok(());
                }
                (*folder, folder_blend(layer)?)
            }
        };
        let mut own = self.canvas()?;
        self.picture(&mut own, node)?;
        if !clipped.is_empty() {
            // Drawn on it made opaque, then it takes its alpha back.
            let shape: Vec<f32> = own.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
            for px in own.as_chunks_mut::<4>().0 {
                px[3] = 1.0;
            }
            for above in clipped {
                self.node(&mut own, above, &[])?;
            }
            for (px, a) in own.as_chunks_mut::<4>().0.iter_mut().zip(shape) {
                px[3] = a;
            }
        }
        self.merge(canvas, &own, &layers[at], mode)?;
        self.canvases -= 1;
        Ok(())
    }
}

fn adjustment_refused(index: usize) -> PixlError {
    PixlError::unsupported(
        "psd adjustment layer",
        format!(
            "layer {index} is an adjustment, which the flat PSD decode does not apply: read the file's layers with graph_from_psd"
        ),
    )
}

/// The layered file as one picture, interleaved (see [`layered_channels`]).
fn composite_layers(
    head: &Head<'_>,
    layers: &[Layer<'_>],
    cap: Cap<'_>,
) -> Result<Vec<u8>, PixlError> {
    let tree = layer_tree(layers, head.header.max_dimension())?;
    if let Some((index, name)) = tree.unread {
        return Err(PixlError::unsupported(
            "psd adjustment layer",
            format!("layer {index} is {name}, which PIXL does not apply: rasterise it"),
        ));
    }
    let mut flat = Flat {
        head,
        layers,
        cap,
        canvases: 0,
    };
    let mut root = flat.canvas()?;
    flat.draw(&mut root, &tree.entries)?;
    let grey = head.header.colour_channels == 1;
    let channels = usize::from(layered_channels(head.header.colour_channels));
    let mut out = Vec::with_capacity(root.len() / 4 * channels);
    for px in root.as_chunks::<4>().0 {
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        if grey {
            out.extend([byte(px[0]), byte(px[3])]);
        } else {
            out.extend(px.iter().map(|&v| byte(v)));
        }
    }
    Ok(out)
}

/// How the stored samples become a picture's.
enum Space {
    /// As stored, beside the file's profile.
    Stored,
    /// Inks through this profile into linear PixlRGB.
    Cmyk(Profile),
    /// Against D50 into linear PixlRGB.
    Lab,
}

impl Space {
    /// The conversion the file's mode needs: CMYK goes through the file's
    /// own CMYK profile, else the one the caller states.
    fn of(head: &Head<'_>, stated: Option<&[u8]>) -> Result<Space, PixlError> {
        Ok(match head.header.mode {
            Mode::Grey | Mode::Rgb => Space::Stored,
            Mode::Lab => Space::Lab,
            Mode::Cmyk => [head.icc.as_deref(), stated]
                .into_iter()
                .flatten()
                .find_map(|icc| {
                    Profile::new_icc(icc)
                        .ok()
                        .filter(|p| p.color_space() == ColorSpaceSignature::CmykData)
                })
                .map(Space::Cmyk)
                .ok_or_else(|| {
                    PixlError::invalid(
                        "colour",
                        "a CMYK PSD goes through a CMYK ICC profile and the file carries none: state one with SourceColour::Stated { space: ColourSpaceRef::Icc }",
                    )
                })?,
        })
    }

    /// Colour planes and an alpha plane as one picture: the stored samples
    /// interleaved, or linear PixlRGB floats tagged with its profile.
    fn picture(
        &self,
        head: &Head<'_>,
        colour: &[Vec<u8>],
        alpha: Option<&[u8]>,
        width: usize,
        height: usize,
    ) -> Result<Image, PixlError> {
        let (n, depth) = (width * height, head.header.depth);
        let at = |plane: usize, i: usize| sample(&colour[plane], i, depth);
        let linear = match self {
            Space::Stored => None,
            // Stored CMYK is inverted: full scale is no ink.
            Space::Cmyk(profile) => {
                let inks: Vec<f32> = (0..n)
                    .flat_map(|i| [0, 1, 2, 3].map(|c| 1.0 - at(c, i)))
                    .collect();
                Some(crate::print::inks_to_linear(&inks, profile, 1)?)
            }
            Space::Lab => {
                let lab: Vec<f64> = (0..n)
                    .flat_map(|i| {
                        [
                            f64::from(at(0, i)) * 100.0,
                            f64::from(at(1, i)) * 255.0 - 128.0,
                            f64::from(at(2, i)) * 255.0 - 128.0,
                        ]
                    })
                    .collect();
                Some(crate::print::lab_to_linear(&lab)?)
            }
        };
        let colour_channels = linear.as_ref().map_or(colour.len(), |_| 3);
        let channels = (colour_channels + usize::from(alpha.is_some())) as u8;
        let out_depth = match linear {
            Some(_) => Depth::F32,
            None => depth,
        };
        let size = out_depth.bytes();
        let mut data = Vec::with_capacity(n * usize::from(channels) * size);
        for i in 0..n {
            match &linear {
                Some(rgb) => {
                    for v in &rgb[3 * i..3 * i + 3] {
                        data.extend(v.to_ne_bytes());
                    }
                    if let Some(a) = alpha {
                        data.extend(sample(a, i, depth).to_ne_bytes());
                    }
                }
                None => {
                    for plane in colour.iter().map(Vec::as_slice).chain(alpha) {
                        data.extend_from_slice(&plane[i * size..(i + 1) * size]);
                    }
                }
            }
        }
        let icc = match linear {
            Some(_) => Some(crate::color::cms::pixlrgb_icc(true)?),
            None => head.icc.clone(),
        };
        Ok(Image {
            width: width as u32,
            height: height as u32,
            channels,
            depth: out_depth,
            data,
            meta: meta(icc),
        })
    }
}

/// The merged image: its colour planes and, when it has one, the first extra
/// channel as alpha.
fn decode_merged(head: &Head<'_>, data: &[u8], space: &Space) -> Result<Image, PixlError> {
    let header = &head.header;
    let mut r = Reader::new(&data[head.merged_at..]);
    let compression = r.u16("the merged image compression")?;
    let rest = r.bytes(r.remaining(), "the merged image data")?;
    let (width, height) = (header.width as usize, header.height as usize);
    let planes = decode_planes(
        compression,
        rest,
        usize::from(header.channels),
        width,
        height,
        header.depth.bytes(),
        header.is_psb,
    )?;
    let plane = plane_len(width, height, header.depth.bytes())?;
    let colour: Vec<Vec<u8>> = planes
        .chunks_exact(plane)
        .take(header.colour_channels)
        .map(<[u8]>::to_vec)
        .collect();
    let alpha = merged_has_alpha(head)
        .then(|| &planes[header.colour_channels * plane..(header.colour_channels + 1) * plane]);
    space.picture(head, &colour, alpha, width, height)
}

pub(crate) fn decode_psd_capped(data: &[u8], cap: Cap<'_>) -> Result<Image, PixlError> {
    let head = parse_head(data)?;
    flat_mode(&head.header)?;
    cap.check(u64::from(head.header.width), u64::from(head.header.height))?;
    let layers = if has_layers(head.layer_section, head.header.is_psb)? {
        parse_layers(head.layer_section, head.header.is_psb, cap)?
    } else {
        Vec::new()
    };
    let image = if layers.is_empty() {
        decode_merged(&head, data, &Space::Stored)?
    } else {
        if head.header.depth != Depth::Eight {
            return Err(PixlError::unsupported(
                "psd layers",
                "the flat PSD decode composites 8-bit layers: read the file's layers with graph_from_psd",
            ));
        }
        Image {
            width: head.header.width,
            height: head.header.height,
            channels: layered_channels(head.header.colour_channels),
            depth: Depth::Eight,
            data: composite_layers(&head, &layers, cap)?,
            meta: meta(head.icc),
        }
    };
    super::complete(image, FORMAT)
}

// ── The layer tree ───────────────────────────────────────────────────────────

/// What a layer paints.
pub(crate) enum PsdPicture {
    /// Its pixels at its own size, placed at `(left, top)` of the document:
    /// straight alpha, grey+alpha for a greyscale file and RGBA otherwise,
    /// carrying their profile.
    Pixels {
        left: i32,
        top: i32,
        image: Image,
    },
    /// A fill layer's paint over the whole document.
    Fill(PsdPaint),
}

/// One layer with the blend, opacity, masks and looks the file states;
/// nothing is composited.
pub(crate) struct PsdLayer {
    pub picture: PsdPicture,
    pub blend: BlendMode,
    /// `0..=1`.
    pub opacity: f32,
    pub masks: PsdMasks,
    /// Opacity of the layer's own paint, not of its effects, `0..=1`.
    pub fill: f32,
    /// Bottom first.
    pub effects: Vec<PsdEffect>,
    pub blend_if: PsdBlendIf,
    pub knockout: PsdKnockout,
}

/// An adjustment layer: what it does to everything below it, with the blend,
/// opacity and masks the file states.
pub(crate) struct PsdAdjustment {
    pub adjust: PsdAdjust,
    pub blend: BlendMode,
    /// `0..=1`.
    pub opacity: f32,
    pub masks: PsdMasks,
}

/// Blend If: what of the layer shows by its own values, and by those below.
#[derive(Default)]
pub(crate) struct PsdBlendIf {
    pub this: Vec<PsdRange>,
    pub under: Vec<PsdRange>,
}

#[derive(Default)]
pub(crate) struct PsdMasks {
    pub raster: Option<PsdMask>,
    pub vector: Option<PsdVector>,
}

/// A layer mask as a grey plane over the whole document (8 bits for an 8-bit
/// file, else 16): the file's mask where it has one, its default colour
/// elsewhere.
pub(crate) struct PsdMask {
    pub plane: Image,
    /// How much of the mask is felt, `0..=1`.
    pub density: f32,
    /// Pixels.
    pub feather: f32,
    /// It cuts the layer's effects too, instead of shaping them.
    pub hides_effects: bool,
}

/// A vector mask, its path in document pixels.
pub(crate) struct PsdVector {
    pub path: VectorPath,
    pub density: f32,
    pub feather: f32,
    pub hides_effects: bool,
}

/// How a group's children meet what is below it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PsdGroupKind {
    /// Children composite into the group's own buffer, which then blends
    /// into the backdrop by the group's blend, opacity and mask.
    Isolated,
    /// Children blend straight into the backdrop below the group.
    PassThrough,
}

pub(crate) struct PsdGroup {
    pub kind: PsdGroupKind,
    pub blend: BlendMode,
    pub opacity: f32,
    pub masks: PsdMasks,
    /// Applied to an isolated group only.
    pub blend_if: PsdBlendIf,
    pub children: Vec<PsdEntry>,
}

/// One entry of the tree, bottom first.
pub(crate) struct PsdEntry {
    pub item: PsdItem,
    /// What shows only inside a layer or a group, bottom first; empty for an
    /// adjustment.
    pub clipped: Vec<PsdItem>,
}

pub(crate) enum PsdItem {
    Layer(PsdLayer),
    Adjustment(PsdAdjustment),
    Group(PsdGroup),
}

/// A PSD/PSB as its layer tree, nothing composited: every layer with its
/// blend, opacity and mask, group structure kept. `notes` names whatever
/// the tree could not carry (hidden layers, empty layers, a group left
/// open); `merged` is the picture of a file with no layer records.
pub(crate) struct PsdLayers {
    pub width: u32,
    pub height: u32,
    pub items: Vec<PsdEntry>,
    pub merged: Option<Image>,
    /// The pictures were converted to linear PixlRGB and carry its profile:
    /// the caller's colour statement has been used.
    pub converted: bool,
    pub notes: Vec<String>,
}

/// The pixels the tree holds at once, each plane counted before it is made.
pub(super) struct Held<'a> {
    cap: Cap<'a>,
    pixels: u64,
}

impl Held<'_> {
    pub(super) fn take(&mut self, pixels: u64, width: u64, height: u64) -> Result<(), PixlError> {
        self.pixels = self.pixels.saturating_add(pixels);
        self.cap.check_held(self.pixels, width, height)
    }
}

/// Makes the tree's pixels.
struct Loader<'a> {
    head: &'a Head<'a>,
    layers: &'a [Layer<'a>],
    held: Held<'a>,
    space: Space,
    patterns: Patterns<'a>,
    notes: Vec<String>,
}

impl Loader<'_> {
    /// Count one canvas-sized plane.
    fn take_canvas(&mut self) -> Result<(), PixlError> {
        let header = &self.head.header;
        let (w, h) = (u64::from(header.width), u64::from(header.height));
        self.held.take(w * h, w, h)
    }

    fn note(&mut self, layer: usize, what: impl std::fmt::Display) {
        self.notes.push(format!("layer {layer}: {what}"));
    }

    fn masks(&mut self, layer: &Layer<'_>) -> Result<PsdMasks, PixlError> {
        let head = self.head;
        let header = &head.header;
        let (width, height, max_dimension) = (header.width, header.height, header.max_dimension());
        let [user, vector] = layer.mask.map_or([WHOLE; 2], |m| m.params);
        // "Layer mask hides effects" and "vector mask hides effects".
        let hides = |key| tag(&layer.tags, key).is_some_and(|d| d.first() == Some(&1));
        let mut masks = PsdMasks::default();
        if let Some(id) = layer.tree_mask_channel() {
            self.take_canvas()?;
            if let Some(mask) = LayerMask::read(layer, Some(id), header)? {
                let depth = match header.depth {
                    Depth::Eight => Depth::Eight,
                    Depth::Sixteen | Depth::F32 => Depth::Sixteen,
                };
                let mut data =
                    Vec::with_capacity(width as usize * height as usize * depth.bytes());
                for y in 0..height as i32 {
                    for x in 0..width as i32 {
                        let v = mask.at(x, y, max_dimension)?.clamp(0.0, 1.0);
                        match depth {
                            Depth::Eight => data.push((v * 255.0).round() as u8),
                            Depth::Sixteen | Depth::F32 => {
                                data.extend(((v * 65535.0).round() as u16).to_ne_bytes());
                            }
                        }
                    }
                }
                masks.raster = Some(PsdMask {
                    plane: Image {
                        width,
                        height,
                        channels: 1,
                        depth,
                        data,
                        meta: meta(None),
                    },
                    density: user.density,
                    feather: user.feather,
                    hides_effects: hides(b"lmgm"),
                });
            }
        }
        if let Some(block) = layer.vector_block()
            && let Some((path, false)) = psd_look::vector_mask(block, width, height)?
        {
            self.take_canvas()?;
            masks.vector = Some(PsdVector {
                path,
                density: vector.density,
                feather: vector.feather,
                hides_effects: hides(b"vmgm"),
            });
        }
        Ok(masks)
    }

    fn blend_if(&mut self, index: usize, layer: &Layer<'_>) -> PsdBlendIf {
        let header = &self.head.header;
        let converted = matches!(header.mode, Mode::Cmyk | Mode::Lab);
        let mut left = Vec::new();
        let (this, under) =
            psd_look::blend_if(layer.ranges, header.colour_channels, converted, &mut left);
        for what in left {
            self.note(index, format_args!("not applied: {what}"));
        }
        PsdBlendIf { this, under }
    }

    /// The layer's pixels, `None` for a fill layer left out.
    fn picture(
        &mut self,
        index: usize,
        layer: &Layer<'_>,
    ) -> Result<Option<PsdPicture>, PixlError> {
        let head = self.head;
        let header = &head.header;
        let (lw, lh) = layer.rect.size(header.max_dimension())?;
        if let Some((key, data)) = layer.fill_block() {
            let mut left = Vec::new();
            let paint = match psd_look::block(data, 1) {
                Ok(d) => psd_look::paint(&key, &d, &self.patterns, &mut self.held, &mut left)?,
                Err(_) => Err("settings that cannot be read"),
            };
            for what in left {
                self.note(index, format_args!("not applied: {what}"));
            }
            match paint {
                Ok(paint) => return Ok(Some(PsdPicture::Fill(paint))),
                Err(why) if lw == 0 || lh == 0 => {
                    self.note(index, format_args!("a fill of {why}: left out"));
                    return Ok(None);
                }
                Err(why) => {
                    self.note(index, format_args!("a fill of {why}: drawn from its pixels"));
                }
            }
        }
        // The profile is copied into every layer: four bytes are a pixel.
        let icc_bytes = head.icc.as_ref().map_or(0, Vec::len) as u64;
        let pixels = (lw as u64 * lh as u64).saturating_add(icc_bytes.div_ceil(4));
        self.held.take(pixels, lw as u64, lh as u64)?;
        let (colour, alpha) = layer_planes(layer, header, lw, lh)?;
        Ok(Some(PsdPicture::Pixels {
            left: layer.rect.left,
            top: layer.rect.top,
            image: self.space.picture(head, &colour, Some(&alpha), lw, lh)?,
        }))
    }

    fn layer(&mut self, index: usize) -> Result<Option<PsdItem>, PixlError> {
        let layers = self.layers;
        let head = self.head;
        let layer = &layers[index];
        let Some(picture) = self.picture(index, layer)? else {
            return Ok(None);
        };
        let blend = blend_mode_of(layer)?;
        let fill = tag(&layer.tags, b"iOpa")
            .and_then(|d| d.first())
            .map_or(1.0, |&v| f32::from(v) / 255.0);
        let knockout = match tag(&layer.tags, b"knko").and_then(|d| d.first()) {
            Some(1) => PsdKnockout::Shallow,
            Some(2) => PsdKnockout::Deep,
            _ => PsdKnockout::None,
        };
        let mut left = Vec::new();
        let input = EffectsIn {
            global_angle: head.global_angle,
            patterns: &self.patterns,
        };
        let effects = psd_look::effects(&layer.tags, &input, &mut self.held, &mut left)?;
        for what in left {
            self.note(index, format_args!("not applied: {what}"));
        }
        // The modes whose fill opacity is not their opacity.
        if fill < 1.0
            && matches!(
                blend,
                BlendMode::ColourBurn
                    | BlendMode::LinearBurn
                    | BlendMode::ColourDodge
                    | BlendMode::Add
                    | BlendMode::VividLight
                    | BlendMode::LinearLight
                    | BlendMode::HardMix
                    | BlendMode::Difference
            )
        {
            self.note(index, "not applied: this mode's own fill opacity (taken as opacity)");
        }
        let stroked = tag(&layer.tags, b"vstk").is_some_and(|d| {
            psd_look::block(d, 1).is_ok_and(|d| d.flag("strokeEnabled") == Some(true))
        });
        if stroked {
            self.note(index, "not applied: the shape's stroke");
        }
        if tag(&layer.tags, b"TySh").is_some() {
            self.note(index, "text, kept as its pixels");
        }
        if [b"SoLd", b"PlLd", b"SoLE"]
            .into_iter()
            .any(|key| tag(&layer.tags, key).is_some())
        {
            self.note(index, "a smart object, kept as its pixels");
        }
        Ok(Some(PsdItem::Layer(PsdLayer {
            picture,
            blend,
            opacity: f32::from(layer.opacity) / 255.0,
            masks: self.masks(layer)?,
            fill,
            effects,
            blend_if: self.blend_if(index, layer),
            knockout,
        })))
    }

    /// What a group or an adjustment states that only a layer is given.
    fn layer_only(&mut self, index: usize, layer: &Layer<'_>, of: &str) {
        let block = |key| tag(&layer.tags, key).and_then(|d| d.first().copied());
        let stated = [
            (
                "layer effects",
                block(b"lfx2").or_else(|| block(b"lmfx")).is_some(),
            ),
            ("fill opacity", block(b"iOpa").is_some_and(|v| v != 255)),
            ("knockout", block(b"knko").is_some_and(|v| v != 0)),
        ];
        for (what, stated) in stated {
            if stated {
                self.note(index, format_args!("not applied: {what} on {of}"));
            }
        }
    }

    fn item(&mut self, node: TreeNode) -> Result<Option<PsdItem>, PixlError> {
        let layers = self.layers;
        Ok(match node {
            TreeNode::Layer(i) => self.layer(i)?,
            TreeNode::Adjustment(i) => {
                let layer = &layers[i];
                match &layer.adjust {
                    Some(Ok(adjust)) => {
                        self.layer_only(i, layer, "an adjustment");
                        let ranges = self.blend_if(i, layer);
                        if !ranges.this.is_empty() || !ranges.under.is_empty() {
                            self.note(i, "not applied: Blend If on an adjustment");
                        }
                        Some(PsdItem::Adjustment(PsdAdjustment {
                            adjust: adjust.clone(),
                            blend: blend_mode_of(layer)?,
                            opacity: f32::from(layer.opacity) / 255.0,
                            masks: self.masks(layer)?,
                        }))
                    }
                    Some(Err(_)) | None => None,
                }
            }
            TreeNode::Group {
                folder,
                kind,
                children,
            } => {
                let layer = &layers[folder];
                self.layer_only(folder, layer, "a group");
                let mut blend_if = self.blend_if(folder, layer);
                if kind == PsdGroupKind::PassThrough
                    && (!blend_if.this.is_empty() || !blend_if.under.is_empty())
                {
                    self.note(folder, "not applied: Blend If on a pass-through group");
                    blend_if = PsdBlendIf::default();
                }
                Some(PsdItem::Group(PsdGroup {
                    kind,
                    blend: folder_blend(layer)?,
                    opacity: f32::from(layer.opacity) / 255.0,
                    masks: self.masks(layer)?,
                    blend_if,
                    children: self.entries(children)?,
                }))
            }
        })
    }

    fn entries(&mut self, entries: Vec<TreeEntry>) -> Result<Vec<PsdEntry>, PixlError> {
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            let Some(item) = self.item(entry.node)? else {
                continue;
            };
            let mut clipped = Vec::with_capacity(entry.clipped.len());
            for node in entry.clipped {
                clipped.extend(self.item(node)?);
            }
            out.push(PsdEntry { item, clipped });
        }
        Ok(out)
    }
}

/// Read a PSD/PSB as its layer tree (see [`PsdLayers`]). Every layer, mask
/// plane, pattern tile and the canvas are held at once, so together they count
/// against `max_pixels`. `stated_cmyk` is the caller's ICC profile, used for a
/// CMYK file that carries none.
pub(crate) fn decode_psd_layers(
    data: &[u8],
    cap: Cap<'_>,
    stated_cmyk: Option<&[u8]>,
) -> Result<PsdLayers, PixlError> {
    let head = parse_head(data)?;
    cap.check(u64::from(head.header.width), u64::from(head.header.height))?;
    let is_psb = head.header.is_psb;
    let layers = if has_layers(head.layer_section, is_psb)? {
        parse_layers(head.layer_section, is_psb, cap)?
    } else {
        Vec::new()
    };
    let space = Space::of(&head, stated_cmyk)?;
    let converted = !matches!(space, Space::Stored);
    let merged = match layers.is_empty() {
        true => Some(decode_merged(&head, data, &space)?),
        false => None,
    };
    let tree = layer_tree(&layers, head.header.max_dimension())?;
    let mut patterns = Patterns::default();
    for (key, block) in global_blocks(head.layer_section, is_psb) {
        if matches!(&key, b"Patt" | b"Pat2" | b"Pat3") {
            patterns.add(block);
        }
    }
    let mut load = Loader {
        head: &head,
        layers: &layers,
        held: Held { cap, pixels: 0 },
        space,
        patterns,
        notes: tree.notes,
    };
    load.take_canvas()?;
    let items = load.entries(tree.entries)?;
    Ok(PsdLayers {
        width: head.header.width,
        height: head.header.height,
        items,
        merged,
        converted,
        notes: load.notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn packbits_rows_decode_strictly() {
        // Literal "abc", run of 5 'x', no-op, literal "y" in a 9-wide row.
        let src: [u8; 10] = [2, b'a', b'b', b'c', (1 - 5i8) as u8, b'x', 0x80, 0, b'y', 0];
        let mut out = Vec::new();
        decode_packbits_row(&src, 9, &mut out).unwrap();
        assert_eq!(out, b"abcxxxxxy");
        // A row that ends early or overflows refuses.
        assert!(decode_packbits_row(&[2, b'a'], 9, &mut Vec::new()).is_err());
        assert!(decode_packbits_row(&[8, b'a', b'b'], 2, &mut Vec::new()).is_err());
    }

    fn zlib(bytes: &[u8]) -> Vec<u8> {
        let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        e.write_all(bytes).unwrap();
        e.finish().unwrap()
    }

    #[test]
    fn zip_and_zip_prediction_decode_planes() {
        let raw: Vec<u8> = (0..8u8).collect();
        assert_eq!(decode_planes(2, &zlib(&raw), 1, 4, 2, 1, false).unwrap(), raw);
        // Predicted rows: row delta(10, 15, 30) -> (10, 5, 15); unpredict
        // accumulates back. Width 3, one plane, one row of 3 plus a second.
        let predicted = [10u8, 5, 15, 7, 1, 2];
        let decoded = decode_planes(3, &zlib(&predicted), 1, 3, 2, 1, false).unwrap();
        assert_eq!(decoded, [10, 15, 30, 7, 8, 10]);
    }

    #[test]
    fn psb_rle_counts_are_u32() {
        // One 3-wide row, one plane: u32 count 4, then a literal packet of 3.
        let data: Vec<u8> = vec![
            0, 0, 0, 4, // u32 row count (PSB)
            2, b'a', b'b', b'c',
        ];
        assert_eq!(decode_planes(1, &data, 1, 3, 1, 1, true).unwrap(), b"abc");
        // The same bytes read as PSD (u16 counts) refuse: count 0 decodes
        // an empty row payload, then the row is short.
        assert!(decode_planes(1, &data, 1, 3, 1, 1, false).is_err());
    }

    /// Predicted rows as their writer makes them: words' differences at 16
    /// bits; at 32 the floats' bytes split into four planes, then bytes'
    /// differences.
    #[test]
    fn deep_predicted_rows_decode_to_native_samples() {
        let words = [1000u16, 1001, 500];
        let mut stored = Vec::new();
        let mut before = 0u16;
        for w in words {
            stored.extend(w.wrapping_sub(before).to_be_bytes());
            before = w;
        }
        let want: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        let got = decode_planes(3, &zlib(&stored), 1, 3, 1, 2, false).unwrap();
        assert_eq!(got, want);

        let floats = [0.5f32, -2.0, 1.25];
        let split: Vec<u8> = (0..4)
            .flat_map(|k| floats.map(|f| f.to_be_bytes()[k]))
            .collect();
        let stored: Vec<u8> = (0..split.len())
            .map(|i| split[i].wrapping_sub(if i == 0 { 0 } else { split[i - 1] }))
            .collect();
        let want: Vec<u8> = floats.iter().flat_map(|f| f.to_ne_bytes()).collect();
        let got = decode_planes(3, &zlib(&stored), 1, 3, 1, 4, false).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn unknown_compression_is_refused_by_value() {
        match decode_planes(9, &[0; 4], 1, 2, 2, 1, false) {
            Err(PixlError::Decode { detail, .. }) => {
                assert!(detail.contains("compression 9"), "{detail}")
            }
            other => panic!("expected a decode refusal, got {other:?}"),
        }
    }
}
