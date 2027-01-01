//! HEIF / HEIC / AVIF decoding: via libheif in a build with the `libheif`
//! feature; without it, via Apple's own decoder on iOS and iPadOS
//! (`heif_image_io`) and by the host everywhere else. The build decides, never a
//! fallback. What the container states is read here, in every build.
//!
//! Handles 8-bit and high-bit-depth (10/12) sources. libheif hands back
//! high-depth samples **right-aligned** in a `u16` — a 12-bit sample occupies
//! 0..4095, not 0..65535 — so they are scaled to full range on the way in. That
//! scaling is exact and reverses exactly, because `(2^n - 1)` divides into
//! 65535's range cleanly by construction.

#[cfg(feature = "libheif")]
use libheif_rs::{ColorSpace, DecodingOptions, HeifContext, ImageHandle, LibHeif, RgbChroma};

use crate::color::Cicp;
use crate::error::PixlError;
#[cfg(feature = "libheif")]
use crate::image::Image;
#[cfg(feature = "libheif")]
use crate::limits::Cap;
use crate::metadata::{self, Meta};
#[cfg(feature = "libheif")]
use crate::request::Depth;
use crate::request::InputFormat;
use crate::source_info::{self, HeifCodec, HeifInfo};

/// What decodes a HEIF on this platform, as reports name it.
#[cfg(feature = "libheif")]
pub(crate) const DECODER: &str = "libheif";
#[cfg(all(target_os = "ios", not(feature = "libheif")))]
pub(crate) const DECODER: &str = "ImageIO";
#[cfg(not(any(target_os = "ios", feature = "libheif")))]
pub(crate) const DECODER: &str = "nothing: the host decodes HEIF";

#[cfg(all(target_os = "ios", not(feature = "libheif")))]
pub(crate) use super::heif_image_io::decode_heif_capped;

/// Without libheif a HEIF's pixels are the host's to decode.
#[cfg(not(any(target_os = "ios", feature = "libheif")))]
pub(crate) fn decode_heif_capped(
    _: &[u8],
    _: usize,
    _: crate::limits::Cap<'_>,
) -> Result<crate::image::Image, PixlError> {
    Err(PixlError::unsupported(
        "HEIF pixels",
        "this build has no HEIC or AVIF decoder: decode the file with the system's own and pass \
         its pixels, or build PIXL with the `libheif` feature",
    ))
}

/// What a file says of its primary image before any pixel of it is decoded:
/// the size and channels a decode gives, and its metadata.
pub(crate) struct Header {
    pub width: u32,
    pub height: u32,
    pub alpha: bool,
    /// The coded depth, at least 8.
    pub bits: u8,
    pub meta: Meta,
}

/// The primary image's [`Header`]. Decoding a 48-megapixel HEIC to report its
/// size would make `probe` cost as much as a conversion.
#[cfg(feature = "libheif")]
pub(crate) fn header(data: &[u8]) -> Result<Header, PixlError> {
    let ctx = HeifContext::read_from_bytes(data)
        .map_err(|e| PixlError::decode(InputFormat::Heif, format!("libheif read: {e}")))?;
    let handle = ctx
        .primary_image_handle()
        .map_err(|e| PixlError::decode(InputFormat::Heif, format!("libheif handle: {e}")))?;
    Ok(Header {
        width: handle.width(),
        height: handle.height(),
        alpha: handle.has_alpha_channel(),
        bits: handle.luma_bits_per_pixel().max(8),
        meta: heif_meta(&handle, data),
    })
}

/// The same from the container's boxes alone, which need no decoder.
#[cfg(not(feature = "libheif"))]
pub(crate) fn header(data: &[u8]) -> Result<Header, PixlError> {
    use crate::gainmap::heif_boxes;

    let walked = || PixlError::decode(InputFormat::Heif, "could not walk the container");
    let primary = primary_item(data).ok_or_else(walked)?;
    let (width, height) = shown_size(data, primary)?;
    let coded = heif_info(data)?.ok_or_else(|| {
        PixlError::unsupported("heif codec", "the primary image is neither HEVC nor AV1")
    })?;
    let profile = item_properties(data, primary)
        .ok_or_else(walked)?
        .into_iter()
        .find_map(|(kind, p)| {
            (kind == *b"colr" && (p.starts_with(b"prof") || p.starts_with(b"rICC")))
                .then(|| p[4..].to_vec())
        });
    Ok(Header {
        width,
        height,
        alpha: heif_boxes::auxiliaries(data, primary)
            .iter()
            .any(|(_, kind)| ALPHA_TYPES.contains(&kind.as_str())),
        bits: coded.bit_depth.max(8),
        meta: described(data, heif_boxes::metadata_of(data, primary), profile, None),
    })
}

/// The auxiliary types that say "alpha", for HEVC and for every other codec.
#[cfg(not(feature = "libheif"))]
const ALPHA_TYPES: [&str; 2] = [
    "urn:mpeg:hevc:2015:auxid:1",
    "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha",
];

/// The size `item` is stored at, by its `ispe`.
pub(crate) fn stored_size(props: &[([u8; 4], &[u8])]) -> Option<(u32, u32)> {
    let p = find_box(props, b"ispe")?;
    Some((be32(p, 4)?, be32(p, 8)?)).filter(|&(w, h)| w > 0 && h > 0)
}

/// The size `item` is shown at: stored, then turned and cut as it states.
#[cfg(not(feature = "libheif"))]
pub(crate) fn shown_size(data: &[u8], item: u32) -> Result<(u32, u32), PixlError> {
    let missing = || PixlError::decode(InputFormat::Heif, "an image states no size");
    let props = item_properties(data, item).ok_or_else(missing)?;
    let (w, h) = stored_size(&props).ok_or_else(missing)?;
    let (w, h) = super::heif_transform::transformed_size((w as usize, h as usize), &props)?;
    Ok((w as u32, h as u32))
}

/// libheif's decoding options with strict decoding on. Its default is not
/// strict: a tile of a grid it cannot decode is left as it was allocated
/// (green, once converted) and the call succeeds. PIXL returns the error —
/// and if the options cannot even be created, that is an error too, never
/// a silent fall back to the non-strict default.
#[cfg(feature = "libheif")]
pub(crate) fn strict() -> Result<DecodingOptions, PixlError> {
    let mut options = DecodingOptions::new().ok_or_else(|| {
        PixlError::decode(
            InputFormat::Heif,
            "libheif: could not create decoding options for a strict decode",
        )
    })?;
    options.set_strict_decoding(true);
    Ok(options)
}

/// What a failed decode of a grid most often is, said beside libheif's own
/// words. libheif 1.21 opens a decoder per tile and keeps every one until
/// the context is freed, and its AV1 decoder (dav1d) starts a thread per
/// core in each, whatever `num_codec_threads` or the context's decoding
/// threads say: `tiles × cores` threads at once. Past the process's thread
/// limit (2 048 in a container by default: 73 tiles on 28 cores) the next
/// tile's decoder cannot start.
#[cfg(feature = "libheif")]
pub(super) fn grid_hint(data: &[u8]) -> String {
    match heif_info(data) {
        Ok(Some(HeifInfo { grid: Some(g), .. })) => format!(
            " (a grid of {} tiles: libheif holds a decoder per tile, each with its own threads, \
             so a decoder that could not start usually means the process's thread limit was reached)",
            g.columns * g.rows
        ),
        _ => String::new(),
    }
}

/// [`decode_heif`], refusing the primary image the cap does not admit from
/// its handle, before libheif decodes it. A subsampled picture's colour is
/// made on `threads` (`heif_ycbcr`; the same samples at any count).
#[cfg(feature = "libheif")]
pub(crate) fn decode_heif_capped(
    data: &[u8],
    threads: usize,
    cap: Cap<'_>,
) -> Result<Image, PixlError> {
    crate::encode::heif_sys::keep_open()
        .map_err(|e| PixlError::decode(InputFormat::Heif, format!("libheif: {e}")))?;
    let lib = LibHeif::new();
    let ctx = HeifContext::read_from_bytes(data)
        .map_err(|e| PixlError::decode(InputFormat::Heif, format!("libheif read: {e}")))?;
    let handle = ctx
        .primary_image_handle()
        .map_err(|e| PixlError::decode(InputFormat::Heif, format!("libheif handle: {e}")))?;

    cap.check(u64::from(handle.width()), u64::from(handle.height()))?;
    // The decoder makes the stored picture and cuts it afterwards (`clap`),
    // so the cap holds what is stored too.
    cap.check(
        u64::try_from(handle.ispe_width()).unwrap_or(0),
        u64::try_from(handle.ispe_height()).unwrap_or(0),
    )?;
    let mut meta = heif_meta(&handle, data);

    // A 4:2:0 or 4:2:2 picture is upsampled by PIXL from its coded planes
    // (`heif_ycbcr`); anything else, and the cases it leaves, by libheif.
    if let Some(rgb) = super::heif_ycbcr::decode(data, (handle.width(), handle.height()), threads)?
    {
        meta.chroma_siting = Some(rgb.siting);
        let high_depth = rgb.bits > 8;
        let mut samples = rgb.data;
        if high_depth {
            scale_to_full_range(&mut samples, rgb.bits);
        }
        return super::complete(
            Image {
                width: rgb.width,
                height: rgb.height,
                channels: rgb.channels,
                depth: if high_depth {
                    Depth::Sixteen
                } else {
                    Depth::Eight
                },
                data: samples,
                meta,
            },
            InputFormat::Heif,
        );
    }

    // Ask the handle how deep the file is *before* decoding: that decides which
    // colour space to request, and requesting the wrong one silently truncates.
    let bits = handle.luma_bits_per_pixel();
    if bits == 0 {
        return Err(PixlError::decode(
            InputFormat::Heif,
            "libheif reported a bit depth of 0, which means it could not read the image header",
        ));
    }
    let high_depth = bits > 8;
    let alpha = handle.has_alpha_channel();

    let (chroma, channels) = match (high_depth, alpha) {
        (false, false) => (RgbChroma::Rgb, 3u8),
        (false, true) => (RgbChroma::Rgba, 4u8),
        // Little-endian variants so the samples land native-endian on this target.
        (true, false) => (RgbChroma::HdrRgbLe, 3u8),
        (true, true) => (RgbChroma::HdrRgbaLe, 4u8),
    };

    let image = lib
        .decode(&handle, ColorSpace::Rgb(chroma), Some(strict()?))
        .map_err(|e| {
            PixlError::decode(
                InputFormat::Heif,
                format!("libheif decode: {e}{}", grid_hint(data)),
            )
        })?;

    let planes = image.planes();
    let plane = planes.interleaved.ok_or_else(|| {
        PixlError::decode(
            InputFormat::Heif,
            "no interleaved RGB plane in decoded image",
        )
    })?;

    let depth = if high_depth {
        Depth::Sixteen
    } else {
        Depth::Eight
    };
    let row_bytes = plane.width as usize * channels as usize * depth.bytes();
    let mut data = super::strip_padding(plane.data, plane.stride, row_bytes, plane.height as usize);

    if high_depth {
        // Samples are right-aligned at the file's real bit depth. Spread them
        // across the full 16-bit range so every later stage can treat depth as
        // "8 or 16" without carrying the original width around.
        let significant = plane.bits_per_pixel.clamp(1, 16);
        scale_to_full_range(&mut data, significant);
    }

    super::complete(
        Image {
            width: plane.width,
            height: plane.height,
            channels,
            depth,
            data,
            meta,
        },
        InputFormat::Heif,
    )
}

/// Spread right-aligned samples of `bits` width across the full 16-bit range.
///
/// Exact and exactly reversible: the maximum input `(1 << bits) - 1` maps to
/// 65535, and integer division recovers the original on the way back.
pub(super) fn scale_to_full_range(data: &mut [u8], bits: u8) {
    if bits >= 16 {
        return;
    }
    let max = (1u32 << bits) - 1;
    for pair in data.as_chunks_mut::<2>().0 {
        let v = u16::from_ne_bytes([pair[0], pair[1]]) as u32;
        let scaled = (v.min(max) * 65535 / max) as u16;
        pair.copy_from_slice(&scaled.to_ne_bytes());
    }
}

/// The inverse of [`scale_to_full_range`], for writing high-depth output.
#[cfg(feature = "libheif")]
pub(crate) fn scale_from_full_range(data: &mut [u8], bits: u8) {
    if bits >= 16 {
        return;
    }
    let max = (1u32 << bits) - 1;
    for pair in data.as_chunks_mut::<2>().0 {
        let v = u16::from_ne_bytes([pair[0], pair[1]]) as u32;
        // Round rather than truncate, so a round trip lands back where it started.
        let scaled = ((v * max + 32767) / 65535) as u16;
        pair.copy_from_slice(&scaled.to_ne_bytes());
    }
}

/// Everything the file says about itself besides pixels.
///
/// `data` is the whole file: libheif exposes no accessor for the `clli` and
/// `mdcv` luminance boxes, so those are read from the container directly.
#[cfg(feature = "libheif")]
pub fn heif_meta(handle: &ImageHandle, data: &[u8]) -> Meta {
    use libheif_rs::{ColorPrimaries, MatrixCoefficients, TransferCharacteristics};

    let mut ids = vec![0u32; handle.number_of_metadata_blocks(0u32).max(0) as usize];
    let found = handle.metadata_block_ids(&mut ids, 0u32);
    let blocks = ids
        .iter()
        .take(found)
        .filter_map(|&id| {
            Some(Block {
                kind: handle.metadata_type(id).unwrap_or("").to_string(),
                content_type: handle.metadata_content_type(id).unwrap_or("").to_string(),
                data: handle.metadata(id).ok()?,
            })
        })
        .collect();
    let icc = handle
        .color_profile_raw()
        .map(|p| p.data)
        .filter(|d| !d.is_empty());
    let nclx = handle.color_profile_nclx().and_then(|n| {
        if n.color_primaries() == ColorPrimaries::Unknown
            || n.transfer_characteristics() == TransferCharacteristics::Unknown
            || n.matrix_coefficients() == MatrixCoefficients::Unknown
        {
            return None;
        }
        Some(Cicp {
            primaries: u8::try_from(n.color_primaries() as u32).ok()?,
            transfer: u8::try_from(n.transfer_characteristics() as u32).ok()?,
            matrix: u8::try_from(n.matrix_coefficients() as u32).ok()?,
            full_range: n.full_range_flag() != 0,
        })
    });
    described(data, blocks, icc, nclx)
}

/// One metadata item of an image: its item type, its MIME type and its bytes.
pub(crate) struct Block {
    pub kind: String,
    pub content_type: String,
    pub data: Vec<u8>,
}

/// The [`Meta`] of `blocks` and the primary item's own boxes. `nclx` is what
/// the decoder says of the colour, read when the boxes cannot be walked.
fn described(data: &[u8], blocks: Vec<Block>, icc: Option<Vec<u8>>, nclx: Option<Cicp>) -> Meta {
    let (mut exif, mut xmp, mut iptc) = (None, None, None);
    for Block {
        kind,
        content_type,
        data: block,
    } in blocks
    {
        if kind.eq_ignore_ascii_case("Exif") {
            let tiff = metadata::tiff_from_offset_block(&block);
            if !tiff.is_empty() {
                exif = Some(tiff.to_vec());
            }
        } else if (content_type.contains("rdf+xml") || kind.eq_ignore_ascii_case("mime"))
            && (block.starts_with(b"<?xpacket") || block.starts_with(b"<x:xmpmeta"))
        {
            xmp = Some(block);
        } else if kind.eq_ignore_ascii_case("iptc") && !block.is_empty() {
            // libheif's own convention for an IIM stream: item type `iptc`, no
            // content type. It is what this crate's encoder writes, too.
            iptc = Some(block);
        }
    }

    // The `nclx` box is very often the *only* colour description a phone HEIC
    // carries. Dropping it, as earlier builds did, loses the image's colorimetry
    // outright. One whose primaries or transfer are "unspecified" (2) is not a
    // description: it is there for its matrix, beside an ICC profile (PIXL's
    // own sink writes exactly that), and carrying it on would have the PNG
    // sink write a `cICP` of 2/2.
    // Read from the file's own nclx box when it can be walked, as the
    // matrix is read for the probe: libheif-rs maps any code its enums do
    // not name — Display P3 primaries (12) among them — to `Unknown`,
    // whose discriminant the old `as u8` carried as a primaries code
    // (23) the file never stated. The libheif answer stays as the
    // fallback, with `Unknown` read as no description; values past u8
    // (a crafted 265) refuse the checked conversion the same way.
    let raw_cicp = primary_properties(data)
        .and_then(|props| nclx_of(&props))
        .and_then(|(p, t, m, full_range)| {
            Some(Cicp {
                primaries: u8::try_from(p).ok()?,
                transfer: u8::try_from(t).ok()?,
                matrix: u8::try_from(m).ok()?,
                full_range,
            })
        });
    let cicp = raw_cicp
        .or(nclx)
        .filter(|c| c.primaries != 2 && c.transfer != 2);

    Meta {
        exif,
        icc,
        xmp,
        cicp,
        iptc,
        peak_nits: peak_nits_of_primary(data),
        frame_average_nits: frame_average_nits_of_primary(data),
        linear_hdr: false,
        chroma_siting: None,
        camera_planes: None,
    }
}

// ── Luminance boxes ──────────────────────────────────────────────────────────
//
// The `clli` (content light level) and `mdcv` (mastering display colour volume)
// properties are how a HEIF states how bright its content is. libheif-rs 2.7
// has no accessor for either, so this is a small ISOBMFF walk: find the primary
// item, find which properties are associated with it, and read those two.

/// Iterate the boxes inside `data` as `(type, payload)`. Handles the 64-bit
/// `largesize` form and the "to end of file" size of zero; stops at anything
/// malformed rather than reading past the end.
pub(crate) fn boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some((kind, payload, end)) =
        crate::gainmap::heif_boxes::box_header(data, i, data.len())
    {
        out.push((kind, &data[payload..end]));
        i = end;
    }
    out
}

pub(super) fn find_box<'a>(list: &[([u8; 4], &'a [u8])], kind: &[u8; 4]) -> Option<&'a [u8]> {
    list.iter().find(|(k, _)| k == kind).map(|(_, p)| *p)
}

/// A FullBox starts with a version byte and three flag bytes.
pub(super) fn full_box(payload: &[u8]) -> Option<(u8, u32, &[u8])> {
    let head = payload.get(..4)?;
    let flags = u32::from_be_bytes([0, head[1], head[2], head[3]]);
    Some((head[0], flags, payload.get(4..)?))
}

pub(super) fn be16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(*b.get(at..)?.first_chunk()?))
}

pub(super) fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(*b.get(at..)?.first_chunk()?))
}

/// The peak luminance the primary item declares, in cd/m²: `clli` MaxCLL when
/// present and non-zero, else the `mdcv` maximum mastering luminance.
pub(crate) fn peak_nits_of_primary(data: &[u8]) -> Option<f32> {
    let mut clli = None;
    let mut mdcv = None;
    for (kind, payload) in primary_properties(data)? {
        match &kind {
            b"clli" => clli = be16(payload, 0).filter(|v| *v > 0).map(|v| v as f32),
            b"mdcv" => {
                // Six primaries coordinates and two white point coordinates
                // (16 bytes) precede the maximum luminance, in 0.0001 cd/m².
                mdcv = be32(payload, 16)
                    .filter(|v| *v > 0)
                    .map(|v| v as f32 / 10_000.0)
            }
            _ => {}
        }
    }
    clli.or(mdcv)
}

/// The frame-average light level the primary item declares: `clli` MaxFALL,
/// the second field of the box, when present and non-zero.
pub(crate) fn frame_average_nits_of_primary(data: &[u8]) -> Option<f32> {
    primary_properties(data)?
        .into_iter()
        .find(|(kind, _)| kind == b"clli")
        .and_then(|(_, payload)| be16(payload, 2))
        .filter(|v| *v > 0)
        .map(|v| v as f32)
}

/// The codec configuration of the primary item: its `hvcC` or `av1C`
/// property, or, for a `grid`, its first tile's (a grid item has none of its
/// own), with the grid's layout. libheif-rs 2.7 exposes none of it, so it is
/// the same container walk as the luminance boxes.
pub(crate) fn heif_info(data: &[u8]) -> Result<Option<HeifInfo>, PixlError> {
    let walked = || {
        PixlError::decode(
            InputFormat::Heif,
            "could not walk the container to the primary item's properties",
        )
    };
    let primary = primary_item(data).ok_or_else(walked)?;
    let props = item_properties(data, primary).ok_or_else(walked)?;
    if let Some((codec, chroma, bit_depth)) = coded(&props)? {
        return Ok(Some(HeifInfo {
            codec,
            chroma,
            bit_depth,
            matrix: matrix_of(&props),
            grid: None,
            chroma_siting: super::heif_stream::siting(data),
        }));
    }
    if let Some(grid) = crate::gainmap::heif_boxes::grid_of(data, primary) {
        let tile = item_properties(data, grid.first_tile).ok_or_else(walked)?;
        // A tile's size is its `ispe`: a full box, then width and height.
        let size = find_box(&tile, b"ispe").and_then(|p| Some((be32(p, 4)?, be32(p, 8)?)));
        if let (Some((codec, chroma, bit_depth)), Some((tile_width, tile_height))) =
            (coded(&tile)?, size)
        {
            return Ok(Some(HeifInfo {
                codec,
                chroma,
                bit_depth,
                // The matrix is the primary item's statement; a tile's
                // stands in only where the grid item states none.
                matrix: matrix_of(&props).or_else(|| matrix_of(&tile)),
                grid: Some(source_info::HeifGrid {
                    columns: grid.columns,
                    rows: grid.rows,
                    tile_width,
                    tile_height,
                }),
                chroma_siting: super::heif_stream::siting(data),
            }));
        }
    }
    // Neither HEVC nor AV1 (a JPEG-in-HEIF, say): nothing PIXL's HEIF sinks
    // write, so there is no record — and no reason for the probe to fail.
    Ok(None)
}

/// The matrix a set of properties states in its `nclx` box, when it is one a
/// HEIF sink writes.
fn matrix_of(props: &[([u8; 4], &[u8])]) -> Option<crate::request::YCbCrMatrix> {
    nclx_of(props)
        .and_then(|(_, _, m, _)| crate::request::YCbCrMatrix::from_code(u8::try_from(m).ok()?))
}

/// The codec, chroma and bit depth a set of properties states (`hvcC` or
/// `av1C`); `None` for neither.
pub(crate) fn coded(
    props: &[([u8; 4], &[u8])],
) -> Result<Option<(HeifCodec, Option<crate::request::Chroma>, u8)>, PixlError> {
    if let Some(hvcc) = find_box(props, b"hvcC") {
        let (chroma, bit_depth) = source_info::parse_hvcc(hvcc)?;
        return Ok(Some((HeifCodec::Hevc, chroma, bit_depth)));
    }
    if let Some(av1c) = find_box(props, b"av1C") {
        let (chroma, bit_depth) = source_info::parse_av1c(av1c)?;
        return Ok(Some((HeifCodec::Av1, chroma, bit_depth)));
    }
    Ok(None)
}

/// The first `nclx` colour box among `props`: primaries, transfer, matrix
/// and the full-range flag, as the box stores them.
fn nclx_of(props: &[([u8; 4], &[u8])]) -> Option<(u16, u16, u16, bool)> {
    props
        .iter()
        .filter(|(t, _)| t == b"colr")
        .find_map(|(_, p)| {
            (p.len() >= 11 && &p[..4] == b"nclx").then(|| {
                (
                    u16::from_be_bytes([p[4], p[5]]),
                    u16::from_be_bytes([p[6], p[7]]),
                    u16::from_be_bytes([p[8], p[9]]),
                    p[10] & 0x80 != 0,
                )
            })
        })
}

/// Whether a decode turns or mirrors the primary image: an
/// `irot` with a non-zero angle, or an `imir`, among the primary item's
/// properties. Both are applied (by libheif, or by PIXL after ImageIO), so the
/// decoded frame is already the one a viewer shows, and an EXIF Orientation
/// in the file describes the stored image, not the decoded one. An iPhone
/// HEIC states its turn both ways: `irot` (and `imir` for a selfie) and the
/// matching EXIF tag.
pub(crate) fn decode_turns_the_frame(data: &[u8]) -> bool {
    primary_properties(data).is_some_and(|props| {
        props.iter().any(|(kind, payload)| match kind {
            // `irot`: 6 reserved bits, then the angle in units of 90°.
            b"irot" => payload.first().is_some_and(|b| b & 0x03 != 0),
            b"imir" => true,
            _ => false,
        })
    })
}

/// The properties associated with the primary item, in association order,
/// each as `(box type, payload)`. `None` when the container is not shaped like
/// a HEIF at all.
fn primary_properties(data: &[u8]) -> Option<Vec<([u8; 4], &[u8])>> {
    item_properties(data, primary_item(data)?)
}

/// The primary item's ID (`pitm`).
pub(crate) fn primary_item(data: &[u8]) -> Option<u32> {
    let top = boxes(data);
    let (_, _, meta) = full_box(find_box(&top, b"meta")?)?;
    let meta_boxes = boxes(meta);
    let (pitm_v, _, pitm) = full_box(find_box(&meta_boxes, b"pitm")?)?;
    if pitm_v == 0 {
        Some(be16(pitm, 0)? as u32)
    } else {
        be32(pitm, 0)
    }
}

/// The properties associated with `primary` (any item), in association
/// order, each as `(box type, payload)`.
pub(crate) fn item_properties(data: &[u8], primary: u32) -> Option<Vec<([u8; 4], &[u8])>> {
    let top = boxes(data);
    let (_, _, meta) = full_box(find_box(&top, b"meta")?)?;
    let meta_boxes = boxes(meta);

    let iprp = boxes(find_box(&meta_boxes, b"iprp")?);
    let ipco = boxes(find_box(&iprp, b"ipco")?);
    let (ipma_v, ipma_flags, ipma) = full_box(find_box(&iprp, b"ipma")?)?;

    // Walk the associations until the primary item's entry is found.
    let entries = be32(ipma, 0)?;
    let mut at = 4usize;
    let mut indices: Vec<usize> = Vec::new();
    for _ in 0..entries {
        let item = if ipma_v < 1 {
            let v = be16(ipma, at)? as u32;
            at += 2;
            v
        } else {
            let v = be32(ipma, at)?;
            at += 4;
            v
        };
        let count = *ipma.get(at)? as usize;
        at += 1;
        for _ in 0..count {
            let index = if ipma_flags & 1 == 0 {
                let v = (*ipma.get(at)? & 0x7F) as usize;
                at += 1;
                v
            } else {
                let v = (be16(ipma, at)? & 0x7FFF) as usize;
                at += 2;
                v
            };
            if item == primary {
                indices.push(index);
            }
        }
        if item == primary {
            break;
        }
    }

    // Property indices are 1-based; an index past the end of ipco is skipped,
    // as it always was.
    Some(
        indices
            .into_iter()
            .filter_map(|index| index.checked_sub(1).and_then(|i| ipco.get(i)).copied())
            .collect(),
    )
}

#[cfg(all(test, feature = "libheif"))]
mod tests {
    use super::*;

    #[test]
    fn high_depth_scaling_is_exactly_reversible() {
        for bits in [10u8, 12] {
            let max = (1u32 << bits) - 1;
            for v in [0u32, 1, max / 3, max / 2, max - 1, max] {
                let mut buf = (v as u16).to_ne_bytes().to_vec();
                scale_to_full_range(&mut buf, bits);
                scale_from_full_range(&mut buf, bits);
                assert_eq!(
                    u16::from_ne_bytes([buf[0], buf[1]]) as u32,
                    v,
                    "{bits}-bit sample {v} did not survive the round trip"
                );
            }
        }
    }

    /// A FullBox is at least its version and three flag bytes: a shorter
    /// payload is none, not an index past its end.
    #[test]
    fn a_full_box_shorter_than_its_header_is_none() {
        for n in 0..4 {
            assert_eq!(full_box(&[0u8; 3][..n]), None, "{n} bytes");
        }
        // A `meta` box of nine bytes.
        assert_eq!(primary_item(&[0, 0, 0, 9, b'm', b'e', b't', b'a', 0]), None);
    }

    /// Build a minimal HEIF `meta` box tree carrying the given properties for
    /// item 1, so the walk can be tested without a real file.
    fn synthetic_meta(props: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
            let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
            out.extend_from_slice(kind);
            out.extend_from_slice(payload);
            out
        }
        let mut ipco = Vec::new();
        for (kind, payload) in props {
            ipco.extend(boxed(kind, payload));
        }
        // ipma v0, flags 0: one entry for item 1 associating every property.
        let mut ipma = vec![0, 0, 0, 0, 0, 0, 0, 1, 0, 1, props.len() as u8];
        for i in 0..props.len() {
            ipma.push(0x80 | (i as u8 + 1));
        }
        let iprp = [boxed(b"ipco", &ipco), boxed(b"ipma", &ipma)].concat();
        let pitm = vec![0, 0, 0, 0, 0, 1];
        let meta = [
            vec![0, 0, 0, 0],
            boxed(b"pitm", &pitm),
            boxed(b"iprp", &iprp),
        ]
        .concat();
        [boxed(b"ftyp", b"heic"), boxed(b"meta", &meta)].concat()
    }

    #[test]
    fn content_light_level_is_read_for_the_primary_item() {
        // MaxCLL 1000, MaxFALL 400.
        let file = synthetic_meta(&[
            (b"ispe", vec![0; 12]),
            (b"clli", vec![0x03, 0xE8, 0x01, 0x90]),
        ]);
        assert_eq!(peak_nits_of_primary(&file), Some(1000.0));
    }

    #[test]
    fn mastering_luminance_is_the_fallback_when_clli_is_absent_or_zero() {
        let mut mdcv = vec![0u8; 16];
        mdcv.extend_from_slice(&40_000_000u32.to_be_bytes()); // 4000 cd/m²
        mdcv.extend_from_slice(&50u32.to_be_bytes());
        let file = synthetic_meta(&[(b"clli", vec![0, 0, 0, 0]), (b"mdcv", mdcv)]);
        assert_eq!(peak_nits_of_primary(&file), Some(4000.0));

        let none = synthetic_meta(&[(b"ispe", vec![0; 12])]);
        assert_eq!(peak_nits_of_primary(&none), None);
        assert_eq!(peak_nits_of_primary(b"not a heif"), None);
    }

    #[test]
    fn the_codec_configuration_of_the_primary_item_is_read_from_ipco() {
        use crate::request::Chroma;

        let mut hvcc = vec![0xFFu8; 23];
        hvcc[16] = 0xFC | 1;
        hvcc[17] = 0xF8 | 2;
        let heic = synthetic_meta(&[(b"ispe", vec![0; 12]), (b"hvcC", hvcc)]);
        assert_eq!(
            heif_info(&heic).unwrap(),
            Some(HeifInfo {
                codec: HeifCodec::Hevc,
                chroma: Some(Chroma::Yuv420),
                bit_depth: 10,
                matrix: None,
                grid: None,
                // The record holds no SPS to read a siting from.
                chroma_siting: None,
            })
        );
        // An nclx box states the matrix; BT.601 is two code points.
        let mut nclx = b"nclx".to_vec();
        nclx.extend_from_slice(&[0, 1, 0, 13, 0, 5, 0x80]);
        let mut hvcc2 = vec![0xFFu8; 23];
        hvcc2[16] = 0xFC | 1;
        hvcc2[17] = 0xF8 | 2;
        let stated = synthetic_meta(&[(b"colr", nclx), (b"hvcC", hvcc2)]);
        assert_eq!(
            heif_info(&stated).unwrap().and_then(|h| h.matrix),
            Some(crate::request::YCbCrMatrix::Bt601)
        );

        let avif = synthetic_meta(&[(b"av1C", vec![0x81, 0x00, 0x40 | 0x08, 0x00])]);
        assert_eq!(
            heif_info(&avif).unwrap(),
            Some(HeifInfo {
                codec: HeifCodec::Av1,
                chroma: Some(Chroma::Yuv422),
                bit_depth: 10,
                matrix: None,
                grid: None,
                // 4:2:2: AV1 states no position for it.
                chroma_siting: Some(crate::source_info::ChromaSiting::Assumed(
                    crate::source_info::ChromaLocation::Centre
                )),
            })
        );

        let neither = synthetic_meta(&[(b"ispe", vec![0; 12])]);
        assert_eq!(
            heif_info(&neither).unwrap(),
            None,
            "neither HEVC nor AV1 is no record, not a probe failure"
        );
        assert!(matches!(
            heif_info(b"not a heif"),
            Err(PixlError::Decode { .. })
        ));
    }
}
