//! A HEIF's gain-map items through libheif: their sizes, Apple's auxiliary map
//! and the map's pixels.

use libheif_rs::{AuxiliaryImagesFilter, ColorSpace, HeifContext, LibHeif, RgbChroma};

use super::{Found, Location, heif_err};
use crate::error::PixlError;
use crate::gainmap::{GainMapKind, MapImage, apple, xmp};

/// The size `item` decodes to, and its channels: 1 for a monochrome image,
/// 3 for a colour one.
pub(super) fn item_size(data: &[u8], item: u32) -> Result<(u32, u32, u8), PixlError> {
    let ctx = HeifContext::read_from_bytes(data).map_err(heif_err)?;
    let handle = ctx.image_handle(item).map_err(heif_err)?;
    let channels = match handle.preferred_decoding_colorspace().map_err(heif_err)? {
        ColorSpace::Monochrome => 1,
        ColorSpace::YCbCr(_) | ColorSpace::Rgb(_) => 3,
        _ => return Err(heif_err("the gain map image states no colour space")),
    };
    Ok((handle.width(), handle.height(), channels))
}

fn xmp_of(handle: &libheif_rs::ImageHandle) -> Option<String> {
    let mut ids = vec![0u32; handle.number_of_metadata_blocks(0u32).max(0) as usize];
    let n = handle.metadata_block_ids(&mut ids, 0u32);
    ids.iter().take(n).find_map(|&id| {
        let content = handle.metadata_content_type(id).unwrap_or("");
        let kind = handle.metadata_type(id).unwrap_or("");
        if content.contains("rdf+xml") || kind.eq_ignore_ascii_case("mime") {
            let block = handle.metadata(id).ok()?;
            String::from_utf8(block).ok()
        } else {
            None
        }
    })
}

fn exif_of(handle: &libheif_rs::ImageHandle) -> Option<Vec<u8>> {
    let mut ids = vec![0u32; handle.number_of_metadata_blocks(0u32).max(0) as usize];
    let n = handle.metadata_block_ids(&mut ids, 0u32);
    ids.iter().take(n).find_map(|&id| {
        if !handle.metadata_type(id)?.eq_ignore_ascii_case("Exif") {
            return None;
        }
        let block = handle.metadata(id).ok()?;
        Some(crate::metadata::tiff_from_offset_block(&block).to_vec())
    })
}

/// Apple's legacy map in a HEIF: the primary's auxiliary image of Apple's
/// type, its headroom from the map's XMP or the primary's MakerNote. An
/// iPhone file from iOS 18 has one beside its `tmap`, over the same image.
pub(super) fn apple_heif(data: &[u8]) -> Result<Option<Found>, PixlError> {
    let ctx = HeifContext::read_from_bytes(data).map_err(heif_err)?;
    let primary = ctx.primary_image_handle().map_err(heif_err)?;
    let aux = primary
        .auxiliary_images(AuxiliaryImagesFilter::OMIT_ALPHA.omit_depth())
        .into_iter()
        .find(|h| h.auxiliary_type().is_ok_and(|t| t == apple::AUX_TYPE));
    let Some(aux) = aux else {
        return Ok(None);
    };
    let headroom = xmp_of(&aux)
        .and_then(|x| xmp::apple(&x))
        .and_then(|(_, h)| h)
        .or_else(|| {
            let (m33, m48) = apple::maker_tags(&exif_of(&primary)?)?;
            Some(apple::headroom_from_maker_tags(m33, m48))
        });
    Ok(Some(Found {
        kind: GainMapKind::AppleLegacy,
        metadata: headroom.map(apple::checked).transpose()?,
        location: Location::HeifItem(aux.item_id()),
        width: aux.width(),
        height: aux.height(),
        channels: 1,
    }))
}

/// The map image `id` as `channels` values in `0..=1` per pixel.
pub(super) fn decode_item(data: &[u8], id: u32, channels: u8) -> Result<MapImage, PixlError> {
    crate::encode::heif_sys::keep_open().map_err(heif_err)?;
    let lib = LibHeif::new();
    let ctx = HeifContext::read_from_bytes(data).map_err(heif_err)?;
    let handle = ctx.image_handle(id).map_err(heif_err)?;
    let bits = handle.luma_bits_per_pixel().max(8);
    let high = bits > 8;
    let (space, channels) = if channels == 1 {
        (ColorSpace::Monochrome, 1u8)
    } else if high {
        (ColorSpace::Rgb(RgbChroma::HdrRgbLe), 3u8)
    } else {
        (ColorSpace::Rgb(RgbChroma::Rgb), 3u8)
    };
    let image = lib
        .decode(&handle, space, Some(crate::decode::heif::strict()?))
        .map_err(heif_err)?;
    let planes = image.planes();
    let plane = if channels == 1 {
        planes.y
    } else {
        planes.interleaved
    }
    .ok_or_else(|| heif_err("the gain map decoded to no plane"))?;
    let (w, h) = (plane.width as usize, plane.height as usize);
    let max = ((1u32 << plane.bits_per_pixel.min(16)) - 1) as f32;
    let row = w * channels as usize;
    let mut samples = Vec::with_capacity(row * h);
    for y in 0..h {
        let line = &plane.data[y * plane.stride..];
        if plane.storage_bits_per_pixel > 8 * channels {
            samples.extend(
                line[..row * 2]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c) as f32 / max),
            );
        } else {
            samples.extend(line[..row].iter().map(|&v| v as f32 / max));
        }
    }
    Ok(MapImage {
        width: w as u32,
        height: h as u32,
        channels,
        samples,
    })
}
