//! A HEIF's gain-map items on iOS and iPadOS, where libheif is not linked: what
//! the container states, read by PIXL. A map is found and described as on every
//! platform; its pixels are not to be had, since ImageIO gives no image by its
//! item, so applying one is refused.

use super::{Found, Location, heif_err};
use crate::decode::heif;
use crate::error::PixlError;
use crate::gainmap::{GainMapKind, MapImage, apple, heif_boxes, xmp};

/// The size `item` is shown at, and its channels by its codec record (a
/// grid's first tile's): 1 for a monochrome image, 3 for a colour one.
pub(super) fn item_size(data: &[u8], item: u32) -> Result<(u32, u32, u8), PixlError> {
    let (width, height) = heif::shown_size(data, item)?;
    let coded_item = heif_boxes::grid_of(data, item).map_or(item, |g| g.first_tile);
    let props = heif::item_properties(data, coded_item)
        .ok_or_else(|| heif_err("the container cannot be walked"))?;
    let channels = match heif::coded(&props)? {
        Some((_, None, _)) => 1,
        Some((_, Some(_), _)) => 3,
        None => return Err(heif_err("the gain map image is neither HEVC nor AV1")),
    };
    Ok((width, height, channels))
}

/// Apple's legacy map: the primary's auxiliary image of Apple's type, its
/// headroom from the map's XMP or the primary's MakerNote.
pub(super) fn apple_heif(data: &[u8]) -> Result<Option<Found>, PixlError> {
    let primary =
        heif::primary_item(data).ok_or_else(|| heif_err("the container cannot be walked"))?;
    let Some((map, _)) = heif_boxes::auxiliaries(data, primary)
        .into_iter()
        .find(|(_, kind)| kind == apple::AUX_TYPE)
    else {
        return Ok(None);
    };
    let headroom = heif_boxes::metadata_of(data, map)
        .into_iter()
        .find_map(|b| xmp::apple(&String::from_utf8(b.data).ok()?))
        .and_then(|(_, h)| h)
        .or_else(|| {
            let exif = heif_boxes::metadata_of(data, primary)
                .into_iter()
                .find(|b| b.kind == "Exif")?;
            let (m33, m48) =
                apple::maker_tags(crate::metadata::tiff_from_offset_block(&exif.data))?;
            Some(apple::headroom_from_maker_tags(m33, m48))
        });
    let (width, height) = heif::shown_size(data, map)?;
    Ok(Some(Found {
        kind: GainMapKind::AppleLegacy,
        metadata: headroom.map(apple::checked).transpose()?,
        location: Location::HeifItem(map),
        width,
        height,
        channels: 1,
    }))
}

pub(super) fn decode_item(_: &[u8], _: u32, _: u8) -> Result<MapImage, PixlError> {
    Err(PixlError::unsupported(
        "a HEIF's gain map",
        "HEIF is decoded by ImageIO on iOS and iPadOS, which gives no gain map by its item — \
         set gain_map to GainMapMode::Base",
    ))
}
