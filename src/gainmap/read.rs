//! Finding a gain map in a file, and decoding it.
//!
//! [`find`] reads only containers and metadata — enough for `probe` and for
//! the rule that `gain_map` is required exactly when a file has one;
//! [`decode_map`] decodes the map image when `GainMapMode::Apply` needs it.
//!
//! Precedence, one answer per file: ISO 21496-1 (a HEIF `tmap`, a JPEG gain
//! map's APP2), then `hdrgm` XMP, then Apple's legacy map. An iPhone HEIC
//! from iOS 18 carries both an ISO `tmap` and Apple's auxiliary map over the
//! same map image; the ISO one is read.

use super::{GainMapInfo, GainMapKind, MapImage, Metadata, apple, heif_boxes, iso, mpf, xmp};
use crate::error::PixlError;
use crate::request::InputFormat;

#[cfg(not(feature = "libheif"))]
#[path = "items_by_boxes.rs"]
mod items;
#[cfg(feature = "libheif")]
#[path = "items_by_libheif.rs"]
mod items;
use items::{apple_heif, decode_item, item_size};

/// Where the map image is.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Location {
    /// An item of the HEIF file.
    HeifItem(u32),
    /// The byte range of the second JPEG of an MPF file.
    Jpeg(std::ops::Range<usize>),
}

/// A gain map as the file describes it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Found {
    pub kind: GainMapKind,
    /// `None` for an Apple map whose headroom the file does not state (no
    /// `HDRGainMapHeadroom`, no MakerNote tags): the base reads, the map
    /// cannot be applied.
    pub metadata: Option<Metadata>,
    pub location: Location,
    pub width: u32,
    pub height: u32,
    pub channels: u8,
}

impl Found {
    pub(crate) fn info(&self) -> GainMapInfo {
        GainMapInfo {
            kind: self.kind,
            width: self.width,
            height: self.height,
            channels: self.channels,
            base_headroom_stops: self.metadata.as_ref().map(|m| m.base_headroom),
            alternate_headroom_stops: self.metadata.as_ref().map(|m| m.alternate_headroom),
        }
    }
}

/// The file's gain map, if it has one. JPEG and HEIF (HEIC/AVIF) carry them;
/// every other input has none.
pub(crate) fn find(input: InputFormat, data: &[u8]) -> Result<Option<Found>, PixlError> {
    match input {
        InputFormat::Heif => find_heif(data),
        InputFormat::Jpeg => find_jpeg(data),
        _ => Ok(None),
    }
}

fn heif_err(e: impl std::fmt::Display) -> PixlError {
    PixlError::decode(InputFormat::Heif, format!("gain map: {e}"))
}

fn find_heif(data: &[u8]) -> Result<Option<Found>, PixlError> {
    // A `tmap` over another image than the primary describes that image,
    // not the one PIXL decodes.
    let Some(t) = heif_boxes::find_tmap(data)
        .filter(|t| crate::decode::heif::primary_item(data) == Some(t.base_id))
    else {
        return apple_heif(data);
    };
    let (version, body) = t
        .data
        .split_first()
        .ok_or_else(|| heif_err("an empty tmap item"))?;
    if *version != 0 {
        return Err(PixlError::unsupported(
            "gain map",
            format!("a tmap item of version {version}; PIXL reads version 0"),
        ));
    }
    let metadata = iso::parse(body)?;
    let (width, height, channels) = item_size(data, t.map_id)?;
    Ok(Some(Found {
        kind: GainMapKind::Iso21496,
        channels,
        metadata: Some(metadata),
        location: Location::HeifItem(t.map_id),
        width,
        height,
    }))
}

fn find_jpeg(data: &[u8]) -> Result<Option<Found>, PixlError> {
    let Some(map) = mpf::second_image(data)? else {
        return Ok(None);
    };
    let start = map.as_ptr() as usize - data.as_ptr() as usize;
    let location = Location::Jpeg(start..start + map.len());
    let header = turbojpeg::read_header(map)
        .map_err(|e| PixlError::decode(InputFormat::Jpeg, format!("gain map image header: {e}")))?;
    let geometry = (
        header.width as u32,
        header.height as u32,
        if header.subsamp == turbojpeg::Subsamp::Gray {
            1u8
        } else {
            3
        },
    );
    let map_segments = mpf::segments(map);
    // ISO 21496-1: the numbers are in the gain map image's APP2.
    if let Some(body) = map_segments
        .iter()
        .find(|s| s.marker == 0xE2 && s.body.starts_with(iso::JPEG_URN))
        .map(|s| &s.body[iso::JPEG_URN.len()..])
        .filter(|b| !iso::is_version_only(b))
    {
        let metadata = iso::parse(body)?;
        return Ok(Some(found(
            GainMapKind::Iso21496,
            Some(metadata),
            location,
            geometry,
        )));
    }
    let map_xmp = map_segments
        .iter()
        .find(|s| s.marker == 0xE1 && s.body.starts_with(b"http://ns.adobe.com/xap/1.0/\0"))
        .and_then(|s| std::str::from_utf8(&s.body[29..]).ok());
    if let Some(x) = map_xmp {
        if let Some(metadata) = xmp::parse_hdrgm(x)? {
            return Ok(Some(found(
                GainMapKind::UltraHdrXmp,
                Some(metadata),
                location,
                geometry,
            )));
        }
        if let Some((_, headroom)) = xmp::apple(x) {
            let headroom = headroom.or_else(|| {
                let exif = crate::decode::jpeg_meta(data).ok()?.exif?;
                let (m33, m48) = apple::maker_tags(&exif)?;
                Some(apple::headroom_from_maker_tags(m33, m48))
            });
            return Ok(Some(found(
                GainMapKind::AppleLegacy,
                headroom.map(apple::checked).transpose()?,
                location,
                (geometry.0, geometry.1, 1),
            )));
        }
    }
    // A second image that is not a gain map (a stereo pair, a large preview).
    Ok(None)
}

fn found(
    kind: GainMapKind,
    metadata: Option<Metadata>,
    location: Location,
    (width, height, channels): (u32, u32, u8),
) -> Found {
    Found {
        kind,
        metadata,
        location,
        width,
        height,
        channels,
    }
}

/// The map image, decoded to values in `0..=1`: `found.channels` of them per
/// pixel, or one over a grey base (`base_channels` 1), which takes a
/// three-channel image's luma as the codec stores it — the Y plane, or
/// R = G = B.
pub(crate) fn decode_map(
    data: &[u8],
    found: &Found,
    base_channels: u8,
) -> Result<MapImage, PixlError> {
    let wanted = if base_channels == 1 {
        1
    } else {
        found.channels
    };
    match &found.location {
        Location::Jpeg(range) => {
            let bytes = &data[range.clone()];
            let (format, channels) = if wanted == 1 {
                (turbojpeg::PixelFormat::GRAY, 1u8)
            } else {
                (turbojpeg::PixelFormat::RGB, 3u8)
            };
            crate::decode::jpeg::check_scans(bytes)?;
            let d = turbojpeg::decompress(bytes, format).map_err(|e| {
                PixlError::decode(InputFormat::Jpeg, format!("gain map image: {e}"))
            })?;
            let row = d.width * channels as usize;
            let mut samples = Vec::with_capacity(row * d.height);
            for y in 0..d.height {
                samples.extend(
                    d.pixels[y * d.pitch..y * d.pitch + row]
                        .iter()
                        .map(|&v| v as f32 / 255.0),
                );
            }
            Ok(MapImage {
                width: d.width as u32,
                height: d.height as u32,
                channels,
                samples,
            })
        }
        Location::HeifItem(id) => decode_item(data, *id, wanted),
    }
}

#[cfg(all(test, feature = "libheif"))]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(format!(
            "{}/tests/images/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    }

    /// An iOS 18 file describes one map image twice: as ISO 21496-1 in its
    /// `tmap`, and as Apple's legacy aux map. Both name the same headroom
    /// (2.2949 stops: the ISO numbers, log2 of the XMP's ratio 4.907274, the
    /// MakerNote's formula), and the renditions agree to a median of 0.094
    /// stops and a 99th percentile of 0.136 — under libultrahdr's reading of
    /// the legacy map (a log-space lerp) they were 0.24 and 0.33 apart.
    #[test]
    #[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
    fn the_iso_and_apple_readings_of_an_iphone_file() {
        let data = fixture("../heic/IMG_1941.heic");
        let iso = find(InputFormat::Heif, &data).unwrap().unwrap();
        let apple = apple_heif(&data).unwrap().unwrap();
        assert_eq!(apple.kind, GainMapKind::AppleLegacy);
        assert_eq!(apple.location, iso.location, "the same map image");
        let (mi, ma) = (
            iso.metadata.clone().unwrap(),
            apple.metadata.clone().unwrap(),
        );
        // The XMP's ratio and the MakerNote's formula name one headroom.
        assert!(
            (mi.alternate_headroom - ma.alternate_headroom).abs() < 1e-4,
            "{} vs {}",
            mi.alternate_headroom,
            ma.alternate_headroom
        );
        let base =
            crate::decode::decode_capped(InputFormat::Heif, &data, 1, crate::limits::Cap::NONE)
                .unwrap();
        let map = decode_map(&data, &iso, 3).unwrap();
        let run = |f: &Found| {
            crate::gainmap::apply::apply(
                base.clone(),
                f,
                map.clone(),
                16.0,
                &crate::color::ColorSpaceRef::Rec2100Pq,
                crate::color::ColorSpaceRef::Srgb,
                8,
            )
            .unwrap()
            .0
            .colour
        };
        let (a, b) = (run(&iso), run(&apple));
        let mut d: Vec<f64> = a
            .iter()
            .zip(&b)
            .map(|(x, y)| ((x.max(1e-6) / y.max(1e-6)) as f64).log2().abs())
            .collect();
        d.sort_by(f64::total_cmp);
        let (p50, p99) = (d[d.len() / 2], d[d.len() * 99 / 100]);
        assert!(p50 < 0.11 && p99 < 0.16, "p50 {p50:.4} p99 {p99:.4} stops");
    }

    /// An RGB map image under one set of numbers (ISO 21496-1 lets one set
    /// apply to all three channels): read as the three channels it has.
    #[test]
    fn an_rgb_map_with_scalar_metadata_keeps_its_three_channels() {
        let jpeg = |rgb: [u8; 3]| {
            let image = turbojpeg::Image {
                pixels: rgb.repeat(64),
                width: 8,
                pitch: 24,
                height: 8,
                format: turbojpeg::PixelFormat::RGB,
            };
            turbojpeg::compress(image.as_deref(), 100, turbojpeg::Subsamp::None)
                .unwrap()
                .to_vec()
        };
        let made = crate::gainmap::write::Made {
            width: 8,
            height: 8,
            channels: 3,
            samples: [255, 128, 0].repeat(64),
            metadata: Metadata {
                multichannel: false,
                ..super::super::apple::metadata(2.0)
            },
            quality: 100,
            measured_min_log2: 0.0,
            measured_max_log2: 2.0,
            clamped_samples: 0,
        };
        let (file, _) = crate::gainmap::write::jpeg(jpeg([128; 3]), &made, false, false).unwrap();
        let f = find(InputFormat::Jpeg, &file).unwrap().unwrap();
        assert!(!f.metadata.as_ref().unwrap().multichannel);
        assert_eq!(f.channels, 3);
        let m = decode_map(&file, &f, 3).unwrap();
        assert_eq!(m.channels, 3);
        for (got, want) in m
            .samples
            .iter()
            .zip([1.0f32, 128.0 / 255.0, 0.0].iter().cycle())
        {
            assert!((got - want).abs() <= 3.0 / 255.0, "{got} vs {want}");
        }
        assert_eq!(decode_map(&file, &f, 1).unwrap().channels, 1);
    }

    #[test]
    fn the_maps_decode_to_their_geometry_in_range() {
        for (input, name) in [
            (InputFormat::Heif, "iphone_gainmap.heic"),
            (InputFormat::Jpeg, "ultrahdr_test.jpg"),
            (InputFormat::Jpeg, "apple_gainmap_new.jpg"),
        ] {
            let data = fixture(name);
            let f = find(input, &data).unwrap().unwrap();
            let m = decode_map(&data, &f, 3).unwrap();
            assert_eq!(
                (m.width, m.height, m.channels),
                (f.width, f.height, f.channels),
                "{name}"
            );
            assert_eq!(
                m.samples.len(),
                (m.width * m.height) as usize * m.channels as usize
            );
            assert!(m.samples.iter().all(|v| (0.0..=1.0).contains(v)), "{name}");
            let spread = m.samples.iter().cloned().fold(f32::MIN, f32::max)
                - m.samples.iter().cloned().fold(f32::MAX, f32::min);
            assert!(spread > 0.1, "{name}: a flat map ({spread})");
        }
    }
}
