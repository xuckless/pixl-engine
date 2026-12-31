//! TIFF decoding.
//!
//! A TIFF's own IFD *is* its EXIF, so there is no blob to lift out the way there
//! is in JPEG or HEIF: `crate::exif` re-serialises the photographic tags and the
//! Exif/GPS sub-directories into a standalone blob, which then travels like any
//! other.

use std::io::Cursor;

use tiff::ColorType;
use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::Meta;
use crate::request::{Depth, InputFormat, TiffCompression};
use crate::source_info::TiffInfo;

const FORMAT: InputFormat = InputFormat::Tiff;
const TAG_ICC: u16 = 34675;
const TAG_XMP: u16 = 700;
const TAG_IPTC: u16 = 33723;

/// [`decode_tiff`], refusing a directory the cap does not admit from its
/// dimensions, before the image is read.
pub(crate) fn decode_tiff_capped(data: &[u8], cap: Cap<'_>) -> Result<Image, PixlError> {
    decode_tiff_inner(data, cap, None)
}

/// [`decode_tiff_capped`] for a raster (`RasterRef::Tiff`, `TiffBytes`),
/// whose field is `at`. The header is read once: the cap is checked first,
/// before anything else is parsed past the first directory's size, then the
/// file must be one plain picture. A file that chains a second page, or whose
/// first directory is a RAW container's (a DNG's `DNGVersion`, `SubIFDs`
/// holding the real image, or a reduced-resolution `NewSubfileType`), is
/// refused by `at`: which picture is the raster is not PIXL's to pick.
pub(crate) fn decode_tiff_raster(data: &[u8], cap: Cap<'_>, at: &str) -> Result<Image, PixlError> {
    decode_tiff_inner(data, cap, Some(at))
}

const TAG_NEW_SUBFILE_TYPE: u16 = 254;
const TAG_SUB_IFDS: u16 = 330;
const TAG_DNG_VERSION: u16 = 50706;

fn decode_tiff_inner(data: &[u8], cap: Cap<'_>, raster: Option<&str>) -> Result<Image, PixlError> {
    let mut decoder = Decoder::new(Cursor::new(data)).map_err(|e| PixlError::decode(FORMAT, e))?;

    let (width, height) = decoder
        .dimensions()
        .map_err(|e| PixlError::decode(FORMAT, e))?;
    cap.check(u64::from(width), u64::from(height))?;
    if let Some(at) = raster {
        if decoder.more_images() {
            return Err(PixlError::invalid(
                at,
                "this TIFF holds more than one page, and which is the raster is not PIXL's to pick — write the one page",
            ));
        }
        let has = |decoder: &mut Decoder<Cursor<&[u8]>>, tag: u16| {
            decoder
                .find_tag(Tag::from_u16_exhaustive(tag))
                .ok()
                .flatten()
        };
        let reduced = has(&mut decoder, TAG_NEW_SUBFILE_TYPE)
            .and_then(|v| v.into_u32().ok())
            .is_some_and(|v| v & 1 == 1);
        if has(&mut decoder, TAG_DNG_VERSION).is_some()
            || has(&mut decoder, TAG_SUB_IFDS).is_some()
            || reduced
        {
            return Err(PixlError::invalid(
                at,
                "this TIFF is a RAW container (its first directory is a preview or points at sub-images), not one plain picture — write the raster as a plain TIFF",
            ));
        }
    }
    if raster.is_some() {
        // A raster ref: the one page, exactly as before (the multipage
        // refusal above stays for raster refs).
        let (image, _) = decode_page(decoder, cap, data)?;
        return Ok(image);
    }

    // `InputFormat::Tiff` on a multipage file: a layered TIFF (Photoshop
    // writes its layers as pages). Every page decodes through the same
    // per-page path and the pages composite — see `composite_pages` for
    // the stated rule. A one-page file returns its page untouched, byte
    // for byte as before.
    let (mut pages, _) = read_pages(decoder, cap, data)?;
    if pages.len() == 1 {
        return match pages.pop() {
            Some(image) => Ok(image),
            None => Err(PixlError::decode(
                FORMAT,
                "internal error: no TIFF page decoded",
            )),
        };
    }
    // The composite's canvas is held beside the pages.
    let width = pages.iter().map(|p| u64::from(p.width)).max().unwrap_or(0);
    let height = pages.iter().map(|p| u64::from(p.height)).max().unwrap_or(0);
    cap.check(width, height)?;
    let held: u64 = pages
        .iter()
        .map(|p| u64::from(p.width) * u64::from(p.height))
        .sum();
    let canvas = width.saturating_mul(height);
    cap.check_held(held.saturating_add(canvas), width, height)?;
    composite_pages(pages)
}

/// What a directory of a multipage file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Directory {
    Page,
    /// A thumbnail or pyramid level: not a layer.
    Reduced,
}

/// Read `NewSubfileType`. A lone directory is always the picture. A
/// transparency mask (bit 2) is not applied, so it is refused.
fn directory_of<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
    index: usize,
) -> Result<Directory, PixlError> {
    let kind = decoder
        .find_tag(Tag::from_u16_exhaustive(TAG_NEW_SUBFILE_TYPE))
        .ok()
        .flatten()
        .and_then(|v| v.into_u32().ok())
        .unwrap_or(0);
    if index == 0 && !decoder.more_images() {
        return Ok(Directory::Page);
    }
    if kind & 1 != 0 {
        return Ok(Directory::Reduced);
    }
    if kind & 4 != 0 {
        return Err(PixlError::unsupported(
            "tiff transparency mask",
            format!(
                "directory {index} is a transparency mask, which PIXL does not apply: flatten it into the page's alpha"
            ),
        ));
    }
    Ok(Directory::Page)
}

/// Every page of the file, in file order, each through the same per-page
/// path, and the indices of the reduced-resolution directories left out. The
/// pages are held at once, so their pixels (and metadata, four bytes a pixel)
/// count together.
fn read_pages<'a>(
    mut decoder: Decoder<Cursor<&'a [u8]>>,
    cap: Cap<'_>,
    data: &'a [u8],
) -> Result<(Vec<Image>, Vec<usize>), PixlError> {
    let mut pages: Vec<Image> = Vec::new();
    let mut reduced = Vec::new();
    let mut held = 0u64;
    let mut index = 0;
    loop {
        match directory_of(&mut decoder, index)? {
            Directory::Reduced => reduced.push(index),
            Directory::Page => {
                let (width, height) = decoder
                    .dimensions()
                    .map_err(|e| PixlError::decode(FORMAT, e))?;
                let (width, height) = (u64::from(width), u64::from(height));
                cap.check(width, height)?;
                held = held.saturating_add(width * height);
                cap.check_held(held, width, height)?;
                let (image, returned) = decode_page(decoder, cap, data)?;
                let meta = &image.meta;
                let meta_bytes: usize = [&meta.exif, &meta.icc, &meta.xmp, &meta.iptc]
                    .into_iter()
                    .flatten()
                    .map(Vec::len)
                    .sum();
                // Counted when a further page is asked for: a lone picture is
                // held to its pixels, as in every other format.
                held = held.saturating_add((meta_bytes as u64).div_ceil(4));
                pages.push(image);
                decoder = returned;
            }
        }
        if !decoder.more_images() {
            break;
        }
        decoder
            .next_image()
            .map_err(|e| PixlError::decode(FORMAT, e))?;
        index += 1;
    }
    if pages.is_empty() {
        return Err(PixlError::decode(
            FORMAT,
            "every directory is a reduced-resolution copy",
        ));
    }
    Ok((pages, reduced))
}

/// A TIFF's pages as the layers they are (Photoshop writes its layers as
/// pages), nothing composited: each page at its own size and depth with its
/// own metadata, in file order, and the indices of the reduced-resolution
/// directories left out.
pub(crate) fn decode_tiff_pages(
    data: &[u8],
    cap: Cap<'_>,
) -> Result<(Vec<Image>, Vec<usize>), PixlError> {
    let decoder = Decoder::new(Cursor::new(data)).map_err(|e| PixlError::decode(FORMAT, e))?;
    read_pages(decoder, cap, data)
}

/// Decode the page `decoder` is positioned on, returning it and the
/// decoder (positioned on that page, limits applied) so the caller can
/// advance with `more_images`/`next_image`.
type PageDecode<'a> = Result<(Image, Decoder<Cursor<&'a [u8]>>), PixlError>;

fn decode_page<'a>(
    decoder: Decoder<Cursor<&'a [u8]>>,
    cap: Cap<'_>,
    data: &'a [u8],
) -> PageDecode<'a> {
    let mut decoder = decoder;
    let (width, height) = decoder
        .dimensions()
        .map_err(|e| PixlError::decode(FORMAT, e))?;
    cap.check(u64::from(width), u64::from(height))?;
    let colortype = decoder
        .colortype()
        .map_err(|e| PixlError::decode(FORMAT, e))?;

    let (channels, bits) = channels_of(&mut decoder, colortype)?;

    let meta = tiff_meta(&mut decoder, data);

    // The crate refuses a decoded buffer over 256 MiB by default, which a
    // 24 MP float frame (288 MB) is. The buffer is exactly what the header
    // declares and what PIXL holds anyway, so that is the limit.
    // Checked: the dimensions are the header's, and an uncapped decode of a
    // forged header must refuse here rather than wrap to a nonsensical
    // crate limit (or panic in an overflow-checked build).
    let size = (width as usize)
        .checked_mul(height as usize)
        .and_then(|s| s.checked_mul(channels as usize))
        .and_then(|s| s.checked_mul((bits as usize).div_ceil(8)))
        .ok_or_else(|| {
            PixlError::decode(
                FORMAT,
                "a TIFF header declaring more bytes than fit in memory",
            )
        })?;
    let mut limits = tiff::decoder::Limits::default();
    limits.decoding_buffer_size = limits.decoding_buffer_size.max(size);
    // A single strip or tile is read whole, and holds no more than the file.
    limits.intermediate_buffer_size = limits.intermediate_buffer_size.max(data.len());
    let mut decoder = decoder.with_limits(limits);

    let planar = decoder
        .find_tag(Tag::PlanarConfiguration)
        .map_err(|e| PixlError::decode(FORMAT, e))?
        .map(|v| v.into_u16())
        .transpose()
        .map_err(|e| PixlError::decode(FORMAT, e))?
        == Some(2);
    // Planes stored one after another (`read_image` would read only the
    // first), interleaved below.
    let mut image = DecodingResult::U8(Vec::new());
    decoder
        .read_image_to_buffer(&mut image)
        .map_err(|e| PixlError::decode(FORMAT, e))?;
    let planes = if planar { usize::from(channels) } else { 1 };

    let (data, depth) = match image {
        DecodingResult::U8(v) => (interleave_planes(v, planes), Depth::Eight),
        DecodingResult::U16(v) => {
            let v = interleave_planes(v, planes);
            // PIXL holds 16-bit samples native-endian; the crate already decoded
            // them into `u16`, so this is just a re-view of the same values.
            let mut out = Vec::with_capacity(v.len() * 2);
            for s in v {
                out.extend_from_slice(&s.to_ne_bytes());
            }
            (out, Depth::Sixteen)
        }
        // A float TIFF's samples are kept as they are: unbounded, whatever
        // the file stores above 1.0 or below 0.
        DecodingResult::F32(v) => (
            crate::resize::f32_bytes(&interleave_planes(v, planes)),
            Depth::F32,
        ),
        other => {
            let found = match other {
                DecodingResult::U32(_) => "32-bit integer",
                DecodingResult::U64(_) => "64-bit integer",
                DecodingResult::F16(_) => "16-bit float",
                DecodingResult::F64(_) => "64-bit float",
                _ => "an unsupported sample type",
            };
            return Err(PixlError::unsupported(
                "tiff sample format",
                format!(
                    "PIXL reads 8- and 16-bit integer and 32-bit float TIFFs; this one decodes as {found}"
                ),
            ));
        }
    };

    if depth == Depth::F32 {
        crate::sanity::file_f32(FORMAT, &data, channels as usize, width, 1)?;
    }

    if bits as usize != depth.bits() as usize {
        return Err(PixlError::unsupported(
            "tiff bit depth",
            format!(
                "PIXL reads 8- and 16-bit integer and 32-bit float TIFFs, this one is {bits}-bit"
            ),
        ));
    }

    let image = super::complete(
        Image {
            width,
            height,
            channels,
            depth,
            data,
            meta,
        },
        FORMAT,
    )?;
    Ok((image, decoder))
}

/// `planes` equal planes, one after another, as interleaved pixels.
fn interleave_planes<T: Copy>(samples: Vec<T>, planes: usize) -> Vec<T> {
    if planes < 2 {
        return samples;
    }
    let pixels = samples.len() / planes;
    let samples = &samples;
    (0..pixels)
        .flat_map(|i| (0..planes).map(move |c| samples[c * pixels + i]))
        .collect()
}

/// One sample of a decoded page, normalised to `0..=1` (float pages keep
/// their unbounded values; only their alpha is clamped, in the composite).
fn sample_norm(data: &[u8], index: usize, depth: Depth) -> f64 {
    match depth {
        Depth::Eight => f64::from(data[index]) / 255.0,
        Depth::Sixteen => {
            f64::from(u16::from_ne_bytes([data[index * 2], data[index * 2 + 1]])) / 65535.0
        }
        Depth::F32 => f64::from(f32::from_ne_bytes([
            data[index * 4],
            data[index * 4 + 1],
            data[index * 4 + 2],
            data[index * 4 + 3],
        ])),
    }
}

/// Composite multipage TIFF pages into one RGBA image, at their common
/// depth. The stated rule (TIFF page order is not a layer order Adobe
/// guarantees beyond the file's own sequence): pages composite **in file
/// order as successive layers, first page at the bottom**, each aligned
/// at the top-left of a canvas sized to the largest page, with straight
/// source-over and each page's own alpha (a page without alpha is opaque).
/// All-grey pages make grey+alpha, so a grey profile still describes them;
/// with any colour page the output is RGBA and grey is replicated. TIFF layer
/// metadata (blend modes, offsets beyond the page geometry) is not applied in
/// v1. The meta is that of the first page of the output's kind. Pages of
/// differing depths refuse by name.
pub(crate) fn composite_pages(pages: Vec<Image>) -> Result<Image, PixlError> {
    let mut meta: Option<Meta> = None;
    let mut depth: Option<Depth> = None;
    let colour = pages.iter().any(|p| p.channels >= 3);
    let (mut canvas_w, mut canvas_h) = (0u32, 0u32);
    // Collect the pages' facts first (depth agreement, canvas size),
    // holding their pixels for the composite pass.
    struct Page {
        width: u32,
        height: u32,
        channels: u8,
        data: Vec<u8>,
    }
    let mut collected: Vec<Page> = Vec::with_capacity(pages.len());
    for page in pages {
        let Image {
            width,
            height,
            channels,
            depth: page_depth,
            data,
            meta: page_meta,
        } = page;
        match depth {
            None => depth = Some(page_depth),
            Some(d) if d != page_depth => {
                return Err(PixlError::unsupported(
                    "tiff layered page depth",
                    format!(
                        "this TIFF's pages do not share one depth (a page is {page_depth:?} among {:?} pages), so they cannot composite — write the layers at one depth",
                        depth.unwrap_or(page_depth).bits()
                    ),
                ));
            }
            _ => {}
        }
        if meta.is_none() && (channels >= 3) == colour {
            meta = Some(page_meta);
        }
        canvas_w = canvas_w.max(width);
        canvas_h = canvas_h.max(height);
        collected.push(Page {
            width,
            height,
            channels,
            data,
        });
    }
    let Some(depth) = depth else {
        return Err(PixlError::decode(FORMAT, "a multipage TIFF with no pages"));
    };
    let Some(meta) = meta else {
        return Err(PixlError::decode(FORMAT, "internal error: page meta lost"));
    };
    let cw = canvas_w as usize;
    let mut canvas = vec![0.0f64; cw * canvas_h as usize * 4];
    for page in &collected {
        let pw = page.width as usize;
        for y in 0..page.height as usize {
            for x in 0..pw {
                let base = (y * pw + x) * page.channels as usize;
                let grey = sample_norm(&page.data, base, depth);
                let src: [f64; 4] = match page.channels {
                    1 => [grey, grey, grey, 1.0],
                    2 => [grey, grey, grey, sample_norm(&page.data, base + 1, depth)],
                    3 => [
                        grey,
                        sample_norm(&page.data, base + 1, depth),
                        sample_norm(&page.data, base + 2, depth),
                        1.0,
                    ],
                    _ => [
                        grey,
                        sample_norm(&page.data, base + 1, depth),
                        sample_norm(&page.data, base + 2, depth),
                        sample_norm(&page.data, base + 3, depth),
                    ],
                };
                let a_s = src[3].clamp(0.0, 1.0);
                let at = (y * cw + x) * 4;
                let a_b = canvas[at + 3].clamp(0.0, 1.0);
                let a_o = a_s + a_b * (1.0 - a_s);
                if a_o <= 0.0 {
                    canvas[at..at + 4].copy_from_slice(&[0.0; 4]);
                    continue;
                }
                for i in 0..3 {
                    canvas[at + i] = (a_s * src[i] + a_b * (1.0 - a_s) * canvas[at + i]) / a_o;
                }
                canvas[at + 3] = a_o;
            }
        }
    }
    let mut out: Vec<u8> = Vec::new();
    match depth {
        Depth::Eight => {
            for v in &canvas {
                out.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        Depth::Sixteen => {
            for v in &canvas {
                out.extend_from_slice(
                    &((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_ne_bytes(),
                );
            }
        }
        Depth::F32 => {
            for v in &canvas {
                out.extend_from_slice(&(*v as f32).to_ne_bytes());
            }
        }
    }
    let mut channels = 4u8;
    if !colour {
        let sample = depth.bits() as usize / 8;
        out = out
            .chunks_exact(4 * sample)
            .flat_map(|px| [&px[..sample], &px[3 * sample..]].concat())
            .collect();
        channels = 2;
    }
    super::complete(
        Image {
            width: canvas_w,
            height: canvas_h,
            channels,
            depth,
            data: out,
            meta,
        },
        FORMAT,
    )
}

/// Channel count and bit depth for the layouts PIXL reads.
///
/// The `tiff` crate labels a two-sample min-is-black image "multiband" rather
/// than grey+alpha, and PIXL's own TIFF sink writes exactly that layout (with
/// an ExtraSamples tag declaring the alpha), so it is recognised here by its
/// photometric interpretation and sample count instead.
fn channels_of<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
    colortype: ColorType,
) -> Result<(u8, u8), PixlError> {
    // ExtraSamples 1 is associated (premultiplied) alpha; PIXL's buffers
    // are straight alpha and its TIFF sink writes 2. Reading premultiplied
    // samples as straight silently darkens transparent edges, so refuse
    // by name rather than guess at an unpremultiply (alpha 0 has no colour
    // to recover). Checked here for every layout, not only the multiband
    // one whose recognition reads the tag below.
    let associated = decoder
        .find_tag(Tag::ExtraSamples)
        .ok()
        .flatten()
        .and_then(|v| v.into_u16_vec().ok())
        .is_some_and(|extra| extra.first() == Some(&1));
    if associated {
        return Err(PixlError::unsupported(
            "tiff premultiplied alpha",
            "this TIFF declares associated (premultiplied) alpha (ExtraSamples 1) and PIXL holds straight alpha — unpremultiply it, or strip the declaration if the samples are straight",
        ));
    }
    Ok(match colortype {
        ColorType::Gray(b) => (1u8, b),
        ColorType::GrayA(b) => (2u8, b),
        ColorType::RGB(b) => (3u8, b),
        ColorType::RGBA(b) => (4u8, b),
        ColorType::Multiband {
            bit_depth,
            num_samples,
        } if num_samples == 2 || num_samples == 4 => {
            let photometric = decoder
                .find_tag(Tag::PhotometricInterpretation)
                .ok()
                .flatten()
                .and_then(|v| v.into_u16().ok());
            let has_alpha = decoder
                .find_tag(Tag::ExtraSamples)
                .ok()
                .flatten()
                .and_then(|v| v.into_u16_vec().ok())
                .is_some_and(|extra| matches!(extra.first(), Some(1 | 2)));
            match (photometric, num_samples, has_alpha) {
                (Some(0 | 1), 2, true) => (2u8, bit_depth),
                (Some(2), 4, true) => (4u8, bit_depth),
                _ => {
                    return Err(PixlError::unsupported(
                        "tiff colour type",
                        format!(
                            "PIXL reads grey, grey+alpha, RGB and RGBA TIFFs; this one has {num_samples} samples with photometric {photometric:?} and no alpha declared"
                        ),
                    ));
                }
            }
        }
        other => {
            return Err(PixlError::unsupported(
                "tiff colour type",
                format!("PIXL reads grey, grey+alpha, RGB and RGBA TIFFs; this one is {other:?}"),
            ));
        }
    })
}

fn tiff_meta<R: std::io::Read + std::io::Seek>(decoder: &mut Decoder<R>, data: &[u8]) -> Meta {
    let icc = decoder
        .find_tag(Tag::Unknown(TAG_ICC))
        .ok()
        .flatten()
        .and_then(|v| v.into_u8_vec().ok())
        .filter(|b| !b.is_empty());

    let xmp = decoder
        .find_tag(Tag::Unknown(TAG_XMP))
        .ok()
        .flatten()
        .and_then(|v| v.into_u8_vec().ok())
        .filter(|b| !b.is_empty());

    // Photoshop writes this tag as LONGs; the crate only hands back the bytes
    // of a BYTE/UNDEFINED field, so a LONG-typed stream is not carried.
    let iptc = decoder
        .find_tag(Tag::Unknown(TAG_IPTC))
        .ok()
        .flatten()
        .and_then(|v| v.into_u8_vec().ok())
        .filter(|b| !b.is_empty());

    Meta {
        exif: crate::exif::blob_from_tiff(data),
        icc,
        xmp,
        cicp: None,
        iptc,
        peak_nits: None,
        frame_average_nits: None,
        linear_hdr: false,
        chroma_siting: None,
        camera_planes: None,
    }
}

/// What the file says about its own encoding: compression, predictor and
/// planar configuration, from the first directory.
pub(crate) fn tiff_info(data: &[u8]) -> Result<TiffInfo, PixlError> {
    let mut decoder = Decoder::new(Cursor::new(data)).map_err(|e| PixlError::decode(FORMAT, e))?;
    let read_u16 =
        |decoder: &mut Decoder<Cursor<&[u8]>>, tag: Tag, absent: u16| match decoder.find_tag(tag) {
            Ok(Some(v)) => v.into_u16().map_err(|e| PixlError::decode(FORMAT, e)),
            Ok(None) => Ok(absent),
            Err(e) => Err(PixlError::decode(FORMAT, e)),
        };
    // Anything but none/LZW/Deflate decodes (when the crate can) but has no
    // `Encode::Tiff` to reproduce it; the raw tag is kept so the caller can name it.
    let compression_tag = read_u16(&mut decoder, Tag::Compression, 1)?;
    let compression = match compression_tag {
        1 => Some(TiffCompression::None),
        5 => Some(TiffCompression::Lzw),
        8 | 32946 => Some(TiffCompression::Deflate),
        _ => None,
    };
    let predictor = read_u16(&mut decoder, Tag::Predictor, 1)?;
    let planar = read_u16(&mut decoder, Tag::PlanarConfiguration, 1)? == 2;
    Ok(TiffInfo {
        compression,
        compression_tag,
        predictor,
        planar,
    })
}

/// Geometry and metadata without decoding pixels. A multipage file
/// probes as its composite (`composite_pages`): the largest page's
/// dimensions, 4 channels (2 when every page is grey), the pages' common
/// depth — differing page depths refuse here as they do at decode.
/// Reduced-resolution directories are not pages.
pub fn probe_tiff(data: &[u8]) -> Result<(u32, u32, u8, Depth, u8, Meta), PixlError> {
    let mut decoder = Decoder::new(Cursor::new(data)).map_err(|e| PixlError::decode(FORMAT, e))?;
    let (mut width, mut height) = (0u32, 0u32);
    let mut first_channels = 0u8;
    let mut common: Option<(Depth, u8)> = None;
    let mut meta: Option<Meta> = None;
    let mut pages = 0usize;
    let mut colour = false;
    let mut index = 0;
    loop {
        if directory_of(&mut decoder, index)? == Directory::Reduced {
            if !decoder.more_images() {
                break;
            }
            decoder
                .next_image()
                .map_err(|e| PixlError::decode(FORMAT, e))?;
            index += 1;
            continue;
        }
        let (w, h) = decoder
            .dimensions()
            .map_err(|e| PixlError::decode(FORMAT, e))?;
        width = width.max(w);
        height = height.max(h);
        let colortype = decoder
            .colortype()
            .map_err(|e| PixlError::decode(FORMAT, e))?;
        let (channels, bits) = channels_of(&mut decoder, colortype)?;
        if pages == 0 {
            first_channels = channels;
        }
        colour |= channels >= 3;
        // SampleFormat 3 is IEEE float (one value per sample, or one for all);
        // PIXL reads 32-bit float as f32.
        let float = decoder
            .find_tag(Tag::SampleFormat)
            .ok()
            .flatten()
            .and_then(|v| v.into_u16_vec().ok())
            .and_then(|v| v.first().copied())
            == Some(3);
        // The depth probe reports is the decoded buffer's storage width, so it
        // is exactly the set the decoder accepts: a 12-bit (or 1/2/4-bit, or
        // 16-bit-float) TIFF used to probe as Sixteen/Eight/F32-by-bucket and
        // then refuse at decode. Refuse here, by the decoder's own names.
        let depth = match (float, bits) {
            (true, 32) => Depth::F32,
            (false, 8) => Depth::Eight,
            (false, 16) => Depth::Sixteen,
            (true, b) => {
                return Err(PixlError::unsupported(
                    "tiff sample format",
                    format!(
                        "PIXL reads 8- and 16-bit integer and 32-bit float TIFFs; this one is {b}-bit float"
                    ),
                ));
            }
            (false, b) => {
                return Err(PixlError::unsupported(
                    "tiff bit depth",
                    format!(
                        "PIXL reads 8- and 16-bit integer and 32-bit float TIFFs, this one is {b}-bit"
                    ),
                ));
            }
        };
        match common {
            None => common = Some((depth, bits)),
            Some((d, b)) if d != depth || b != bits => {
                return Err(PixlError::unsupported(
                    "tiff layered page depth",
                    "this TIFF's pages do not share one depth, so they cannot composite — write the layers at one depth",
                ));
            }
            _ => {}
        }
        // As `composite_pages` picks: the first page, or the first colour one.
        if meta.is_none() || (channels >= 3 && first_channels < 3) {
            meta = Some(tiff_meta(&mut decoder, data));
            if channels >= 3 {
                first_channels = channels;
            }
        }
        pages += 1;
        if !decoder.more_images() {
            break;
        }
        decoder
            .next_image()
            .map_err(|e| PixlError::decode(FORMAT, e))?;
        index += 1;
    }
    let Some((depth, bits)) = common else {
        return Err(PixlError::decode(FORMAT, "a TIFF with no directory"));
    };
    let Some(meta) = meta else {
        return Err(PixlError::decode(FORMAT, "internal error: TIFF meta lost"));
    };
    let channels = match (pages > 1, colour) {
        (false, _) => first_channels,
        (true, true) => 4,
        (true, false) => 2,
    };
    Ok((width, height, channels, depth, bits, meta))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal 2×1 RGB TIFF with `BitsPerSample` count 3 (out of line)
    /// and, when `float`, SampleFormat 3.
    fn tiff_of(bits: u16, float: bool) -> Vec<u8> {
        const SHORT: u16 = 3;
        const LONG: u16 = 4;
        let short = |v: u16| {
            let mut b = [0u8; 4];
            b[..2].copy_from_slice(&v.to_le_bytes());
            b
        };
        let long = |v: u32| v.to_le_bytes();
        let n = if float { 9 } else { 8 };
        let bits_at = 8 + 2 + n * 12 + 4;
        let mut entries: Vec<(u16, u16, u32, [u8; 4])> = vec![
            (256, LONG, 1, long(2)),
            (257, LONG, 1, long(1)),
            (258, SHORT, 3, long(bits_at as u32)),
            (259, SHORT, 1, short(1)),
            (262, SHORT, 1, short(2)),
            (273, LONG, 1, long(0)),
            (277, SHORT, 1, short(3)),
            (279, LONG, 1, long(0)),
        ];
        if float {
            entries.push((339, SHORT, 1, short(3))); // SampleFormat: float
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"II\x2a\x00\x08\x00\x00\x00");
        bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, value) in &entries {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&ty.to_le_bytes());
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend_from_slice(value);
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(bytes.len(), bits_at);
        for _ in 0..3 {
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn probe_refuses_the_depths_decode_refuses() {
        for (bits, float, want) in [
            (8u16, false, Ok(Depth::Eight)),
            (16, false, Ok(Depth::Sixteen)),
            (32, true, Ok(Depth::F32)),
            (12, false, Err("tiff bit depth")),
            (1, false, Err("tiff bit depth")),
            (4, false, Err("tiff bit depth")),
            (16, true, Err("tiff sample format")),
            (64, true, Err("tiff sample format")),
        ] {
            let bytes = tiff_of(bits, float);
            match (probe_tiff(&bytes), want) {
                (Ok((_, _, _, depth, got_bits, _)), Ok(want)) => {
                    assert_eq!(depth, want, "{bits}-bit float={float}");
                    assert_eq!(got_bits, bits as u8);
                }
                (Err(PixlError::Unsupported { ref operation, .. }), Err(want)) => {
                    assert_eq!(operation, want, "{bits}-bit float={float}");
                }
                (other, want) => panic!("{bits}-bit float={float}: {other:?} want {want:?}"),
            }
        }
    }

    fn image(width: u32, height: u32, channels: u8, depth: Depth, data: Vec<u8>) -> Image {
        Image {
            width,
            height,
            channels,
            depth,
            data,
            meta: Meta {
                exif: None,
                icc: None,
                xmp: None,
                cicp: None,
                iptc: None,
                peak_nits: None,
                frame_average_nits: None,
                linear_hdr: false,
                chroma_siting: None,
                camera_planes: None,
            },
        }
    }

    /// A TIFF of one directory: `tags` (number, type 3 SHORT or 4 LONG,
    /// values) and its strips or tiles, whose offsets and lengths are added
    /// under `at` (273 and 279 for strips, 324 and 325 for tiles).
    fn tiff_with(
        big: bool,
        mut tags: Vec<(u16, u16, Vec<u32>)>,
        at: [u16; 2],
        chunks: &[Vec<u8>],
    ) -> Vec<u8> {
        let w16 = |v: u16| {
            if big {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        let w32 = |v: u32| {
            if big {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        let lengths: Vec<u32> = chunks.iter().map(|c| c.len() as u32).collect();
        tags.push((at[0], 4, vec![0; chunks.len()]));
        tags.push((at[1], 4, lengths.clone()));
        tags.sort_by_key(|t| t.0);
        let size = |ty: u16, n: usize| if ty == 3 { 2 * n } else { 4 * n };
        let mut extra_at = 8 + 2 + tags.len() * 12 + 4;
        let data_at = extra_at
            + tags
                .iter()
                .map(|(_, ty, v)| size(*ty, v.len()))
                .filter(|&n| n > 4)
                .sum::<usize>();
        let mut next = data_at as u32;
        for tag in &mut tags {
            if tag.0 == at[0] {
                tag.2 = lengths
                    .iter()
                    .map(|n| {
                        next += n;
                        next - n
                    })
                    .collect();
            }
        }
        let mut out = if big {
            b"MM\0*".to_vec()
        } else {
            b"II*\0".to_vec()
        };
        out.extend(w32(8));
        out.extend(w16(tags.len() as u16));
        let mut extra = Vec::new();
        for (tag, ty, values) in &tags {
            out.extend(w16(*tag));
            out.extend(w16(*ty));
            out.extend(w32(values.len() as u32));
            let mut field: Vec<u8> = values
                .iter()
                .flat_map(|&v| {
                    if *ty == 3 {
                        w16(v as u16).to_vec()
                    } else {
                        w32(v).to_vec()
                    }
                })
                .collect();
            if field.len() > 4 {
                out.extend(w32(extra_at as u32));
                extra_at += field.len();
                extra.append(&mut field);
            } else {
                field.resize(4, 0);
                out.extend(field);
            }
        }
        out.extend(w32(0));
        out.extend(extra);
        for chunk in chunks {
            out.extend(chunk);
        }
        out
    }

    /// The baseline tags of a `width × height` picture.
    fn tags(
        width: u32,
        height: u32,
        bits: u32,
        spp: u32,
        photometric: u32,
    ) -> Vec<(u16, u16, Vec<u32>)> {
        vec![
            (256, 4, vec![width]),
            (257, 4, vec![height]),
            (258, 3, vec![bits; spp as usize]),
            (262, 3, vec![photometric]),
            (277, 3, vec![spp]),
        ]
    }

    const STRIPS: [u16; 2] = [273, 279];

    #[test]
    fn reader_variants_decode_to_the_samples_the_file_states() {
        let native = |v: &[u16]| v.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>();
        let with = |mut t: Vec<(u16, u16, Vec<u32>)>, extra: &[(u16, u32)]| {
            t.extend(extra.iter().map(|&(tag, v)| (tag, 3, vec![v])));
            t
        };
        let rows_per_strip = |t, n| with(t, &[(278, n)]);
        let deflate = |data: &[u8]| {
            use std::io::Write;
            let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
            z.write_all(data).unwrap();
            z.finish().unwrap()
        };
        let rgb = |t| rows_per_strip(t, 1);
        type Case = (&'static str, Vec<u8>, u8, Depth, Vec<u8>);
        let cases: Vec<Case> = vec![
            (
                "big-endian 16-bit RGB",
                tiff_with(
                    true,
                    rgb(tags(1, 1, 16, 3, 2)),
                    STRIPS,
                    &[vec![0x12, 0x34, 0, 1, 0xff, 0xfe]],
                ),
                3,
                Depth::Sixteen,
                native(&[0x1234, 1, 0xfffe]),
            ),
            (
                "WhiteIsZero grey",
                tiff_with(
                    false,
                    rows_per_strip(tags(3, 1, 8, 1, 0), 1),
                    STRIPS,
                    &[vec![0, 55, 255]],
                ),
                1,
                Depth::Eight,
                vec![255, 200, 0],
            ),
            (
                "grey and alpha",
                tiff_with(
                    false,
                    with(tags(2, 1, 8, 2, 1), &[(278, 1), (338, 2)]),
                    STRIPS,
                    &[vec![1, 2, 3, 4]],
                ),
                2,
                Depth::Eight,
                vec![1, 2, 3, 4],
            ),
            (
                "planar 8-bit RGB",
                tiff_with(
                    false,
                    with(tags(2, 2, 8, 3, 2), &[(278, 2), (284, 2)]),
                    STRIPS,
                    &[vec![1, 2, 3, 4], vec![11, 12, 13, 14], vec![21, 22, 23, 24]],
                ),
                3,
                Depth::Eight,
                vec![1, 11, 21, 2, 12, 22, 3, 13, 23, 4, 14, 24],
            ),
            (
                "planar 16-bit RGB",
                tiff_with(
                    false,
                    with(tags(2, 1, 16, 3, 2), &[(278, 1), (284, 2)]),
                    STRIPS,
                    &[vec![1, 0, 2, 0], vec![3, 0, 4, 0], vec![5, 0, 6, 0]],
                ),
                3,
                Depth::Sixteen,
                native(&[1, 3, 5, 2, 4, 6]),
            ),
            (
                // Horizontal differencing: each sample less the one before.
                "Deflate with predictor 2",
                tiff_with(
                    false,
                    with(tags(3, 1, 8, 1, 1), &[(278, 1), (259, 8), (317, 2)]),
                    STRIPS,
                    &[deflate(&[10, 5, 250])],
                ),
                1,
                Depth::Eight,
                vec![10, 15, 9],
            ),
            (
                // A 16×16 tile holds a 3×1 picture, padded.
                "tiled",
                tiff_with(
                    false,
                    with(tags(3, 1, 8, 1, 1), &[(322, 16), (323, 16)]),
                    [324, 325],
                    &[{
                        let mut t = vec![4, 5, 6];
                        t.resize(256, 0);
                        t
                    }],
                ),
                1,
                Depth::Eight,
                vec![4, 5, 6],
            ),
        ];
        for (what, file, channels, depth, want) in cases {
            let img =
                decode_tiff_capped(&file, Cap::NONE).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!((img.channels, img.depth), (channels, depth), "{what}");
            assert_eq!(img.data, want, "{what}");
            let (_, _, probed, probed_depth, _, _) = probe_tiff(&file).unwrap();
            assert_eq!((probed, probed_depth), (channels, depth), "{what}");
        }
    }

    #[test]
    fn colour_models_pixl_does_not_read_are_refused() {
        // YCbCr, a palette and CMYK: TIFF 6.0's photometrics 6, 3 and 5.
        for (spp, photometric) in [(3, 6), (1, 3), (4, 5)] {
            let mut t = tags(1, 1, 8, spp, photometric);
            t.push((278, 4, vec![1]));
            if photometric == 3 {
                t.push((320, 3, vec![0; 768]));
            }
            let file = tiff_with(false, t, STRIPS, &[vec![0; spp as usize]]);
            assert!(probe_tiff(&file).is_err(), "photometric {photometric}");
            assert!(
                decode_tiff_capped(&file, Cap::NONE).is_err(),
                "photometric {photometric}"
            );
        }
    }

    /// ExtraSamples 1 is premultiplied alpha, and PIXL holds straight.
    #[test]
    fn an_associated_alpha_tiff_is_refused_not_read_as_straight() {
        let mut t = tags(2, 1, 8, 4, 2);
        t.extend([(278, 4, vec![1]), (338, 3, vec![1])]);
        let file = tiff_with(false, t, STRIPS, &[vec![128, 0, 0, 128, 0, 128, 0, 255]]);
        match decode_tiff_capped(&file, Cap::NONE) {
            Err(PixlError::Unsupported { ref operation, .. }) => {
                assert_eq!(operation, "tiff premultiplied alpha");
            }
            other => panic!("associated alpha must refuse as Unsupported, got {other:?}"),
        }
    }

    /// 4e9 × 4e9 × 4 samples overflows `usize`: refused, not wrapped.
    #[test]
    fn a_forged_huge_header_is_refused_not_wrapped() {
        let mut t = tags(4_000_000_000, 4_000_000_000, 8, 4, 2);
        t.push((278, 4, vec![4_000_000_000]));
        let file = tiff_with(false, t, STRIPS, &[Vec::new()]);
        match decode_tiff_capped(&file, Cap::NONE) {
            Err(PixlError::Decode { .. }) => {}
            other => panic!("a forged header must refuse as Decode, got {other:?}"),
        }
    }

    /// The `tiff` crate's own limit on one strip is 128 MiB.
    #[test]
    fn a_single_strip_over_128_mib_decodes() {
        let (width, height) = (16384u32, 8193u32);
        let strip = vec![7u8; width as usize * height as usize];
        let mut t = tags(width, height, 8, 1, 1);
        t.push((278, 4, vec![height]));
        let file = tiff_with(false, t, STRIPS, &[strip]);
        let img = decode_tiff_capped(&file, Cap::NONE).unwrap();
        assert_eq!((img.width, img.height), (width, height));
        assert!(img.data.iter().all(|&v| v == 7));
    }

    #[test]
    fn composite_pages_stacks_file_order_source_over() {
        // Bottom (first page): opaque RGB red, red. Top: RGBA green at
        // alpha 128 over pixel 0, fully transparent blue over pixel 1.
        let bottom = image(2, 1, 3, Depth::Eight, vec![255, 0, 0, 255, 0, 0]);
        let top = image(2, 1, 4, Depth::Eight, vec![0, 255, 0, 128, 0, 0, 255, 0]);
        let out = composite_pages(vec![bottom, top]).unwrap();
        assert_eq!((out.width, out.height, out.channels), (2, 1, 4));
        // (127/255)·255 = 127 red under half-alpha green; pixel 1 untouched.
        assert_eq!(out.data, vec![127, 128, 0, 255, 255, 0, 0, 255]);

        // Grey pages replicate to RGB; a smaller top page covers only its
        // own corner of the largest page's canvas.
        let bottom = image(2, 1, 1, Depth::Eight, vec![10, 20]);
        let top = image(1, 1, 2, Depth::Eight, vec![200, 255]);
        let out = composite_pages(vec![bottom, top]).unwrap();
        assert_eq!((out.channels, out.data), (2, vec![200, 255, 20, 255]));
    }

    #[test]
    fn composite_pages_refuses_mixed_depths_by_name() {
        let a = image(1, 1, 3, Depth::Eight, vec![0, 0, 0]);
        let b = image(1, 1, 3, Depth::Sixteen, vec![0; 6]);
        match composite_pages(vec![a, b]) {
            Err(PixlError::Unsupported { ref operation, .. }) => {
                assert_eq!(operation, "tiff layered page depth");
            }
            other => panic!("mixed depths must refuse as Unsupported, got {other:?}"),
        }
    }

    /// A hand-built two-page uncompressed TIFF: page 1 opaque RGB (red ×2),
    /// page 2 RGBA (half-alpha green, transparent blue). Layout is fixed:
    /// header, IFD1 (9 entries), its BitsPerSample array, its strip, IFD2
    /// (10 entries), its array, its strip.
    fn two_page_tiff() -> Vec<u8> {
        const SHORT: u16 = 3;
        const LONG: u16 = 4;
        let short = |v: u16| {
            let mut b = [0u8; 4];
            b[..2].copy_from_slice(&v.to_le_bytes());
            b
        };
        let long = |v: u32| v.to_le_bytes();
        // IFD1 at 8, 114 bytes; bits1 at 122 (6 bytes); strip1 at 128 (6).
        // IFD2 at 134, 126 bytes; bits2 at 260 (8 bytes); strip2 at 268 (8).
        let ifd2_at = 134u32;
        let entries1: [(u16, u16, u32, [u8; 4]); 9] = [
            (256, LONG, 1, long(2)),
            (257, LONG, 1, long(1)),
            (258, SHORT, 3, long(122)),
            (259, SHORT, 1, short(1)),
            (262, SHORT, 1, short(2)),
            (273, LONG, 1, long(128)),
            (277, SHORT, 1, short(3)),
            (278, LONG, 1, long(1)),
            (279, LONG, 1, long(6)),
        ];
        let entries2: [(u16, u16, u32, [u8; 4]); 10] = [
            (256, LONG, 1, long(2)),
            (257, LONG, 1, long(1)),
            (258, SHORT, 4, long(260)),
            (259, SHORT, 1, short(1)),
            (262, SHORT, 1, short(2)),
            (273, LONG, 1, long(268)),
            (277, SHORT, 1, short(4)),
            (278, LONG, 1, long(1)),
            (279, LONG, 1, long(8)),
            (338, SHORT, 1, short(2)), // ExtraSamples: unassociated alpha
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"II\x2a\x00\x08\x00\x00\x00");
        bytes.extend_from_slice(&(entries1.len() as u16).to_le_bytes());
        for (tag, ty, count, value) in entries1 {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&ty.to_le_bytes());
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend_from_slice(&value);
        }
        bytes.extend_from_slice(&ifd2_at.to_le_bytes());
        assert_eq!(bytes.len(), 122);
        for _ in 0..3 {
            bytes.extend_from_slice(&8u16.to_le_bytes());
        }
        bytes.extend_from_slice(&[255, 0, 0, 255, 0, 0]);
        assert_eq!(bytes.len(), 134);
        bytes.extend_from_slice(&(entries2.len() as u16).to_le_bytes());
        for (tag, ty, count, value) in entries2 {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&ty.to_le_bytes());
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend_from_slice(&value);
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(bytes.len(), 260);
        for _ in 0..4 {
            bytes.extend_from_slice(&8u16.to_le_bytes());
        }
        bytes.extend_from_slice(&[0, 255, 0, 128, 0, 0, 255, 0]);
        assert_eq!(bytes.len(), 276);
        bytes
    }

    #[test]
    fn a_two_page_tiff_composites_in_file_order() {
        let bytes = two_page_tiff();
        let img = decode_tiff_capped(&bytes, Cap::NONE).expect("a layered TIFF decodes");
        assert_eq!((img.width, img.height, img.channels), (2, 1, 4));
        assert_eq!(img.depth, Depth::Eight);
        assert_eq!(img.data, vec![127, 128, 0, 255, 255, 0, 0, 255]);

        // Probe reports the composite's geometry.
        let (w, h, ch, depth, _, _) = probe_tiff(&bytes).unwrap();
        assert_eq!((w, h, ch, depth), (2, 1, 4, Depth::Eight));

        // A raster ref still refuses the multipage file by its field.
        match decode_tiff_raster(&bytes, Cap::NONE, "mask.raster") {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "mask.raster"),
            other => panic!("a raster ref must refuse multipage, got {other:?}"),
        }
    }
}
