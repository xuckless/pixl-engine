//! HEIF-family output: AVIF via AV1. HEIC (HEVC) is read but never written.
//!
//! The encoder is a plug-in inside libheif: a build without the AV1 encoder
//! (aom) will parse AVIF happily and still refuse to write one. That case is
//! `EncoderUnavailable`, not a generic encode failure, so a caller can tell
//! "your build is missing a codec" apart from "your image was rejected".
//!
//! The sink calls libheif's C API directly (`super::heif_sys`), because what it
//! must state has no setter in libheif-rs: the output `nclx` profile — which is
//! both the matrix libheif converts RGB to Y/Cb/Cr with and the box that tells
//! a decoder how to convert back, so the two cannot disagree — and the content
//! light level. The matrix is the caller's (`YCbCrMatrix`); the box always
//! states it, beside an ICC profile when there is one.

use libheif_sys as lh;

pub use super::Params;
pub(crate) use super::TmapGainMap;
use super::heif_sys::{self, Context, Encoder, Library, Nclx, Options, encode_err};
use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::Meta;
use crate::request::{self, AvifTiling, Chroma, Depth};

/// The name errors give the encoder.
const ENCODER: &str = "avif";

/// H.273 "unspecified": what the `nclx` box says about primaries and transfer
/// when an ICC profile, written beside it, is the colour description.
const UNSPECIFIED: u16 = 2;

pub fn encode(img: &Image, params: &Params, meta: &Meta) -> Result<Vec<u8>, PixlError> {
    encode_file(img, params, meta, None, Cancel::NONE)
}

/// The primary, and a gain map with it when one is given: the map encoded
/// as a second image (hidden), a `tmap` item referencing base and map, and
/// the `altr` group that offers the tone-mapped rendition first.
///
/// `cancel` is looked at between the tiles of a grid (never inside a coded
/// image): a cancelled call returns `Cancelled { stage: "encode" }` and
/// builds no file.
pub(crate) fn encode_file(
    img: &Image,
    params: &Params,
    meta: &Meta,
    gain_map: Option<TmapGainMap<'_>>,
    cancel: Cancel<'_>,
) -> Result<Vec<u8>, PixlError> {
    encode_file_oriented(img, params, meta, gain_map, 1, cancel)
}

/// `encode_file`, with libheif stating `orientation` (EXIF values) as
/// `irot`/`imir` boxes; the sink always writes 1, libheif's default, and
/// the tests make the turned files an iPhone writes with it.
fn encode_file_oriented(
    img: &Image,
    params: &Params,
    meta: &Meta,
    gain_map: Option<TmapGainMap<'_>>,
    orientation: u32,
    cancel: Cancel<'_>,
) -> Result<Vec<u8>, PixlError> {
    let encoder_name = ENCODER;
    super::ensure_complete(img, encoder_name)?;

    let high_depth = params.bit_depth > 8;
    if high_depth && img.depth != Depth::Sixteen {
        return Err(PixlError::unsupported(
            "8-bit buffer → high-depth heif",
            format!(
                "{}-bit output needs 16-bit samples to narrow from — set pixel.depth to Depth::Sixteen",
                params.bit_depth
            ),
        ));
    }
    if !high_depth && img.depth != Depth::Eight {
        return Err(PixlError::unsupported(
            "16-bit → 8-bit heif",
            "8-bit output needs an 8-bit buffer — set pixel.depth to Depth::Eight, or raise encode.bit_depth",
        ));
    }

    let alpha = match img.channels {
        3 => false,
        4 => true,
        n => {
            return Err(PixlError::unsupported(
                "heif channels",
                format!(
                    "{encoder_name} output takes 3 (RGB) or 4 (RGBA) channels, got {n} — set pixel.channels"
                ),
            ));
        }
    };

    // Lossless AV1 has to keep full chroma resolution. Saying so beats
    // emitting something that is not lossless.
    if params.lossless && params.chroma != Chroma::Yuv444 {
        return Err(PixlError::unsupported(
            "lossless heif with subsampled chroma",
            "lossless output must keep full chroma resolution — set encode.chroma to Chroma::Yuv444",
        ));
    }

    request::check_lossless_tune(params.lossless, params.tune)?;

    // The layout against this buffer: `convert` checked it before the pixel
    // work, and the sink holds for any caller.
    let tiling = params.tiling;
    request::check_avif_tiling(tiling, params.chroma, img.width, img.height, img.channels)?;
    if gain_map.is_some() && tiling != AvifTiling::Single {
        return Err(PixlError::invalid(
            "encode.tiling",
            "a gain map beside a grid is not written — set encode.tiling to AvifTiling::Single",
        ));
    }

    let err = encode_err(encoder_name);
    let library = Library::new().map_err(&err)?;
    let ctx = Context::new(&library).map_err(&err)?;
    // An encoder as the request states it. A grid makes one per tile:
    // libheif's aom plug-in (1.21) keeps a coded image's codec state until
    // the encoder object is released, so one encoder over every tile holds
    // all of them at once — more than the single image would.
    let configured = || -> Result<Encoder<'_>, PixlError> {
        let encoder = ctx
            .encoder(lh::heif_compression_format_heif_compression_AV1)
            .map_err(|e| PixlError::EncoderUnavailable {
                encoder: encoder_name.into(),
                detail: format!("libheif has no AV1 encoder: {e}"),
            })?;
        if params.lossless {
            encoder.set_lossless(true).map_err(&err)?;
        } else {
            encoder.set_lossy_quality(params.quality).map_err(&err)?;
        }
        apply_encoder_params(&encoder, params, encoder_name)?;
        Ok(encoder)
    };
    let encoder = configured()?;

    // The colour description. The `nclx` box is always written, because it
    // is the only place the matrix is stated and a decoder converts back
    // with whatever it says: its primaries and transfer are the CICP code
    // points when the output has them, "unspecified" otherwise — then an ICC
    // profile, in its own `colr` box beside it, is the description.
    let (primaries, transfer) = match meta.cicp {
        Some(c) => (c.primaries as u16, c.transfer as u16),
        None => (UNSPECIFIED, UNSPECIFIED),
    };
    let nclx = Nclx::new(primaries, transfer, params.matrix.code() as u16, true)
        .map_err(|e| PixlError::metadata("cicp", e))?;
    // What every coded image states about itself: the ICC profile, and
    // MaxCLL and MaxFALL as the PNG sink writes `cLLI`, whenever a peak is
    // stated (measured on the HDR pixels this conversion produced, or the
    // source's own when nothing moved them).
    let describe = |image: &mut heif_sys::Image| -> Result<(), PixlError> {
        if let Some(icc) = &meta.icc {
            image
                .set_icc(icc)
                .map_err(|e| PixlError::metadata("icc", e))?;
        }
        if let Some(peak) = meta.peak_nits.filter(|n| *n > 0.0) {
            let fall = meta.frame_average_nits.filter(|n| *n > 0.0).unwrap_or(0.0);
            image.set_content_light_level(nits_u16(peak), nits_u16(fall));
        }
        Ok(())
    };
    let mut options = Options::new(alpha, &nclx).map_err(&err)?;
    if orientation != 1 {
        options.set_image_orientation(orientation);
    }
    let handle = match tiling {
        AvifTiling::Single => {
            let mut image =
                heif_sys::Image::interleaved(img.width, img.height, alpha, params.bit_depth)
                    .map_err(&err)?;
            write_plane(
                &mut image,
                img,
                (0, 0),
                (img.width, img.height),
                params.bit_depth,
                encoder_name,
            )?;
            describe(&mut image)?;
            ctx.encode_image(&image, &encoder, &options).map_err(&err)?
        }
        AvifTiling::Grid { tile } => {
            // A `grid` item over tiles encoded one after another, each from
            // an image of its own, so one tile is all that is held beside
            // the frame. The tile at (0, 0) goes first: libheif copies its
            // colour properties to the grid item.
            let (columns, rows) = request::avif_grid(img.width, img.height, tile);
            let grid = ctx
                .add_grid(img.width, img.height, columns, rows, &options)
                .map_err(&err)?;
            for row in 0..rows {
                for column in 0..columns {
                    cancel.check("encode")?;
                    let mut image =
                        heif_sys::Image::interleaved(tile, tile, false, params.bit_depth)
                            .map_err(&err)?;
                    write_plane(
                        &mut image,
                        img,
                        (column * tile, row * tile),
                        (tile, tile),
                        params.bit_depth,
                        encoder_name,
                    )?;
                    describe(&mut image)?;
                    let encoder = configured()?;
                    ctx.add_tile(&grid, column, row, &image, &encoder)
                        .map_err(|e| {
                            PixlError::encode(
                                encoder_name,
                                format!("tile {column}, {row} of {columns} x {rows}: {e}"),
                            )
                        })?;
                }
            }
            // libheif makes the first image it encodes the primary item, and
            // that was a tile.
            ctx.set_primary(&grid).map_err(&err)?;
            grid
        }
    };

    if let Some(exif) = &meta.exif {
        // The bare TIFF block: libheif finds its header and writes the item's
        // 4-byte offset to it (0). Handed JXL's form (a zero offset first),
        // it found the header 4 bytes in and wrote offset 4 over four zero
        // bytes — valid, but not what a reader that skips the offset field
        // without reading it expects (Pass 73).
        ctx.add_exif(&handle, exif)
            .map_err(|e| PixlError::metadata("exif", e))?;
    }
    if let Some(xmp) = &meta.xmp {
        ctx.add_xmp(&handle, xmp)
            .map_err(|e| PixlError::metadata("xmp", e))?;
    }
    if let Some(iptc) = &meta.iptc {
        // libheif's documented convention for an IIM stream: item type `iptc`
        // and no content type. The decoder looks for exactly that.
        ctx.add_generic(&handle, iptc, "iptc")
            .map_err(|e| PixlError::metadata("iptc", e))?;
    }
    let items = match gain_map {
        Some(g) => Some(add_gain_map(
            &ctx,
            &encoder,
            handle.item_id(),
            img,
            params,
            &g,
        )?),
        None => None,
    };
    drop(handle);
    let file = ctx.write().map_err(&err)?;
    match items {
        Some((tmap, base, map)) => {
            crate::gainmap::heif_boxes::finish_gain_map_file(file, tmap, base, map)
        }
        None => Ok(file),
    }
}

/// Encode the map image and add the `tmap` item; the three item IDs
/// (tmap, base, map) for the box surgery libheif has no API for.
fn add_gain_map(
    ctx: &Context<'_>,
    encoder: &Encoder<'_>,
    base_id: u32,
    img: &Image,
    params: &Params,
    g: &TmapGainMap<'_>,
) -> Result<(u32, u32, u32), PixlError> {
    let name = ENCODER;
    let err = |e: String| PixlError::encode(name, format!("gain map: {e}"));
    let made = g.made;
    encoder.set_lossless(false).map_err(err)?;
    encoder.set_lossy_quality(made.quality).map_err(err)?;
    let mut image = if made.channels == 1 {
        heif_sys::Image::grey8(made.width, made.height)
    } else {
        heif_sys::Image::interleaved(made.width, made.height, false, 8)
    }
    .map_err(err)?;
    {
        let (plane, stride) = image.plane_mut(made.height).map_err(err)?;
        let row = made.width as usize * made.channels as usize;
        for (y, src) in made.samples.chunks_exact(row).enumerate() {
            plane[y * stride..y * stride + row].copy_from_slice(src);
        }
    }
    // The map is not colour: "unspecified" primaries and transfer, as an
    // iPhone writes it; a three-channel one is converted with the base's
    // matrix, a grey one has no chroma to convert.
    let matrix = if made.channels == 1 {
        UNSPECIFIED
    } else {
        params.matrix.code() as u16
    };
    let nclx = Nclx::new(UNSPECIFIED, UNSPECIFIED, matrix, true).map_err(err)?;
    let options = Options::new(false, &nclx).map_err(err)?;
    let map = ctx.encode_image(&image, encoder, &options).map_err(err)?;
    let map_id = map.item_id();
    drop(map);

    let tmap_id = ctx
        .add_item(b"tmap", &crate::gainmap::iso::tmap_item(&made.metadata))
        .map_err(err)?;
    ctx.add_references(b"dimg", tmap_id, &[base_id, map_id])
        .map_err(err)?;
    // The rendition's size (a full box: version and flags first), and its
    // colour: Rec.2020 with the master's transfer, full range.
    let mut ispe = vec![0u8; 4];
    ispe.extend_from_slice(&img.width.to_be_bytes());
    ispe.extend_from_slice(&img.height.to_be_bytes());
    ctx.add_property(tmap_id, b"ispe", &ispe, false)
        .map_err(err)?;
    let mut colr = b"nclx".to_vec();
    colr.extend_from_slice(&9u16.to_be_bytes());
    colr.extend_from_slice(&u16::from(g.alternate_transfer).to_be_bytes());
    colr.extend_from_slice(&0u16.to_be_bytes());
    colr.push(0x80);
    ctx.add_property(tmap_id, b"colr", &colr, true)
        .map_err(err)?;
    ctx.add_compatible_brand(b"tmap");
    Ok((tmap_id, base_id, map_id))
}

/// A luminance in cd/m² as `clli` stores it: a whole number, at most 65535.
fn nits_u16(v: f32) -> u16 {
    v.round().clamp(0.0, 65535.0) as u16
}

/// Set the named parameters on the backing plug-in.
///
/// The parameter list is a property of how libheif was built, so it is read
/// at runtime rather than hardcoded. Every parameter here is the caller's
/// statement, so a missing one is an error, never a skip: skipping `chroma`
/// wrote subsampled pixels under a lossless/full-chroma report.
fn apply_encoder_params(
    encoder: &Encoder<'_>,
    params: &Params,
    encoder_name: &str,
) -> Result<(), PixlError> {
    let available = encoder.parameter_names();

    // The AV1 encoder's parameters are the caller's statements, so a plug-in
    // that does not offer one is refused by name: skipping it would write a
    // file encoded some other way than the request said. (libheif can be
    // built with another AV1 encoder than aom, whose parameters differ.)
    let need = |name: &str, field: &str| -> Result<(), PixlError> {
        if available.iter().any(|n| n == name) {
            return Ok(());
        }
        Err(PixlError::EncoderUnavailable {
            encoder: encoder_name.into(),
            detail: format!(
                "libheif's AV1 encoder ({}) has no `{name}` parameter, so {field} cannot be honoured; this build's encoder is not aom",
                encoder.name()
            ),
        })
    };
    need("chroma", "encode.chroma")?;
    encoder
        .set_parameter_string("chroma", params.chroma.as_param())
        .map_err(|e| PixlError::encode(encoder_name, format!("setting chroma subsampling: {e}")))?;
    need("speed", "encode.speed")?;
    encoder
        .set_parameter_integer("speed", params.speed as i32)
        .map_err(|e| PixlError::encode(encoder_name, format!("setting speed: {e}")))?;
    need("threads", "encode.threads")?;
    encoder
        .set_parameter_integer("threads", params.threads as i32)
        .map_err(|e| PixlError::encode(encoder_name, format!("setting threads: {e}")))?;
    need("tune", "encode.tune")?;
    encoder
        .set_parameter_string("tune", params.tune.as_param())
        .map_err(|e| PixlError::EncoderUnavailable {
            encoder: encoder_name.into(),
            detail: format!(
                "libheif's AV1 encoder ({}) refused encode.tune {:?}: {e}",
                encoder.name(),
                params.tune
            ),
        })?;
    Ok(())
}

/// Copy a window of the interleaved buffer into libheif's plane, narrowing
/// samples to the requested bit depth on the way.
///
/// The window is `size` pixels from `origin`: the whole picture for a single
/// image, one tile of a grid. Where a tile reaches past the picture's right
/// or bottom edge it repeats the edge pixel, which the grid item's own size
/// crops away on decode; repeating the edge gives the encoder nothing new to
/// spend bits on there.
fn write_plane(
    heif_image: &mut heif_sys::Image,
    img: &Image,
    origin: (u32, u32),
    size: (u32, u32),
    bit_depth: u8,
    encoder_name: &str,
) -> Result<(), PixlError> {
    let (plane, stride) = heif_image
        .plane_mut(size.1)
        .map_err(|e| PixlError::encode(encoder_name, e))?;

    let pixel = img.channels as usize * img.depth.bytes();
    let row = size.0 as usize * pixel;
    if row > stride {
        return Err(PixlError::encode(
            encoder_name,
            format!("libheif allocated a {stride}-byte row for a {row}-byte image row"),
        ));
    }
    if origin.0 >= img.width || origin.1 >= img.height {
        return Err(PixlError::encode(
            encoder_name,
            "a tile lies wholly outside the picture",
        ));
    }
    let image_row = img.width as usize * pixel;
    // The pixels the picture has in this window's rows, and the rest to fill.
    let have = (img.width - origin.0).min(size.0) as usize * pixel;

    for y in 0..size.1 as usize {
        let dst = y * stride;
        let source_y = (origin.1 as usize + y).min(img.height as usize - 1);
        let src = source_y * image_row + origin.0 as usize * pixel;
        let Some(source_row) = img.data.get(src..src + have) else {
            return Err(PixlError::encode(
                encoder_name,
                "pixel buffer ended before the last row",
            ));
        };
        plane[dst..dst + have].copy_from_slice(source_row);
        for x in (have..row).step_by(pixel) {
            plane.copy_within(dst + have - pixel..dst + have, dst + x);
        }
        if bit_depth < 16 && img.depth == Depth::Sixteen {
            // libheif expects high-depth samples right-aligned at their real
            // width, the mirror of what the decoder handed us.
            super::super::decode::heif::scale_from_full_range(
                &mut plane[dst..dst + row],
                bit_depth,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_light_level_is_stored_as_whole_candelas_within_sixteen_bits() {
        assert_eq!(nits_u16(203.4), 203);
        assert_eq!(nits_u16(203.5), 204);
        assert_eq!(nits_u16(20000.0), 20000);
        assert_eq!(nits_u16(1e9), 65535);
        assert_eq!(nits_u16(-1.0), 0);
    }

    /// A little-endian EXIF blob whose IFD0 holds Orientation alone.
    fn exif_with_orientation(o: u16) -> Vec<u8> {
        let mut t = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
        t.extend_from_slice(&1u16.to_le_bytes());
        t.extend_from_slice(&0x0112u16.to_le_bytes());
        t.extend_from_slice(&3u16.to_le_bytes()); // SHORT
        t.extend_from_slice(&1u32.to_le_bytes());
        t.extend_from_slice(&o.to_le_bytes());
        t.extend_from_slice(&[0, 0]);
        t.extend_from_slice(&0u32.to_le_bytes());
        t
    }

    /// The shape of an iPhone selfie: the stored frame unturned, libheif's
    /// `irot` + `imir` for EXIF 5 (a transpose), and the EXIF tag saying 5
    /// as well. The decoder applies the boxes, so `probe` reports 1 with
    /// the file's own 5 beside it, and every sink that carries EXIF writes
    /// the upright frame with the tag reset to 1 — never the turned pixels
    /// under a 5, which a viewer would turn (and mirror) a second time.
    #[test]
    fn a_heif_turned_by_irot_and_imir_is_reported_and_written_upright() {
        use crate::framing::{Orientation, orient};
        use crate::graph::lower::convert::Written;
        use crate::request::*;

        let decode = |input, data: &[u8]| {
            crate::decode::decode_capped(input, data, 1, crate::limits::Cap::NONE)
        };
        let (w, h) = (6u32, 4u32);
        let data: Vec<u8> = (0..w * h)
            .flat_map(|i| [(i * 10) as u8, (250 - i * 10) as u8, (i * 37 % 256) as u8])
            .collect();
        let stored = Image {
            width: w,
            height: h,
            channels: 3,
            depth: Depth::Eight,
            data,
            meta: Meta::default(),
        };
        let params = Params {
            quality: 100,
            lossless: true,
            bit_depth: 8,
            chroma: Chroma::Yuv444,
            speed: 9,
            threads: 2,
            tune: AvifTune::Ssim,
            tiling: AvifTiling::Single,
            matrix: YCbCrMatrix::Identity,
        };
        let meta = Meta {
            exif: Some(exif_with_orientation(5)),
            icc: Some(crate::color::apply::icc_for(&crate::color::ColourSpaceRef::Srgb).unwrap()),
            ..Meta::default()
        };
        let file = encode_file_oriented(&stored, &params, &meta, None, 5, Cancel::NONE).unwrap();
        assert!(crate::decode::heif::decode_turns_the_frame(&file));
        // Written by the sink itself (orientation 1), nothing is turned.
        let plain = encode_file(&stored, &params, &meta, None, Cancel::NONE).unwrap();
        assert!(!crate::decode::heif::decode_turns_the_frame(&plain));

        let info = crate::probe(Source::Bytes(file.clone())).unwrap();
        assert_eq!((info.width, info.height), (h, w), "the upright frame");
        assert_eq!(
            (info.orientation, info.exif_orientation),
            (Some(1), Some(5))
        );
        let plain_info = crate::probe(Source::Bytes(plain)).unwrap();
        assert_eq!(
            (plain_info.orientation, plain_info.exif_orientation),
            (Some(5), Some(5))
        );

        let upright = orient(stored.clone(), Orientation::from_exif(5).unwrap());
        let decoded = decode(InputFormat::Heif, &file).unwrap();
        assert_eq!(decoded.data, upright.data, "libheif applied the transpose");

        let lossless_avif = Encode::Avif {
            quality: 100,
            lossless: true,
            bit_depth: 8,
            chroma: Chroma::Yuv444,
            speed: 9,
            matrix: YCbCrMatrix::Identity,
            gain_map: None,
            threads: 2,
            tune: AvifTune::Ssim,
            tiling: AvifTiling::Single,
        };
        let png = Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::Adaptive,
        };
        let jpeg = Encode::Jpeg {
            quality: 95,
            subsampling: Subsampling::Yuv444,
            optimize: false,
            gain_map: None,
        };
        for (name, encode) in [("avif", lossless_avif), ("png", png), ("jpeg", jpeg)] {
            let report = crate::convert(ConvertRequest {
                source: Source::Bytes(file.clone()),
                sink: Sink::Bytes,
                input: InputFormat::Heif,
                resize: Resize::None,
                resampler: Resampler::Lanczos3,
                pixel: PixelSpec::keep(),
                encode,
                metadata: MetadataPolicy::preserve_all(),
                colour: crate::color::ColourPolicy::Preserve,
                raw: None,
                upscaler: None,
                grade: None,
                dither: Dither::None,
                hdr: None,
                threads: 3,
                framing: None,
                region: None,
                inspect: None,
                overlays: None,
                enhance: None,
                lens: None,
                retouch: None,
                output_sharpen: None,
                measure: None,
                sdr: None,
                gain_map: None,
                cancel: None,
                sessions: Vec::new(),
                limits: None,
                decode_reduce: None,
            })
            .unwrap();
            let Written::Bytes(out) = report.written else {
                panic!("{name}: Sink::Bytes gives bytes");
            };
            let back = crate::probe(Source::Bytes(out.clone())).unwrap();
            assert_eq!((back.width, back.height), (h, w), "{name}: upright");
            assert_eq!(
                (back.orientation, back.exif_orientation),
                (Some(1), Some(1)),
                "{name}: the tag says the pixels are upright"
            );
            if name != "jpeg" {
                let input = if name == "avif" {
                    InputFormat::Heif
                } else {
                    InputFormat::Png
                };
                let img = decode(input, &out).unwrap();
                assert_eq!(
                    img.data, upright.data,
                    "{name}: the upright pixels, exactly"
                );
            }
        }
    }
}
