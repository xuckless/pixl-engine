//! RAW sensor data to displayable pixels.
//!
//! Two readers: a DNG (a TIFF structure stating a DNGVersion) is read by
//! PIXL's own DNG reader (`crate::dng::read`); every other RAW by LibRaw
//! (`libraw-src`, built from its unmodified source with PIXL's shim into the
//! pixl_libraw shared library, reached through [`libraw::Handle`]): the
//! container, the decompression, the
//! camera's levels, layout, matrix and metadata. Everything after the decode
//! is PIXL's, on the caller's threads, from the [`sensor::Sensor`] view.
//! Three paths, all explicitly chosen by the caller:
//!
//! * [`RawMode::Develop`]: a clamped sRGB render (`develop`).
//! * [`RawMode::Scene`]: scene-linear PixlRGB (the working space), unclamped
//!   (`crate::raw_scene`).
//! * [`RawMode::EmbeddedPreview`]: the largest preview the camera wrote into
//!   the file, decoded and turned upright.
//!
//! Every frame comes out upright: the file's orientation (a DNG's IFD0 tag;
//! LibRaw's for the rest, the camera's tag or the maker's own note of it)
//! turns the pixels, and the EXIF written with them carries no Orientation
//! tag.

pub(crate) mod bands;
pub(crate) mod database;
pub mod dcp;
pub mod demosaic_model;
pub(crate) mod develop;
pub(crate) mod exif;
#[cfg_attr(not(feature = "raw"), path = "libraw_absent.rs")]
pub(crate) mod libraw;
mod libraw_types;
pub mod look;
pub mod mosaic_denoise;
#[cfg(test)]
mod pool_export;
pub(crate) mod profile;
pub(crate) mod sensor;

use crate::ai::session::Sessions;
use crate::cancel::Cancel;
use crate::decode::jpeg::Header;
use crate::decode::no_decoder;
use crate::error::PixlError;
use crate::framing::{Orientation, orient};
use crate::image::Image;
use crate::jpeg_sys;
use crate::limits::Cap;
use crate::metadata::Meta;
use crate::request::{
    CameraColour, DecodeReduce, Depth, DngOpcodeLine, InputFormat, RawMode, RawReport,
};
use crate::source_info::{RawPreview, RawPreviewFormat, WhitePoint};

use self::develop::DevelopOptions;
use self::exif::Captured;
use self::libraw::Handle;
use self::sensor::Sensor;

const RAW: InputFormat = InputFormat::Raw;

/// [`to_pixels`], refusing a frame the cap does not admit before its
/// photosites (or a preview's pixels) are decoded: LibRaw's stored size
/// after open, a DNG's raw directory and its tiles (Pass 58). `reduce` is
/// the request's `decode_reduce`, which `validate` has held to
/// `RawMode::EmbeddedPreview`: a camera format's JPEG preview decoded
/// reduced (OBS-1). `cut` is a region's question to a `Scene` develop
/// ([`crate::raw_scene::CutFor`]).
#[expect(clippy::too_many_arguments)]
pub(crate) fn to_pixels_capped(
    data: &[u8],
    mode: RawMode,
    reduce: Option<DecodeReduce>,
    threads: usize,
    cancel: Cancel,
    cap: Cap<'_>,
    sessions: Sessions<'_>,
    cut: Option<crate::raw_scene::CutFor<'_>>,
) -> Result<Image, PixlError> {
    cancel.check("decode")?;
    if crate::dng::read::is_dng(data) {
        return dng_to_pixels(data, mode, reduce, threads, cancel, cap, sessions, cut);
    }
    let mut handle = open(data, 0)?;
    cancel.check("decode")?;
    let info = handle.info().map_err(|e| decode_error(&e))?;
    let captured = Captured::from_handle(&handle);
    let orientation =
        Orientation::from_exif(sensor::exif_orientation(info.flip)).unwrap_or(Orientation::Normal);
    let exif = captured.blob(&info);

    if let RawMode::EmbeddedPreview = mode {
        let mut img = embedded_preview(&mut handle, info.thumb_count, info.flip, cap, reduce)?;
        img.meta.exif = exif;
        return Ok(img);
    }

    refuse_reduce(reduce)?;
    sensor::refuse_unsupported_frames(&info, true)?;
    refuse_unheld(&mode, sensor::normalised_name(&info).as_ref())?;
    cap.check(u64::from(info.raw_width), u64::from(info.raw_height))?;
    unpack(&mut handle, cancel)?;
    cancel.check("decode")?;
    let sensor = Sensor::from_libraw(&handle, data, true)?;
    let (image, _) = develop_sensor(
        &sensor,
        mode,
        exif,
        orientation,
        threads,
        cancel,
        sessions,
        cut,
    )?;
    Ok(image)
}

/// The sensor of a RAW as a develop decodes it, handed to `read`: a DNG
/// through PIXL's reader with `dng_opcodes` applied as a develop applies
/// them, any other RAW through LibRaw. Refused as a develop refuses it
/// before a photosite is read (the cap, a frame LibRaw cannot take).
pub(crate) fn with_sensor<T>(
    data: &[u8],
    dng_opcodes: crate::request::DngOpcodes,
    threads: usize,
    cancel: Cancel,
    cap: Cap<'_>,
    read: impl FnOnce(&Sensor<'_>) -> Result<T, PixlError>,
) -> Result<T, PixlError> {
    cancel.check("decode")?;
    if crate::dng::read::is_dng(data) {
        let dng = crate::dng::read::Dng::parse(data)?;
        cancel.check("decode")?;
        dng.refuse_non_square()?;
        dng.check_size(dng.raw_ifd(), cap)?;
        let (sensor, _) = dng.sensor(threads, Some(dng_opcodes))?;
        cancel.check("decode")?;
        return read(&sensor);
    }
    let mut handle = open(data, 0)?;
    cancel.check("decode")?;
    let info = handle.info().map_err(|e| decode_error(&e))?;
    sensor::refuse_unsupported_frames(&info, true)?;
    cap.check(u64::from(info.raw_width), u64::from(info.raw_height))?;
    unpack(&mut handle, cancel)?;
    cancel.check("decode")?;
    let sensor = Sensor::from_libraw(&handle, data, true)?;
    read(&sensor)
}

/// A RAW file's sensor as a develop decodes it, owned: a DNG through PIXL's
/// reader with `dng_opcodes`' lists run on the mosaic, any other RAW through
/// LibRaw; the camera's EXIF blob, the orientation the file states, and a
/// line per opcode run. Refused before a photosite is read as a develop
/// refuses it (the cap, a frame LibRaw cannot take).
pub(crate) struct DecodedSensor {
    pub sensor: Sensor<'static>,
    pub exif: Option<Vec<u8>>,
    pub orientation: u16,
    pub opcodes: Vec<DngOpcodeLine>,
}

pub(crate) fn decode_sensor(
    data: &[u8],
    dng_opcodes: crate::request::DngOpcodes,
    threads: usize,
    cancel: Cancel,
    cap: Cap<'_>,
) -> Result<DecodedSensor, PixlError> {
    cancel.check("decode")?;
    if crate::dng::read::is_dng(data) {
        let dng = crate::dng::read::Dng::parse(data)?;
        cancel.check("decode")?;
        dng.refuse_non_square()?;
        dng.check_size(dng.raw_ifd(), cap)?;
        let (sensor, opcodes) = dng.sensor(threads, Some(dng_opcodes))?;
        cancel.check("decode")?;
        return Ok(DecodedSensor {
            sensor,
            exif: exif::developed(dng.exif_fields()),
            orientation: dng.orientation(),
            opcodes,
        });
    }
    let mut handle = open(data, 0)?;
    cancel.check("decode")?;
    let info = handle.info().map_err(|e| decode_error(&e))?;
    sensor::refuse_unsupported_frames(&info, true)?;
    cap.check(u64::from(info.raw_width), u64::from(info.raw_height))?;
    let exif = Captured::from_handle(&handle).blob(&info);
    unpack(&mut handle, cancel)?;
    cancel.check("decode")?;
    let sensor = Sensor::from_libraw(&handle, data, true)?.into_owned(threads);
    Ok(DecodedSensor {
        sensor,
        exif,
        orientation: sensor::exif_orientation(info.flip),
        opcodes: Vec::new(),
    })
}

/// A RAW file's EXIF as a develop writes it (a TIFF blob, no Orientation
/// tag), read from the container alone: no photosite is decoded.
pub(crate) fn exif_blob(data: &[u8]) -> Result<Option<Vec<u8>>, PixlError> {
    if crate::dng::read::is_dng(data) {
        let dng = crate::dng::read::Dng::parse(data)?;
        return Ok(exif::developed(dng.exif_fields()));
    }
    let handle = open(data, 0)?;
    let info = handle.info().map_err(|e| decode_error(&e))?;
    Ok(Captured::from_handle(&handle).blob(&info))
}

/// The frame a develop of the RAW `data` makes at `crop` and
/// `resolution`, read from the file's header alone (no photosite decoded),
/// exactly as both develops place it: `(width, height)` before any
/// orientation, and the orientation the file states (EXIF 1..=8).
pub(crate) fn developed_frame(
    data: &[u8],
    crop: crate::request::DngCrop,
    resolution: crate::request::RawResolution,
    opcodes: crate::request::DngOpcodes,
) -> Result<((usize, usize), u16), PixlError> {
    let area = |m: crate::color::mask::MaskBounds| sensor::Area {
        x: m.x as usize,
        y: m.y as usize,
        width: m.width as usize,
        height: m.height as usize,
    };
    let (size, active, default_crop, cell, orientation) = if crate::dng::read::is_dng(data) {
        let dng = crate::dng::read::Dng::parse(data)?;
        // The frame after the lists' TrimBounds under `opcodes`, as the
        // decode builds it; a list the plan refuses keeps the tags' frame
        // here and is refused at the decode, by the same field.
        match dng.trimmed_geometry(opcodes) {
            Ok((stored, active_area, crop_area, cell_grid, o)) => (
                (stored.width, stored.height),
                active_area,
                crop_area,
                cell_grid,
                o,
            ),
            Err(_) => {
                let g = dng.frame_geometry()?;
                (
                    (g.stored_width as usize, g.stored_height as usize),
                    area(g.active_area),
                    g.default_crop.map(area),
                    g.cell.map(|c| bands::CellGrid {
                        k: c.size as usize,
                        ox: c.x as usize,
                        oy: c.y as usize,
                    }),
                    g.orientation,
                )
            }
        }
    } else {
        let handle = open(data, 0)?;
        let info = handle.info().map_err(|e| decode_error(&e))?;
        sensor::refuse_unsupported_frames(&info, true)?;
        let size = (info.raw_width as usize, info.raw_height as usize);
        // LibRaw keeps a linear frame in four samples, a mosaic in one.
        let samples = if info.filters == 0 && info.colors > 1 {
            4
        } else {
            1
        };
        let g = sensor::libraw_geometry(&info, samples, size)?;
        (
            size,
            g.active,
            g.crop,
            bands::cell_grid_of(&g.layout),
            sensor::exif_orientation(info.flip),
        )
    };
    let frame = match resolution {
        crate::request::RawResolution::Full => {
            let (area, keep) = crate::raw_scene::areas_in(size, active, default_crop, crop);
            let keep = keep.unwrap_or(area);
            (keep.width, keep.height)
        }
        crate::request::RawResolution::Cell | crate::request::RawResolution::Binned { .. } => {
            let grid = cell
                .ok_or_else(|| {
                    PixlError::unsupported(
                        "raw develop",
                        "this colour filter array has no square cell holding every colour",
                    )
                })?
                .blocks(resolution)?;
            let (_, keep) =
                crate::raw_scene::cell_areas_in(size, active, default_crop, crop, grid)?;
            (keep.width, keep.height)
        }
    };
    Ok((frame, orientation))
}

/// A DNG, through PIXL's own reader.
#[expect(clippy::too_many_arguments)]
fn dng_to_pixels(
    data: &[u8],
    mode: RawMode,
    reduce: Option<DecodeReduce>,
    threads: usize,
    cancel: Cancel,
    cap: Cap<'_>,
    sessions: Sessions<'_>,
    cut: Option<crate::raw_scene::CutFor<'_>>,
) -> Result<Image, PixlError> {
    let dng = crate::dng::read::Dng::parse(data)?;
    cancel.check("decode")?;
    let orientation = Orientation::from_exif(dng.orientation()).unwrap_or(Orientation::Normal);
    let exif = exif::developed(dng.exif_fields());
    let dng_opcodes = match &mode {
        RawMode::EmbeddedPreview => {
            if let Some(r) = reduce {
                return Err(PixlError::invalid(
                    "decode_reduce",
                    format!(
                        "a DNG's preview is read tile by tile by PIXL's DNG reader, which has no reduced decode (1/{}); only a camera format's JPEG preview decodes reduced — set decode_reduce to None",
                        r.denominator()
                    ),
                ));
            }
            let mut img = dng.preview(threads, cap)?;
            img.meta.exif = exif;
            return Ok(orient(img, orientation));
        }
        RawMode::Develop { dng_opcodes, .. } | RawMode::Scene { dng_opcodes, .. } => *dng_opcodes,
    };
    refuse_reduce(reduce)?;
    dng.refuse_non_square()?;
    refuse_unheld(&mode, dng.camera_name().as_ref())?;
    dng.check_size(dng.raw_ifd(), cap)?;
    let (sensor, _) = dng.sensor(threads, Some(dng_opcodes))?;
    cancel.check("decode")?;
    let (image, _) = develop_sensor(
        &sensor,
        mode,
        exif,
        orientation,
        threads,
        cancel,
        sessions,
        cut,
    )?;
    Ok(image)
}

/// A develop has no reduced decode: `validate` holds `decode_reduce` to
/// `RawMode::EmbeddedPreview`, and this says so again where the develop
/// starts.
fn refuse_reduce(reduce: Option<DecodeReduce>) -> Result<(), PixlError> {
    match reduce {
        None => Ok(()),
        Some(r) => Err(PixlError::invalid(
            "decode_reduce",
            format!(
                "a RAW is developed from its photosites at full size; a reduced decode (1/{}) reads only a camera format's JPEG preview — set raw to RawMode::EmbeddedPreview, or decode_reduce to None",
                r.denominator()
            ),
        )),
    }
}

/// A develop under `CameraColour::Pixl` of a camera the version does not
/// hold, refused before a photosite is decoded (the develop itself would
/// refuse it too, after the decode).
fn refuse_unheld(mode: &RawMode, camera: Option<&database::CameraName>) -> Result<(), PixlError> {
    match mode {
        RawMode::Develop {
            colour: CameraColour::Pixl { version },
            ..
        }
        | RawMode::Scene {
            colour: CameraColour::Pixl { version },
            ..
        } => database::require(*version, camera).map(|_| ()),
        _ => Ok(()),
    }
}

/// Develop a decoded frame in `mode` (not `EmbeddedPreview`), and turn it
/// upright; `cut` as [`to_pixels_capped`]'s.
#[expect(clippy::too_many_arguments)]
pub(crate) fn develop_sensor(
    sensor: &Sensor<'_>,
    mode: RawMode,
    exif: Option<Vec<u8>>,
    orientation: Orientation,
    threads: usize,
    cancel: Cancel,
    sessions: Sessions<'_>,
    cut: Option<crate::raw_scene::CutFor<'_>>,
) -> Result<(Image, Option<RawReport>), PixlError> {
    match mode {
        RawMode::EmbeddedPreview => Err(PixlError::unsupported(
            "raw embedded preview",
            "a preview is read from the file, not developed",
        )),
        RawMode::Develop {
            scaling,
            demosaic,
            white_balance,
            calibrate,
            srgb_gamma,
            crop,
            resolution,
            colour,
            dng_opcodes: _,
        } => {
            let mut img = develop::develop(
                sensor,
                DevelopOptions {
                    scaling,
                    demosaic,
                    white_balance,
                    calibrate,
                    srgb_gamma,
                    crop,
                    resolution,
                },
                &colour,
                orientation,
                threads,
                cancel,
            )?;
            img.meta.exif = exif;
            Ok((img, None))
        }
        RawMode::Scene {
            white_balance,
            highlights,
            crop,
            denoise,
            resolution,
            colour,
            dng_opcodes: _,
            mosaic_denoise,
            demosaic,
        } => {
            let (mut img, report) = crate::raw_scene::develop(
                sensor,
                crate::raw_scene::SceneSteps {
                    white_balance,
                    highlights,
                    crop,
                    denoise,
                    resolution,
                    mosaic_denoise: mosaic_denoise.as_ref(),
                    demosaic: &demosaic,
                    cut,
                },
                &colour,
                orientation,
                threads,
                cancel,
                sessions,
            )?;
            img.meta.exif = exif;
            Ok((img, Some(report)))
        }
    }
}

/// Open `data` with LibRaw, frame `shot_select`. Refused without the `raw`
/// feature (a DNG never comes here).
pub(crate) fn open(data: &[u8], shot_select: u32) -> Result<Handle<'_>, PixlError> {
    if !cfg!(feature = "raw") {
        return Err(no_decoder("camera RAW", "raw"));
    }
    Handle::open(data, shot_select).map_err(|e| match e.code {
        libraw::FILE_UNSUPPORTED => PixlError::unsupported(
            "raw decode",
            format!(
                "LibRaw {} does not recognise this file as a RAW it can read ({})",
                sensor::LIBRAW_VERSION,
                e.message
            ),
        ),
        _ => decode_error(&e),
    })
}

/// LibRaw's `unpack`, stopped by `cancel` from inside its decoder where the
/// decoder reads LibRaw's cancel flag ([`Handle::unpack`]). A failure once
/// the token is set is `Cancelled { stage: "decode" }`, whatever LibRaw
/// said; any other is the decode error it is.
pub(crate) fn unpack(handle: &mut Handle<'_>, cancel: Cancel) -> Result<(), PixlError> {
    match handle.unpack(cancel) {
        Ok(()) => Ok(()),
        Err(_) if cancel.requested() => Err(PixlError::Cancelled {
            stage: "decode".to_string(),
        }),
        Err(e) => Err(decode_error(&e)),
    }
}

/// A LibRaw failure as the engine's error.
fn decode_error(e: &libraw::Error) -> PixlError {
    match e.code {
        libraw::NONEXISTENT_IMAGE => PixlError::invalid(
            "encode.index",
            format!("the file holds no such frame ({})", e.message),
        ),
        libraw::OUT_OF_MEMORY | libraw::TOO_BIG => {
            PixlError::decode(RAW, format!("the frame is too large to decode: {e}"))
        }
        // The shim's code, not LibRaw's: its message says it all.
        libraw::TRUNCATED => PixlError::decode(RAW, e.message.clone()),
        _ => PixlError::decode(RAW, e.to_string()),
    }
}

/// The previews LibRaw lists, in the order `RawMode::EmbeddedPreview` tries
/// them: the largest listed area first, then the longest. A JPEG LibRaw
/// lists as 0 × 0 (it does not know its size) comes last.
fn preview_order(handle: &Handle<'_>, count: u32) -> Vec<(u32, libraw::ThumbInfo)> {
    let mut thumbs: Vec<(u32, libraw::ThumbInfo)> = handle
        .thumbs(count)
        .into_iter()
        .enumerate()
        .map(|(i, t)| (i as u32, t))
        .collect();
    thumbs.sort_by(|(_, a), (_, b)| {
        let area = |t: &libraw::ThumbInfo| u64::from(t.width) * u64::from(t.height);
        area(b).cmp(&area(a)).then(b.length.cmp(&a.length))
    });
    thumbs
}

/// LibRaw's internal preview formats PIXL has no decoder for: a 16-bit PPM,
/// a layered or Rollei bitmap, Foveon's, JPEG XL.
fn undecodable(format: i32) -> bool {
    matches!(format, 5 | 6 | 8 | 9 | 11)
}

/// The preview's orientation as an EXIF value: its own directory's when it
/// states one other than 1, else the frame's (`flip`).
fn preview_orientation(info: &libraw::ThumbInfo, flip: i32) -> u16 {
    // A preview's own directory may state its orientation; most state
    // none (LibRaw: 0, or 0xffff for unknown), and a camera stores its
    // previews the way the sensor lies, so the frame's then holds.
    let own = if (1..=7).contains(&info.flip) {
        i32::from(info.flip)
    } else {
        flip
    };
    sensor::exif_orientation(own)
}

/// The largest preview LibRaw lists that PIXL can decode (a JPEG, or an
/// 8-bit bitmap), turned upright: by the preview's own orientation when its
/// directory states one other than 1, else the frame's. `reduce` decodes a
/// JPEG preview reduced, and refuses a bitmap one by `decode_reduce`.
fn embedded_preview(
    handle: &mut Handle<'_>,
    count: u32,
    flip: i32,
    cap: Cap<'_>,
    reduce: Option<DecodeReduce>,
) -> Result<Image, PixlError> {
    let thumbs = preview_order(handle, count);
    let mut last = None;
    for (index, info) in thumbs {
        if undecodable(info.format) {
            last = Some(format!(
                "a preview in LibRaw's internal format {}, which PIXL does not decode",
                info.format
            ));
            continue;
        }
        // The preview PIXL would decode, refused rather than passed over for
        // a smaller one (LibRaw lists a JPEG's size as 0 when it does not
        // know it; the JPEG's own header is checked below). A reduced JPEG
        // is held as the frame it decodes to.
        match (reduce, info.format) {
            (Some(r), 4) => cap.check(
                u64::from(r.side(u32::from(info.width))),
                u64::from(r.side(u32::from(info.height))),
            )?,
            _ => cap.check(u64::from(info.width), u64::from(info.height))?,
        }
        let thumb = match handle.thumb(index) {
            Ok(t) => t,
            Err(e) => {
                last = Some(e.to_string());
                continue;
            }
        };
        let img = match thumb.format {
            1 => match crate::decode::jpeg::decode_jpeg_reduced(&thumb.data, cap, reduce) {
                Ok(img) => img,
                Err(e @ PixlError::TooLarge { .. }) => return Err(e),
                // A lossless JPEG, refused by the caller's field.
                Err(e @ PixlError::InvalidRequest { .. }) => return Err(e),
                Err(e) => {
                    last = Some(e.to_string());
                    continue;
                }
            },
            2 if bitmap_decodable(&thumb) => {
                if let Some(r) = reduce {
                    return Err(PixlError::invalid(
                        "decode_reduce",
                        format!(
                            "the preview PIXL reads from this file is a {}×{} bitmap, not a JPEG, and has no reduced decode (1/{}) — set decode_reduce to None",
                            thumb.width,
                            thumb.height,
                            r.denominator()
                        ),
                    ));
                }
                let len = thumb.width * thumb.height * thumb.colors;
                Image {
                    width: thumb.width as u32,
                    height: thumb.height as u32,
                    channels: thumb.colors as u8,
                    depth: Depth::Eight,
                    data: thumb.data[..len].to_vec(),
                    meta: Meta::default(),
                }
            }
            other => {
                last = Some(format!(
                    "a preview in LibRaw's format {other}, which PIXL does not decode"
                ));
                continue;
            }
        };
        let orientation =
            Orientation::from_exif(preview_orientation(&info, flip)).unwrap_or(Orientation::Normal);
        // The camera rendered its preview for display: sRGB. Its own EXIF and
        // colour blocks are dropped; the frame's EXIF (with no Orientation:
        // the pixels are turned) goes on it in `to_pixels`.
        let img = Image {
            meta: Meta {
                cicp: Some(crate::color::Cicp::SRGB),
                ..Meta::default()
            },
            ..img
        };
        return Ok(orient(img, orientation));
    }
    Err(PixlError::unsupported(
        "raw embedded preview",
        match last {
            Some(why) => format!("no preview in this file can be decoded (the last: {why})"),
            None => "this file carries no embedded preview — use RawMode::Develop".to_string(),
        },
    ))
}

/// What `probe` learns about a RAW file without unpacking its pixels.
pub(crate) struct RawProbe {
    pub width: u32,
    pub height: u32,
    pub cpp: u8,
    pub bits: u8,
    /// Whether the file's EXIF could be read.
    pub has_metadata: bool,
    /// The EXIF orientation value, 0 when there is none.
    pub orientation: u16,
    pub as_shot_white: Option<WhitePoint>,
    /// The camera colour `CameraColour::Container` develops with.
    pub camera_profile: Option<crate::request::CameraProfile>,
    /// The camera's names, and which versions of PIXL's camera database
    /// hold it.
    pub camera_colour: Option<crate::source_info::CameraColourInfo>,
    /// What the camera recorded about the lens and the shot.
    pub lens: Option<crate::source_info::ShotLens>,
    /// What a DNG says about itself.
    pub dng: Option<crate::source_info::DngInfo>,
    /// Bayer or X-Trans; `None` for any other filter, or none.
    pub cfa: Option<demosaic_model::RawCfa>,
    /// The embedded previews, in the order `RawMode::EmbeddedPreview` tries
    /// them (OBS-1).
    pub previews: Vec<RawPreview>,
}

/// Read a RAW file's container and geometry (no photosite is decoded), its
/// orientation and the camera's as-shot white.
pub(crate) fn probe(data: &[u8]) -> Result<RawProbe, PixlError> {
    if crate::dng::read::is_dng(data) {
        return probe_dng(data);
    }
    let mut handle = open(data, 0)?;
    let info = handle.info().map_err(|e| decode_error(&e))?;
    let captured = Captured::from_handle(&handle);
    let previews = preview_list(&mut handle, data, info.thumb_count, info.flip);
    let linear = info.filters == 0 && info.colors > 1;
    // The container's matrices and multipliers: nothing is decoded.
    let (matrices, neutral) = sensor::colour(&info, data);
    Ok(RawProbe {
        width: info.raw_width,
        height: info.raw_height,
        cpp: if linear {
            info.colors.clamp(1, 4) as u8
        } else {
            1
        },
        bits: u8::try_from(info.raw_bps)
            .ok()
            .filter(|b| (1..=16).contains(b))
            .unwrap_or(16),
        has_metadata: captured.blob(&info).is_some(),
        orientation: sensor::exif_orientation(info.flip),
        as_shot_white: white_point(&matrices, neutral.as_deref()),
        camera_profile: profile::public(&matrices, None),
        camera_colour: camera_colour(
            sensor::normalised_name(&info).as_ref(),
            None,
            neutral.as_deref(),
        )?,
        lens: captured.shot_lens(&info),
        dng: None,
        cfa: sensor::cfa_kind(&info),
        previews,
    })
}

/// A camera format's previews as LibRaw lists them, in
/// [`embedded_preview`]'s order, read without decoding a pixel and judged
/// the way [`embedded_preview`] judges them:
///
/// - a JPEG is sized by its own header, parsed in place from the file's
///   bytes at the offset and length LibRaw lists (nothing copied out; the
///   frame `EmbeddedPreview` decodes, whatever the container says). It is
///   decodable when that header parses, and reducible when it is also not
///   lossless. LibRaw writes the SOI marker over a preview's first two
///   bytes before it reads one; a preview whose bytes do not start with it
///   is copied (once, its listed length) and read the same way.
/// - a bitmap is unpacked (LibRaw makes one from its own internal formats;
///   they are small) and is decodable when it is 8-bit grey or RGB with all
///   its bytes, as [`embedded_preview`] asks. It is never reducible.
/// - any other format is listed, neither decodable nor reducible.
fn preview_list(handle: &mut Handle<'_>, data: &[u8], count: u32, flip: i32) -> Vec<RawPreview> {
    preview_order(handle, count)
        .into_iter()
        .map(|(index, info)| {
            let listed = (u32::from(info.width), u32::from(info.height));
            let (format, size, decodable, reducible) = match info.format {
                4 => match preview_jpeg_header(data, &info) {
                    Some(h) => (
                        RawPreviewFormat::Jpeg,
                        (h.width, h.height),
                        true,
                        !h.lossless,
                    ),
                    None => (RawPreviewFormat::Jpeg, listed, false, false),
                },
                11 => (RawPreviewFormat::JpegXl, listed, false, false),
                f if undecodable(f) || f == 0 => (RawPreviewFormat::Other, listed, false, false),
                _ => match handle.thumb(index) {
                    Ok(t) if bitmap_decodable(&t) => (
                        RawPreviewFormat::Bitmap,
                        (
                            u32::try_from(t.width).unwrap_or(0),
                            u32::try_from(t.height).unwrap_or(0),
                        ),
                        true,
                        false,
                    ),
                    _ => (RawPreviewFormat::Bitmap, listed, false, false),
                },
            };
            RawPreview::upright(
                format,
                size,
                preview_orientation(&info, flip),
                u64::from(info.length),
                decodable,
                reducible,
            )
        })
        .collect()
}

/// Whether [`embedded_preview`] decodes this unpacked bitmap: LibRaw's
/// 8-bit bitmap, grey or RGB, holding every byte its size asks.
fn bitmap_decodable(t: &libraw::Thumb) -> bool {
    t.format == 2
        && matches!(t.colors, 1 | 3)
        && t.width
            .checked_mul(t.height)
            .and_then(|n| n.checked_mul(t.colors))
            .is_some_and(|n| t.data.len() >= n)
}

/// A camera format's JPEG preview's header, read from the file's bytes at
/// LibRaw's listed offset and length (clamped to the file, as LibRaw's
/// read is), without unpacking it. `None` when LibRaw states no offset or
/// the header does not parse: `EmbeddedPreview` then passes it over too.
fn preview_jpeg_header(data: &[u8], info: &libraw::ThumbInfo) -> Option<Header> {
    let start = usize::try_from(info.offset).ok()?;
    let end = start
        .saturating_add(usize::try_from(info.length).ok()?)
        .min(data.len());
    let bytes = data.get(start..end)?;
    if bytes.len() < 2 {
        return None;
    }
    if bytes.starts_with(&[0xff, 0xd8]) {
        jpeg_sys::header(bytes, "preview header").ok()
    } else {
        // LibRaw sets the SOI marker itself (a few cameras store something
        // else there); do the same on a copy.
        let mut patched = bytes.to_vec();
        patched[0] = 0xff;
        patched[1] = 0xd8;
        jpeg_sys::header(&patched, "preview header").ok()
    }
}

/// A DNG's container, through PIXL's own reader (no sample decoded).
fn probe_dng(data: &[u8]) -> Result<RawProbe, PixlError> {
    let dng = crate::dng::read::Dng::parse(data)?;
    let info = dng.info();
    let geometry = dng.geometry()?;
    let blob = exif::developed(dng.exif_fields());
    let colour = dng.colour(geometry.planes);
    Ok(RawProbe {
        width: geometry.width,
        height: geometry.height,
        cpp: if info.linear { geometry.spp } else { 1 },
        bits: geometry.bits,
        has_metadata: blob.is_some(),
        orientation: dng.orientation(),
        as_shot_white: white_point(&colour.matrices, colour.neutral.as_deref()),
        camera_profile: profile::public(&colour.matrices, colour.analog_balance.as_deref()),
        camera_colour: camera_colour(
            dng.camera_name().as_ref(),
            colour.analog_balance.as_deref(),
            colour.neutral.as_deref(),
        )?,
        lens: blob.as_deref().and_then(crate::exif::shot_lens),
        dng: Some(info),
        cfa: dng.cfa_layout().map(demosaic_model::RawCfa::of),
        previews: dng.preview_list(),
    })
}

/// What `probe` reports about PIXL's camera colour for the camera `name`:
/// which versions hold it, and the as-shot white through the newest.
fn camera_colour(
    name: Option<&database::CameraName>,
    analog_balance: Option<&[f64]>,
    neutral: Option<&[f64]>,
) -> Result<Option<crate::source_info::CameraColourInfo>, PixlError> {
    let mut info = database::info(name)?;
    if let Some(c) = info.as_mut()
        && let Some(&version) = c.pixl_versions.last()
    {
        let (matrices, _) = profile::pixl(version, name, analog_balance)?;
        c.as_shot_white = white_point(&matrices, neutral);
    }
    Ok(info)
}

/// The white the camera balanced for when it took the picture, in the model
/// the `WhiteBalance` grade op uses — so a host can start its temperature
/// and tint sliders where the camera left them.
///
/// The camera records its white balance as channel multipliers; the
/// illuminant's response in the camera's own space — its *neutral* — is
/// their reciprocal. The camera's colour matrices map XYZ into that space
/// (the DNG `ColorMatrix` convention; their scale does not matter to a
/// chromaticity), so the white is `inverse(matrix) · neutral`, as CIE xy, and
/// then the temperature and tint whose white that is
/// ([`crate::color::grade_run::temperature_tint`]). The matrix is the one
/// `RawMode::Scene` develops with (`crate::raw_scene::as_shot`), so stating
/// this white as `RawWhiteBalance::Stated` develops as `AsShot` does.
///
/// `None` when the camera recorded no white balance, carries no usable
/// three-colour matrix (none in LibRaw's table, a four-colour sensor's
/// 4 × 3), or the white is not one the op could name. Read without decoding
/// the photosites: the matrices and multipliers are the container's.
fn white_point(matrices: &[sensor::CameraMatrix], neutral: Option<&[f64]>) -> Option<WhitePoint> {
    let (xy, _) = crate::raw_scene::as_shot(matrices, neutral)?;
    let (kelvin, tint) = crate::color::grade_run::temperature_tint(xy)?;
    Some(WhitePoint {
        x: xy[0] as f32,
        y: xy[1] as f32,
        temperature_kelvin: kelvin as f32,
        tint: tint as f32,
    })
}

/// `Encode::Dng`: the RAW at `data` as a DNG, through PIXL's DNG writer.
/// A DNG source is read by PIXL's reader (its colour, profile and opcode
/// tags travel verbatim), every other RAW by LibRaw, frame `index`. `name`
/// is the source file's name (empty when it came as bytes), recorded as
/// OriginalRawFileName.
pub(crate) fn to_dng(
    data: &[u8],
    name: &str,
    opts: &crate::dng::write::Options,
    index: u32,
    threads: usize,
    cancel: Cancel,
    cap: Cap<'_>,
) -> Result<(Vec<u8>, crate::request::DngWritten), PixlError> {
    use crate::dng::read::{Dng, tag};
    use crate::dng::write::{self, Frame, Original};
    cancel.check("decode")?;
    if crate::dng::read::is_dng(data) {
        if index != 0 {
            return Err(PixlError::invalid(
                "encode.index",
                "a DNG holds one raw image — set index to 0",
            ));
        }
        let dng = Dng::parse(data)?;
        if dng.opcodes_before_linearization() {
            return Err(PixlError::unsupported(
                "dng from dng",
                "this DNG's OpcodeList1 acts on its values before its LinearizationTable maps them, and PIXL writes the values linearised — the order would be lost",
            ));
        }
        dng.check_size(dng.raw_ifd(), cap)?;
        let (sensor, _) = dng.sensor(threads, None)?;
        cancel.check("decode")?;
        let root = dng.tiff.root();
        let raw = dng.raw_ifd();
        let profile = write::PROFILE_TAGS
            .iter()
            .filter_map(|&t| dng.field(root, t))
            .collect();
        // NoiseProfile may stand in IFD0 (the reader falls back to it).
        let raw_tags = write::RAW_TAGS
            .iter()
            .filter_map(|&t| {
                dng.field(raw, t).or_else(|| {
                    (t == tag::NOISE_PROFILE)
                        .then(|| dng.field(root, t))
                        .flatten()
                })
            })
            .collect();
        let original = if root.get(tag::ORIGINAL_RAW_FILE_DATA).is_some() {
            Original::Embedded(
                [
                    tag::ORIGINAL_RAW_FILE_NAME,
                    tag::ORIGINAL_RAW_FILE_DATA,
                    tag::ORIGINAL_RAW_FILE_DIGEST,
                ]
                .iter()
                .filter_map(|&t| dng.field(root, t))
                .collect(),
            )
        } else {
            Original::None
        };
        let (make, model, unique) = dng.camera();
        let unique_model = unique
            .or_else(|| match (&make, &model) {
                (Some(a), Some(b)) => Some(format!("{a} {b}")),
                (a, b) => a.clone().or(b.clone()),
            })
            .unwrap_or_else(|| "unknown camera".to_string());
        let frame = Frame {
            sensor: &sensor,
            orientation: dng.orientation(),
            unique_model,
            make,
            model,
            exif: dng.exif_fields(),
            maker_note: None,
            plane_colours: dng.cfa_plane_colours(),
            private_data: dng.stored(root, tag::DNG_PRIVATE_DATA).map(<[u8]>::to_vec),
            profile,
            raw_tags,
            as_shot: None,
            original,
            notes: Vec::new(),
        };
        return write::write(&frame, opts, threads, cancel);
    }

    let mut handle = open(data, index)?;
    cancel.check("decode")?;
    let info = handle.info().map_err(|e| decode_error(&e))?;
    // A file of several frames is fine: `index` named one.
    sensor::refuse_unsupported_frames(&info, false)?;
    cap.check(u64::from(info.raw_width), u64::from(info.raw_height))?;
    let captured = Captured::from_handle(&handle);
    unpack(&mut handle, cancel)?;
    cancel.check("decode")?;
    let sensor = Sensor::from_libraw(&handle, data, false)?;
    let make = libraw::c_text(&info.make);
    let model = libraw::c_text(&info.model);
    // The neutral as exact ratios of the camera's multipliers, green's
    // over each colour's.
    let colours = sensor.colours();
    let as_shot = sensor
        .as_shot_neutral
        .as_ref()
        .filter(|_| colours >= 3)
        .and_then(|_| {
            (0..colours)
                .map(|c| write::ratio(info.cam_mul[1], info.cam_mul[c]))
                .collect::<Option<Vec<_>>>()
        });
    let mut notes = Vec::new();
    if captured.maker_note.is_none() {
        notes.push(
            "the camera's MakerNote is not carried: LibRaw met none in the Exif IFD (a CR3 keeps its own in a block of its own)".to_string(),
        );
    }
    let exif = crate::exif::Exif {
        root: captured.root.clone(),
        exif: (!captured.exif.is_empty()).then(|| captured.exif.clone()),
        gps: (!captured.gps.is_empty()).then(|| captured.gps.clone()),
    };
    let unique_model = format!("{make} {model}").trim().to_string();
    let frame = Frame {
        sensor: &sensor,
        orientation: sensor::exif_orientation(info.flip),
        unique_model: if unique_model.is_empty() {
            "unknown camera".to_string()
        } else {
            unique_model
        },
        make: (!make.is_empty()).then_some(make),
        model: (!model.is_empty()).then_some(model),
        exif,
        maker_note: captured.maker_note.clone(),
        plane_colours: None,
        private_data: None,
        profile: Vec::new(),
        raw_tags: Vec::new(),
        as_shot,
        original: Original::Camera {
            name: name.to_string(),
            bytes: data,
        },
        notes,
    };
    write::write(&frame, opts, threads, cancel)
}

#[cfg(test)]
mod preview_tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/images")
            .join(name);
        std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
    }

    /// The JPEG header read in place at LibRaw's offset is the header of
    /// the bytes LibRaw unpacks, for every JPEG preview a camera format
    /// lists: probe's size is the one `EmbeddedPreview` decodes.
    #[cfg_attr(
        not(all(feature = "raw", feature = "jpeg")),
        ignore = "needs raw and jpeg"
    )]
    #[test]
    fn a_previews_header_in_place_is_the_unpacked_previews() {
        for name in ["raw_test.CR2", "xtrans_test.RAF"] {
            let data = fixture(name);
            let mut handle = open(&data, 0).unwrap();
            let info = handle.info().unwrap();
            let mut jpegs = 0;
            for (index, t) in preview_order(&handle, info.thumb_count) {
                if t.format != 4 {
                    continue;
                }
                let unpacked = handle.thumb(index).unwrap();
                let whole = jpeg_sys::header(&unpacked.data, "preview").ok();
                let in_place = preview_jpeg_header(&data, &t);
                assert_eq!(
                    whole.map(|h| (h.width, h.height, h.lossless)),
                    in_place.map(|h| (h.width, h.height, h.lossless)),
                    "{name}: preview {index}"
                );
                jpegs += 1;
            }
            assert!(jpegs > 0, "{name}: no JPEG preview listed");
        }
    }

    /// `decode_reduce: None` is the preview `EmbeddedPreview` made before
    /// the reduced decode existed, byte for byte: the first decodable
    /// preview's bytes through the full-size JPEG decoder, sRGB, turned.
    #[cfg_attr(
        not(all(feature = "raw", feature = "jpeg")),
        ignore = "needs raw and jpeg"
    )]
    #[test]
    fn no_reduction_is_the_preview_as_before_byte_for_byte() {
        for name in ["raw_test.CR2", "xtrans_test.RAF"] {
            let data = fixture(name);
            let mut handle = open(&data, 0).unwrap();
            let info = handle.info().unwrap();
            let got = embedded_preview(&mut handle, info.thumb_count, info.flip, Cap::NONE, None)
                .unwrap();

            let mut handle = open(&data, 0).unwrap();
            let (index, t) = preview_order(&handle, info.thumb_count)
                .into_iter()
                .find(|(_, t)| t.format == 4)
                .unwrap();
            let thumb = handle.thumb(index).unwrap();
            let img = crate::decode::jpeg::decode_jpeg_capped(&thumb.data, Cap::NONE).unwrap();
            let img = Image {
                meta: Meta {
                    cicp: Some(crate::color::Cicp::SRGB),
                    ..Meta::default()
                },
                ..img
            };
            let orientation = Orientation::from_exif(preview_orientation(&t, info.flip))
                .unwrap_or(Orientation::Normal);
            let want = orient(img, orientation);
            assert_eq!((got.width, got.height), (want.width, want.height), "{name}");
            assert_eq!(got.channels, want.channels, "{name}");
            assert!(got.data == want.data, "{name}: the pixels differ");
        }
    }

    /// A bitmap listing is decodable exactly when `EmbeddedPreview` would
    /// decode it: 8-bit, grey or RGB, every byte present.
    #[test]
    fn a_bitmap_is_decodable_as_embedded_preview_judges_it() {
        let bitmap = |format, colors, len| libraw::Thumb {
            format,
            width: 4,
            height: 3,
            colors,
            data: vec![0; len],
        };
        assert!(bitmap_decodable(&bitmap(2, 3, 36)));
        assert!(bitmap_decodable(&bitmap(2, 1, 12)));
        assert!(!bitmap_decodable(&bitmap(2, 3, 35)), "short");
        assert!(!bitmap_decodable(&bitmap(2, 4, 48)), "four colours");
        assert!(!bitmap_decodable(&bitmap(3, 3, 72)), "16-bit");
        assert!(!bitmap_decodable(&bitmap(1, 3, 36)), "a JPEG");
    }

    /// A header in place needs a stated offset inside the file.
    #[test]
    fn a_preview_outside_the_file_has_no_header() {
        let data = fixture("raw_test.CR2");
        let at = |offset: i64, length: u32| libraw::ThumbInfo {
            format: 4,
            width: 0,
            height: 0,
            flip: 0,
            length,
            offset,
        };
        assert!(preview_jpeg_header(&data, &at(-1, 1000)).is_none());
        assert!(preview_jpeg_header(&data, &at(data.len() as i64, 1000)).is_none());
        assert!(preview_jpeg_header(&data, &at(0, 1)).is_none());
    }
}
