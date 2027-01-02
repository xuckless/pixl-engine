//! A RAW frame as every develop path reads it: the samples, their layout,
//! levels, areas and colour, in PIXL's own terms rather than a decoder's.
//!
//! LibRaw fills it for camera formats ([`Sensor::from_libraw`]), PIXL's own
//! DNG reader for DNG (`crate::dng::read`); `RawMode::Scene`
//! (`crate::raw_scene`), `RawMode::Develop` (`super::develop`) and the DNG
//! writer read only this. Coordinates are the stored image's: `(0, 0)` is its
//! first photosite, and every tile (the colour filter array, the black level)
//! is anchored there.

use std::borrow::Cow;

use crate::demosaic::Cfa;
use crate::error::PixlError;
use crate::raw::database::CameraName;
use crate::request::InputFormat;
use crate::source_info::CameraNameForm;

use super::libraw::{self, Handle};

const RAW: InputFormat = InputFormat::Raw;

/// A rectangle of the stored image, in photosites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Area {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl Area {
    pub(crate) fn inside(self, outer: Area) -> bool {
        self.width > 0
            && self.height > 0
            && self.x >= outer.x
            && self.y >= outer.y
            && self.x + self.width <= outer.x + outer.width
            && self.y + self.height <= outer.y + outer.height
    }
}

/// The light a colour matrix was calibrated under, by its EXIF LightSource
/// code. The names are the ones `RawReport::matrices` has always used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Illuminant {
    Unknown,
    Daylight,
    Fluorescent,
    Tungsten,
    Flash,
    FineWeather,
    CloudyWeather,
    Shade,
    DaylightFluorescent,
    DaylightWhiteFluorescent,
    CoolWhiteFluorescent,
    WhiteFluorescent,
    WarmWhiteFluorescent,
    /// A light stated by its chromaticity (DNG 1.6's IlluminantData), the
    /// temperature its white names.
    Other,
    A,
    B,
    C,
    D55,
    D65,
    D75,
    D50,
    IsoStudioTungsten,
}

impl Illuminant {
    /// The illuminant an EXIF LightSource value names; `None` for a code
    /// EXIF does not define (and for 255, "other", whose white the code
    /// alone does not say).
    pub(crate) fn from_exif(code: u32) -> Option<Illuminant> {
        use Illuminant::*;
        Some(match code {
            0 => Unknown,
            1 => Daylight,
            2 => Fluorescent,
            3 => Tungsten,
            4 => Flash,
            9 => FineWeather,
            10 => CloudyWeather,
            11 => Shade,
            12 => DaylightFluorescent,
            13 => DaylightWhiteFluorescent,
            14 => CoolWhiteFluorescent,
            15 => WhiteFluorescent,
            16 => WarmWhiteFluorescent,
            17 => A,
            18 => B,
            19 => C,
            20 => D55,
            21 => D65,
            22 => D75,
            23 => D50,
            24 => IsoStudioTungsten,
            _ => return None,
        })
    }

    /// The EXIF LightSource code (255 for `Other`).
    pub(crate) fn exif_code(self) -> u16 {
        use Illuminant::*;
        match self {
            Unknown => 0,
            Daylight => 1,
            Fluorescent => 2,
            Tungsten => 3,
            Flash => 4,
            FineWeather => 9,
            CloudyWeather => 10,
            Shade => 11,
            DaylightFluorescent => 12,
            DaylightWhiteFluorescent => 13,
            CoolWhiteFluorescent => 14,
            WhiteFluorescent => 15,
            WarmWhiteFluorescent => 16,
            A => 17,
            B => 18,
            C => 19,
            D55 => 20,
            D65 => 21,
            D75 => 22,
            D50 => 23,
            IsoStudioTungsten => 24,
            Other => 255,
        }
    }

    /// The temperature the DNG SDK assigns each light source
    /// (`dng_camera_profile::IlluminantToTemperature`), which is what DNG
    /// dual-illuminant interpolation weights by. `None` for `Unknown`.
    pub(crate) fn kelvin(self) -> Option<f64> {
        use Illuminant::*;
        Some(match self {
            A | Tungsten => 2850.0,
            IsoStudioTungsten => 3200.0,
            D50 => 5000.0,
            D55 | Daylight | FineWeather | Flash | B => 5500.0,
            D65 | C | CloudyWeather => 6500.0,
            D75 | Shade => 7500.0,
            DaylightFluorescent => (5700.0 + 7100.0) * 0.5,
            DaylightWhiteFluorescent => (4600.0 + 5500.0) * 0.5,
            CoolWhiteFluorescent | Fluorescent => (3800.0 + 4500.0) * 0.5,
            WhiteFluorescent => (3250.0 + 3800.0) * 0.5,
            WarmWhiteFluorescent => (2600.0 + 3250.0) * 0.5,
            Unknown | Other => return None,
        })
    }
}

/// One calibration of the camera's colour, with the light it was fitted
/// under (`crate::raw::profile` reads these; DNG 1.7.1 chapter 6 names the
/// parts).
#[derive(Debug, Clone)]
pub(crate) struct CameraMatrix {
    pub illuminant: Illuminant,
    pub kelvin: f64,
    /// IlluminantData's chromaticity, for [`Illuminant::Other`].
    pub xy: Option<[f64; 2]>,
    /// XYZ → camera, one row per camera colour (3, or 4 for a four-colour
    /// sensor): `AnalogBalance · CameraCalibration · ColorMatrix`, the
    /// calibration and balance where they take part.
    pub xyz_to_camera: Vec<[f64; 3]>,
    /// The colour matrix alone, as the file (or the caller) states it.
    pub color_matrix: Vec<[f64; 3]>,
    /// The camera calibration that took part (a three-colour camera's).
    pub calibration: Option<[[f64; 3]; 3]>,
    /// The forward matrix, as stated (a three-colour camera's): the
    /// white-balanced camera → XYZ D50.
    pub forward: Option<[[f64; 3]; 3]>,
    /// Where it came from, for `RawReport`.
    pub source: String,
}

/// A level per photosite position and sample: a `width × height` tile
/// repeating from the stored image's `(0, 0)`, `samples` values per
/// position, plus a value per stored row and per stored column where the
/// file states one (a DNG's BlackLevelDeltaV and BlackLevelDeltaH; zero
/// outside its active area).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Levels {
    pub width: usize,
    pub height: usize,
    pub samples: usize,
    pub values: Vec<f32>,
    pub rows: Option<Vec<f32>>,
    pub cols: Option<Vec<f32>>,
}

impl Levels {
    /// A tile with no per-row or per-column part.
    pub(crate) fn tile(width: usize, height: usize, samples: usize, values: Vec<f32>) -> Levels {
        Levels {
            width,
            height,
            samples,
            values,
            rows: None,
            cols: None,
        }
    }

    #[inline]
    pub(crate) fn at(&self, row: usize, col: usize, sample: usize) -> f32 {
        let mut v = self.values
            [((row % self.height) * self.width + col % self.width) * self.samples + sample];
        if let Some(r) = &self.rows {
            v += r.get(row).copied().unwrap_or(0.0);
        }
        if let Some(c) = &self.cols {
            v += c.get(col).copied().unwrap_or(0.0);
        }
        v
    }
}

/// How the samples are laid out.
#[derive(Debug, Clone)]
pub(crate) enum Layout {
    /// A colour filter array: one sample per photosite.
    Cfa(Cfa),
    /// One sample per photosite, every one the same colour.
    Mono,
    /// `channels` samples per photosite, already one per colour (a linear
    /// DNG, a multi-shot frame).
    Linear { channels: usize },
}

/// The sample values: integers (borrowed from LibRaw, or decoded by PIXL's
/// DNG reader), or floats (a floating-point DNG, never requantised).
#[derive(Clone)]
pub(crate) enum SampleData<'a> {
    U16(Cow<'a, [u16]>),
    F32(Vec<f32>),
}

/// The samples: `per_pixel` per photosite (at least the layout's channels),
/// rows `stride` apart (both in samples).
#[derive(Clone)]
pub(crate) struct Samples<'a> {
    pub data: SampleData<'a>,
    pub per_pixel: usize,
    pub stride: usize,
}

/// A RAW frame, ready for a develop.
#[derive(Clone)]
pub(crate) struct Sensor<'a> {
    /// The stored image, photosites.
    pub width: usize,
    pub height: usize,
    pub samples: Samples<'a>,
    pub layout: Layout,
    /// The active area, and the default crop (both absolute; the crop lies
    /// inside the area).
    pub active: Area,
    pub crop: Option<Area>,
    pub black: Levels,
    pub white: Levels,
    /// Every usable matrix, sorted by temperature, then light-source code.
    pub matrices: Vec<CameraMatrix>,
    /// The analog balance that took part in `matrices` (a DNG's
    /// AnalogBalance), one per colour; `None` when there is none.
    pub analog_balance: Option<Vec<f64>>,
    /// The as-shot white's camera response, one per colour (the reciprocals
    /// of the camera's white-balance multipliers); `None` when the camera
    /// recorded none.
    pub as_shot_neutral: Option<Vec<f64>>,
    /// A DNG's NoiseProfile (tag 51041): `[S, O]` per colour (red, green,
    /// blue), or one pair for all, the noise variance being `S·x + O` at
    /// the scaled value `x`; `None` when the file has none (a camera format
    /// never does).
    pub noise_profile: Option<Vec<[f64; 2]>>,
    /// What decoded it.
    pub decoder: String,
    /// The camera's names, as PIXL's camera database matches them: LibRaw's
    /// normalised make and model, or a DNG's own Make and Model. `None` when
    /// the file names no camera.
    pub camera: Option<CameraName>,
}

impl Sensor<'_> {
    /// Samples per photosite.
    pub(crate) fn channels(&self) -> usize {
        match self.layout {
            Layout::Cfa(_) | Layout::Mono => 1,
            Layout::Linear { channels } => channels,
        }
    }

    /// Colours the camera distinguishes (3 or 4; 1 for a monochrome sensor).
    pub(crate) fn colours(&self) -> usize {
        match &self.layout {
            Layout::Cfa(cfa) => cfa.colour_count(),
            Layout::Mono => 1,
            Layout::Linear { channels } => *channels,
        }
    }

    /// A sample as a float: `channel` of the photosite at `(row, col)`.
    #[inline]
    pub(crate) fn sample(&self, row: usize, col: usize, channel: usize) -> f32 {
        let i = row * self.samples.stride + col * self.samples.per_pixel + channel;
        match &self.samples.data {
            SampleData::U16(d) => f32::from(d[i]),
            SampleData::F32(d) => d[i],
        }
    }

    /// What a sample reads as unscaled: integers over the full 16-bit
    /// range (`v / 65535`), floats as they are.
    pub(crate) fn unscaled(&self) -> f32 {
        match self.samples.data {
            SampleData::U16(_) => 65535.0,
            SampleData::F32(_) => 1.0,
        }
    }

    /// Whether the samples are floating point.
    pub(crate) fn is_float(&self) -> bool {
        matches!(self.samples.data, SampleData::F32(_))
    }

    /// This sensor holding its own samples (a copy of LibRaw's buffer), so
    /// it outlives the reader's handle: the graph's `Mosaic` value.
    pub(crate) fn into_owned(self, threads: usize) -> Sensor<'static> {
        Sensor {
            width: self.width,
            height: self.height,
            samples: Samples {
                data: match self.samples.data {
                    SampleData::U16(Cow::Owned(d)) => SampleData::U16(Cow::Owned(d)),
                    // The decoder's whole mosaic, copied on `threads`.
                    SampleData::U16(Cow::Borrowed(d)) => {
                        let mut copy = vec![0u16; d.len()];
                        crate::par::for_each_run(&mut copy, 1, threads, |first, run| {
                            run.copy_from_slice(&d[first..first + run.len()]);
                        });
                        SampleData::U16(Cow::Owned(copy))
                    }
                    SampleData::F32(d) => SampleData::F32(d),
                },
                per_pixel: self.samples.per_pixel,
                stride: self.samples.stride,
            },
            layout: self.layout,
            active: self.active,
            crop: self.crop,
            black: self.black,
            white: self.white,
            matrices: self.matrices,
            analog_balance: self.analog_balance,
            as_shot_neutral: self.as_shot_neutral,
            noise_profile: self.noise_profile,
            decoder: self.decoder,
            camera: self.camera,
        }
    }
}

/// LibRaw's flip code as the EXIF orientation it encodes (LibRaw's own
/// `"12435867"[flip]`); 1 for a code outside 0–7.
pub(crate) fn exif_orientation(flip: i32) -> u16 {
    const EXIF: [u16; 8] = [1, 2, 4, 3, 5, 8, 6, 7];
    usize::try_from(flip)
        .ok()
        .and_then(|f| EXIF.get(f))
        .copied()
        .unwrap_or(1)
}

fn unsupported(detail: impl std::fmt::Display) -> PixlError {
    PixlError::unsupported("raw decode", detail)
}

/// What makes a file something PIXL will not develop, said by name. Read
/// before the photosites are decoded (`info` after open). `one_frame`:
/// whether a file holding several frames is refused (it is in the pixel
/// modes; a DNG names its frame with `Encode::Dng::index`).
pub(crate) fn refuse_unsupported_frames(
    info: &crate::libraw_sys::PixlRawInfo,
    one_frame: bool,
) -> Result<(), PixlError> {
    let camera = camera_name(info);
    if info.is_foveon != 0 {
        return Err(unsupported(format!(
            "{camera}: a Foveon (three-layer) sensor, which PIXL does not develop — use RawMode::EmbeddedPreview"
        )));
    }
    if info.fuji_width != 0 {
        return Err(unsupported(format!(
            "{camera}: a Fujifilm SuperCCD sensor, whose photosites lie on a 45° grid PIXL does not develop — use RawMode::EmbeddedPreview"
        )));
    }
    if info.phase_one_format != 0 {
        return Err(unsupported(format!(
            "{camera}: a Phase One IIQ file, whose per-column black levels and sensor calibration PIXL does not apply yet — use RawMode::EmbeddedPreview"
        )));
    }
    if info.as_shot_wb_applied != 0 {
        return Err(unsupported(format!(
            "{camera}: the camera stored this frame already white-balanced and interpolated (an sRAW/mRAW or similar), not a sensor mosaic — use RawMode::EmbeddedPreview"
        )));
    }
    if info.is_floating_point != 0 {
        return Err(unsupported(format!(
            "{camera}: floating-point samples, which LibRaw would requantise"
        )));
    }
    if info.decoder_flags & libraw::DECODER_UNSUPPORTED_FORMAT != 0 {
        return Err(unsupported(format!(
            "{camera}: compressed in a way LibRaw {LIBRAW_VERSION} cannot decode"
        )));
    }
    if one_frame && info.raw_count > 1 {
        return Err(PixlError::unsupported(
            "raw frames",
            format!(
                "{camera}: this file holds {} frames (pixel shift, a burst or a multi-shot capture); PIXL will not reduce it to one silently — use RawMode::EmbeddedPreview, or convert it to DNG naming the frame with Encode::Dng::index",
                info.raw_count
            ),
        ));
    }
    Ok(())
}

/// The camera as PIXL's camera database knows it: LibRaw's own
/// identification of the body (`normalized_make`, `normalized_model`).
pub(crate) fn normalised_name(info: &crate::libraw_sys::PixlRawInfo) -> Option<CameraName> {
    CameraName::new(
        CameraNameForm::LibRaw,
        &libraw::c_text(&info.normalized_make),
        &libraw::c_text(&info.normalized_model),
    )
}

/// The camera, for messages: LibRaw's make and model.
pub(crate) fn camera_name(info: &crate::libraw_sys::PixlRawInfo) -> String {
    let make = libraw::c_text(&info.make);
    let model = libraw::c_text(&info.model);
    match (make.is_empty(), model.is_empty()) {
        (true, true) => "this camera".to_string(),
        (false, true) => make,
        (true, false) => model,
        (false, false) => format!("{make} {model}"),
    }
}

/// The DNG LightSource code LibRaw stores when a tag is absent.
const NO_ILLUMINANT: u32 = 0xffff;
/// Unset `raw_inset_crops` fields.
const UNSET_CROP: u16 = 0xffff;

/// Where a LibRaw frame's photosites lie, read from its header alone: the
/// active area, the default crop as the develop keeps it, and which colour
/// each photosite is. `samples` is the samples per photosite of the
/// unpacked frame (1 for a colour filter array, 3 or 4 for a linear one).
pub(crate) struct LibrawGeometry {
    pub active: Area,
    pub crop: Option<Area>,
    pub layout: Layout,
}

pub(crate) fn libraw_geometry(
    info: &crate::libraw_sys::PixlRawInfo,
    samples: usize,
    (width, height): (usize, usize),
) -> Result<LibrawGeometry, PixlError> {
    let camera = camera_name(info);
    let (top, left) = (info.top_margin as usize, info.left_margin as usize);
    let active = Area {
        x: left,
        y: top,
        width: info.width as usize,
        height: info.height as usize,
    };
    let full = Area {
        x: 0,
        y: 0,
        width,
        height,
    };
    if !active.inside(full) {
        return Err(PixlError::decode(
            RAW,
            format!("the active area {active:?} is not inside the {width}×{height} sensor"),
        ));
    }

    // ── the layout: which colour each photosite (or sample) is ─────────
    let colors = usize::try_from(info.colors).unwrap_or(0);
    if !(1..=4).contains(&colors) {
        return Err(PixlError::decode(
            RAW,
            format!("{camera}: LibRaw states {} colours", info.colors),
        ));
    }
    let libraw_colour = |row: usize, col: usize| libraw_colour_at(info, top, left, row, col);
    let layout = match (samples, info.filters) {
        (1, 0) if colors == 1 => Layout::Mono,
        (1, 0) => {
            return Err(unsupported(format!(
                "{camera}: one sample per photosite with no colour filter array and {colors} colours"
            )));
        }
        (1, 9) | (1, 1000..) => {
            let (tw, th) = if info.filters == 9 { (6, 6) } else { (2, 8) };
            let letters = cdesc(info, colors);
            let mut tile = Vec::with_capacity(tw * th);
            for row in 0..th {
                for col in 0..tw {
                    let c = libraw_colour(row, col);
                    // A three-colour camera's second green is green.
                    tile.push(if colors == 3 && c == 3 { 1 } else { c as u8 });
                }
            }
            let (tile, th) = minimal(tw, th, tile);
            let cfa = Cfa::with_letters(tw, th, tile, letters).ok_or_else(|| {
                unsupported(format!(
                    "{camera}: an unusable colour filter array (LibRaw filters {:#x}, {colors} colours, `{}`)",
                    info.filters,
                    libraw::c_text(&info.cdesc)
                ))
            })?;
            Layout::Cfa(cfa)
        }
        (1, f) => {
            return Err(unsupported(format!(
                "{camera}: a colour filter array of a kind PIXL does not read (LibRaw filters {f})"
            )));
        }
        // LibRaw keeps a three-colour linear frame in a four-sample
        // image; the fourth sample is unused.
        (3 | 4, 0) if (3..=samples).contains(&colors) => Layout::Linear { channels: colors },
        (n, f) => {
            return Err(unsupported(format!(
                "{camera}: {n} samples per photosite with LibRaw filters {f}"
            )));
        }
    };

    // ── the default crop ─────────────────────────────────────────────────
    // LibRaw's: the camera's own, with its left and top edges moved up to
    // a multiple of the colour filter array's period (2, or 6 for
    // X-Trans; LibRaw keeps the phase for its own pipeline). PIXL crops
    // after the demosaic, where phase does not matter, but the moved edge
    // is what LibRaw states: the RAF fixture's 28, 4896 reads 30, 4894.
    // The crop is kept where it lies inside the active area: a Canon
    // CR3's default crop (inclusive corners) overhangs LibRaw's active
    // area (from the sensor information) by a photosite right and below.
    let [cl, ct, cw, ch] = info.inset_crop;
    let crop = if [cl, ct, cw, ch].contains(&UNSET_CROP) || cw == 0 || ch == 0 {
        None
    } else {
        let (x0, y0) = (usize::from(cl).max(active.x), usize::from(ct).max(active.y));
        let x1 = (usize::from(cl) + usize::from(cw)).min(active.x + active.width);
        let y1 = (usize::from(ct) + usize::from(ch)).min(active.y + active.height);
        if x1 <= x0 || y1 <= y0 {
            return Err(PixlError::decode(
                RAW,
                format!(
                    "{camera}: the file's default crop ({cl}, {ct}, {cw} × {ch}) lies outside its active area {active:?}"
                ),
            ));
        }
        let c = Area {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        };
        (c != active).then_some(c)
    };

    Ok(LibrawGeometry {
        active,
        crop,
        layout,
    })
}

/// LibRaw's own colour index of the photosite at stored `(row, col)`,
/// before the second green is folded into green (cblack is indexed by it).
fn libraw_colour_at(
    info: &crate::libraw_sys::PixlRawInfo,
    top: usize,
    left: usize,
    row: usize,
    col: usize,
) -> usize {
    if info.filters == 9 {
        let r = (row as i64 - top as i64).rem_euclid(6) as usize;
        let c = (col as i64 - left as i64).rem_euclid(6) as usize;
        info.xtrans[r * 6 + c].clamp(0, 3) as usize
    } else {
        // FC() reads rows modulo 8 and columns modulo 2 of the visible
        // area; margins are even, so the stored position modulo 8 relative
        // to the margin is exact.
        let r = (row as i64 - top as i64).rem_euclid(8) as u32;
        let c = (col as i64 - left as i64).rem_euclid(2) as u32;
        ((info.filters >> ((((r << 1) & 14) | (c & 1)) << 1)) & 3) as usize
    }
}

/// LibRaw's black and white levels as PIXL's tiles (item 47). Black is
/// `black + cblack[colour] + pattern`, the colour repeating with the filter
/// array from the stored origin and the pattern from the active area's.
/// White is `linear_max` where the camera states one below `maximum`.
fn libraw_levels(
    info: &crate::libraw_sys::PixlRawInfo,
    pattern: &[u32],
    layout: &Layout,
    camera: &str,
) -> Result<(Levels, Levels), PixlError> {
    let (top, left) = (info.top_margin as usize, info.left_margin as usize);
    let (pr, pc) = (info.pattern_rows as usize, info.pattern_cols as usize);
    let pattern_used = pr > 0 && pc > 0 && pattern.len() == pr * pc;
    let samples = match *layout {
        Layout::Linear { channels } => channels,
        Layout::Cfa(_) | Layout::Mono => 1,
    };
    let (cfa_w, cfa_h) = match layout {
        Layout::Cfa(cfa) => cfa.size(),
        Layout::Mono | Layout::Linear { .. } => (1, 1),
    };
    // The colour term repeats with the colour filter array from the
    // stored origin, the pattern with itself from the active area's: the
    // tile is their least common multiple.
    let (tw, th) = if pattern_used {
        (lcm(cfa_w, pc), lcm(cfa_h, pr))
    } else {
        (cfa_w, cfa_h)
    };
    if tw * th > 4096 {
        return Err(PixlError::decode(
            RAW,
            format!("{camera}: a {tw}×{th} black-level tile"),
        ));
    }
    let mut blacks = Vec::with_capacity(tw * th * samples);
    for row in 0..th {
        for col in 0..tw {
            let pattern_term = if pattern_used {
                let r = (row as i64 - top as i64).rem_euclid(pr as i64) as usize;
                let c = (col as i64 - left as i64).rem_euclid(pc as i64) as usize;
                pattern[r * pc + c] as f32
            } else {
                0.0
            };
            for s in 0..samples {
                let index = match layout {
                    Layout::Cfa(_) => libraw_colour_at(info, top, left, row, col),
                    Layout::Mono => 0,
                    Layout::Linear { .. } => s,
                };
                blacks.push(info.black as f32 + info.cblack[index.min(3)] as f32 + pattern_term);
            }
        }
    }
    let black = Levels::tile(tw, th, samples, blacks);
    // White: where the camera says its response ends, per colour, when it
    // says so below the file's maximum (Canon's SpecularWhiteLevel,
    // Sony's and Panasonic's per-channel white, Olympus's sensor
    // calibration: LibRaw's `linear_max`); else LibRaw's maximum. A DNG
    // states its WhiteLevel, which is the maximum.
    let white_of = |index: usize| -> f32 {
        let stated = info.linear_max[index.min(3)];
        if info.dng_version == 0 && stated > 0 && stated < info.maximum {
            stated as f32
        } else {
            info.maximum as f32
        }
    };
    let mut whites = Vec::with_capacity(cfa_w * cfa_h * samples);
    for row in 0..cfa_h {
        for col in 0..cfa_w {
            for s in 0..samples {
                whites.push(white_of(match layout {
                    Layout::Cfa(_) => libraw_colour_at(info, top, left, row, col),
                    Layout::Mono => 0,
                    Layout::Linear { .. } => s,
                }));
            }
        }
    }
    let white = Levels::tile(cfa_w, cfa_h, samples, whites);
    Ok((black, white))
}

impl<'a> Sensor<'a> {
    /// The frame LibRaw unpacked. `file` is the RAW file itself, read for
    /// the two DNG tags LibRaw does not keep (the calibration signatures).
    /// `one_frame` as [`refuse_unsupported_frames`].
    pub(crate) fn from_libraw(
        handle: &'a Handle<'_>,
        file: &[u8],
        one_frame: bool,
    ) -> Result<Sensor<'a>, PixlError> {
        let info = handle.info().map_err(|e| PixlError::decode(RAW, e))?;
        refuse_unsupported_frames(&info, one_frame)?;
        let camera = camera_name(&info);
        if info.data_errors > 0 {
            return Err(PixlError::decode(
                RAW,
                format!(
                    "{camera}: the decoder met {} stretch(es) of corrupt data in this file",
                    info.data_errors
                ),
            ));
        }
        let mosaic = handle.mosaic().map_err(|e| PixlError::decode(RAW, e))?;
        let (width, height) = (mosaic.width, mosaic.height);
        if width != info.raw_width as usize || height != info.raw_height as usize {
            return Err(PixlError::decode(
                RAW,
                format!(
                    "the decoded frame is {width}×{height}, the file states {}×{}",
                    info.raw_width, info.raw_height
                ),
            ));
        }
        let LibrawGeometry {
            active,
            crop,
            layout,
        } = libraw_geometry(&info, mosaic.samples, (width, height))?;

        // ── levels ───────────────────────────────────────────────────────────
        let pattern = handle
            .black_pattern()
            .map_err(|e| PixlError::decode(RAW, e))?;
        let (black, white) = libraw_levels(&info, &pattern, &layout, &camera)?;

        // ── colour ───────────────────────────────────────────────────────────
        let (matrices, as_shot_neutral) = colour(&info, file);

        Ok(Sensor {
            width,
            height,
            samples: Samples {
                data: SampleData::U16(Cow::Borrowed(mosaic.data)),
                per_pixel: mosaic.samples,
                stride: mosaic.stride,
            },
            layout,
            active,
            crop,
            black,
            white,
            matrices,
            analog_balance: None,
            as_shot_neutral,
            noise_profile: None,
            decoder: format!("LibRaw {}", LIBRAW_VERSION),
            camera: normalised_name(&info),
        })
    }
}

/// The camera's colour, as the container states it (nothing needs decoding):
/// its usable matrices, and its as-shot neutral (the reciprocals of the
/// white-balance multipliers, one per colour).
pub(crate) fn colour(
    info: &crate::libraw_sys::PixlRawInfo,
    file: &[u8],
) -> (Vec<CameraMatrix>, Option<Vec<f64>>) {
    let colors = usize::try_from(info.colors).unwrap_or(0).clamp(1, 4);
    let matrices = if colors < 3 {
        Vec::new()
    } else if info.dng_version != 0 {
        dng_matrices(info, colors, file)
    } else {
        camera_matrix(info, colors)
    };
    let mul = &info.cam_mul[..colors];
    let neutral = (colors > 1 && mul.iter().all(|v| v.is_finite() && *v > 0.0))
        .then(|| mul.iter().map(|&m| 1.0 / f64::from(m)).collect());
    (matrices, neutral)
}

/// The LibRaw release the build links.
pub(crate) const LIBRAW_VERSION: &str = "0.22.2";

/// LibRaw's colour letters (`cdesc`), for a tile's name.
fn cdesc(info: &crate::libraw_sys::PixlRawInfo, colors: usize) -> [u8; 4] {
    let text = libraw::c_text(&info.cdesc).into_bytes();
    if colors == 3 || text.len() < 4 {
        return *b"RGBE";
    }
    [text[0], text[1], text[2], text[3]]
}

/// Which filter a three-colour LibRaw sensor has, from `filters` alone
/// (nothing decoded; the phase is not needed): what `probe` reports as
/// `raw_cfa`. `None` for any other sensor.
pub(crate) fn cfa_kind(
    info: &crate::libraw_sys::PixlRawInfo,
) -> Option<crate::raw::demosaic_model::RawCfa> {
    if info.colors != 3 {
        return None;
    }
    let (tw, th) = match info.filters {
        9 => (6, 6),
        1000.. => (2, 8),
        _ => return None,
    };
    let mut tile = Vec::with_capacity(tw * th);
    for r in 0..th {
        for c in 0..tw {
            let colour = if info.filters == 9 {
                info.xtrans[r * 6 + c].clamp(0, 3) as u8
            } else {
                ((info.filters >> (((((r as u32) << 1) & 14) | (c as u32 & 1)) << 1)) & 3) as u8
            };
            tile.push(if colour == 3 { 1 } else { colour });
        }
    }
    let (tile, th) = minimal(tw, th, tile);
    Cfa::with_letters(tw, th, tile, *b"RGBE")
        .and_then(|cfa| cfa.layout())
        .map(crate::raw::demosaic_model::RawCfa::of)
}

/// The rows of a `tw × th` tile at their smallest period, and that period:
/// LibRaw's `filters` always describes 2 × 8, and a Bayer sensor repeats
/// every 2 × 2.
fn minimal(tw: usize, th: usize, tile: Vec<u8>) -> (Vec<u8>, usize) {
    for ph in (1..th).filter(|p| th.is_multiple_of(*p)) {
        if (0..th).all(|r| (0..tw).all(|c| tile[r * tw + c] == tile[(r % ph) * tw + c])) {
            return (tile[..ph * tw].to_vec(), ph);
        }
    }
    (tile, th)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

/// A camera format's matrix: LibRaw's table (Adobe's D65 matrices). All
/// zero means the table has no entry for this camera.
fn camera_matrix(info: &crate::libraw_sys::PixlRawInfo, colors: usize) -> Vec<CameraMatrix> {
    let rows: Vec<[f64; 3]> = info.cam_xyz[..colors.clamp(3, 4)]
        .iter()
        .map(|r| [f64::from(r[0]), f64::from(r[1]), f64::from(r[2])])
        .collect();
    if rows.iter().flatten().all(|v| *v == 0.0) || !rows.iter().flatten().all(|v| v.is_finite()) {
        return Vec::new();
    }
    vec![CameraMatrix {
        illuminant: Illuminant::D65,
        kelvin: 6500.0,
        xy: None,
        color_matrix: rows.clone(),
        xyz_to_camera: rows,
        calibration: None,
        forward: None,
        source: format!("LibRaw {LIBRAW_VERSION}'s table"),
    }]
}

/// A DNG's matrices, built as the DNG specification builds XYZ → camera:
/// `AnalogBalance × CameraCalibration × ColorMatrix`. CameraCalibration takes
/// part only when the file's CameraCalibrationSignature equals its
/// ProfileCalibrationSignature (both absent counts as equal, as the DNG SDK
/// compares them); AnalogBalance only when stated.
///
/// LibRaw does not mark these IFD0 tags in its `parsedfields`: a matrix is
/// present when its illuminant is set and it is not all zero, a calibration
/// when it is not all zero (LibRaw leaves an absent one zero), a balance
/// when every component is a positive number.
fn dng_matrices(
    info: &crate::libraw_sys::PixlRawInfo,
    colors: usize,
    file: &[u8],
) -> Vec<CameraMatrix> {
    let n = colors.clamp(3, 4);
    let calibrate = calibration_signatures_match(file);
    let balance: Option<Vec<f64>> = Some(
        info.dng_analogbalance[..n]
            .iter()
            .map(|&v| f64::from(v))
            .collect::<Vec<_>>(),
    )
    .filter(|b: &Vec<f64>| b.iter().all(|v| v.is_finite() && *v > 0.0));
    let mut out = Vec::new();
    for i in 0..2 {
        if info.dng_illuminant[i] == NO_ILLUMINANT {
            continue;
        }
        let Some(illuminant) = Illuminant::from_exif(info.dng_illuminant[i]) else {
            continue;
        };
        let Some(kelvin) = illuminant.kelvin() else {
            continue;
        };
        let mut m: Vec<[f64; 3]> = info.dng_colormatrix[i][..n]
            .iter()
            .map(|r| [f64::from(r[0]), f64::from(r[1]), f64::from(r[2])])
            .collect();
        if m.iter().flatten().all(|v| *v == 0.0) {
            continue;
        }
        let color_matrix = m.clone();
        if calibrate {
            let cc = &info.dng_calibration[i];
            let stated = (0..n).any(|r| (0..n).any(|c| cc[r][c] != 0.0));
            if stated {
                m = (0..n)
                    .map(|r| {
                        let mut row = [0.0; 3];
                        for (k, mk) in m.iter().enumerate() {
                            for (j, v) in row.iter_mut().enumerate() {
                                *v += f64::from(cc[r][k]) * mk[j];
                            }
                        }
                        row
                    })
                    .collect();
            }
        }
        if let Some(b) = &balance {
            for (row, ab) in m.iter_mut().zip(b) {
                for v in row.iter_mut() {
                    *v *= ab;
                }
            }
        }
        if m.iter().flatten().all(|v| v.is_finite()) {
            out.push(CameraMatrix {
                illuminant,
                kelvin,
                xy: None,
                xyz_to_camera: m,
                color_matrix,
                calibration: None,
                forward: None,
                source: format!("LibRaw {LIBRAW_VERSION}'s DNG reading"),
            });
        }
    }
    out.sort_by(|a, b| {
        a.kelvin
            .total_cmp(&b.kelvin)
            .then(a.illuminant.cmp(&b.illuminant))
    });
    out
}

/// Whether a DNG's CameraCalibrationSignature (50931) equals its
/// ProfileCalibrationSignature (50932), read from IFD0. Absent tags read as
/// empty strings, as the DNG SDK compares them.
fn calibration_signatures_match(file: &[u8]) -> bool {
    let Ok(exif) = crate::exif::read(file) else {
        return true;
    };
    let text = |tag: u16| {
        crate::exif::Exif::find(&exif.root, tag)
            .and_then(crate::exif::Field::text)
            .unwrap_or_default()
    };
    text(50931) == text(50932)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Item 47's rules on a made-up frame: margins odd, a four-colour
    /// Bayer array, a black pattern and per-colour linear maxima.
    #[test]
    fn libraws_levels_follow_item_47() {
        // SAFETY: PixlRawInfo is numbers and arrays of numbers; all zero is
        // a value of it.
        let mut info: crate::libraw_sys::PixlRawInfo = unsafe { std::mem::zeroed() };
        (info.top_margin, info.left_margin) = (1, 1);
        info.filters = 0xb4b4_b4b4;
        info.black = 100;
        info.cblack = [1, 2, 3, 4];
        info.maximum = 4000;
        info.linear_max = [3000, 0, 5000, 3500];
        let cfa = |n| Layout::Cfa(Cfa::new(n, n, vec![0; n * n]).unwrap());
        let levels = |info: &_, pattern: &[u32], n| libraw_levels(info, pattern, &cfa(n), "test");
        // The visible frame starts R G / G2 B (colours 0 1 / 3 2), so the
        // stored origin, one up and one left, is B G2 / G R.
        let (black, white) = levels(&info, &[], 2).unwrap();
        assert_eq!(black.values, [103.0, 104.0, 102.0, 101.0]);
        // B's linear_max is past the maximum and G's is not stated.
        assert_eq!(white.values, [4000.0, 3500.0, 4000.0, 3000.0]);
        // A DNG states its white: the maximum.
        info.dng_version = 1;
        assert_eq!(levels(&info, &[], 2).unwrap().1.values, [4000.0; 4]);

        // A 2 × 3 pattern from the active area's origin: the tile is 6 × 2,
        // and the stored origin is the pattern's (1, 2).
        (info.pattern_rows, info.pattern_cols) = (2, 3);
        let black = levels(&info, &[0, 10, 20, 30, 40, 50], 2).unwrap().0;
        assert_eq!((black.width, black.height), (6, 2));
        assert_eq!(black.values[0], 153.0);
        assert_eq!(black.values[7], 101.0);

        // X-Trans reads `xtrans` from the active area's origin too.
        (info.pattern_rows, info.pattern_cols) = (0, 0);
        info.filters = 9;
        (info.top_margin, info.left_margin) = (2, 3);
        info.xtrans[4 * 6 + 3] = 2;
        let black = levels(&info, &[], 6).unwrap().0;
        assert_eq!(&black.values[..2], [103.0, 101.0]);

        // A tile past 4096 entries (66 × 64) is refused.
        (info.pattern_rows, info.pattern_cols) = (64, 66);
        assert!(levels(&info, &vec![0; 64 * 66], 2).is_err());
    }

    #[test]
    fn libraws_flip_codes_name_the_exif_orientations() {
        // LibRaw's file writer: "12435867"[flip].
        let exif: Vec<u16> = (0..8).map(exif_orientation).collect();
        assert_eq!(exif, [1, 2, 4, 3, 5, 8, 6, 7]);
        assert_eq!(exif_orientation(-1), 1);
        assert_eq!(exif_orientation(9), 1);
    }

    #[test]
    fn a_bayer_tile_shrinks_to_its_period() {
        let tile: Vec<u8> = (0..8)
            .flat_map(|r| if r % 2 == 0 { [0, 1] } else { [1, 2] })
            .collect();
        assert_eq!(minimal(2, 8, tile), (vec![0, 1, 1, 2], 2));
        let odd: Vec<u8> = (0..8).flat_map(|r| [r as u8 % 3, 1]).collect();
        assert_eq!(minimal(2, 8, odd.clone()), (odd, 8));
    }

    #[test]
    fn illuminant_codes_keep_the_report_names() {
        assert_eq!(format!("{:?}", Illuminant::from_exif(21).unwrap()), "D65");
        assert_eq!(format!("{:?}", Illuminant::from_exif(17).unwrap()), "A");
        assert_eq!(Illuminant::from_exif(17).unwrap().kelvin(), Some(2850.0));
        assert_eq!(Illuminant::from_exif(0).unwrap().kelvin(), None);
        assert_eq!(Illuminant::from_exif(255), None);
    }
}
