//! A chart as a colour-filter-array DNG, for the engine's `RawMode::Scene`
//! to develop: every cell a flat square of one raw colour on an RGGB
//! mosaic, with the calibrations under test in DNG's own tags (DNG 1.7.1
//! chapter 6).
//!
//! The levels: black 4096 and white 65 535, so a raw value is stored as
//! `round(4096 + v · 61 439)`. The black leaves room below 0, which a
//! synthetic sensor whose sensitivities dip below zero (a cone-like one)
//! needs; `Scene` keeps negatives.
//!
//! Each cell is [`CELL`] photosites square, and the harness reads the
//! [`MEASURED`] × [`MEASURED`] pixels at its centre, which every demosaic's
//! reach leaves flat: PPG there gives the cell's colour back exactly.

use std::io::Cursor;

use tiff::encoder::{Rational, SRational, TiffEncoder};
use tiff::tags::Tag;

use crate::matrix::M3;

/// A cell's side, in photosites.
pub const CELL: usize = 16;
/// The side of the square read at a cell's centre.
pub const MEASURED: usize = 4;
/// The black level, in 16-bit codes.
pub const BLACK: u16 = 4096;
/// The white level.
pub const WHITE: u16 = 65535;

/// One calibration of the camera, as DNG states it. `light` is the EXIF
/// LightSource code of CalibrationIlluminant (17 A, 21 D65, 23 D50 …).
#[derive(Debug, Clone)]
pub struct Calibration {
    pub light: u16,
    /// ColorMatrix: XYZ → the camera's raw space.
    pub color_matrix: M3,
    /// ForwardMatrix: the white-balanced camera → XYZ D50.
    pub forward_matrix: Option<M3>,
}

/// The chart's layout: `columns` cells across.
pub fn columns(cells: usize) -> usize {
    (cells as f64).sqrt().ceil() as usize
}

/// The top-left pixel of cell `i`'s measured square, for a chart of
/// `cells` cells.
pub fn measured_at(i: usize, cells: usize) -> (usize, usize) {
    let n = columns(cells);
    let inset = (CELL - MEASURED) / 2;
    ((i % n) * CELL + inset, (i / n) * CELL + inset)
}

/// The chart's size in pixels (width, height).
pub fn size(cells: usize) -> (usize, usize) {
    let n = columns(cells);
    (n * CELL, cells.div_ceil(n) * CELL)
}

/// The raw value a reader gets back for `v`: its 16-bit code, less the
/// black, over the range.
pub fn stored_sample(v: f64) -> f64 {
    stored_sample_at(v, BLACK, WHITE)
}

/// [`stored_sample`] at the levels `black` and `white`.
pub fn stored_sample_at(v: f64, black: u16, white: u16) -> f64 {
    let range = f64::from(white - black);
    let code = (f64::from(black) + v * range)
        .round()
        .clamp(0.0, f64::from(white));
    (code - f64::from(black)) / range
}

/// The camera a chart states it is from, and the levels its samples are
/// stored at: the chart PIXL's camera database can find (by the DNG's own
/// Make and Model), with a real camera's black and white.
#[derive(Debug, Clone)]
pub struct ChartCamera {
    pub make: String,
    pub model: String,
    pub unique_model: String,
    pub black: u16,
    pub white: u16,
}

impl ChartCamera {
    /// The harness's own chart: no camera, black [`BLACK`], white [`WHITE`].
    pub fn harness() -> ChartCamera {
        ChartCamera {
            make: "PIXL".into(),
            model: "colorfit chart".into(),
            unique_model: "PIXL colorfit chart".into(),
            black: BLACK,
            white: WHITE,
        }
    }
}

/// A matrix entry or neutral as the DNG states it: to 10⁻⁶.
pub fn stored_rational(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

/// A rational with a denominator of 10⁶ (DNG's matrices are SRATIONALs).
fn srational(v: f64) -> SRational {
    let n = (v * 1e6).round();
    assert!(
        n.abs() < i32::MAX as f64,
        "{v} does not fit an SRATIONAL / 10⁶"
    );
    SRational {
        n: n as i32,
        d: 1_000_000,
    }
}

fn matrix_tag(m: &M3) -> Vec<SRational> {
    m.iter().flatten().map(|&v| srational(v)).collect()
}

/// The chart as a DNG: cell `i` holds raw colour `raw[i]` (fractions of
/// the range), the rest of the frame black; `neutral` is AsShotNeutral;
/// `calibrations` are ColorMatrix 1–3 (DNG 1.6's third where there are
/// three) with their illuminants and, where stated, ForwardMatrix 1–3.
pub fn chart(raw: &[[f64; 3]], neutral: [f64; 3], calibrations: &[Calibration]) -> Vec<u8> {
    chart_of(&ChartCamera::harness(), raw, neutral, calibrations)
}

/// [`chart`], stating `camera`'s Make, Model and UniqueCameraModel and
/// storing the samples at its levels, clipped at its white.
pub fn chart_of(
    camera: &ChartCamera,
    raw: &[[f64; 3]],
    neutral: [f64; 3],
    calibrations: &[Calibration],
) -> Vec<u8> {
    assert!((1..=3).contains(&calibrations.len()));
    assert!(camera.black < camera.white);
    let (black, white) = (camera.black, camera.white);
    let cells = raw.len();
    let (width, height) = size(cells);
    let n = columns(cells);
    let range = f64::from(white - black);
    let mut mosaic = vec![black; width * height];
    for (i, v) in raw.iter().enumerate() {
        let (x0, y0) = ((i % n) * CELL, (i / n) * CELL);
        for y in y0..y0 + CELL {
            for x in x0..x0 + CELL {
                // RGGB from the frame's (0, 0); cells are an even size.
                let c = [[0, 1], [1, 2]][y % 2][x % 2];
                let code = f64::from(black) + stored_sample_at(v[c], black, white) * range;
                mosaic[y * width + x] = code.round() as u16;
            }
        }
    }

    let mut out = Cursor::new(Vec::new());
    let mut tiff = TiffEncoder::new(&mut out).expect("a TIFF in memory");
    let mut dir = tiff.image_directory().expect("a directory");
    let offset = dir.write_data(mosaic.as_slice()).expect("the mosaic") as u32;
    let tag = Tag::from_u16_exhaustive;
    let put = |t: Tag, result: tiff::TiffResult<()>| {
        result.unwrap_or_else(|e| panic!("tag {t:?}: {e}"));
    };
    put(
        Tag::NewSubfileType,
        dir.write_tag(Tag::NewSubfileType, 0u32),
    );
    put(
        Tag::ImageWidth,
        dir.write_tag(Tag::ImageWidth, width as u32),
    );
    put(
        Tag::ImageLength,
        dir.write_tag(Tag::ImageLength, height as u32),
    );
    put(Tag::BitsPerSample, dir.write_tag(Tag::BitsPerSample, 16u16));
    put(Tag::Compression, dir.write_tag(Tag::Compression, 1u16));
    put(
        Tag::PhotometricInterpretation,
        dir.write_tag(Tag::PhotometricInterpretation, 32803u16),
    );
    put(Tag::Make, dir.write_tag(Tag::Make, camera.make.as_str()));
    put(Tag::Model, dir.write_tag(Tag::Model, camera.model.as_str()));
    put(Tag::StripOffsets, dir.write_tag(Tag::StripOffsets, offset));
    put(
        Tag::SamplesPerPixel,
        dir.write_tag(Tag::SamplesPerPixel, 1u16),
    );
    put(
        Tag::RowsPerStrip,
        dir.write_tag(Tag::RowsPerStrip, height as u32),
    );
    put(
        Tag::StripByteCounts,
        dir.write_tag(Tag::StripByteCounts, (mosaic.len() * 2) as u32),
    );
    put(
        Tag::PlanarConfiguration,
        dir.write_tag(Tag::PlanarConfiguration, 1u16),
    );
    let t = |code: u16, result: tiff::TiffResult<()>| {
        result.unwrap_or_else(|e| panic!("tag {code}: {e}"));
    };
    t(33421, dir.write_tag(tag(33421), &[2u16, 2][..])); // CFARepeatPatternDim
    t(33422, dir.write_tag(tag(33422), &[0u8, 1, 1, 2][..])); // CFAPattern
    let version: &[u8] = if calibrations.len() == 3 {
        &[1, 6, 0, 0]
    } else {
        &[1, 4, 0, 0]
    };
    t(50706, dir.write_tag(tag(50706), version)); // DNGVersion
    t(50707, dir.write_tag(tag(50707), &[1u8, 1, 0, 0][..])); // DNGBackwardVersion
    t(
        50708,
        dir.write_tag(tag(50708), camera.unique_model.as_str()),
    ); // UniqueCameraModel
    t(50710, dir.write_tag(tag(50710), &[0u8, 1, 2][..])); // CFAPlaneColor
    t(50711, dir.write_tag(tag(50711), 1u16)); // CFALayout
    t(50713, dir.write_tag(tag(50713), &[1u16, 1][..])); // BlackLevelRepeatDim
    t(50714, dir.write_tag(tag(50714), black)); // BlackLevel
    t(50717, dir.write_tag(tag(50717), white)); // WhiteLevel
    const COLOR_MATRIX: [u16; 3] = [50721, 50722, 52531];
    const ILLUMINANT: [u16; 3] = [50778, 50779, 52529];
    const FORWARD_MATRIX: [u16; 3] = [50964, 50965, 52532];
    for (k, c) in calibrations.iter().enumerate() {
        let cm = matrix_tag(&c.color_matrix);
        t(
            COLOR_MATRIX[k],
            dir.write_tag(tag(COLOR_MATRIX[k]), cm.as_slice()),
        );
        t(ILLUMINANT[k], dir.write_tag(tag(ILLUMINANT[k]), c.light));
        if let Some(fm) = &c.forward_matrix {
            let fm = matrix_tag(fm);
            t(
                FORWARD_MATRIX[k],
                dir.write_tag(tag(FORWARD_MATRIX[k]), fm.as_slice()),
            );
        }
    }
    let neutral: Vec<Rational> = neutral
        .iter()
        .map(|&v| Rational {
            n: (v * 1e6).round() as u32,
            d: 1_000_000,
        })
        .collect();
    t(50728, dir.write_tag(tag(50728), neutral.as_slice())); // AsShotNeutral
    dir.finish().expect("the directory");
    out.into_inner()
}
