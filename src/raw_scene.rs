//! [`RawMode::Scene`]: PIXL's own RAW develop, in scene-linear light.
//!
//! The decoder (LibRaw, through [`crate::raw::sensor::Sensor`]) reads the
//! file: the integer mosaic, its black and white levels, its colour filter
//! array and active area, the camera's matrices. Every step after that is
//! PIXL's, in the order `RawMode::Scene` states: scaling
//! per photosite position (negatives kept), white balance on the mosaic, the
//! highlight step, the demosaic (`crate::demosaic`: PPG for Bayer,
//! Markesteijn for X-Trans), the crop, camera → the working space (linear
//! PixlRGB) through the interpolated matrix, noise reduction. Nothing is clamped: `1.0` is sensor
//! clip of the white balance's weakest channel, and a value above it or
//! below 0 is a highlight or a colour a grade can still use.
//!
//! [`RawMode::Scene`]: crate::request::RawMode::Scene

use std::sync::atomic::{AtomicU64, Ordering};

use crate::cancel::Cancel;
use crate::color::grade::Denoise;
use crate::color::grade_run::{temperature_tint, white_xyz};
use crate::color::hdr::{self, Mat3};
use crate::color::pixlrgb;
use crate::error::PixlError;
use crate::framing::Orientation;
use crate::image::Image;
use crate::metadata::Meta;
use crate::par;
use crate::raw::bands;
use crate::raw::profile::{self, Profile};
use crate::raw::sensor::{Area, CameraMatrix, Layout, Levels, SampleData, Samples, Sensor};
use crate::request::{
    CameraColour, Depth, DngCrop, Highlights, InputFormat, RawDenoiseReport, RawMatrixWeight,
    RawReport, RawResolution, RawWhiteBalance,
};

const RAW: InputFormat = InputFormat::Raw;

/// A three-colour matrix the camera carries, as a 3 × 3: XYZ → camera.
#[derive(Debug, Clone)]
pub(crate) struct Matrix3 {
    pub source: CameraMatrix,
    pub kelvin: f64,
    pub xyz_to_camera: Mat3,
}

/// The camera's usable three-colour matrices: three rows, a light source
/// with a temperature, not singular. Already sorted by the sensor
/// (temperature, then light-source code).
pub(crate) fn camera_matrices(matrices: &[CameraMatrix]) -> Vec<Matrix3> {
    matrices
        .iter()
        .filter(|m| m.xyz_to_camera.len() == 3)
        .filter_map(|m| {
            let r = &m.xyz_to_camera;
            let xyz_to_camera = [r[0], r[1], r[2]];
            invertible(&xyz_to_camera).then(|| Matrix3 {
                source: m.clone(),
                kelvin: m.kelvin,
                xyz_to_camera,
            })
        })
        .collect()
}

pub(crate) fn invertible(m: &Mat3) -> bool {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let scale = m.iter().flatten().fold(0f64, |a, v| a.max(v.abs()));
    det.is_finite() && det.abs() > 1e-9 * scale.powi(3)
}

/// The matrices that take part at `kelvin`, with their weights, the DNG
/// specification's interpolation: the two neighbouring matrices (by
/// temperature) whose temperatures bracket `kelvin`, weighted linearly in
/// inverse temperature, and all on the nearer one outside the camera's
/// range. With two matrices that is the coolest and the warmest; with DNG
/// 1.6's three, the pair either side of the middle one that holds `kelvin`.
/// One matrix, or a pair at one temperature, weight the first 1.
pub(crate) fn weights(matrices: &[Matrix3], kelvin: f64) -> Vec<(usize, f64)> {
    let temps: Vec<f64> = matrices.iter().map(|m| m.kelvin).collect();
    weights_of(&temps, kelvin)
}

/// [`weights`] on the calibrations' temperatures alone (sorted, at least
/// one): what a DCP's tables are weighted with (E21).
pub(crate) fn weights_of(temps: &[f64], kelvin: f64) -> Vec<(usize, f64)> {
    let last = temps.len() - 1;
    let lo = (0..last)
        .find(|&i| kelvin <= temps[i + 1])
        .unwrap_or(last.saturating_sub(1));
    let hi = (lo + 1).min(last);
    let (t1, t2) = (temps[lo], temps[hi]);
    if lo == hi || t1 >= t2 {
        return vec![(lo, 1.0)];
    }
    let g = if kelvin <= t1 {
        1.0
    } else if kelvin >= t2 {
        0.0
    } else {
        (1.0 / kelvin - 1.0 / t2) / (1.0 / t1 - 1.0 / t2)
    };
    vec![(lo, g), (hi, 1.0 - g)]
}

pub(crate) fn interpolated(matrices: &[Matrix3], kelvin: f64) -> Mat3 {
    let mut m = [[0.0; 3]; 3];
    for (i, w) in weights(matrices, kelvin) {
        for (row, src) in m.iter_mut().zip(matrices[i].xyz_to_camera.iter()) {
            for (v, s) in row.iter_mut().zip(src.iter()) {
                *v += w * s;
            }
        }
    }
    m
}

pub(crate) fn apply3(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(crate) fn xy_of(xyz: [f64; 3]) -> Option<[f64; 2]> {
    let s = xyz[0] + xyz[1] + xyz[2];
    (s.is_finite() && s > 0.0).then(|| [xyz[0] / s, xyz[1] / s])
}

/// A chromaticity's temperature, for weighting the matrices: the
/// `WhiteBalance` op's own inverse where it can name the white, else
/// McCamy's cubic (a white that far off the locus weights the matrices all
/// the same, at one end or the other).
pub(crate) fn kelvin_of(xy: [f64; 2]) -> f64 {
    if let Some((t, _)) = temperature_tint(xy) {
        return t;
    }
    let n = (xy[0] - 0.3320) / (0.1858 - xy[1]);
    let t = 449.0 * n.powi(3) + 3525.0 * n.powi(2) + 6823.3 * n + 5520.33;
    // At McCamy's epicentre (y = 0.1858) n is ±∞ and the cubic −∞ + ∞, or
    // 0/0 at its very point: the end the cubic heads for (Pass 98).
    if t.is_nan() {
        return if n > 0.0 { 50000.0 } else { 1000.0 };
    }
    t.clamp(1000.0, 50000.0)
}

/// The white a camera neutral names, found the DNG SDK's way: the matrix
/// depends on the white's temperature and the white on the matrix, so start
/// at the warmest matrix's temperature and iterate — at most 30 times, until
/// the temperature moves less than 0.01 K.
pub(crate) fn white_of_neutral(matrices: &[Matrix3], neutral: [f64; 3]) -> Option<([f64; 2], f64)> {
    let mut kelvin = matrices[matrices.len() - 1].kelvin;
    let mut xy = None;
    for _ in 0..30 {
        let camera_to_xyz = hdr::invert(&interpolated(matrices, kelvin));
        let w = xy_of(apply3(&camera_to_xyz, neutral))?;
        let next = kelvin_of(w);
        xy = Some(w);
        let settled = (next - kelvin).abs() < 0.01;
        kelvin = next;
        if settled {
            break;
        }
    }
    xy.map(|xy| (xy, kelvin))
}

/// The camera's as-shot white, as CIE xy and the temperature the matrices
/// are weighted at — what `probe` reports and what `RawWhiteBalance::AsShot`
/// develops with. `None` when the camera recorded no multipliers, is not a
/// three-colour camera, or carries no usable three-colour matrix.
pub(crate) fn as_shot(
    matrices: &[CameraMatrix],
    neutral: Option<&[f64]>,
) -> Option<([f64; 2], f64)> {
    let neutral = three(neutral?)?;
    let matrices = camera_matrices(matrices);
    if matrices.is_empty() {
        return None;
    }
    white_of_neutral(&matrices, neutral)
}

/// A three-colour neutral; `None` for any other count or a value that is not
/// a positive number.
fn three(neutral: &[f64]) -> Option<[f64; 3]> {
    match neutral {
        [r, g, b] if [r, g, b].iter().all(|v| v.is_finite() && **v > 0.0) => Some([*r, *g, *b]),
        _ => None,
    }
}

/// The report's line per calibration that took part at `kelvin`.
pub(crate) fn matrix_weights(matrices: &[Matrix3], kelvin: f64) -> Vec<RawMatrixWeight> {
    weights(matrices, kelvin)
        .into_iter()
        .map(|(i, weight)| RawMatrixWeight {
            illuminant: format!("{:?}", matrices[i].source.illuminant),
            temperature_kelvin: matrices[i].kelvin as f32,
            weight: weight as f32,
            source: matrices[i].source.source.clone(),
        })
        .collect()
}

/// Camera RGB (white-balanced) → linear RGB in the primaries `rgb_to_xyz`
/// states (the working space's, for a develop): each row of `xyz_to_camera ·
/// RGB→XYZ` normalised to sum to 1, so the space's white (D65) is the
/// camera's (1, 1, 1), and that inverted. Exposed for the test
/// that holds it to rawler's own sRGB calibration.
pub(crate) fn camera_to_rgb(xyz_to_camera: &Mat3, rgb_to_xyz: &Mat3) -> Mat3 {
    let mut rgb_to_camera = hdr::mul(xyz_to_camera, rgb_to_xyz);
    for row in rgb_to_camera.iter_mut() {
        let sum: f64 = row.iter().sum();
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
    hdr::invert(&rgb_to_camera)
}

/// What a render reads of a developed frame (E66): asked with the upright
/// frame's width and height once they are known, it answers the rectangle
/// of that frame the render reads, or `None` for all of it.
pub(crate) type CutFor<'a> = &'a dyn Fn((u32, u32)) -> Option<crate::color::mask::MaskBounds>;

/// What a `RawMode::Scene` develop does, as the request states it.
pub(crate) struct SceneSteps<'m> {
    pub white_balance: RawWhiteBalance,
    pub highlights: Highlights,
    pub crop: DngCrop,
    pub denoise: Option<Denoise>,
    pub resolution: RawResolution,
    pub mosaic_denoise: Option<&'m crate::raw::mosaic_denoise::MosaicDenoise>,
    pub demosaic: &'m crate::raw::demosaic_model::SceneDemosaic,
    /// A region's question ([`CutFor`]), or `None` for the whole frame.
    pub cut: Option<CutFor<'m>>,
}

/// A scene develop decided, before any sample moves: the steps' plan, the
/// colour, and the report with nothing counted yet. The CPU ([`develop`])
/// and the GPU (`crate::gpu::raw`) run the same one.
pub(crate) struct SceneDevelop<'p, 's> {
    pub plan: bands::Plan<'p, 's>,
    /// The filter array seen from the area's corner.
    pub cfa: crate::demosaic::Cfa,
    pub highlights: Highlights,
    /// The learned demosaic, when one is asked.
    pub learned: Option<&'p crate::raw::demosaic_model::DemosaicModel>,
    /// White-balanced camera RGB → linear PixlRGB.
    pub to_working: [[f32; 3]; 3],
    /// A DCP's tables, run straight after the matrix.
    pub tables: Option<crate::raw::look::ProfileTables>,
    pub report: RawReport,
}

impl SceneDevelop<'_, '_> {
    /// The camera's planes as the frame is made from them: `to_working` is
    /// camera → the frame's own primaries (linear PixlRGB), and nothing after
    /// it clips, so the lens stage's move back into the camera's planes is
    /// exact. A DCP's tables are not a matrix: after them the frame has no
    /// camera planes to go back to.
    pub(crate) fn camera_planes(&self) -> Option<crate::metadata::CameraPlanes> {
        self.tables
            .is_none()
            .then_some(crate::metadata::CameraPlanes {
                to_frame: self.to_working,
                clipped_pixels: None,
            })
    }

    /// The centre, in stored photosites, of the kept pixel in column 0 and
    /// row 0, and the photosites from one pixel to the next.
    pub(crate) fn centres(&self) -> ((usize, usize), usize) {
        let (area, keep) = (self.plan.area, self.plan.keep);
        match self.plan.rebuild {
            bands::Rebuild::Cells { grid } => {
                let (cx0, cy0, _, _) = grid.cells(area);
                (
                    (
                        grid.ox + (cx0 + keep.x) * grid.k,
                        grid.oy + (cy0 + keep.y) * grid.k,
                    ),
                    grid.k,
                )
            }
            bands::Rebuild::Demosaic { .. }
            | bands::Rebuild::Bilinear { .. }
            | bands::Rebuild::AsIs => ((area.x + keep.x, area.y + keep.y), 1),
        }
    }
}

/// Decide `steps` on `sensor` in `colour`: every refusal a scene develop has
/// before it reads a sample.
pub(crate) fn decide<'p, 's>(
    sensor: &'p Sensor<'s>,
    steps: &SceneSteps<'p>,
    colour: &CameraColour,
) -> Result<SceneDevelop<'p, 's>, PixlError> {
    let SceneSteps {
        white_balance,
        highlights,
        crop,
        resolution,
        demosaic,
        denoise: _,
        mosaic_denoise: _,
        cut: _,
    } = *steps;
    let learned = match demosaic {
        crate::raw::demosaic_model::SceneDemosaic::Model(dm) => Some(dm),
        crate::raw::demosaic_model::SceneDemosaic::Classic
        | crate::raw::demosaic_model::SceneDemosaic::Ahd => None,
    };
    let ahd = matches!(demosaic, crate::raw::demosaic_model::SceneDemosaic::Ahd);
    let cfa = match &sensor.layout {
        Layout::Cfa(cfa) if cfa.colour_count() == 3 => cfa.clone(),
        Layout::Cfa(cfa) => {
            return Err(PixlError::unsupported(
                "raw scene develop",
                format!(
                    "the `{}` colour filter array is not red/green/blue (a four-colour sensor) — use RawMode::Develop",
                    cfa.name()
                ),
            ));
        }
        Layout::Linear { .. } => {
            return Err(PixlError::unsupported(
                "raw scene develop",
                "this is a linear (already demosaiced) frame, which RawMode::Scene does not read yet — use RawMode::Develop",
            ));
        }
        Layout::Mono => {
            return Err(PixlError::unsupported(
                "raw scene develop",
                "this sensor's data is not a colour filter array (a monochrome sensor) — use RawMode::Develop",
            ));
        }
    };
    let profile = Profile::of(sensor, colour)?;
    let matrices = camera_matrices(&profile.matrices);
    if matrices.is_empty() {
        return Err(PixlError::invalid(
            "raw",
            "the camera carries no usable three-colour matrix, so its colours cannot be placed in the working space — use RawMode::Develop, or state one with CameraColour::Stated",
        ));
    }

    // ── the white, the matrix, the multipliers ──────────────────────────────
    let (white_xy, kelvin, neutral) = match white_balance {
        RawWhiteBalance::AsShot => {
            let neutral = sensor.as_shot_neutral.as_deref().and_then(three).ok_or_else(|| {
                PixlError::invalid(
                    "raw.white_balance",
                    "the camera recorded no white balance in this file — state one with RawWhiteBalance::Stated",
                )
            })?;
            let (xy, kelvin) = white_of_neutral(&matrices, neutral).ok_or_else(|| {
                PixlError::decode(
                    RAW,
                    "the camera's white balance names no white through its matrix",
                )
            })?;
            (xy, kelvin, neutral)
        }
        RawWhiteBalance::Stated {
            temperature_kelvin,
            tint,
        } => {
            let xyz = white_xyz(temperature_kelvin as f64, tint as f64);
            let xy = xy_of(xyz).unwrap_or([0.3127, 0.3290]);
            let kelvin = temperature_kelvin as f64;
            let neutral = apply3(&interpolated(&matrices, kelvin), xyz);
            if !neutral.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(PixlError::invalid(
                    "raw.white_balance",
                    format!(
                        "the camera's matrix gives {temperature_kelvin} K / {tint} a response that is not positive in every channel — this camera cannot balance for that white"
                    ),
                ));
            }
            (xy, kelvin, neutral)
        }
    };
    let gains = [1.0 / neutral[0], 1.0 / neutral[1], 1.0 / neutral[2]];
    let smallest = gains.iter().cloned().fold(f64::INFINITY, f64::min);
    let multipliers = [
        (gains[0] / smallest) as f32,
        (gains[1] / smallest) as f32,
        (gains[2] / smallest) as f32,
    ];
    // The neutral's ratio can overflow `f32` though each value is a number
    // (Pass 98): an infinite multiplier makes black photosites NaN.
    if !multipliers.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(PixlError::invalid(
            "raw.white_balance",
            format!(
                "the white balance makes multipliers {multipliers:?}, which are not usable — state another white"
            ),
        ));
    }
    let working_to_xyz = pixlrgb::rgb_to_xyz();
    let (to_working, colour_path) = profile::to_rgb(
        &matrices,
        profile.analog_balance,
        kelvin,
        neutral,
        &working_to_xyz,
    );
    if !to_working.iter().flatten().all(|v| v.is_finite()) {
        return Err(PixlError::decode(
            RAW,
            "the camera's colour matrix cannot be inverted at this white",
        ));
    }

    // A DCP's tables (E21), weighted at this white; run per pixel straight
    // after the matrix.
    let tables = match colour {
        CameraColour::Dcp(d) => profile::dcp_tables(d, kelvin),
        _ => None,
    };

    // ── what is read, how, and what is kept ─────────────────────────────────
    let camera_to_xyz = hdr::mul(&working_to_xyz, &to_working);
    const D65: [f64; 3] = [0.95047, 1.0, 1.08883];
    // AHD's CIELAB divides by the white itself, as R2's reference does.
    let ahd_lab = crate::demosaic::ahd::LabFrom {
        m: camera_to_xyz.map(|row| row.map(|v| v as f32)),
        white: D65.map(|v| v as f32),
    };
    let camera_to_xyz: [[f32; 3]; 3] =
        std::array::from_fn(|i| camera_to_xyz[i].map(|v| (v / D65[i]) as f32));
    let (area, keep, rebuild, demosaic_name) = match resolution {
        RawResolution::Full => {
            let (area, keep) = areas(sensor, crop);
            let shifted = cfa.shifted(area.x, area.y);
            let layout = shifted.layout().ok_or_else(|| {
                PixlError::unsupported(
                    "raw scene develop",
                    format!(
                        "no demosaic for this sensor's `{}` colour filter array — PIXL demosaics Bayer and X-Trans; use RawMode::Develop, RawMode::EmbeddedPreview or RawResolution::Cell",
                        shifted.name()
                    ),
                )
            })?;
            let keep = keep.unwrap_or(Area { x: 0, y: 0, ..area });
            if ahd && layout != crate::demosaic::Layout::Bayer {
                return Err(PixlError::invalid(
                    "raw.demosaic",
                    format!(
                        "AHD is written for a Bayer filter, and this sensor's is {layout:?} (`{}`) — use SceneDemosaic::Classic (Markesteijn) or a model for it (probe's `raw_cfa`)",
                        shifted.name()
                    ),
                ));
            }
            let bayer = if ahd {
                crate::demosaic::Bayer::Ahd(ahd_lab)
            } else {
                crate::demosaic::Bayer::Ppg
            };
            let classic = match layout {
                crate::demosaic::Layout::Bayer if ahd => format!(
                    "AHD with Hirakawa & Parks's median, Bayer {}",
                    shifted.name()
                ),
                crate::demosaic::Layout::Bayer => format!("PPG, Bayer {}", shifted.name()),
                crate::demosaic::Layout::XTrans => "Markesteijn one-pass, X-Trans".to_string(),
            };
            let name = match learned {
                Some(dm) => {
                    let file = crate::raw::demosaic_model::RawCfa::of(layout);
                    if dm.cfa != file {
                        return Err(PixlError::invalid(
                            "raw.demosaic.cfa",
                            format!(
                                "the model is made for {:?}, and this sensor's filter is {file:?} (`{}`) — state the model for {file:?} (probe's `raw_cfa`)",
                                dm.cfa,
                                shifted.name()
                            ),
                        ));
                    }
                    format!(
                        "{}, {} (the classic {classic} past 4× white)",
                        dm.model.name(),
                        match layout {
                            crate::demosaic::Layout::Bayer => format!("Bayer {}", shifted.name()),
                            crate::demosaic::Layout::XTrans => "X-Trans".to_string(),
                        }
                    )
                }
                None => classic,
            };
            (
                area,
                keep,
                bands::Rebuild::Demosaic {
                    to_xyz: camera_to_xyz,
                    bayer,
                },
                name,
            )
        }
        RawResolution::Cell | RawResolution::Binned { .. } => {
            if learned.is_some() || ahd {
                return Err(PixlError::invalid(
                    "raw.demosaic",
                    format!(
                        "{} makes one pixel per photosite, and {resolution:?} makes none — use RawResolution::Full, or SceneDemosaic::Classic",
                        if ahd { "AHD" } else { "a learned demosaic" }
                    ),
                ));
            }
            let cell = bands::cell_grid(sensor).ok_or_else(|| {
                PixlError::unsupported(
                    "raw scene develop",
                    format!(
                        "the `{}` colour filter array has no square cell holding every colour",
                        cfa.name()
                    ),
                )
            })?;
            // A block of whole cells on the cell's grid (Pass 106); at the
            // cell's side it is the cell, and so are its bytes and its line.
            let grid = cell.blocks(resolution)?;
            let (area, keep) = cell_areas(sensor, crop, grid)?;
            let at = cfa.shifted(grid.ox, grid.oy);
            let pattern = match at.layout() {
                Some(crate::demosaic::Layout::Bayer) => format!("Bayer {}", at.name()),
                Some(crate::demosaic::Layout::XTrans) => "X-Trans".to_string(),
                None => format!("`{}`", at.name()),
            };
            (
                area,
                keep,
                bands::Rebuild::Cells { grid },
                if grid.k == cell.k {
                    format!("cell means {k} × {k}, {pattern}", k = grid.k)
                } else {
                    format!(
                        "block means {k} × {k} ({m} × {m} cells of {c} × {c}), {pattern}",
                        k = grid.k,
                        m = grid.k / cell.k,
                        c = cell.k
                    )
                },
            )
        }
    };
    check_levels(sensor)?;
    let plan = bands::Plan {
        mosaic: None,
        sensor,
        area,
        keep,
        scaling: true,
        multipliers: Some(multipliers.to_vec()),
        step: match highlights {
            Highlights::Clip => bands::MosaicStep::Count { clamp: true },
            Highlights::Unclipped | Highlights::Blend | Highlights::Diffused => {
                bands::MosaicStep::Count { clamp: false }
            }
            Highlights::InpaintOpposed => bands::MosaicStep::Opposed,
        },
        rebuild,
    };
    let (white_temperature_kelvin, white_tint) = match temperature_tint(white_xy) {
        Some((t, tint)) => (Some(t as f32), Some(tint as f32)),
        None => (None, None),
    };
    let report = RawReport {
        white_x: white_xy[0] as f32,
        white_y: white_xy[1] as f32,
        white_temperature_kelvin,
        white_tint,
        interpolated_at_kelvin: kelvin as f32,
        colour_path,
        matrices: matrix_weights(&matrices, kelvin),
        multipliers: multipliers.to_vec(),
        camera_to_working: to_working.iter().flatten().map(|&v| v as f32).collect(),
        demosaic: demosaic_name,
        highlights,
        clipped_photosites: 0,
        highlight_changes: 0,
        defective_photosites: 0,
        denoise: None,
        mosaic_denoise: None,
        demosaic_model: None,
        decoder: sensor.decoder.clone(),
        profile_tables: tables.as_ref().map(|(_, line)| line.clone()),
    };
    Ok(SceneDevelop {
        cfa: cfa.shifted(area.x, area.y),
        plan,
        highlights,
        learned,
        to_working: to_working.map(|row| row.map(|v| v as f32)),
        tables: tables.map(|(t, _)| t),
        report,
    })
}

/// Develop `sensor` (as decoded, unscaled) into the working space, linear
/// PixlRGB, turned by `orientation`: the frame (`Depth::F32`, described by
/// PIXL's linear PixlRGB profile) and what was done.
pub(crate) fn develop(
    sensor: &Sensor<'_>,
    steps: SceneSteps<'_>,
    colour: &CameraColour,
    orientation: Orientation,
    threads: usize,
    cancel: Cancel,
    sessions: crate::ai::session::Sessions<'_>,
) -> Result<(Image, RawReport), PixlError> {
    let scene = decide(sensor, &steps, colour)?;
    let SceneSteps {
        denoise,
        mosaic_denoise,
        cut,
        ..
    } = steps;
    let (highlights, learned) = (scene.highlights, scene.learned);
    let (area, keep) = (scene.plan.area, scene.plan.keep);

    // ── a region (E66): the model only under what the render reads ──────────
    // With a learned demosaic and nothing after it that measures the frame
    // (the wavelet denoise does), a render that reads part of the frame has
    // the model run only the windows under that part, on the whole area's
    // grid: every pixel there is the whole develop's, to the bit, and the
    // rest of the frame is left 0. Kept rows and columns, of `keep`.
    let cut = match (cut, learned, denoise.is_none()) {
        (Some(cut_for), Some(_), true) => {
            let (w, h) = (keep.width as u32, keep.height as u32);
            let upright = if orientation.swaps_axes() {
                (h, w)
            } else {
                (w, h)
            };
            cut_for(upright)
                .and_then(|r| orientation.rect_before(r, (w, h)))
                .map(|r| Area {
                    x: r.x as usize,
                    y: r.y as usize,
                    width: r.width as usize,
                    height: r.height as usize,
                })
        }
        _ => None,
    };

    // ── the mosaic denoiser, on the whole area read, before the bands ───────
    let mut denoised: Option<Vec<f32>> = None;
    let mosaic_report = match mosaic_denoise {
        Some(md) => {
            let mut mosaic = scale(sensor, area, true, threads);
            let report = crate::raw::mosaic_denoise::run(
                md,
                &mut mosaic,
                area.width,
                area.height,
                &scene.cfa,
                sensor.noise_profile.as_deref(),
                sessions,
                cancel,
            )?;
            denoised = Some(mosaic);
            Some(report)
        }
        None => None,
    };
    cancel.check("decode")?;
    let plan = bands::Plan {
        mosaic: denoised.as_deref(),
        multipliers: scene.plan.multipliers.clone(),
        ..scene.plan
    };

    // ── Diffused's first pass: the whole area's blocks, before the bands ────
    let diffused = match highlights {
        Highlights::Diffused => bands::diffused(&plan, threads, cancel)?,
        _ => None,
    };
    cancel.check("decode")?;
    // A pixel's centre in stored photosites, from its kept column and row.
    let ((x0, y0), pitch) = scene.centres();
    let centre = |col: usize, row: usize| -> (f32, f32) {
        let half = pitch as f32 / 2.0;
        (
            (x0 + col * pitch) as f32 + half,
            (y0 + row * pitch) as f32 + half,
        )
    };

    // ── band by band: the mosaic, the pixels, camera → the working space ────
    let (width, height) = (keep.width, keep.height);
    let mut out = bands::Oriented::new(width, height, 12, orientation);
    let m = scene.to_working;
    let changes_after = AtomicU64::new(0);
    let placing = out.placing();
    // Each band's camera RGB, finished on the band's threads: the clip after
    // the demosaic, then camera → the working space, placed upright.
    let finish = |y: usize, rows: usize, px: &[f32], threads: usize| -> Result<(), PixlError> {
        let mut bytes = vec![0u8; px.len() * 4];
        let counted = par::map_runs(&mut bytes, 12, threads, |first, run| {
            let mut n = 0u64;
            for (i, b) in run.as_chunks_mut::<12>().0.iter_mut().enumerate() {
                let p = &px[(first + i) * 3..(first + i) * 3 + 3];
                let mut c = [p[0], p[1], p[2]];
                // What the demosaic may have pushed back over clip.
                match highlights {
                    Highlights::Clip => {
                        for v in c.iter_mut() {
                            if *v > 1.0 {
                                *v = 1.0;
                                n += 1;
                            }
                        }
                    }
                    Highlights::Blend => n += u64::from(blend_pixel(&mut c)),
                    Highlights::Diffused => {
                        if let Some(field) = &diffused {
                            let at = first + i;
                            let (x, yy) = centre(at % width, y + at / width);
                            let (w, r) = field.at(x, yy);
                            n += u64::from(diffused_pixel(&mut c, w, r));
                        }
                    }
                    Highlights::Unclipped | Highlights::InpaintOpposed => {}
                }
                let rgb = [
                    m[0][0] * c[0] + m[0][1] * c[1] + m[0][2] * c[2],
                    m[1][0] * c[0] + m[1][1] * c[1] + m[1][2] * c[2],
                    m[2][0] * c[0] + m[2][1] * c[1] + m[2][2] * c[2],
                ];
                let rgb = match &scene.tables {
                    Some(t) => t.apply(rgb),
                    None => rgb,
                };
                for (k, v) in rgb.iter().enumerate() {
                    b[4 * k..4 * k + 4].copy_from_slice(&v.to_ne_bytes());
                }
            }
            n
        });
        changes_after.fetch_add(counted.into_iter().sum(), Ordering::Relaxed);
        placing.place(y, rows, &bytes, threads);
        Ok(())
    };
    let (counts, model_report) = match learned {
        None => (bands::run(&plan, threads, cancel, &finish)?, None),
        Some(dm) => {
            let (counts, report) = learned_demosaic(
                dm,
                &plan,
                &scene.cfa,
                cut,
                threads,
                cancel,
                sessions,
                &mut |y, rows, px| finish(y, rows, px, threads),
            )?;
            (counts, Some(report))
        }
    };
    cancel.check("decode")?;
    drop(placing);
    let (ow, oh) = out.size();

    // ── noise reduction, variance-stabilised ────────────────────────────────
    // The wavelet denoiser measures one noise level for the whole plane, and
    // a sensor's shot noise grows with the square root of the signal: in
    // linear light the level it measures (on the darkest flat tiles) is a
    // fraction of a bright sky's. The square root makes that noise one level
    // everywhere — Anscombe's idea, without its constants — so the plane is
    // taken to `sign(v)·√|v|`, denoised, and squared back. It runs on the
    // frame as it stands upright, band by band.
    let denoise_report = denoise
        .map(|d| {
            let mut frame = StabilisedRows {
                data: &mut out.data,
                row: ow * 3,
            };
            let outcome = crate::color::denoise::apply_rows(
                &mut frame,
                3,
                ow,
                oh,
                &d,
                pixlrgb::luma(),
                threads,
                cancel,
                "decode",
            )?;
            Ok::<_, PixlError>(RawDenoiseReport {
                levels: outcome.levels as u32,
                reach_px: crate::color::denoise::reach_px(outcome.levels) as u32,
                luminance: outcome.luma,
                chroma: outcome.chroma.map(Vec::from).unwrap_or_default(),
            })
        })
        .transpose()?;
    cancel.check("decode")?;

    let camera_planes = scene.camera_planes();
    let report = RawReport {
        clipped_photosites: counts.at_clip,
        highlight_changes: counts.changed + changes_after.into_inner(),
        defective_photosites: counts.repaired,
        denoise: denoise_report,
        mosaic_denoise: mosaic_report,
        demosaic_model: model_report,
        ..scene.report
    };
    let img = Image {
        width: ow as u32,
        height: oh as u32,
        channels: 3,
        depth: Depth::F32,
        data: out.data,
        // Linear PixlRGB, stated by PIXL's own profile (no CICP code names
        // it), which the colour engine recognises and enters unchanged; the
        // values above 1.0 are highlights.
        meta: Meta {
            icc: Some(crate::color::cms::pixlrgb_icc(true)?),
            camera_planes,
            ..Meta::default()
        },
    };
    Ok((img, report))
}

/// A path's file name, for a report.
/// The learned demosaic ([`crate::raw::demosaic_model`]) in place of
/// `plan`'s classic one, each band's camera RGB handed to `finish` as
/// [`bands::run_in_order`] hands it. A first pass of the band steps over the area
/// (`Rebuild::AsIs`, the same arithmetic) finds `k` (the largest sample,
/// held to `1..=4`; under `MosaicEncoding::Curve` there is none, and the cap
/// is the curve's peak), keeps one bit a photosite (above the cap or not)
/// and counts the samples clamped; the model's answer is then made band by
/// band as rows are asked for, each band running the band steps again for
/// the rows its windows read (item 55: a partial `keep` is the whole
/// frame's arithmetic, the opposed inpaint's sums included); past the cap,
/// the classic develop runs too and its pixels stand near the samples
/// above 4. With `cut` (kept rows and columns, of `plan.keep`), only those
/// rows are handed to `finish`, their pixels outside its columns 0, and the
/// model runs only the windows under it (E66). Returns what the mosaic
/// step counted.
#[expect(clippy::too_many_arguments)]
pub(crate) fn learned_demosaic(
    dm: &crate::raw::demosaic_model::DemosaicModel,
    plan: &bands::Plan<'_, '_>,
    cfa: &crate::demosaic::Cfa,
    cut: Option<Area>,
    threads: usize,
    cancel: Cancel,
    sessions: crate::ai::session::Sessions<'_>,
    finish: &mut bands::EmitInOrder<'_>,
) -> Result<
    (
        bands::Counts,
        crate::raw::demosaic_model::DemosaicModelReport,
    ),
    PixlError,
> {
    use crate::raw::demosaic_model::{
        AboveCap, DemosaicModelReport, DemosaicNoise, Learned, MosaicEncoding, NoiseMap, PastCap,
        SCALE_CAP, reach,
    };
    let (w, h) = (plan.area.width, plan.area.height);
    let whole = Area {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };
    let steps = bands::Plan {
        sensor: plan.sensor,
        area: plan.area,
        keep: whole,
        scaling: plan.scaling,
        multipliers: plan.multipliers.clone(),
        step: plan.step,
        rebuild: bands::Rebuild::AsIs,
        mosaic: plan.mosaic,
    };
    // The noise the model is told (Pass 138), before anything runs: stated,
    // the file's, or read from the whole area's scaled mosaic (the denoised
    // one when a mosaic denoiser ran), band by band.
    let noise = match dm.noise {
        DemosaicNoise::None => None,
        DemosaicNoise::Map { noise } => Some(NoiseMap::resolve(
            noise,
            plan.sensor.noise_profile.as_deref(),
            cfa,
            plan.multipliers.as_deref().unwrap_or(&[1.0, 1.0, 1.0]),
            (w, h),
            &mut |y, n| {
                cancel.check("decode")?;
                Ok(steps.scaled_rows(y, n, threads))
            },
            "raw.demosaic.noise",
        )?),
    };
    let (noise_from, noise_planes) = noise.as_ref().map_or((None, Vec::new()), |n| {
        (Some(n.from.clone()), n.planes.clone())
    });
    let cap = PastCap::of(dm.encoding);
    let curved = matches!(dm.encoding, MosaicEncoding::Curve { .. });
    let mut above_cap = AboveCap::new(w, h, cap);
    let (mut negative, mut above, mut largest) = (0u64, 0u64, 0f32);
    #[cfg(test)]
    let mut whole = Vec::with_capacity(w * h);
    // The learned develop's progress is the model's windows alone
    // (`plan_rows` below): this first pass, and the band runs around the
    // model, count nothing.
    let counts = bands::run_in_order(&steps, threads, cancel.quiet(), &mut |y, rows, px| {
        for k in 0..rows {
            above_cap.mark_row(y + k, &px[k * w..(k + 1) * w]);
        }
        // A curve keeps a negative (it is odd about zero); demosaicnet's
        // encoding clamps it.
        if !curved {
            negative += px.iter().filter(|&&v| v < 0.0).count() as u64;
        }
        above += px.iter().filter(|&&v| cap.past(v)).count() as u64;
        largest = px.iter().fold(largest, |m, &v| m.max(v));
        #[cfg(test)]
        whole.extend_from_slice(px);
        Ok(())
    })?;
    cancel.check("decode")?;
    let r = reach(dm.cfa);
    // Scale-to-fit: one `k` for the area, held to `1..=4`; past it, the
    // samples above 4 are clamped and their neighbours are the classic
    // develop's. A curve states its own peak and measures nothing.
    let scale = if curved {
        1.0
    } else {
        largest.clamp(1.0, SCALE_CAP)
    };
    let input_clamped = negative + above;
    let above_scale_cap_pixels = above_cap.classic_count(r);
    #[cfg(test)]
    crate::raw::demosaic_model::test_record_whole_count(
        crate::raw::demosaic_model::whole_area_count(&whole, w, h, r, cap),
    );
    #[cfg(test)]
    drop(whole);
    // Rows `y..y + n` of the area's mosaic after the band steps: the same
    // plan, kept to those rows.
    let mosaic = Box::new(move |y: usize, n: usize| -> Result<Vec<f32>, PixlError> {
        let part = bands::Plan {
            sensor: steps.sensor,
            area: steps.area,
            keep: Area {
                x: 0,
                y,
                width: w,
                height: n,
            },
            scaling: steps.scaling,
            multipliers: steps.multipliers.clone(),
            step: steps.step,
            rebuild: bands::Rebuild::AsIs,
            mosaic: steps.mosaic,
        };
        let mut rows = Vec::with_capacity(w * n);
        // Inside a band of the model's, which counts its windows: these
        // bands count nothing of their own.
        bands::run_in_order(&part, threads, cancel.quiet(), &mut |_, _, px| {
            rows.extend_from_slice(px);
            Ok(())
        })?;
        Ok(rows)
    });
    let mut learned = Learned::open(
        dm,
        mosaic,
        w,
        h,
        cfa,
        scale,
        noise,
        "raw.demosaic",
        sessions,
        cancel,
    )?;
    let keep = plan.keep;
    let frame_tiles = learned.whole_passes(keep.y..keep.y + keep.height);
    // The kept rows made, of `keep`: all of them, or the cut's.
    let made = match cut {
        Some(c) => {
            learned.cut(
                keep.x + c.x..keep.x + c.x + c.width,
                keep.y + c.y..keep.y + c.y + c.height,
            );
            c.y..c.y + c.height
        }
        None => 0..keep.height,
    };
    // The model's windows for every row made, one total on the token.
    learned.plan_rows(keep.y + made.start..keep.y + made.end, cancel);
    // The area's columns the answer holds, as kept columns.
    let cols = learned.cols();
    let (from, to) = (
        cols.start.max(keep.x) - keep.x,
        cols.end.min(keep.x + keep.width).max(keep.x) - keep.x,
    );
    let to = to.max(from);
    // Kept rows `y..y + rows`: the model's answer, and the classic pixels
    // near the samples above the cap when `classic` holds them.
    let mut band = |y: usize, rows: usize, classic: Option<&[f32]>| -> Result<(), PixlError> {
        let mut px = vec![0f32; rows * keep.width * 3];
        for k in 0..rows {
            let ay = keep.y + y + k;
            let row = learned.row(ay, cancel)?;
            let at = k * keep.width * 3;
            let skip = (keep.x + from - cols.start) * 3;
            px[at + from * 3..at + to * 3].copy_from_slice(&row[skip..skip + (to - from) * 3]);
            if let Some(c) = classic {
                let rule = above_cap.classic_row(r, ay);
                for x in 0..keep.width {
                    if rule[keep.x + x] {
                        px[at + x * 3..at + x * 3 + 3]
                            .copy_from_slice(&c[at + x * 3..at + x * 3 + 3]);
                    }
                }
            }
        }
        finish(y, rows, &px)
    };
    if above_scale_cap_pixels > 0 {
        // The classic develop of the rows made: the same plan, kept to
        // them (item 55).
        let kept = bands::Plan {
            sensor: plan.sensor,
            area: plan.area,
            keep: Area {
                y: keep.y + made.start,
                height: made.len(),
                ..keep
            },
            scaling: plan.scaling,
            multipliers: plan.multipliers.clone(),
            step: plan.step,
            rebuild: plan.rebuild,
            mosaic: plan.mosaic,
        };
        // Inside the model's bands, which count the steps: quiet.
        bands::run_in_order(&kept, threads, cancel.quiet(), &mut |y, rows, px| {
            band(made.start + y, rows, Some(px))
        })?;
    } else {
        let mut y = made.start;
        while y < made.end {
            cancel.check("decode")?;
            let rows = 256.min(made.end - y);
            band(y, rows, None)?;
            y += rows;
        }
    }
    Ok((
        counts,
        DemosaicModelReport {
            model: learned.loaded.ran.clone(),
            tiles: learned.tiles,
            frame_tiles,
            input_clamped,
            input_scale: scale,
            above_scale_cap_pixels,
            noise_from,
            noise_planes,
            model_load_ms: learned.loaded.load_ms,
            session_wait_ms: learned.loaded.wait_ms,
            model_ms: learned.model_ms,
        },
    ))
}

/// The frame's `f32` samples as the denoiser reads them: through
/// `sign(v)·√|v|` on the way in, squared back (`v·|v|`) on the way out.
struct StabilisedRows<'a> {
    data: &'a mut [u8],
    /// Samples per row.
    row: usize,
}

impl crate::color::denoise::Rows for StabilisedRows<'_> {
    fn read(&self, y0: usize, rows: usize, out: &mut [f32]) {
        let bytes = &self.data[y0 * self.row * 4..(y0 + rows) * self.row * 4];
        for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            let v = f32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
            *o = v.signum() * v.abs().sqrt();
        }
    }
    fn write(&mut self, y0: usize, rows: usize, data: &[f32]) {
        let bytes = &mut self.data[y0 * self.row * 4..(y0 + rows) * self.row * 4];
        for (b, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(data) {
            b.copy_from_slice(&(v * v.abs()).to_ne_bytes());
        }
    }
}

/// [`areas`] in cells of `grid`: the area read (the active area, or the
/// whole stored image for `DngCrop::None`), and the cells kept relative to
/// the first cell wholly inside it — all of them, or with `DngCrop::Best`
/// those wholly inside the default crop. A frame that keeps none is refused.
pub(crate) fn cell_areas(
    sensor: &Sensor<'_>,
    crop: DngCrop,
    grid: bands::CellGrid,
) -> Result<(Area, Area), PixlError> {
    cell_areas_in(
        (sensor.width, sensor.height),
        sensor.active,
        sensor.crop,
        crop,
        grid,
    )
}

/// [`cell_areas`] of a stored image `size`, its active area and default
/// crop.
pub(crate) fn cell_areas_in(
    size: (usize, usize),
    active: Area,
    default_crop: Option<Area>,
    crop: DngCrop,
    grid: bands::CellGrid,
) -> Result<(Area, Area), PixlError> {
    let (area, _) = areas_in(size, active, default_crop, crop);
    let (cx0, cy0, cw, chh) = grid.cells(area);
    let all = Area {
        x: 0,
        y: 0,
        width: cw,
        height: chh,
    };
    let keep = match (crop, default_crop) {
        (DngCrop::Best, Some(c)) if c.inside(area) => {
            let (kx0, ky0, kw, kh) = grid.cells(c);
            Area {
                x: kx0 - cx0,
                y: ky0 - cy0,
                width: kw,
                height: kh,
            }
        }
        _ => all,
    };
    if keep.width == 0 || keep.height == 0 {
        return Err(PixlError::invalid(
            "raw.resolution",
            format!(
                "the frame holds no whole {k} × {k} cell or block — use a smaller block, or RawResolution::Full",
                k = grid.k
            ),
        ));
    }
    Ok((area, keep))
}

/// What is demosaiced (`DngCrop::None`: the whole sensor; otherwise the
/// active area) and the crop kept from it afterwards (`Best`: the file's
/// default crop, relative to the demosaiced area; `None` when it is the
/// whole of it).
pub(crate) fn areas(sensor: &Sensor<'_>, crop: DngCrop) -> (Area, Option<Area>) {
    areas_in(
        (sensor.width, sensor.height),
        sensor.active,
        sensor.crop,
        crop,
    )
}

/// [`areas`] of a stored image `size`, its active area and default crop.
pub(crate) fn areas_in(
    (width, height): (usize, usize),
    active: Area,
    default_crop: Option<Area>,
    crop: DngCrop,
) -> (Area, Option<Area>) {
    let full = Area {
        x: 0,
        y: 0,
        width,
        height,
    };
    let area = match crop {
        DngCrop::None => full,
        DngCrop::ActiveArea | DngCrop::Best => active,
    };
    let keep = match (crop, default_crop) {
        (DngCrop::Best, Some(c)) if c.inside(area) => {
            let kept = Area {
                x: c.x - area.x,
                y: c.y - area.y,
                ..c
            };
            (kept.width != area.width || kept.height != area.height).then_some(kept)
        }
        _ => None,
    };
    (area, keep)
}

/// `area` of the samples, every channel, as `f32`. With `scaling`, black
/// is subtracted and the result divided by white minus black, per photosite
/// position and sample: `(v − black) / (white − black)`, nothing clipped — a
/// photosite below the black level stays negative, as sensor noise around
/// black is, and one above white stays above 1. Without it, `v / 65535`: the
/// sensor's own codes (a floating-point frame's values as they are).
///
/// The levels repeat over their own tiles from the stored image's first
/// photosite ([`crate::raw::sensor::Levels`]). rawler's `apply_scaling`,
/// which this replaced in Pass 5, sent every value below black to 0 and read
/// the levels as a 2 × 2.
pub(crate) fn scale(sensor: &Sensor<'_>, area: Area, scaling: bool, threads: usize) -> Vec<f32> {
    let channels = sensor.channels();
    let unit = sensor.unscaled();
    let mut out = vec![0f32; area.width * area.height * channels];
    let row_len = area.width * channels;
    // [`Levels::at`] taken apart, so that a row is walked beside slices: the
    // tile's part, a row of `row_len` for each of the tile's rows, and the
    // columns' part. A delta the file does not state is −0.0, which adds to
    // nothing bit for bit.
    let columns = area.x..area.x + area.width;
    let apart = |l: &Levels| {
        let tile: Vec<f32> = (0..l.height.min(area.height).max(1))
            .flat_map(|k| {
                let row = (area.y + k) % l.height;
                columns.clone().flat_map(move |col| {
                    let at = (row * l.width + col % l.width) * l.samples;
                    (0..channels).map(move |s| l.values[at + s])
                })
            })
            .collect();
        let across: Vec<f32> = columns
            .clone()
            .flat_map(|col| {
                let delta = l
                    .cols
                    .as_ref()
                    .map_or(-0.0, |c| c.get(col).copied().unwrap_or(0.0));
                std::iter::repeat_n(delta, channels)
            })
            .collect();
        (tile, across)
    };
    let levels = scaling.then(|| (apart(&sensor.black), apart(&sensor.white)));
    // Row `j` of the area under `l`: its tile row and its row's delta.
    let of_row = |l: &Levels, j: usize| {
        let down = l
            .rows
            .as_ref()
            .map_or(-0.0, |r| r.get(area.y + j).copied().unwrap_or(0.0));
        (j % l.height * row_len, down)
    };
    par::for_each_run_min(
        &mut out,
        row_len,
        par::min_rows(area.width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (j, line) in rows.chunks_exact_mut(row_len).enumerate() {
                let j = first + j;
                let Samples {
                    data,
                    per_pixel,
                    stride,
                } = &sensor.samples;
                let start = (area.y + j) * stride + area.x * per_pixel;
                match data {
                    SampleData::U16(d) => {
                        read_row(line, &d[start..], *per_pixel, channels, f32::from)
                    }
                    SampleData::F32(d) => read_row(line, &d[start..], *per_pixel, channels, |v| v),
                }
                let Some(((black, black_across), (white, white_across))) = &levels else {
                    for v in line.iter_mut() {
                        *v /= unit;
                    }
                    continue;
                };
                let (b0, b_down) = of_row(&sensor.black, j);
                let (w0, w_down) = of_row(&sensor.white, j);
                let black = black[b0..][..row_len].iter().zip(black_across);
                let white = white[w0..][..row_len].iter().zip(white_across);
                for ((v, (&bt, &bc)), (&wt, &wc)) in line.iter_mut().zip(black).zip(white) {
                    let b = bt + b_down + bc;
                    let w = wt + w_down + wc;
                    *v = (*v - b) / (w - b);
                }
            }
        },
    );
    out
}

/// A row of the samples as `f32`: `channels` of every `per_pixel` of `from`.
fn read_row<T: Copy>(
    out: &mut [f32],
    from: &[T],
    per_pixel: usize,
    channels: usize,
    to: impl Fn(T) -> f32,
) {
    if per_pixel == channels {
        for (o, &v) in out.iter_mut().zip(from) {
            *o = to(v);
        }
    } else {
        for (px, photosite) in out.chunks_exact_mut(channels).zip(from.chunks(per_pixel)) {
            for (o, &v) in px.iter_mut().zip(photosite) {
                *o = to(v);
            }
        }
    }
}

/// Refuse levels a scale cannot divide by: white must stand above black
/// at every position the scale actually computes (Pass 98: the deltas were
/// not looked at, so a DOUBLE delta near f32's limit made `w − b` 0 and a
/// sample infinite).
///
/// The positions are the real ones, through [`Levels::at`] — not a
/// worst-case pairing of black's largest delta with white's smallest,
/// which never co-occur: where both levels carry the same deltas (every
/// DNG reader path clones one pair into both), the deltas cancel in every
/// subtraction the scale makes, and a spread wider than the range still
/// divides everywhere (the reader already refused a range past the
/// largest black). When the delta vectors differ, every (row, column)
/// they name is checked as the scale would compute it.
pub(crate) fn check_levels(sensor: &Sensor<'_>) -> Result<(), PixlError> {
    let (b, w) = (&sensor.black, &sensor.white);
    let shared = b.rows == w.rows && b.cols == w.cols;
    let span = |len: usize, tile: usize| if shared { tile } else { len.max(tile) };
    let rows = span(
        b.rows
            .as_ref()
            .map_or(0, Vec::len)
            .max(w.rows.as_ref().map_or(0, Vec::len)),
        b.height.max(w.height),
    );
    let cols = span(
        b.cols
            .as_ref()
            .map_or(0, Vec::len)
            .max(w.cols.as_ref().map_or(0, Vec::len)),
        b.width.max(w.width),
    );
    for row in 0..rows {
        for col in 0..cols {
            for s in 0..sensor.channels() {
                let (black, white) = (b.at(row, col, s), w.at(row, col, s));
                if !(white - black > 0.0 && black.is_finite() && white.is_finite()) {
                    return Err(PixlError::decode(
                        RAW,
                        format!("the white level {white} is not above the black level {black}"),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// dcraw's `blend_highlights` on one white-balanced camera pixel with clip at
/// 1.0; `true` when the pixel had a channel above clip and was blended.
///
/// Both the pixel and its copy clipped at 1.0 go into `L = r + g + b`,
/// `C₁ = √3 (r − g)`, `C₂ = 2b − r − g`; the pixel keeps its own `L` and
/// takes the clipped copy's chroma magnitude, and comes back through the
/// inverse (divided by 3, as dcraw's is).
fn blend_pixel(px: &mut [f32]) -> bool {
    if !px.iter().any(|&v| v > 1.0) {
        return false;
    }
    const S3: f32 = 1.732_050_8;
    let lab = |c: [f32; 3]| {
        [
            c[0] + c[1] + c[2],
            S3 * c[0] - S3 * c[1],
            -c[0] - c[1] + 2.0 * c[2],
        ]
    };
    let cam = [px[0], px[1], px[2]];
    let clipped = cam.map(|v| v.min(1.0));
    let mut l0 = lab(cam);
    let l1 = lab(clipped);
    let s0 = l0[1] * l0[1] + l0[2] * l0[2];
    let s1 = l1[1] * l1[1] + l1[2] * l1[2];
    if s0 > 0.0 {
        let ratio = (s1 / s0).sqrt();
        l0[1] *= ratio;
        l0[2] *= ratio;
    }
    const H: f32 = 0.866_025_4;
    px[0] = (l0[0] + H * l0[1] - 0.5 * l0[2]) / 3.0;
    px[1] = (l0[0] - H * l0[1] - 0.5 * l0[2]) / 3.0;
    px[2] = (l0[0] + l0[2]) / 3.0;
    true
}

/// `Highlights::Diffused`'s floor on a channel's weight in the estimate of
/// the pixel's white-balanced sum, so the estimate exists where every
/// channel is clipped.
const DIFFUSED_FLOOR: f32 = 1e-3;

/// `Highlights::Diffused` at one white-balanced camera pixel, with `w` the
/// clip weights and `r` the chromaticity at its centre
/// ([`bands::Diffused::at`]); `true` when it moved a channel. Continuous and
/// monotone in every channel of `px`, never lowers one, and leaves `px` as it
/// is where every weight is 0.
fn diffused_pixel(px: &mut [f32; 3], w: [f32; 3], r: [f32; 3]) -> bool {
    if w.iter().all(|&v| v == 0.0) {
        return false;
    }
    let a = w.map(|v| 1.0 - v + DIFFUSED_FLOOR);
    let num = a[0] * px[0] + a[1] * px[1] + a[2] * px[2];
    let den = a[0] * r[0] + a[1] * r[1] + a[2] * r[2];
    let mut sum = if den > 0.0 { num / den } else { 0.0 };
    for c in 0..3 {
        if r[c] > 0.0 {
            sum = sum.max(w[c] * px[c] / r[c]);
        }
    }
    let mut moved = false;
    for c in 0..3 {
        // `(1 − w)·p + w·max(p, S·r)`, written so no rounding can take a
        // channel below `p`.
        let v = px[c] + w[c] * (sum * r[c] - px[c]).max(0.0);
        moved |= v != px[c];
        px[c] = v;
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::raw::sensor::Illuminant;

    /// A 32 × 128 frame holds no whole 64 × 64 block: refused, not an empty
    /// picture.
    #[test]
    fn a_frame_with_no_whole_block_is_refused() {
        let active = Area {
            x: 0,
            y: 0,
            width: 32,
            height: 128,
        };
        let grid = |k| bands::CellGrid { k, ox: 0, oy: 0 };
        let at = |k| cell_areas_in((32, 128), active, None, DngCrop::None, grid(k));
        assert!(matches!(
            at(64),
            Err(PixlError::InvalidRequest { field, .. }) if field == "raw.resolution"
        ));
        let (_, keep) = at(32).unwrap();
        assert_eq!((keep.width, keep.height), (1, 4));
    }

    #[test]
    fn shared_level_deltas_cancel_and_differing_ones_are_checked_where_they_apply() {
        fn sensor(black: Levels, white: Levels) -> Sensor<'static> {
            Sensor {
                width: 4,
                height: 4,
                samples: Samples {
                    data: SampleData::F32(Vec::new()),
                    per_pixel: 1,
                    stride: 4,
                },
                layout: Layout::Mono,
                active: Area {
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 4,
                },
                crop: None,
                black,
                white,
                matrices: Vec::new(),
                analog_balance: None,
                as_shot_neutral: None,
                noise_profile: None,
                decoder: "test".into(),
                camera: None,
            }
        }
        let level = |value: f32, rows: Option<Vec<f32>>| Levels {
            rows,
            ..Levels::tile(1, 1, 1, vec![value])
        };
        // The DNG shape: one delta pair cloned into both levels, spread
        // wider than the white-black range. The deltas cancel in every
        // subtraction, so the range (40000) divides everywhere — the old
        // worst-case pairing (black's +30000 with white's -30000) refused
        // a file whose every actual denominator is 40000.
        let deltas = || Some(vec![30_000.0, -30_000.0]);
        assert!(check_levels(&sensor(level(0.0, deltas()), level(40_000.0, deltas()),)).is_ok());
        // Differing deltas that still divide at every real position.
        assert!(
            check_levels(&sensor(
                level(0.0, Some(vec![10_000.0])),
                level(40_000.0, Some(vec![-10_000.0])),
            ))
            .is_ok()
        );
        // Differing deltas that do not: row 0 divides by a negative.
        assert!(
            check_levels(&sensor(
                level(0.0, Some(vec![50_000.0])),
                level(40_000.0, Some(vec![0.0])),
            ))
            .is_err()
        );
        // No deltas, white below black in the tile.
        assert!(check_levels(&sensor(level(100.0, None), level(50.0, None))).is_err());
    }

    #[test]
    fn a_scale_by_rows_is_the_levels_asked_at_every_photosite() {
        let (width, height) = (31usize, 23usize);
        let levels = |tw: usize, th: usize, base: f32, rows, cols| Levels {
            rows,
            cols,
            ..Levels::tile(
                tw,
                th,
                2,
                (0..tw * th * 2).map(|i| base + i as f32).collect(),
            )
        };
        // Deltas shorter than the frame, and none.
        let deltas = |n: usize| Some((0..n).map(|i| i as f32 * 0.25 - 1.0).collect::<Vec<_>>());
        for (per_pixel, channels) in [(1, 1), (2, 2), (3, 2)] {
            let stride = width * per_pixel + 5;
            let data = (0..stride * height).map(|i| (i * 37 % 4096) as u16);
            let sensor = Sensor {
                width,
                height,
                samples: Samples {
                    data: SampleData::U16(data.collect::<Vec<_>>().into()),
                    per_pixel,
                    stride,
                },
                layout: Layout::Linear { channels },
                active: Area {
                    x: 0,
                    y: 0,
                    width,
                    height,
                },
                crop: None,
                black: levels(2, 3, 10.0, deltas(19), None),
                white: levels(3, 2, 4000.0, None, deltas(27)),
                matrices: Vec::new(),
                analog_balance: None,
                as_shot_neutral: None,
                noise_profile: None,
                decoder: "test".into(),
                camera: None,
            };
            // A taller area than the tiles, and a lower one.
            for (rows, scaling) in [(height - 3, true), (1, true), (height - 3, false)] {
                let area = Area {
                    x: 3,
                    y: 2,
                    width: width - 4,
                    height: rows,
                };
                let mut plain = Vec::new();
                for row in area.y..area.y + area.height {
                    for col in area.x..area.x + area.width {
                        for s in 0..channels {
                            let v = sensor.sample(row, col, s);
                            plain.push(if scaling {
                                let b = sensor.black.at(row, col, s);
                                (v - b) / (sensor.white.at(row, col, s) - b)
                            } else {
                                v / 65535.0
                            });
                        }
                    }
                }
                let out = scale(&sensor, area, scaling, 4);
                assert_eq!(
                    out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{per_pixel} {channels} {rows} {scaling}"
                );
            }
        }
    }

    #[test]
    fn diffused_is_continuous_monotone_and_never_lowers_a_channel() {
        let fields = [
            ([1.0, 0.0, 0.0], [0.7, 0.15, 0.15]),
            ([0.6, 0.3, 0.0], [0.5, 0.3, 0.2]),
            ([1.0, 1.0, 1.0], [1.0 / 3.0; 3]),
            ([0.2, 0.9, 0.5], [0.2, 0.5, 0.3]),
        ];
        let step = 1e-4f32;
        for (w, r) in fields {
            for base in [[1.9f32, 0.3, 0.3], [0.9, 0.95, 0.4], [2.0, 1.0, 1.5]] {
                for k in 0..3 {
                    let mut last: Option<[f32; 3]> = None;
                    for i in 0..4000 {
                        let mut p = base;
                        p[k] = base[k] - 0.2 + i as f32 * step;
                        let before = p;
                        diffused_pixel(&mut p, w, r);
                        for c in 0..3 {
                            assert!(p[c] >= before[c], "lowered {c}: {before:?} → {p:?}");
                        }
                        if let Some(q) = last {
                            for c in 0..3 {
                                // Monotone up to f32's rounding: where `w` is
                                // near 1 the channel is `S·r` reached through
                                // `p`, which jitters by an ulp as `p` steps.
                                assert!(
                                    p[c] >= q[c] - 1e-6 * q[c].abs().max(1.0),
                                    "not monotone in {k} at {before:?}: {} after {}",
                                    p[c],
                                    q[c]
                                );
                                assert!(
                                    p[c] - q[c] <= 20.0 * step,
                                    "a step of {} for {step} in {k} at {before:?}",
                                    p[c] - q[c]
                                );
                            }
                        }
                        last = Some(p);
                    }
                }
            }
        }
    }

    #[test]
    fn diffused_leaves_a_pixel_with_no_clip_nearby_exactly() {
        let mut p = [0.7f32, -0.01, 3.0];
        assert!(!diffused_pixel(&mut p, [0.0; 3], [0.2, 0.3, 0.5]));
        assert_eq!(p.map(f32::to_bits), [0.7f32, -0.01, 3.0].map(f32::to_bits));
    }

    #[test]
    fn diffused_rebuilds_a_clipped_channel_from_the_others_and_whites_an_all_clipped_one() {
        // Red clipped at 2.0 under a red colour (0.8, 0.1, 0.1): green and
        // blue (0.5 each) say the sum is 5, so red is 4; they are kept.
        let mut p = [2.0f32, 0.5, 0.5];
        diffused_pixel(&mut p, [1.0, 0.0, 0.0], [0.8, 0.1, 0.1]);
        assert!((p[0] - 4.0).abs() < 0.02, "red {}", p[0]);
        assert_eq!([p[1], p[2]], [0.5, 0.5]);
        // Everything clipped, with no colour known: neutral at the brightest.
        let mut p = [2.0f32, 1.0, 1.5];
        diffused_pixel(&mut p, [1.0; 3], [1.0 / 3.0; 3]);
        assert!(p.iter().all(|&v| (v - 2.0).abs() < 1e-5), "{p:?}");
    }

    fn matrix(i: Illuminant, kelvin: f64, m: Mat3) -> Matrix3 {
        Matrix3 {
            source: CameraMatrix {
                illuminant: i,
                kelvin,
                xy: None,
                xyz_to_camera: m.to_vec(),
                color_matrix: m.to_vec(),
                calibration: None,
                forward: None,
                source: String::new(),
            },
            kelvin,
            xyz_to_camera: m,
        }
    }

    const I3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn two_matrices_are_weighted_in_inverse_temperature() {
        let ms = [
            matrix(Illuminant::A, 2850.0, I3),
            matrix(Illuminant::D65, 6500.0, I3),
        ];
        assert_eq!(weights(&ms, 2000.0), vec![(0, 1.0), (1, 0.0)]);
        assert_eq!(weights(&ms, 9000.0), vec![(0, 0.0), (1, 1.0)]);
        let w = weights(&ms, 4000.0);
        let g = (1.0 / 4000.0 - 1.0 / 6500.0) / (1.0 / 2850.0 - 1.0 / 6500.0);
        assert!((w[0].1 - g).abs() < 1e-12 && (w[1].1 - (1.0 - g)).abs() < 1e-12);
        assert_eq!(weights(&ms[1..], 4000.0), vec![(0, 1.0)]);
    }

    /// With the D65 matrix alone and sRGB primaries, the calibration is
    /// rawler's own (`map_3ch_to_rgb`: the pseudo-inverse of the row-
    /// normalised `xyz2cam · sRGB→XYZ`), to single precision. rawler 0.7.2's
    /// answer for this matrix and its `SRGB_TO_XYZ_D65` were recorded in
    /// Pass 6b, before rawler left the dependency tree.
    #[test]
    fn with_one_matrix_and_srgb_primaries_the_calibration_is_rawlers() {
        // A camera's XYZ → camera matrix at D65; any invertible one will do.
        let m: [f32; 9] = [
            0.6446, -0.0366, -0.0864, -0.4436, 1.2204, 0.2513, -0.0952, 0.2496, 0.6348,
        ];
        const SRGB_TO_XYZ_D65: [[f32; 3]; 3] = [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.072175],
            [0.0193339, 0.119192, 0.9503041],
        ];
        let rawler: [[f32; 3]; 3] = [
            [2.0484068, -1.2716155, 0.22320879],
            [-0.22163147, 1.7769463, -0.55531484],
            [-0.00770995, -0.59257895, 1.6002891],
        ];
        let xyz2cam = [
            [m[0] as f64, m[1] as f64, m[2] as f64],
            [m[3] as f64, m[4] as f64, m[5] as f64],
            [m[6] as f64, m[7] as f64, m[8] as f64],
        ];
        // The construction, with rawler's own sRGB → XYZ constants: the same
        // matrix to single precision.
        let mine = camera_to_rgb(&xyz2cam, &SRGB_TO_XYZ_D65.map(|r| r.map(|v| v as f64)));
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (mine[i][j] - rawler[i][j] as f64).abs() < 1e-5,
                    "[{i}][{j}]: {} vs {}",
                    mine[i][j],
                    rawler[i][j]
                );
            }
        }
        // With PIXL's primaries (D65 at 0.3127/0.3290, where rawler's
        // constants use 0.31271/0.32902) it is the same within 1e-3.
        let pixl = camera_to_rgb(
            &xyz2cam,
            &hdr::rgb_to_xyz(hdr::primaries_of_code(1).unwrap()),
        );
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (pixl[i][j] - mine[i][j]).abs() < 1e-3,
                    "[{i}][{j}]: {} vs {}",
                    pixl[i][j],
                    mine[i][j]
                );
            }
        }
        // And a white-balanced neutral is white.
        let white = apply3(&pixl, [1.0, 1.0, 1.0]);
        assert!(white.iter().all(|v| (v - 1.0).abs() < 1e-12), "{white:?}");
    }

    #[test]
    fn blending_keeps_luminance_and_takes_the_clipped_chroma() {
        // Green clipped hard, red and blue not: magenta unclipped.
        let mut px = [1.8f32, 1.0, 1.6];
        assert!(blend_pixel(&mut px));
        let sum = px.iter().sum::<f32>();
        assert!((sum - 4.4).abs() < 1e-5, "luminance kept: {px:?}");
        // The clipped copy (1, 1, 1) has no chroma: the result is neutral.
        assert!(
            (px[0] - px[1]).abs() < 1e-5 && (px[1] - px[2]).abs() < 1e-5,
            "{px:?}"
        );
        let mut below = [0.5f32, 0.9, 1.0];
        assert!(!blend_pixel(&mut below));
        assert_eq!(below, [0.5, 0.9, 1.0]);
    }
}
