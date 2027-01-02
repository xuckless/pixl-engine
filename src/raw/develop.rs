//! [`RawMode::Develop`]: a clamped, display-ready sRGB render of a RAW, on
//! PIXL's own pipeline.
//!
//! The steps are `RawMode::Scene`'s machinery (`crate::raw_scene`'s scaling
//! and areas, `crate::demosaic`), in `Develop`'s six toggles:
//!
//! 1. **scaling**: `(v − black) / (white − black)` per photosite position,
//!    or `v / 65535` (the sensor's own codes) when off.
//! 2. **white_balance**: the camera's as-shot multipliers, normalised so the
//!    smallest is 1, on the mosaic (per photosite colour), or per channel of
//!    a linear frame.
//! 3. **demosaic**: PPG for Bayer, Markesteijn for X-Trans, and for any
//!    other tile — a four-colour sensor included — each photosite's own
//!    value with every other colour the mean of its neighbours
//!    (`demosaic::bilinear`). Off, the mosaic comes out as one grey channel.
//! 4. **crop**: `DngCrop`, as `Scene` reads it.
//! 5. **calibrate**: camera → linear sRGB, through the camera's colour
//!    (`CameraColour`) weighted at its as-shot white (`raw::profile::to_rgb`:
//!    the forward matrices where the profile has them, else
//!    `raw_scene::camera_to_rgb`; a four-colour sensor's 4 × 3 through its
//!    pseudo-inverse), then the
//!    highlight rule ([`highlight`]). Off, the frame stays in the camera's
//!    own primaries and states no colour description.
//! 6. **srgb_gamma**: the sRGB curve, or linear light when off.
//!
//! Then clamped to `0..=1` and rounded once to 16 bits. A monochrome sensor
//! has nothing for white balance, demosaic or calibration to act on; a linear
//! frame nothing for the demosaic.
//!
//! [`RawMode::Develop`]: crate::request::RawMode::Develop

use crate::cancel::Cancel;
use crate::color::hdr::{self, Mat3};
use crate::demosaic::Layout as CfaLayout;
use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::Meta;
use crate::par;
use crate::raw_scene;
use crate::request::{CameraColour, Depth, DngCrop, RawResolution};

use super::bands;
use super::profile::{self, Profile};
use super::sensor::{Area, Layout, Sensor};
use crate::framing::Orientation;

/// `Develop`'s toggles.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DevelopOptions {
    pub scaling: bool,
    pub demosaic: bool,
    pub white_balance: bool,
    pub calibrate: bool,
    pub srgb_gamma: bool,
    pub crop: DngCrop,
    pub resolution: RawResolution,
}

/// Develop `sensor` with `opts`, into 16-bit samples turned by
/// `orientation`, band by band (`super::bands`).
pub(crate) fn develop(
    sensor: &Sensor<'_>,
    opts: DevelopOptions,
    colour: &CameraColour,
    orientation: Orientation,
    threads: usize,
    cancel: Cancel,
) -> Result<Image, PixlError> {
    let colours = sensor.colours();
    let mosaic_cfa = match &sensor.layout {
        Layout::Cfa(cfa) => Some(cfa),
        _ => None,
    };
    if mosaic_cfa.is_some() && opts.calibrate && !opts.demosaic {
        return Err(PixlError::invalid(
            "raw.calibrate",
            "a colour matrix needs a colour per channel, and with demosaic off the frame is the \
             mosaic, one sample per photosite — set demosaic to true, or calibrate to false",
        ));
    }
    if colours == 4 && !opts.calibrate {
        return Err(PixlError::unsupported(
            "raw develop",
            "this sensor has four colours; without calibrate the fourth channel would come out \
             where alpha goes, and PIXL will not pretend it is alpha — set calibrate to true",
        ));
    }

    if opts.scaling {
        raw_scene::check_levels(sensor)?;
    }

    // ── the matrix, and the white it is weighted at ─────────────────────────
    let profile = Profile::of(sensor, colour)?;
    let neutral = sensor.as_shot_neutral.clone();
    let three: Vec<raw_scene::Matrix3> = raw_scene::camera_matrices(&profile.matrices);
    let kelvin = neutral
        .as_deref()
        .filter(|_| !three.is_empty())
        .and_then(|n| match n {
            [r, g, b] => raw_scene::white_of_neutral(&three, [*r, *g, *b]).map(|(_, k)| k),
            _ => None,
        })
        .or_else(|| three.last().map(|m| m.kelvin));
    // The neutral the forward-matrix path balances by: the camera's, where
    // it names a white; the camera's (1, 1, 1) otherwise.
    let balanced = match neutral.as_deref() {
        Some(&[r, g, b])
            if [r, g, b].iter().all(|v| v.is_finite() && *v > 0.0)
                && raw_scene::white_of_neutral(&three, [r, g, b]).is_some() =>
        {
            [r, g, b]
        }
        _ => [1.0; 3],
    };
    let srgb_to_xyz = hdr::rgb_to_xyz(
        hdr::primaries_of_code(1)
            .ok_or_else(|| PixlError::color("raw develop", "no sRGB primaries"))?,
    );
    // camera (one row per colour) → linear sRGB, 3 × colours.
    let to_srgb: Option<Vec<[f64; 4]>> = if colours == 3 && !three.is_empty() {
        let k = kelvin.unwrap_or(6500.0);
        let (m, _) = profile::to_rgb(&three, profile.analog_balance, k, balanced, &srgb_to_xyz);
        // A matrix that is not numbers (a forward matrix row summing to 0, a
        // singular inverse) would turn every pixel black (Pass 98); Scene
        // refuses its own the same way.
        if !m
            .iter()
            .flatten()
            .all(|v| v.is_finite() && (*v as f32).is_finite())
        {
            return Err(PixlError::invalid(
                "raw.calibrate",
                "the camera's colour does not make a usable matrix (it is not finite) — set calibrate to false, or state another colour",
            ));
        }
        Some(m.iter().map(|r| [r[0], r[1], r[2], 0.0]).collect())
    } else if colours == 4 {
        sensor
            .matrices
            .iter()
            .rev()
            .find(|m| m.xyz_to_camera.len() == 4)
            .and_then(|m| four_to_rgb(&m.xyz_to_camera, &srgb_to_xyz))
    } else {
        None
    };
    if opts.calibrate && colours > 1 && to_srgb.is_none() {
        return Err(PixlError::invalid(
            "raw.calibrate",
            "the camera carries no usable colour matrix (LibRaw's table has none for this camera), \
             so its colours cannot be placed in sRGB — set calibrate to false",
        ));
    }

    // ── white balance ────────────────────────────────────────────────────────
    let multipliers = if opts.white_balance && colours > 1 {
        let neutral = neutral
            .as_deref()
            .filter(|n| n.len() >= colours.min(3))
            .ok_or_else(|| {
                PixlError::invalid(
                "raw.white_balance",
                "the camera recorded no white balance in this file — set white_balance to false",
            )
            })?;
        let gains: Vec<f64> = neutral.iter().map(|n| 1.0 / n).collect();
        let smallest = gains.iter().cloned().fold(f64::INFINITY, f64::min);
        let m: Vec<f32> = gains.iter().map(|g| (g / smallest) as f32).collect();
        // Each neutral may be a number while their ratio overflows `f32`
        // (Pass 98): an infinite multiplier makes black photosites NaN.
        if !m.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(PixlError::invalid(
                "raw.white_balance",
                format!(
                    "the camera's as-shot neutral makes multipliers {m:?}, which are not usable — set white_balance to false"
                ),
            ));
        }
        Some(m)
    } else {
        None
    };

    // ── what is read, how, and what is kept ─────────────────────────────────
    let (area, keep, rebuild) = match (&sensor.layout, opts.resolution) {
        (_, RawResolution::Cell | RawResolution::Binned { .. }) => {
            let grid = bands::cell_grid(sensor)
                .ok_or_else(|| {
                    PixlError::unsupported(
                        "raw develop",
                        "this colour filter array has no square cell holding every colour",
                    )
                })?
                .blocks(opts.resolution)?;
            let (area, keep) = raw_scene::cell_areas(sensor, opts.crop, grid)?;
            (area, keep, bands::Rebuild::Cells { grid })
        }
        (layout, RawResolution::Full) => {
            let (area, keep) = raw_scene::areas(sensor, opts.crop);
            let keep = keep.unwrap_or(Area { x: 0, y: 0, ..area });
            let rebuild = match layout {
                Layout::Cfa(cfa) if opts.demosaic => match cfa.shifted(area.x, area.y).layout() {
                    Some(CfaLayout::Bayer) | Some(CfaLayout::XTrans) => {
                        // X-Trans judges homogeneity in CIELAB: camera → XYZ
                        // with D65 white at (1, 1, 1). Without a matrix the
                        // camera's channels stand in as linear sRGB.
                        let camera_to_srgb: Mat3 = match &to_srgb {
                            Some(m) => [
                                [m[0][0], m[0][1], m[0][2]],
                                [m[1][0], m[1][1], m[1][2]],
                                [m[2][0], m[2][1], m[2][2]],
                            ],
                            None => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        };
                        let to_xyz = hdr::mul(&srgb_to_xyz, &camera_to_srgb);
                        const D65: [f64; 3] = [0.95047, 1.0, 1.08883];
                        bands::Rebuild::Demosaic {
                            to_xyz: std::array::from_fn(|i| to_xyz[i].map(|v| (v / D65[i]) as f32)),
                            bayer: crate::demosaic::Bayer::Ppg,
                        }
                    }
                    None => bands::Rebuild::Bilinear { colours },
                },
                _ => bands::Rebuild::AsIs,
            };
            (area, keep, rebuild)
        }
    };
    let plan = bands::Plan {
        sensor,
        area,
        keep,
        scaling: opts.scaling,
        multipliers,
        step: bands::MosaicStep::None,
        rebuild,
        mosaic: None,
    };
    let channels = plan.channels();

    // ── band by band: calibrate and the highlight rule, the curve, 16 bits ───
    let calibrated = opts.calibrate && channels >= 3;
    let m: Option<Vec<[f32; 4]>> = if calibrated {
        let m = to_srgb.as_ref().ok_or_else(|| {
            PixlError::invalid(
                "raw.calibrate",
                "the camera carries no usable colour matrix",
            )
        })?;
        Some(m.iter().map(|r| r.map(|v| v as f32)).collect())
    } else {
        None
    };
    let out_channels = if calibrated { 3 } else { channels };
    let gamma = opts.srgb_gamma;
    let code = |v: f32| -> [u8; 2] {
        let v = if gamma { srgb_encode(v) } else { v };
        ((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_ne_bytes()
    };
    let mut out = bands::Oriented::new(keep.width, keep.height, 2 * out_channels, orientation);
    // Pixels the highlight rule changed (since 0.18.0, every pixel whose
    // largest channel passes the knee's start, 0.8): there the frame is no
    // longer the camera's values through the matrix (an integer sum, so the
    // same at any thread count).
    let clipped = std::sync::atomic::AtomicU64::new(0);
    let placing = out.placing();
    bands::run(&plan, threads, cancel, &|y, rows, px, threads| {
        let mut bytes = vec![0u8; rows * keep.width * out_channels * 2];
        par::for_each_run(&mut bytes, 2 * out_channels, threads, |first, run| {
            let mut changed = 0u64;
            for (i, b) in run.chunks_exact_mut(2 * out_channels).enumerate() {
                let at = (first + i) * channels;
                let cam = &px[at..at + channels];
                match &m {
                    Some(m) => {
                        let mut rgb = [0f32; 3];
                        for (c, v) in rgb.iter_mut().enumerate() {
                            *v = cam.iter().zip(&m[c]).map(|(a, b)| a * b).sum();
                        }
                        let held = highlight(rgb);
                        changed += u64::from(held != rgb);
                        for (k, v) in held.iter().enumerate() {
                            b[2 * k..2 * k + 2].copy_from_slice(&code(*v));
                        }
                    }
                    None => {
                        for (k, v) in cam.iter().enumerate() {
                            b[2 * k..2 * k + 2].copy_from_slice(&code(*v));
                        }
                    }
                }
            }
            clipped.fetch_add(changed, std::sync::atomic::Ordering::Relaxed);
        });
        placing.place(y, rows, &bytes, threads);
        Ok(())
    })?;
    cancel.check("decode")?;
    drop(placing);
    let (width, height) = out.size();

    // A frame in sRGB primaries says so; camera RGB and a bare mosaic state
    // nothing (they are no colour space); a monochrome sensor's grey takes
    // the curve it was given.
    let cicp = match (&sensor.layout, calibrated) {
        (_, true) | (Layout::Mono, _) => Some(if gamma {
            crate::color::Cicp::SRGB
        } else {
            crate::color::Cicp {
                transfer: 8,
                ..crate::color::Cicp::SRGB
            }
        }),
        _ => None,
    };
    Ok(Image {
        width: width as u32,
        height: height as u32,
        channels: out_channels as u8,
        depth: Depth::Sixteen,
        data: out.data,
        meta: Meta {
            cicp,
            // A three-colour camera's planes, as the frame was made from
            // them (a four-colour sensor's 4 × 3 has no 3 × 3 to undo).
            camera_planes: match (&m, colours) {
                (Some(m), 3) => Some(crate::metadata::CameraPlanes {
                    to_frame: std::array::from_fn(|r| [m[r][0], m[r][1], m[r][2]]),
                    clipped_pixels: Some(clipped.into_inner()),
                }),
                _ => None,
            },
            ..Meta::default()
        },
    })
}

/// Camera (four colours) → linear sRGB: `xyz_to_camera · sRGB→XYZ`, each row
/// normalised to sum to 1 (so a white-balanced neutral is white), then its
/// pseudo-inverse `(AᵀA)⁻¹Aᵀ`, 3 × 4.
fn four_to_rgb(xyz_to_camera: &[[f64; 3]], srgb_to_xyz: &Mat3) -> Option<Vec<[f64; 4]>> {
    let mut a = [[0f64; 3]; 4];
    for (r, row) in xyz_to_camera.iter().take(4).enumerate() {
        for c in 0..3 {
            a[r][c] = (0..3).map(|k| row[k] * srgb_to_xyz[k][c]).sum();
        }
        let sum: f64 = a[r].iter().sum();
        if sum == 0.0 || !sum.is_finite() {
            return None;
        }
        for v in a[r].iter_mut() {
            *v /= sum;
        }
    }
    let mut ata = [[0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            ata[i][j] = (0..4).map(|r| a[r][i] * a[r][j]).sum();
        }
    }
    let inv = hdr::invert(&ata);
    if !inv.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let out: Vec<[f64; 4]> = (0..3)
        .map(|i| std::array::from_fn(|r| (0..3).map(|k| inv[i][k] * a[r][k]).sum()))
        .collect();
    out.iter().flatten().all(|v| v.is_finite()).then_some(out)
}

/// Develop's highlight knee starts here (Pass 94b): a pixel whose largest
/// channel is at or below it is untouched, bit for bit.
pub(crate) const DEVELOP_KNEE_START: f32 = 0.8;
/// …and its shoulder has used 87% of its room (`1 − e^−2`) here: the
/// shoulder's scale is `(END − START) / 2 = 1 − START`, the one that keeps
/// it C1 at the start.
pub(crate) const DEVELOP_KNEE_END: f32 = 1.2;
/// How fast a highlight goes toward white past the knee, `τ`, in the
/// largest channel's units: `d = 1 − e^{−((m − START)/τ)²}`. Picked (2026-10-07) from Pass 94b's strips: the slowest τ measured, the
/// one at which the red sofa's crop has no speckle (P1: 0.021%, against
/// 0.20% at 1.28 and 1.0% at 0.8, where the whitening's steep gain turns
/// noise into steps).
pub(crate) const DEVELOP_KNEE_WHITE: f32 = 1.8;

/// The knee's shoulder on one channel: `x` up to the start, then
/// `S + (1 − S)·(1 − e^{−(x − S)/(1 − S)})`, value and slope continuous,
/// increasing, never above 1 (it rounds to 1 in `f32` only far past clip).
fn knee_shoulder(x: f32) -> f32 {
    let s = DEVELOP_KNEE_START;
    let scale = 0.5 * (DEVELOP_KNEE_END - DEVELOP_KNEE_START);
    if x <= s {
        x
    } else {
        s + scale * (1.0 - (-(x - s) / scale).exp())
    }
}

/// `Develop`'s highlight rule (Pass 94b, replacing 0.17.0's hard switch at
/// `max = 1`): negatives go to 0; a pixel whose largest channel `m` is at
/// or below [`DEVELOP_KNEE_START`] is left alone; above it, each channel
/// rolls off by the same shoulder and the pixel goes toward white as `m`
/// rises:
///
/// ```text
/// d     = 1 − e^{−((m − S)/τ)²}                  0 with zero slope at S, → 1
/// out_c = (1 − d)·shoulder(v_c) + d·shoulder(m)
/// ```
///
/// So the max channel's output is `shoulder(m)`, never above 1 (code 65535
/// only once `m` ≳ 2.83), and every output is non-decreasing in **every** input
/// channel: a channel's own shoulder rises with it, and raising the max
/// raises `d` and `shoulder(m) ≥ shoulder(v_c)`. Continuous with its slope
/// at `S`, so no noise flips a pixel across a switch (the red sofa's
/// speckle). Unclipped highlights between `S` and 1 are compressed: no C1
/// map of `[0, ∞)` into `[0, 1)` leaves 1 alone, and Develop, a clamped
/// display render, gives up exactness there for no hard switch; `Scene`
/// into F32 keeps it all.
///
/// The price, accepted (2026-10-07): each channel past `S` is
/// shouldered on its own, so a bright orange or skin highlight drifts
/// toward yellow (OKLab hue: skin `(1, .78, .62)` +10.7° at `m` 1, +29° at
/// 1.5; orange +19° at 1.5). Chosen over a hue-keeping ratio form, which
/// kept the sensor's false colour where green clipped and could lower one
/// channel as another rose, and over that form after `Scene`'s Blend
/// (Pass 94b's P1 and P2; raw.md).
pub(crate) fn highlight(px: [f32; 3]) -> [f32; 3] {
    let px = px.map(|v| v.max(0.0));
    let max = px[0].max(px[1]).max(px[2]);
    if max <= DEVELOP_KNEE_START {
        return px;
    }
    let x = (max - DEVELOP_KNEE_START) / DEVELOP_KNEE_WHITE;
    let d = 1.0 - (-(x * x)).exp();
    let top = knee_shoulder(max);
    // Written about `top`, so the max channel is `top` exactly.
    px.map(|v| top - (1.0 - d) * (top - knee_shoulder(v)))
}

/// The sRGB curve (IEC 61966-2-1): `12.92·v` below 0.0031308,
/// `1.055·v^(1/2.4) − 0.055` above.
fn srgb_encode(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Monotone along a ray up to `f32` rounding: 4 ulp at 1 (the maths is
    /// exactly monotone; Pass 94b's first arithmetic met 1-ulp steps down
    /// near 1; the shipped arithmetic measured 0 in P2, 2026-10-07).
    const ROUNDING: f32 = 4.0 * f32::EPSILON;

    /// K1: below the knee's start a pixel is untouched, bit for bit, and
    /// negatives go to 0; above it the max channel is the shoulder's.
    #[test]
    fn the_knee_leaves_pixels_below_its_start_alone() {
        assert_eq!(highlight([0.2, 0.5, 0.8]), [0.2, 0.5, 0.8]);
        assert_eq!(highlight([-0.1, 0.5, 0.79]), [0.0, 0.5, 0.79]);
        let out = highlight([1.88, 0.19, 0.27]);
        assert_eq!(out[0], knee_shoulder(1.88));
        // A white past clip stays white, below 1.
        let white = highlight([1.5, 1.5, 1.5]);
        assert!(
            white.iter().all(|&v| v == knee_shoulder(1.5) && v < 1.0),
            "{white:?}"
        );
    }

    /// Rays through 96 chromaticities (hues every 15°, saturations 0 to
    /// 0.95) and the red sofa's `(1.88, .19, .27)`, `s` from 0 to 8 by 1e-3.
    fn rays() -> Vec<[f32; 3]> {
        let mut v = vec![[1.0, 0.19 / 1.88, 0.27 / 1.88]];
        for h in (0..360).step_by(15) {
            for sat in [0.0f32, 0.3, 0.6, 0.95] {
                let h = h as f32 / 60.0;
                let x = 1.0 - (h % 2.0 - 1.0).abs();
                let (r, g, b) = match h as u32 {
                    0 => (1.0, x, 0.0),
                    1 => (x, 1.0, 0.0),
                    2 => (0.0, 1.0, x),
                    3 => (0.0, x, 1.0),
                    4 => (x, 0.0, 1.0),
                    _ => (1.0, 0.0, x),
                };
                v.push([r, g, b].map(|c| 1.0 - sat * (1.0 - c)));
            }
        }
        v
    }

    /// K2 and K3: along every ray the output is continuous
    /// (`|out(s·(1 + 1e-4)) − out(s)| ≤ 1e-3` per channel) and
    /// non-decreasing per channel (`s` by 1e-3).
    #[test]
    fn the_knee_is_continuous_and_monotone_along_every_ray() {
        for u in rays() {
            let mut prev = highlight([0.0; 3]);
            for i in 1..=8000 {
                let s = i as f32 * 1e-3;
                let out = highlight(u.map(|c| c * s));
                let near = highlight(u.map(|c| c * s * (1.0 + 1e-4)));
                for c in 0..3 {
                    assert!(
                        out[c] + ROUNDING >= prev[c],
                        "{u:?} at {s}: channel {c} {} → {}",
                        prev[c],
                        out[c]
                    );
                    assert!(
                        (near[c] - out[c]).abs() <= 1e-3,
                        "{u:?} at {s}: channel {c} jumps {}",
                        near[c] - out[c]
                    );
                }
                prev = out;
            }
        }
    }

    /// Raising one channel never lowers another's output (Pass 94b, the cross-channel check): red swept 0 to 4 with green and
    /// blue fixed, each other channel's largest drop is 0.
    #[test]
    fn raising_one_channel_never_lowers_another() {
        for g in [0.1f32, 0.3, 0.6, 0.79, 0.95, 1.5] {
            for b in [0.1f32, 0.3, 0.6, 0.95] {
                let mut prev = highlight([0.0, g, b]);
                for i in 1..=8000 {
                    let r = i as f32 * 5e-4;
                    let out = highlight([r, g, b]);
                    assert!(
                        out[1] >= prev[1] && out[2] >= prev[2],
                        "g {g} b {b} at r {r}: {prev:?} → {out:?}"
                    );
                    prev = out;
                }
            }
        }
    }

    /// K4: every output is below 1 in `f32`, and at 16 bits only a pixel
    /// whose max is past ≈ 2.83 reaches 65535, in its max channel.
    #[test]
    fn the_knee_stays_below_one() {
        let code = |v: f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u32;
        for u in rays() {
            for s in [0.81f32, 1.0, 1.5, 2.0, 2.8, 4.0, 100.0, 1e6] {
                let v = u.map(|c| c * s);
                let out = highlight(v);
                assert!(
                    out.iter()
                        .all(|&o| (0.0..=1.0).contains(&o) && o.is_finite()),
                    "{v:?} → {out:?}"
                );
                if s < 2.8 {
                    assert!(out.iter().all(|&o| code(o) < 65535), "{v:?} → {out:?}");
                }
            }
        }
    }

    #[test]
    fn a_four_colour_matrix_puts_a_balanced_neutral_on_white() {
        // A made-up CYGM response: every row a mix of XYZ.
        let xyz_to_camera = [
            [0.2, 0.7, 0.4],
            [0.8, 0.6, -0.1],
            [0.1, 0.8, 0.1],
            [0.6, 0.1, 0.5],
        ];
        let srgb = hdr::rgb_to_xyz(hdr::primaries_of_code(1).unwrap());
        let m = four_to_rgb(&xyz_to_camera, &srgb).unwrap();
        // The balanced camera's neutral is (1, 1, 1, 1): white in sRGB.
        for row in &m {
            let v: f64 = row.iter().sum();
            assert!((v - 1.0).abs() < 1e-9, "{row:?}");
        }
    }

    #[test]
    fn the_srgb_curve_is_continuous_at_its_knee() {
        let below = srgb_encode(0.003_130_8);
        let above = srgb_encode(0.003_130_9);
        assert!((below - above).abs() < 1e-5);
        assert!((srgb_encode(1.0) - 1.0).abs() < 1e-6);
    }
}
