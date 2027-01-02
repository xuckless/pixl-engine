//! The log grading spaces (E73): a scene-referred log encoding with stated
//! primaries, entered from the working space and left for it analytically,
//! for a grade stage, a mask's keying space, a blend and a colour stated by
//! `AddColour`/`Fill`.
//!
//! | space | primaries, white | curve |
//! |---|---|---|
//! | [`ColourSpaceRef::AcesCct`] | ACES AP1, the ACES white (x 0.32168, y 0.33767) | ACEScct (S-2016-001) |
//! | [`ColourSpaceRef::DavinciIntermediate`] | DaVinci Wide Gamut, D65 | DaVinci Intermediate |
//! | [`ColourSpaceRef::PixlLog`] | PixlRGB, D65 (the working space's own) | the models' log, gain 64, peak 8 |
//! | [`ColourSpaceRef::Camera`] | the camera's own, D65 | [`camera_log`](crate::color::camera_log) |
//!
//! **The way in**, per pixel: the working space's linear values to the
//! space's linear primaries by one 3×3 matrix (none for `PixlLog`), then the
//! curve on each channel. ACEScct's white is the ACES white, so its matrix
//! adapts D65 to it with Bradford (what Little CMS and PIXL's other analytic
//! moves use; the ACES CSC transforms use CAT02, and the two differ by about
//! 2·10⁻⁴ in a channel). Every matrix is derived in `f64` from the published
//! chromaticities; the matrix and the curve are evaluated in `f64` and the
//! result rounded once to `f32`. **The way out** is the same in reverse: the
//! inverse curve, the inverse matrix, one rounding. A grey picture has no
//! primaries: its one linear value goes through the curve alone (a neutral
//! stays a neutral under the matrix, white maps to white).
//!
//! **The curves**, as published (linear `x`, encoded `y`):
//!
//! ```text
//! ACEScct    y = 10.5402377416545 x + 0.0729055341958355     x ≤ 0.0078125
//!            y = (log2 x + 9.72) / 17.52                       otherwise
//!     back   x = (y − 0.0729055341958355) / 10.5402377416545 y ≤ 0.155251141552511
//!            x = 2^(17.52 y − 9.72)                            y < (log2 65504 + 9.72) / 17.52
//!            x = 65504                                         otherwise
//! DaVinci    y = 10.44426855 x                                 x ≤ 0.00262409
//!            y = (log2(x + 0.0075) + 7) · 0.07329248           otherwise
//!     back   x = y / 10.44426855                               y ≤ 0.02740668
//!            x = 2^(y / 0.07329248 − 7) − 0.0075               otherwise
//! PixlLog    y = sign(x) · ln(1 + 64 |x|) / ln(1 + 64 · 8)
//!     back   x = sign(y) · (exp(|y| · ln(1 + 64 · 8)) − 1) / 64
//! ```
//!
//! ACEScct(0.18) = 0.4135884, ACEScct(0) = 0.0729055, ACEScct(1) = 0.5547945;
//! DaVinci Intermediate(0.18) = 0.336043, (1) = 0.513837; PixlLog(0.18) =
//! 0.40500, (1) = 0.66894, (8) = 1. Nothing is clipped on the way in: the
//! linear toes of ACEScct and DaVinci Intermediate carry a negative through,
//! and PixlLog is odd about zero. PixlLog is [`ModelEncoding::Log`]
//! `{ gain: 64, peak: 8 }` bit for bit up to its peak; a model clamps past
//! the peak, a grade space does not (8× white encodes at 1, 64× at 1.33), so
//! a highlight comes back as it went in. ACEScct's way out stops at 65504
//! as the specification does; DaVinci Intermediate and PixlLog have no stop,
//! and an encoded value pushed far past any light (DaVinci above about 9.9,
//! PixlLog above about 110) decodes past `f32`'s range, which the check
//! after the stage refuses (`Invariant`), as every non-number is.
//!
//! No ICC profile describes these spaces and no file is written in them:
//! `ConvertTo`, `Assign`, `ToneMap`, `Expand` and `sdr.to` refuse one by
//! field. A camera's curve is also a source's colour (a frame or picture
//! stated in it enters through this move) and an `EncodeFrame` signal; the
//! other three are grading spaces only.
//!
//! [`ModelEncoding::Log`]: crate::ai::ModelEncoding::Log

use crate::color::camera_log::{CameraLog, Shape};
use crate::color::cms::AnalyticParts;
use crate::color::hdr::{self, Mat3};
use crate::color::{ColourSpaceRef, pixlrgb};
use crate::par;

/// ACES AP1's chromaticities (red, green, blue), S-2014-004.
pub(crate) const AP1_XY: [[f64; 2]; 3] = [[0.713, 0.293], [0.165, 0.830], [0.128, 0.044]];
/// The ACES white, x 0.32168, y 0.33767 (≈ D60).
pub(crate) const ACES_WHITE_XY: [f64; 2] = [0.32168, 0.33767];
/// DaVinci Wide Gamut's chromaticities (red, green, blue), D65.
pub(crate) const DWG_XY: [[f64; 2]; 3] = [[0.8000, 0.3130], [0.1682, 0.9877], [0.0790, -0.1155]];
const D65_XY: [f64; 2] = [0.3127, 0.3290];

/// ACEScct's constants (S-2016-001).
mod cct {
    pub const X_BRK: f64 = 0.0078125;
    pub const Y_BRK: f64 = 0.155251141552511;
    pub const A: f64 = 10.5402377416545;
    pub const B: f64 = 0.0729055341958355;
    pub const HALF_MAX: f64 = 65504.0;
}

/// DaVinci Intermediate's constants (Blackmagic's DaVinci Wide Gamut
/// Intermediate whitepaper).
mod di {
    pub const A: f64 = 0.0075;
    pub const B: f64 = 7.0;
    pub const C: f64 = 0.07329248;
    pub const M: f64 = 10.44426855;
    pub const LIN_CUT: f64 = 0.00262409;
    pub const LOG_CUT: f64 = 0.02740668;
}

/// PixlLog's constants: the models' `ModelEncoding::Log { gain: 64, peak: 8 }`.
pub(crate) const PIXL_LOG_GAIN: f32 = 64.0;
pub(crate) const PIXL_LOG_PEAK: f32 = 8.0;

/// One of the log encodings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum LogCurve {
    AcesCct,
    DavinciIntermediate,
    PixlLog,
    /// A camera's, with its constants worked out once.
    Camera(CameraLog, Shape),
}

impl LogCurve {
    /// The curve of a log space; `None` for every other space.
    pub(crate) fn of(space: &ColourSpaceRef) -> Option<LogCurve> {
        match space {
            ColourSpaceRef::AcesCct => Some(LogCurve::AcesCct),
            ColourSpaceRef::DavinciIntermediate => Some(LogCurve::DavinciIntermediate),
            ColourSpaceRef::PixlLog => Some(LogCurve::PixlLog),
            ColourSpaceRef::Camera(camera) => Some(LogCurve::camera(*camera)),
            _ => None,
        }
    }

    pub(crate) fn camera(camera: CameraLog) -> LogCurve {
        LogCurve::Camera(camera, camera.shape())
    }

    /// Linear → encoded, in `f64`.
    #[inline]
    pub(crate) fn encode(self, x: f64) -> f64 {
        match self {
            LogCurve::AcesCct => {
                if x <= cct::X_BRK {
                    cct::A * x + cct::B
                } else {
                    (x.log2() + 9.72) / 17.52
                }
            }
            LogCurve::DavinciIntermediate => {
                if x <= di::LIN_CUT {
                    x * di::M
                } else {
                    ((x + di::A).log2() + di::B) * di::C
                }
            }
            LogCurve::PixlLog => {
                let (gain, n) = pixl_log();
                ((gain * x.abs()).ln_1p() / n).copysign(x)
            }
            LogCurve::Camera(_, shape) => shape.encode(x),
        }
    }

    /// Encoded → linear, in `f64`.
    #[inline]
    pub(crate) fn decode(self, y: f64) -> f64 {
        match self {
            LogCurve::AcesCct => {
                if y <= cct::Y_BRK {
                    (y - cct::B) / cct::A
                } else if y < (cct::HALF_MAX.log2() + 9.72) / 17.52 {
                    (y * 17.52 - 9.72).exp2()
                } else {
                    cct::HALF_MAX
                }
            }
            LogCurve::DavinciIntermediate => {
                if y <= di::LOG_CUT {
                    y / di::M
                } else {
                    (y / di::C - di::B).exp2() - di::A
                }
            }
            LogCurve::PixlLog => {
                let (gain, n) = pixl_log();
                ((y.abs() * n).exp_m1() / gain).copysign(y)
            }
            LogCurve::Camera(_, shape) => shape.decode(y),
        }
    }

    /// The working space's linear values → the space's linear primaries;
    /// `None` for PixlLog, whose primaries are the working space's.
    fn matrix(self) -> Option<Mat3> {
        match self {
            LogCurve::AcesCct => {
                let to_xyz = pixlrgb::rgb_to_xyz();
                let adapt =
                    crate::color::grade_run::bradford(xyz_of(D65_XY), xyz_of(ACES_WHITE_XY));
                let from_xyz = hdr::invert(&rgb_to_xyz_white(AP1_XY, ACES_WHITE_XY));
                Some(hdr::mul(&from_xyz, &hdr::mul(&adapt, &to_xyz)))
            }
            LogCurve::DavinciIntermediate => Some(pixlrgb::into_primaries(DWG_XY)),
            LogCurve::PixlLog => None,
            LogCurve::Camera(camera, _) => Some(pixlrgb::into_primaries(camera.primaries())),
        }
    }

    /// The luminance weights of the space's primaries at its own white: the
    /// `Y` row of its RGB → XYZ. A log stage's luma is these over its
    /// encoded values, as a colourist's tools read it.
    pub(crate) fn luma(self) -> [f32; 3] {
        let m = match self {
            LogCurve::AcesCct => rgb_to_xyz_white(AP1_XY, ACES_WHITE_XY),
            LogCurve::DavinciIntermediate => rgb_to_xyz_white(DWG_XY, D65_XY),
            LogCurve::PixlLog => pixlrgb::rgb_to_xyz(),
            LogCurve::Camera(camera, _) => rgb_to_xyz_white(camera.primaries(), D65_XY),
        };
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32]
    }

    pub(crate) fn describe(self) -> &'static str {
        match self {
            LogCurve::AcesCct => "ACEScct (AP1, the ACES white, Bradford from D65)",
            LogCurve::DavinciIntermediate => "DaVinci Intermediate (DaVinci Wide Gamut, D65)",
            LogCurve::PixlLog => "PixlLog (PixlRGB, the models' log, gain 64, peak 8)",
            LogCurve::Camera(camera, _) => camera.name(),
        }
    }
}

/// PixlLog's gain and `n = ln(1 + gain · peak)`, as the models' curve
/// works them out (`ModelEncoding::curve`).
#[inline]
fn pixl_log() -> (f64, f64) {
    let gain = f64::from(PIXL_LOG_GAIN);
    (gain, (gain * f64::from(PIXL_LOG_PEAK)).ln_1p())
}

/// XYZ (`Y = 1`) of a white's chromaticity.
fn xyz_of(w: [f64; 2]) -> [f64; 3] {
    [w[0] / w[1], 1.0, (1.0 - w[0] - w[1]) / w[1]]
}

/// RGB → XYZ for primaries `p` whose `(1, 1, 1)` is the white `w` at `Y = 1`.
pub(crate) fn rgb_to_xyz_white(p: [[f64; 2]; 3], w: [f64; 2]) -> Mat3 {
    let col = |xy: [f64; 2]| [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]];
    let (r, g, b) = (col(p[0]), col(p[1]), col(p[2]));
    let m = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    let inv = hdr::invert(&m);
    let w = xyz_of(w);
    let s: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| inv[i][j] * w[j]).sum());
    [
        [r[0] * s[0], g[0] * s[1], b[0] * s[2]],
        [r[1] * s[0], g[1] * s[1], b[1] * s[2]],
        [r[2] * s[0], g[2] * s[1], b[2] * s[2]],
    ]
}

/// One direction of a move between the working space and a log space,
/// built once at plan time.
#[derive(Debug, Clone)]
pub(crate) struct LogMove {
    curve: LogCurve,
    /// Into the space: working → the space's primaries; out of it: the
    /// inverse. `None` for PixlLog and for grey.
    matrix: Option<Mat3>,
    enter: bool,
    channels: usize,
}

impl LogMove {
    pub(crate) fn new(curve: LogCurve, channels: usize, enter: bool) -> LogMove {
        let matrix = match (channels, curve.matrix()) {
            (3, Some(m)) if enter => Some(m),
            (3, Some(m)) => Some(hdr::invert(&m)),
            _ => None,
        };
        LogMove {
            curve,
            matrix,
            enter,
            channels,
        }
    }

    /// One pixel, in place: one rounding to `f32` per sample.
    /// The move as the device runs it (its curve's kinds in
    /// `common.wgsl`'s `curve`).
    pub(crate) fn device_parts(&self) -> AnalyticParts {
        let (gain, n) = pixl_log();
        let (kind, words) = match self.curve {
            LogCurve::AcesCct => (8, [0; 2]),
            LogCurve::DavinciIntermediate => (10, [0; 2]),
            LogCurve::PixlLog => (12, [(gain as f32).to_bits(), (n as f32).to_bits()]),
            LogCurve::Camera(camera, _) => (16, [camera.row(), 0]),
        };
        let curve = [kind + u32::from(!self.enter), words[0], words[1], 0];
        let moved = AnalyticParts {
            matrix: self.matrix,
            ..AnalyticParts::SAME
        };
        match self.enter {
            true => AnalyticParts {
                encode: curve,
                ..moved
            },
            false => AnalyticParts {
                decode: curve,
                ..moved
            },
        }
    }

    #[inline]
    fn pixel(&self, px: &mut [f32]) {
        let mut v = [0f64; 3];
        for (d, s) in v.iter_mut().zip(px.iter()) {
            *d = f64::from(*s);
        }
        let n = px.len();
        let mul = |m: &Mat3, v: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|i| {
                let mut t = 0.0f64;
                t += m[i][0] * v[0];
                t += m[i][1] * v[1];
                t += m[i][2] * v[2];
                t
            })
        };
        if self.enter {
            if let Some(m) = &self.matrix {
                v = mul(m, v);
            }
            for x in v.iter_mut().take(n) {
                *x = self.curve.encode(*x);
            }
        } else {
            for y in v.iter_mut().take(n) {
                *y = self.curve.decode(*y);
            }
            if let Some(m) = &self.matrix {
                v = mul(m, v);
            }
        }
        for (d, s) in px.iter_mut().zip(v.iter()) {
            *d = *s as f32;
        }
    }

    /// Every pixel of `buf`, on `threads` scoped threads: a function of the
    /// pixel alone, so the thread count never changes a bit. The caller has
    /// checked `buf`'s length against the channel count.
    pub(crate) fn apply(&self, buf: &mut [f32], threads: usize) {
        let ch = self.channels;
        par::for_each_run(buf, ch, threads, |_, run| {
            for px in run.chunks_exact_mut(ch) {
                self.pixel(px);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::camera_log::LogC3Ei;

    #[test]
    fn the_published_reference_values() {
        let c = LogCurve::AcesCct;
        assert!((c.encode(0.18) - 0.413_588_402_492_442).abs() < 1e-12);
        assert!((c.encode(0.0) - 0.072_905_534_195_835_5).abs() < 1e-15);
        assert!((c.encode(1.0) - 9.72 / 17.52).abs() < 1e-15);
        // The two pieces meet at the break.
        assert!((c.encode(cct::X_BRK) - cct::Y_BRK).abs() < 1e-12);
        assert_eq!(c.decode(2.0), cct::HALF_MAX);

        let d = LogCurve::DavinciIntermediate;
        assert!(
            (d.encode(0.18) - 0.336_043).abs() < 1e-6,
            "{}",
            d.encode(0.18)
        );
        assert!(
            (d.encode(1.0) - 0.513_837).abs() < 1e-6,
            "{}",
            d.encode(1.0)
        );
        assert!((d.encode(di::LIN_CUT) - di::LOG_CUT).abs() < 1e-7);

        let p = LogCurve::PixlLog;
        assert!((p.encode(8.0) - 1.0).abs() < 1e-15);
        assert!((p.encode(1.0) - 0.668_94).abs() < 1e-5, "{}", p.encode(1.0));
        assert_eq!(p.encode(-0.5), -p.encode(0.5));
    }

    /// Each camera curve's own document: 18 % grey, black (`x` = 0) and
    /// primaries.
    #[test]
    fn the_cameras_grey_black_and_primaries() {
        let c3 = |exposure_index| CameraLog::LogC3 { exposure_index };
        let s_gamut3 = [[0.730, 0.280], [0.140, 0.855], [0.100, -0.050]];
        let s_cine = [[0.766, 0.275], [0.225, 0.800], [0.089, -0.087]];
        let awg3 = [[0.6840, 0.3130], [0.2210, 0.8480], [0.0861, -0.1020]];
        for (camera, grey, black, primaries) in [
            (
                CameraLog::AppleLog,
                0.488_272,
                0.150_476,
                [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            ),
            (
                CameraLog::SLog3SGamut3,
                420.0 / 1023.0,
                95.0 / 1023.0,
                s_gamut3,
            ),
            (
                CameraLog::SLog3SGamut3Cine,
                420.0 / 1023.0,
                95.0 / 1023.0,
                s_cine,
            ),
            (
                CameraLog::VLog,
                0.423_311,
                0.125,
                [[0.730, 0.280], [0.165, 0.840], [0.100, -0.030]],
            ),
            (c3(LogC3Ei::Ei800), 0.391_007, 0.092_809, awg3),
            (
                CameraLog::LogC4,
                0.278_396,
                95.0 / 1023.0,
                [[0.7347, 0.2653], [0.1424, 0.8576], [0.0991, -0.0308]],
            ),
            (
                CameraLog::CanonLog3,
                0.343_389,
                0.125_122,
                [[0.740, 0.270], [0.170, 1.140], [0.080, -0.100]],
            ),
        ] {
            let curve = LogCurve::camera(camera);
            for (x, want) in [(0.18, grey), (0.0, black)] {
                let got = curve.encode(x);
                assert!((got - want).abs() < 5e-6, "{camera:?} {x}: {got}");
            }
            assert_eq!(camera.primaries(), primaries, "{camera:?}");
        }
    }

    /// LogC3's table, by its own construction: `a · cut + b` is 1/9 at every
    /// exposure index, and the line meets the logarithm there.
    #[test]
    fn log_c3_joins_at_every_exposure_index() {
        use LogC3Ei::*;
        for exposure_index in [
            Ei160, Ei200, Ei250, Ei320, Ei400, Ei500, Ei640, Ei800, Ei1000, Ei1280, Ei1600,
        ] {
            let shape = CameraLog::LogC3 { exposure_index }.shape();
            let curve = LogCurve::camera(CameraLog::LogC3 { exposure_index });
            let cut = [
                0.005561, 0.006208, 0.006871, 0.007622, 0.008318, 0.009031, 0.009840, 0.010591,
                0.011361, 0.012235, 0.013047,
            ][exposure_index as usize];
            let (below, above) = (curve.encode(cut), curve.encode(cut + 1e-9));
            assert!((above - below).abs() < 5e-6, "{exposure_index:?} {shape:?}");
        }
    }

    #[test]
    fn every_curve_inverts() {
        let c3 = LogCurve::camera(CameraLog::LogC3 {
            exposure_index: LogC3Ei::Ei800,
        });
        for c in [
            LogCurve::AcesCct,
            LogCurve::DavinciIntermediate,
            LogCurve::PixlLog,
            LogCurve::camera(CameraLog::AppleLog),
            LogCurve::camera(CameraLog::SLog3SGamut3),
            LogCurve::camera(CameraLog::VLog),
            c3,
            LogCurve::camera(CameraLog::LogC4),
            LogCurve::camera(CameraLog::CanonLog3),
        ] {
            for x in [
                -0.05, -0.001, 0.0, 1e-4, 0.002, 0.0078, 0.18, 1.0, 4.0, 100.0,
            ] {
                let back = c.decode(c.encode(x));
                assert!(
                    (back - x).abs() <= 1e-12 * x.abs().max(1.0),
                    "{c:?} {x} {back}"
                );
            }
        }
    }

    #[test]
    fn pixl_log_is_the_models_curve_up_to_its_peak() {
        let model = crate::ai::ModelEncoding::Log {
            gain: PIXL_LOG_GAIN,
            peak: PIXL_LOG_PEAK,
        }
        .curve();
        for x in [-8.0f32, -1.0, -0.18, 0.0, 1e-6, 0.01, 0.18, 1.0, 3.5, 8.0] {
            let ours = LogCurve::PixlLog.encode(f64::from(x)) as f32;
            assert_eq!(ours.to_bits(), model.encode(x).to_bits(), "{x}");
        }
        // Past the peak a model clamps; the grade space carries on.
        assert!(LogCurve::PixlLog.encode(64.0) > 1.3);
    }

    #[test]
    fn the_primaries_luminance_is_the_published_one() {
        // ACES TB-2014-004's AP1 → XYZ, row Y.
        let ap1 = LogCurve::AcesCct.luma();
        for (a, b) in ap1
            .iter()
            .zip([0.272_228_716_8, 0.674_081_765_8, 0.053_689_517_4])
        {
            assert!((f64::from(*a) - b).abs() < 1e-6, "{ap1:?}");
        }
        // Blackmagic's DaVinci Wide Gamut → XYZ, row Y.
        let dwg = LogCurve::DavinciIntermediate.luma();
        for (a, b) in dwg.iter().zip([0.274_118_51, 0.873_631_90, -0.147_750_41]) {
            assert!((f64::from(*a) - b).abs() < 1e-6, "{dwg:?}");
        }
    }

    #[test]
    fn white_and_grey_stay_neutral() {
        for c in [LogCurve::AcesCct, LogCurve::DavinciIntermediate] {
            let into = LogMove::new(c, 3, true);
            let mut px = [0.18f32, 0.18, 0.18, 1.0, 1.0, 1.0];
            into.apply(&mut px, 1);
            let grey = c.encode(0.18) as f32;
            let white = c.encode(1.0) as f32;
            for (got, want) in px.iter().zip([grey, grey, grey, white, white, white]) {
                assert!((got - want).abs() < 2e-6, "{c:?} {px:?}");
            }
        }
    }

    #[test]
    fn a_round_trip_comes_back() {
        for c in [
            LogCurve::AcesCct,
            LogCurve::DavinciIntermediate,
            LogCurve::PixlLog,
        ] {
            let into = LogMove::new(c, 3, true);
            let out = LogMove::new(c, 3, false);
            let src = [0.01f32, 0.18, 0.9, 2.0, 0.5, 0.05, 1e-3, 1e-3, 1e-3];
            let mut v = src;
            into.apply(&mut v, 3);
            out.apply(&mut v, 2);
            // Within a few f32 steps of the pixel's largest channel: the
            // matrix mixes the channels, so a small one carries a large
            // one's rounding.
            for (got, want) in v.as_chunks::<3>().0.iter().zip(src.as_chunks::<3>().0) {
                let top = want.iter().fold(0f32, |m, x| m.max(x.abs()));
                for (a, b) in got.iter().zip(want) {
                    assert!((a - b).abs() <= 4e-6 * top, "{c:?} {got:?} {want:?}");
                }
            }
        }
    }
}
