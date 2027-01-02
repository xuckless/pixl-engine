//! The camera makers' log curves, by name
//! ([`ColourSpaceRef::Camera`](super::ColourSpaceRef::Camera)). A curve takes
//! scene reflection `x` (0.18 = 18 % grey; 1.0 = the working space's SDR
//! white) to the value `y` the camera records, in the maker's own primaries,
//! all at D65. `y` is what the maker's document prints: for S-Log3, V-Log,
//! LogC3, LogC4 and Canon Log 3 a ten-bit code over 1023.
//!
//! | curve | document |
//! |---|---|
//! | Apple Log | Apple, *Apple Log Profile White Paper* (2023) |
//! | S-Log3 | Sony, *Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3* |
//! | V-Log | Panasonic, *V-Log/V-Gamut Reference Manual* |
//! | LogC3 | ARRI, *ALEXA Log C Curve: Usage in VFX* (SUP 3.x, linear scene exposure factor) |
//! | LogC4 | ARRI, *ARRI LogC4 Logarithmic Color Space Specification* (2022) |
//! | Canon Log 3 | Canon, *Canon Log Gamma Curves* (v1.2; its `x` is reflection over 0.9) |
//!
//! Each is one [`Shape`]: a logarithm above `cut` and a toe below it, which
//! `common.wgsl`'s `camera_shape` states again for the device. That each
//! inverts is proved in `proofs/pixlrgb/PixlRGB/Camera.lean`; a change here
//! changes it there.

use std::f64::consts::{LN_2, LOG10_2};

use serde::{Deserialize, Serialize};

/// A camera's log curve with its primaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum CameraLog {
    /// Apple Log, Rec.2020 primaries. Below its black (`x` −0.0564) it
    /// records 0.
    AppleLog,
    /// S-Log3 in S-Gamut3.
    SLog3SGamut3,
    /// S-Log3 in S-Gamut3.Cine.
    SLog3SGamut3Cine,
    /// V-Log in V-Gamut.
    VLog,
    /// LogC3 in ALEXA Wide Gamut 3, at the camera's exposure index.
    LogC3 {
        /// The exposure index the footage was recorded at.
        exposure_index: LogC3Ei,
    },
    /// LogC4 in ARRI Wide Gamut 4.
    LogC4,
    /// Canon Log 3 in Cinema Gamut.
    CanonLog3,
}

/// The exposure indices LogC3 states this curve for. Above 1600 the camera
/// bends its highlights by another one, which is not here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LogC3Ei {
    /// EI 160.
    Ei160,
    /// EI 200.
    Ei200,
    /// EI 250.
    Ei250,
    /// EI 320.
    Ei320,
    /// EI 400.
    Ei400,
    /// EI 500.
    Ei500,
    /// EI 640.
    Ei640,
    /// EI 800.
    Ei800,
    /// EI 1000.
    Ei1000,
    /// EI 1280.
    Ei1280,
    /// EI 1600.
    Ei1600,
}

/// LogC3's `[cut, b, c, d, e, f]` per exposure index, in [`LogC3Ei`]'s order;
/// `a` is 5.555556 at every one.
const LOG_C3: [[f64; 6]; 11] = [
    [0.005561, 0.080216, 0.269036, 0.381991, 5.842037, 0.092778],
    [0.006208, 0.076621, 0.266007, 0.382478, 5.776265, 0.092782],
    [0.006871, 0.072941, 0.262978, 0.382966, 5.710494, 0.092786],
    [0.007622, 0.068768, 0.259627, 0.383508, 5.637732, 0.092791],
    [0.008318, 0.064901, 0.256598, 0.383999, 5.571960, 0.092795],
    [0.009031, 0.060939, 0.253569, 0.384493, 5.506188, 0.092800],
    [0.009840, 0.056443, 0.250219, 0.385040, 5.433426, 0.092805],
    [0.010591, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809],
    [0.011361, 0.047996, 0.244161, 0.386036, 5.301883, 0.092814],
    [0.012235, 0.043137, 0.240810, 0.386590, 5.229121, 0.092819],
    [0.013047, 0.038625, 0.237781, 0.387093, 5.163350, 0.092824],
];

/// `y = c · log2(a·x + b) + d` above `cut`, the toe at and below it. A
/// curve printed with `log10` has its `c` times `log10 2` here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Shape {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    cut: f64,
    toe: Toe,
}

/// What a curve does at and below its cut.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Toe {
    /// `y = e·x + f`.
    Line { e: f64, f: f64 },
    /// `y = k·(x − zero)²`, and 0 below `zero`.
    Square { k: f64, zero: f64 },
    /// `y = e·x + f` down to `x = low`, then the logarithm mirrored:
    /// `y = d − c · log2(b − a·x)`.
    LineThenLog { e: f64, f: f64, low: f64, d: f64 },
}

impl Shape {
    /// Scene reflection → the recorded value.
    #[inline]
    pub(crate) fn encode(self, x: f64) -> f64 {
        if x > self.cut {
            return self.c * (self.a * x + self.b).log2() + self.d;
        }
        match self.toe {
            Toe::Line { e, f } => e * x + f,
            Toe::Square { k, zero } => k * (x - zero).max(0.0).powi(2),
            Toe::LineThenLog { e, f, low, d } => {
                if x >= low {
                    e * x + f
                } else {
                    d - self.c * (self.b - self.a * x).log2()
                }
            }
        }
    }

    /// The recorded value → scene reflection.
    #[inline]
    pub(crate) fn decode(self, y: f64) -> f64 {
        let log = || (((y - self.d) / self.c).exp2() - self.b) / self.a;
        match self.toe {
            Toe::Line { e, f } => {
                if y > e * self.cut + f {
                    log()
                } else {
                    (y - f) / e
                }
            }
            Toe::Square { k, zero } => {
                if y > k * (self.cut - zero).powi(2) {
                    log()
                } else {
                    (y.max(0.0) / k).sqrt() + zero
                }
            }
            Toe::LineThenLog { e, f, low, d } => {
                if y > e * self.cut + f {
                    log()
                } else if y >= e * low + f {
                    (y - f) / e
                } else {
                    (self.b - ((d - y) / self.c).exp2()) / self.a
                }
            }
        }
    }
}

impl CameraLog {
    pub(crate) fn shape(self) -> Shape {
        match self {
            CameraLog::AppleLog => Shape {
                a: 1.0,
                b: 0.00964052,
                c: 0.08550479,
                d: 0.69336945,
                cut: 0.01,
                toe: Toe::Square {
                    k: 47.28711236,
                    zero: -0.05641088,
                },
            },
            CameraLog::SLog3SGamut3 | CameraLog::SLog3SGamut3Cine => Shape {
                a: 1.0 / 0.19,
                b: 0.01 / 0.19,
                c: 261.5 / 1023.0 * LOG10_2,
                d: 420.0 / 1023.0,
                cut: 0.01125,
                toe: Toe::Line {
                    e: (171.2102946929 - 95.0) / 0.01125 / 1023.0,
                    f: 95.0 / 1023.0,
                },
            },
            CameraLog::VLog => Shape {
                a: 1.0,
                b: 0.00873,
                c: 0.241514 * LOG10_2,
                d: 0.598206,
                cut: 0.01,
                toe: Toe::Line { e: 5.6, f: 0.125 },
            },
            CameraLog::LogC3 { exposure_index } => {
                let [cut, b, c, d, e, f] = LOG_C3[exposure_index as usize];
                Shape {
                    a: 5.555556,
                    b,
                    c: c * LOG10_2,
                    d,
                    cut,
                    toe: Toe::Line { e, f },
                }
            }
            // y = (log2(a·x + 64) − 6) / 14 · span + black above t, else
            // (x − t) / s.
            CameraLog::LogC4 => {
                let a = (262_144.0 - 16.0) / 117.45;
                let span = (1023.0 - 95.0) / 1023.0;
                let black = 95.0 / 1023.0;
                let low = -14.0 * black / span;
                let s = 7.0 * LN_2 * f64::exp2(7.0 + low) / (a * span);
                let t = ((low + 6.0).exp2() - 64.0) / a;
                Shape {
                    a,
                    b: 64.0,
                    c: span / 14.0,
                    d: black - 6.0 * span / 14.0,
                    cut: t,
                    toe: Toe::Line {
                        e: 1.0 / s,
                        f: -t / s,
                    },
                }
            }
            // The document's `x` is reflection over 0.9.
            CameraLog::CanonLog3 => Shape {
                a: 14.98325 / 0.9,
                b: 1.0,
                c: 0.36726845 * LOG10_2,
                d: 0.12240537,
                cut: 0.014 * 0.9,
                toe: Toe::LineThenLog {
                    e: 1.9754798 / 0.9,
                    f: 0.12512219,
                    low: -0.014 * 0.9,
                    d: 0.12783901,
                },
            },
        }
    }

    /// The row of `common.wgsl`'s `camera_shape` that holds this curve.
    pub(crate) fn row(self) -> u32 {
        match self {
            CameraLog::AppleLog => 0,
            CameraLog::SLog3SGamut3 | CameraLog::SLog3SGamut3Cine => 1,
            CameraLog::VLog => 2,
            CameraLog::LogC4 => 3,
            CameraLog::CanonLog3 => 4,
            CameraLog::LogC3 { exposure_index } => 5 + exposure_index as u32,
        }
    }

    /// The chromaticities of red, green and blue, as the curve's document
    /// states them (Apple's are BT.2020's).
    pub(crate) fn primaries(self) -> [[f64; 2]; 3] {
        match self {
            CameraLog::AppleLog => [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            CameraLog::SLog3SGamut3 => [[0.730, 0.280], [0.140, 0.855], [0.100, -0.050]],
            CameraLog::SLog3SGamut3Cine => [[0.766, 0.275], [0.225, 0.800], [0.089, -0.087]],
            CameraLog::VLog => [[0.730, 0.280], [0.165, 0.840], [0.100, -0.030]],
            CameraLog::LogC3 { .. } => [[0.6840, 0.3130], [0.2210, 0.8480], [0.0861, -0.1020]],
            CameraLog::LogC4 => [[0.7347, 0.2653], [0.1424, 0.8576], [0.0991, -0.0308]],
            CameraLog::CanonLog3 => [[0.740, 0.270], [0.170, 1.140], [0.080, -0.100]],
        }
    }

    /// The curve's and primaries' names, as reports print them.
    pub fn name(self) -> &'static str {
        match self {
            CameraLog::AppleLog => "Apple Log (Rec.2020)",
            CameraLog::SLog3SGamut3 => "S-Log3 (S-Gamut3)",
            CameraLog::SLog3SGamut3Cine => "S-Log3 (S-Gamut3.Cine)",
            CameraLog::VLog => "V-Log (V-Gamut)",
            CameraLog::LogC3 { .. } => "LogC3 (ALEXA Wide Gamut 3)",
            CameraLog::LogC4 => "LogC4 (ARRI Wide Gamut 4)",
            CameraLog::CanonLog3 => "Canon Log 3 (Cinema Gamut)",
        }
    }
}
