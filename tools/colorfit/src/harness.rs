//! The spectral harness (Pass 67): a synthetic sensor built from measured
//! sensitivities, a chart of measured reflectances under a light, what
//! each patch should develop to, the D65-only baseline matrix, and ΔE
//! statistics.
//!
//! **What "should develop to" means here.** A camera white-balanced for
//! the light it shot under, then developed into the output's white, should
//! show each patch as the patch would look under that light to an observer
//! adapted to it: its XYZ under the light (the light's white at `Y = 1`),
//! carried to the output's white by Bradford's adaptation (the DNG SDK's
//! and ICC's choice). [`reference`] is that, and the harness compares the
//! engine's `RawMode::Scene` render with it in CIELab against the output's
//! white, by CIEDE2000.

use crate::matrix::{self, M3};
use crate::spectrum::{LEN, Observer, Spd};

/// The output's white, D65 as PIXL's colour engine states it (xy 0.3127,
/// 0.3290: the white `Scene`'s PixlRGB is built on).
pub const OUTPUT_WHITE: [f64; 2] = [0.3127, 0.3290];

/// PixlRGB's primaries (Pass 78), `Scene`'s output: the chosen candidate
/// ([`crate::pixlrgb::CHOSEN`]), which the tests hold to the engine's own.
pub const WORKING: [[f64; 2]; 3] = [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]];

/// The largest raw sample a chart is exposed to, as a fraction of the
/// DNG's range: room above for nothing to clip.
pub const EXPOSURE: f64 = 0.9;

/// A light the harness measures under.
#[derive(Debug, Clone)]
pub struct Light {
    pub name: String,
    pub spd: Spd,
}

/// The chart: the training reflectances in the file's order, then the
/// perfect reflector, which every render is normalised by.
#[derive(Debug, Clone)]
pub struct Chart {
    pub names: Vec<String>,
    pub reflectances: Vec<Spd>,
}

impl Chart {
    pub fn new(training: Vec<(String, Spd)>) -> Chart {
        let (mut names, mut reflectances): (Vec<_>, Vec<_>) = training.into_iter().unzip();
        names.push("perfect white".into());
        reflectances.push(Spd([1.0; LEN]));
        Chart {
            names,
            reflectances,
        }
    }

    /// The index of the perfect reflector (the last cell).
    pub fn white(&self) -> usize {
        self.reflectances.len() - 1
    }

    /// Whether training patch `i` is held out from fitting: every fifth
    /// (indices 4, 9, …, 189: 38 of the 190), spread over the file's order.
    /// The perfect reflector is neither held out nor a training patch.
    pub fn held_out(&self, i: usize) -> bool {
        i != self.white() && i % 5 == 4
    }

    pub fn training(&self, i: usize) -> bool {
        i != self.white() && !self.held_out(i)
    }
}

/// The camera's raw response to reflectance `r` under `light`:
/// `Σ_λ S_c(λ) L(λ) r(λ)` per channel.
pub fn response(sensitivity: &[Spd; 3], light: &Spd, r: &Spd) -> [f64; 3] {
    let stimulus = light.times(r);
    std::array::from_fn(|c| sensitivity[c].dot(&stimulus))
}

/// A chart as a camera records it under a light.
#[derive(Debug, Clone)]
pub struct Exposure {
    /// Every cell's raw response, scaled so the largest sample of the
    /// chart is [`EXPOSURE`].
    pub raw: Vec<[f64; 3]>,
    /// The camera's neutral: the perfect reflector's response, its largest
    /// channel 1 (DNG's AsShotNeutral).
    pub neutral: [f64; 3],
}

pub fn expose(sensitivity: &[Spd; 3], light: &Spd, chart: &Chart) -> Exposure {
    let raw: Vec<[f64; 3]> = chart
        .reflectances
        .iter()
        .map(|r| response(sensitivity, light, r))
        .collect();
    let peak = raw.iter().flatten().cloned().fold(0.0, f64::max);
    let white = raw[chart.white()];
    let top = white.iter().cloned().fold(0.0, f64::max);
    Exposure {
        raw: raw.iter().map(|v| v.map(|x| x / peak * EXPOSURE)).collect(),
        neutral: white.map(|x| x / top),
    }
}

/// The output white's XYZ, `Y = 1`.
pub fn output_white() -> [f64; 3] {
    matrix::xyz_of_xy(OUTPUT_WHITE[0], OUTPUT_WHITE[1])
}

/// What reflectance `r` should develop to under `light`: its XYZ under the
/// light (the light's white at `Y = 1`), Bradford-adapted from the light's
/// white to [`OUTPUT_WHITE`].
pub fn reference(observer: &Observer, light: &Spd, r: &Spd) -> [f64; 3] {
    let adapt = matrix::bradford(observer.white(light), output_white());
    matrix::apply(&adapt, observer.xyz(light, r))
}

/// The baseline (Pass 67): one colour matrix, fitted under D65 alone, as a
/// camera format's single Adobe matrix is — the "before" of the epic.
///
/// The fit is linear least squares in XYZ with the white held: the 3 × 3
/// `M` from the white-balanced camera (`b = raw / neutral` under `d65`) to
/// [`reference`] under `d65`, over the chart's training patches, each row
/// minimising `Σ (m_r · b − X_r)²` subject to `m_r · (1, 1, 1) = W_r`
/// (Finlayson and Drew's regression, [`crate::fit::regression`]), so the
/// neutral is the output's white exactly.
///
/// Returned as DNG states a colour matrix, XYZ → the camera's own raw
/// space: `diag(neutral) · M⁻¹`. Through the engine's colour-matrix path
/// (rows of `CM · RGB→XYZ` normalised, inverted) a balanced value comes out
/// as `M b`, the fit itself.
pub fn d65_baseline(sensitivity: &[Spd; 3], observer: &Observer, d65: &Spd, chart: &Chart) -> M3 {
    let exposure = expose(sensitivity, d65, chart);
    let n = exposure.neutral;
    let (v, x): (Vec<[f64; 3]>, Vec<[f64; 3]>) = (0..chart.reflectances.len())
        .filter(|&i| chart.training(i))
        .map(|i| {
            let b: [f64; 3] = std::array::from_fn(|c| exposure.raw[i][c] / n[c]);
            (b, reference(observer, d65, &chart.reflectances[i]))
        })
        .unzip();
    let m = crate::fit::regression(&v, &x, output_white());
    let m_inv = matrix::invert(&m).expect("the fit is invertible");
    matrix::mul(&matrix::diag(n), &m_inv)
}

/// ΔE statistics over a set of patches.
#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub count: usize,
    pub mean: f64,
    /// The 95th percentile by nearest rank: the `⌈0.95 n⌉`-th smallest.
    pub p95: f64,
    pub max: f64,
    /// The patch with the largest ΔE.
    pub worst: String,
}

pub fn stats(names: &[&str], delta_e: &[f64]) -> Stats {
    assert_eq!(names.len(), delta_e.len());
    assert!(!delta_e.is_empty());
    let mut sorted = delta_e.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let rank = ((0.95 * n as f64).ceil() as usize).clamp(1, n);
    let worst = (0..n)
        .max_by(|&a, &b| delta_e[a].total_cmp(&delta_e[b]))
        .unwrap_or(0);
    Stats {
        count: n,
        mean: delta_e.iter().sum::<f64>() / n as f64,
        p95: sorted[rank - 1],
        max: sorted[n - 1],
        worst: names[worst].to_string(),
    }
}

/// What the engine's colour-matrix path makes of raw value `raw` under a
/// one-matrix profile `cm` (XYZ → camera) with neutral `neutral`, as XYZ:
/// `CM⁻¹ · diag(CM · W) · diag(1/neutral) · raw`, `W` the output white.
/// `Scene` normalises the rows of `CM · RGB→XYZ` (which puts the
/// white-balanced neutral on the output's white) and inverts; this is that
/// in XYZ, up to the white balance's overall scale, which a render
/// normalised by its white cell does not see. White balancing in the
/// camera's own space, it is Bradford's adaptation exactly when the camera
/// space is Bradford's cone space.
pub fn color_matrix_path(cm: &M3, neutral: [f64; 3], raw: [f64; 3]) -> [f64; 3] {
    let gains = matrix::apply(cm, output_white());
    let balanced: [f64; 3] = std::array::from_fn(|c| raw[c] / neutral[c] * gains[c]);
    matrix::apply(
        &matrix::invert(cm).expect("an invertible colour matrix"),
        balanced,
    )
}

/// Everything the harness measures with, read from the directory
/// `tests/colour/fetch.sh` fills: the observer, the chart, and the eight
/// lights Pass 67 measures under — A, D50, D65, ISO 7589 studio tungsten,
/// LED-B3, LED-B5, F2 and F11, in that order.
#[derive(Debug, Clone)]
pub struct Setup {
    pub observer: Observer,
    pub chart: Chart,
    pub lights: Vec<Light>,
}

impl Setup {
    pub fn load(dir: &std::path::Path) -> Result<Setup, String> {
        use crate::{data, illuminant};
        let file = |name: &str| dir.join(name);
        let observer = data::observer(&file("cmf_1931.json"))?;
        let chart = Chart::new(data::reflectances(&file("training_spectral.json"))?);
        let basis = data::daylight_basis(&file("CIE_illum_Dxx_comp.csv"))?;
        let leds = data::cie_csv(&file("CIE_illum_LEDs.csv"))?;
        let fls = data::cie_csv(&file("CIE_illum_FLs.csv"))?;
        if leds.len() != data::LED_COLUMNS.len() || fls.len() != 27 {
            return Err(format!(
                "{}: {} LED and {} fluorescent columns",
                dir.display(),
                leds.len(),
                fls.len()
            ));
        }
        let led = |name: &str| {
            let i = data::LED_COLUMNS.iter().position(|n| *n == name).unwrap();
            illuminant::at_560(&leds[i])
        };
        let fl = |name: &str| illuminant::at_560(&fls[data::fl_column(name).unwrap()]);
        let light = |name: &str, spd: Spd| Light {
            name: name.into(),
            spd,
        };
        Ok(Setup {
            observer,
            chart,
            lights: vec![
                light("A", illuminant::a()),
                light(
                    "D50",
                    illuminant::daylight(&basis, illuminant::nominal(5000.0)),
                ),
                light(
                    "D65",
                    illuminant::daylight(&basis, illuminant::nominal(6500.0)),
                ),
                light(
                    "ISO 7589 studio tungsten",
                    data::light(&file("iso7589_stutung_380_780_5.json"))?,
                ),
                light("LED-B3", led("LED-B3")),
                light("LED-B5", led("LED-B5")),
                light("F2", fl("F2")),
                light("F11", fl("F11")),
            ],
        })
    }

    /// The light named `name`.
    pub fn light(&self, name: &str) -> Option<&Light> {
        self.lights.iter().find(|l| l.name == name)
    }
}
