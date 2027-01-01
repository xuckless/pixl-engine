//! The spectral harness (Pass 67): how close `RawMode::Scene` comes to the
//! colour a scene had, measured on synthetic sensors built from measured
//! camera sensitivities, under the lights a photograph is taken in.
//!
//! - The maths is checked first: CIEDE2000 against Sharma, Wu and Dalal's
//!   34 test pairs, the lights against the CIE's own chromaticities and its
//!   D65 table, and the whole chain on a camera that sees as the observer
//!   does (sensitivities in Bradford's cone space), which must develop
//!   every patch exactly under every light.
//! - Then the baseline: one colour matrix per camera fitted under D65
//!   alone (`colorfit::harness::d65_baseline`, standing in for the one
//!   Adobe matrix LibRaw has), measured under A, D50, D65, ISO 7589 studio
//!   tungsten, LED-B3, LED-B5, F2 and F11 — the "before" of the colour
//!   epic. LibRaw's own Adobe matrix for the same body is measured beside
//!   it, for information.
//! - Then the fitter (Pass 69, `colorfit::fit`): a camera that sees as a
//!   linear combination of the observer gets its own matrices back; every
//!   body rawtoaces-data measures is fitted under A and D65 (and a third
//!   calibration under fluorescent and LED light where that is needed),
//!   developed through the engine under the eight lights beside LibRaw's
//!   Adobe matrix — today's colour — and judged by the admission bar; and
//!   rawtoaces' own fits of the same cameras are set beside colorfit's.
//!
//! The data is fetched by `tests/colour/fetch.sh` (provenance and licences
//! in `tests/colour/README.md`); a missing file fails, naming the script.

use std::path::PathBuf;
use std::sync::OnceLock;

use colorfit::database::{self, BEHIND_UNDER_LED_B5, REFUSED, WITH_THE_THIRD};
use colorfit::dng::{self, Calibration};
use colorfit::harness::{self, Light, Stats};
use colorfit::matrix::{self, M3};
use colorfit::spectrum::{self, Observer, Spd};
use colorfit::{data, fit, illuminant, lab, libraw};
use pixl_engine::*;

const THREADS: u32 = 6;
/// PixlRGB's primaries, CIE 1931 xy (the published working space).
const PRIMARIES_XY: [[f64; 2]; 3] = [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]];

fn colour(name: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/colour")
        .join(name);
    assert!(
        path.exists(),
        "missing {}: run `sh tests/colour/fetch.sh`",
        path.display()
    );
    path
}

fn raw_file(name: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/raws")
        .join(name);
    assert!(
        path.exists(),
        "missing {}: run `sh tests/raws/fetch.sh`",
        path.display()
    );
    path
}

type World = harness::Setup;

fn world() -> &'static World {
    static WORLD: OnceLock<World> = OnceLock::new();
    WORLD.get_or_init(|| {
        colour("cmf_1931.json");
        World::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/colour")).unwrap()
    })
}

trait Named {
    fn named(&self, name: &str) -> &Light;
}

impl Named for World {
    fn named(&self, name: &str) -> &Light {
        self.light(name)
            .unwrap_or_else(|| panic!("no light {name}"))
    }
}

// ── The maths ───────────────────────────────────────────────────────────────

#[test]
fn delta_e_2000_is_sharma_wu_and_dalal() {
    let text = std::fs::read_to_string(colour("ciede2000testdata.txt")).unwrap();
    let mut pairs = 0;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: Vec<f64> = line
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(v.len(), 7, "{line}");
        let got = lab::delta_e_2000([v[0], v[1], v[2]], [v[3], v[4], v[5]]);
        // The published values are rounded to four decimals.
        assert!(
            (got - v[6]).abs() <= 5e-5,
            "pair {pairs}: {got} against {}",
            v[6]
        );
        // Symmetric, as the formula is.
        let back = lab::delta_e_2000([v[3], v[4], v[5]], [v[0], v[1], v[2]]);
        assert!((back - got).abs() < 1e-12);
        pairs += 1;
    }
    assert_eq!(pairs, 34);
}

#[test]
fn the_lights_are_the_cies() {
    let w = world();
    // The tables as the CIE published them: each column's sum and a sample
    // row, the checks the CIE states in each dataset's own metadata
    // (`…csv_metadata_v2.json`, `datatableInfo.validations`).
    let leds = data::cie_csv(&colour("CIE_illum_LEDs.csv")).unwrap();
    let led_sums = [
        641.70, 637.35, 631.14, 626.54, 655.25, 579.31, 686.37, 849.68, 812.08,
    ];
    for (spd, sum) in leds.iter().zip(led_sums) {
        assert!((spd.0.iter().sum::<f64>() - sum).abs() < 5e-3);
    }
    assert_eq!(leds[2].at(520.0), 11.51); // LED-B3
    assert_eq!(leds[4].at(520.0), 13.38); // LED-B5
    let fls = data::cie_csv(&colour("CIE_illum_FLs.csv")).unwrap();
    let fl_sums = [
        684.33, 594.50, 556.19, 540.17, 664.37, 565.79, 788.90, 789.42, 743.46, 615.56, 594.08,
        566.76,
    ];
    for (spd, sum) in fls.iter().zip(fl_sums) {
        assert!((spd.0.iter().sum::<f64>() - sum).abs() < 5e-3);
    }
    assert_eq!(fls[1].at(445.0), 6.27); // F2
    assert_eq!(fls[10].at(445.0), 6.95); // F11
    let basis = data::daylight_basis(&colour("CIE_illum_Dxx_comp.csv")).unwrap();
    assert_eq!(
        [basis.s0.at(445.0), basis.s1.at(445.0), basis.s2.at(445.0)],
        [119.75, 36.30, -2.75]
    );

    // A, D50 and D65 at the CIE's own chromaticities (CIE 015:2018 table
    // 3.1, five decimals). F2's and F11's (table 10.2) are the CIE's at
    // 1 nm, the 5 nm table interpolated linearly; this grid sums at 5 nm,
    // which moves their mercury lines' share by up to 2e-4 in y, so they
    // and the LEDs are printed, not held.
    let stated: [(&str, [f64; 2]); 3] = [
        ("A", [0.44757, 0.40745]),
        ("D50", [0.34567, 0.35851]),
        ("D65", [0.31272, 0.32903]),
    ];
    for light in &w.lights {
        let got = spectrum::xy(w.observer.white(&light.spd));
        let cct = spectrum::mccamy_cct(got);
        eprintln!(
            "{:>26}: x {:.5} y {:.5}, {cct:.0} K",
            light.name, got[0], got[1]
        );
        if let Some((_, xy)) = stated.iter().find(|(n, _)| *n == light.name) {
            assert!(
                (got[0] - xy[0]).abs() < 5e-5 && (got[1] - xy[1]).abs() < 5e-5,
                "{}: {got:?} against the CIE's {xy:?}",
                light.name
            );
        }
    }
    // D65 from the components is the CIE's own D65 table
    // (`CIE_std_illum_D65.csv`, DOI 10.25039/CIE.DS.hjfjmt59) to 8.5e-4 at
    // every grid wavelength, the components' two decimals; a few samples
    // are held here.
    let d65 = &w.named("D65").spd;
    for (nm, value) in [
        (380.0, 49.9755),
        (400.0, 82.7549),
        (450.0, 117.008),
        (500.0, 109.354),
        (560.0, 100.0),
        (600.0, 90.0062),
        (700.0, 71.6091),
        (780.0, 63.3828),
    ] {
        assert!(
            (d65.at(nm) - value).abs() < 1e-3,
            "D65 at {nm} nm: {} against {value}",
            d65.at(nm)
        );
    }
    // A is Planck's law at 2856 K under today's radiation constant.
    let a = &w.named("A").spd;
    let planck = illuminant::planck(2848.0 * 1.4388 / 1.435);
    for i in 0..spectrum::LEN {
        assert!((a.0[i] - planck.0[i]).abs() / a.0[i] < 1e-12);
    }
}

// ── Developing a chart ──────────────────────────────────────────────────────

fn normalize(mut e: PixlError) -> PixlError {
    if let PixlError::InvalidRequest { field, .. } = &mut e
        && let Some(rest) = field.strip_prefix("nodes[")
        && let Some(end) = rest.find("].")
    {
        let tail = &rest[end + 2..];
        *field = match tail.strip_prefix("mode.") {
            Some(r) => format!("raw.{r}"),
            None => tail.to_string(),
        };
    }
    e
}

fn linear_pixlrgb_icc() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/pixlrgb/PixlRGB-linear.icc");
    std::fs::read(path).unwrap()
}

fn request(raw: Vec<u8>, colour: CameraColour, threads: u32) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(raw),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        // Encode::Pixels states the colour in the report only.
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour: ColourPolicy::Preserve,
        raw: Some(RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Unclipped,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Full,
            colour,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: pixl_engine::SceneDemosaic::Classic,
        }),
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads,
        limits: None,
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
        decode_reduce: None,
    }
}

/// The chart shot by a camera of `sensitivity` under `light`, as a DNG
/// holding `container` (its own calibration), developed by `Scene` under
/// `colour`: every cell's XYZ, normalised so the perfect reflector has
/// `Y = 1`.
fn develop(
    sensitivity: &[Spd; 3],
    light: &Light,
    container: &[Calibration],
    colour: CameraColour,
) -> Vec<[f64; 3]> {
    develop_on(sensitivity, light, container, colour, THREADS)
}

/// [`develop`] on `threads`.
fn develop_on(
    sensitivity: &[Spd; 3],
    light: &Light,
    container: &[Calibration],
    colour: CameraColour,
    threads: u32,
) -> Vec<[f64; 3]> {
    develop_as(
        &dng::ChartCamera::harness(),
        sensitivity,
        light,
        container,
        colour,
        threads,
    )
    .unwrap()
}

/// [`develop_on`] with a chart that names `camera` and stores its samples
/// at its levels; the engine's refusal as it is.
fn develop_as(
    camera: &dng::ChartCamera,
    sensitivity: &[Spd; 3],
    light: &Light,
    container: &[Calibration],
    colour: CameraColour,
    threads: u32,
) -> Result<Vec<[f64; 3]>, PixlError> {
    let w = world();
    let exposure = harness::expose(sensitivity, &light.spd, &w.chart);
    let raw = dng::chart_of(camera, &exposure.raw, exposure.neutral, container);
    let mut req = request(raw, colour, threads);
    req.pixel.depth = Some(Depth::F32);
    req.colour = ColourPolicy::Assign {
        to: ColourSpaceRef::Icc(linear_pixlrgb_icc()),
    };
    let report = convert(req).map_err(normalize)?;
    let cells = w.chart.reflectances.len();
    let (width, height) = dng::size(cells);
    let bytes = match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
    };
    assert_eq!(bytes.len(), width * height * 3 * 4);
    let samples: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let to_xyz = matrix::rgb_to_xyz(harness::WORKING, harness::OUTPUT_WHITE);
    let mut xyz: Vec<[f64; 3]> = (0..cells)
        .map(|i| {
            let (x0, y0) = dng::measured_at(i, cells);
            let mut sum = [0.0; 3];
            for y in y0..y0 + dng::MEASURED {
                for x in x0..x0 + dng::MEASURED {
                    for (c, s) in sum.iter_mut().enumerate() {
                        *s += f64::from(samples[(y * width + x) * 3 + c]);
                    }
                }
            }
            let n = (dng::MEASURED * dng::MEASURED) as f64;
            matrix::apply(&to_xyz, sum.map(|s| s / n))
        })
        .collect();
    let white = xyz[w.chart.white()][1];
    for v in &mut xyz {
        *v = v.map(|c| c / white);
    }
    Ok(xyz)
}

/// ΔE2000 of every cell against what it should develop to under `light`.
fn delta_e(light: &Light, xyz: &[[f64; 3]]) -> Vec<f64> {
    let w = world();
    let white = harness::output_white();
    w.chart
        .reflectances
        .iter()
        .zip(xyz)
        .map(|(r, got)| {
            let want = harness::reference(&w.observer, &light.spd, r);
            lab::delta_e_2000(lab::lab(want, white), lab::lab(*got, white))
        })
        .collect()
}

/// Statistics over the held-out patches.
fn held_out(errors: &[f64]) -> Stats {
    let w = world();
    let (names, values): (Vec<&str>, Vec<f64>) = (0..errors.len())
        .filter(|&i| w.chart.held_out(i))
        .map(|i| (w.chart.names[i].as_str(), errors[i]))
        .unzip();
    harness::stats(&names, &values)
}

fn d65_calibration(cm: M3) -> Calibration {
    Calibration {
        light: 21,
        color_matrix: cm,
        forward_matrix: None,
    }
}

/// The largest ΔE2000 between the engine's render and the closed form of
/// its colour-matrix path (`harness::color_matrix_path`) on the values the
/// DNG states — the 16-bit samples, the neutral and the matrix to 10⁻⁶ —
/// so that what the harness measures is the matrix, not the harness.
fn engine_against_its_closed_form(
    sensitivity: &[Spd; 3],
    light: &Light,
    cm: &M3,
    xyz: &[[f64; 3]],
) -> f64 {
    let w = world();
    let exposure = harness::expose(sensitivity, &light.spd, &w.chart);
    let cm = cm.map(|row| row.map(dng::stored_rational));
    let neutral = exposure.neutral.map(dng::stored_rational);
    let predicted: Vec<[f64; 3]> = exposure
        .raw
        .iter()
        .map(|v| harness::color_matrix_path(&cm, neutral, v.map(dng::stored_sample)))
        .collect();
    let scale = predicted[w.chart.white()][1];
    let white = harness::output_white();
    xyz.iter()
        .zip(&predicted)
        .map(|(got, want)| {
            let want = want.map(|c| c / scale);
            lab::delta_e_2000(lab::lab(want, white), lab::lab(*got, white))
        })
        .fold(0.0, f64::max)
}

/// A camera that sees as the observer does: its sensitivities are the CIE
/// 1931 functions in Bradford's cone space, so its colour matrix is
/// Bradford's, and white balancing in its space is Bradford's adaptation.
/// The reference is exactly what such a camera develops to under any light
/// (the closed form, to 1e-9), and the engine is that closed form on the
/// DNG's stated values (to 1e-3); between the two lies the DNG's 16-bit
/// rounding, which this measures (at most 0.03, a dark patch's blue under
/// a warm light).
#[test]
fn a_camera_that_sees_as_the_observer_develops_every_patch_exactly() {
    let w = world();
    let o = &w.observer;
    let b = matrix::BRADFORD;
    let sensitivity: [Spd; 3] = std::array::from_fn(|c| {
        Spd(std::array::from_fn(|i| {
            b[c][0] * o.x.0[i] + b[c][1] * o.y.0[i] + b[c][2] * o.z.0[i]
        }))
    });
    let white = harness::output_white();
    for light in &w.lights {
        let exposure = harness::expose(&sensitivity, &light.spd, &w.chart);
        let scale =
            harness::color_matrix_path(&b, exposure.neutral, exposure.raw[w.chart.white()])[1];
        let exact = w
            .chart
            .reflectances
            .iter()
            .zip(&exposure.raw)
            .map(|(r, &v)| {
                let got = harness::color_matrix_path(&b, exposure.neutral, v).map(|c| c / scale);
                let want = harness::reference(&w.observer, &light.spd, r);
                lab::delta_e_2000(lab::lab(want, white), lab::lab(got, white))
            })
            .fold(0.0, f64::max);
        let xyz = develop(
            &sensitivity,
            light,
            &[d65_calibration(b)],
            CameraColour::Container,
        );
        let engine = engine_against_its_closed_form(&sensitivity, light, &b, &xyz);
        let rounded = delta_e(light, &xyz).into_iter().fold(0.0, f64::max);
        eprintln!(
            "{:>26}: the closed form {exact:.1e} from the reference, the engine {engine:.1e} from \
             the closed form, {rounded:.4} from the reference",
            light.name
        );
        assert!(
            exact < 1e-9,
            "{}: the closed form is {exact} off",
            light.name
        );
        assert!(engine < 1e-3, "{}: the engine is {engine} off", light.name);
        assert!(rounded < 0.05, "{}: {rounded} through 16 bits", light.name);
    }
}

// ── The baseline ────────────────────────────────────────────────────────────

/// The four bodies rawtoaces-data measured that `tests/raws` holds a file
/// of: their spectral data, and the RAW whose LibRaw matrix is measured
/// beside the fit.
const CAMERAS: [(&str, &str); 4] = [
    ("Canon_EOS_R5_380_780_5.json", "canon_r5.CR3"),
    ("Canon_EOS_R6m2_380_780_5.json", "canon_r6m2.CR3"),
    ("Sony_ILCE-7M4_380_780_5.json", "sony_a7m4.ARW"),
    ("Sony_ILCE-7RM4_380_780_5.json", "sony_a7r4.ARW"),
];

/// Every camera's D65-only baseline under every light, held-out ΔE2000
/// (mean, p95, max), and LibRaw's own Adobe matrix beside it. The engine
/// is held to the closed form of its colour-matrix path on every patch,
/// so what is measured is the matrix, not the harness.
#[test]
fn the_d65_baseline_under_every_light() {
    let w = world();
    let d65 = w.named("D65");
    let mut table = String::new();
    for (spectra, raw) in CAMERAS {
        let camera = data::camera(&colour(spectra)).unwrap();
        let cm = harness::d65_baseline(&camera.sensitivity, &w.observer, &d65.spd, &w.chart);
        let adobe = probe(Source::Path(raw_file(raw).to_string_lossy().into_owned()))
            .unwrap()
            .camera_profile
            .unwrap();
        assert_eq!(adobe.illuminants.len(), 1, "{raw}: one Adobe matrix");
        for light in &w.lights {
            let xyz = develop(
                &camera.sensitivity,
                light,
                &[d65_calibration(cm)],
                CameraColour::Container,
            );
            let engine = engine_against_its_closed_form(&camera.sensitivity, light, &cm, &xyz);
            assert!(
                engine < 1e-3,
                "{} under {}: the engine is {engine} from its colour-matrix path",
                camera.model,
                light.name
            );
            let fit = held_out(&delta_e(light, &xyz));
            // The finding: one matrix fitted under D65 holds Pass 69's bar
            // there (mean ΔE2000 ≤ 2; its p95 is 3.5–4.0) and misses it
            // under tungsten by far.
            match light.name.as_str() {
                "D65" => assert!(fit.mean < 2.0, "{}: {fit:?}", camera.model),
                "A" | "ISO 7589 studio tungsten" => {
                    assert!(fit.mean > 3.0 && fit.p95 > 5.0, "{}: {fit:?}", camera.model)
                }
                _ => {}
            }
            let adobe_xyz = develop(
                &camera.sensitivity,
                light,
                &[d65_calibration(cm)],
                CameraColour::Stated(adobe.clone()),
            );
            let libraw = held_out(&delta_e(light, &adobe_xyz));
            table += &format!(
                "| {} {} | {} | {:.2} | {:.2} | {:.2} ({}) | {:.2} | {:.2} | {:.2} |\n",
                camera.make,
                camera.model,
                light.name,
                fit.mean,
                fit.p95,
                fit.max,
                fit.worst,
                libraw.mean,
                libraw.p95,
                libraw.max,
            );
        }
    }
    eprintln!(
        "| Camera | Light | D65 fit mean | p95 | max (patch) | LibRaw's matrix mean | p95 | max |\n\
         |---|---|---|---|---|---|---|---|\n{table}"
    );
}

// ── The fitter (Pass 69) ────────────────────────────────────────────────────

/// The chart's training patches.
fn training_patches() -> Vec<usize> {
    let w = world();
    (0..w.chart.reflectances.len())
        .filter(|&i| w.chart.training(i))
        .collect()
}

/// The 3 × 3 `K` whose `K · x̄ȳz̄(λ)` is closest to `sensitivity` in least
/// squares over the grid: `K = (Σ S x̄ᵀ)(Σ x̄ x̄ᵀ)⁻¹`.
fn projection(sensitivity: &[Spd; 3], o: &Observer) -> M3 {
    let cmf = |i: usize| [o.x.0[i], o.y.0[i], o.z.0[i]];
    let mut g = [[0.0; 3]; 3];
    let mut s = [[0.0; 3]; 3];
    for i in 0..spectrum::LEN {
        let x = cmf(i);
        for r in 0..3 {
            for c in 0..3 {
                g[r][c] += x[r] * x[c];
                s[r][c] += sensitivity[r].0[i] * x[c];
            }
        }
    }
    matrix::mul(&s, &matrix::invert(&g).unwrap())
}

fn largest_difference(a: &M3, b: &M3) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The exact case: a camera whose sensitivities are a linear combination
/// of the CIE functions, `S = K · x̄ȳz̄` (here the R5's own sensitivities
/// projected onto them), sees colour exactly, so the fit must return its
/// matrices exactly — the ForwardMatrix `φ(Bradford, w, D50) · K⁻¹ ·
/// diag(C_w) / Y_w` (`C_w` the camera's response to the light, `Y_w` the
/// light's) and the ColorMatrix `K` itself, scaled so the light's white is
/// the neutral — under A, D50 and D65; and the minimiser must find them
/// again from a start well away.
#[test]
fn the_fitter_gives_a_colorimetric_camera_its_own_matrices() {
    let w = world();
    let r5 = data::camera(&colour("Canon_EOS_R5_380_780_5.json")).unwrap();
    let k = projection(&r5.sensitivity, &w.observer);
    let o = &w.observer;
    let sensitivity: [Spd; 3] = std::array::from_fn(|c| {
        Spd(std::array::from_fn(|i| {
            k[c][0] * o.x.0[i] + k[c][1] * o.y.0[i] + k[c][2] * o.z.0[i]
        }))
    });
    let patches = training_patches();
    for name in ["A", "D50", "D65"] {
        let light = w.named(name);
        let training = fit::Training::new(&sensitivity, o, &light.spd, &w.chart, &patches);
        let calibration = fit::calibrate(&training);
        let tristimulus = o.tristimulus(&light.spd);
        let camera_white = matrix::apply(&k, tristimulus);
        let top = camera_white.iter().cloned().fold(0.0, f64::max);
        let forward = matrix::mul(
            &matrix::bradford(training.white, fit::d50()),
            &matrix::mul(
                &matrix::invert(&k).unwrap(),
                &matrix::diag(camera_white.map(|v| v / tristimulus[1])),
            ),
        );
        let colour = k.map(|row| row.map(|v| v * tristimulus[1] / top));
        let forward_off = largest_difference(&calibration.forward_matrix, &forward);
        let color_off = largest_difference(&calibration.color_matrix, &colour);
        // From a start well away: every free parameter 0.05 off.
        let wrong = forward.map(|row| [row[0] + 0.05, row[1] - 0.05, row[2]]);
        let wrong = std::array::from_fn(|r| {
            let d50 = fit::d50();
            [wrong[r][0], wrong[r][1], d50[r] - wrong[r][0] - wrong[r][1]]
        });
        let again = fit::minimise(&wrong, &training.balanced, &training.targets, fit::d50());
        let again_off = largest_difference(&again.matrix, &forward);
        eprintln!(
            "{name:>4}: regression mean {:.1e}, forward {forward_off:.1e} and colour {color_off:.1e} \
             from the exact matrices ({} evaluations, {} runs); from 0.05 away {again_off:.1e} \
             ({} evaluations, {} runs, mean {:.1e})",
            calibration.regression_mean,
            calibration.fitted.evaluations,
            calibration.fitted.runs,
            again.evaluations,
            again.runs,
            again.mean,
        );
        assert!(forward_off < 1e-9, "{name}: forward {forward_off}");
        assert!(color_off < 1e-9, "{name}: colour {color_off}");
        assert!(again_off < 1e-9, "{name}: from a wrong start {again_off}");
    }
}

/// LibRaw's table, as the vendored source states it.
fn libraw_table() -> &'static [libraw::Entry] {
    static TABLE: OnceLock<Vec<libraw::Entry>> = OnceLock::new();
    TABLE.get_or_init(|| {
        libraw::table(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("libraw-src/LibRaw/src/tables/colordata.cpp"),
        )
        .unwrap()
    })
}

/// The table read from the source is what LibRaw itself develops with:
/// for every fixture of a body rawtoaces-data measures (and the GFX100S,
/// which shares the GFX 100's entry, and the Digital Rebel XT, whose
/// Rebel name LibRaw turns into `EOS 350D`), `probe`'s profile is the
/// table's matrix.
#[test]
fn libraws_table_is_what_libraw_develops_with() {
    let table = libraw_table();
    assert!(table.len() > 700, "{} entries", table.len());
    for (raw, maker, model) in [
        ("canon_r5.CR3", "Canon", "EOS R5"),
        ("canon_r6m2.CR3", "Canon", "EOS R6 Mark II"),
        ("sony_a7m4.ARW", "Sony", "ILCE-7M4"),
        ("sony_a7r4.ARW", "Sony", "ILCE-7RM4"),
        ("fujifilm_gfx100s.RAF", "Fujifilm", "GFX 100S"),
        ("canon_350d_portrait.CR2", "Canon", "EOS 350D"),
    ] {
        let profile = probe(Source::Path(raw_file(raw).to_string_lossy().into_owned()))
            .unwrap()
            .camera_profile
            .unwrap();
        assert_eq!(profile.illuminants.len(), 1, "{raw}");
        let (index, m) = libraw::adobe_matrix(table, maker, model).unwrap();
        let off = largest_difference(&profile.illuminants[0].color_matrix, &m);
        eprintln!(
            "{raw}: entry {index} ({:?}), {off:.1e}",
            table[index].prefix
        );
        assert!(off < 1e-7, "{raw}: {off}");
    }
    // Every body's name finds its entry, and each entry is the body's own
    // or one LibRaw states the body shares.
    for body in libraw::BODIES {
        let Some((maker, model)) = body.libraw else {
            continue;
        };
        let (index, _) = libraw::adobe_matrix(table, maker, model)
            .unwrap_or_else(|| panic!("{}: no matrix for {maker} {model}", body.file));
        let prefix = &table[index].prefix;
        let shared = [
            ("D800E", "D800"),
            ("ILCE-7SM2", "ILCE-7S"),
            ("DSC-RX100M4", "DSC-RX100M"),
        ];
        assert!(
            prefix == model || shared.contains(&(model, prefix.as_str())),
            "{}: {model} found {prefix}",
            body.file
        );
    }
}

/// A fitted calibration as the chart DNG states it, under DNG light code
/// `light`.
fn stated(light: u16, c: &fit::Calibration) -> Calibration {
    Calibration {
        light,
        color_matrix: c.color_matrix,
        forward_matrix: Some(c.forward_matrix),
    }
}

/// DNG's CoolWhiteFluorescent, 4150 K: the light the third calibration
/// ([`fit::third`]) is stated under.
const THIRD: (u16, f64) = (14, 4150.0);

/// How far a body may trail today's colour under LED-B5 alone, on the
/// held-out mean, and still be admitted.
const LED_B5_ALLOWANCE: f64 = 0.6;

const LED_AND_FLUORESCENT: [&str; 4] = ["LED-B3", "LED-B5", "F2", "F11"];

fn light_index(name: &str) -> usize {
    world().lights.iter().position(|l| l.name == name).unwrap()
}

/// One profile measured under every light: held-out statistics in the
/// order of `world().lights`, and the largest ΔE2000 between the engine
/// and the closed form of the path it took.
struct Run {
    stats: Vec<Stats>,
    /// Per light, the chart's patches the master's guard counts as no
    /// colour (Pass 78): what it would leave as the camera gave them.
    outside: Vec<Vec<(usize, f64)>>,
    /// Per light, how many patches have a channel below zero in linear
    /// Rec.2020 and in linear PixlRGB (Pass 78).
    negative: Vec<[usize; 2]>,
}

/// Below zero in a channel, past the render's `f32` rounding.
const NEGATIVE: f64 = -1e-6;

/// How many patches of a render (XYZ, the reflector left out) have a
/// channel below zero in linear Rec.2020, and in linear PixlRGB.
fn negatives(xyz: &[[f64; 3]]) -> [usize; 2] {
    let white = world().chart.white();
    [REC2020, harness::WORKING].map(|primaries| {
        let from = matrix::invert(&matrix::rgb_to_xyz(primaries, harness::OUTPUT_WHITE)).unwrap();
        xyz.iter()
            .enumerate()
            .filter(|&(i, v)| i != white && matrix::apply(&from, *v).iter().any(|&c| c < NEGATIVE))
            .count()
    })
}

/// Rec.2020's primaries, what the working space was before Pass 78.
const REC2020: [[f64; 2]; 3] = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];

/// The camera's render of each 5 nm band of a flat spectrum under one
/// calibration (white-balanced by its neutral, its forward matrix to XYZ
/// D50, Bradford to D65), where the band has any response: how many there
/// are, and how many have a channel below zero in linear Rec.2020 and in
/// linear PixlRGB. A 3 × 3 places most single wavelengths outside the
/// visible range, so this is the limit of the matrix, not of a space.
fn bands_negative(sensitivity: &[Spd; 3], c: &fit::Calibration) -> [usize; 3] {
    let xyz_of = |xy: [f64; 2]| [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]];
    let to_d65 = matrix::bradford(fit::d50(), xyz_of(harness::OUTPUT_WHITE));
    let bands: Vec<[f64; 3]> = (0..spectrum::LEN)
        .map(|i| {
            let raw: [f64; 3] = std::array::from_fn(|k| sensitivity[k].0[i] / c.neutral[k]);
            matrix::apply(&to_d65, matrix::apply(&c.forward_matrix, raw))
        })
        .filter(|v| v.iter().map(|c| c.abs()).sum::<f64>() > 1e-9)
        .collect();
    let [rec2020, pixlrgb] = [REC2020, harness::WORKING].map(|primaries| {
        let from = matrix::invert(&matrix::rgb_to_xyz(primaries, harness::OUTPUT_WHITE)).unwrap();
        bands
            .iter()
            .filter(|v| {
                let size: f64 = v.iter().map(|c| c.abs()).sum();
                matrix::apply(&from, **v).iter().any(|&c| c < -1e-9 * size)
            })
            .count()
    });
    [bands.len(), rec2020, pixlrgb]
}

fn visible_range() -> &'static [[f64; 2]] {
    static RANGE: OnceLock<Vec<[f64; 2]>> = OnceLock::new();
    RANGE.get_or_init(|| {
        let dir = colour("cmf_1931.json").parent().unwrap().to_path_buf();
        colorfit::pixlrgb::guard_range(&dir).unwrap()
    })
}

/// The published guard's definition of a colour, from its visible range.
fn is_colour(rgb: &[f32; 3]) -> bool {
    if rgb.iter().all(|&c| c == 0.0) {
        return true;
    }
    let to_xyz = matrix::rgb_to_xyz(PRIMARIES_XY, [0.3127, 0.3290]);
    let xyz = matrix::apply(&to_xyz, rgb.map(f64::from));
    let s = xyz[0] + xyz[1] + xyz[2];
    if xyz[1] <= 0.0 || s <= 0.0 {
        return false;
    }
    let p = [xyz[0] / s, xyz[1] / s];
    let range = visible_range();
    let n = range.len();
    (0..n).all(|i| {
        let (a, b) = (range[i], range[(i + 1) % n]);
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / len >= -1e-5
    })
}

/// The patches of a render (XYZ, the reflector's Y at 1) the master's guard
/// does not count as colours, the reflector left out: each moved back into
/// the working space as the engine's `f32`.
fn not_colours(xyz: &[[f64; 3]]) -> Vec<(usize, f64)> {
    let from =
        matrix::invert(&matrix::rgb_to_xyz(harness::WORKING, harness::OUTPUT_WHITE)).unwrap();
    let white = world().chart.white();
    let range = visible_range();
    // How far outside the range a chromaticity lies, in xy.
    let outside = |p: [f64; 2]| {
        (0..range.len())
            .map(|i| {
                let (a, b) = (range[i], range[(i + 1) % range.len()]);
                let len = (b[0] - a[0]).hypot(b[1] - a[1]);
                -((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / len
            })
            .fold(f64::MIN, f64::max)
    };
    xyz.iter()
        .enumerate()
        .filter(|&(i, v)| {
            let rgb = matrix::apply(&from, *v).map(|c| c as f32);
            i != white && !is_colour(&rgb)
        })
        .map(|(i, v)| {
            let s = v[0] + v[1] + v[2];
            (i, outside([v[0] / s, v[1] / s]))
        })
        .collect()
}

/// A PIXL profile (forward matrices) developed through the engine.
fn run_pixl(sensitivity: &[Spd; 3], calibrations: &[Calibration]) -> Run {
    let mut outside = Vec::new();
    let mut negative = Vec::new();
    let stats = world()
        .lights
        .iter()
        .map(|light| {
            let xyz = develop_on(sensitivity, light, calibrations, CameraColour::Container, 1);
            outside.push(not_colours(&xyz));
            negative.push(negatives(&xyz));
            held_out(&delta_e(light, &xyz))
        })
        .collect();
    Run {
        stats,
        outside,
        negative,
    }
}

/// LibRaw's Adobe matrix, stated, developed through the engine.
fn run_adobe(sensitivity: &[Spd; 3], cm: M3) -> Run {
    let profile = CameraProfile {
        illuminants: vec![ProfileIlluminant {
            light: ProfileLight::D65,
            color_matrix: cm,
            camera_calibration: None,
            forward_matrix: None,
        }],
        analog_balance: None,
    };
    let mut engine: f64 = 0.0;
    let stats = world()
        .lights
        .iter()
        .map(|light| {
            let xyz = develop_on(
                sensitivity,
                light,
                &[d65_calibration(cm)],
                CameraColour::Stated(profile.clone()),
                1,
            );
            engine = engine.max(engine_against_its_closed_form(
                sensitivity,
                light,
                &cm,
                &xyz,
            ));
            held_out(&delta_e(light, &xyz))
        })
        .collect();
    assert!(
        engine < 1e-3,
        "the colour-matrix path is {engine} off its closed form"
    );
    Run {
        stats,
        outside: Vec::new(),
        negative: Vec::new(),
    }
}

/// What the sweep measured for one body.
struct Measured {
    body: libraw::Body,
    name: String,
    /// The A, D65 and D50 calibrations, and the third (fluorescent and LED).
    fits: [fit::Calibration; 4],
    /// The A + D65 profile.
    two: Vec<Stats>,
    /// A + third + D65, measured when A + D65 trails today's colour only
    /// under LED or fluorescent light.
    three: Option<Vec<Stats>>,
    /// LibRaw's Adobe matrix, where it has one: today's colour.
    adobe: Option<Vec<Stats>>,
    /// Under D50, the D50 calibration alone, for checking the
    /// interpolation between A and D65.
    d50_alone: Stats,
    /// Per light, the patches the master's guard counts as no colour in the
    /// profile the database would hold, with how far outside they lie (xy).
    outside: Vec<Vec<(usize, f64)>>,
    /// Per light, the patches below zero in Rec.2020 and in PixlRGB.
    negative: Vec<[usize; 2]>,
    /// The single wavelengths under the A and D65 calibrations: how many,
    /// and how many below zero in Rec.2020 and in PixlRGB.
    bands: [[usize; 3]; 2],
}

/// Whether a body enters the database, and on what terms.
#[derive(Debug, Clone, PartialEq)]
enum Verdict {
    /// `third`: with the third calibration; `led_b5`: trailing today's
    /// colour under LED-B5 by that much, within [`LED_B5_ALLOWANCE`].
    Admitted { third: bool, led_b5: Option<f64> },
    /// Each reason the bar or the baseline was missed.
    Refused(Vec<String>),
}

impl Measured {
    /// The profile the database would hold.
    fn profile(&self) -> &[Stats] {
        self.three.as_deref().unwrap_or(&self.two)
    }

    /// The lights under which `stats` trails today's colour on the held-out
    /// mean, with how far.
    fn behind(&self, stats: &[Stats]) -> Vec<(&'static str, f64)> {
        let Some(adobe) = &self.adobe else {
            return Vec::new();
        };
        world()
            .lights
            .iter()
            .enumerate()
            .filter(|&(i, _)| stats[i].mean >= adobe[i].mean)
            .map(|(i, l)| {
                let name: &'static str = Box::leak(l.name.clone().into_boxed_str());
                (name, stats[i].mean - adobe[i].mean)
            })
            .collect()
    }

    /// The bar: held-out mean ≤ 2 under A and D65,
    /// p95 ≤ 4 under D65; and never behind today's colour on the held-out
    /// mean under any light, but for LED-B5 within [`LED_B5_ALLOWANCE`].
    /// A body with no Adobe matrix has no "today" and is held to the bar.
    fn verdict(&self) -> Verdict {
        let s = self.profile();
        let (a, d65) = (&s[light_index("A")], &s[light_index("D65")]);
        let mut misses = Vec::new();
        if a.mean > 2.0 {
            misses.push(format!("A mean {:.2}", a.mean));
        }
        if d65.mean > 2.0 {
            misses.push(format!("D65 mean {:.2}", d65.mean));
        }
        if d65.p95 > 4.0 {
            misses.push(format!("D65 p95 {:.2}", d65.p95));
        }
        let mut led_b5 = None;
        for (light, trail) in self.behind(s) {
            if light == "LED-B5" && trail <= LED_B5_ALLOWANCE {
                led_b5 = Some(trail);
            } else {
                misses.push(format!("behind Adobe under {light} by {trail:.2}"));
            }
        }
        if misses.is_empty() {
            Verdict::Admitted {
                third: self.three.is_some(),
                led_b5,
            }
        } else {
            Verdict::Refused(misses)
        }
    }
}

fn measure(body: libraw::Body) -> Measured {
    let w = world();
    let camera = data::camera(&colour(body.file)).unwrap();
    let s = &camera.sensitivity;
    let patches = training_patches();
    let [a, d65, d50] = ["A", "D65", "D50"].map(|name| {
        fit::calibrate(&fit::Training::new(
            s,
            &w.observer,
            &w.named(name).spd,
            &w.chart,
            &patches,
        ))
    });
    let third = fit::third(s, w, &patches).unwrap();
    let two = run_pixl(s, &[stated(17, &a), stated(21, &d65)]);
    let adobe = body
        .libraw
        .and_then(|(maker, model)| libraw::adobe_matrix(libraw_table(), maker, model))
        .map(|(_, cm)| run_adobe(s, cm));
    let d50_alone = {
        let light = w.named("D50");
        let xyz = develop_on(s, light, &[stated(23, &d50)], CameraColour::Container, 1);
        held_out(&delta_e(light, &xyz))
    };
    let bands = [bands_negative(s, &a), bands_negative(s, &d65)];
    let mut measured = Measured {
        body,
        name: format!("{} {}", camera.make, camera.model),
        fits: [a, d65, d50, third],
        two: two.stats,
        three: None,
        adobe: adobe.map(|r| r.stats),
        d50_alone,
        outside: two.outside,
        negative: two.negative,
        bands,
    };
    let behind = measured.behind(&measured.two);
    if !behind.is_empty()
        && behind
            .iter()
            .all(|(light, _)| LED_AND_FLUORESCENT.contains(light))
    {
        let [a, d65, _, third] = &measured.fits;
        let three = run_pixl(s, &[stated(17, a), stated(THIRD.0, third), stated(21, d65)]);
        measured.three = Some(three.stats);
        measured.outside = three.outside;
        measured.negative = three.negative;
    }
    measured
}

/// Every body rawtoaces-data measures, fitted under A and D65 (and the
/// third calibration where the A + D65 profile trails today's colour only
/// under LED or fluorescent light), developed through the engine under
/// every light beside LibRaw's Adobe matrix, and judged by the admission bar.
#[test]
fn every_body_fitted_under_a_and_d65() {
    let w = world();
    let bodies: Vec<libraw::Body> = libraw::BODIES.to_vec();
    let mut measured: Vec<Measured> = std::thread::scope(|s| {
        let chunks: Vec<_> = bodies
            .chunks(bodies.len().div_ceil(THREADS as usize))
            .map(|chunk| s.spawn(move || chunk.iter().map(|b| measure(*b)).collect::<Vec<_>>()))
            .collect();
        chunks.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    measured.sort_by(|a, b| a.body.file.cmp(b.body.file));

    let names: Vec<&str> = w.lights.iter().map(|l| l.name.as_str()).collect();
    let mut table = format!("| Camera | {} | D50 alone | Verdict |\n", names.join(" | "));
    for m in &measured {
        let s = m.profile();
        let cells: Vec<String> = (0..w.lights.len())
            .map(|i| match &m.adobe {
                Some(a) => format!("{:.2} / {:.2} ({:.2})", s[i].mean, s[i].p95, a[i].mean),
                None => format!("{:.2} / {:.2}", s[i].mean, s[i].p95),
            })
            .collect();
        table += &format!(
            "| {} | {} | {:.2} | {:?} |\n",
            m.name,
            cells.join(" | "),
            m.d50_alone.mean,
            m.verdict(),
        );
    }
    eprintln!("Held-out ΔE2000 mean / p95 (Adobe's mean):\n{table}");

    // The master's guard (Pass 78) leaves alone what is not a colour when a
    // step begins; it moves only what a step pushes out. What it counts as
    // no colour in each body's render, per light (measured 2026-10-03): under
    // D65 nothing; under D50 patch 64 on 15 bodies (at most 5.0e-3 outside
    // in xy); under A and studio tungsten patch 64 on all 52 (1.8e-2); under
    // LED and fluorescent light patch 64 and a few beside it (3.6e-2). A
    // 3 × 3 cannot place that surface inside the locus away from daylight.
    let mut guard = format!("| Camera | {} |\n", names.join(" | "));
    for m in &measured {
        let cells: Vec<String> = m
            .outside
            .iter()
            .map(|o| {
                if o.is_empty() {
                    "–".to_string()
                } else {
                    o.iter()
                        .map(|(i, d)| format!("{} ({d:.1e})", i + 1))
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            })
            .collect();
        guard += &format!("| {} | {} |\n", m.name, cells.join(" | "));
    }
    eprintln!(
        "Patches the guard counts as no colour, numbered from 1, with how far outside the \
         visible range they lie in xy (the reflector left out):\n{guard}"
    );
    for (l, name) in names.iter().enumerate() {
        let all: Vec<f64> = measured
            .iter()
            .flat_map(|m| m.outside[l].iter().map(|o| o.1))
            .collect();
        let bodies = measured.iter().filter(|m| !m.outside[l].is_empty()).count();
        eprintln!(
            "{name}: {bodies} bodies, {} patches, the farthest {:.2e}",
            all.len(),
            all.iter().cloned().fold(0.0, f64::max)
        );
    }
    // A camera's colours outside Rec.2020 stay positive in PixlRGB (Pass
    // 78): per light, the patches below zero in either space, summed over
    // the bodies; then the single wavelengths.
    for (l, name) in names.iter().enumerate() {
        let [rec2020, pixlrgb] = measured.iter().fold([0, 0], |t, m| {
            [t[0] + m.negative[l][0], t[1] + m.negative[l][1]]
        });
        let outside: usize = measured.iter().map(|m| m.outside[l].len()).sum();
        eprintln!(
            "{name}: patches below zero, over the {} bodies: Rec.2020 {rec2020}, PixlRGB {pixlrgb} \
             (outside the visible range: {outside})",
            measured.len()
        );
        assert!(pixlrgb <= outside, "{name}");
    }
    for (k, name) in ["A", "D65"].iter().enumerate() {
        let t = measured.iter().fold([0, 0, 0], |t, m| {
            [
                t[0] + m.bands[k][0],
                t[1] + m.bands[k][1],
                t[2] + m.bands[k][2],
            ]
        });
        eprintln!(
            "single wavelengths under the {name} calibration: {} renders, below zero in \
             Rec.2020 {}, in PixlRGB {}",
            t[0], t[1], t[2]
        );
    }
    for m in &measured {
        let d65 = &m.outside[light_index("D65")];
        assert!(d65.is_empty(), "{} under D65: {d65:?}", m.name);
        for light in ["D50", "A", "ISO 7589 studio tungsten"] {
            let o = &m.outside[light_index(light)];
            assert!(
                o.iter().all(|p| p.0 == 63),
                "{} under {light}: {o:?}",
                m.name
            );
        }
    }

    for m in &measured {
        // The minimiser never ends worse than the regression it starts from.
        for f in &m.fits {
            assert!(
                f.fitted.mean <= f.regression_mean,
                "{}: {} > {}",
                m.name,
                f.fitted.mean,
                f.regression_mean
            );
        }
    }
    let refused: Vec<(&str, String)> = measured
        .iter()
        .filter_map(|m| match m.verdict() {
            Verdict::Refused(reasons) => Some((m.body.file, reasons[0].clone())),
            Verdict::Admitted { .. } => None,
        })
        .collect();
    assert_eq!(refused.len(), REFUSED.len(), "{refused:?}");
    for ((file, reason), (want_file, want)) in refused.iter().zip(REFUSED) {
        assert_eq!(*file, want_file, "{refused:?}");
        assert_eq!(reason, want, "{file}");
    }
    let admitted = |third: bool, led: bool| -> Vec<&str> {
        measured
            .iter()
            .filter(|m| {
                matches!(m.verdict(), Verdict::Admitted { third: t, led_b5 }
                    if t == third && led_b5.is_some() == led)
            })
            .map(|m| m.body.file)
            .collect()
    };
    assert_eq!(admitted(false, true), Vec::<&str>::new());
    assert_eq!(admitted(true, false), WITH_THE_THIRD);
    assert_eq!(
        admitted(true, true),
        BEHIND_UNDER_LED_B5.map(|(f, _)| f).to_vec()
    );
    assert_eq!(
        admitted(false, false).len() + WITH_THE_THIRD.len() + BEHIND_UNDER_LED_B5.len(),
        46
    );
    // The LED-B5 numbers the database carries are these, to two decimals.
    let led = light_index("LED-B5");
    for (file, pinned) in BEHIND_UNDER_LED_B5 {
        let m = measured.iter().find(|m| m.body.file == file).unwrap();
        let (pixl, today) = (m.profile()[led].mean, m.adobe.as_ref().unwrap()[led].mean);
        assert!(
            (pixl - pinned.pixl).abs() <= 0.005 + 1e-9
                && (today - pinned.today).abs() <= 0.005 + 1e-9,
            "{file}: LED-B5 {pixl:.4} against {today:.4}, pinned {pinned:?}"
        );
    }
}

// ── The cross-check: rawtoaces' own fits ────────────────────────────────────

/// Where rawtoaces puts the white in its own fit: its `scale_illuminant`
/// scales the light so that the camera channel with the highest peak
/// sensitivity (red on a tie with both, then green) integrates to 1, and
/// the white then enters the fit at green's integral, `g`. Its targets have
/// the white at `Y = 1`, and a 3 × 3 whose rows sum to 1 cannot rescale, so
/// where `g ≠ 1` the fit trades colour for exposure.
fn rawtoaces_white_scale(sensitivity: &[Spd; 3], light: &Spd) -> f64 {
    let peak: [f64; 3] =
        std::array::from_fn(|c| sensitivity[c].0.iter().cloned().fold(f64::MIN, f64::max));
    let max = if peak[0] >= peak[1] && peak[0] >= peak[2] {
        0
    } else if peak[1] >= peak[0] && peak[1] >= peak[2] {
        1
    } else {
        2
    };
    sensitivity[1].dot(light) / sensitivity[max].dot(light)
}

/// rawtoaces 2.2.2's spectral solver fitted every camera under the same A
/// and D65 (`tools/colorfit/rawtoaces/run.sh`, its answer committed). Each
/// answer is placed in the harness's frame — XYZ under the light, then
/// Bradford to the output white — and set beside the fitter's calibration
/// for the same light, patch by patch. The two roads differ (rawtoaces:
/// summed squares of CIE 1976 ΔE over all 190 patches, CAT02 to the ACES
/// white; colorfit: the mean CIEDE2000 over the 152 training patches,
/// Bradford to D50).
/// - On the held-out patches colorfit's mean is never above rawtoaces',
///   though rawtoaces saw those patches.
/// - Where rawtoaces' white enters its fit at `Y = 1`, the two renders lie
///   within a mean ΔE2000 of 1.3 of each other.
/// - Where it does not ([`rawtoaces_white_scale`]: five Nikons whose blue
///   peaks highest, under A at 2.1–2.2, the D5100 under D65 at 1.72, the
///   ARRI D21 under A at 0.65), rawtoaces' answer is off by up to 4.4.
#[test]
fn rawtoaces_fits_every_camera_alike() {
    let w = world();
    let theirs = colorfit::rawtoaces::read(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/colorfit/rawtoaces/idt.json"),
    )
    .unwrap();
    assert_eq!(theirs.len(), libraw::BODIES.len());
    let patches = training_patches();
    let output = harness::output_white();
    let mut table = String::new();
    let mut off_white = Vec::new();
    for body in libraw::BODIES {
        let camera = data::camera(&colour(body.file)).unwrap();
        let s = &camera.sensitivity;
        let rta = theirs.iter().find(|c| c.file == body.file).unwrap();
        let mut row = format!("| {} {} |", camera.make, camera.model);
        for (name, fit_theirs) in [("A", &rta.a), ("D65", &rta.d65)] {
            let light = w.named(name);
            let training = fit::Training::new(s, &w.observer, &light.spd, &w.chart, &patches);
            let ours = fit::calibrate(&training);
            let to_output = matrix::bradford(fit::d50(), output);
            let raw: Vec<[f64; 3]> = w
                .chart
                .reflectances
                .iter()
                .map(|r| harness::response(s, &light.spd, r))
                .collect();
            let white = raw[w.chart.white()];
            let normalised = |xyz: Vec<[f64; 3]>| {
                let y = xyz[w.chart.white()][1];
                xyz.into_iter()
                    .map(|v| v.map(|c| c / y))
                    .collect::<Vec<_>>()
            };
            let mine = normalised(
                raw.iter()
                    .map(|v| {
                        let balanced = std::array::from_fn(|c| v[c] / white[c]);
                        matrix::apply(&to_output, matrix::apply(&ours.forward_matrix, balanced))
                    })
                    .collect(),
            );
            let rawtoaces = normalised(raw.iter().map(|v| fit_theirs.render(*v, output)).collect());
            let (m, r) = (
                held_out(&delta_e(light, &mine)),
                held_out(&delta_e(light, &rawtoaces)),
            );
            let apart: Vec<f64> = mine
                .iter()
                .zip(&rawtoaces)
                .map(|(a, b)| lab::delta_e_2000(lab::lab(*a, output), lab::lab(*b, output)))
                .collect();
            let apart = apart.iter().sum::<f64>() / apart.len() as f64;
            let g = rawtoaces_white_scale(s, &light.spd);
            row += &format!(
                " {:.2} / {:.2} | {:.2} / {:.2} | {:.2} | {g:.2} |",
                m.mean, m.p95, r.mean, r.p95, apart
            );
            assert!(
                m.mean <= r.mean,
                "{} under {name}: colorfit {:.3}, rawtoaces {:.3}",
                camera.model,
                m.mean,
                r.mean
            );
            if (g - 1.0).abs() <= 0.01 {
                assert!(
                    apart < 1.3,
                    "{} under {name}: {apart:.3} apart",
                    camera.model
                );
            } else {
                off_white.push(format!("{} under {name} ({g:.2})", camera.model));
            }
        }
        table += &row;
        table += "\n";
    }
    eprintln!(
        "Held-out ΔE2000 mean / p95, colorfit then rawtoaces, their mean ΔE2000 apart, and rawtoaces' white scale, under A then D65:\n{table}"
    );
    assert_eq!(
        off_white,
        [
            "D21 under A (0.65)",
            "D3300 under A (2.25)",
            "D3300 under D65 (1.20)",
            "D5100 under A (0.94)",
            "D5100 under D65 (1.72)",
            "D5300 under A (2.23)",
            "D5300 under D65 (1.20)",
            "D800E under A (2.20)",
            "D800E under D65 (1.18)",
            "D810 under A (2.11)",
            "D810 under D65 (1.14)",
            "Z f under A (2.10)",
            "Z f under D65 (1.12)",
        ]
    );
}

// ── PIXL's camera database (Pass 68) ────────────────────────────────────────

/// The newest version of the database, as committed (and embedded).
fn embedded() -> serde_json::Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("data/camera-colour/v{}.json", database::VERSION));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Two documents alike: every string, bool and shape equal, every number
/// within `2e-3` under a `fit` (statistics, three decimals) and `2e-6`
/// elsewhere (matrices, six) — a rounding a platform's maths could flip.
/// CI's lint job holds the file byte for byte on Linux.
fn alike(path: &str, a: &serde_json::Value, b: &serde_json::Value) {
    use serde_json::Value as V;
    match (a, b) {
        (V::Object(x), V::Object(y)) => {
            let (kx, ky): (Vec<_>, Vec<_>) = (x.keys().collect(), y.keys().collect());
            assert_eq!(kx, ky, "{path}");
            for k in x.keys() {
                alike(&format!("{path}.{k}"), &x[k], &y[k]);
            }
        }
        (V::Array(x), V::Array(y)) => {
            assert_eq!(x.len(), y.len(), "{path}");
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                alike(&format!("{path}[{i}]"), p, q);
            }
        }
        (V::Number(x), V::Number(y)) => {
            let (p, q) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            let tolerance = if path.contains(".fit.") || path.contains(".led_b5.") {
                2e-3
            } else {
                2e-6
            };
            assert!((p - q).abs() <= tolerance, "{path}: {p} against {q}");
        }
        _ => assert_eq!(a, b, "{path}"),
    }
}

/// The newest `data/camera-colour/v<N>.json` is what `colorfit database`
/// writes from the spectral data and the decisions (`colorfit::database`),
/// which the sweep holds to what the engine measures; the engine holds it;
/// and the rawtoaces-data licence beside it is the one fetch.sh pins.
#[test]
fn the_database_is_what_colorfit_writes() {
    world();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let written = database::document(&root.join("tests/colour")).unwrap();
    let file = embedded();
    alike(&format!("v{}", database::VERSION), &written, &file);
    assert_eq!(file["version"], database::VERSION);
    assert_eq!(
        std::fs::read(root.join("data/camera-colour/rawtoaces-data-LICENSE")).unwrap(),
        std::fs::read(colour("rawtoaces-data-LICENSE")).unwrap()
    );
    // What it holds: every body but the refused, the third where the lists
    // say, the LED-B5 numbers for the seven.
    let cameras = file["cameras"].as_array().unwrap();
    assert_eq!(cameras.len(), 46);
    assert_eq!(file["not_held"].as_array().unwrap().len(), REFUSED.len());
    for c in cameras {
        let spectral = c["spectral_data"]["file"].as_str().unwrap();
        let lights: Vec<&str> = c["illuminants"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["light"].as_str().unwrap())
            .collect();
        let third = WITH_THE_THIRD.contains(&spectral)
            || BEHIND_UNDER_LED_B5.iter().any(|(f, _)| *f == spectral);
        let want: &[&str] = if third {
            &["A", "CoolWhiteFluorescent", "D65"]
        } else {
            &["A", "D65"]
        };
        assert_eq!(lights, want, "{spectral}");
        assert_eq!(
            c["led_b5"].is_null(),
            !BEHIND_UNDER_LED_B5.iter().any(|(f, _)| *f == spectral),
            "{spectral}"
        );
        // Its SHA-256 is the one fetch.sh pins.
        assert_eq!(
            c["spectral_data"]["sha256"].as_str().unwrap(),
            data::sha256(&colour(spectral)).unwrap()
        );
    }
}

/// The quoted names in `table[] = { … }` of LibRaw's `normalize_model.cpp`
/// (`unique` for Canon's camera IDs, `sonique` for Sony's model IDs).
fn libraw_id_names(table: &str) -> Vec<String> {
    let source = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("libraw-src/LibRaw/src/metadata/normalize_model.cpp"),
    )
    .unwrap();
    let start = source
        .find(&format!("{table}[] ="))
        .unwrap_or_else(|| panic!("no {table}[]"));
    let end = start + source[start..].find("};").unwrap();
    source[start..end]
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect()
}

/// LibRaw's list of the cameras it supports (`cameralist.cpp`), each
/// `"<make> <model>"`, some with a note after (`" (A7R IV)"`, `" / …"`).
fn libraw_camera_list() -> Vec<String> {
    let source = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("libraw-src/LibRaw/src/tables/cameralist.cpp"),
    )
    .unwrap();
    source
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect()
}

/// Every LibRaw name the database matches is LibRaw's own: for a Canon, a
/// name in LibRaw's camera-ID table (what it sets the model to, whatever
/// the market's name in the EXIF); for a Sony, its model-ID table; for the
/// others (Nikon and Panasonic, whose model LibRaw keeps as the EXIF
/// states it, less the make), a camera LibRaw lists as supported by that
/// name, with a matrix in its colour table. The four fixture bodies are held
/// to their real files below.
#[test]
fn every_libraw_name_is_one_libraw_gives() {
    let canon = libraw_id_names("unique");
    let sony = libraw_id_names("sonique");
    assert!(
        canon.len() > 100 && sony.len() > 50,
        "{} {}",
        canon.len(),
        sony.len()
    );
    let table = libraw_table();
    let list = libraw_camera_list();
    let mut held = 0;
    for body in libraw::BODIES {
        if matches!(database::verdict(body.file), database::Verdict::Refused(_)) {
            continue;
        }
        for (form, make, model) in database::names(&body) {
            if form != database::Form::LibRaw {
                continue;
            }
            held += 1;
            match make {
                "Canon" => assert!(canon.iter().any(|n| n == model), "{model}"),
                "Sony" => assert!(sony.iter().any(|n| n == model), "{model}"),
                _ => {
                    let name = format!("{make} {model}");
                    assert!(
                        list.iter().any(|n| *n == name
                            || n.starts_with(&format!("{name} ("))
                            || n.starts_with(&format!("{name} /"))),
                        "{name}"
                    );
                    assert!(libraw::adobe_matrix(table, make, model).is_some(), "{name}");
                }
            }
        }
    }
    // Every held body but the three LibRaw never reads (two write DNG, the
    // ARRI is not a format LibRaw knows).
    assert_eq!(held, 43);
}

/// A held body's database entry as `Calibration`s for a chart DNG's tags
/// (light codes 17 A, 14 CoolWhiteFluorescent, 21 D65), and its camera name.
fn entry_calibrations(spectral: &str) -> (String, Vec<Calibration>) {
    let file = embedded();
    let c = file["cameras"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["spectral_data"]["file"] == spectral)
        .unwrap_or_else(|| panic!("{spectral} is not held"));
    let m = |v: &serde_json::Value| -> M3 {
        std::array::from_fn(|r| std::array::from_fn(|k| v[r][k].as_f64().unwrap()))
    };
    let calibrations = c["illuminants"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| Calibration {
            light: match i["light"].as_str().unwrap() {
                "A" => 17,
                "CoolWhiteFluorescent" => 14,
                "D65" => 21,
                other => panic!("{other}"),
            },
            color_matrix: m(&i["color_matrix"]),
            forward_matrix: Some(m(&i["forward_matrix"])),
        })
        .collect();
    (c["camera"].as_str().unwrap().to_string(), calibrations)
}

fn chart_camera(make: &str, model: &str) -> dng::ChartCamera {
    dng::ChartCamera {
        make: make.into(),
        model: model.into(),
        unique_model: format!("{make} {model}"),
        ..dng::ChartCamera::harness()
    }
}

/// A chart that names a held body by its DNG Make and Model develops under
/// `Pixl { version: 1 }` exactly as under `Container` with the body's
/// entry stated in the chart's own tags, under every light: the routing
/// finds the entry and develops it as a DNG of it would.
#[test]
fn a_dng_is_found_by_its_make_and_model() {
    let w = world();
    for (spectral, make, model, _) in database::EXIF_NAMES {
        let sensitivity = data::camera(&colour(spectral)).unwrap().sensitivity;
        let (camera, calibrations) = entry_calibrations(spectral);
        let chart = chart_camera(make, model);
        for light in [w.named("A"), w.named("F2"), w.named("D65")] {
            let pixl = develop_as(
                &chart,
                &sensitivity,
                light,
                &calibrations,
                CameraColour::Pixl { version: 1 },
                THREADS,
            )
            .unwrap();
            let own = develop_as(
                &chart,
                &sensitivity,
                light,
                &calibrations,
                CameraColour::Container,
                THREADS,
            )
            .unwrap();
            assert_eq!(pixl, own, "{camera} under {}", light.name);
        }
    }
}

/// A camera the database does not hold is refused by `raw.colour`, naming
/// it, never developed with another colour; so is a near miss of a held
/// name, and a version the engine does not have by `raw.colour.version`.
#[test]
fn a_camera_the_database_does_not_hold_is_refused_by_name() {
    let w = world();
    let s = data::camera(&colour("Canon_EOS_R5_380_780_5.json"))
        .unwrap()
        .sensitivity;
    let (_, calibrations) = entry_calibrations("Canon_EOS_R5_380_780_5.json");
    let refuse = |make: &str, model: &str, version: u32| match develop_as(
        &chart_camera(make, model),
        &s,
        w.named("D65"),
        &calibrations,
        CameraColour::Pixl { version },
        1,
    ) {
        Err(PixlError::InvalidRequest { field, detail }) => (field, detail),
        other => panic!("{make} {model}: {:?}", other.map(|_| ())),
    };
    for (make, model) in [
        ("PENTAX", "PENTAX K-x"),
        ("Canon", "Canon EOS R5 "), // padding is not part of a name: found
        ("CANON", "Canon EOS R5"),
        ("Canon", "EOS R5"), // LibRaw's name, but a DNG is known by its own
        ("Canon", "Canon EOS R50"),
    ] {
        if model == "Canon EOS R5 " {
            develop_as(
                &chart_camera(make, model),
                &s,
                w.named("D65"),
                &calibrations,
                CameraColour::Pixl { version: 1 },
                1,
            )
            .unwrap();
            continue;
        }
        let (field, detail) = refuse(make, model, 1);
        assert_eq!(field, "raw.colour");
        assert!(detail.contains(&format!("{make:?} {model:?}")), "{detail}");
    }
    let (field, _) = refuse("Canon", "Canon EOS R5", 2);
    assert_eq!(field, "raw.colour.version");
}

/// A fixture file's levels, as LibRaw states them: its DNG through PIXL's
/// writer (whole sensor, which writes LibRaw's black and white), read back
/// (the black's mean, the smallest white).
fn libraw_levels(raw: &str) -> (u16, u16) {
    let mut req = request(
        std::fs::read(raw_file(raw)).unwrap(),
        CameraColour::Container,
        THREADS,
    );
    req.raw = None;
    req.metadata = MetadataPolicy::dng();
    req.encode = Encode::Dng {
        compression: DngCompression::Uncompressed,
        embed_original: false,
        preview: false,
        thumbnail: false,
        crop: DngCrop::None,
        apply_scaling: false,
        predictor: 1,
        index: 0,
    };
    let bytes = transcode(req).unwrap().output.unwrap();
    // IFD0 is the raw image (no thumbnail); the tiff crate's decoder
    // refuses a CFA directory, so its entries are read here.
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    assert_eq!(&bytes[..4], b"II*\0");
    let ifd = u32_at(4) as usize;
    let numbers = |tag: u16| -> Vec<u32> {
        let at = (0..usize::from(u16_at(ifd)))
            .map(|i| ifd + 2 + 12 * i)
            .find(|&e| u16_at(e) == tag)
            .unwrap_or_else(|| panic!("no tag {tag}"));
        let (kind, count) = (u16_at(at + 2), u32_at(at + 4) as usize);
        let size = match kind {
            3 => 2,
            4 => 4,
            other => panic!("tag {tag}: type {other}"),
        };
        let data = if size * count <= 4 {
            at + 8
        } else {
            u32_at(at + 8) as usize
        };
        (0..count)
            .map(|i| match size {
                2 => u32::from(u16_at(data + 2 * i)),
                _ => u32_at(data + 4 * i),
            })
            .collect()
    };
    let (black, white) = (numbers(50714), numbers(50717));
    let mean = black.iter().map(|&b| f64::from(b)).sum::<f64>() / black.len() as f64;
    (mean.round() as u16, *white.iter().min().unwrap() as u16)
}

/// The four bodies the fixtures hold, through their real decode: `probe`
/// finds each by LibRaw's names (and the Adobe DNG of a 5D Mark III by its
/// own), `Scene` develops each through PIXL's colour, and the white the
/// camera balanced for is found through PIXL's calibrations as `probe`
/// reports it. Then Pass 67's harness numbers again, the chart stored at
/// each body's own levels and named by its own DNG name, under every
/// light, beside the sweep's 16-bit chart. Printed: the as-shot whites,
/// Container's and PIXL's, and the harness table.
#[test]
fn the_fixture_bodies_through_their_real_decode() {
    let w = world();
    let bodies = [
        (
            "canon_r5.CR3",
            "Canon",
            "EOS R5",
            "Canon_EOS_R5_380_780_5.json",
            ("Canon", "Canon EOS R5"),
        ),
        (
            "canon_r6m2.CR3",
            "Canon",
            "EOS R6 Mark II",
            "Canon_EOS_R6m2_380_780_5.json",
            ("Canon", "Canon EOS R6m2"),
        ),
        (
            "sony_a7m4.ARW",
            "Sony",
            "ILCE-7M4",
            "Sony_ILCE-7M4_380_780_5.json",
            ("SONY", "ILCE-7M4"),
        ),
        (
            "sony_a7r4.ARW",
            "Sony",
            "ILCE-7RM4",
            "Sony_ILCE-7RM4_380_780_5.json",
            ("SONY", "ILCE-7RM4"),
        ),
    ];
    let mut table = String::new();
    for (raw, make, model, spectral, (dng_make, dng_model)) in bodies {
        let (camera, calibrations) = entry_calibrations(spectral);
        let info = probe(Source::Path(raw_file(raw).to_string_lossy().into_owned())).unwrap();
        let c = info.camera_colour.clone().unwrap();
        assert_eq!(
            (c.form, c.make.as_str(), c.model.as_str()),
            (CameraNameForm::LibRaw, make, model),
            "{raw}"
        );
        assert_eq!(c.pixl_versions, vec![1], "{raw}");
        assert_eq!(c.pixl_camera.as_deref(), Some(camera.as_str()));
        let (own, pixl) = (info.as_shot_white.unwrap(), c.as_shot_white.unwrap());

        // Scene through PIXL's colour, at cell resolution.
        let mut req = request(
            std::fs::read(raw_file(raw)).unwrap(),
            CameraColour::Pixl { version: 1 },
            THREADS,
        );
        if let Some(RawMode::Scene { resolution, .. }) = &mut req.raw {
            *resolution = RawResolution::Cell;
        }
        req.pixel.depth = Some(Depth::F32);
        req.colour = ColourPolicy::Assign {
            to: ColourSpaceRef::Icc(linear_pixlrgb_icc()),
        };
        convert(req).map_err(normalize).unwrap();
        eprintln!(
            "{raw}: as shot, the file's own colour {:.0} K tint {:+.4}; PIXL's {:.0} K tint {:+.4}",
            own.temperature_kelvin, own.tint, pixl.temperature_kelvin, pixl.tint,
        );

        // Which as-shot white is right, on lights of known temperature: the
        // chart's neutral read through PIXL's calibrations and through
        // LibRaw's Adobe matrix (the file's own colour).
        let sensitivity = data::camera(&colour(spectral)).unwrap().sensitivity;
        let (_, adobe) = libraw::adobe_matrix(libraw_table(), make, model).unwrap();
        let adobe_profile = CameraProfile {
            illuminants: vec![ProfileIlluminant {
                light: ProfileLight::D65,
                color_matrix: adobe,
                camera_calibration: None,
                forward_matrix: None,
            }],
            analog_balance: None,
        };
        for name in ["A", "D50", "D65"] {
            let light = w.named(name);
            for (colour, container) in [
                (CameraColour::Pixl { version: 1 }, calibrations.as_slice()),
                (
                    CameraColour::Stated(adobe_profile.clone()),
                    &[d65_calibration(adobe)][..],
                ),
            ] {
                let _ = develop_as(
                    &chart_camera(dng_make, dng_model),
                    &sensitivity,
                    light,
                    container,
                    colour,
                    THREADS,
                )
                .unwrap();
            }
        }

        // The harness at the body's own levels, found by its DNG name.
        let (black, white_level) = libraw_levels(raw);
        let chart = dng::ChartCamera {
            black,
            white: white_level,
            ..chart_camera(dng_make, dng_model)
        };
        let mut cells = Vec::new();
        for light in &w.lights {
            let at_levels = develop_as(
                &chart,
                &sensitivity,
                light,
                &calibrations,
                CameraColour::Pixl { version: 1 },
                THREADS,
            )
            .unwrap();
            let full = develop_as(
                &chart_camera(dng_make, dng_model),
                &sensitivity,
                light,
                &calibrations,
                CameraColour::Pixl { version: 1 },
                THREADS,
            )
            .unwrap();
            let (a, b) = (
                held_out(&delta_e(light, &at_levels)),
                held_out(&delta_e(light, &full)),
            );
            // The camera's own quantisation moves the held-out mean by
            // less than a hundredth.
            assert!(
                (a.mean - b.mean).abs() < 0.01,
                "{raw} under {}: {} against {}",
                light.name,
                a.mean,
                b.mean
            );
            cells.push(format!("{:.2} / {:.2} ({:.2})", a.mean, a.p95, b.mean));
        }
        table += &format!(
            "| {camera}, black {black}, white {white_level} | {} |\n",
            cells.join(" | ")
        );
    }
    let names: Vec<&str> = w.lights.iter().map(|l| l.name.as_str()).collect();
    eprintln!(
        "Held-out ΔE2000 mean / p95 at the camera's levels (the 16-bit chart's mean):\n| Camera | {} |\n{table}",
        names.join(" | ")
    );

    // The Adobe DNG of a 5D Mark III, by its own Make and Model.
    let info = probe(Source::Path(
        raw_file("adobe_lossy_cfa.DNG")
            .to_string_lossy()
            .into_owned(),
    ))
    .unwrap();
    let c = info.camera_colour.unwrap();
    assert_eq!(
        (c.form, c.make.as_str(), c.model.as_str(), c.pixl_versions),
        (
            CameraNameForm::Exif,
            "Canon",
            "Canon EOS 5D Mark III",
            vec![1]
        )
    );
    // Neither a camera the database does not hold nor a file that is no RAW.
    let df = probe(Source::Path(
        raw_file("nikon_df_portrait.NEF")
            .to_string_lossy()
            .into_owned(),
    ))
    .unwrap()
    .camera_colour
    .unwrap();
    assert_eq!((df.make.as_str(), df.model.as_str()), ("Nikon", "Df"));
    assert!(df.pixl_versions.is_empty() && df.pixl_camera.is_none() && df.as_shot_white.is_none());
    let jpeg = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/images/jpeg_test.jpeg");
    assert!(
        probe(Source::Path(jpeg.to_string_lossy().into_owned()))
            .unwrap()
            .camera_colour
            .is_none()
    );
    // The Df under PIXL's colour is refused by name, before its photosites
    // are decoded.
    let req = request(
        std::fs::read(raw_file("nikon_df_portrait.NEF")).unwrap(),
        CameraColour::Pixl { version: 1 },
        THREADS,
    );
    match convert(req).map_err(normalize) {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert_eq!(field, "raw.colour");
            assert!(detail.contains("\"Nikon\" \"Df\""), "{detail}");
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

/// PixlRGB's candidate primaries (Pass 78), as `colorfit pixlrgb` finds
/// them from the pinned data: the five on the chart page, each the
/// least-area triangle (in its plane) around the convex hull of the CIE
/// 1931 table (360–830 nm, 1 nm), with the tungsten white-balanced table
/// or `y ≥ 0` where its rule says, rounded outward to four decimals.
/// Every simplex start reaches the same area; the figures the page shows
/// beside them are held, and so is the cross-check of the
/// reference spaces on the 380–700 nm hull.
#[test]
fn pixlrgb_candidates_are_the_charts() {
    use colorfit::pixlrgb::{self, Plane, Xy};
    let dir = colour("cmf_1931.json").parent().unwrap().to_path_buf();
    const PINNED: [(&str, [Xy; 3]); 6] = [
        (
            "uv",
            [[0.7358, 0.2643], [-0.3259, 1.3214], [0.1414, -0.0105]],
        ),
        (
            "xy",
            [[0.7447, 0.2684], [-0.0445, 1.0250], [0.0703, -0.0434]],
        ),
        (
            "uvA",
            [[0.7524, 0.2455], [-0.4057, 1.5494], [0.1409, -0.0092]],
        ),
        (
            "xyA",
            [[0.7525, 0.2454], [-0.0374, 1.1346], [0.0528, -0.0458]],
        ),
        (
            "y0",
            [[0.9581, 0.0447], [-0.0650, 1.0598], [0.0793, 0.0000]],
        ),
        // The chosen one (option B, 2026-10-03).
        (
            "uvS",
            [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]],
        ),
    ];
    let rows = pixlrgb::table(&dir).unwrap();
    assert_eq!(rows.len(), 471, "360–830 nm at 1 nm");
    let range: Vec<Xy> = rows.iter().map(|r| r.1).collect();
    let tungsten = pixlrgb::white_balanced_from_a(&dir, &rows).unwrap();
    let found = pixlrgb::candidates(&dir).unwrap();
    assert_eq!(found.len(), PINNED.len());
    for (c, (id, p)) in found.iter().zip(PINNED) {
        assert_eq!(c.id, id);
        assert_eq!(c.primaries, p, "{id}");
        let s = &c.found.starts;
        let spread = (s[s.len() - 1] - s[0]) / s[0];
        assert!(spread < 2e-4, "{id}: the starts reached {s:?}");
        assert!(pixlrgb::margin(c.primaries, &range) >= 0.0, "{id}");
        if c.with_tungsten {
            assert!(pixlrgb::margin(c.primaries, &tungsten) >= 0.0, "{id}");
        }
        if c.y_non_negative {
            assert!(c.primaries.iter().all(|q| q[1] >= 0.0), "{id}");
        }
        // Every standard space's primaries, as published, inside the
        // chosen one: P3's and Rec.2020's red lie past the locus, and the
        // first candidate misses them.
        let standards = pixlrgb::margin(c.primaries, &pixlrgb::standard_primaries());
        if c.with_standards {
            assert!(standards >= 4.5e-6, "{id}: {standards:e}");
        }
        if id == "uv" {
            assert!((standards + 1.0e-4).abs() < 5e-7, "{id}: {standards:e}");
        }
        eprintln!(
            "{id}: {:?}, area {:.9} in {}, starts spread {spread:.1e}",
            c.primaries,
            c.found.area,
            c.plane.name()
        );
    }
    assert_eq!(pixlrgb::CHOSEN, "uvS");
    // The engine works in the chosen one, and the harness reads its renders
    // in it.
    let chosen = found.iter().find(|c| c.id == pixlrgb::CHOSEN).unwrap();
    assert_eq!(chosen.primaries, colorfit::harness::WORKING);
    // The master's guard counts as colours what colorfit draws: the visible
    // range and the standard primaries, vertex for vertex.
    let guarded = pixlrgb::guard_range(&dir).unwrap();
    for p in pixlrgb::standard_primaries()
        .into_iter()
        .chain(range.iter().copied())
    {
        assert!(
            guarded
                .iter()
                .zip(guarded.iter().cycle().skip(1))
                .all(|(a, b)| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0.0),
            "{p:?}"
        );
    }
    // Away from the tight starts: the two that agree to 1e-9 (the chosen
    // one's eight reach within 1.5e-7, its best six within 1e-11).
    for id in ["uv", "xy"] {
        let c = found.iter().find(|c| c.id == id).unwrap();
        let s = &c.found.starts;
        assert!((s[s.len() - 1] - s[0]) / s[0] < 1e-8, "{id}: {s:?}");
    }

    // The figures beside the recommended (u′v′) and the xy triangle, as the
    // page states them.
    let close = |a: f64, b: f64, tol: f64, what: &str| {
        assert!((a - b).abs() <= tol, "{what}: {a} against {b}")
    };
    let figures = [
        ("uv", 0.0616, 0.2723, 0.857, 0.00330, -0.013131),
        ("xy", 0.1818, 0.1148, 0.785, 0.00303, -0.048667),
        ("uvS", 0.0617, 0.2720, 0.857, 0.00330, -0.013132),
    ];
    for (id, not_uv, not_xy, step8, step16, blue) in figures {
        let p = PINNED.iter().find(|q| q.0 == id).unwrap().1;
        let (u, x) = (
            pixlrgb::shares(p, &range, Plane::Uv),
            pixlrgb::shares(p, &range, Plane::Xy),
        );
        close(u.covered, 1.0, 1e-12, id);
        close(x.covered, 1.0, 1e-12, id);
        close(u.not_a_colour, not_uv, 5e-5, id);
        close(x.not_a_colour, not_xy, 5e-5, id);
        close(pixlrgb::code_step(p, 8).unwrap().mean, step8, 5e-4, id);
        close(pixlrgb::code_step(p, 16).unwrap().mean, step16, 5e-6, id);
        close(pixlrgb::luminance(p).unwrap()[2], blue, 1e-6, id);
    }
    let reference = |name: &str| pixlrgb::REFERENCES.iter().find(|r| r.0 == name).unwrap().1;
    close(
        pixlrgb::code_step(reference("Rec.2020"), 8).unwrap().mean,
        0.580,
        5e-4,
        "Rec.2020",
    );
    close(
        pixlrgb::code_step(reference("ProPhoto"), 8).unwrap().mean,
        0.650,
        5e-4,
        "ProPhoto",
    );

    // The cross-check: the references on the 380–700 nm
    // hull, in xy (covered, not a colour).
    let short: Vec<Xy> = rows
        .iter()
        .filter(|r| (380.0..=700.0).contains(&r.0))
        .map(|r| r.1)
        .collect();
    for (name, covered, not_a_colour) in [
        ("sRGB", 0.335, 0.0),
        ("Display P3", 0.455, 0.0),
        ("Rec.2020", 0.634, 0.0),
        ("ProPhoto", 0.792, 0.044),
        ("ACES AP0", 1.0, 0.155),
    ] {
        let s = pixlrgb::shares(reference(name), &short, Plane::Xy);
        close(s.covered, covered, 5e-4, name);
        close(s.not_a_colour, not_a_colour, 5e-4, name);
    }
}
