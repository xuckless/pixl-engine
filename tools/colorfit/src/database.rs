//! PIXL's camera database (Pass 68): what `data/camera-colour/v<N>.json`
//! holds, and the decisions it is made from. `colorfit database` writes it;
//! the engine embeds it and develops with it (`CameraColour::Pixl {
//! version }`); `tests/colour_accuracy.rs` holds the decisions to what the
//! sweep measures through the engine, and the file to what this module
//! writes.
//!
//! **The decisions** are the admission bar (2026-10-03), as the sweep applied
//! it to every body rawtoaces-data measures: [`REFUSED`] stay on
//! `CameraColour::Container`; every other body is held, with the A and D65
//! calibrations, and the bodies of [`WITH_THE_THIRD`] and
//! [`BEHIND_UNDER_LED_B5`] with the third (CoolWhiteFluorescent, 4150 K,
//! [`fit::third`]) as well. A change to the fitter, the lights or the bar
//! that moves a body across these lists needs a maintainer's decision (CLAUDE.md
//! item 70); the test is not simply updated.
//!
//! **The names** a file is matched by (the engine's `raw::database`),
//! exactly, never by a guess: LibRaw's own identification of a camera
//! format ([`Form::LibRaw`]: its normalised make and model, one per body —
//! every market's name of a Canon by its camera ID, of a Sony by its model
//! ID), and a DNG's own Make and Model ([`Form::Exif`]). A LibRaw name is
//! the one `libraw::BODIES` gives, which LibRaw's colour table is keyed by;
//! the test holds each to LibRaw's source. An EXIF name is listed only where
//! a real file shows it ([`EXIF_NAMES`]). A body with neither (the ARRI D21,
//! which LibRaw does not read; the Insta360 X5, no file yet) is held and
//! matched by no file until one does.
//!
//! **Each entry** holds the calibrations as DNG states them (ColorMatrix
//! and ForwardMatrix per light, each value rounded to 10⁻⁶ as a DNG's
//! SRATIONAL with a denominator of 10⁶ holds it), what each fit measured
//! (the mean CIEDE2000 over the training patches, and over the held-out
//! patches with their 95th percentile, under the fit's own light or lights,
//! in CIELab against D50: [`fit::calibrate`]'s objective), the spectral
//! file's SHA-256, and for the bodies of [`BEHIND_UNDER_LED_B5`] the
//! held-out mean under LED-B5 of PIXL's profile and of today's colour
//! (LibRaw's Adobe matrix), as the sweep measured them through the engine.

use std::path::Path;

use serde_json::{Value, json};

use crate::harness::{self, Setup};
use crate::libraw::{BODIES, Body};
use crate::matrix::{self, M3};
use crate::{data, fit, lab};

/// The version this colorfit writes. A version, once committed, is frozen
/// (the engine pins each file's SHA-256): a change to what this module
/// writes — the fitter, the data, the lists, the names, the layout — is a
/// new version, a new file beside the old, and the engine holds both.
pub const VERSION: u32 = 1;

/// rawtoaces-data's commit (v1.1.0), as `tests/colour/fetch.sh` pins it.
pub const RAWTOACES_DATA: &str = "e9b8503cf8a0641f40e5345d9757bde60c15f423";

/// The bodies left out, with the first reason each misses the bar
/// by, as the sweep words it (the bar, 2026-10-03: they stay on
/// `Container`).
pub const REFUSED: [(&str, &str); 6] = [
    ("Canon_PowerShot_S90_380_780_5.json", "A mean 2.69"),
    ("Fujifilm_GFX_100_380_780_5.json", "A mean 2.14"),
    ("Fujifilm_X-T3_380_780_5.json", "A mean 2.12"),
    ("Fujifilm_X-T4_380_780_5.json", "A mean 2.18"),
    ("Hasselblad_L2D-20c_380_780_5.json", "D65 p95 4.19"),
    ("Nikon_D200_380_780_5.json", "D65 p95 4.26"),
];

/// The bodies whose A + D65 profile trails today's colour only under LED
/// or fluorescent light, and which the third calibration brings level.
pub const WITH_THE_THIRD: [&str; 17] = [
    "Canon_Digital_Rebel_XTi_380_780_5.json",
    "Canon_EOS_100D_380_780_5.json",
    "Canon_EOS_M_380_780_5.json",
    "Nikon_D3300_380_780_5.json",
    "Nikon_D5300_380_780_5.json",
    "Nikon_D7000_380_780_5.json",
    "Nikon_D800E_380_780_5.json",
    "Nikon_D810_380_780_5.json",
    "Panasonic_DC-GX9_380_780_5.json",
    "Sony_ILCE-7M3_380_780_5.json",
    "Sony_ILCE-7M4_380_780_5.json",
    "Sony_ILCE-7RM2_380_780_5.json",
    "Sony_ILCE-7RM3_380_780_5.json",
    "Sony_ILCE-7RM4_380_780_5.json",
    "Sony_ILCE-7SM2_380_780_5.json",
    "Sony_ILCE-7SM3_380_780_5.json",
    "Sony_ILCE-9_380_780_5.json",
];

/// A held-out mean under LED-B5, as the sweep measured it through the
/// engine, to two decimals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LedB5 {
    /// PIXL's profile (A, the third and D65).
    pub pixl: f64,
    /// Today's colour: LibRaw's Adobe matrix.
    pub today: f64,
}

/// The bodies that keep the third calibration and still trail today's
/// colour under LED-B5 alone, within the allowance of 0.6, with
/// both held-out means there (6600 K: DNG's choice by temperature hands it
/// to the D65 calibration). A host can choose `Container` for LED-lit work.
pub const BEHIND_UNDER_LED_B5: [(&str, LedB5); 7] = [
    (
        "Canon_EOS-1D_X_Mark_II_380_780_5.json",
        LedB5 {
            pixl: 1.40,
            today: 1.29,
        },
    ),
    (
        "Canon_EOS_200D_380_780_5.json",
        LedB5 {
            pixl: 1.42,
            today: 1.24,
        },
    ),
    (
        "Canon_EOS_5DS_380_780_5.json",
        LedB5 {
            pixl: 1.60,
            today: 1.16,
        },
    ),
    (
        "Canon_EOS_5D_Mark_III_380_780_5.json",
        LedB5 {
            pixl: 1.23,
            today: 1.10,
        },
    ),
    (
        "Canon_EOS_5D_Mark_IV_380_780_5.json",
        LedB5 {
            pixl: 1.64,
            today: 1.09,
        },
    ),
    (
        "Nikon_D850_380_780_5.json",
        LedB5 {
            pixl: 1.58,
            today: 1.23,
        },
    ),
    (
        "Sony_DSC-RX100M4_380_780_5.json",
        LedB5 {
            pixl: 1.79,
            today: 1.41,
        },
    ),
];

/// Which names a file is matched by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// LibRaw's identification of a camera format: its normalised make and
    /// model.
    LibRaw,
    /// A DNG's own Make and Model (IFD0).
    Exif,
}

impl Form {
    pub fn key(self) -> &'static str {
        match self {
            Form::LibRaw => "libraw",
            Form::Exif => "exif",
        }
    }
}

/// A DNG's Make and Model for a held body (the spectral file, the make,
/// the model), each read from a real file, which the last field names. A
/// camera format's DNG made by Adobe's DNG Converter keeps the camera's
/// Make and Model (the 5D Mark III's does), so a camera format's own EXIF
/// is evidence for its DNG too.
pub const EXIF_NAMES: [(&str, &str, &str, &str); 6] = [
    (
        "Canon_EOS_5D_Mark_III_380_780_5.json",
        "Canon",
        "Canon EOS 5D Mark III",
        "tests/raws/adobe_lossy_cfa.DNG (raw.pixls.us 1023, Adobe DNG Converter), IFD0",
    ),
    (
        "Canon_EOS_R5_380_780_5.json",
        "Canon",
        "Canon EOS R5",
        "tests/raws/canon_r5.CR3 (raw.pixls.us 4696), CMT1",
    ),
    (
        "Canon_EOS_R6m2_380_780_5.json",
        "Canon",
        "Canon EOS R6m2",
        "tests/raws/canon_r6m2.CR3 (raw.pixls.us 6408), CMT1",
    ),
    (
        "Hasselblad_L1D-20c_380_780_5.json",
        "Hasselblad",
        "L1D-20c",
        "raw.pixls.us data/Hasselblad/L1D-20c/DJI_0017.DNG (SHA-256 7afecae0db80d832941eeeb3c0eb2dc03f5696637b6e78b3c592e8c002dce4ec), IFD0, read by exiftool 13.50",
    ),
    (
        "Sony_ILCE-7M4_380_780_5.json",
        "SONY",
        "ILCE-7M4",
        "tests/raws/sony_a7m4.ARW (raw.pixls.us 6936), IFD0",
    ),
    (
        "Sony_ILCE-7RM4_380_780_5.json",
        "SONY",
        "ILCE-7RM4",
        "tests/raws/sony_a7r4.ARW (raw.pixls.us 3480), IFD0",
    ),
];

/// What decides a body's entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    Refused(&'static str),
    Held { third: bool, led_b5: Option<LedB5> },
}

/// The decision for the body measured in `file`.
pub fn verdict(file: &str) -> Verdict {
    if let Some((_, reason)) = REFUSED.iter().find(|(f, _)| *f == file) {
        return Verdict::Refused(reason);
    }
    if let Some((_, led)) = BEHIND_UNDER_LED_B5.iter().find(|(f, _)| *f == file) {
        return Verdict::Held {
            third: true,
            led_b5: Some(*led),
        };
    }
    Verdict::Held {
        third: WITH_THE_THIRD.contains(&file),
        led_b5: None,
    }
}

/// A value as the database states it: rounded to 10⁻⁶ (a DNG SRATIONAL
/// over 10⁶), with no negative zero.
pub fn stated(v: f64) -> f64 {
    let r = (v * 1e6).round() / 1e6;
    if r == 0.0 { 0.0 } else { r }
}

fn stated_matrix(m: &M3) -> Value {
    json!(m.map(|row| row.map(stated)))
}

/// A statistic as the database states it, to three decimals.
fn three(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// The training patches: every patch but the held-out fifth.
pub fn training_patches(setup: &Setup) -> Vec<usize> {
    (0..setup.chart.reflectances.len())
        .filter(|&i| setup.chart.training(i))
        .collect()
}

/// The held-out patches.
pub fn held_out_patches(setup: &Setup) -> Vec<usize> {
    (0..setup.chart.reflectances.len())
        .filter(|&i| setup.chart.held_out(i))
        .collect()
}

/// A fit's held-out ΔE2000 under the lights `lights`: `F · v` against the
/// held-out patches' XYZ adapted to D50, in CIELab against D50 (the fit's
/// own objective, on the patches it never saw).
pub fn held_out(
    c: &fit::Calibration,
    sensitivity: &[crate::spectrum::Spd; 3],
    setup: &Setup,
    lights: &[&str],
) -> Result<harness::Stats, String> {
    let patches = held_out_patches(setup);
    let pcs = fit::d50();
    let mut names = Vec::new();
    let mut errors = Vec::new();
    for name in lights {
        let light = setup
            .light(name)
            .ok_or_else(|| format!("no light {name}"))?;
        let t = fit::Training::new(
            sensitivity,
            &setup.observer,
            &light.spd,
            &setup.chart,
            &patches,
        );
        for ((v, x), &i) in t.balanced.iter().zip(&t.targets).zip(&patches) {
            let got = lab::lab(matrix::apply(&c.forward_matrix, *v), pcs);
            errors.push(lab::delta_e_2000(lab::lab(*x, pcs), got));
            names.push(setup.chart.names[i].as_str());
        }
    }
    Ok(harness::stats(&names, &errors))
}

/// One calibration as the entry states it.
fn calibration(
    light: &str,
    c: &fit::Calibration,
    held: &harness::Stats,
    fitted_under: &[&str],
) -> Value {
    json!({
        "light": light,
        "color_matrix": stated_matrix(&c.color_matrix),
        "forward_matrix": stated_matrix(&c.forward_matrix),
        "fit": {
            "lights": fitted_under,
            "training_mean": three(c.fitted.mean),
            "held_out_mean": three(held.mean),
            "held_out_p95": three(held.p95),
        },
    })
}

/// The names `body` is matched by, in the order the entry lists them.
pub fn names(body: &Body) -> Vec<(Form, &'static str, &'static str)> {
    let mut out = Vec::new();
    if let (Some((make, model)), false) = (body.libraw, body.writes_dng) {
        out.push((Form::LibRaw, make, model));
    }
    for (file, make, model, _) in EXIF_NAMES {
        if file == body.file {
            out.push((Form::Exif, make, model));
        }
    }
    out
}

/// The whole database, from the spectral data in `dir` (`tests/colour`).
pub fn document(dir: &Path) -> Result<Value, String> {
    let setup = Setup::load(dir)?;
    let patches = training_patches(&setup);
    let mut cameras = Vec::new();
    let mut not_held = Vec::new();
    for body in BODIES {
        let path = dir.join(body.file);
        let camera = data::camera(&path)?;
        // LibRaw's name for the body where it has one (one per body, as
        // LibRaw normalises it), else the spectral file's own.
        let name = match body.libraw {
            Some((make, model)) => format!("{make} {model}"),
            None => format!("{} {}", camera.make, camera.model),
        };
        let sha256 = data::sha256(&path)?;
        let (third, led_b5) = match verdict(body.file) {
            Verdict::Refused(reason) => {
                not_held.push(json!({
                    "camera": name,
                    "spectral_data": body.file,
                    "reason": reason,
                }));
                continue;
            }
            Verdict::Held { third, led_b5 } => (third, led_b5),
        };
        let s = &camera.sensitivity;
        let fit_under = |light: &str| -> Result<(fit::Calibration, harness::Stats), String> {
            let l = setup
                .light(light)
                .ok_or_else(|| format!("no light {light}"))?;
            let c = fit::calibrate(&fit::Training::new(
                s,
                &setup.observer,
                &l.spd,
                &setup.chart,
                &patches,
            ));
            let held = held_out(&c, s, &setup, &[light])?;
            Ok((c, held))
        };
        let (a, a_held) = fit_under("A")?;
        let (d65, d65_held) = fit_under("D65")?;
        let mut illuminants = vec![calibration("A", &a, &a_held, &["A"])];
        if third {
            let c = fit::third(s, &setup, &patches)?;
            let held = held_out(&c, s, &setup, &fit::FLUORESCENT_AND_LED)?;
            illuminants.push(calibration(
                "CoolWhiteFluorescent",
                &c,
                &held,
                &fit::FLUORESCENT_AND_LED,
            ));
        }
        illuminants.push(calibration("D65", &d65, &d65_held, &["D65"]));
        cameras.push(json!({
            "camera": name,
            "spectral_data": { "file": body.file, "sha256": sha256 },
            "names": names(&body)
                .into_iter()
                .map(|(form, make, model)| json!({
                    "form": form.key(),
                    "make": make,
                    "model": model,
                }))
                .collect::<Vec<_>>(),
            "illuminants": illuminants,
            "led_b5": led_b5.map(|l| json!({ "pixl_mean": l.pixl, "today_mean": l.today })),
        }));
    }
    Ok(json!({
        "database": "PIXL camera colour",
        "version": VERSION,
        "generator": format!("colorfit {} (tools/colorfit/src/database.rs)", env!("CARGO_PKG_VERSION")),
        "method": "Each calibration fitted by colorfit (tools/colorfit/src/fit.rs): the Academy's P-2013-001 §4.7, the mean CIEDE2000 over 152 training patches minimised in CIELab against D50 by Nelder–Mead, a forward matrix with every row held to D50 and its colour matrix derived from it; the third calibration fitted under F2, F11 and LED-B3 at once, its colour matrix for F2's white. Matrices rounded to 1e-6.",
        "data": {
            "rawtoaces_data": {
                "what": "the cameras' measured spectral sensitivities, the 190 training reflectances (Academy Software Foundation)",
                "commit": RAWTOACES_DATA,
                "licence": "Apache-2.0",
            },
            "cie": [
                { "what": "CIE 1931 2° colour-matching functions", "doi": "10.25039/CIE.DS.xvudnb9b", "licence": "CC BY 4.0" },
                { "what": "components of daylight S0, S1, S2", "doi": "10.25039/CIE.DS.w7zunnny", "licence": "CC BY-SA 4.0" },
                { "what": "illuminants representing typical LED lamps", "doi": "10.25039/CIE.DS.vgssnyfg", "licence": "CC BY-SA 4.0" },
                { "what": "illuminants representing typical fluorescent lamps", "doi": "10.25039/CIE.DS.ukaymjdn", "licence": "CC BY-SA 4.0" },
            ],
        },
        "cameras": cameras,
        "not_held": not_held,
    }))
}

/// The document as the committed file holds it: pretty JSON, one newline
/// at the end.
pub fn text(doc: &Value) -> Result<String, String> {
    serde_json::to_string_pretty(doc)
        .map(|t| t + "\n")
        .map_err(|e| e.to_string())
}

/// The marks the accuracy doc holds its tables between.
const TABLE: (&str, &str) = ("<!-- table -->", "<!-- end table -->");

/// `doc` with the per-camera accuracy tables of database `db` written between
/// its two table marks, every figure read from the database. The bodies are
/// in the database's order; a calibration a body does not carry is a dash.
pub fn with_accuracy(doc: &str, db: &Value) -> Result<String, String> {
    let list = |v: &Value, key: &str| -> Result<Vec<Value>, String> {
        v[key]
            .as_array()
            .cloned()
            .ok_or_else(|| format!("{key}: not a list"))
    };
    let word = |v: &Value, key: &str| -> Result<String, String> {
        v[key]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| format!("{key}: not text"))
    };
    let number = |v: &Value, key: &str, places: usize| -> Result<String, String> {
        v[key]
            .as_f64()
            .map(|x| format!("{x:.places$}"))
            .ok_or_else(|| format!("{key}: not a number"))
    };
    let mut table = String::from(
        "| Camera | Matched by name | A mean | A p95 | D65 mean | D65 p95 | Third mean | Third p95 | LED-B5 PIXL | LED-B5 LibRaw |\n|---|---|--:|--:|--:|--:|--:|--:|--:|--:|\n",
    );
    for camera in list(db, "cameras")? {
        let fits = list(&camera, "illuminants")?;
        let mut cells = vec![
            word(&camera, "camera")?,
            if list(&camera, "names")?.is_empty() {
                "no".to_string()
            } else {
                "yes".to_string()
            },
        ];
        for light in ["A", "D65", "CoolWhiteFluorescent"] {
            match fits.iter().find(|f| f["light"] == light) {
                Some(f) => {
                    cells.push(number(&f["fit"], "held_out_mean", 3)?);
                    cells.push(number(&f["fit"], "held_out_p95", 3)?);
                }
                None => cells.extend(["-".to_string(), "-".to_string()]),
            }
        }
        let led = &camera["led_b5"];
        for key in ["pixl_mean", "today_mean"] {
            cells.push(match led.is_null() {
                true => "-".to_string(),
                false => number(led, key, 2)?,
            });
        }
        table += &format!("| {} |\n", cells.join(" | "));
    }
    table += "\n| Not held | First miss of the bar |\n|---|---|\n";
    for body in list(db, "not_held")? {
        table += &format!(
            "| {} | {} |\n",
            word(&body, "camera")?,
            word(&body, "reason")?
        );
    }
    let (head, rest) = doc
        .split_once(TABLE.0)
        .ok_or_else(|| format!("the doc has no {} mark", TABLE.0))?;
    let (_, tail) = rest
        .split_once(TABLE.1)
        .ok_or_else(|| format!("the doc has no {} mark after it", TABLE.1))?;
    Ok(format!("{head}{}\n\n{table}\n{}{tail}", TABLE.0, TABLE.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_accuracy_tables_hold_the_databases_figures() {
        let fit = |light: &str, mean: f64, p95: f64| json!({ "light": light, "fit": { "held_out_mean": mean, "held_out_p95": p95 } });
        let db = json!({
            "cameras": [
                { "camera": "Aa 1", "names": [], "led_b5": null,
                  "illuminants": [fit("A", 1.5, 3.25), fit("D65", 1.0, 2.0)] },
                { "camera": "Bb 2", "names": [{}], "led_b5": { "pixl_mean": 1.4, "today_mean": 1.29 },
                  "illuminants": [fit("A", 1.0, 2.0), fit("CoolWhiteFluorescent", 0.5, 0.75), fit("D65", 0.25, 1.0)] },
            ],
            "not_held": [{ "camera": "Cc 3", "reason": "A mean 2.69" }],
        });
        let doc = "before\n<!-- table -->\nold\n<!-- end table -->\nafter\n";
        let got = with_accuracy(doc, &db).unwrap();
        for row in [
            "| Aa 1 | no | 1.500 | 3.250 | 1.000 | 2.000 | - | - | - | - |",
            "| Bb 2 | yes | 1.000 | 2.000 | 0.250 | 1.000 | 0.500 | 0.750 | 1.40 | 1.29 |",
            "| Cc 3 | A mean 2.69 |",
        ] {
            assert!(got.lines().any(|l| l == row), "{row}\n{got}");
        }
        assert!(got.starts_with("before\n<!-- table -->\n"));
        assert!(got.ends_with("<!-- end table -->\nafter\n"));
        assert!(!got.contains("old"));
        assert_eq!(with_accuracy(&got, &db).unwrap(), got);
        assert!(with_accuracy("no marks", &db).is_err());
    }
}
