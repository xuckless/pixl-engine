//! `colorfit`: the camera-colour tooling's command line (dev only; never
//! shipped). Every path is stated; nothing has a default.
//!
//! ```text
//! colorfit lights <data dir> <out dir>
//! colorfit cameras <data dir> <colordata.cpp> <out.json>
//! colorfit database <data dir> <out.json>
//! colorfit pixlrgb <data dir> <out.json>
//! colorfit accuracy <database.json> <doc.md>
//! ```
//!
//! - `lights` writes the eight lights the harness measures under, as
//!   colorfit computes them, in rawtoaces-data's illuminant format
//!   (`pixl-<name>.json`, its `header.type` the file's stem), so that
//!   rawtoaces can be run on exactly the same spectra
//!   (`tools/colorfit/rawtoaces/`).
//! - `cameras` writes, for every body rawtoaces-data measures, what it was
//!   fitted from and what was fitted, for later passes to reread (PixlRGB's
//!   gamut may be fitted to what the cameras see): the camera's raw
//!   response to every patch under every light and its neutral there, its
//!   response to each 5 nm band of a flat spectrum (its sensitivities: the
//!   most saturated stimuli there are), where each calibration puts those
//!   bands (the spectral locus as the profiled camera sees it, beside the
//!   observer's), the A, D65 and D50 calibrations and the third one under
//!   fluorescent and LED light ([`fit::FLUORESCENT_AND_LED`]), and LibRaw's
//!   Adobe matrix where it has one.
//!
//! - `database` writes PIXL's camera database ([`colorfit::database`]):
//!   `data/camera-colour/v1.json` is its output, and CI's lint job writes it
//!   again and fails on a difference.
//!
//! - `pixlrgb` writes PixlRGB's five candidate primaries
//!   ([`colorfit::pixlrgb`]) with the area each simplex start reached, and
//!   each candidate's and each reference space's figures: the visible
//!   range covered and the share that is not a colour (u′v′ and xy), the
//!   luminance weights and one 8- and 16-bit code step on the 2.2 curve.
//!   A chart page can be built from
//!   it.
//! - `accuracy` writes a database's per-camera ΔE2000 tables into the doc
//!   that holds its two table marks
//!   (`docs/engine/camera-colour-accuracy.md`).
//!
//! `<data dir>` is `tests/colour` after `sh tests/colour/fetch.sh`;
//! `<colordata.cpp>` is `libraw-src/LibRaw/src/tables/colordata.cpp`.

use std::path::Path;
use std::process::ExitCode;

use serde_json::{Value, json};

use colorfit::harness::{self, Setup};
use colorfit::spectrum::{self, LEN, Spd};
use colorfit::{data, fit, libraw, matrix, pixlrgb};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["lights", data, out] => lights(Path::new(data), Path::new(out)),
        ["cameras", data, table, out] => cameras(Path::new(data), Path::new(table), Path::new(out)),
        ["database", data, dir] => database(Path::new(data), Path::new(dir)),
        ["pixlrgb", data, out] => primaries(Path::new(data), Path::new(out)),
        ["accuracy", database, doc] => accuracy(Path::new(database), Path::new(doc)),
        _ => Err("usage: colorfit lights <data dir> <out dir>\n       \
             colorfit cameras <data dir> <colordata.cpp> <out.json>\n       \
             colorfit database <data dir> <out dir>\n       \
             colorfit pixlrgb <data dir> <out.json>\n       \
             colorfit accuracy <database.json> <doc.md>"
            .to_string()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("colorfit: {e}");
            ExitCode::FAILURE
        }
    }
}

fn write(path: &Path, value: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

/// A file-safe stem for a light's name.
fn stem(name: &str) -> String {
    let mut s: String = name
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    format!("pixl-{}", s.trim_matches('-'))
}

fn lights(dir: &Path, out: &Path) -> Result<(), String> {
    let setup = Setup::load(dir)?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for light in &setup.lights {
        let name = stem(&light.name);
        let samples: serde_json::Map<String, Value> = (0..LEN)
            .map(|i| (format!("{}", Spd::wavelength(i)), json!([light.spd.0[i]])))
            .collect();
        let doc = json!({
            "header": {
                "schema_version": "1.0.0",
                "type": name,
                "description": format!("{} as PIXL's colorfit computes it", light.name),
                "document_creator": "PIXL colorfit",
                "license": "the CIE's data as the README states",
            },
            "spectral_data": {
                "units": "relative",
                "index": { "main": ["power"] },
                "data": { "main": samples },
            },
        });
        write(&out.join(format!("{name}.json")), &doc)?;
    }
    Ok(())
}

fn m3(m: &matrix::M3) -> Value {
    json!(m)
}

fn calibration(c: &fit::Calibration) -> Value {
    json!({
        "color_matrix": m3(&c.color_matrix),
        "forward_matrix": m3(&c.forward_matrix),
        "neutral": c.neutral,
        "white_xyz": c.white,
        "regression": m3(&c.regression),
        "training_mean_regression": c.regression_mean,
        "training_mean_fitted": c.fitted.mean,
        "evaluations": c.fitted.evaluations,
    })
}

fn cameras(dir: &Path, table: &Path, out: &Path) -> Result<(), String> {
    let setup = Setup::load(dir)?;
    let table = libraw::table(table)?;
    let chart = &setup.chart;
    let patches: Vec<usize> = (0..chart.reflectances.len())
        .filter(|&i| chart.training(i))
        .collect();
    let d50 = fit::d50();
    let mut bodies = Vec::new();
    for body in libraw::BODIES {
        let path = dir.join(body.file);
        let camera = data::camera(&path)?;
        let s = &camera.sensitivity;
        let training = |name: &str| -> Result<fit::Training, String> {
            let light = setup
                .light(name)
                .ok_or_else(|| format!("no light {name}"))?;
            Ok(fit::Training::new(
                s,
                &setup.observer,
                &light.spd,
                chart,
                &patches,
            ))
        };
        let mut calibrations = serde_json::Map::new();
        let mut locus = serde_json::Map::new();
        let mut fitted = Vec::new();
        for name in ["A", "D65", "D50"] {
            fitted.push((name.to_string(), fit::calibrate(&training(name)?)));
        }
        fitted.push(("third".to_string(), fit::third(s, &setup, &patches)?));
        for (name, c) in &fitted {
            calibrations.insert(name.clone(), calibration(c));
            // Each 5 nm band of a flat spectrum, white-balanced by this
            // calibration's neutral and taken to XYZ D50 by its forward
            // matrix: chromaticities, where the band has any response.
            let xy: Vec<Value> = (0..LEN)
                .map(|i| {
                    let raw: [f64; 3] = std::array::from_fn(|c| s[c].0[i]);
                    let xyz = matrix::apply(
                        &c.forward_matrix,
                        std::array::from_fn(|k| raw[k] / c.neutral[k]),
                    );
                    let sum: f64 = xyz.iter().sum();
                    if sum.abs() > 1e-12 {
                        json!(spectrum::xy(xyz))
                    } else {
                        Value::Null
                    }
                })
                .collect();
            locus.insert(name.clone(), json!(xy));
        }
        let mut responses = serde_json::Map::new();
        for light in &setup.lights {
            let exposure = harness::expose(s, &light.spd, chart);
            let raw: Vec<[f64; 3]> = chart
                .reflectances
                .iter()
                .map(|r| harness::response(s, &light.spd, r))
                .collect();
            responses.insert(
                light.name.clone(),
                json!({ "raw": raw, "neutral": exposure.neutral }),
            );
        }
        let adobe = body.libraw.and_then(|(maker, model)| {
            libraw::adobe_matrix(&table, maker, model).map(|(index, cm)| {
                json!({
                    "maker": maker,
                    "model": model,
                    "entry": table[index].prefix,
                    "color_matrix": m3(&cm),
                })
            })
        });
        bodies.push(json!({
            "file": body.file,
            "sha256": data::sha256(&path)?,
            "make": camera.make,
            "model": camera.model,
            "writes_dng": body.writes_dng,
            "libraw": adobe,
            "sensitivity": [s[0].0.to_vec(), s[1].0.to_vec(), s[2].0.to_vec()],
            "responses": responses,
            "calibrations": calibrations,
            "spectral_locus_xy_d50": locus,
        }));
    }
    let observer_locus: Vec<[f64; 2]> = (0..LEN)
        .map(|i| {
            spectrum::xy([
                setup.observer.x.0[i],
                setup.observer.y.0[i],
                setup.observer.z.0[i],
            ])
        })
        .collect();
    let doc = json!({
        "generator": format!("colorfit {}", env!("CARGO_PKG_VERSION")),
        "method": "P-2013-001 §4.7 with Bradford to D50; mean CIEDE2000 minimised (tools/colorfit/src/fit.rs)",
        "pcs_white_xy": fit::D50,
        "pcs_white_xyz": d50,
        "wavelengths_nm": (0..LEN).map(Spd::wavelength).collect::<Vec<_>>(),
        "observer_locus_xy": observer_locus,
        "lights": setup.lights.iter().map(|l| json!({
            "name": l.name,
            "white_xyz": setup.observer.white(&l.spd),
            "xy": spectrum::xy(setup.observer.white(&l.spd)),
        })).collect::<Vec<_>>(),
        "patches": chart.names,
        "held_out": (0..chart.reflectances.len()).filter(|&i| chart.held_out(i)).collect::<Vec<_>>(),
        "third_calibration": {
            "lights": fit::FLUORESCENT_AND_LED,
            "color_matrix_for": fit::FLUORESCENT_AND_LED[0],
        },
        "cameras": bodies,
    });
    write(out, &doc)
}

/// `colorfit database <data dir> <out dir>`: the newest version of PIXL's
/// camera database, `<out dir>/v<VERSION>.json`. Older versions are frozen
/// files, never written again.
fn database(data: &Path, dir: &Path) -> Result<(), String> {
    let text = colorfit::database::text(&colorfit::database::document(data)?)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let out = dir.join(format!("v{}.json", colorfit::database::VERSION));
    std::fs::write(&out, text).map_err(|e| format!("{}: {e}", out.display()))
}

fn accuracy(database: &Path, doc: &Path) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
    };
    let db = serde_json::from_str(&read(database)?)
        .map_err(|e| format!("{}: {e}", database.display()))?;
    let text = colorfit::database::with_accuracy(&read(doc)?, &db)?;
    std::fs::write(doc, text).map_err(|e| format!("{}: {e}", doc.display()))
}

fn primaries(dir: &Path, out: &Path) -> Result<(), String> {
    use pixlrgb::{Plane, Xy};
    let rows = pixlrgb::table(dir)?;
    let range: Vec<Xy> = rows.iter().map(|r| r.1).collect();
    let figures = |p: [Xy; 3]| {
        let (u, x) = (
            pixlrgb::shares(p, &range, Plane::Uv),
            pixlrgb::shares(p, &range, Plane::Xy),
        );
        let step = |bits| {
            pixlrgb::code_step(p, bits)
                .map(|s| json!({ "mean": s.mean, "max": s.max, "measured": s.measured }))
        };
        let outside = range.iter().filter(|&&q| !pixlrgb::holds(p, q)).count();
        json!({
            "holds_every_colour": outside == 0,
            "table_rows_outside": outside,
            "margin_xy": pixlrgb::margin(p, &range),
            "covered": { "uv": u.covered, "xy": x.covered },
            "not_a_colour": { "uv": u.not_a_colour, "xy": x.not_a_colour },
            "relative_area": { "uv": u.relative, "xy": x.relative },
            "luminance": pixlrgb::luminance(p),
            "code_step_8": step(8),
            "code_step_16": step(16),
        })
    };
    let candidates: Vec<Value> = pixlrgb::candidates(dir)?
        .into_iter()
        .map(|c| {
            json!({
                "id": c.id,
                "name": c.name,
                "plane": c.plane.name(),
                "with_tungsten": c.with_tungsten,
                "y_non_negative": c.y_non_negative,
                "with_standards": c.with_standards,
                "chosen": c.id == pixlrgb::CHOSEN,
                "margin_over_standard_primaries": pixlrgb::margin(c.primaries, &pixlrgb::standard_primaries()),
                "primaries": { "red": c.primaries[0], "green": c.primaries[1], "blue": c.primaries[2] },
                "area_found": c.found.area,
                "area_each_start_reached": c.found.starts,
                "figures": figures(c.primaries),
            })
        })
        .collect();
    let references: Vec<Value> = pixlrgb::REFERENCES
        .iter()
        .map(|(name, p)| json!({ "name": name, "primaries": p, "figures": figures(*p) }))
        .collect();
    write(
        out,
        &json!({
            "white": pixlrgb::D65,
            "visible_range": format!(
                "the convex hull of the CIE 1931 2° table, {}–{} nm, {} rows",
                rows.first().map_or(0.0, |r| r.0),
                rows.last().map_or(0.0, |r| r.0),
                rows.len()
            ),
            "candidates": candidates,
            "chosen": pixlrgb::CHOSEN,
            "guard_range": pixlrgb::guard_range(dir)?,
            "references": references,
        }),
    )
}
