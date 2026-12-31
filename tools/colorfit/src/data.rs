//! The data `tests/colour/fetch.sh` downloads: rawtoaces-data's JSON (camera
//! sensitivities, training reflectances, illuminants, the observer) and the
//! CIE's CSV tables. Read as the files are; an unexpected shape is an error
//! naming the file.

use std::path::Path;

use serde_json::Value;

use crate::illuminant::DaylightBasis;
use crate::spectrum::{Observer, Spd};

/// A camera's spectral sensitivities, as rawtoaces-data states them.
#[derive(Debug, Clone)]
pub struct Camera {
    pub make: String,
    pub model: String,
    /// Red, green and blue, relative.
    pub sensitivity: [Spd; 3],
}

fn read(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{}: {e} (run `sh tests/colour/fetch.sh`)", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// A file's rows: the wavelength and one value per column.
type Rows = Vec<(f64, Vec<f64>)>;

/// rawtoaces-data's `spectral_data` as the file holds it: the document, the
/// column names and every row, by wavelength.
fn rows(path: &Path) -> Result<(Value, Vec<String>, Rows), String> {
    let doc = read(path)?;
    let at = |what: &str| format!("{}: no {what}", path.display());
    let names: Vec<String> = doc["spectral_data"]["index"]["main"]
        .as_array()
        .ok_or_else(|| at("spectral_data.index.main"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| at("column name"))
        })
        .collect::<Result<_, _>>()?;
    let data = doc["spectral_data"]["data"]["main"]
        .as_object()
        .ok_or_else(|| at("spectral_data.data.main"))?;
    let mut rows: Vec<(f64, Vec<f64>)> = data
        .iter()
        .map(|(nm, v)| {
            let nm: f64 = nm.parse().map_err(|_| at("numeric wavelength"))?;
            let v: Vec<f64> = v
                .as_array()
                .ok_or_else(|| at("sample row"))?
                .iter()
                .map(|x| x.as_f64().ok_or_else(|| at("number")))
                .collect::<Result<_, _>>()?;
            if v.len() != names.len() {
                return Err(format!(
                    "{}: {} values at {nm} nm for {} columns",
                    path.display(),
                    v.len(),
                    names.len()
                ));
            }
            Ok((nm, v))
        })
        .collect::<Result<_, String>>()?;
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok((doc, names, rows))
}

/// rawtoaces-data's `spectral_data`: the column names and, per column, its
/// samples onto the grid.
fn columns(path: &Path) -> Result<(Value, Vec<String>, Vec<Spd>), String> {
    let (doc, names, rows) = rows(path)?;
    let nm: Vec<f64> = rows.iter().map(|r| r.0).collect();
    let spds = (0..names.len())
        .map(|c| {
            let v: Vec<f64> = rows.iter().map(|r| r.1[c]).collect();
            Spd::resample(&nm, &v).map_err(|e| format!("{}: {e}", path.display()))
        })
        .collect::<Result<_, _>>()?;
    Ok((doc, names, spds))
}

/// A camera file (`data/camera/*.json`): its R, G and B columns.
pub fn camera(path: &Path) -> Result<Camera, String> {
    let (doc, names, spds) = columns(path)?;
    if names != ["R", "G", "B"] {
        return Err(format!(
            "{}: columns {names:?}, not R, G, B",
            path.display()
        ));
    }
    let text = |k: &str| doc["header"][k].as_str().unwrap_or_default().to_string();
    let [r, g, b]: [Spd; 3] = spds.try_into().map_err(|_| "three columns".to_string())?;
    Ok(Camera {
        make: text("manufacturer"),
        model: text("model"),
        sensitivity: [r, g, b],
    })
}

/// The CIE 1931 observer file (`data/cmf/cmf_1931.json`, 1 nm), on the
/// grid: its 5 nm samples, taken as they are.
pub fn observer(path: &Path) -> Result<Observer, String> {
    let (_, names, spds) = columns(path)?;
    if names != ["X", "Y", "Z"] {
        return Err(format!(
            "{}: columns {names:?}, not X, Y, Z",
            path.display()
        ));
    }
    let [x, y, z]: [Spd; 3] = spds.try_into().map_err(|_| "three columns".to_string())?;
    Ok(Observer { x, y, z })
}

/// The CIE 1931 observer file's every row as it stands (360–830 nm at
/// 1 nm): the wavelength and X, Y, Z. The spectral locus is drawn from
/// these, where the harness takes the 5 nm samples ([`observer`]).
pub fn observer_table(path: &Path) -> Result<Vec<(f64, [f64; 3])>, String> {
    let (_, names, rows) = rows(path)?;
    if names != ["X", "Y", "Z"] {
        return Err(format!(
            "{}: columns {names:?}, not X, Y, Z",
            path.display()
        ));
    }
    Ok(rows
        .into_iter()
        .map(|(nm, v)| (nm, [v[0], v[1], v[2]]))
        .collect())
}

/// The training reflectances (`data/training/training_spectral.json`), by
/// name, in the file's order.
pub fn reflectances(path: &Path) -> Result<Vec<(String, Spd)>, String> {
    let (_, names, spds) = columns(path)?;
    Ok(names.into_iter().zip(spds).collect())
}

/// A one-column light (`data/illuminant/*.json`), 100 at 560 nm.
pub fn light(path: &Path) -> Result<Spd, String> {
    let (_, _, spds) = columns(path)?;
    match spds.as_slice() {
        [s] => Ok(crate::illuminant::at_560(s)),
        _ => Err(format!(
            "{}: {} columns, not one",
            path.display(),
            spds.len()
        )),
    }
}

/// A CIE CSV table: a wavelength column, then one column per
/// distribution, no header. Every column on the grid.
pub fn cie_csv(path: &Path) -> Result<Vec<Spd>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{}: {e} (run `sh tests/colour/fetch.sh`)", path.display()))?;
    let rows: Vec<Vec<f64>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split(',')
                .map(|v| {
                    v.trim()
                        .parse::<f64>()
                        .map_err(|_| format!("{}: {v:?} is not a number", path.display()))
                })
                .collect()
        })
        .collect::<Result<_, _>>()?;
    let width = rows.first().map_or(0, Vec::len);
    if width < 2 || rows.iter().any(|r| r.len() != width) {
        return Err(format!("{}: ragged rows", path.display()));
    }
    let nm: Vec<f64> = rows.iter().map(|r| r[0]).collect();
    (1..width)
        .map(|c| {
            let v: Vec<f64> = rows.iter().map(|r| r[c]).collect();
            Spd::resample(&nm, &v).map_err(|e| format!("{}: {e}", path.display()))
        })
        .collect()
}

/// The CIE daylight components (`CIE_illum_Dxx_comp.csv`: S0, S1, S2).
pub fn daylight_basis(path: &Path) -> Result<DaylightBasis, String> {
    let [s0, s1, s2]: [Spd; 3] = cie_csv(path)?
        .try_into()
        .map_err(|v: Vec<Spd>| format!("{}: {} columns, not S0 S1 S2", path.display(), v.len()))?;
    Ok(DaylightBasis { s0, s1, s2 })
}

/// The columns of `CIE_illum_LEDs.csv`, in CIE 015:2018 table 12.1's order.
pub const LED_COLUMNS: [&str; 9] = [
    "LED-B1", "LED-B2", "LED-B3", "LED-B4", "LED-B5", "LED-BH1", "LED-RGB1", "LED-V1", "LED-V2",
];

/// The columns of `CIE_illum_FLs.csv`: F1–F12 (CIE 015:2018 table 10.1),
/// then F3.1–F3.15 (tables 10.2, 10.3).
pub fn fl_column(name: &str) -> Option<usize> {
    let n: usize = name.strip_prefix('F')?.parse().ok()?;
    (1..=12).contains(&n).then_some(n - 1)
}

/// A file's SHA-256, lower-case hex, as `tests/colour/fetch.sh` pins it.
pub fn sha256(path: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}
