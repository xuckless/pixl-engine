//! rawtoaces' own answer for the same cameras under the same lights, the
//! cross-check of Pass 69: `tools/colorfit/rawtoaces/idt.json`, which
//! `tools/colorfit/rawtoaces/run.sh` writes with rawtoaces 2.2.2's spectral
//! solver (Apache-2.0) fed colorfit's own A and D65.
//!
//! rawtoaces fits the same thing by another road: a 3 × 3 whose rows sum to
//! 1, from its white-balanced camera to ACES 2065-1, minimising the summed
//! squares of CIE 1976 Lab differences over all 190 training patches, its
//! targets adapted to the ACES white by CAT02. `camera_to_xyz` takes that
//! answer back to XYZ under the light (CAT02 from the ACES white to the
//! light's), so it can be adapted to the harness's output white like
//! anything else.

use std::path::Path;

use serde_json::Value;

use crate::matrix::{self, M3};

/// rawtoaces' fit of one camera under one light.
#[derive(Debug, Clone)]
pub struct Fit {
    /// The light's white at `Y = 1`, as rawtoaces integrates it.
    pub light_white: [f64; 3],
    /// Its white-balance multipliers (green 1).
    pub wb_multipliers: [f64; 3],
    /// The IDT: white-balanced camera → ACES 2065-1.
    pub idt: M3,
    /// Raw camera → XYZ under the light (`Y = 1` at the light's white, up
    /// to the overall scale rawtoaces' white balance leaves).
    pub camera_to_xyz: M3,
}

impl Fit {
    /// What rawtoaces makes of raw response `raw`, adapted by Bradford from
    /// the light's white to `white` (both XYZ): the harness's frame.
    pub fn render(&self, raw: [f64; 3], white: [f64; 3]) -> [f64; 3] {
        let adapt = matrix::bradford(self.light_white, white);
        matrix::apply(&adapt, matrix::apply(&self.camera_to_xyz, raw))
    }
}

/// One camera's fits under A and D65.
#[derive(Debug, Clone)]
pub struct Camera {
    pub file: String,
    pub a: Fit,
    pub d65: Fit,
}

fn vector(v: &Value, what: &str) -> Result<[f64; 3], String> {
    let a = v.as_array().filter(|a| a.len() == 3).ok_or(what)?;
    let mut out = [0.0; 3];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64().ok_or(what)?;
    }
    Ok(out)
}

fn matrix3(v: &Value, what: &str) -> Result<M3, String> {
    let rows = v.as_array().filter(|a| a.len() == 3).ok_or(what)?;
    Ok([
        vector(&rows[0], what)?,
        vector(&rows[1], what)?,
        vector(&rows[2], what)?,
    ])
}

fn fit(v: &Value, what: &str) -> Result<Fit, String> {
    Ok(Fit {
        light_white: vector(&v["light_white_xyz"], what)?,
        wb_multipliers: vector(&v["wb_multipliers"], what)?,
        idt: matrix3(&v["idt"], what)?,
        camera_to_xyz: matrix3(&v["camera_to_xyz"], what)?,
    })
}

pub fn read(path: &Path) -> Result<Vec<Camera>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    doc["cameras"]
        .as_array()
        .ok_or_else(|| format!("{}: no cameras", path.display()))?
        .iter()
        .map(|c| {
            let file = c["file"].as_str().ok_or("a camera without a file")?;
            Ok(Camera {
                file: file.to_string(),
                a: fit(&c["A"], &format!("{file} under A"))?,
                d65: fit(&c["D65"], &format!("{file} under D65"))?,
            })
        })
        .collect()
}
