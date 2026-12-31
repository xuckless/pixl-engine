//! LibRaw's colour table: the one matrix per camera that `CameraColour::
//! Container` develops a camera format with (Adobe's D65 matrices, as
//! LibRaw states). Read from the vendored source
//! (`libraw-src/LibRaw/src/tables/colordata.cpp`, `LibRaw::adobe_coeff`)
//! for the colour epic's baseline, never shipped; and the explicit table of
//! which LibRaw name each rawtoaces-data camera is ([`BODIES`]).

use std::path::Path;

use crate::matrix::M3;

/// One entry of `adobe_coeff`'s table, in its order.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    /// The maker's enumerator less `LIBRAW_CAMERAMAKER_` (`"Canon"`).
    pub maker: String,
    /// The model prefix the entry matches.
    pub prefix: String,
    /// XYZ → camera × 10 000, row-major (9 values, or 12 for four colours);
    /// all zero where the entry sets only levels.
    pub trans: Vec<i32>,
}

/// The table: every entry outside a preprocessor block (`#ifdef …
/// #endif`, which PIXL's build leaves undefined), comments removed.
pub fn table(path: &Path) -> Result<Vec<Entry>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let at = |what: &str| format!("{}: {what}", path.display());
    let start = text
        .find("table[] = {")
        .ok_or_else(|| at("no `table[] = {`"))?;
    let end = start
        + text[start..]
            .find("\n  };")
            .ok_or_else(|| at("no end of the table"))?;
    // Comments and preprocessor blocks out, line by line.
    let mut body = String::new();
    let mut depth = 0usize;
    let mut in_block_comment = false;
    for line in text[start + "table[] = {".len()..end].lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("#if") {
            depth += 1;
            continue;
        }
        if trimmed.starts_with("#endif") {
            depth = depth
                .checked_sub(1)
                .ok_or_else(|| at("an unmatched #endif"))?;
            continue;
        }
        if trimmed.starts_with('#') {
            return Err(at(&format!("an unexpected directive: {trimmed}")));
        }
        if depth > 0 {
            continue;
        }
        let mut rest = line;
        let mut kept = String::new();
        loop {
            if in_block_comment {
                match rest.find("*/") {
                    Some(i) => {
                        rest = &rest[i + 2..];
                        in_block_comment = false;
                    }
                    None => break,
                }
            } else {
                let line_comment = rest.find("//").unwrap_or(usize::MAX);
                let block = rest.find("/*").unwrap_or(usize::MAX);
                if line_comment == usize::MAX && block == usize::MAX {
                    kept += rest;
                    break;
                }
                if line_comment < block {
                    kept += &rest[..line_comment];
                    break;
                }
                kept += &rest[..block];
                rest = &rest[block + 2..];
                in_block_comment = true;
            }
        }
        body += &kept;
        body.push('\n');
    }
    if depth != 0 {
        return Err(at("an unclosed #if"));
    }

    let mut entries = Vec::new();
    let mut rest = body.as_str();
    const MAKER: &str = "LIBRAW_CAMERAMAKER_";
    while let Some(i) = rest.find(MAKER) {
        rest = &rest[i + MAKER.len()..];
        let maker_end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .ok_or_else(|| at("a maker at the end"))?;
        let maker = rest[..maker_end].to_string();
        rest = &rest[maker_end..];
        let q1 = rest
            .find('"')
            .ok_or_else(|| at(&format!("{maker}: no prefix")))?;
        let q2 = rest[q1 + 1..]
            .find('"')
            .ok_or_else(|| at(&format!("{maker}: an open prefix")))?;
        let prefix = rest[q1 + 1..q1 + 1 + q2].to_string();
        rest = &rest[q1 + q2 + 2..];
        let open = rest
            .find('{')
            .ok_or_else(|| at(&format!("{maker} {prefix}: no matrix")))?;
        let levels: Vec<&str> = rest[..open]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if levels.len() != 2 {
            return Err(at(&format!("{maker} {prefix}: levels {levels:?}")));
        }
        let close = rest[open..]
            .find('}')
            .ok_or_else(|| at(&format!("{maker} {prefix}: an open matrix")))?;
        let trans: Vec<i32> = rest[open + 1..open + close]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse()
                    .map_err(|_| at(&format!("{maker} {prefix}: {s:?} is not an integer")))
            })
            .collect::<Result<_, _>>()?;
        if !(trans.len() == 9 || trans.len() == 12 || trans.iter().all(|&v| v == 0)) {
            return Err(at(&format!(
                "{maker} {prefix}: {} matrix values",
                trans.len()
            )));
        }
        rest = &rest[open + close + 1..];
        entries.push(Entry {
            maker,
            prefix,
            trans,
        });
    }
    Ok(entries)
}

/// What `adobe_coeff` finds for LibRaw's normalised model name: the first
/// entry of `maker` whose prefix begins `model` (ignoring case; an empty
/// prefix matches any model), and its matrix as XYZ → camera when the entry
/// has a three-colour one. `None`: no entry, or one without a three-colour
/// matrix.
pub fn adobe_matrix(table: &[Entry], maker: &str, model: &str) -> Option<(usize, M3)> {
    let (index, entry) = table.iter().enumerate().find(|(_, e)| {
        e.maker == maker
            && model.len() >= e.prefix.len()
            && model.as_bytes()[..e.prefix.len()].eq_ignore_ascii_case(e.prefix.as_bytes())
    })?;
    if entry.trans.len() != 9 || entry.trans[0] == 0 {
        return None;
    }
    // LibRaw divides in single precision (`trans[j] / 10000.f`).
    let m = std::array::from_fn(|r| {
        std::array::from_fn(|c| f64::from(entry.trans[r * 3 + c] as f32 / 10000.0f32))
    });
    Some((index, m))
}

/// A camera rawtoaces-data measures, and the name LibRaw knows it by.
#[derive(Debug, Clone, Copy)]
pub struct Body {
    /// rawtoaces-data's file (`data/camera/<file>`).
    pub file: &'static str,
    /// LibRaw's maker (`LIBRAW_CAMERAMAKER_<maker>`) and normalised model,
    /// what `adobe_coeff` is called with; `None` where LibRaw's table has no
    /// entry for the camera.
    pub libraw: Option<(&'static str, &'static str)>,
    /// Whether the camera writes DNG, whose own ColorMatrix `Container`
    /// develops with in place of LibRaw's table.
    pub writes_dng: bool,
}

const fn body(file: &'static str, maker: &'static str, model: &'static str) -> Body {
    Body {
        file,
        libraw: Some((maker, model)),
        writes_dng: false,
    }
}

/// Every camera rawtoaces-data measures (its commit `e9b8503`), with
/// LibRaw's name for it. Stated, never guessed: a name here is the one
/// LibRaw's identification gives the camera's own files (its normalised
/// model: Canon's Rebel and Kiss names become the EOS number, so the
/// Digital Rebel XTi is `EOS 400D` and the EOS 200D II is `EOS 250D`).
pub const BODIES: [Body; 52] = [
    Body {
        file: "ARRI_D21_380_780_5.json",
        libraw: None,
        writes_dng: false,
    },
    Body {
        file: "Arashi_Vision_Insta360_X5_380_780_5.json",
        libraw: None,
        writes_dng: true,
    },
    body(
        "Canon_Digital_Rebel_XTi_380_780_5.json",
        "Canon",
        "EOS 400D",
    ),
    body(
        "Canon_EOS-1D_X_Mark_II_380_780_5.json",
        "Canon",
        "EOS-1D X Mark II",
    ),
    body(
        "Canon_EOS-1Ds_Mark_III_380_780_5.json",
        "Canon",
        "EOS-1Ds Mark III",
    ),
    body(
        "Canon_EOS-1Ds_Mark_II_380_780_5.json",
        "Canon",
        "EOS-1Ds Mark II",
    ),
    body("Canon_EOS_100D_380_780_5.json", "Canon", "EOS 100D"),
    body("Canon_EOS_200D_380_780_5.json", "Canon", "EOS 200D"),
    body("Canon_EOS_200D_II_380_780_5.json", "Canon", "EOS 250D"),
    body("Canon_EOS_5DS_380_780_5.json", "Canon", "EOS 5DS"),
    body("Canon_EOS_5D_380_780_5.json", "Canon", "EOS 5D"),
    body(
        "Canon_EOS_5D_Mark_III_380_780_5.json",
        "Canon",
        "EOS 5D Mark III",
    ),
    body(
        "Canon_EOS_5D_Mark_II_380_780_5.json",
        "Canon",
        "EOS 5D Mark II",
    ),
    body(
        "Canon_EOS_5D_Mark_IV_380_780_5.json",
        "Canon",
        "EOS 5D Mark IV",
    ),
    body("Canon_EOS_600D_380_780_5.json", "Canon", "EOS 600D"),
    body("Canon_EOS_M_380_780_5.json", "Canon", "EOS M"),
    body("Canon_EOS_R10_380_780_5.json", "Canon", "EOS R10"),
    body("Canon_EOS_R5_380_780_5.json", "Canon", "EOS R5"),
    body("Canon_EOS_R5m2_380_780_5.json", "Canon", "EOS R5 Mark II"),
    body("Canon_EOS_R6_380_780_5.json", "Canon", "EOS R6"),
    body("Canon_EOS_R6m2_380_780_5.json", "Canon", "EOS R6 Mark II"),
    body("Canon_EOS_RP_380_780_5.json", "Canon", "EOS RP"),
    body("Canon_EOS_R_380_780_5.json", "Canon", "EOS R"),
    body(
        "Canon_PowerShot_S90_380_780_5.json",
        "Canon",
        "PowerShot S90",
    ),
    body("Fujifilm_GFX_100_380_780_5.json", "Fujifilm", "GFX 100"),
    body("Fujifilm_X-T3_380_780_5.json", "Fujifilm", "X-T3"),
    body("Fujifilm_X-T4_380_780_5.json", "Fujifilm", "X-T4"),
    Body {
        file: "Hasselblad_L1D-20c_380_780_5.json",
        libraw: Some(("Hasselblad", "L1D-20c")),
        writes_dng: true,
    },
    Body {
        file: "Hasselblad_L2D-20c_380_780_5.json",
        libraw: None,
        writes_dng: true,
    },
    body("Nikon_D200_380_780_5.json", "Nikon", "D200"),
    body("Nikon_D3300_380_780_5.json", "Nikon", "D3300"),
    body("Nikon_D5100_380_780_5.json", "Nikon", "D5100"),
    body("Nikon_D5300_380_780_5.json", "Nikon", "D5300"),
    body("Nikon_D7000_380_780_5.json", "Nikon", "D7000"),
    body("Nikon_D700_380_780_5.json", "Nikon", "D700"),
    body("Nikon_D70_380_780_5.json", "Nikon", "D70"),
    body("Nikon_D800E_380_780_5.json", "Nikon", "D800E"),
    body("Nikon_D810_380_780_5.json", "Nikon", "D810"),
    body("Nikon_D850_380_780_5.json", "Nikon", "D850"),
    body("Nikon_Z_f_380_780_5.json", "Nikon", "Z f"),
    body("Panasonic_DC-GX9_380_780_5.json", "Panasonic", "DC-GX9"),
    body("Sony_DSC-RX100M4_380_780_5.json", "Sony", "DSC-RX100M4"),
    body("Sony_ILCE-6400_380_780_5.json", "Sony", "ILCE-6400"),
    body("Sony_ILCE-7CM2_380_780_5.json", "Sony", "ILCE-7CM2"),
    body("Sony_ILCE-7M3_380_780_5.json", "Sony", "ILCE-7M3"),
    body("Sony_ILCE-7M4_380_780_5.json", "Sony", "ILCE-7M4"),
    body("Sony_ILCE-7RM2_380_780_5.json", "Sony", "ILCE-7RM2"),
    body("Sony_ILCE-7RM3_380_780_5.json", "Sony", "ILCE-7RM3"),
    body("Sony_ILCE-7RM4_380_780_5.json", "Sony", "ILCE-7RM4"),
    body("Sony_ILCE-7SM2_380_780_5.json", "Sony", "ILCE-7SM2"),
    body("Sony_ILCE-7SM3_380_780_5.json", "Sony", "ILCE-7SM3"),
    body("Sony_ILCE-9_380_780_5.json", "Sony", "ILCE-9"),
];
