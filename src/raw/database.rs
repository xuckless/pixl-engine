//! PIXL's camera database (Pass 68): the camera colour
//! [`CameraColour::Pixl`](crate::request::CameraColour::Pixl) develops with,
//! one profile per camera, fitted by PIXL from the cameras' measured
//! spectral sensitivities (`tools/colorfit`, `data/camera-colour/`).
//!
//! Each version is a file embedded as it is committed
//! (`data/camera-colour/v<N>.json`, written by `colorfit database` and held
//! to it by CI) and read on every call that needs it: the engine keeps
//! nothing between calls.
//!
//! **A camera is found by its names, exactly.** A camera format's are
//! LibRaw's own identification of the body (its normalised make and model:
//! one name per body, whatever its market called it), a DNG's its own Make
//! and Model. A version lists, per camera, the names it is known by, each
//! read from LibRaw's source or a real file. A file whose names no entry
//! lists is not in that version; nothing is matched by likeness.

use serde_json::Value;

use crate::error::PixlError;
use crate::request::{CameraProfile, ProfileIlluminant, ProfileLight};
use crate::source_info::{CameraColourInfo, CameraNameForm};

/// Every version this engine holds, oldest first.
pub(crate) const VERSIONS: [u32; 1] = [1];

/// Each version's file, by SHA-256. A version is frozen once committed: a
/// later fit is a new version, never an edit of this one, so a host that
/// states `Pixl { version }` gets the same colour from every engine that
/// holds it.
#[cfg(test)]
const SHA256: [(u32, &str); 1] = [(
    1,
    "286bba517cff9ec42d746d6199c5f9cf9145375f1763e29a80805a659ecebe33",
)];

/// The file of `version`.
fn file(version: u32) -> Option<&'static [u8]> {
    match version {
        1 => Some(include_bytes!("../../data/camera-colour/v1.json")),
        _ => None,
    }
}

/// A camera's names as a file states them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CameraName {
    pub form: CameraNameForm,
    pub make: String,
    pub model: String,
}

impl CameraName {
    /// A name from a file's text: trailing NULs and spaces (TIFF's ASCII
    /// padding) are not part of it. `None` when both are empty.
    pub(crate) fn new(form: CameraNameForm, make: &str, model: &str) -> Option<CameraName> {
        let trim = |s: &str| s.trim_end_matches(['\0', ' ']).to_string();
        let (make, model) = (trim(make), trim(model));
        (!make.is_empty() || !model.is_empty()).then_some(CameraName { form, make, model })
    }

    /// The names, for a message.
    pub(crate) fn describe(&self) -> String {
        let whose = match self.form {
            CameraNameForm::LibRaw => "LibRaw's names",
            CameraNameForm::Exif => "the DNG's Make and Model",
        };
        format!("{whose}: {:?} {:?}", self.make, self.model)
    }
}

/// One camera of a version.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Entry {
    /// The camera as the database names it.
    pub camera: String,
    pub profile: CameraProfile,
}

fn broken(version: u32, detail: impl std::fmt::Display) -> PixlError {
    PixlError::Colour {
        operation: format!("camera database v{version}"),
        detail: detail.to_string(),
    }
}

fn document(version: u32) -> Result<Value, PixlError> {
    let bytes = file(version).ok_or_else(|| {
        PixlError::invalid(
            "raw.colour.version",
            format!("PIXL's camera database has versions {VERSIONS:?}, not {version}"),
        )
    })?;
    let doc: Value = serde_json::from_slice(bytes).map_err(|e| broken(version, e))?;
    if doc.get("version").and_then(Value::as_u64) != Some(u64::from(version)) {
        return Err(broken(version, "the file does not state its own version"));
    }
    Ok(doc)
}

fn matrix(v: &Value) -> Option<[[f64; 3]; 3]> {
    let rows = v.as_array().filter(|r| r.len() == 3)?;
    let mut m = [[0.0; 3]; 3];
    for (r, row) in rows.iter().enumerate() {
        let cells = row.as_array().filter(|c| c.len() == 3)?;
        for (c, cell) in cells.iter().enumerate() {
            m[r][c] = cell.as_f64()?;
        }
    }
    Some(m)
}

fn light(name: &str) -> Option<ProfileLight> {
    Some(match name {
        "A" => ProfileLight::A,
        "D50" => ProfileLight::D50,
        "D65" => ProfileLight::D65,
        "CoolWhiteFluorescent" => ProfileLight::CoolWhiteFluorescent,
        _ => return None,
    })
}

/// A camera of the document as an entry, and the names it is known by.
fn entry(version: u32, camera: &Value) -> Result<(Entry, Vec<CameraName>), PixlError> {
    let name = camera
        .get("camera")
        .and_then(Value::as_str)
        .ok_or_else(|| broken(version, "a camera with no name"))?;
    let at = |what: &str| broken(version, format!("{name}: {what}"));
    let names = camera
        .get("names")
        .and_then(Value::as_array)
        .ok_or_else(|| at("no names"))?
        .iter()
        .map(|n| {
            let form = match n.get("form").and_then(Value::as_str) {
                Some("libraw") => CameraNameForm::LibRaw,
                Some("exif") => CameraNameForm::Exif,
                _ => return Err(at("a name of no known form")),
            };
            let text = |k: &str| n.get(k).and_then(Value::as_str).ok_or_else(|| at("a name"));
            CameraName::new(form, text("make")?, text("model")?).ok_or_else(|| at("an empty name"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let illuminants = camera
        .get("illuminants")
        .and_then(Value::as_array)
        .ok_or_else(|| at("no calibrations"))?
        .iter()
        .map(|c| {
            Ok(ProfileIlluminant {
                light: c
                    .get("light")
                    .and_then(Value::as_str)
                    .and_then(light)
                    .ok_or_else(|| at("a calibration's light"))?,
                color_matrix: c
                    .get("color_matrix")
                    .and_then(matrix)
                    .ok_or_else(|| at("a colour matrix"))?,
                camera_calibration: None,
                forward_matrix: Some(
                    c.get("forward_matrix")
                        .and_then(matrix)
                        .ok_or_else(|| at("a forward matrix"))?,
                ),
            })
        })
        .collect::<Result<Vec<_>, PixlError>>()?;
    Ok((
        Entry {
            camera: name.to_string(),
            profile: CameraProfile {
                illuminants,
                analog_balance: None,
            },
        },
        names,
    ))
}

/// Every camera of `version`, with its names.
pub(crate) fn cameras(version: u32) -> Result<Vec<(Entry, Vec<CameraName>)>, PixlError> {
    let doc = document(version)?;
    doc.get("cameras")
        .and_then(Value::as_array)
        .ok_or_else(|| broken(version, "no cameras"))?
        .iter()
        .map(|c| entry(version, c))
        .collect()
}

/// The camera `name` names in `version`, if that version holds it.
pub(crate) fn find(version: u32, name: &CameraName) -> Result<Option<Entry>, PixlError> {
    Ok(cameras(version)?
        .into_iter()
        .find(|(_, names)| names.contains(name))
        .map(|(e, _)| e))
}

/// The camera `name` names in `version`, refused by `raw.colour` (naming
/// the camera) when the version does not hold it.
pub(crate) fn require(version: u32, name: Option<&CameraName>) -> Result<Entry, PixlError> {
    let Some(name) = name else {
        return Err(PixlError::invalid(
            "raw.colour",
            format!(
                "this file names no camera, so PIXL's camera database v{version} cannot hold it — use CameraColour::Container or a stated profile"
            ),
        ));
    };
    find(version, name)?.ok_or_else(|| {
        PixlError::invalid(
            "raw.colour",
            format!(
                "PIXL's camera database v{version} does not hold this camera ({}) — use CameraColour::Container or a stated profile",
                name.describe()
            ),
        )
    })
}

/// What `probe` reports: the names, and which versions hold the camera
/// (the white under the newest is the caller's to fill:
/// `crate::raw::probe`).
pub(crate) fn info(name: Option<&CameraName>) -> Result<Option<CameraColourInfo>, PixlError> {
    let Some(name) = name else {
        return Ok(None);
    };
    let mut versions = Vec::new();
    let mut camera = None;
    for v in VERSIONS {
        if let Some(e) = find(v, name)? {
            versions.push(v);
            camera = Some(e.camera);
        }
    }
    Ok(Some(CameraColourInfo {
        form: name.form,
        make: name.make.clone(),
        model: name.model.clone(),
        pixl_versions: versions,
        pixl_camera: camera,
        as_shot_white: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::CameraColour;

    #[test]
    fn every_entry_is_a_profile_a_request_could_state() {
        for v in VERSIONS {
            let cameras = cameras(v).unwrap();
            assert!(!cameras.is_empty());
            let mut seen: Vec<&CameraName> = Vec::new();
            for (e, names) in &cameras {
                CameraColour::Stated(e.profile.clone())
                    .check("raw.colour")
                    .unwrap_or_else(|err| panic!("v{v} {}: {err}", e.camera));
                for n in names {
                    assert!(!seen.contains(&n), "v{v}: {n:?} names two cameras");
                    seen.push(n);
                }
            }
        }
    }

    #[test]
    fn a_name_is_matched_exactly_and_padding_is_not_part_of_it() {
        let name =
            |make: &str, model: &str| CameraName::new(CameraNameForm::LibRaw, make, model).unwrap();
        let r5 = find(1, &name("Canon", "EOS R5")).unwrap().unwrap();
        assert_eq!(r5.camera, "Canon EOS R5");
        assert_eq!(find(1, &name("Canon ", "EOS R5\0\0")).unwrap(), Some(r5));
        // Another form, another case, a prefix: nothing.
        let exif = CameraName::new(CameraNameForm::Exif, "Canon", "EOS R5").unwrap();
        assert_eq!(find(1, &exif).unwrap(), None);
        assert_eq!(find(1, &name("canon", "EOS R5")).unwrap(), None);
        assert_eq!(
            find(1, &name("Canon", "EOS R")).unwrap().unwrap().camera,
            "Canon EOS R"
        );
        assert_eq!(find(1, &name("Canon", "EOS R50")).unwrap(), None);
        assert!(CameraName::new(CameraNameForm::Exif, " ", "\0").is_none());
    }

    #[test]
    fn every_version_is_the_file_it_was() {
        use sha2::Digest;
        assert_eq!(SHA256.map(|(v, _)| v), VERSIONS);
        for (v, want) in SHA256 {
            let bytes = file(v).unwrap();
            let got: String = sha2::Sha256::digest(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(got, want, "v{v} has changed: a new fit is a new version");
        }
    }

    #[test]
    fn a_version_the_engine_does_not_hold_is_refused_by_field() {
        match cameras(2) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "raw.colour.version"),
            other => panic!("{other:?}"),
        }
    }
}
