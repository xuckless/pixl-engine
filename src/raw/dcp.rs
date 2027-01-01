//! DNG Camera Profiles (`.dcp`, E21, 0.21.0): reading one into
//! [`DcpProfile`], the data a host states as `CameraColour::Dcp`.
//!
//! A DCP is a TIFF-structured file with the magic `IIRC` (`MMCR` big
//! endian) in place of 42, holding one directory of DNG's camera-profile
//! tags (DNG 1.7.1 chapter 6). [`read_camera_profile`] reads it whole and
//! keeps every number as stored; nothing is checked against a camera — the
//! profile's `unique_camera_model` is for the host to compare with
//! `SourceInfo`, as the engine never picks or matches a profile.
//!
//! What a develop does with each part is [`DcpProfile`]'s contract.

use crate::dng::container::{Ifd, Tiff};
use crate::error::PixlError;
use crate::request::{CameraProfile, ProfileIlluminant, ProfileLight};

mod tag {
    pub const UNIQUE_CAMERA_MODEL: u16 = 50708;
    pub const COLOR_MATRIX: [u16; 3] = [50721, 50722, 52531];
    pub const CALIBRATION_ILLUMINANT: [u16; 3] = [50778, 50779, 52529];
    pub const ILLUMINANT_DATA: [u16; 3] = [52533, 52534, 52535];
    pub const FORWARD_MATRIX: [u16; 3] = [50964, 50965, 52532];
    pub const PROFILE_CALIBRATION_SIGNATURE: u16 = 50932;
    pub const PROFILE_NAME: u16 = 50936;
    pub const HUE_SAT_MAP_DIMS: u16 = 50937;
    pub const HUE_SAT_MAP_DATA: [u16; 3] = [50938, 50939, 52537];
    pub const TONE_CURVE: u16 = 50940;
    pub const COPYRIGHT: u16 = 50942;
    pub const LOOK_TABLE_DIMS: u16 = 50981;
    pub const LOOK_TABLE_DATA: u16 = 50982;
    pub const HUE_SAT_MAP_ENCODING: u16 = 51107;
    pub const LOOK_TABLE_ENCODING: u16 = 51108;
    pub const BASELINE_EXPOSURE_OFFSET: u16 = 51109;
}

/// A DNG camera profile, as a `.dcp` file holds it and as a request states
/// it (`CameraColour::Dcp`): stated data, so a recipe reproduces without
/// the file. [`read_camera_profile`] makes one; a host may also build or
/// edit one.
///
/// **What a develop does with it** (`RawMode::Scene`):
/// - `camera`: the matrices, exactly as `CameraColour::Stated` takes them
///   (the same two paths, the same weighting at the white's temperature),
///   with the file's own AnalogBalance (how its samples were stored, which
///   belongs to the file; a DCP holds none, so `camera.analog_balance` is
///   refused unless `None`). A DCP without tables develops as `Stated` with
///   its `camera` does, to the bit, on a file with no AnalogBalance.
/// - `hue_sat_maps` and `look_table`: run in the develop straight after the
///   camera → working-space matrix, per pixel, in linear ProPhoto D50 (DNG's
///   own space), the HueSatMap first: DNG chapter 6's table engine, each in
///   its stated value encoding. With one HueSatMap per calibration they are
///   weighted at the white's temperature by the matrices' own weights; one
///   alone applies at every white. A colour with a negative channel keeps
///   it (only the table's change is added, Pass 86). The tables are not a
///   matrix, so the frame has no camera planes after them
///   (`ChannelPlanes::Camera` is then refused by its `planes` field).
///   `RawReport::profile_tables` states what ran.
/// - `tone_curve`: DNG's RGB tone on the master, after retouching and
///   before the grade (where `master.look` runs), on each colour's channels
///   clamped to `0..=1` with only the change added. It needs
///   `ColourPolicy::Master` with `headroom: false` and `look: Colorimetric`
///   (refused by `raw.colour.tone_curve`, and by `colour.look` beside PIXL's
///   look, which has a curve of its own): DNG's curve ends at white, and an
///   HDR master holds light above it.
/// - `baseline_exposure_offset`: not applied; read back for the host, which
///   adds it to its own exposure as Adobe's renderer does.
///
/// Tables and a tone curve are `RawMode::Scene`'s (refused by `raw.colour`
/// under `RawMode::Develop`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DcpProfile {
    /// ProfileName.
    pub name: Option<String>,
    /// UniqueCameraModel: the camera the profile was made for. Never
    /// compared by the engine.
    pub unique_camera_model: Option<String>,
    /// ProfileCalibrationSignature.
    pub calibration_signature: Option<String>,
    /// ProfileCopyright.
    pub copyright: Option<String>,
    /// ColorMatrix1–3, CalibrationIlluminant1–3 (IlluminantData for a
    /// light by chromaticity) and ForwardMatrix1–3, in the file's order.
    pub camera: CameraProfile,
    /// ProfileHueSatMapData1–3 (dimensions from ProfileHueSatMapDims): none,
    /// one (applied at every white), or one per calibration in `camera`'s
    /// order, all of one size.
    pub hue_sat_maps: Vec<HueSatTable>,
    /// ProfileHueSatMapEncoding.
    pub hue_sat_map_encoding: TableEncoding,
    /// ProfileLookTableDims and ProfileLookTableData.
    pub look_table: Option<HueSatTable>,
    /// ProfileLookTableEncoding.
    pub look_table_encoding: TableEncoding,
    /// ProfileToneCurve: `(x, y)` points in `0..=1`, `x` strictly rising,
    /// at least two.
    pub tone_curve: Option<Vec<[f32; 2]>>,
    /// BaselineExposureOffset, in stops (0 when the file has none).
    pub baseline_exposure_offset: f64,
}

/// A ProfileHueSatMap or ProfileLookTable: `hue_divisions ×
/// sat_divisions × val_divisions` entries, value slowest, then hue, then
/// saturation fastest (as DNG stores them), each `(hue shift in degrees,
/// saturation scale, value scale)`. At least 1 hue, 2 saturation and 1
/// value divisions; every entry finite.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HueSatTable {
    /// Steps round the hue circle, at least 1.
    pub hue_divisions: u32,
    /// Steps in saturation, at least 2.
    pub sat_divisions: u32,
    /// Steps in value, at least 1.
    pub val_divisions: u32,
    /// `(hue shift in degrees, saturation scale, value scale)` per cell, all
    /// finite.
    pub entries: Vec<[f32; 3]>,
}

/// How a table's value axis is indexed and scaled (DNG 1.4's
/// ProfileHueSatMapEncoding / ProfileLookTableEncoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TableEncoding {
    /// The value itself (0).
    Linear,
    /// The value's sRGB encoding (1): indexed by it, and its value scale
    /// multiplies it.
    Srgb,
}

impl HueSatTable {
    pub(crate) fn to_map(&self) -> crate::raw::look::HueSatMap {
        crate::raw::look::HueSatMap {
            hue_divisions: self.hue_divisions as usize,
            sat_divisions: self.sat_divisions as usize,
            val_divisions: self.val_divisions as usize,
            entries: self.entries.clone(),
        }
    }

    fn check(&self, field: &str) -> Result<(), PixlError> {
        self.to_map()
            .check()
            .map_err(|e| PixlError::invalid(field, e.to_string()))
    }

    pub(crate) fn dims(&self) -> String {
        format!(
            "{}×{}×{}",
            self.hue_divisions, self.sat_divisions, self.val_divisions
        )
    }
}

impl DcpProfile {
    /// Every part's numbers, each refused by its own field under `field`
    /// (`raw.colour`), before a byte of the RAW is read.
    pub(crate) fn check(&self, field: &str) -> Result<(), PixlError> {
        crate::request::CameraColour::Stated(self.camera.clone())
            .check(&format!("{field}.camera"))?;
        if self.camera.analog_balance.is_some() {
            return Err(PixlError::invalid(
                &format!("{field}.camera.analog_balance"),
                "a DCP holds no AnalogBalance: the file's own is used, as it says how the file's samples were stored — set it to None",
            ));
        }
        let n = self.camera.illuminants.len();
        let maps = self.hue_sat_maps.len();
        if maps > 1 && maps != n {
            return Err(PixlError::invalid(
                &format!("{field}.hue_sat_maps"),
                format!(
                    "{maps} tables for {n} calibrations: give one (applied at every white) or one per calibration"
                ),
            ));
        }
        for (i, t) in self.hue_sat_maps.iter().enumerate() {
            let f = format!("{field}.hue_sat_maps[{i}]");
            t.check(&f)?;
            let first = &self.hue_sat_maps[0];
            if (t.hue_divisions, t.sat_divisions, t.val_divisions)
                != (
                    first.hue_divisions,
                    first.sat_divisions,
                    first.val_divisions,
                )
            {
                return Err(PixlError::invalid(
                    &f,
                    format!(
                        "{} where hue_sat_maps[0] is {}: the tables are weighted entry by entry, so they share one size (ProfileHueSatMapDims)",
                        t.dims(),
                        first.dims()
                    ),
                ));
            }
        }
        if let Some(t) = &self.look_table {
            t.check(&format!("{field}.look_table"))?;
        }
        if let Some(points) = &self.tone_curve {
            check_tone_curve(&format!("{field}.tone_curve"), points)?;
        }
        if !self.baseline_exposure_offset.is_finite() {
            return Err(PixlError::invalid(
                &format!("{field}.baseline_exposure_offset"),
                "must be a finite number of stops",
            ));
        }
        Ok(())
    }

    /// Whether the develop runs anything of it beyond the matrices.
    pub(crate) fn has_tables(&self) -> bool {
        !self.hue_sat_maps.is_empty() || self.look_table.is_some() || self.tone_curve.is_some()
    }

    /// A name for reports.
    pub(crate) fn label(&self) -> String {
        match &self.name {
            Some(n) => format!("DCP '{n}'"),
            None => "DCP".to_string(),
        }
    }
}

fn check_tone_curve(field: &str, points: &[[f32; 2]]) -> Result<(), PixlError> {
    if points.len() < 2 {
        return Err(PixlError::invalid(
            field,
            format!(
                "a tone curve needs at least two points, got {}",
                points.len()
            ),
        ));
    }
    for (i, p) in points.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)) {
            return Err(PixlError::invalid(
                field,
                format!("point {i} is ({}, {}): both must lie in 0..=1", p[0], p[1]),
            ));
        }
        if i > 0 && p[0] <= points[i - 1][0] {
            return Err(PixlError::invalid(
                field,
                format!(
                    "point {i}'s x ({}) is not above point {}'s ({}): x must rise",
                    p[0],
                    i - 1,
                    points[i - 1][0]
                ),
            ));
        }
    }
    Ok(())
}

fn refused(detail: impl std::fmt::Display) -> PixlError {
    PixlError::invalid(
        "bytes",
        format!("not a usable DNG camera profile: {detail}"),
    )
}

/// Read a DNG Camera Profile (`.dcp`) into the [`DcpProfile`] a request
/// states as `CameraColour::Dcp`. Pure: nothing is kept, nothing compared
/// with a camera. Refused by `bytes` when the file is not a DCP (its magic
/// is not `IIRC`/`MMCR`), holds no usable three-colour ColorMatrix, or a
/// part it holds is malformed (a table of the wrong size, a tone curve
/// whose `x` does not rise); the refusal names the part.
pub fn read_camera_profile(bytes: Vec<u8>) -> Result<DcpProfile, PixlError> {
    let tiff = Tiff::parse_dcp(&bytes).map_err(|e| refused(e.to_string()))?;
    let root = tiff.root();
    let text = |t: u16| root.get(t).and_then(|e| tiff.text(e));
    let reals = |t: u16| root.get(t).and_then(|e| tiff.reals(e));

    // The calibrations, in the file's order.
    let present: Vec<usize> = (0..3)
        .filter(|&i| root.get(tag::COLOR_MATRIX[i]).is_some())
        .collect();
    let mut illuminants = Vec::new();
    let mut slots = Vec::new();
    for &i in &present {
        let cm = reals(tag::COLOR_MATRIX[i])
            .filter(|m| m.len() == 9)
            .ok_or_else(|| {
                refused(format!(
                    "ColorMatrix{} is not a three-colour camera's 3 × 3",
                    i + 1
                ))
            })?;
        let code = reals(tag::CALIBRATION_ILLUMINANT[i])
            .and_then(|v| v.first().copied())
            .map_or(0, |c| c as u32);
        let light = match code {
            255 => {
                let [x, y] = illuminant_xy(&tiff, root, i).ok_or_else(|| {
                    refused(format!(
                        "CalibrationIlluminant{} is 255 (other) without a chromaticity in IlluminantData{}",
                        i + 1,
                        i + 1
                    ))
                })?;
                ProfileLight::Chromaticity { x, y }
            }
            c => crate::raw::sensor::Illuminant::from_exif(c)
                .and_then(crate::raw::profile::profile_light_of)
                .ok_or_else(|| {
                    refused(format!(
                        "CalibrationIlluminant{} is {c}, which names no light",
                        i + 1
                    ))
                })?,
        };
        let forward = match reals(tag::FORWARD_MATRIX[i]) {
            Some(f) if f.len() == 9 => Some(rows(&f)),
            Some(_) => return Err(refused(format!("ForwardMatrix{} is not 3 × 3", i + 1))),
            None => None,
        };
        illuminants.push(ProfileIlluminant {
            light,
            color_matrix: rows(&cm),
            camera_calibration: None,
            forward_matrix: forward,
        });
        slots.push(i);
    }
    if illuminants.is_empty() {
        return Err(refused("it holds no ColorMatrix1"));
    }

    // The tables, each with its dimensions.
    let dims = |t: u16, name: &str| -> Result<Option<[u32; 3]>, PixlError> {
        match reals(t) {
            None => Ok(None),
            Some(d) if d.len() == 3 && d.iter().all(|v| v.fract() == 0.0 && *v >= 0.0) => {
                Ok(Some([d[0] as u32, d[1] as u32, d[2] as u32]))
            }
            Some(_) => Err(refused(format!("{name} is not three whole numbers"))),
        }
    };
    let table = |data: u16, d: [u32; 3], name: &str| -> Result<HueSatTable, PixlError> {
        let v = reals(data).ok_or_else(|| refused(format!("{name} is not numbers")))?;
        let [h, s, mut val] = d;
        // DNG: a value division count of 0 is a 2.5-D table, as 1.
        if val == 0 {
            val = 1;
        }
        let t = HueSatTable {
            hue_divisions: h,
            sat_divisions: s,
            val_divisions: val,
            entries: v
                .as_chunks::<3>()
                .0
                .iter()
                .map(|e| [e[0] as f32, e[1] as f32, e[2] as f32])
                .collect(),
        };
        if !v.len().is_multiple_of(3) {
            return Err(refused(format!(
                "{name} holds {} numbers, not whole entries of three",
                v.len()
            )));
        }
        t.to_map()
            .check()
            .map_err(|e| refused(format!("{name}: {e}")))?;
        Ok(t)
    };
    let mut hue_sat_maps = Vec::new();
    if let Some(d) = dims(tag::HUE_SAT_MAP_DIMS, "ProfileHueSatMapDims")? {
        for &i in &slots {
            if root.get(tag::HUE_SAT_MAP_DATA[i]).is_some() {
                hue_sat_maps.push(table(
                    tag::HUE_SAT_MAP_DATA[i],
                    d,
                    &format!("ProfileHueSatMapData{}", i + 1),
                )?);
            }
        }
    }
    let look_table = match dims(tag::LOOK_TABLE_DIMS, "ProfileLookTableDims")? {
        Some(d) if root.get(tag::LOOK_TABLE_DATA).is_some() => {
            Some(table(tag::LOOK_TABLE_DATA, d, "ProfileLookTableData")?)
        }
        _ => None,
    };
    let encoding = |t: u16, name: &str| -> Result<TableEncoding, PixlError> {
        let Some(c) = reals(t).and_then(|v| v.first().copied()) else {
            return Ok(TableEncoding::Linear);
        };
        if c == 0.0 {
            Ok(TableEncoding::Linear)
        } else if c == 1.0 {
            Ok(TableEncoding::Srgb)
        } else {
            Err(refused(format!(
                "{name} is {c}, neither 0 (linear) nor 1 (sRGB)"
            )))
        }
    };
    let tone_curve = match reals(tag::TONE_CURVE) {
        None => None,
        Some(v) if v.len().is_multiple_of(2) => Some(
            v.as_chunks::<2>()
                .0
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32])
                .collect::<Vec<_>>(),
        ),
        Some(v) => {
            return Err(refused(format!(
                "ProfileToneCurve holds {} numbers, not pairs",
                v.len()
            )));
        }
    };
    let profile = DcpProfile {
        name: text(tag::PROFILE_NAME),
        unique_camera_model: text(tag::UNIQUE_CAMERA_MODEL),
        calibration_signature: text(tag::PROFILE_CALIBRATION_SIGNATURE),
        copyright: text(tag::COPYRIGHT),
        camera: CameraProfile {
            illuminants,
            analog_balance: None,
        },
        hue_sat_maps,
        hue_sat_map_encoding: encoding(tag::HUE_SAT_MAP_ENCODING, "ProfileHueSatMapEncoding")?,
        look_table,
        look_table_encoding: encoding(tag::LOOK_TABLE_ENCODING, "ProfileLookTableEncoding")?,
        tone_curve,
        baseline_exposure_offset: reals(tag::BASELINE_EXPOSURE_OFFSET)
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0),
    };
    // What a request would refuse, refused here, naming the file's part.
    profile
        .check("profile")
        .map_err(|e| refused(e.to_string()))?;
    Ok(profile)
}

fn rows(v: &[f64]) -> [[f64; 3]; 3] {
    [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]]
}

/// IlluminantData `i`'s chromaticity (DNG 1.6: type 0, x and y as
/// unsigned rationals); `None` when absent, malformed or spectral.
fn illuminant_xy(tiff: &Tiff<'_>, root: &Ifd, i: usize) -> Option<[f64; 2]> {
    let e = root.get(tag::ILLUMINANT_DATA[i])?;
    let at = e.at;
    if tiff.u16(at).ok()? != 0 || tiff.bytes(e).len() < 18 {
        return None;
    }
    let rational = |o: usize| -> Option<f64> {
        let (n, d) = (tiff.u32(at + o).ok()?, tiff.u32(at + o + 4).ok()?);
        (d != 0).then(|| f64::from(n) / f64::from(d))
    };
    let (x, y) = (rational(2)?, rational(10)?);
    (x > 0.0 && y > 0.0 && x + y < 1.0).then_some([x, y])
}

/// A small DCP, written as a test writes one: little-endian, one
/// directory. Each entry is `(tag, TIFF type, values as bytes, count)`.
#[cfg(test)]
pub(crate) mod write {
    pub(crate) enum Value {
        Text(String),
        Short(Vec<u16>),
        Long(Vec<u32>),
        SRational(Vec<f64>),
        Float(Vec<f32>),
    }

    /// The file: `IIRC`, the directory at 8, values after it.
    pub(crate) fn dcp(entries: &[(u16, Value)], big_endian: bool) -> Vec<u8> {
        let mut sorted: Vec<&(u16, Value)> = entries.iter().collect();
        sorted.sort_by_key(|e| e.0);
        let w16 = |v: u16| {
            if big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        let w32 = |v: u32| {
            if big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        let mut out: Vec<u8> = if big_endian {
            b"MMCR".to_vec()
        } else {
            b"IIRC".to_vec()
        };
        out.extend_from_slice(&w32(8));
        let n = sorted.len();
        let dir_len = 2 + 12 * n + 4;
        let mut data: Vec<u8> = Vec::new();
        let mut dir: Vec<u8> = w16(n as u16).to_vec();
        for (tag, value) in sorted {
            let (kind, count, bytes): (u16, u32, Vec<u8>) = match value {
                Value::Text(s) => {
                    let mut b = s.as_bytes().to_vec();
                    b.push(0);
                    (2, b.len() as u32, b)
                }
                Value::Short(v) => (3, v.len() as u32, v.iter().flat_map(|x| w16(*x)).collect()),
                Value::Long(v) => (4, v.len() as u32, v.iter().flat_map(|x| w32(*x)).collect()),
                Value::SRational(v) => (
                    10,
                    v.len() as u32,
                    v.iter()
                        .flat_map(|x| {
                            let n = (x * 10_000.0).round() as i32 as u32;
                            let mut b = w32(n).to_vec();
                            b.extend_from_slice(&w32(10_000));
                            b
                        })
                        .collect(),
                ),
                Value::Float(v) => (
                    11,
                    v.len() as u32,
                    v.iter().flat_map(|x| w32(x.to_bits())).collect(),
                ),
            };
            dir.extend_from_slice(&w16(*tag));
            dir.extend_from_slice(&w16(kind));
            dir.extend_from_slice(&w32(count));
            if bytes.len() <= 4 {
                let mut inline = bytes.clone();
                inline.resize(4, 0);
                dir.extend_from_slice(&inline);
            } else {
                let at = 8 + dir_len + data.len();
                dir.extend_from_slice(&w32(at as u32));
                data.extend_from_slice(&bytes);
                if data.len() % 2 == 1 {
                    data.push(0);
                }
            }
        }
        dir.extend_from_slice(&w32(0));
        out.extend_from_slice(&dir);
        out.extend_from_slice(&data);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::write::{Value, dcp};
    use super::*;

    const CM_A: [f64; 9] = [0.8, -0.2, -0.1, -0.4, 1.2, 0.2, -0.05, 0.15, 0.6];
    const CM_D65: [f64; 9] = [0.7, -0.15, -0.05, -0.35, 1.15, 0.2, -0.05, 0.2, 0.55];

    fn entries(with_tables: bool) -> Vec<(u16, Value)> {
        let mut e = vec![
            (tag::UNIQUE_CAMERA_MODEL, Value::Text("Test Camera".into())),
            (tag::PROFILE_NAME, Value::Text("Test Standard".into())),
            (tag::COLOR_MATRIX[0], Value::SRational(CM_A.to_vec())),
            (tag::COLOR_MATRIX[1], Value::SRational(CM_D65.to_vec())),
            (tag::CALIBRATION_ILLUMINANT[0], Value::Short(vec![17])),
            (tag::CALIBRATION_ILLUMINANT[1], Value::Short(vec![21])),
        ];
        if with_tables {
            let (h, s, v) = (4u32, 2u32, 1u32);
            let n = (h * s * v) as usize;
            let map =
                |shift: f32| -> Vec<f32> { (0..n).flat_map(|_| [shift, 1.0, 1.05]).collect() };
            e.extend([
                (tag::HUE_SAT_MAP_DIMS, Value::Long(vec![h, s, v])),
                (tag::HUE_SAT_MAP_DATA[0], Value::Float(map(2.0))),
                (tag::HUE_SAT_MAP_DATA[1], Value::Float(map(-2.0))),
                (tag::LOOK_TABLE_DIMS, Value::Long(vec![h, s, 2])),
                (
                    tag::LOOK_TABLE_DATA,
                    Value::Float((0..2 * n).flat_map(|_| [0.0f32, 1.1, 1.0]).collect()),
                ),
                (tag::LOOK_TABLE_ENCODING, Value::Long(vec![1])),
                (
                    tag::TONE_CURVE,
                    Value::Float(vec![0.0, 0.0, 0.25, 0.3, 1.0, 1.0]),
                ),
                (tag::BASELINE_EXPOSURE_OFFSET, Value::SRational(vec![-0.35])),
            ]);
        }
        e
    }

    /// A DCP written here reads back with every number it was given, in
    /// either byte order.
    #[test]
    fn a_written_dcp_reads_back_whole() {
        for big in [false, true] {
            let p = read_camera_profile(dcp(&entries(true), big)).unwrap();
            assert_eq!(p.name.as_deref(), Some("Test Standard"));
            assert_eq!(p.unique_camera_model.as_deref(), Some("Test Camera"));
            assert_eq!(p.camera.illuminants.len(), 2);
            assert_eq!(p.camera.illuminants[0].light, ProfileLight::A);
            assert_eq!(p.camera.illuminants[1].light, ProfileLight::D65);
            assert_eq!(p.camera.illuminants[0].color_matrix, rows(&CM_A));
            assert_eq!(p.camera.analog_balance, None);
            assert_eq!(p.hue_sat_maps.len(), 2);
            assert_eq!(p.hue_sat_maps[0].entries[0], [2.0, 1.0, 1.05]);
            assert_eq!(p.hue_sat_maps[1].entries[3], [-2.0, 1.0, 1.05]);
            assert_eq!(p.hue_sat_map_encoding, TableEncoding::Linear);
            let look = p.look_table.as_ref().unwrap();
            assert_eq!((look.hue_divisions, look.val_divisions), (4, 2));
            assert_eq!(p.look_table_encoding, TableEncoding::Srgb);
            assert_eq!(
                p.tone_curve.as_deref(),
                Some(&[[0.0, 0.0], [0.25, 0.3], [1.0, 1.0]][..])
            );
            assert!((p.baseline_exposure_offset + 0.35).abs() < 1e-12);
        }
    }

    #[test]
    fn a_file_that_is_not_a_dcp_is_refused_by_bytes() {
        let mut tiff = dcp(&entries(false), false);
        tiff[2] = 42;
        tiff[3] = 0;
        let e = read_camera_profile(tiff).unwrap_err();
        assert!(
            matches!(&e, PixlError::InvalidRequest { field, .. } if field == "bytes"),
            "{e}"
        );
        assert!(read_camera_profile(Vec::new()).is_err());
        // No matrix: refused, naming it.
        let e = read_camera_profile(dcp(&[(tag::PROFILE_NAME, Value::Text("x".into()))], false))
            .unwrap_err();
        assert!(e.to_string().contains("ColorMatrix1"), "{e}");
        // A curve whose x falls back.
        let mut bad = entries(false);
        bad.push((
            tag::TONE_CURVE,
            Value::Float(vec![0.0, 0.0, 0.6, 0.5, 0.4, 0.7, 1.0, 1.0]),
        ));
        let e = read_camera_profile(dcp(&bad, false)).unwrap_err();
        assert!(e.to_string().contains("tone_curve"), "{e}");
    }

    /// Every truncation of a DCP is an error or a profile, never a panic.
    #[test]
    fn a_truncated_dcp_never_panics() {
        let data = dcp(&entries(true), false);
        for cut in 0..data.len() {
            let _ = read_camera_profile(data[..cut].to_vec());
        }
    }

    /// The request's checks, each by its field.
    #[test]
    fn a_stated_profile_is_checked_part_by_part() {
        let p = read_camera_profile(dcp(&entries(true), false)).unwrap();
        let field = |p: &DcpProfile| match p.check("raw.colour") {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{other:?}"),
        };
        let mut q = p.clone();
        q.camera.analog_balance = Some([1.0, 1.0, 1.0]);
        assert_eq!(field(&q), "raw.colour.camera.analog_balance");
        let mut q = p.clone();
        q.hue_sat_maps.push(q.hue_sat_maps[0].clone());
        assert_eq!(field(&q), "raw.colour.hue_sat_maps");
        let mut q = p.clone();
        q.hue_sat_maps[1].entries.pop();
        assert_eq!(field(&q), "raw.colour.hue_sat_maps[1]");
        let mut q = p.clone();
        q.tone_curve = Some(vec![[0.0, 0.0]]);
        assert_eq!(field(&q), "raw.colour.tone_curve");
        let mut q = p.clone();
        q.camera.illuminants[0].color_matrix = [[0.0; 3]; 3];
        assert_eq!(field(&q), "raw.colour.camera.illuminants[0].color_matrix");
        assert!(p.check("raw.colour").is_ok());
    }
}
