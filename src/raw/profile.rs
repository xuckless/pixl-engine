//! A RAW's camera colour, the DNG way (DNG 1.7.1, chapter 6): the file's
//! own ([`CameraColour::Container`]: LibRaw's table for a camera format, a
//! DNG's tags), the caller's ([`CameraColour::Stated`]) or PIXL's
//! ([`CameraColour::Pixl`], `crate::raw::database`), and the two paths
//! from the white-balanced camera into an output's primaries.
//! [`CameraProfile`] states the maths; this module is the code for it.
//!
//! - **The colour-matrix path** is `crate::raw_scene::camera_to_rgb` on the
//!   interpolated `AB · CC · CM`: the path every develop took before Pass 66,
//!   kept bit for bit.
//! - **The forward-matrix path** ([`forward_to_rgb`]) is the specification's
//!   `FM · D · (AB · CC)⁻¹`, through D50 and Bradford to the output's white.
//!
//! Both read the same calibrations, weighted at the same temperature
//! (`crate::raw_scene::weights`), and the white is found through the colour
//! matrices either way (`crate::raw_scene::white_of_neutral`).

use std::borrow::Cow;

use crate::color::grade_run::bradford;
use crate::color::hdr::{self, Mat3};
use crate::error::PixlError;
use crate::raw::database;
use crate::raw::sensor::{CameraMatrix, Illuminant, Sensor};
use crate::raw_scene::{self, Matrix3};
use crate::request::{CameraColour, CameraProfile, ColourPath, ProfileIlluminant, ProfileLight};

/// The PCS white a forward matrix lands the camera's `(1, 1, 1)` on: D50 at
/// the DNG SDK's chromaticity (0.3457, 0.3585), `Y = 1`.
const D50: [f64; 3] = [0.3457 / 0.3585, 1.0, (1.0 - 0.3457 - 0.3585) / 0.3585];

const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// A camera's colour as a develop reads it.
pub(crate) struct Profile<'s> {
    /// Every calibration, sorted by temperature, then light-source code.
    pub matrices: Cow<'s, [CameraMatrix]>,
    /// The analog balance, a three-colour camera's; `None` is `(1, 1, 1)`.
    pub analog_balance: Option<[f64; 3]>,
}

impl<'s> Profile<'s> {
    /// The colour a develop of `sensor` reads under `colour` (checked by
    /// [`CameraColour::check`] before a byte was read).
    pub(crate) fn of(
        sensor: &'s Sensor<'_>,
        colour: &CameraColour,
    ) -> Result<Profile<'s>, PixlError> {
        match colour {
            CameraColour::Container => Ok(Profile {
                matrices: Cow::Borrowed(&sensor.matrices),
                analog_balance: sensor.analog_balance.as_deref().and_then(three),
            }),
            CameraColour::Stated(profile) => {
                if sensor.colours() == 4 {
                    return Err(PixlError::invalid(
                        "raw.colour",
                        "this sensor has four colours, and a stated profile is a three-colour camera's — use CameraColour::Container",
                    ));
                }
                Ok(Profile {
                    matrices: Cow::Owned(stated(profile, &|i, _| {
                        format!("stated illuminants[{i}]")
                    })),
                    analog_balance: profile.analog_balance,
                })
            }
            CameraColour::Dcp(dcp) => {
                if sensor.colours() != 3 {
                    return Err(PixlError::invalid(
                        "raw.colour",
                        format!(
                            "a DCP is a three-colour camera's profile, and this sensor has {} — use CameraColour::Container",
                            sensor.colours()
                        ),
                    ));
                }
                // The file's own analog balance: how its samples were
                // stored, which a DCP does not say.
                let analog_balance = sensor.analog_balance.as_deref().and_then(three);
                let label = dcp.label();
                let profile = CameraProfile {
                    analog_balance,
                    ..dcp.camera.clone()
                };
                Ok(Profile {
                    matrices: Cow::Owned(stated(&profile, &|i, _| {
                        format!("{label} illuminants[{i}]")
                    })),
                    analog_balance,
                })
            }
            CameraColour::Pixl { version } => {
                let (matrices, analog_balance) = pixl(
                    *version,
                    sensor.camera.as_ref(),
                    sensor.analog_balance.as_deref(),
                )?;
                if sensor.colours() != 3 {
                    return Err(PixlError::invalid(
                        "raw.colour",
                        format!(
                            "PIXL's camera colour is a three-colour camera's, and this sensor has {} — use CameraColour::Container",
                            sensor.colours()
                        ),
                    ));
                }
                Ok(Profile {
                    matrices: Cow::Owned(matrices),
                    analog_balance,
                })
            }
        }
    }
}

/// PIXL's camera colour for the camera `name`: the calibrations of its
/// entry in `version` of the camera database, with the file's own analog
/// balance (the gain its samples were stored with, which belongs to the
/// file, not to the camera's colour). Refused by `raw.colour`, naming the
/// camera, when the version does not hold it.
pub(crate) fn pixl(
    version: u32,
    name: Option<&database::CameraName>,
    analog_balance: Option<&[f64]>,
) -> Result<(Vec<CameraMatrix>, Option<[f64; 3]>), PixlError> {
    let entry = database::require(version, name)?;
    let profile = CameraProfile {
        analog_balance: analog_balance.and_then(three),
        ..entry.profile
    };
    let label = |_: usize, p: &ProfileIlluminant| {
        format!(
            "PIXL camera colour v{version} ({}), {:?}",
            entry.camera, p.light
        )
    };
    Ok((stated(&profile, &label), profile.analog_balance))
}

/// A three-colour value; `None` for any other count.
fn three(v: &[f64]) -> Option<[f64; 3]> {
    match v {
        [a, b, c] => Some([*a, *b, *c]),
        _ => None,
    }
}

/// XYZ → camera as DNG builds it, `AB · CC · CM`, `n` rows (3 or 4): the
/// calibration (`n × n`, row-major) where it takes part, then each row by
/// its balance. One arithmetic for the DNG reader and a stated profile, so
/// that a DNG's own profile stated back is the same matrix to the bit.
pub(crate) fn bake(cm: &[[f64; 3]], cc: Option<&[f64]>, ab: Option<&[f64]>) -> Vec<[f64; 3]> {
    let n = cm.len();
    let mut m = cm.to_vec();
    if let Some(cc) = cc {
        m = (0..n)
            .map(|r| {
                let mut row = [0.0; 3];
                for (k, mk) in m.iter().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v += cc[r * n + k] * mk[j];
                    }
                }
                row
            })
            .collect();
    }
    if let Some(b) = ab {
        for (row, ab) in m.iter_mut().zip(b) {
            for v in row.iter_mut() {
                *v *= ab;
            }
        }
    }
    m
}

/// What a calibration's matrices were built from, for `RawMatrixWeight`:
/// `"ColorMatrix2 · CameraCalibration2 · AnalogBalance; ForwardMatrix2"`.
pub(crate) fn parts(index: &str, calibration: bool, balance: bool, forward: bool) -> String {
    let mut s = format!("ColorMatrix{index}");
    if calibration {
        s += &format!(" · CameraCalibration{index}");
    }
    if balance {
        s += " · AnalogBalance";
    }
    if forward {
        s += &format!("; ForwardMatrix{index}");
    }
    s
}

/// A stated profile's calibrations, as the DNG reader makes a file's, each
/// `source` named by `label` (its index and calibration) and the parts it
/// was built from.
fn stated(
    profile: &CameraProfile,
    label: &dyn Fn(usize, &ProfileIlluminant) -> String,
) -> Vec<CameraMatrix> {
    let ab = profile.analog_balance.map(|b| b.to_vec());
    let mut out: Vec<CameraMatrix> = profile
        .illuminants
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let (illuminant, xy) = light(p.light);
            let color_matrix = p.color_matrix.to_vec();
            let cc: Option<Vec<f64>> = p.camera_calibration.map(|c| c.concat());
            CameraMatrix {
                illuminant,
                kelvin: kelvin(p.light, profile.illuminants.len()).unwrap_or(6500.0),
                xy,
                xyz_to_camera: bake(&color_matrix, cc.as_deref(), ab.as_deref()),
                color_matrix,
                calibration: p.camera_calibration,
                forward: p.forward_matrix,
                source: format!(
                    "{}: {}",
                    label(i, p),
                    parts(
                        "",
                        p.camera_calibration.is_some(),
                        ab.is_some(),
                        p.forward_matrix.is_some()
                    )
                ),
            }
        })
        .collect();
    out.sort_by(|a, b| {
        a.kelvin
            .total_cmp(&b.kelvin)
            .then(a.illuminant.cmp(&b.illuminant))
    });
    out
}

/// The light as the sensor names it.
fn light(l: ProfileLight) -> (Illuminant, Option<[f64; 2]>) {
    use Illuminant as I;
    use ProfileLight as P;
    let named = match l {
        P::Chromaticity { x, y } => return (I::Other, Some([x, y])),
        P::Unknown => I::Unknown,
        P::Daylight => I::Daylight,
        P::Fluorescent => I::Fluorescent,
        P::Tungsten => I::Tungsten,
        P::Flash => I::Flash,
        P::FineWeather => I::FineWeather,
        P::CloudyWeather => I::CloudyWeather,
        P::Shade => I::Shade,
        P::DaylightFluorescent => I::DaylightFluorescent,
        P::DaylightWhiteFluorescent => I::DaylightWhiteFluorescent,
        P::CoolWhiteFluorescent => I::CoolWhiteFluorescent,
        P::WhiteFluorescent => I::WhiteFluorescent,
        P::WarmWhiteFluorescent => I::WarmWhiteFluorescent,
        P::A => I::A,
        P::B => I::B,
        P::C => I::C,
        P::D55 => I::D55,
        P::D65 => I::D65,
        P::D75 => I::D75,
        P::D50 => I::D50,
        P::IsoStudioTungsten => I::IsoStudioTungsten,
    };
    (named, None)
}

/// The sensor's light as a profile names it; `None` for `Other` without its
/// chromaticity (never made by PIXL's readers).
fn profile_light(m: &CameraMatrix) -> Option<ProfileLight> {
    match m.illuminant {
        Illuminant::Other => {
            let [x, y] = m.xy?;
            Some(ProfileLight::Chromaticity { x, y })
        }
        named => profile_light_of(named),
    }
}

/// A named light as a profile names it; `None` for `Other`, which is a
/// chromaticity.
pub(crate) fn profile_light_of(l: Illuminant) -> Option<ProfileLight> {
    use Illuminant as I;
    use ProfileLight as P;
    Some(match l {
        I::Other => return None,
        I::Unknown => P::Unknown,
        I::Daylight => P::Daylight,
        I::Fluorescent => P::Fluorescent,
        I::Tungsten => P::Tungsten,
        I::Flash => P::Flash,
        I::FineWeather => P::FineWeather,
        I::CloudyWeather => P::CloudyWeather,
        I::Shade => P::Shade,
        I::DaylightFluorescent => P::DaylightFluorescent,
        I::DaylightWhiteFluorescent => P::DaylightWhiteFluorescent,
        I::CoolWhiteFluorescent => P::CoolWhiteFluorescent,
        I::WhiteFluorescent => P::WhiteFluorescent,
        I::WarmWhiteFluorescent => P::WarmWhiteFluorescent,
        I::A => P::A,
        I::B => P::B,
        I::C => P::C,
        I::D55 => P::D55,
        I::D65 => P::D65,
        I::D75 => P::D75,
        I::D50 => P::D50,
        I::IsoStudioTungsten => P::IsoStudioTungsten,
    })
}

/// The temperature a light stands at in a profile of `count` calibrations:
/// the DNG SDK's for a named light, the white's for a chromaticity, 6500 K
/// for an unknown one standing alone; `None` for an unknown one beside
/// others.
fn kelvin(l: ProfileLight, count: usize) -> Option<f64> {
    match l {
        ProfileLight::Chromaticity { x, y } => Some(raw_scene::kelvin_of([x, y])),
        ProfileLight::Unknown => (count == 1).then_some(6500.0),
        named => light(named).0.kelvin(),
    }
}

/// The container's profile in [`CameraProfile`]'s terms (what `probe`
/// reports): the calibrations a develop can use (three rows, invertible),
/// with the parts each was built from. `None` with none usable, or for a
/// camera that is not three-colour.
pub(crate) fn public(
    matrices: &[CameraMatrix],
    analog_balance: Option<&[f64]>,
) -> Option<CameraProfile> {
    let usable = raw_scene::camera_matrices(matrices);
    if usable.is_empty() || matrices.iter().any(|m| m.xyz_to_camera.len() != 3) {
        return None;
    }
    let illuminants = usable
        .iter()
        .map(|m| {
            let s = &m.source;
            Some(ProfileIlluminant {
                light: profile_light(s)?,
                color_matrix: three_rows(&s.color_matrix)?,
                camera_calibration: s.calibration,
                forward_matrix: s.forward,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(CameraProfile {
        illuminants,
        analog_balance: analog_balance.and_then(three),
    })
}

fn three_rows(rows: &[[f64; 3]]) -> Option<[[f64; 3]; 3]> {
    match rows {
        [a, b, c] => Some([*a, *b, *c]),
        _ => None,
    }
}

impl CameraColour {
    /// The stated profile's numbers, each refused by its own field under
    /// `field`, and PIXL's database version, before a byte is read.
    pub(crate) fn check(&self, field: &str) -> Result<(), PixlError> {
        let p = match self {
            CameraColour::Container => return Ok(()),
            CameraColour::Pixl { version } => {
                return if database::VERSIONS.contains(version) {
                    Ok(())
                } else {
                    Err(PixlError::invalid(
                        &format!("{field}.version"),
                        format!(
                            "PIXL's camera database has versions {:?}, not {version}",
                            database::VERSIONS
                        ),
                    ))
                };
            }
            CameraColour::Stated(p) => p,
            CameraColour::Dcp(d) => return d.check(field),
        };
        let n = p.illuminants.len();
        if !(1..=3).contains(&n) {
            return Err(PixlError::invalid(
                &format!("{field}.illuminants"),
                format!(
                    "a profile holds one to three calibrations (DNG's ColorMatrix1–3), not {n}"
                ),
            ));
        }
        let mut temperatures: Vec<(usize, f64)> = Vec::with_capacity(n);
        for (i, ill) in p.illuminants.iter().enumerate() {
            let at = format!("{field}.illuminants[{i}]");
            if let ProfileLight::Chromaticity { x, y } = ill.light
                && !(x.is_finite() && y.is_finite() && x > 0.0 && y > 0.0 && x + y < 1.0)
            {
                return Err(PixlError::invalid(
                    &format!("{at}.light"),
                    format!("({x}, {y}) is not a chromaticity: x and y positive, x + y below 1"),
                ));
            }
            let Some(k) = kelvin(ill.light, n) else {
                return Err(PixlError::invalid(
                    &format!("{at}.light"),
                    "an unknown light has no temperature to be weighted at, so it can only stand alone — name the light",
                ));
            };
            if let Some(&(j, _)) = temperatures.iter().find(|(_, t)| *t == k) {
                return Err(PixlError::invalid(
                    &format!("{at}.light"),
                    format!(
                        "illuminants[{j}] stands at {k} K too, and two calibrations at one temperature cannot be weighted against each other — state one of them"
                    ),
                ));
            }
            temperatures.push((i, k));
            check_matrix(&format!("{at}.color_matrix"), &ill.color_matrix)?;
            if let Some(cc) = &ill.camera_calibration {
                check_matrix(&format!("{at}.camera_calibration"), cc)?;
            }
            if let Some(fm) = &ill.forward_matrix {
                let f = format!("{at}.forward_matrix");
                if !fm.iter().flatten().all(|v| v.is_finite()) {
                    return Err(PixlError::invalid(
                        &f,
                        "every entry must be a finite number",
                    ));
                }
                // The entries are finite, so each sum is a number.
                if let Some((r, sum)) = (0..3)
                    .map(|r| (r, fm[r].iter().sum::<f64>()))
                    .find(|&(_, sum)| sum <= 0.0)
                {
                    return Err(PixlError::invalid(
                        &f,
                        format!(
                            "row {r} sums to {sum}, and a forward matrix's rows must sum to a positive number (each is scaled so that the camera's (1, 1, 1) lands on D50)"
                        ),
                    ));
                }
            }
        }
        let with = p
            .illuminants
            .iter()
            .filter(|i| i.forward_matrix.is_some())
            .count();
        if with != 0 && with != n {
            let i = p
                .illuminants
                .iter()
                .position(|i| i.forward_matrix.is_none())
                .unwrap_or(0);
            return Err(PixlError::invalid(
                &format!("{field}.illuminants[{i}].forward_matrix"),
                "a profile's calibrations all have a forward matrix or none does (DNG chapter 6) — state one here, or leave them all out",
            ));
        }
        if let Some(ab) = &p.analog_balance
            && !ab.iter().all(|v| v.is_finite() && *v > 0.0)
        {
            return Err(PixlError::invalid(
                &format!("{field}.analog_balance"),
                format!("{ab:?}: every component must be a positive number"),
            ));
        }
        Ok(())
    }
}

/// A DCP's tables as a Scene develop at `kelvin` runs them, and the
/// report's line; `None` when it has none, or none that changes anything.
/// One HueSatMap per calibration is weighted entry by entry with the
/// matrices' own weights at `kelvin` (`raw_scene::weights_of`, the
/// calibrations taken by temperature as the matrices are); one alone
/// applies at every white.
pub(crate) fn dcp_tables(
    dcp: &crate::raw::dcp::DcpProfile,
    kelvin: f64,
) -> Option<(crate::raw::look::ProfileTables, String)> {
    use crate::raw::dcp::TableEncoding;
    let n = dcp.camera.illuminants.len();
    let mut parts = Vec::new();
    let hue_sat = match dcp.hue_sat_maps.as_slice() {
        [] => None,
        [one] => {
            parts.push(format!(
                "ProfileHueSatMap {} ({:?}) at every white",
                one.dims(),
                dcp.hue_sat_map_encoding
            ));
            Some(one.to_map())
        }
        maps => {
            // The calibrations by temperature, as `stated` sorts them.
            let mut order: Vec<(f64, usize)> = dcp
                .camera
                .illuminants
                .iter()
                .enumerate()
                .map(|(i, p)| (kelvin_of_light(p.light, n), i))
                .collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
            let temps: Vec<f64> = order.iter().map(|o| o.0).collect();
            let weights = raw_scene::weights_of(&temps, kelvin);
            let mut map = maps[0].to_map();
            for (e, entry) in map.entries.iter_mut().enumerate() {
                let mut acc = [0f64; 3];
                for &(k, w) in &weights {
                    let src = maps[order[k].1].entries[e];
                    for c in 0..3 {
                        acc[c] += w * f64::from(src[c]);
                    }
                }
                *entry = acc.map(|v| v as f32);
            }
            parts.push(format!(
                "ProfileHueSatMap {} ({:?}), weighted {} at {kelvin:.0} K",
                maps[0].dims(),
                dcp.hue_sat_map_encoding,
                weights
                    .iter()
                    .map(|&(k, w)| format!(
                        "{w:.3} on illuminants[{}] ({:.0} K)",
                        order[k].1, order[k].0
                    ))
                    .collect::<Vec<_>>()
                    .join(" and ")
            ));
            Some(map)
        }
    };
    if let Some(t) = &dcp.look_table {
        parts.push(format!(
            "ProfileLookTable {} ({:?})",
            t.dims(),
            dcp.look_table_encoding
        ));
    }
    let srgb = |e: TableEncoding| e == TableEncoding::Srgb;
    let tables = crate::raw::look::ProfileTables::new(
        hue_sat.map(|m| (m, srgb(dcp.hue_sat_map_encoding))),
        dcp.look_table
            .as_ref()
            .map(|t| (t.to_map(), srgb(dcp.look_table_encoding))),
    )?;
    Some((
        tables,
        format!(
            "{}: {}, in linear ProPhoto D50 after the camera matrix",
            dcp.label(),
            parts.join("; then ")
        ),
    ))
}

/// The temperature a checked profile's light stands at (`check` refused
/// one with none).
fn kelvin_of_light(l: ProfileLight, count: usize) -> f64 {
    kelvin(l, count).unwrap_or(6500.0)
}

/// Finite and invertible.
fn check_matrix(field: &str, m: &Mat3) -> Result<(), PixlError> {
    if !m.iter().flatten().all(|v| v.is_finite()) {
        return Err(PixlError::invalid(
            field,
            "every entry must be a finite number",
        ));
    }
    if !raw_scene::invertible(m) {
        return Err(PixlError::invalid(
            field,
            "the matrix is singular, so it cannot be inverted",
        ));
    }
    Ok(())
}

/// The white-balanced camera → linear RGB of `rgb_to_xyz` (D65 white), at
/// `kelvin` with the camera's neutral `neutral`, and the path that made it:
/// the forward matrices when every calibration has one, the colour
/// matrices otherwise ([`CameraProfile`]).
pub(crate) fn to_rgb(
    matrices: &[Matrix3],
    analog_balance: Option<[f64; 3]>,
    kelvin: f64,
    neutral: [f64; 3],
    rgb_to_xyz: &Mat3,
) -> (Mat3, ColourPath) {
    if matrices.iter().all(|m| m.source.forward.is_some()) {
        (
            forward_to_rgb(matrices, analog_balance, kelvin, neutral, rgb_to_xyz),
            ColourPath::ForwardMatrix,
        )
    } else {
        (
            raw_scene::camera_to_rgb(&raw_scene::interpolated(matrices, kelvin), rgb_to_xyz),
            ColourPath::ColorMatrix,
        )
    }
}

/// A forward matrix scaled row by row so that the camera's `(1, 1, 1)`
/// lands on D50 (the DNG SDK's `NormalizeForwardMatrix`).
fn normalised(fm: &Mat3) -> Mat3 {
    std::array::from_fn(|r| {
        let sum: f64 = fm[r].iter().sum();
        fm[r].map(|v| v * D50[r] / sum)
    })
}

/// The forward-matrix path: `FM · diag(1/r) · ABCC⁻¹ · diag(n)` with
/// `r = ABCC⁻¹ · n` (the white-balanced camera → XYZ D50, a balanced
/// neutral at `Y = 1`), then Bradford from D50 to the output's white and
/// into its primaries. The forward matrices (each normalised) and the
/// calibrations (the identity where none) are weighted as the colour
/// matrices are, at `kelvin`.
pub(crate) fn forward_to_rgb(
    matrices: &[Matrix3],
    analog_balance: Option<[f64; 3]>,
    kelvin: f64,
    neutral: [f64; 3],
    rgb_to_xyz: &Mat3,
) -> Mat3 {
    let mut fm = [[0.0; 3]; 3];
    let mut cc = [[0.0; 3]; 3];
    for (i, w) in raw_scene::weights(matrices, kelvin) {
        let m = &matrices[i].source;
        let f = normalised(&m.forward.unwrap_or(IDENTITY));
        let c = m.calibration.unwrap_or(IDENTITY);
        for r in 0..3 {
            for k in 0..3 {
                fm[r][k] += w * f[r][k];
                cc[r][k] += w * c[r][k];
            }
        }
    }
    let ab = analog_balance.unwrap_or([1.0; 3]);
    let ab = [[ab[0], 0.0, 0.0], [0.0, ab[1], 0.0], [0.0, 0.0, ab[2]]];
    let to_reference = hdr::invert(&hdr::mul(&ab, &cc));
    let r = raw_scene::apply3(&to_reference, neutral);
    let d = [
        [1.0 / r[0], 0.0, 0.0],
        [0.0, 1.0 / r[1], 0.0],
        [0.0, 0.0, 1.0 / r[2]],
    ];
    let n = [
        [neutral[0], 0.0, 0.0],
        [0.0, neutral[1], 0.0],
        [0.0, 0.0, neutral[2]],
    ];
    let camera_to_d50 = hdr::mul(&fm, &hdr::mul(&d, &hdr::mul(&to_reference, &n)));
    let white = raw_scene::apply3(rgb_to_xyz, [1.0, 1.0, 1.0]);
    let to_white = bradford(D50, white);
    hdr::mul(
        &hdr::invert(rgb_to_xyz),
        &hdr::mul(&to_white, &camera_to_d50),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix3(kelvin: f64, cm: Mat3, cc: Option<Mat3>, fm: Option<Mat3>) -> Matrix3 {
        let cm_rows = cm.to_vec();
        let cc_flat = cc.map(|c| c.concat());
        let xyz_to_camera = bake(&cm_rows, cc_flat.as_deref(), None);
        Matrix3 {
            source: CameraMatrix {
                illuminant: Illuminant::D65,
                kelvin,
                xy: None,
                xyz_to_camera: xyz_to_camera.clone(),
                color_matrix: cm_rows,
                calibration: cc,
                forward: fm,
                source: String::new(),
            },
            kelvin,
            xyz_to_camera: [xyz_to_camera[0], xyz_to_camera[1], xyz_to_camera[2]],
        }
    }

    const CM: Mat3 = [
        [0.6446, -0.0366, -0.0864],
        [-0.4436, 1.2204, 0.2513],
        [-0.0952, 0.2496, 0.6348],
    ];
    const FM: Mat3 = [
        [0.7034, 0.1381, 0.1228],
        [0.2853, 0.8170, -0.1023],
        [0.0012, -0.1739, 0.9977],
    ];

    /// A balanced neutral is the output's white, `Y = 1`, on either path,
    /// whatever the calibration and balance.
    #[test]
    fn a_balanced_neutral_is_white_on_the_forward_path() {
        let rec2020 = hdr::rgb_to_xyz(hdr::primaries_of_code(9).unwrap());
        let cc = [[1.03, 0.01, 0.0], [0.0, 0.98, 0.02], [0.01, 0.0, 1.05]];
        let ms = [matrix3(6500.0, CM, Some(cc), Some(FM))];
        let neutral = [0.47, 1.0, 0.68];
        let m = forward_to_rgb(&ms, Some([1.02, 1.0, 0.97]), 6500.0, neutral, &rec2020);
        let white = raw_scene::apply3(&m, [1.0, 1.0, 1.0]);
        assert!(white.iter().all(|v| (v - 1.0).abs() < 1e-12), "{white:?}");
    }

    /// The path is the specification's formula, on the unbalanced camera:
    /// `M · diag(max n / n)` = `D65 Bradford · FM · D · (AB · CC)⁻¹`, up to
    /// the scale `max n` that puts a balanced neutral at `Y = 1`.
    #[test]
    fn the_forward_path_is_the_specifications_formula() {
        let rec2020 = hdr::rgb_to_xyz(hdr::primaries_of_code(9).unwrap());
        let cc = [[1.03, 0.02, 0.0], [0.01, 0.98, 0.02], [0.0, 0.03, 1.05]];
        let ab = [1.02, 1.0, 0.97];
        let ms = [matrix3(6500.0, CM, Some(cc), Some(FM))];
        let neutral = [0.47, 1.0, 0.68];
        let ours = forward_to_rgb(&ms, Some(ab), 6500.0, neutral, &rec2020);
        // The specification, written out on its own.
        let abm = [[ab[0], 0.0, 0.0], [0.0, ab[1], 0.0], [0.0, 0.0, ab[2]]];
        let inv_abcc = hdr::invert(&hdr::mul(&abm, &cc));
        let reference = raw_scene::apply3(&inv_abcc, neutral);
        let d = [
            [1.0 / reference[0], 0.0, 0.0],
            [0.0, 1.0 / reference[1], 0.0],
            [0.0, 0.0, 1.0 / reference[2]],
        ];
        let camera_to_d50 = hdr::mul(&normalised(&FM), &hdr::mul(&d, &inv_abcc));
        let white = raw_scene::apply3(&rec2020, [1.0, 1.0, 1.0]);
        let spec = hdr::mul(
            &hdr::invert(&rec2020),
            &hdr::mul(&bradford(D50, white), &camera_to_d50),
        );
        // Our matrix reads balanced samples: b = diag(max n / n) · raw.
        let max = neutral.iter().cloned().fold(0.0, f64::max);
        for raw in [[0.2, 0.5, 0.1], [0.9, 0.3, 0.6], [0.05, 0.05, 0.4]] {
            let balanced = std::array::from_fn(|c| raw[c] * max / neutral[c]);
            let a = raw_scene::apply3(&ours, balanced);
            let b = raw_scene::apply3(&spec, raw).map(|v| v * max);
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 1e-12, "{raw:?}: {a:?} against {b:?}");
            }
        }
    }

    /// A normalised forward matrix lands `(1, 1, 1)` on D50 and keeps each
    /// row's proportions.
    #[test]
    fn a_forward_matrix_is_normalised_to_d50() {
        let n = normalised(&FM);
        let w = raw_scene::apply3(&n, [1.0, 1.0, 1.0]);
        for c in 0..3 {
            assert!((w[c] - D50[c]).abs() < 1e-15, "{w:?}");
            assert!((n[c][0] / n[c][1] - FM[c][0] / FM[c][1]).abs() < 1e-12);
        }
    }

    /// Two calibrations: the forward matrices and calibrations are weighted
    /// as the colour matrices are.
    #[test]
    fn forward_matrices_are_weighted_as_the_colour_matrices_are() {
        let rec2020 = hdr::rgb_to_xyz(hdr::primaries_of_code(9).unwrap());
        let fm_a = [[0.6, 0.25, 0.11], [0.22, 0.85, -0.07], [0.0, -0.3, 1.1]];
        let ms = [
            matrix3(2850.0, CM, None, Some(fm_a)),
            matrix3(6500.0, CM, None, Some(FM)),
        ];
        let neutral = [0.6, 1.0, 0.5];
        let kelvin = 4000.0;
        let w = raw_scene::weights(&ms, kelvin);
        let mut blend = [[0.0; 3]; 3];
        for (i, g) in &w {
            let f = normalised(&ms[*i].source.forward.unwrap());
            for r in 0..3 {
                for k in 0..3 {
                    blend[r][k] += g * f[r][k];
                }
            }
        }
        let one = [matrix3(6500.0, CM, None, Some(blend))];
        let a = forward_to_rgb(&ms, None, kelvin, neutral, &rec2020);
        let b = forward_to_rgb(&one, None, 6500.0, neutral, &rec2020);
        for r in 0..3 {
            for k in 0..3 {
                assert!((a[r][k] - b[r][k]).abs() < 1e-12, "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn a_stated_profile_is_refused_by_field() {
        let ok = ProfileIlluminant {
            light: ProfileLight::D65,
            color_matrix: CM,
            camera_calibration: None,
            forward_matrix: None,
        };
        let refuse = |p: CameraProfile| match CameraColour::Stated(p).check("raw.colour") {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{other:?}"),
        };
        let profile = |ill: Vec<ProfileIlluminant>| CameraProfile {
            illuminants: ill,
            analog_balance: None,
        };
        assert_eq!(refuse(profile(vec![])), "raw.colour.illuminants");
        assert_eq!(
            refuse(profile(vec![
                ok.clone(),
                ok.clone(),
                ok.clone(),
                ok.clone()
            ])),
            "raw.colour.illuminants"
        );
        assert_eq!(
            refuse(profile(vec![
                ok.clone(),
                ProfileIlluminant {
                    light: ProfileLight::CloudyWeather,
                    ..ok.clone()
                }
            ])),
            "raw.colour.illuminants[1].light"
        );
        assert_eq!(
            refuse(profile(vec![
                ok.clone(),
                ProfileIlluminant {
                    light: ProfileLight::Unknown,
                    ..ok.clone()
                }
            ])),
            "raw.colour.illuminants[1].light"
        );
        assert_eq!(
            refuse(profile(vec![ProfileIlluminant {
                light: ProfileLight::Chromaticity { x: 0.7, y: 0.4 },
                ..ok.clone()
            }])),
            "raw.colour.illuminants[0].light"
        );
        assert_eq!(
            refuse(profile(vec![ProfileIlluminant {
                color_matrix: [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]],
                ..ok.clone()
            }])),
            "raw.colour.illuminants[0].color_matrix"
        );
        assert_eq!(
            refuse(profile(vec![ProfileIlluminant {
                camera_calibration: Some([[f64::NAN; 3]; 3]),
                ..ok.clone()
            }])),
            "raw.colour.illuminants[0].camera_calibration"
        );
        assert_eq!(
            refuse(profile(vec![ProfileIlluminant {
                forward_matrix: Some([[1.0, -1.0, 0.0], FM[1], FM[2]]),
                ..ok.clone()
            }])),
            "raw.colour.illuminants[0].forward_matrix"
        );
        assert_eq!(
            refuse(profile(vec![
                ProfileIlluminant {
                    light: ProfileLight::A,
                    forward_matrix: Some(FM),
                    ..ok.clone()
                },
                ok.clone()
            ])),
            "raw.colour.illuminants[1].forward_matrix"
        );
        assert_eq!(
            refuse(CameraProfile {
                illuminants: vec![ok.clone()],
                analog_balance: Some([1.0, 0.0, 1.0])
            }),
            "raw.colour.analog_balance"
        );
        // An unknown light alone, and a chromaticity, are fine.
        CameraColour::Stated(profile(vec![ProfileIlluminant {
            light: ProfileLight::Unknown,
            ..ok.clone()
        }]))
        .check("raw.colour")
        .unwrap();
        CameraColour::Stated(profile(vec![
            ProfileIlluminant {
                light: ProfileLight::Chromaticity {
                    x: 0.4476,
                    y: 0.4074,
                },
                ..ok.clone()
            },
            ok,
        ]))
        .check("raw.colour")
        .unwrap();
    }
}
