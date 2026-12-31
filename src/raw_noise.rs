//! `raw_noise` (0.21.0, E65): a RAW mosaic's noise, read as a develop
//! reads it and nothing developed. A host keeps the numbers (by camera and
//! ISO, its own table: the engine holds none), shows the user what a
//! model was told, and states them back (`MosaicNoise::Stated`) for a
//! frame whose own reading it does not want to repeat.
//!
//! The reading is a learned demosaic's (`DemosaicNoise::Map`): the area a
//! `RawMode::Scene` develop with the same `crop` and `dng_opcodes` reads,
//! scaled (`(v − black) / (white − black)`), before the white balance and
//! with no mosaic denoiser, band by band; so its planes are that develop's
//! `noise_planes` to the bit. A plane that has no line says why, and the
//! call is not refused for it.

use std::sync::Arc;
use std::time::Instant;

use crate::cancel::{Cancel, CancelToken};
use crate::color::mask::MaskBounds;
use crate::demosaic::Layout;
use crate::error::PixlError;
use crate::raw::demosaic_model::RawCfa;
use crate::raw::mosaic_denoise::{
    Fit, MosaicNoise, MosaicPlaneNoise, PlaneReading, bayer_offsets, green_blocks, measure_banded,
    measure_blocks, plane_readings,
};
use crate::raw::sensor::{Area, Layout as SensorLayout};
use crate::request::{DngCrop, DngOpcodes, InputFormat, Source};

/// What `raw_noise` reads.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RawNoiseRequest {
    /// A RAW file (a camera format or a DNG).
    pub source: Source,
    /// The area read, as a `Scene` develop's `crop` says: `None` the whole
    /// stored image, `ActiveArea` and `Best` the active area (`Best`'s
    /// default crop is cut after the develop; the noise is the area's).
    pub crop: DngCrop,
    /// A DNG's opcode lists as the develop applies them; a camera format
    /// has none, and this is not looked at.
    pub dng_opcodes: DngOpcodes,
    /// How the noise is read: `Measured`, `MeasuredFloor`,
    /// `MeasuredGreenFloor` or `DngNoiseProfile` (refused by `noise` when
    /// the file carries none). `Stated` is refused by `noise`: it is not
    /// read from the frame.
    pub noise: MosaicNoise,
    /// `1..=1024`.
    pub threads: u32,
    /// Looked at between bands of the reading.
    #[serde(skip)]
    pub cancel: Option<Arc<CancelToken>>,
    /// The largest stored image this request may decode, checked from the
    /// file's header before a photosite is read ([`crate::limits::Limits`]).
    pub limits: Option<crate::limits::Limits>,
}

/// What `raw_noise` read.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RawNoiseReport {
    /// The sensor's filter, as probe's `raw_cfa` says it.
    pub cfa: RawCfa,
    /// The area read, in the stored image's photosites.
    pub area: MaskBounds,
    /// Where the noise came from, in a develop report's words
    /// (`DemosaicModelReport::noise_from`).
    pub noise_from: String,
    /// Each plane: R, Gr, Gb, B for Bayer; R, G, B for X-Trans.
    pub planes: Vec<RawPlaneReading>,
    /// Decoding the sensor and reading its noise.
    pub read_ms: u64,
}

/// One plane's noise, or why there is none.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RawPlaneReading {
    /// `"R"`, `"Gr"`, `"Gb"`, `"B"`; X-Trans `"R"`, `"G"`, `"B"`.
    pub plane: String,
    /// Its line, as a develop's `noise_planes` would hold it; `None` when
    /// it has none.
    pub noise: Option<MosaicPlaneNoise>,
    /// Why it has none (the plane's flat tiles, or green's for a plane told
    /// green's line); `None` when it has one.
    pub unread: Option<String>,
}

/// Read a RAW mosaic's noise without developing it.
pub fn raw_noise(request: RawNoiseRequest) -> Result<RawNoiseReport, PixlError> {
    if !(1..=1024).contains(&request.threads) {
        return Err(PixlError::invalid(
            "threads",
            format!("must be 1–1024, got {}", request.threads),
        ));
    }
    if let Some(l) = &request.limits {
        l.validate("limits")?;
    }
    if let MosaicNoise::Stated { .. } = request.noise {
        return Err(PixlError::invalid(
            "noise",
            "a stated noise is not read from the frame — name Measured, MeasuredFloor, MeasuredGreenFloor or DngNoiseProfile",
        ));
    }
    let threads = request.threads as usize;
    let cancel = Cancel::of(request.cancel.as_ref());
    let started = Instant::now();
    let (data, _) = crate::read_source(request.source)?;
    crate::decode::check_declared(InputFormat::Raw, &data)?;
    let cap = crate::limits::Cap::new(request.limits.as_ref(), "source");
    let noise = request.noise;
    let (cfa, area, noise_from, planes) = crate::raw::with_sensor(
        &data,
        request.dng_opcodes,
        threads,
        cancel,
        cap,
        |sensor| {
            let cfa = match &sensor.layout {
                SensorLayout::Cfa(cfa) if cfa.colour_count() == 3 => cfa,
                _ => {
                    return Err(PixlError::unsupported(
                        "raw noise",
                        "this sensor's data is not a red/green/blue colour filter array — its noise is read only from a Bayer or X-Trans mosaic",
                    ));
                }
            };
            crate::raw_scene::check_levels(sensor)?;
            let (area, _) = crate::raw_scene::areas(sensor, request.crop);
            let at_area = cfa.shifted(area.x, area.y);
            let layout = at_area.layout().ok_or_else(|| {
                PixlError::invalid(
                    "noise",
                    format!(
                        "a measured noise reads a Bayer mosaic's planes or an X-Trans mosaic's green blocks, and this sensor's filter is `{}`",
                        at_area.name()
                    ),
                )
            })?;
            let (w, h) = (area.width, area.height);
            let mut rows = |y: usize, n: usize| -> Result<Vec<f32>, PixlError> {
                cancel.check("decode")?;
                let sub = Area {
                    y: area.y + y,
                    height: n,
                    ..area
                };
                Ok(crate::raw_scene::scale(sensor, sub, true, threads))
            };
            let profile = sensor.noise_profile.as_deref();
            let (from, planes) = match layout {
                Layout::Bayer => {
                    let at = bayer_offsets(&at_area).ok_or_else(|| {
                        PixlError::invalid("noise", "the Bayer filter's places cannot be read")
                    })?;
                    let (from, planes) = plane_readings(
                        noise,
                        profile,
                        &mut |read| measure_banded(w, h, &at, read, &mut rows),
                        "noise",
                    )?;
                    (from, planes.into_iter().map(reading).collect())
                }
                Layout::XTrans => {
                    let first = green_blocks(&at_area);
                    let (from, four) = plane_readings(
                        noise,
                        profile,
                        &mut |read| -> Result<[Fit; 4], PixlError> {
                            let first = first.ok_or_else(|| {
                                PixlError::invalid(
                                    "noise",
                                    "this X-Trans filter's green blocks do not lie every third photosite — state the noise, or use a DNG's NoiseProfile",
                                )
                            })?;
                            let green = measure_blocks(w, h, first, read.floor, &mut rows)?;
                            Ok([green.clone(), green.clone(), green.clone(), green])
                        },
                        "noise",
                    )?;
                    (from, x_trans(four))
                }
            };
            Ok((RawCfa::of(layout), area, from, planes))
        },
    )?;
    Ok(RawNoiseReport {
        cfa,
        area: MaskBounds {
            x: area.x as u32,
            y: area.y as u32,
            width: area.width as u32,
            height: area.height as u32,
        },
        noise_from,
        planes,
        read_ms: started.elapsed().as_millis() as u64,
    })
}

/// A plane's reading as the report states it.
fn reading(plane: PlaneReading) -> RawPlaneReading {
    match plane {
        Ok(noise) => RawPlaneReading {
            plane: noise.plane.clone(),
            noise: Some(noise),
            unread: None,
        },
        Err((plane, why)) => RawPlaneReading {
            plane,
            noise: None,
            unread: Some(why),
        },
    }
}

/// An X-Trans reading's four (R, G, G, B, as the readings are made) as R,
/// G, B, the develop's own (`NoiseMap::resolve`): only G carries a fit.
fn x_trans(four: Vec<PlaneReading>) -> Vec<RawPlaneReading> {
    [(0, "R"), (1, "G"), (3, "B")]
        .iter()
        .map(|&(i, name)| {
            let mut r = reading(four[i].clone());
            r.plane = name.to_string();
            if let Some(n) = r.noise.as_mut() {
                n.plane = name.to_string();
                if name != "G" {
                    n.fit = None;
                }
            }
            r
        })
        .collect()
}
