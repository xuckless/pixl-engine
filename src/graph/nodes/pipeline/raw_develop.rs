//! `RawDevelop`: a `Mosaic` developed into an image — the classic clamped
//! develop (`RawMode::Develop`'s six toggles) or the scene develop into
//! linear PixlRGB (`RawMode::Scene`: white balance, highlights, a classic,
//! AHD or learned demosaic, camera colour, DCP; the mosaic denoise is a
//! `MosaicDenoise` node before it) — at the
//! frame its `RawDecode` stated, then ingested like any decoded picture. A
//! scene develop's image is scene-referred, and states the camera's planes
//! (`ImagePlanes::Camera`). Replaces `raw::develop_sensor` as `convert`
//! called it.
//!
//! A region: the sensor is read whole (its `Mosaic` is), and a full-size
//! scene develop with a learned demosaic and no wavelet denoise runs the
//! model only under the plan's rectangle (E66, `raw_scene::CutFor`: those
//! pixels are the whole develop's, to the bit); every other develop runs
//! over the whole frame. Either way only the rectangle is ingested.

use serde::{Deserialize, Serialize};

use super::{Decoded, SourceColour, ingest};
use crate::color::grade::Denoise;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::framing::Orientation;
use crate::graph::{
    Arity, Brings, EvalCx, Inputs, MosaicValue, Op, PlanCx, PortSpec, Reach, Rect, Referred, Value,
    ValueType,
};
use crate::raw::demosaic_model::SceneDemosaic;
use crate::request::{
    CameraColour, DngCrop, DngOpcodes, Highlights, RawMode, RawReport, RawResolution,
    RawWhiteBalance,
};

/// How the photosites become pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[allow(clippy::large_enum_variant)]
#[serde(deny_unknown_fields)]
pub enum RawDevelopMode {
    /// The classic develop into 16-bit samples (sRGB primaries when
    /// calibrated), each step a stated toggle.
    Clamped {
        /// Rescale black and white levels to the full sample range.
        scaling: bool,
        /// Interpolate the colour filter array; off gives the mosaic as grey.
        demosaic: bool,
        /// Apply the camera's as-shot white balance.
        white_balance: bool,
        /// Apply the camera's colour, into sRGB primaries.
        calibrate: bool,
        /// Apply the sRGB curve; off leaves linear light.
        srgb_gamma: bool,
        /// Where the camera's colour matrix comes from.
        colour: CameraColour,
    },
    /// The scene develop into unclamped linear PixlRGB.
    Scene {
        /// Which white the frame is balanced to.
        white_balance: RawWhiteBalance,
        /// What happens to clipped highlights.
        highlights: Highlights,
        /// The wavelet denoise on the developed frame (it measures the
        /// whole frame).
        denoise: Option<Denoise>,
        /// Where the camera's colour matrix comes from.
        colour: CameraColour,
        /// The denoise on the mosaic, before the demosaic.
        demosaic: SceneDemosaic,
    },
}

/// A RAW developed into a picture: white balance, highlights, demosaic and camera colour.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RawDevelop {
    /// Which develop runs, with its settings.
    pub mode: RawDevelopMode,
    /// What the developed pixels are: `Embedded` reads the develop's own
    /// description (sRGB or linear sRGB when calibrated, linear PixlRGB for
    /// a scene develop); an uncalibrated frame (camera RGB) states none and
    /// must be stated.
    pub colour: SourceColour,
}

/// How a mosaic's frame is turned: as its file states, when it is planned
/// upright.
pub(crate) fn orientation(m: &MosaicValue) -> Orientation {
    match m.frame.upright {
        true => Orientation::from_exif(m.file_orientation).unwrap_or(Orientation::Normal),
        false => Orientation::Normal,
    }
}

/// A scene develop's report as the node's line: what demosaiced it, which
/// colour path and at what weights, and what its highlight step changed.
/// Thread-invariant, like the pixels.
pub(crate) fn line(report: &RawReport) -> String {
    let matrices: Vec<String> = report
        .matrices
        .iter()
        .map(|m| {
            format!(
                "{} {:.0} K weight {:.6} ({})",
                m.illuminant, m.temperature_kelvin, m.weight, m.source
            )
        })
        .collect();
    format!(
        "{}; {:?}; {}; highlight_changes={} defective_photosites={} clipped_photosites={}{}",
        report.demosaic,
        report.colour_path,
        matrices.join("; "),
        report.highlight_changes,
        report.defective_photosites,
        report.clipped_photosites,
        report
            .profile_tables
            .as_ref()
            .map_or_else(String::new, |l| format!("; {l}")),
    )
}

impl RawDevelop {
    /// The develop this node runs, on a mosaic framed at `crop` and
    /// `resolution`.
    fn raw_mode(&self, crop: DngCrop, resolution: RawResolution) -> RawMode {
        match self.mode.clone() {
            RawDevelopMode::Clamped {
                scaling,
                demosaic,
                white_balance,
                calibrate,
                srgb_gamma,
                colour,
            } => RawMode::Develop {
                scaling,
                demosaic,
                white_balance,
                calibrate,
                srgb_gamma,
                crop,
                resolution,
                colour,
                // Run at the decode; the develop never reads it.
                dng_opcodes: DngOpcodes::APPLY,
            },
            RawDevelopMode::Scene {
                white_balance,
                highlights,
                denoise,
                colour,
                demosaic,
            } => RawMode::Scene {
                white_balance,
                highlights,
                crop,
                denoise,
                resolution,
                colour,
                dng_opcodes: DngOpcodes::APPLY,
                mosaic_denoise: None,
                demosaic,
            },
        }
    }
}

impl Op for RawDevelop {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("mosaic", ValueType::Mosaic, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        // `Full` and `None` stand for the decode's, which `eval` holds.
        self.raw_mode(DngCrop::None, RawResolution::Full)
            .check()
            .map_err(|e| super::renamed(e, "raw", "mode"))?;
        let dcp = match &self.mode {
            RawDevelopMode::Clamped {
                colour: CameraColour::Dcp(d),
                ..
            } if d.has_tables() => {
                return Err(PixlError::invalid(
                    "mode.colour",
                    "a DCP's HueSatMap, LookTable and tone curve run in the scene develop — use RawDevelopMode::Scene, or state the profile with its tables and tone curve left out",
                ));
            }
            RawDevelopMode::Scene {
                colour: CameraColour::Dcp(d),
                ..
            } => d,
            RawDevelopMode::Clamped { .. } | RawDevelopMode::Scene { .. } => return Ok(()),
        };
        if dcp.tone_curve.is_some() {
            return Err(PixlError::invalid(
                "mode.colour.tone_curve",
                "the develop runs no tone curve: state it as a MasterLook of MasterLookKind::ProfileTone after this node, and leave it out here",
            ));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn exact(&self) -> bool {
        !matches!(
            self.mode,
            RawDevelopMode::Scene {
                denoise: Some(_),
                ..
            }
        )
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(crate::graph::Value::Mosaic(m)) = inputs.one(0) else {
            return Err(PixlError::invariant(&cx.field, "no mosaic to develop"));
        };
        let mode = self.raw_mode(m.frame.crop, m.frame.resolution);
        // The checks that need the decode's resolution.
        mode.check().map_err(|e| super::renamed(e, "raw", "mode"))?;
        let want = match (cx.rect, cx.plan.extent, m.frame.resolution) {
            (Some(r), Some(e), RawResolution::Full) => Some(r.intersect(e))
                .filter(|r| !r.is_empty())
                .map(|r| MaskBounds {
                    x: r.x as u32,
                    y: r.y as u32,
                    width: r.width,
                    height: r.height,
                }),
            (None, _, _)
            | (_, None, _)
            | (Some(_), Some(_), RawResolution::Cell | RawResolution::Binned { .. }) => None,
        };
        let cut_for = move |_upright: (u32, u32)| want;
        let (img, report) = crate::raw::develop_sensor(
            &m.sensor,
            mode,
            m.exif.clone(),
            orientation(m),
            cx.threads.workers(),
            cx.cancel,
            crate::ai::session::Sessions::of(&cx.plan.resources.model_sessions),
            Some(&cut_for),
        )
        .map_err(|e| super::renamed(e, "raw", "mode"))?;
        if let Some(report) = &report {
            cx.detail = Some(line(report));
        }
        let scene = matches!(self.mode, RawDevelopMode::Scene { .. });
        let mut value = ingest(Decoded::Image(img), &self.colour, "colour", cx)?;
        if scene {
            value.colour.referred = Referred::Scene;
            value.colour.unbounded = true;
        }
        super::source_value(value, cx)
    }

    fn brings(&self) -> Brings {
        Brings::Part
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::nodes::pipeline::FileSource;
    use crate::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
    use crate::raw::dcp::{DcpProfile, HueSatTable, TableEncoding};
    use crate::request::{CameraProfile, ProfileIlluminant, ProfileLight};

    /// What a request's checks refuse, a hand-built graph's nodes refuse too.
    #[test]
    fn the_nodes_refuse_what_a_request_would() {
        let table = HueSatTable {
            hue_divisions: 1,
            sat_divisions: 2,
            val_divisions: 1,
            entries: vec![[0.0, 1.0, 1.0]; 2],
        };
        let light = |light| ProfileIlluminant {
            light,
            color_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            camera_calibration: None,
            forward_matrix: None,
        };
        let dcp = DcpProfile {
            name: None,
            unique_camera_model: None,
            calibration_signature: None,
            copyright: None,
            camera: CameraProfile {
                illuminants: vec![light(ProfileLight::A), light(ProfileLight::D65)],
                analog_balance: None,
            },
            hue_sat_maps: vec![table.clone(); 2],
            hue_sat_map_encoding: TableEncoding::Linear,
            look_table: None,
            look_table_encoding: TableEncoding::Linear,
            tone_curve: None,
            baseline_exposure_offset: 0.0,
        };
        let mut short = dcp.clone();
        short.hue_sat_maps[1].entries.pop();
        let curve = DcpProfile {
            tone_curve: Some(vec![[0.0, 0.0], [1.0, 1.0]]),
            ..dcp.clone()
        };
        let scene = |d: DcpProfile| RawDevelopMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Clip,
            denoise: None,
            colour: CameraColour::Dcp(Box::new(d)),
            demosaic: SceneDemosaic::Classic,
        };
        let clamped = RawDevelopMode::Clamped {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            colour: CameraColour::Dcp(Box::new(dcp.clone())),
        };
        let field = |e: Result<(), PixlError>| match e {
            Ok(()) => String::new(),
            Err(PixlError::InvalidRequest { field, .. }) => field,
            Err(other) => panic!("{other:?}"),
        };
        for (mode, want) in [
            (scene(dcp.clone()), ""),
            (scene(short), "mode.colour.hue_sat_maps[1]"),
            (scene(curve), "mode.colour.tone_curve"),
            (clamped, "mode.colour"),
        ] {
            let node = RawDevelop {
                mode,
                colour: SourceColour::Embedded,
            };
            assert_eq!(field(node.validate()), want);
        }
        for (factor, want) in [(64, ""), (65, "frame.resolution.factor")] {
            let node = RawDecode {
                source: FileSource::Path(String::new()),
                dng_opcodes: DngOpcodes::APPLY,
                frame: RawFrame {
                    crop: DngCrop::None,
                    resolution: RawResolution::Binned { factor },
                    upright: true,
                },
            };
            assert_eq!(field(node.validate()), want);
        }
    }
}
