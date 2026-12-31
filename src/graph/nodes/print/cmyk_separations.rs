//! `CmykSeparations`: a picture as one 8-bit plate per ink.

use serde::{Deserialize, Serialize};

use super::plates::{Plate, PlateInk, PlatesValue, ProcessInk, SpotColour};
use super::separate;
use crate::error::PixlError;
use crate::graph::nodes::pipeline::FileSource;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::print::ink_u8;

/// The process plates' order.
const PROCESS: [ProcessInk; 4] = [
    ProcessInk::Cyan,
    ProcessInk::Magenta,
    ProcessInk::Yellow,
    ProcessInk::Black,
];

/// Separate `image` through the CMYK profile `profile` into plates, then one
/// plate per spot from the `spots` planes (wired in `spots` order, at the
/// picture's own rectangle, each sample rounded once to 8 bits). Refused by
/// `spots` when the plane count differs from the payload's or a plane's
/// rectangle is not the picture's.
///
/// The output is `Value::Plates` (C, M, Y, K, then the spots, 8-bit): trap it
/// with `PlateTrap`, write it with `EncodePlates`. A spot is a
/// [`SpotColour`]: the caller's name and its CMYK or Lab alternate; no spot
/// colour library ships. Reads the picture whole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CmykSeparations {
    /// The caller's CMYK ICC profile.
    pub profile: FileSource,
    /// One per plane on the `spots` port, in order.
    pub spots: Vec<SpotColour>,
}

impl Op for CmykSeparations {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("spots", ValueType::Plane, Arity::Variadic),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Plates
    }

    fn validate(&self) -> Result<(), PixlError> {
        for (i, s) in self.spots.iter().enumerate() {
            s.validate(&format!("spots[{i}]"))?;
            if self.spots[..i].iter().any(|o| o.name == s.name) {
                return Err(PixlError::invalid(
                    &format!("spots[{i}].name"),
                    format!("{:?} is stated twice", s.name),
                ));
            }
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let wired = cx.inputs.iter().filter(|i| i.port == 1).count();
        if wired != self.spots.len() {
            return Err(PixlError::invalid(
                "spots",
                format!(
                    "{} spots are stated and {wired} coverage planes are wired — one plane per spot",
                    self.spots.len()
                ),
            ));
        }
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(image) = inputs.image(0) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        let (inks, description) = separate(image, &self.profile, &cx.plan, cx.threads.workers())?;
        let rect = image.rect;
        let n = rect.pixels();
        let planes: Vec<_> = inputs.planes(1).collect();
        if let Some(k) = planes.iter().position(|p| p.rect != rect) {
            return Err(PixlError::invalid(
                &format!("spots[{k}]"),
                format!(
                    "the coverage plane covers {:?} and the picture {rect:?} — a spot is separated at the picture's geometry; PIXL will not resample it",
                    planes[k].rect
                ),
            ));
        }
        let mut plates: Vec<Plate> = PROCESS
            .iter()
            .enumerate()
            .map(|(k, ink)| Plate {
                ink: PlateInk::Process(*ink),
                samples: inks.iter().skip(k).step_by(4).map(|&v| ink_u8(v)).collect(),
            })
            .collect();
        for (spot, plane) in self.spots.iter().zip(planes) {
            plates.push(Plate {
                ink: PlateInk::Spot(spot.clone()),
                samples: plane.data.iter().map(|&v| ink_u8(v)).collect(),
            });
        }
        debug_assert!(plates.iter().all(|p| p.samples.len() == n));
        cx.detail = Some(format!(
            "CMYK separations through '{description}' (perceptual, black-point compensation)"
        ));
        Ok(Value::Plates(std::sync::Arc::new(PlatesValue {
            rect,
            plates,
        })))
    }
}
