//! `MaskMeasure`: `measure_mask` on the graph's planes — the mask on port
//! `mask`, the planes it is compared with on `compare` (in edge order, each
//! binarised at its own `compare` threshold), a depth plane on `depth` when
//! `depth` states its check. Every plane lies on the mask's rectangle
//! (refused by `inputs` otherwise); bounds are in that rectangle's pixels.
//! The report (`MaskMeasureReport`) is the node's `Measurement`.

use serde::{Deserialize, Serialize};

use super::image_analysis::measured;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PlaneValue, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::mask_measure::{DepthCheck, MaskMeasureRequest, MaskPlane, PlaneInput};

/// How the mask's edges sit on the plane on port `depth`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DepthEdges {
    /// As `DepthCheck::edge_percentile`.
    pub edge_percentile: f32,
    /// As `DepthCheck::edge_tolerance`.
    pub edge_tolerance: u32,
}

/// One measurement of the mask on port `mask`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskMeasure {
    /// The mask's threshold, as `MaskPlane::threshold`.
    pub threshold: f32,
    /// One threshold per plane on port `compare`, in edge order; as many as
    /// there are edges (refused by `compare`).
    pub compare: Vec<f32>,
    /// As `MaskMeasureRequest::boundary_tolerance`.
    pub boundary_tolerance: u32,
    /// The depth check: `Some` exactly when port `depth` has an edge
    /// (refused by `depth`).
    pub depth: Option<DepthEdges>,
}

impl Op for MaskMeasure {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("mask", ValueType::Plane, Arity::Required),
            PortSpec::new("compare", ValueType::Plane, Arity::Variadic),
            PortSpec::new("depth", ValueType::Plane, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Measurement
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn exact(&self) -> bool {
        false
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let mask = inputs
            .plane(0)
            .ok_or_else(|| PixlError::invariant(&cx.field, "the mask plane is missing"))?;
        let on = |p: &PlaneValue, port: &str| -> Result<PlaneInput, PixlError> {
            match p.rect == mask.rect {
                true => Ok(PlaneInput::F32 {
                    width: p.rect.width,
                    height: p.rect.height,
                    data: p.data.clone(),
                }),
                false => Err(PixlError::invalid(
                    "inputs",
                    format!(
                        "the plane on port {port} lies on {:?}, the mask on {:?} — measure planes on one rectangle",
                        p.rect, mask.rect
                    ),
                )),
            }
        };
        let compared: Vec<_> = inputs.planes(1).collect();
        if compared.len() != self.compare.len() {
            return Err(PixlError::invalid(
                "compare",
                format!(
                    "names {} thresholds for {} planes on port compare — one each",
                    self.compare.len(),
                    compared.len()
                ),
            ));
        }
        let compare = compared
            .iter()
            .zip(&self.compare)
            .map(|(p, &threshold)| {
                Ok(MaskPlane {
                    plane: on(p, "compare")?,
                    threshold,
                })
            })
            .collect::<Result<Vec<_>, PixlError>>()?;
        let depth = match (self.depth, inputs.plane(2)) {
            (Some(d), Some(p)) => Some(DepthCheck {
                plane: on(p, "depth")?,
                edge_percentile: d.edge_percentile,
                edge_tolerance: d.edge_tolerance,
            }),
            (None, None) => None,
            (Some(_), None) => {
                return Err(PixlError::invalid(
                    "depth",
                    "states a depth check, and port depth has no plane — connect one or set depth to None",
                ));
            }
            (None, Some(_)) => {
                return Err(PixlError::invalid(
                    "depth",
                    "is None, and port depth has a plane — state the check or disconnect it",
                ));
            }
        };
        let threads = u32::try_from(cx.threads.workers())
            .map_err(|_| PixlError::invalid("threads", "must be 1–1024"))?;
        Ok(measured(crate::mask_measure::measure_mask(
            MaskMeasureRequest {
                mask: MaskPlane {
                    plane: on(mask, "mask")?,
                    threshold: self.threshold,
                },
                compare,
                boundary_tolerance: self.boundary_tolerance,
                depth,
                threads,
                limits: cx.limits.cloned(),
            },
        )?))
    }
}
