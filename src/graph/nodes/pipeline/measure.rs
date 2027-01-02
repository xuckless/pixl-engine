//! `Measure`: `analyze`'s statistics (histograms, percentiles, clipping,
//! hue, noise, scopes) of the image as it stands — linear PixlRGB, its
//! range the image's headroom — or of what a sink would write of it in
//! `signal`, as `ImageStats` in a `Measurement`: `ConvertRequest::measure`.
//! A plane on port `weights` says how much of each pixel counts.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::encode_file::{OutputSignal, egress, source_meta};
use super::image_in;
use crate::analyze::MeasureAt;
use crate::color::HdrSignal;
use crate::color::master::WHITE_NITS;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::request::{Depth, Dither};

/// A picture's histograms, percentiles, clipping, hue, noise and scopes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Measure {
    /// The knobs, as `ConvertRequest::measure` states them.
    pub measure: crate::analyze::Measure,
    /// The signal the values are read in, as an `EncodeFile` states its own:
    /// given exactly when `measure.at` is `Output`.
    pub signal: Option<OutputSignal>,
}

const IMAGE: usize = 0;
const METADATA: usize = 1;
const WEIGHTS: usize = 2;

impl Op for Measure {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("metadata", ValueType::Measurement, Arity::Optional),
            PortSpec::new("weights", ValueType::Plane, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Measurement
    }

    fn validate(&self) -> Result<(), PixlError> {
        match (self.measure.at, &self.signal) {
            (MeasureAt::Working, None) | (MeasureAt::Output, Some(_)) => self.measure.validate(),
            (MeasureAt::Working, Some(_)) => Err(PixlError::invalid(
                "signal",
                "MeasureAt::Working measures the image as it stands — set signal to None, or measure at Output",
            )),
            (MeasureAt::Output, None) => Err(PixlError::invalid(
                "signal",
                "MeasureAt::Output reads the values a sink would write — state its signal",
            )),
        }
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, IMAGE, cx)?;
        let alpha = match &img.alpha {
            Some(a) => Some(a.cpu()?),
            None => None,
        };
        let (channels, size) = (img.channels as usize, (img.rect.width, img.rect.height));
        let weights = match inputs.plane(WEIGHTS) {
            None => None,
            Some(p) if p.rect != img.rect => {
                return Err(PixlError::invalid(
                    "inputs",
                    format!(
                        "the plane on port weights lies on {:?}, the image on {:?} — measure both on one rectangle",
                        p.rect, img.rect
                    ),
                ));
            }
            Some(p) => match p.data.iter().find(|w| !(0.0..=1.0).contains(*w)) {
                Some(w) => {
                    return Err(PixlError::invalid(
                        "weights",
                        format!("a weight is 0.0..=1.0, the plane holds {w}"),
                    ));
                }
                None => Some(p.data.as_slice()),
            },
        };
        let stats = match &self.signal {
            None => crate::analyze::measure_working(
                img.rgb.cpu()?,
                channels,
                alpha,
                weights,
                size,
                Depth::F32,
                &self.measure,
                cx.threads.workers(),
                img.colour.headroom_nits.map(|peak_nits| HdrSignal {
                    reference_white_nits: WHITE_NITS,
                    peak_nits,
                }),
                cx.cancel,
            )?,
            Some(signal) => {
                let (bytes, _) = egress(
                    img,
                    signal,
                    Depth::F32,
                    Dither::None,
                    source_meta(inputs, METADATA)?,
                    ("signal", "signal"),
                    cx,
                )?;
                let values: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                crate::analyze::measure_encoded(
                    &values,
                    channels,
                    alpha,
                    weights,
                    size,
                    &self.measure,
                    cx.threads.workers(),
                    cx.cancel,
                )?
            }
        };
        Ok(Value::Measurement(Arc::new(stats)))
    }
}
