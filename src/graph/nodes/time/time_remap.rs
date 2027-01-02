//! `TimeRemap`: an image at a time its own curve states.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, RenderSpan, Value,
    ValueType,
};
use crate::time::{Rational, Time};

/// Parts of a second a remapped time is rounded to: a flick, of which the
/// frames of every film, video and NTSC rate and the samples of every audio
/// rate are whole numbers.
const FLICKS: f64 = 705_600_000.0;

/// The `source` as it is at `seconds`. A curve on `seconds` plays it at any
/// speed, stops it, or runs it back: what an editor's time remapping keys.
/// (`Retime` states a speed instead.) Refused by `seconds` when it is not
/// within a hundred years of 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TimeRemap {
    /// The source's time in seconds, taken to the nearest 1/705 600 000.
    pub seconds: f64,
}

impl Op for TimeRemap {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("source", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        // A hundred years of flicks fit an i64.
        if !(self.seconds.is_finite() && self.seconds.abs() <= 3.2e9) {
            return Err(PixlError::invalid(
                "seconds",
                format!("must be within ±3.2e9, got {}", self.seconds),
            ));
        }
        Ok(())
    }

    fn times(&self, _at: Time, _port: usize, _span: RenderSpan) -> Option<Vec<Time>> {
        Some(vec![Time::seconds(Rational {
            num: (self.seconds * FLICKS).round() as i64,
            den: FLICKS as i64,
        })])
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no source image"));
        };
        Ok(Value::Image(ImageValue::cut(img, rect)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame's time in decimal seconds is that frame's, at an NTSC rate too.
    #[test]
    fn a_frame_in_seconds_is_the_frame() {
        for (num, den) in [(1, 30), (7, 24), (5 * 1001, 30_000)] {
            let map = TimeRemap {
                seconds: num as f64 / den as f64,
            };
            let got = map
                .times(Time::ZERO, 0, RenderSpan::Instant)
                .expect("its own times");
            assert_eq!(got, [Time::seconds(Rational { num, den })]);
        }
    }
}
