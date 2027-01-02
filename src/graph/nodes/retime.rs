//! `Retime`: an image at a mapped time — output time `t` shows the source
//! at `offset` plus what its speed reads from 0 to `t` (`t × speed` when that
//! is constant, its integral over a ramp), held inside `clamp` when one is stated
//! (temporal reach). Speed 0 is a freeze of `offset`, a negative speed
//! plays backwards, and `clamp` holds the first or last frame past the
//! played segment (a freeze point, a clip's ends).

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Stated, Value, ValueType,
};
use crate::time::{Speed, Time};

/// A picture at another time: an offset, a speed (0 freezes, below 0 plays backwards) or a speed ramp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Retime {
    /// The source time shown at output time 0, in seconds.
    pub offset: Time,
    /// Source seconds per output second, over output time: 1 is normal, 2
    /// twice as fast, 0 a freeze, negative plays backwards.
    pub speed: Speed,
    /// `[low, high]`: the mapped source time is held inside it (`low <=
    /// high`).
    pub clamp: Option<[Time; 2]>,
}

impl Retime {
    /// The source time shown at `at`.
    fn shown(&self, at: Time) -> Time {
        let t = self.offset + self.speed.passed(at);
        match self.clamp {
            Some([lo, hi]) => t.clamped(lo, hi),
            None => t,
        }
    }
}

impl Op for Retime {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("source", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.offset.validate("offset")?;
        self.speed.validate("speed")?;
        if let Some([lo, hi]) = self.clamp {
            lo.validate("clamp[0]")?;
            hi.validate("clamp[1]")?;
            if lo > hi {
                return Err(PixlError::invalid("clamp", "low must not exceed high"));
            }
        }
        Ok(())
    }

    fn times(&self, at: Time, _port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        Some(vec![self.shown(at)])
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.offset == Time::ZERO && self.speed == Speed::ONE && self.clamp.is_none()).then_some(0)
    }

    // Its input's picture, of another time.
    fn states(&self, _cx: &PlanCx, inputs: &[Option<Stated>]) -> Option<Stated> {
        inputs.first().copied().flatten()
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no source image"));
        };
        Ok(Value::Image(ImageValue::cut(img, rect)?))
    }
}
