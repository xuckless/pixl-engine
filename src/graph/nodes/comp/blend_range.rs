//! `BlendRange`: Photoshop's Blend If for one channel of one picture, as the
//! coverage it leaves.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::color::cms::SpaceMove;
use crate::color::{ColourSpaceRef, RenderingIntent};
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach, Rect,
    Value, ValueType,
};
use crate::par;

/// Port `image`, RGB: the value `v` of each pixel is the weighted sum of its
/// channels as encoded in `space`, and `range` says how much of a pixel of that
/// value shows: nothing below `range[0]`, all from `range[1]` to `range[2]`,
/// nothing above `range[3]`, straight between (two equal ends are a step that
/// keeps the value itself). A clear pixel shows in full, there being nothing to
/// compare: the Coverage plane is `1 + a·(shown − 1)` of the alpha `a`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BlendRange {
    /// The encoding the values are compared in; an RGB space.
    pub space: ColourSpaceRef,
    /// What each of red, green and blue counts for, each finite and at least 0.
    pub weights: [f32; 3],
    /// Four values in `0..=1` of the encoding, none below the one before.
    pub range: [f32; 4],
}

impl BlendRange {
    /// What of a pixel of value `v` shows.
    fn shown(&self, v: f32) -> f32 {
        let [a, b, c, d] = self.range;
        let up = if v >= b {
            1.0
        } else if v <= a {
            0.0
        } else {
            (v - a) / (b - a)
        };
        let down = if v <= c {
            1.0
        } else if v >= d {
            0.0
        } else {
            (d - v) / (d - c)
        };
        up * down
    }
}

impl Op for BlendRange {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.space.is_grey() {
            return Err(PixlError::invalid("space", "must be an RGB space"));
        }
        if !self.weights.iter().all(|w| w.is_finite() && *w >= 0.0) {
            return Err(PixlError::invalid(
                "weights",
                "must be finite and at least 0",
            ));
        }
        let [a, b, c, d] = self.range;
        if !(0.0 <= a && a <= b && b <= c && c <= d && d <= 1.0) {
            return Err(PixlError::invalid(
                "range",
                "must be four values in 0..=1, none below the one before",
            ));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        if img.channels != 3 {
            return Err(PixlError::invalid("inputs", "the image must be RGB"));
        }
        cx.cancel.check(&cx.field)?;
        let img = ImageValue::cut_on(img, rect, &cx.threads)?;
        let mut encoded = copy_on(img.rgb.cpu()?, &cx.threads);
        SpaceMove::into_named(&self.space, 3, RenderingIntent::RelativeColorimetric, false)?
            .apply(&mut encoded, cx.threads.workers())?;
        let alpha = img.alpha.as_ref().map(|a| a.cpu()).transpose()?;
        let w = self.weights;
        let mut data = vec![0f32; rect.pixels()];
        par::for_each_run_min(
            &mut data,
            1,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first, run| {
                for (i, v) in run.iter_mut().enumerate() {
                    let k = first + i;
                    let c = &encoded[k * 3..k * 3 + 3];
                    let y = w[0] * c[0] + w[1] * c[1] + w[2] * c[2];
                    let a = alpha.map_or(1.0, |a| a[k]);
                    *v = (1.0 + a * (self.shown(y) - 1.0)).clamp(0.0, 1.0);
                }
            },
        );
        cx.cancel.check(&cx.field)?;
        Ok(Value::Plane(Arc::new(PlaneValue {
            rect,
            data,
            role: PlaneRole::Coverage,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_ramps_up_holds_and_ramps_down() {
        let r = BlendRange {
            space: ColourSpaceRef::Srgb,
            weights: [1.0, 0.0, 0.0],
            range: [0.2, 0.4, 0.6, 1.0],
        };
        let seen = [0.1, 0.3, 0.4, 0.6, 0.8, 1.0].map(|v| r.shown(v));
        for (got, want) in seen.into_iter().zip([0.0, 0.5, 1.0, 1.0, 0.5, 0.0]) {
            assert!((got - want).abs() < 1e-6, "{seen:?}");
        }
        // A step keeps the value itself, and an open range everything.
        let step = BlendRange {
            range: [0.5, 0.5, 1.0, 1.0],
            ..r.clone()
        };
        assert_eq!([0.49, 0.5, 1.0].map(|v| step.shown(v)), [0.0, 1.0, 1.0]);
        let open = BlendRange {
            range: [0.0, 0.0, 1.0, 1.0],
            ..r
        };
        assert_eq!([0.0, 0.5, 1.0].map(|v| open.shown(v)), [1.0; 3]);
        assert!(open.validate().is_ok());
    }
}
