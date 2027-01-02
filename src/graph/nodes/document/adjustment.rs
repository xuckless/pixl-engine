//! `Adjustment`: a grade applied to the backdrop (an adjustment layer).

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::color::grade::{Blend, Grade, GradeLayer};
use crate::color::grade_run::{self, HeldRun};
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::nodes::grade_ops::hdr_scale;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PlaneValue, PortSpec, Reach, Rect,
    Value, ValueType,
};
use crate::limits::Cap;

/// The backdrop's colour run through `layer` (its own opacity, blend, mask
/// and stages, by the grade executor), then composited colour-only under this
/// node's `opacity`, `blend` and the optional `mask` plane: `c = b + w ·
/// (blend(b, graded) − b)`, `w = opacity × mask`. The backdrop's alpha is
/// untouched. Under `Dissolve` `w` is each pixel's own choice, 0 or 1, by its
/// place in the frame. One plan per evaluation, from the layer as stated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Adjustment {
    /// The grade run on the backdrop's colour.
    pub layer: GradeLayer,
    /// `0.0..=1.0`, the document layer's.
    pub opacity: f32,
    /// How the graded colour mixes with the backdrop.
    pub blend: Blend,
}

impl Adjustment {
    fn grade(&self) -> Grade {
        Grade {
            layers: vec![self.layer.clone()],
        }
    }
}

impl Op for Adjustment {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("backdrop", ValueType::Image, Arity::Required),
            PortSpec::new("mask", ValueType::Plane, Arity::Optional),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(PixlError::invalid("opacity", "must be in 0..=1"));
        }
        self.grade().validate(None)
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }
    fn reach(&self, out: Rect, port: usize, cx: &PlanCx) -> Reach {
        if port == 1 {
            return Reach::Rect(out);
        }
        let e = cx.extent.unwrap_or(out);
        super::super::planes::ReadReach::of_px(
            grade_run::grade_reach_held(&self.grade(), "layer", e.width, e.height, None).pixels,
        )
        .rect(out)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(out), Some(frame)) = (inputs.image(0), cx.rect, cx.plan.extent) else {
            return Err(PixlError::invariant(&cx.field, "no backdrop to adjust"));
        };
        let grade = self.grade();
        grade.validate(Some(img.channels))?;
        let plan = grade_run::plan_at(
            &grade,
            "layer",
            img.channels == 1,
            hdr_scale(&img.colour),
            frame.width,
            frame.height,
            Cap::new(cx.limits, &cx.field),
            cx.cache.map(|c| (c, cx.plan.resources)),
        )?;
        let r = img.rect;
        let window = Window {
            frame_width: frame.width,
            frame_height: frame.height,
            x: (r.x - frame.x) as u32,
            y: (r.y - frame.y) as u32,
            width: r.width,
            height: r.height,
        };
        let back = img.rgb.cpu()?;
        let mut graded = back.to_vec();
        grade_run::run_checked(
            &mut graded,
            img.channels,
            &window,
            &plan,
            cx.threads.workers(),
            None,
            cx.cancel,
            cx.checks,
            &mut HeldRun::off(),
            &cx.field,
        )?;
        let bplan = grade_run::plan_blend(
            &self.blend,
            "blend",
            img.channels == 1,
            hdr_scale(&img.colour),
        )?;
        // The layer's own mix is `grade_run`'s, `Dissolve`'s choice with it.
        let mask = inputs.plane(1).map(|m| PlaneValue::cut(m, r));
        grade_run::composite(
            &mut graded,
            back,
            img.channels,
            &bplan,
            self.opacity,
            mask.as_ref().map(|m| m.data.as_slice()),
            cx.threads.workers(),
            (frame.width, r.width, window.x, window.y),
        )?;
        let result = Arc::new(ImageValue::new(
            r,
            img.channels,
            Pixels::Cpu(graded),
            img.alpha.clone(),
            img.colour,
        ));
        Ok(Value::Image(ImageValue::cut(&result, out)?))
    }
}
