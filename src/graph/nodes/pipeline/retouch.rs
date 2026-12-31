//! `Retouch`: clone, heal, patch, move, content-aware fill, a model's
//! remove, red eye, pet eye and catchlights — `crate::retouch`'s steps, in
//! order, in a stated grade space, on the frame as the lens left it. Its
//! reach is exact: working back from the last step, every step whose
//! support touches what is wanted runs and adds what it reads, so a
//! region decodes only its context. A `Remove` step's model comes from
//! `Resources::model_sessions`, and its `ModelSpace` is `Srgb` (the graph
//! has no source encoding). The convert lowering builds this node from
//! `ConvertRequest::retouch`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::image_in;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::nodes::grade_ops::hdr_scale;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::limits::Cap;
use crate::retouch::{RetouchGeometry, RetouchStage, plan_geometry};

/// Clone, heal, patch, fill, remove and red-eye steps, in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Retouch {
    /// The space and the steps, as `ConvertRequest::retouch` states them.
    pub retouch: crate::retouch::Retouch,
    /// The image's colour channels: 1 or 3.
    pub channels: u8,
}

pub(crate) fn bounds(r: Rect) -> MaskBounds {
    MaskBounds {
        x: r.x.max(0) as u32,
        y: r.y.max(0) as u32,
        width: r.width,
        height: r.height,
    }
}

impl Retouch {
    pub(crate) fn geometry(
        &self,
        frame: Rect,
        limits: Option<&crate::limits::Limits>,
    ) -> Result<RetouchGeometry, PixlError> {
        if (frame.x, frame.y) != (0, 0) {
            return Err(PixlError::invalid(
                "inputs",
                "a retouch works on a frame at the canvas origin — Place it after",
            ));
        }
        plan_geometry(
            &self.retouch,
            "retouch",
            (frame.width, frame.height),
            self.channels,
            Cap::new(limits, "retouch"),
        )
    }
}

impl Op for Retouch {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !matches!(self.channels, 1 | 3) {
            return Err(PixlError::invalid("channels", "1 or 3"));
        }
        self.retouch.validate("retouch")
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        let Some(frame) = cx.input_extent(0) else {
            return Reach::Whole;
        };
        match self.geometry(frame, cx.limits) {
            Ok(g) if out.x >= 0 && out.y >= 0 => {
                let (need, _) = g.needs(bounds(out));
                Reach::Rect(Rect::new(
                    need.x as i64,
                    need.y as i64,
                    need.width,
                    need.height,
                ))
            }
            Ok(_) | Err(_) => Reach::Whole,
        }
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        self.retouch.steps.is_empty().then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        if img.channels != self.channels {
            return Err(PixlError::invalid(
                "channels",
                format!("the image has {} colour channel(s)", img.channels),
            ));
        }
        let frame = cx
            .plan
            .input_extent(0)
            .ok_or_else(|| PixlError::invariant(&cx.field, "the input has no extent"))?;
        let out = cx.rect.unwrap_or(frame);
        let geometry = self.geometry(frame, cx.plan.limits)?;
        let (need, live) = geometry.needs(bounds(out));
        // The input may cover more: another reader of the same source
        // widens it. The steps run on exactly their own rectangle.
        let needed = Rect::new(need.x as i64, need.y as i64, need.width, need.height);
        if needed.intersect(img.rect) != needed {
            return Err(PixlError::invariant(
                &cx.field,
                format!("the steps need {need:?}, the input covers {:?}", img.rect),
            ));
        }
        let img = ImageValue::cut(img, needed)?;
        let plan = geometry.with_space(
            &self.retouch.space,
            "retouch",
            self.channels == 1,
            hdr_scale(&img.colour),
        )?;
        let stage = RetouchStage {
            plan: &plan,
            window: Window {
                frame_width: frame.width,
                frame_height: frame.height,
                x: need.x,
                y: need.y,
                width: need.width,
                height: need.height,
            },
            live,
        };
        let mut rgb = img.rgb.cpu()?.to_vec();
        let report = crate::retouch::run(
            &mut rgb,
            self.channels as usize,
            &stage,
            cx.threads.workers(),
            cx.cancel,
            crate::ai::session::Sessions::of(&cx.plan.resources.model_sessions),
        )?;
        cx.detail = Some(
            report
                .steps
                .iter()
                .map(|s| s.line.as_str())
                .collect::<Vec<_>>()
                .join("; "),
        );
        let whole = Arc::new(ImageValue::new(
            img.rect,
            img.channels,
            Pixels::Cpu(rgb),
            img.alpha.clone(),
            img.colour,
        ));
        Ok(Value::Image(ImageValue::cut(&whole, out)?))
    }
}
