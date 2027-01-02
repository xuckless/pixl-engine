//! `MaskStabilise`: hold roto masks across a window of frames
//! (`keying::stabilise_masks`): the window's first mask is clamped, each
//! later one blends its raw mask with the previous output shifted by the
//! dominant block-flow translation between the frames. The output is the
//! last of the window — so it depends on where the window starts, which
//! `frames` and `step` state. Frames are linear PixlRGB (their luma is
//! matched).
use serde::{Deserialize, Serialize};

use super::{Flows, Luma, check_flow, images, proxy_px, same_size, window_times};
use crate::clipfx::luma_flow;
use crate::error::PixlError;
use crate::graph::nodes::multi::luma_of;
use crate::graph::{
    Arity, EvalCx, Inputs, NodeKind, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach, Rect,
    Value, ValueType,
};
use crate::keying::{StabiliseParams, stabilise_masks_by};
use crate::time::{Rational, Time};
use std::sync::Arc;

/// Masks drawn frame by frame, held steady across a window of frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskStabilise {
    /// Frames in the window, `1..=4096` (the last is `at`).
    pub frames: u32,
    /// Seconds between window frames, above 0.
    pub step: Time,
    /// Block-matching search radius in pixels, `0..=256`.
    pub search: i32,
    /// Block size in pixels, `1..=256`.
    pub flow_block: u32,
    /// 0..=1: weight of the shifted previous output; 0 passes the raw mask.
    pub blend: f32,
}

impl Op for MaskStabilise {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("frames", ValueType::Image, Arity::Variadic),
            PortSpec::new("masks", ValueType::Plane, Arity::Variadic),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::MaskStabilise(MaskStabilise {
            flow_block: proxy_px(self.flow_block, scale).max(1.0) as u32,
            search: proxy_px(self.search, scale) as i32,
            ..self.clone()
        }))
    }
    fn validate(&self) -> Result<(), PixlError> {
        self.step.validate("step")?;
        if self.step.to_rational().num <= 0 {
            return Err(PixlError::invalid("step", "must be above 0"));
        }
        if !(0.0..=1.0).contains(&self.blend) {
            return Err(PixlError::invalid("blend", "must be 0..=1"));
        }
        super::check_window(self.frames)?;
        check_flow("flow_block", self.flow_block, self.search)
    }
    fn times(&self, at: Time, _port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        Some(window_times(at, self.frames, self.step))
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(rect) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle"));
        };
        let frames = images(inputs, 0);
        let first = same_size(&frames, "frames")?;
        let lumas = frames
            .iter()
            .map(|f| luma_of(f, &cx.threads))
            .collect::<Result<Vec<_>, _>>()?;
        let masks: Vec<Vec<f32>> = inputs
            .planes(1)
            .map(|p| PlaneValue::cut(p, first.rect).data.clone())
            .collect();
        let [w, h] = [first.rect.width, first.rect.height];
        let mut flows = Flows::new(Luma::Weighted, 0, [w, h], self.flow_block, self.search);
        let out = stabilise_masks_by(
            &lumas,
            &masks,
            w,
            h,
            &StabiliseParams {
                search: self.search,
                flow_block: self.flow_block,
                blend: self.blend,
            },
            cx.cancel,
            |i, a, b| {
                flows.between(cx.cache, cx.read, [i - 1, i], || {
                    let workers = cx.threads.workers();
                    luma_flow(a, b, w, h, self.flow_block, self.search, workers, cx.cancel)
                })
            },
        )?;
        cx.detail = flows.line();
        let data = out
            .into_iter()
            .last()
            .ok_or_else(|| PixlError::invalid("masks", "no masks"))?;
        let whole = Arc::new(PlaneValue {
            rect: first.rect,
            data,
            role: PlaneRole::Coverage,
        });
        Ok(Value::Plane(PlaneValue::cut(&whole, rect)))
    }
}
