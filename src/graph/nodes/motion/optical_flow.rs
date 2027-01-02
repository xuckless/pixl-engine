//! `OpticalFlow`: coarse block-matching motion from the input at `at −
//! step` to the input at `at` (`clipfx::block_flow`, matching by mean
//! absolute difference of the channel mean), one component as a Flow plane
//! in pixels, each block's shift spread over its pixels. Two nodes (one per
//! component) make the field.
use serde::{Deserialize, Serialize};

use super::{Flows, Luma, proxy_px, rgb3_of, same_size};
use crate::clipfx::block_flow;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Inputs, NodeKind, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach, Rect,
    Value, ValueType,
};
use crate::time::{Rational, Time};
use std::sync::Arc;

/// Which direction of the movement a flow plane holds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FlowComponent {
    /// Movement across, in pixels.
    X,
    /// Movement down, in pixels.
    Y,
}

/// How far each block of a picture moved since `step` ago, one direction as a plane of pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OpticalFlow {
    /// Which direction the plane holds.
    pub component: FlowComponent,
    /// Block size in pixels, `1..=256`.
    pub block: u32,
    /// Search radius in pixels, `0..=256`.
    pub search: i32,
    /// The time to the earlier frame in seconds, above 0.
    pub step: Time,
}

impl Op for OpticalFlow {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("frames", ValueType::Image, Arity::Variadic)]
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::OpticalFlow(OpticalFlow {
            block: proxy_px(self.block, scale).max(1.0) as u32,
            search: proxy_px(self.search, scale) as i32,
            ..self.clone()
        }))
    }
    fn validate(&self) -> Result<(), PixlError> {
        self.step.validate("step")?;
        if self.step.to_rational().num <= 0 {
            return Err(PixlError::invalid("step", "must be above 0"));
        }
        super::check_flow("block", self.block, self.search)
    }
    fn times(&self, at: Time, _port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        Some(super::window_times(at, 2, self.step))
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), frames) = (cx.rect, super::images(inputs, 0)) else {
            return Err(PixlError::invariant(&cx.field, "no rectangle"));
        };
        let first = same_size(&frames, "frames")?;
        let (a, b) = (rgb3_of(frames[0])?, rgb3_of(frames[frames.len() - 1])?);
        let (w, h) = (first.rect.width, first.rect.height);
        let mut flows = Flows::new(Luma::Mean, 0, [w, h], self.block, self.search);
        let flow = flows.between(cx.cache, cx.read, [0, frames.len() - 1], || {
            block_flow(
                &a,
                &b,
                w,
                h,
                self.block,
                self.search,
                cx.threads.workers(),
                cx.cancel,
            )
        })?;
        cx.detail = flows.line();
        let cols = (w as usize)
            .saturating_sub((self.block / 2) as usize)
            .div_ceil(self.block as usize)
            .max(1);
        let rows = (h as usize)
            .saturating_sub((self.block / 2) as usize)
            .div_ceil(self.block as usize)
            .max(1);
        let c = usize::from(self.component == FlowComponent::Y);
        let mut data = vec![0f32; first.rect.pixels()];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let bx = (x / self.block as usize).min(cols - 1);
                let by = (y / self.block as usize).min(rows - 1);
                let bi = by * cols + bx;
                data[y * w as usize + x] = flow.get(bi).map_or(0.0, |f| f[c] as f32);
            }
        }
        let whole = Arc::new(PlaneValue {
            rect: first.rect,
            data,
            role: PlaneRole::Flow,
        });
        Ok(Value::Plane(PlaneValue::cut(&whole, rect)))
    }
}
