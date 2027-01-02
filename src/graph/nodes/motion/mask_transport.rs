//! `MaskTransport`: carry the `mask` drawn at the window's first frame to
//! `at` along the frames' block flow (`keying::track_mask`: backward-warped
//! per block, tempered by `smooth_mask`). The output is the last of the
//! window; frames are linear PixlRGB.
use serde::{Deserialize, Serialize};

use super::{Flows, Luma, check_flow, images, proxy_px, same_size, window_times};
use crate::clipfx::luma_flow;
use crate::error::PixlError;
use crate::graph::nodes::multi::luma_of;
use crate::graph::{
    Arity, EvalCx, Inputs, NodeKind, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach, Rect,
    Value, ValueType,
};
use crate::keying::{TrackMaskParams, track_mask_by};
use crate::time::{Rational, Time};
use std::sync::Arc;

/// A mask drawn on one frame, carried along the picture's motion to the render's time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskTransport {
    /// Frames in the window, `1..=4096`; the mask is the first one's.
    pub frames: u32,
    /// Seconds between window frames, above 0.
    pub step: Time,
    /// Block size in pixels, `1..=256`.
    pub flow_block: u32,
    /// Search radius in pixels, `0..=256`.
    pub search: i32,
    /// `smooth_mask`'s `alpha_pass`, 0..=1.
    pub alpha_pass: f32,
    /// `smooth_mask`'s `alpha_cut`, 0..=1.
    pub alpha_cut: f32,
}

impl Op for MaskTransport {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("frames", ValueType::Image, Arity::Variadic),
            PortSpec::new("mask", ValueType::Plane, Arity::Required),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::MaskTransport(MaskTransport {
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
        super::check_window(self.frames)?;
        for (field, v) in [
            ("alpha_pass", self.alpha_pass),
            ("alpha_cut", self.alpha_cut),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(PixlError::invalid(field, format!("must be 0..=1, got {v}")));
            }
        }
        check_flow("flow_block", self.flow_block, self.search)
    }
    fn times(&self, at: Time, port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        let mut times = window_times(at, self.frames, self.step);
        if port == 1 {
            times.truncate(1);
        }
        Some(times)
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), Some(mask)) = (cx.rect, inputs.plane(1)) else {
            return Err(PixlError::invariant(&cx.field, "no mask"));
        };
        let frames = images(inputs, 0);
        let first = same_size(&frames, "frames")?;
        let lumas = frames
            .iter()
            .map(|f| luma_of(f, &cx.threads))
            .collect::<Result<Vec<_>, _>>()?;
        let mask0 = PlaneValue::cut(mask, first.rect);
        let [w, h] = [first.rect.width, first.rect.height];
        let mut flows = Flows::new(Luma::Weighted, 0, [w, h], self.flow_block, self.search);
        let out = track_mask_by(
            &mask0.data,
            &lumas,
            w,
            h,
            &TrackMaskParams {
                flow_block: self.flow_block,
                search: self.search,
                alpha_pass: self.alpha_pass,
                alpha_cut: self.alpha_cut,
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
            .ok_or_else(|| PixlError::invalid("frames", "no frames"))?;
        let whole = Arc::new(PlaneValue {
            rect: first.rect,
            data,
            role: PlaneRole::Coverage,
        });
        Ok(Value::Plane(PlaneValue::cut(&whole, rect)))
    }
}
