//! `Stabilise`: the translation that steadies the frame at `at`. Over a
//! window of frames the dominant block-flow shift between neighbours is
//! accumulated into a path, smoothed by a moving average of `smoothing`
//! frames (`clipfx::correction_path`), and the correction at the last frame
//! is a Transform (a translation in pixels) for a `Place`. Frames are linear
//! PixlRGB; the path starts at the window's first frame.
use serde::{Deserialize, Serialize};

use super::{Flows, Luma, images, proxy_px, rgb3_of, same_size, window_times};
use crate::clipfx::{block_flow, correction_path};
use crate::error::PixlError;
use crate::graph::nodes::transform3::IDENTITY;
use crate::graph::{
    Arity, EvalCx, Inputs, NodeKind, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::keying::dominant_shift;
use crate::time::{Rational, Time};

/// The translation that steadies a shaky shot at the render's time, for a `Place`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Stabilise {
    /// Frames in the window, `1..=4096`.
    pub frames: u32,
    /// Seconds between window frames, above 0.
    pub step: Time,
    /// Block size of the flow, `1..=256`.
    pub block: u32,
    /// Search radius of the flow in pixels, `0..=256`.
    pub search: i32,
    /// Moving-average length in frames (1 or 0 corrects nothing).
    pub smoothing: usize,
}

impl Op for Stabilise {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("frames", ValueType::Image, Arity::Variadic)]
    }
    fn output(&self) -> ValueType {
        ValueType::Transform
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::Stabilise(Stabilise {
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
        super::check_window(self.frames)?;
        super::check_flow("block", self.block, self.search)
    }
    fn times(&self, at: Time, _port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        Some(window_times(at, self.frames, self.step))
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let _ = cx;
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let frames = images(inputs, 0);
        let first = same_size(&frames, "frames")?;
        let rgbs = frames
            .iter()
            .map(|f| rgb3_of(f))
            .collect::<Result<Vec<_>, _>>()?;
        let mut path = vec![[0f32; 2]];
        let size = [first.rect.width, first.rect.height];
        let mut flows = Flows::new(Luma::Mean, 0, size, self.block, self.search);
        for (k, [a, b]) in rgbs.array_windows().enumerate() {
            cx.cancel.check(&cx.field)?;
            let flow = flows.between(cx.cache, cx.read, [k, k + 1], || {
                block_flow(
                    a,
                    b,
                    size[0],
                    size[1],
                    self.block,
                    self.search,
                    cx.threads.workers(),
                    cx.cancel,
                )
            })?;
            let s = dominant_shift(&flow);
            let last = path[path.len() - 1];
            path.push([last[0] + s[0] as f32, last[1] + s[1] as f32]);
        }
        cx.detail = flows.line();
        let c = correction_path(&path, self.smoothing)[path.len() - 1];
        let mut m = IDENTITY;
        // A Transform is in canvas pixels; the frames are the render's.
        let scale = cx.plan.scale.to_f64();
        m[12] = f64::from(c[0]) / scale;
        m[13] = f64::from(c[1]) / scale;
        Ok(Value::Transform(m))
    }
}
