//! `PlanarTrack`: a quad's four corners followed across a window of frames
//! by fixed-template matching (`tracking::track_corners`); the first
//! window frame holds `initial` exactly. The Measurement is a
//! `Vec<[[f32; 2]; 4]>`, one quad per window frame, oldest first; frames are
//! linear PixlRGB (their luma is matched).
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{images, proxy_px, proxy_quad, same_size, window_times};
use crate::error::PixlError;
use crate::graph::nodes::multi::luma_of;
use crate::graph::{
    Arity, EvalCx, Inputs, NodeKind, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::time::{Rational, Time};
use crate::tracking::{PlanarTrackParams, track_corners};

/// Four corners followed across a window of frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlanarTrack {
    /// Frames in the window, `1..=4096`.
    pub frames: u32,
    /// Seconds between window frames, above 0.
    pub step: Time,
    /// The quad's corners in the first window frame, pixels.
    pub initial: [[f32; 2]; 4],
    /// Search radius around each corner's previous place, `0..=256`.
    pub search_radius: i32,
    /// 0..=1: how far the template shrinks toward the interior.
    pub template_inset: f32,
}

impl Op for PlanarTrack {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("frames", ValueType::Image, Arity::Variadic)]
    }
    fn output(&self) -> ValueType {
        ValueType::Measurement
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::PlanarTrack(PlanarTrack {
            initial: proxy_quad(self.initial, scale),
            search_radius: proxy_px(self.search_radius, scale) as i32,
            ..self.clone()
        }))
    }
    fn validate(&self) -> Result<(), PixlError> {
        self.step.validate("step")?;
        if self.step.to_rational().num <= 0 {
            return Err(PixlError::invalid("step", "must be above 0"));
        }
        super::check_window(self.frames)?;
        super::check_search("search_radius", self.search_radius)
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
        let frames = images(inputs, 0);
        let first = same_size(&frames, "frames")?;
        let lumas = frames
            .iter()
            .map(|f| luma_of(f, &cx.threads))
            .collect::<Result<Vec<_>, _>>()?;
        let quads = track_corners(
            &lumas,
            first.rect.width,
            first.rect.height,
            self.initial,
            &PlanarTrackParams {
                search_radius: self.search_radius,
                template_inset: self.template_inset,
            },
            cx.threads.workers(),
            cx.cancel,
        )?;
        Ok(Value::Measurement(Arc::new(quads)))
    }
}
