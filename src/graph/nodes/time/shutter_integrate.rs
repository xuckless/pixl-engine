//! `ShutterIntegrate`: motion blur by integrating the input across the
//! shutter — the mean of its picture at `samples` times spread over `span`
//! seconds centred on the render's time (the premultiplied mean of
//! `frame_blend::blend_images`). Replaces the comp's shutter averaging,
//! per layer instead of comp-wide.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::frame_blend::blend_images;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::time::Time;

/// Motion blur: the input averaged over a shutter interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ShutterIntegrate {
    /// The shutter's length in seconds (at least 0); the samples run from
    /// `at − span/2` to `at + span/2` inclusive.
    pub span: f64,
    /// How many times the input is sampled (1..=256). 1 is a wire.
    pub samples: u32,
}

impl Op for ShutterIntegrate {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("source", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(self.span.is_finite() && self.span >= 0.0) {
            return Err(PixlError::invalid("span", "must be finite and at least 0"));
        }
        if !(1..=256).contains(&self.samples) {
            return Err(PixlError::invalid("samples", "must be 1..=256"));
        }
        Ok(())
    }

    fn times(&self, at: Time, _port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        let n = self.samples as usize;
        if n == 1 || self.span == 0.0 {
            return None;
        }
        let times = (0..n)
            .map(|i| {
                let off = (i as f64 / (n - 1) as f64 - 0.5) * self.span;
                at + Time::from_seconds_f64(off)
            })
            .collect();
        Some(times)
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // Marked wherever any sample is; a clear one adds nothing to either sum.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Any(&[0]))
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.samples == 1 || self.span == 0.0).then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(rect) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle to make"));
        };
        let images: Vec<&Arc<ImageValue>> = inputs.images(0).collect();
        let weights = vec![1.0; images.len()];
        Ok(Value::Image(Arc::new(blend_images(
            &images,
            &weights,
            rect,
            &cx.threads,
            "source",
        )?)))
    }
}
