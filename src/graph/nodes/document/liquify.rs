//! `Liquify`: the layer's liquify dabs as a warp.

use serde::{Deserialize, Serialize};

use crate::document::{Content, LiquifyStroke, liquify_displacement, validate_liquify};
use crate::error::PixlError;
use crate::graph::nodes::place::warp_image;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::request::Resampler;
use crate::warp;

/// Each output pixel reads the input at `p − field(p)`, the dabs' summed
/// displacement field (smoothstep falloff, `push` in canvas pixels, dab
/// positions and radii as fractions of the input's extent, total clamped to
/// its diagonal), through `crate::warp` — the sampler `Place` uses. Output
/// extent is the input's grown by the largest possible push. Apply it after
/// `WarpGrid` and before the layer's `Place`, as the document samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Liquify {
    pub strokes: Vec<LiquifyStroke>,
    /// Nearest, Bilinear, CatmullRom or Lanczos3.
    pub resampler: Resampler,
}

impl Liquify {
    fn bound(&self) -> usize {
        self.strokes
            .iter()
            .flat_map(|s| &s.dabs)
            .map(|d| f64::from(d.push[0]).hypot(f64::from(d.push[1])))
            .sum::<f64>()
            .ceil() as usize
    }
}

/// The input's box as the old `Content` the displacement functions read.
pub(crate) fn box_of(e: Rect) -> Content {
    Content {
        width: e.width,
        height: e.height,
        origin: [e.x as f64, e.y as f64],
        data: Vec::new(),
    }
}

pub(crate) fn kernel_reach(r: Resampler) -> usize {
    warp::support_of(r).unwrap_or(1) + 2
}

impl Op for Liquify {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        if warp::support_of(self.resampler).is_none() && self.resampler != Resampler::Nearest {
            return Err(PixlError::invalid(
                "resampler",
                "state Nearest, Bilinear, CatmullRom or Lanczos3",
            ));
        }
        validate_liquify(&self.strokes, "strokes")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        super::unit_scale(cx.scale, "Liquify")?;
        Ok(cx.input_extent(0).map(|e| e.grow(self.bound())))
    }
    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out.grow(self.bound() + kernel_reach(self.resampler)))
    }
    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        self.strokes.iter().all(|s| s.dabs.is_empty()).then_some(0)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(out), Some(e)) = (inputs.image(0), cx.rect, cx.plan.input_extent(0))
        else {
            return Err(PixlError::invariant(&cx.field, "no image to liquify"));
        };
        let content = box_of(e);
        let strokes = &self.strokes;
        Ok(Value::Image(warp_image(
            img,
            out,
            self.resampler,
            &cx.threads,
            |x, y| {
                let d = liquify_displacement([x, y], &content, strokes);
                ((x - d[0], y - d[1]), (1.0, 1.0))
            },
        )?))
    }
}
