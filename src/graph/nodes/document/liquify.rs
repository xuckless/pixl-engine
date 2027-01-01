//! `Liquify`: the layer's liquify dabs as a warp.

use serde::{Deserialize, Serialize};

use crate::document::{Content, LiquifyStroke, VectorPath, liquify_displacement, validate_liquify};
use crate::error::PixlError;
use crate::graph::nodes::place::warp_image;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::request::Resampler;
use crate::warp;

/// Each output pixel reads the input at `p − field(p)`, the dabs' summed
/// displacement field (smoothstep falloff, `push` in canvas pixels, dab
/// positions and radii as fractions of the box, total clamped to its
/// diagonal), through `crate::warp` — the sampler `Place` uses. The box is
/// the input's extent, or within it the geometry's on `box`. Output
/// extent is the input's grown by the largest possible push. Apply it after
/// `WarpGrid` and before the layer's `Place`, as the document samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Liquify {
    /// The dabs, whose displacements sum.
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

/// The pixels a path's knots and handles lie in, `grow` out on every side.
pub(crate) fn path_box(path: &VectorPath, grow: f64) -> Rect {
    let points = || {
        let knots = path.subpaths.iter().flat_map(|sp| &sp.knots);
        knots.flat_map(|k| [k.anchor, k.in_ctrl, k.out_ctrl])
    };
    let side = |axis: usize| {
        let at = || points().map(|p| f64::from(p[axis]));
        let low = (at().fold(f64::INFINITY, f64::min) - grow).floor();
        let high = (at().fold(f64::NEG_INFINITY, f64::max) + grow).ceil();
        (low as i64, (high - low).max(0.0) as u32)
    };
    let ((x, w), (y, h)) = (side(0), side(1));
    Rect::new(x, y, w, h)
}

/// The box a warp or a push is stated over, as the old `Content` the
/// displacement functions read: the input's extent, or within it the
/// [`path_box`] (a pixel out) of the geometry on the `box` port.
pub(crate) fn warp_box(cx: &PlanCx) -> Option<Content> {
    let mut e = cx.input_extent(0)?;
    if let Some(Value::Geometry(path)) = cx.value(BOX) {
        e = e.intersect(path_box(path, 1.0));
    }
    Some(Content {
        width: e.width,
        height: e.height,
        origin: [e.x as f64, e.y as f64],
        data: Vec::new(),
    })
}

const BOX: usize = 1;

/// The ports `Liquify` and `WarpGrid` share: the picture, and a path whose
/// box the displacement is stated over.
pub(crate) fn warp_ports() -> Vec<PortSpec> {
    vec![
        PortSpec::new("image", ValueType::Image, Arity::Required),
        PortSpec::new("box", ValueType::Geometry, Arity::Optional),
    ]
}

pub(crate) fn kernel_reach(r: Resampler) -> usize {
    warp::support_of(r).unwrap_or(1) + 2
}

impl Op for Liquify {
    fn ports(&self) -> Vec<PortSpec> {
        warp_ports()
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
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Moved(0))
    }
    // No mark moves farther than the push, and no tap reads past the kernel.
    fn moved(&self, from: Rect, _cx: &PlanCx) -> Option<Rect> {
        Some(from.grow(self.bound() + kernel_reach(self.resampler)))
    }
    fn takes_short(&self, port: usize) -> Option<usize> {
        (port == 0).then_some(0)
    }
    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        self.strokes.iter().all(|s| s.dabs.is_empty()).then_some(0)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(out), Some(content)) = (inputs.image(0), cx.rect, warp_box(&cx.plan))
        else {
            return Err(PixlError::invariant(&cx.field, "no image to liquify"));
        };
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
