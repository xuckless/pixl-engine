//! `WarpGrid`: a displacement grid over the content's box.

use serde::{Deserialize, Serialize};

use super::liquify::{kernel_reach, warp_box, warp_ports};
use crate::document::WarpGrid as Grid;
use crate::document::{validate_warp, warp_displacement};
use crate::error::PixlError;
use crate::graph::nodes::place::warp_image;
use crate::graph::{EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::request::Resampler;
use crate::warp;

/// Each output pixel reads the input at `p − d(p)`, `d` the bilinear
/// interpolation of `grid.offsets` (canvas pixels; `cols × rows` nodes
/// spanning the input's extent, or within it the geometry's box on `box`,
/// clamped at the edges), through `crate::warp`. Refused by `grid` as the
/// document model refuses a layer's warp (at least 2 × 2, exactly `cols × rows` finite offsets).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WarpGrid {
    /// The node counts and displacements.
    pub grid: Grid,
    /// Nearest, Bilinear, CatmullRom or Lanczos3.
    pub resampler: Resampler,
}

impl WarpGrid {
    fn bound(&self) -> usize {
        self.grid
            .offsets
            .iter()
            .map(|o| f64::from(o[0]).hypot(f64::from(o[1])))
            .fold(0.0, f64::max)
            .ceil() as usize
    }
}

impl Op for WarpGrid {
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
        validate_warp(&self.grid, "grid")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        super::unit_scale(cx.scale, "WarpGrid")?;
        Ok(cx.input_extent(0).map(|e| e.grow(self.bound())))
    }
    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out.grow(self.bound() + kernel_reach(self.resampler)))
    }
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Moved(0))
    }
    // No mark moves farther than the largest offset, and no tap reads past the
    // kernel.
    fn moved(&self, from: Rect, _cx: &PlanCx) -> Option<Rect> {
        Some(from.grow(self.bound() + kernel_reach(self.resampler)))
    }
    fn takes_short(&self, port: usize) -> Option<usize> {
        (port == 0).then_some(0)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(out), Some(content)) = (inputs.image(0), cx.rect, warp_box(&cx.plan))
        else {
            return Err(PixlError::invariant(&cx.field, "no image to warp"));
        };
        let rect = content.rect();
        let grid = &self.grid;
        Ok(Value::Image(warp_image(
            img,
            out,
            self.resampler,
            &cx.threads,
            |x, y| {
                let d = warp_displacement(grid, rect, [x, y]);
                ((x - d[0], y - d[1]), (1.0, 1.0))
            },
        )?))
    }
}
