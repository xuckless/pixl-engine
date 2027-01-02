//! `PlaneStrokeBand`: a band against a silhouette's edge.

use serde::{Deserialize, Serialize};

use super::plane_value;
use crate::document::{StrokeAlign, chamfer_distance};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, NodeKind, Op, PlanCx, PlaneValue, PortSpec, Reach, Rect, Value,
    ValueType,
};
use crate::par;
use crate::time::Rational;

/// The layer style Stroke's band: from the plane's `> 0.5` mask, a two-pass
/// chamfer (Manhattan) signed distance to the edge (negative inside);
/// `Centre` is `|d| ≤ width/2`, `Outside` `0 < d ≤ width`, `Inside`
/// `−width ≤ d < 0`, half-pixel coverage at the band's edges. The distance
/// transform runs over the whole plane (sequential), so the whole input is
/// asked and a region is the full render cut. `Outside`/`Centre` bands
/// reach past the silhouette: give the plane an extent grown by `width`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneStrokeBand {
    /// Canvas pixels, finite and above 0.
    pub width: f32,
    /// Which side of the edge the band takes.
    pub align: StrokeAlign,
}

impl PlaneStrokeBand {
    /// How far outside the silhouette the band can mark, pixels; held to more
    /// than any picture is wide, so that growing a rectangle stays sound.
    fn past(&self) -> usize {
        (f64::from(self.width).ceil() as usize).min(1 << 24)
    }
}

impl Op for PlaneStrokeBand {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("plane", ValueType::Plane, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::PlaneStrokeBand(PlaneStrokeBand {
            width: (f64::from(self.width) * scale.to_f64()) as f32,
            align: self.align,
        }))
    }
    fn validate(&self) -> Result<(), PixlError> {
        if !self.width.is_finite() || self.width <= 0.0 {
            return Err(PixlError::invalid("width", "must be finite and above 0"));
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Moved(0))
    }
    fn moved(&self, from: Rect, _cx: &PlanCx) -> Option<Rect> {
        Some(from.grow(self.past()))
    }
    // It draws over the rectangle it is given: that holds the whole band.
    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(self.past())
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(p), Some(out)) = (inputs.plane(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no plane for a band"));
        };
        let (w, h) = (p.rect.width as usize, p.rect.height as usize);
        let fg: Vec<bool> = p.data.iter().map(|&a| a > 0.5).collect();
        let bg: Vec<bool> = fg.iter().map(|&f| !f).collect();
        // The two transforms share nothing: side by side on the caller's
        // threads, in this order on one.
        let sides = [(&bg, true), (&fg, false)];
        let distances: Vec<Vec<f32>> =
            par::map_ranges_min(sides.len(), 1, &cx.threads, |first, count| {
                sides[first..first + count]
                    .iter()
                    .map(|&(seed, outside)| chamfer_distance(seed, w, h, outside))
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect();
        let (d_in, d_out) = (&distances[0], &distances[1]);
        let wd = f64::from(self.width);
        let (lo, hi) = match self.align {
            StrokeAlign::Inside => (-wd, 0.0),
            StrokeAlign::Centre => (-wd / 2.0, wd / 2.0),
            StrokeAlign::Outside => (0.0, wd),
        };
        let data: Vec<f32> = (0..w * h)
            .map(|i| {
                let d = if fg[i] {
                    -(d_in[i] - 0.5)
                } else if d_out[i] >= 1.0e8 {
                    return 0.0;
                } else {
                    d_out[i] - 0.5
                };
                let d = f64::from(d);
                let dout = if d < lo {
                    lo - d
                } else if d > hi {
                    d - hi
                } else {
                    -(d - lo).min(hi - d)
                };
                (0.5 - dout).clamp(0.0, 1.0) as f32
            })
            .collect();
        let band = std::sync::Arc::new(PlaneValue {
            rect: p.rect,
            data,
            role: p.role,
        });
        let _ = plane_value;
        Ok(Value::Plane(PlaneValue::cut(&band, out)))
    }
}
