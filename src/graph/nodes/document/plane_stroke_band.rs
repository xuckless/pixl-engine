//! `PlaneStrokeBand`: a band against a silhouette's edge.

use serde::{Deserialize, Serialize};

use super::plane_value;
use crate::document::{StrokeAlign, chamfer_distance};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PlaneValue, PortSpec, Reach, Rect, Value, ValueType,
};

/// The layer style Stroke's band: from the plane's `> 0.5` mask, a two-pass
/// chamfer (Manhattan) signed distance to the edge (negative inside);
/// `Center` is `|d| ≤ width/2`, `Outside` `0 < d ≤ width`, `Inside`
/// `−width ≤ d < 0`, half-pixel coverage at the band's edges. The distance
/// transform runs over the whole plane (sequential), so the whole input is
/// asked and a region is the full render cut. `Outside`/`Center` bands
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

impl Op for PlaneStrokeBand {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("plane", ValueType::Plane, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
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
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(p), Some(out)) = (inputs.plane(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no plane for a band"));
        };
        let (w, h) = (p.rect.width as usize, p.rect.height as usize);
        let fg: Vec<bool> = p.data.iter().map(|&a| a > 0.5).collect();
        let bg: Vec<bool> = fg.iter().map(|&f| !f).collect();
        let d_in = chamfer_distance(&bg, w, h, true);
        let d_out = chamfer_distance(&fg, w, h, false);
        let wd = f64::from(self.width) * cx.plan.scale.to_f64();
        let (lo, hi) = match self.align {
            StrokeAlign::Inside => (-wd, 0.0),
            StrokeAlign::Center => (-wd / 2.0, wd / 2.0),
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
