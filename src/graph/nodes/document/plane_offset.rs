//! `PlaneOffset`: a plane shifted by a (fractional) offset.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, Op, PlanCx, PlaneValue, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::par;

/// `out(x, y) = plane(x − dx, y − dy)`, bilinear between pixel centres, 0
/// outside the plane (a drop shadow's offset). Extent is the input's moved
/// by the offset, rounded outward. Offset 0 is a wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneOffset {
    /// `[dx, dy]` canvas pixels, finite.
    pub offset: [f32; 2],
}

/// The offset in a proxy render's device pixels.
fn device_offset(offset: [f32; 2], scale: crate::time::Rational) -> [f64; 2] {
    offset.map(|v| f64::from(v) * scale.to_f64())
}

impl Op for PlaneOffset {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("plane", ValueType::Plane, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
    }
    fn validate(&self) -> Result<(), PixlError> {
        if !self.offset.iter().all(|v| v.is_finite()) {
            return Err(PixlError::invalid("offset", "must be finite"));
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let [dx, dy] = device_offset(self.offset, cx.scale);
        Ok(cx.input_extent(0).map(|e| {
            Rect::around(
                e.x as f64 + dx,
                e.y as f64 + dy,
                e.right() as f64 + dx,
                e.bottom() as f64 + dy,
            )
        }))
    }
    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        let [dx, dy] = device_offset(self.offset, cx.scale);
        Reach::Rect(Rect::around(
            out.x as f64 - dx - 1.0,
            out.y as f64 - dy - 1.0,
            out.right() as f64 - dx + 1.0,
            out.bottom() as f64 - dy + 1.0,
        ))
    }
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Moved(0))
    }
    // A bilinear tap marks up to a pixel either side.
    fn moved(&self, from: Rect, cx: &PlanCx) -> Option<Rect> {
        let [dx, dy] = device_offset(self.offset, cx.scale);
        Some(Rect::around(
            from.x as f64 + dx - 1.0,
            from.y as f64 + dy - 1.0,
            from.right() as f64 + dx + 1.0,
            from.bottom() as f64 + dy + 1.0,
        ))
    }
    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }
    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.offset == [0.0, 0.0]).then_some(0)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(p), Some(out)) = (inputs.plane(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no plane to offset"));
        };
        let [dx, dy] = device_offset(self.offset, cx.plan.scale);
        let (w, h, r) = (p.rect.width as i64, p.rect.height as i64, p.rect);
        let at = |x: i64, y: i64| -> f64 {
            if x < 0 || y < 0 || x >= w || y >= h {
                0.0
            } else {
                f64::from(p.data[(y * w + x) as usize])
            }
        };
        let ow = out.width as usize;
        let mut data = vec![0.0f32; out.pixels()];
        if ow > 0 {
            par::for_each_run_min(&mut data, ow, par::min_rows(ow), &cx.threads, |y0, rows| {
                for (ry, row) in rows.chunks_exact_mut(ow).enumerate() {
                    for (i, v) in row.iter_mut().enumerate() {
                        let fx = (out.x + i as i64 - r.x) as f64 - dx;
                        let fy = (out.y + (y0 + ry) as i64 - r.y) as f64 - dy;
                        let (x0, y0f) = (fx.floor() as i64, fy.floor() as i64);
                        let (tx, ty) = (fx - x0 as f64, fy - y0f as f64);
                        *v = ((at(x0, y0f) * (1.0 - tx) + at(x0 + 1, y0f) * tx) * (1.0 - ty)
                            + (at(x0, y0f + 1) * (1.0 - tx) + at(x0 + 1, y0f + 1) * tx) * ty)
                            as f32;
                    }
                }
            });
        }
        Ok(Value::Plane(std::sync::Arc::new(PlaneValue {
            rect: out,
            data,
            role: p.role,
        })))
    }
}
