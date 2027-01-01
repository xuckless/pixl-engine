//! `PlaneBevel`: one side of a simplified bevel (emboss).

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach, Rect, Value,
    ValueType,
};

/// Which tint a bevel pass makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum BevelSide {
    /// The side toward the light.
    Highlight,
    /// The side away from the light.
    Shadow,
}

/// The layer style Bevel's amount, for one side. With `h` the plane (the
/// content's alpha silhouette) blurred by σ = `size` (zero outside), its
/// gradient `∇h` (central differences, edge-clamped), light
/// `L = (cos θ, sin θ)` (`angle_degrees`, y down; 270 is from above), facing
/// `t = −(∇h/|∇h|)·L` and strength `clamp(|∇h|(2·size + 1), 0, 1)`, the amount
/// is `strength · |t| · alpha` where `t > 0` for `Highlight` and `t < 0` for
/// `Shadow`, else 0. Mix the tint in with `Composite` (mask = this plane).
/// Reach `⌈3·size⌉ + 1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneBevel {
    /// Canvas pixels, finite and above 0.
    pub size: f32,
    /// The light's direction in degrees, y down; 270 is from above.
    pub angle_degrees: f32,
    /// Which side's amount the node makes.
    pub side: BevelSide,
}

impl Op for PlaneBevel {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("plane", ValueType::Plane, Arity::Required),
            PortSpec::new("blurred", ValueType::Plane, Arity::Required),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
    }
    fn validate(&self) -> Result<(), PixlError> {
        if !self.size.is_finite() || self.size <= 0.0 {
            return Err(PixlError::invalid("size", "must be finite and above 0"));
        }
        if !self.angle_degrees.is_finite() {
            return Err(PixlError::invalid("angle_degrees", "must be finite"));
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }
    fn reach(&self, out: Rect, port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(if port == 0 { out } else { out.grow(1) })
    }
    // The amount is times the silhouette's alpha, and the blur is 0 where it
    // holds nothing.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }
    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(alpha), Some(blur), Some(out)) = (inputs.plane(0), inputs.plane(1), cx.rect)
        else {
            return Err(PixlError::invariant(&cx.field, "no planes for a bevel"));
        };
        let alpha = PlaneValue::cut(alpha, out);
        let (frame, b) = (cx.plan.input_extent(1).unwrap_or(out), blur);
        let theta = f64::from(self.angle_degrees).to_radians();
        let light = [theta.cos(), theta.sin()];
        let scale = 2.0 * f64::from(self.size) * cx.plan.scale.to_f64() + 1.0;
        let h_at = |x: i64, y: i64| {
            let (x, y) = (
                x.clamp(frame.x, frame.right() - 1),
                y.clamp(frame.y, frame.bottom() - 1),
            );
            let r = b.rect;
            if x < r.x || y < r.y || x >= r.right() || y >= r.bottom() {
                0.0
            } else {
                f64::from(b.data[((y - r.y) as usize) * r.width as usize + (x - r.x) as usize])
            }
        };
        let w = out.width as usize;
        let mut data = vec![0.0f32; out.pixels()];
        crate::par::for_each_run_min(
            &mut data,
            1,
            crate::par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first, run| {
                for (j, v) in run.iter_mut().enumerate() {
                    let i = first + j;
                    let oa = f64::from(alpha.data[i]);
                    if oa <= 0.0 {
                        continue;
                    }
                    let (x, y) = (out.x + (i % w) as i64, out.y + (i / w) as i64);
                    let gx = (h_at(x + 1, y) - h_at(x - 1, y)) / 2.0;
                    let gy = (h_at(x, y + 1) - h_at(x, y - 1)) / 2.0;
                    let m = gx.hypot(gy);
                    if m <= 0.0 {
                        continue;
                    }
                    let facing = -((gx / m) * light[0] + (gy / m) * light[1]);
                    let on_side = match self.side {
                        BevelSide::Highlight => facing > 0.0,
                        BevelSide::Shadow => facing < 0.0,
                    };
                    if on_side {
                        *v = ((m * scale).clamp(0.0, 1.0) * facing.abs() * oa).clamp(0.0, 1.0)
                            as f32;
                    }
                }
            },
        );
        Ok(Value::Plane(std::sync::Arc::new(PlaneValue {
            rect: out,
            data,
            role: PlaneRole::Coverage,
        })))
    }
}
