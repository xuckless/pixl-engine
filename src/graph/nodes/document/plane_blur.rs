//! `PlaneBlur`: a Gaussian blur of a plane, zero outside.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, NodeKind, Op, PlanCx, PlaneValue, PortSpec, Reach, Rect, Value,
    ValueType,
};
use crate::par;
use crate::time::Rational;

/// The widest Gaussian σ the engine blurs by, pixels: its kernel is `6σ + 1`
/// taps, so an unbounded σ is an unbounded allocation. Photoshop's own blur
/// stops at 1000.
pub(crate) const MAX_SIGMA: f32 = 1000.0;

/// `exp(−j²/2σ²)` for `|j| ≤ max(⌈3σ⌉, 1)`, normalised; σ above 0.
pub(crate) fn gaussian_kernel(sigma: f32) -> Vec<f64> {
    let k = ((3.0 * f64::from(sigma)).ceil() as i64).max(1);
    let s2 = 2.0 * f64::from(sigma) * f64::from(sigma);
    let raw: Vec<f64> = (-k..=k).map(|j| (-((j * j) as f64) / s2).exp()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|v| v / total).collect()
}

/// A separable Gaussian, σ = `sigma` canvas pixels, kernel
/// `exp(−j²/2σ²)` for `|j| ≤ ⌈3σ⌉`, normalised, taps outside the plane's
/// extent count as 0 (a layer style's blur). The silhouette → blur step of
/// shadows and glows. Reach `⌈3σ⌉`; σ 0 is a wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneBlur {
    /// `0..=1000` pixels, before and after the render's scale.
    pub sigma: f32,
}

impl PlaneBlur {
    fn k(&self) -> usize {
        ((3.0 * f64::from(self.sigma)).ceil() as usize).max(1)
    }
}

impl Op for PlaneBlur {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("plane", ValueType::Plane, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
    }
    // The plan validates it again: a scale above 1 widens the blur.
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::PlaneBlur(PlaneBlur {
            sigma: (f64::from(self.sigma) * scale.to_f64()) as f32,
        }))
    }
    fn validate(&self) -> Result<(), PixlError> {
        if !(0.0..=MAX_SIGMA).contains(&self.sigma) {
            return Err(PixlError::invalid(
                "sigma",
                format!(
                    "must be in 0..={MAX_SIGMA} pixels at the render's scale, got {}",
                    self.sigma
                ),
            ));
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }
    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out.grow(self.k()))
    }
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Moved(0))
    }
    fn moved(&self, from: Rect, _cx: &PlanCx) -> Option<Rect> {
        Some(from.grow(self.k()))
    }
    // It blurs over the rectangle it is given: that holds the whole blur.
    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(self.k())
    }
    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.sigma == 0.0).then_some(0)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(p), Some(out)) = (inputs.plane(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no plane to blur"));
        };
        let (w, h) = (p.rect.width as usize, p.rect.height as usize);
        let k = self.k() as i64;
        let kernel = gaussian_kernel(self.sigma);
        let src = &p.data;
        let cancel = cx.cancel;
        // The taps that land on a line of `len` samples, centred at `at`; the
        // rest read zero.
        let taps = |at: i64, len: usize| {
            let first = (k - at).max(0) as usize;
            let past = (k - at + len as i64).clamp(0, 2 * k + 1) as usize;
            first..past.max(first)
        };
        let mut tmp = vec![0.0f32; w * h];
        if w > 0 {
            par::for_each_run_min(&mut tmp, w, par::min_rows(w), &cx.threads, |y0, rows| {
                for (r, row) in rows.chunks_exact_mut(w).enumerate() {
                    if cancel.requested() {
                        return;
                    }
                    let line = &src[(y0 + r) * w..][..w];
                    for (x, v) in row.iter_mut().enumerate() {
                        let mut acc = 0.0f64;
                        for j in taps(x as i64, w) {
                            acc += kernel[j] * f64::from(line[(x as i64 + j as i64 - k) as usize]);
                        }
                        *v = acc as f32;
                    }
                }
            });
        }
        let mut dst = vec![0.0f32; w * h];
        if w > 0 {
            let tmp = &tmp;
            par::for_each_run_min(&mut dst, w, par::min_rows(w), &cx.threads, |y0, rows| {
                // A row of sums at a time, each still taken in tap order.
                let mut acc = vec![0.0f64; w];
                for (r, row) in rows.chunks_exact_mut(w).enumerate() {
                    if cancel.requested() {
                        return;
                    }
                    let y = (y0 + r) as i64;
                    acc.fill(0.0);
                    for j in taps(y, h) {
                        let dy = (y + j as i64 - k) as usize;
                        for (a, &t) in acc.iter_mut().zip(&tmp[dy * w..][..w]) {
                            *a += kernel[j] * f64::from(t);
                        }
                    }
                    for (v, &a) in row.iter_mut().zip(&acc) {
                        *v = a as f32;
                    }
                }
            });
        }
        cx.cancel.check(&cx.field)?;
        let blurred = std::sync::Arc::new(PlaneValue {
            rect: p.rect,
            data: dst,
            role: p.role,
        });
        Ok(Value::Plane(PlaneValue::cut(&blurred, out)))
    }
}
