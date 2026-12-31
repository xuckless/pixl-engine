//! `PlateTrap`: spread the lighter ink under the darker so a press
//! misregistration shows no white gap.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::plates::{Plate, PlatesValue};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::par;

/// The widest trap, in render pixels (the disc is read per pixel, so the cost
/// grows with its square).
const MAX_RADIUS: u32 = 32;

/// Trap plates (`CmykSeparations`) at a stated width.
///
/// **The rule (the standard one).** Each pixel has a neutral density: the sum
/// of its plates' coverage times the ink's neutral density (C 0.61, M 0.40,
/// Y 0.16, K 1.70; a spot's from its Lab `L*` or its CMYK alternate), at most
/// 2.0. A plate present at a pixel `q` spreads into a pixel `x` within
/// `radius` of it, when `x` is *darker* than `q` by more than `min_step` (the
/// lighter colour extends under the darker; the darker colour's edge never
/// moves, so black is never spread and the visible edge stays put). The trapped
/// plate at `x` is the larger of its own coverage and every lighter
/// neighbour's, each weighted by that neighbour's own lightness advantage
/// capped at 1 (so a sliver of near-equal density does not trap). Equal
/// densities trap nothing: a centreline trap is the caller's own decision.
///
/// **Width.** `width` is in final-output pixels (at 100 % scale); `scale` is
/// the render's pixels per final pixel (`0.25` on a quarter-size proxy), so the
/// radius used is `round(width * scale)`, `0` meaning the trap is thinner than
/// a proxy pixel and nothing changes: the proxy shows no trap rather than a
/// wrong one. `width` is the *spread* distance; PIXL has no separate choke
/// because spreading the lighter ink under the darker is the same trap seen
/// from the darker side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlateTrap {
    /// The trap distance in final pixels, `0..=32` after scaling by `scale`.
    pub width: f32,
    /// Render pixels per final pixel, `> 0` and at most 1.
    pub scale: f32,
    /// The smallest density step (`0..=2`) between two pixels that traps.
    pub min_step: f32,
}

impl Op for PlateTrap {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("plates", ValueType::Plates, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Plates
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !self.width.is_finite() || self.width < 0.0 {
            return Err(PixlError::invalid(
                "width",
                "must be finite and not negative",
            ));
        }
        if !(self.scale > 0.0 && self.scale <= 1.0) {
            return Err(PixlError::invalid(
                "scale",
                "must be in (0, 1]: render pixels per final pixel",
            ));
        }
        if !self.min_step.is_finite() || !(0.0..=2.0).contains(&self.min_step) {
            return Err(PixlError::invalid(
                "min_step",
                "must be in 0..=2 (a density step)",
            ));
        }
        if self.radius() > MAX_RADIUS {
            return Err(PixlError::invalid(
                "width",
                format!(
                    "a trap of {} render pixels is past the {MAX_RADIUS} pixel limit; lower `width` or `scale`",
                    self.radius()
                ),
            ));
        }
        Ok(())
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(input) = inputs.plates(0) else {
            return Err(PixlError::invariant(&cx.field, "no plates"));
        };
        let radius = self.radius() as i64;
        if radius == 0 {
            return Ok(Value::Plates(Arc::clone(input)));
        }
        let (w, h) = (input.rect.width as usize, input.rect.height as usize);
        let density = density_map(input);
        let disc = disc(radius);
        let min_step = self.min_step;
        let plates: Vec<Plate> = input
            .plates
            .iter()
            .map(|plate| {
                let mut out = plate.samples.clone();
                par::for_each_run_min(
                    &mut out,
                    w,
                    par::MIN_UNITS_PER_RUN,
                    &cx.threads,
                    |first_row, run| {
                        for (r, row) in run.chunks_exact_mut(w).enumerate() {
                            let y = (first_row + r) as i64;
                            for (x, sample) in row.iter_mut().enumerate() {
                                let here = density[y as usize * w + x];
                                let mut best = *sample;
                                for &(dx, dy) in &disc {
                                    let (qx, qy) = (x as i64 + dx, y + dy);
                                    if qx < 0 || qy < 0 || qx >= w as i64 || qy >= h as i64 {
                                        continue;
                                    }
                                    let q = qy as usize * w + qx as usize;
                                    let ink = plate.samples[q];
                                    if ink <= best {
                                        continue;
                                    }
                                    let step = here - density[q];
                                    if step <= min_step {
                                        continue;
                                    }
                                    let weight = step.min(1.0);
                                    best = best.max((f32::from(ink) * weight).round() as u8);
                                }
                                *sample = best;
                            }
                        }
                    },
                );
                Plate {
                    ink: plate.ink.clone(),
                    samples: out,
                }
            })
            .collect();
        cx.detail = Some(format!("trapped {} plates by {radius} px", plates.len()));
        Ok(Value::Plates(Arc::new(PlatesValue {
            rect: input.rect,
            plates,
        })))
    }
}

impl PlateTrap {
    fn radius(&self) -> u32 {
        (self.width * self.scale).round() as u32
    }
}

/// The neutral density at every pixel, clamped to 2.0.
fn density_map(plates: &PlatesValue) -> Vec<f32> {
    let mut out = vec![0.0f32; plates.rect.pixels()];
    for plate in &plates.plates {
        let d = plate.ink.density() / 255.0;
        for (o, &s) in out.iter_mut().zip(&plate.samples) {
            *o += f32::from(s) * d;
        }
    }
    out.iter_mut().for_each(|v| *v = v.min(2.0));
    out
}

/// The offsets within `radius` of a pixel (the disc, the centre excluded).
fn disc(radius: i64) -> Vec<(i64, i64)> {
    let mut v = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if (dx, dy) != (0, 0) && dx * dx + dy * dy <= radius * radius {
                v.push((dx, dy));
            }
        }
    }
    v
}
