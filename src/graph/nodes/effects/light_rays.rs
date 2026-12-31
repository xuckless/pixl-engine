//! `LightRays`: one-sided directional streaks, `ceil(length)` taps stepping
//! back along `direction`, averaged and screen-blended at `strength`. The
//! rays are local: each pixel reads only the taps within `length` pixels
//! behind it, so reach is `length` along each axis' share of the direction.
//! Length 0 is a wire; a zero direction with a positive length is refused.
use serde::{Deserialize, Serialize};

use super::{FrameEffect, Painter, Rgba, at_least, at_most, frame_effect, grown, screen};
use crate::error::PixlError;
use crate::graph::{EvalCx, NodeKind, Rect};
use crate::time::Rational;

/// The longest streak: a tap a pixel of it at every pixel, the GPU's in one
/// dispatch.
const MAX_LENGTH: f32 = 4096.0;

/// The streaks' parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LightRays {
    /// The way the streak points in pixel axes; normalised by the kernel.
    pub direction: [f32; 2],
    /// Streak length in pixels, `0..=4096`, before and after the render's
    /// scale.
    pub length: f32,
    /// Screen amount, at least 0.
    pub strength: f32,
}

impl LightRays {
    fn unit(&self) -> (f64, f64) {
        let (x, y) = (f64::from(self.direction[0]), f64::from(self.direction[1]));
        let n = (x * x + y * y).sqrt();
        (x / n, y / n)
    }

    /// How many taps, and the step from each to the next, in pixels.
    pub(crate) fn taps(&self) -> (usize, [f64; 2]) {
        let (ux, uy) = self.unit();
        let taps = (f64::from(self.length).ceil() as usize).max(1);
        let step = f64::from(self.length) / taps as f64;
        (taps, [ux * step, uy * step])
    }
}

impl FrameEffect for LightRays {
    fn check(&self) -> Result<(), PixlError> {
        at_least(self.length, 0.0, "length")?;
        at_most(self.length, MAX_LENGTH, "length")?;
        at_least(self.strength, 0.0, "strength")?;
        for (i, v) in self.direction.iter().enumerate() {
            at_least(*v, f32::MIN, &format!("direction[{i}]"))?;
        }
        if self.length > 0.0 && self.direction == [0.0, 0.0] {
            return Err(PixlError::invalid(
                "direction",
                "must be nonzero when length > 0",
            ));
        }
        Ok(())
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::LightRays(LightRays {
            length: (f64::from(self.length) * scale.to_f64()) as f32,
            ..self.clone()
        }))
    }
    fn is_identity(&self) -> bool {
        self.length == 0.0 || self.strength == 0.0
    }
    fn time_varying(&self) -> bool {
        false
    }
    fn reach(&self, out: Rect, _frame: Rect) -> Rect {
        let (ux, uy) = self.unit();
        let l = f64::from(self.length);
        grown(
            out,
            (ux.abs() * l).ceil() as usize + 1,
            (uy.abs() * l).ceil() as usize + 1,
        )
    }
    fn painter<'a>(
        &'a self,
        _cx: &EvalCx,
        src: &'a Rgba,
        _frame: Rect,
    ) -> Result<Painter<'a>, PixlError> {
        let (taps, [dx, dy]) = self.taps();
        Ok(Box::new(move |x, y| {
            let mut acc = [0.0f64; 3];
            for i in 0..taps {
                let c = src.bilinear(x as f64 - dx * i as f64, y as f64 - dy * i as f64);
                for k in 0..3 {
                    acc[k] += f64::from(c[k]);
                }
            }
            let s = src.at(x, y);
            let mut out = s;
            for k in 0..3 {
                out[k] = screen(s[k], (acc[k] / taps as f64) as f32 * self.strength);
            }
            out
        }))
    }
}

frame_effect!(LightRays);
