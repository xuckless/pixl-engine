//! `LensFlare`: `ghosts` soft discs along the line through the frame centre
//! and `centre`, added at `strength` times the frame's PixlRGB luma at
//! `centre`. No occlusion. Zero ghosts or strength is a wire. The discs are
//! generated; the only input read besides the pixel itself is the one pixel
//! at `centre`, so reach is the output plus that pixel.
use serde::{Deserialize, Serialize};

use super::{FrameEffect, Painter, Rgba, at_least, at_most, frame_effect, luminance};
use crate::error::PixlError;
use crate::graph::{EvalCx, Rect};

/// The most ghosts: each is a table entry and a test at every pixel, and a
/// real lens shows a few dozen.
const MAX_GHOSTS: u32 = 64;

/// The flare's parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LensFlare {
    /// The light's position as fractions of the frame, each 0..=1.
    pub centre: [f32; 2],
    /// Brightness of the ghosts relative to the light, at least 0.
    pub strength: f32,
    /// How many ghosts, at most 64.
    pub ghosts: u32,
}

impl LensFlare {
    /// The canvas pixel of the light.
    pub(crate) fn light_pixel(&self, frame: Rect) -> (i64, i64) {
        let at = |f: f32, n: u32| (f64::from(f) * f64::from(n.saturating_sub(1))).round() as i64;
        (
            frame.x + at(self.centre[0], frame.width),
            frame.y + at(self.centre[1], frame.height),
        )
    }
}

impl LensFlare {
    /// Each ghost on the frame: its centre x and y, radius², and gain for a
    /// light of luma 1.
    pub(crate) fn discs(&self, frame: Rect) -> Vec<[f64; 4]> {
        let (cx, cy) = (f64::from(self.centre[0]), f64::from(self.centre[1]));
        let (w, h) = (f64::from(frame.width), f64::from(frame.height));
        let longer = w.max(h);
        (1..=self.ghosts)
            .map(|i| {
                let t = f64::from(i) / f64::from(self.ghosts + 1);
                let r = longer * 0.10 * (1.0 - 0.6 * t);
                [
                    (cx + (1.0 - cx - cx) * t) * w,
                    (cy + (1.0 - cy - cy) * t) * h,
                    r * r,
                    f64::from(self.strength) * (1.0 - 0.5 * t),
                ]
            })
            .collect()
    }
}

impl FrameEffect for LensFlare {
    fn check(&self) -> Result<(), PixlError> {
        for (i, v) in self.centre.iter().enumerate() {
            if !(0.0..=1.0).contains(v) {
                return Err(PixlError::invalid(
                    &format!("centre[{i}]"),
                    format!("must be in 0..=1, got {v}"),
                ));
            }
        }
        at_least(self.strength, 0.0, "strength")?;
        at_most(self.ghosts, MAX_GHOSTS, "ghosts")
    }
    fn is_identity(&self) -> bool {
        self.ghosts == 0 || self.strength == 0.0
    }
    fn time_varying(&self) -> bool {
        false
    }
    fn reach(&self, out: Rect, frame: Rect) -> Rect {
        let (x, y) = self.light_pixel(frame);
        out.union(Rect::new(x, y, 1, 1))
    }
    fn painter<'a>(
        &'a self,
        _cx: &EvalCx,
        src: &'a Rgba,
        frame: Rect,
    ) -> Result<Painter<'a>, PixlError> {
        let (lx, ly) = self.light_pixel(frame);
        let l = src.at(lx, ly);
        let light = f64::from(luminance(l[0], l[1], l[2]).max(0.0));
        let ghosts = self.discs(frame);
        Ok(Box::new(move |x, y| {
            let mut out = src.at(x, y);
            let (fx, fy) = ((x - frame.x) as f64 + 0.5, (y - frame.y) as f64 + 0.5);
            for [gx, gy, r2, gain] in &ghosts {
                let q = ((fx - gx).powi(2) + (fy - gy).powi(2)) / r2;
                if q < 1.0 {
                    let add = (gain * light * (1.0 - q) * (1.0 - q)) as f32;
                    out[0] += add;
                    out[1] += add;
                    out[2] += add;
                }
            }
            out
        }))
    }
}

frame_effect!(LensFlare);
