//! `FractalNoise`: fBm value noise multiplied into the colour (alpha
//! unchanged). `scale` is the base cell in pixels; octave k has frequency
//! 2^k and amplitude `gain`^k, normalised to 0..=1. Noise coordinates are
//! the pixel's offset from the frame's corner. A generator: reach is the
//! output pixel alone.
use serde::{Deserialize, Serialize};

use super::{FrameEffect, Painter, Rgba, at_least, at_most, frame_effect};
use crate::error::PixlError;
use crate::expr::{mix, unit};
use crate::graph::{EvalCx, NodeKind, Rect};
use crate::time::{FrameRate, Rational, Time};

/// The most octaves: each doubles the frequency, so past a few dozen a cell
/// is far under a pixel at any scale, and each is a table and a lookup at
/// every pixel.
const MAX_OCTAVES: u32 = 32;

/// Whether the noise churns with time.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum NoiseAnimation {
    /// The same noise at every time.
    Still,
    /// The seed advances by the frame index (`at` × `fps`, nearest), so the
    /// noise changes every frame.
    PerFrame {
        /// The rate that turns the render's time into a frame index.
        fps: FrameRate,
    },
}

/// The noise's parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FractalNoise {
    /// Keys the noise (advanced by the frame index under `PerFrame`).
    pub seed: u32,
    /// Octaves summed, `1..=32`.
    pub octaves: u32,
    /// Base cell size in pixels, above 0.
    pub scale: f32,
    /// Per-octave amplitude multiplier, 0..=1.
    pub gain: f32,
    /// Still or churning per frame.
    pub animation: NoiseAnimation,
}

/// The cell a coordinate falls in, and how far it has faded to the next.
pub(crate) fn cell(x: f64) -> (i64, f64) {
    let c = x.clamp(-9.0e18, 9.0e18);
    let t = c - c.floor();
    (c.floor() as i64, t * t * (3.0 - 2.0 * t))
}

fn noise2_01(seed: u64, x: f64, y: f64) -> f64 {
    let ((ix, u), (iy, v)) = (cell(x), cell(y));
    let g = |dx: i64, dy: i64| {
        unit(mix(&[
            seed,
            ix.wrapping_add(dx) as u64,
            iy.wrapping_add(dy) as u64,
        ]))
    };
    let top = g(0, 0) + (g(1, 0) - g(0, 0)) * u;
    let bot = g(0, 1) + (g(1, 1) - g(0, 1)) * u;
    top + (bot - top) * v
}

impl FractalNoise {
    /// Each octave's key at `at`.
    pub(crate) fn seeds(&self, at: Time) -> Vec<u64> {
        let seed = match self.animation {
            NoiseAnimation::Still => u64::from(self.seed),
            NoiseAnimation::PerFrame { fps } => {
                u64::from(self.seed).wrapping_add(at.frame_index(fps) as u64)
            }
        };
        (0..self.octaves)
            .map(|k| mix(&[seed, u64::from(k)]))
            .collect()
    }
}

impl FrameEffect for FractalNoise {
    fn check(&self) -> Result<(), PixlError> {
        at_least(self.scale, f32::MIN_POSITIVE, "scale")?;
        if !(0.0..=1.0).contains(&self.gain) {
            return Err(PixlError::invalid("gain", "must be in 0..=1"));
        }
        if self.octaves == 0 {
            return Err(PixlError::invalid("octaves", "must be at least 1"));
        }
        at_most(self.octaves, MAX_OCTAVES, "octaves")
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::FractalNoise(FractalNoise {
            scale: (f64::from(self.scale) * scale.to_f64()) as f32,
            ..self.clone()
        }))
    }
    fn is_identity(&self) -> bool {
        false
    }
    fn time_varying(&self) -> bool {
        match self.animation {
            NoiseAnimation::Still => false,
            NoiseAnimation::PerFrame { .. } => true,
        }
    }
    fn reach(&self, out: Rect, _frame: Rect) -> Rect {
        out
    }
    fn painter<'a>(
        &'a self,
        cx: &EvalCx,
        src: &'a Rgba,
        frame: Rect,
    ) -> Result<Painter<'a>, PixlError> {
        let seeds = self.seeds(cx.plan.at);
        Ok(Box::new(move |x, y| {
            let (fx, fy) = ((x - frame.x) as f64, (y - frame.y) as f64);
            let (mut sum, mut norm, mut amp, mut freq) = (0.0f64, 0.0f64, 1.0f64, 1.0f64);
            for s in &seeds {
                let cell = f64::from(self.scale);
                sum += amp * noise2_01(*s, fx / cell * freq, fy / cell * freq);
                norm += amp;
                amp *= f64::from(self.gain);
                freq *= 2.0;
            }
            let n = (sum / norm) as f32;
            let mut out = src.at(x, y);
            for v in &mut out[..3] {
                *v *= n;
            }
            out
        }))
    }
}

frame_effect!(FractalNoise);
