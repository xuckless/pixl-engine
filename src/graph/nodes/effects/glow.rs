//! `Glow`: a Gaussian blur (σ = `radius` px, the engine's own
//! `color::detail` Gaussian) screen-blended over the frame, scaled by
//! `strength`; `colour` tints it per channel, else its PixlRGB luma tints it
//! equally. Alpha is the frame's. Strength 0 or radius 0 is a wire. Reach
//! `⌈3σ⌉` pixels on every side; the blur mirrors at the picture's edge.
use serde::{Deserialize, Serialize};

use super::{
    FrameEffect, Painter, Rgba, at_least, at_most, frame_effect, grown, luminance, screen,
};
use crate::color::detail::{blurred, gaussian_reach};
use crate::error::PixlError;
use crate::graph::nodes::document::plane_blur::MAX_SIGMA;
use crate::graph::{EvalCx, NodeKind, Rect};
use crate::par;
use crate::time::Rational;

/// The glow's parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Glow {
    /// σ in pixels, `0..=1000`, before and after the render's scale.
    pub radius: f32,
    /// Screen amount, at least 0.
    pub strength: f32,
    /// Linear PixlRGB tint of the blur, or `None` to tint by its luma.
    pub colour: Option<[f32; 3]>,
}

impl FrameEffect for Glow {
    fn check(&self) -> Result<(), PixlError> {
        at_least(self.radius, 0.0, "radius")?;
        at_most(self.radius, MAX_SIGMA, "radius")?;
        at_least(self.strength, 0.0, "strength")?;
        for (i, v) in self.colour.iter().flatten().enumerate() {
            at_least(*v, f32::MIN, &format!("colour[{i}]"))?;
        }
        Ok(())
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::Glow(Glow {
            radius: (f64::from(self.radius) * scale.to_f64()) as f32,
            ..self.clone()
        }))
    }
    fn is_identity(&self) -> bool {
        self.strength == 0.0 || self.radius == 0.0
    }
    fn time_varying(&self) -> bool {
        false
    }
    fn reach(&self, out: Rect, _frame: Rect) -> Rect {
        let k = gaussian_reach(self.radius);
        grown(out, k, k)
    }
    fn painter<'a>(
        &'a self,
        cx: &EvalCx,
        src: &'a Rgba,
        _frame: Rect,
    ) -> Result<Painter<'a>, PixlError> {
        let r = src.rect;
        let (pixels, _) = src.px.as_chunks::<4>();
        let mut rgb = vec![0f32; pixels.len() * 3];
        par::for_each_run_min(
            &mut rgb,
            3,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first, run| {
                let (run, _) = run.as_chunks_mut::<3>();
                for (o, p) in run.iter_mut().zip(&pixels[first..]) {
                    o.copy_from_slice(&p[..3]);
                }
            },
        );
        let blur = blurred(
            &rgb,
            3,
            r.width as usize,
            r.height as usize,
            self.radius,
            cx.threads.workers(),
        );
        Ok(Box::new(move |x, y| {
            let i = ((y - r.y) as usize * r.width as usize + (x - r.x) as usize) * 3;
            let b = [blur[i], blur[i + 1], blur[i + 2]];
            let lum = luminance(b[0], b[1], b[2]);
            let s = src.at(x, y);
            let mut out = s;
            for k in 0..3 {
                let tint = self.colour.map_or(lum, |c| b[k] * c[k]);
                out[k] = screen(s[k], tint * self.strength);
            }
            out
        }))
    }
}

frame_effect!(Glow);
