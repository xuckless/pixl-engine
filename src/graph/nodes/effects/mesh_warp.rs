//! `MeshWarp`: a bilinear displacement field over `cols` × `rows` control
//! points (row-major offsets as fractions of the frame): `out(p) =
//! image(p + field(p))`, bilinear, edge-clamped. All-zero offsets are a wire.
//! The field is a blend of its control offsets, so no pixel moves further
//! than the largest offset: reach is that distance (plus the bilinear tap).
use serde::{Deserialize, Serialize};

use super::{FrameEffect, Painter, Rgba, frame_effect, grown};
use crate::error::PixlError;
use crate::graph::{EvalCx, Rect};

/// The mesh's control grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MeshWarp {
    /// Control points across, at least 1.
    pub cols: u32,
    /// Control points down, at least 1.
    pub rows: u32,
    /// Exactly `cols × rows` finite offsets, as fractions of the frame's
    /// width and height.
    pub offsets: Vec<[f32; 2]>,
}

impl MeshWarp {
    /// The field at frame fractions `(fx, fy)`, as fractions of the frame.
    fn field(&self, fx: f64, fy: f64) -> [f64; 2] {
        let axis = |f: f64, n: u32| {
            let g = if n > 1 {
                (f * f64::from(n - 1)).clamp(0.0, f64::from(n - 1))
            } else {
                0.0
            };
            let i0 = g.floor() as usize;
            (i0, (i0 + 1).min(n as usize - 1), g - i0 as f64)
        };
        let (x0, x1, u) = axis(fx, self.cols);
        let (y0, y1, v) = axis(fy, self.rows);
        let at = |i: usize, j: usize| self.offsets[j * self.cols as usize + i].map(f64::from);
        let (c00, c10, c01, c11) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
        let mut out = [0.0f64; 2];
        for k in 0..2 {
            let top = c00[k] + (c10[k] - c00[k]) * u;
            let bot = c01[k] + (c11[k] - c01[k]) * u;
            out[k] = top + (bot - top) * v;
        }
        out
    }
}

impl FrameEffect for MeshWarp {
    fn check(&self) -> Result<(), PixlError> {
        if self.cols == 0 || self.rows == 0 {
            return Err(PixlError::invalid(
                "cols",
                "cols and rows must be at least 1",
            ));
        }
        let want = self.cols as usize * self.rows as usize;
        if self.offsets.len() != want {
            return Err(PixlError::invalid(
                "offsets",
                format!(
                    "must hold cols·rows = {want} control points, got {}",
                    self.offsets.len()
                ),
            ));
        }
        match self
            .offsets
            .iter()
            .position(|o| !(o[0].is_finite() && o[1].is_finite()))
        {
            Some(i) => Err(PixlError::invalid(
                &format!("offsets[{i}]"),
                "must be finite",
            )),
            None => Ok(()),
        }
    }
    fn is_identity(&self) -> bool {
        self.offsets.iter().all(|o| *o == [0.0, 0.0])
    }
    fn time_varying(&self) -> bool {
        false
    }
    fn reach(&self, out: Rect, frame: Rect) -> Rect {
        let most = |k: usize| {
            self.offsets
                .iter()
                .map(|o| o[k].abs())
                .fold(0.0f32, f32::max)
        };
        let px = |k: usize, n: u32| {
            ((f64::from(most(k)) * f64::from(n)).ceil() as usize).saturating_add(1)
        };
        grown(out, px(0, frame.width), px(1, frame.height))
    }
    fn painter<'a>(
        &'a self,
        _cx: &EvalCx,
        src: &'a Rgba,
        frame: Rect,
    ) -> Result<Painter<'a>, PixlError> {
        let (w, h) = (f64::from(frame.width), f64::from(frame.height));
        let (dw, dh) = ((w - 1.0).max(1.0), (h - 1.0).max(1.0));
        Ok(Box::new(move |x, y| {
            let [dx, dy] = self.field((x - frame.x) as f64 / dw, (y - frame.y) as f64 / dh);
            src.bilinear(x as f64 + dx * w, y as f64 + dy * h)
        }))
    }
}

frame_effect!(MeshWarp);
