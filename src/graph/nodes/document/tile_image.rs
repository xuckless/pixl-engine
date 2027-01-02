//! `TileImage`: a picture repeated over a lattice (a PDF tiling pattern, an SVG
//! `<pattern>`).

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{canvas_rect, check_canvas, image_of_rgba, unit_scale};
use crate::error::PixlError;
use crate::graph::nodes::place::PlaneMap;
use crate::graph::nodes::transform3::inv3;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::request::Resampler;
use crate::warp;

/// The most copies one render may lay.
const MAX_COPIES: u64 = 1 << 20;

/// Port `image`, the cell, RGB: a copy of it with its canvas origin at
/// `origin + i · steps[0] + j · steps[1]` for every whole `i` and `j`, later
/// ones over earlier ones where they overlap (`j` and then `i` rising). A
/// copy a whole number of pixels away keeps the cell's samples; another is
/// resampled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TileImage {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// Pixels.
    pub origin: [f64; 2],
    /// Pixels; the two may not lie along one line.
    pub steps: [[f64; 2]; 2],
    /// Nearest, Bilinear, CatmullRom or Lanczos3.
    pub resampler: Resampler,
}

impl Op for TileImage {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        if self.origin.iter().any(|v| !v.is_finite()) {
            return Err(PixlError::invalid("origin", "must be finite"));
        }
        if self.inverse().is_none() {
            return Err(PixlError::invalid(
                "steps",
                "must be finite and span the plane",
            ));
        }
        if warp::support_of(self.resampler).is_none() && self.resampler != Resampler::Nearest {
            return Err(PixlError::invalid(
                "resampler",
                "Ai is a model; state Nearest, Bilinear, CatmullRom or Lanczos3",
            ));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        unit_scale(cx.scale, "TileImage")?;
        Ok(Some(canvas_rect(self.canvas)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    // A clear pixel of the cell lays nothing.
    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(cell), Some(out)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no cell to tile"));
        };
        if cell.channels != 3 {
            return Err(PixlError::invalid("inputs", "the cell must be RGB"));
        }
        let r = cell.rect;
        let margin = self.margin();
        let (first, last) = self.copies(r, out)?;
        // Copies a whole number of pixels apart hold the same samples, so one
        // of them is made and then moved. The copy at (0, 0) is a cut of the
        // cell rather than a resample of it, and is never that one.
        let whole = self
            .origin
            .iter()
            .chain(self.steps.as_flattened())
            .all(|v| v.fract() == 0.0);
        let mut held: Option<([i64; 2], Arc<ImageValue>)> = None;
        // Premultiplied while the copies pile up.
        let mut all = vec![0f32; out.pixels() * 4];
        for j in first[1] as i64..=last[1] as i64 {
            cx.cancel.check(&cx.field)?;
            for i in first[0] as i64..=last[0] as i64 {
                let at = [0, 1].map(|c| {
                    self.origin[c] + i as f64 * self.steps[0][c] + j as f64 * self.steps[1][c]
                });
                let full = Rect::around(
                    at[0] + r.x as f64 - margin,
                    at[1] + r.y as f64 - margin,
                    at[0] + r.right() as f64 + margin,
                    at[1] + r.bottom() as f64 + margin,
                );
                let covers = full.intersect(out);
                if covers.is_empty() {
                    continue;
                }
                let map = PlaneMap {
                    h: [1.0, 0.0, at[0], 0.0, 1.0, at[1], 0.0, 0.0, 1.0],
                    depth: [0.0; 3],
                    clip: (f64::NEG_INFINITY, f64::INFINITY),
                };
                // The copy's samples, and how far this one lies from them.
                let (copy, by) = if whole && !map.is_identity() {
                    let here = at.map(|v| v as i64);
                    let (there, copy) = match &held {
                        Some((there, copy)) => (*there, copy.clone()),
                        None => {
                            let copy = map.place(cell, full, self.resampler, &cx.threads)?;
                            held = Some((here, copy.clone()));
                            (here, copy)
                        }
                    };
                    (copy, [here[0] - there[0], here[1] - there[1]])
                } else {
                    let copy = map.place(cell, covers, self.resampler, &cx.threads)?;
                    (copy, [0, 0])
                };
                let rgb = copy.rgb.cpu()?;
                let alpha = copy.alpha.as_ref().map(|a| a.cpu()).transpose()?;
                let across = covers.width as usize;
                let stride = copy.rect.width as usize;
                for k in 0..covers.pixels() {
                    let x = (covers.x - out.x) as usize + k % across;
                    let y = (covers.y - out.y) as usize + k / across;
                    let from = (out.y + y as i64 - by[1] - copy.rect.y) as usize * stride
                        + (out.x + x as i64 - by[0] - copy.rect.x) as usize;
                    let a = alpha.map_or(1.0, |a| a[from]);
                    let px = &mut all[(y * out.width as usize + x) * 4..][..4];
                    for c in 0..3 {
                        px[c] = rgb[from * 3 + c] * a + px[c] * (1.0 - a);
                    }
                    px[3] = a + px[3] * (1.0 - a);
                }
            }
        }
        for px in all.as_chunks_mut::<4>().0 {
            if px[3] > 0.0 {
                let by = 1.0 / px[3];
                px[..3].iter_mut().for_each(|c| *c *= by);
            }
        }
        Ok(Value::Image(Arc::new(image_of_rgba(
            &all,
            out,
            &cx.threads,
        ))))
    }
}

impl TileImage {
    /// From pixels past the origin to steps, or `None` for steps along a line.
    pub(crate) fn inverse(&self) -> Option<[f64; 9]> {
        let [a, b] = self.steps;
        let m = [a[0], b[0], 0.0, a[1], b[1], 0.0, 0.0, 0.0, 1.0];
        m.iter().all(|v| v.is_finite()).then(|| inv3(&m)).flatten()
    }

    /// How many pixels past the cell a copy may show.
    pub(crate) fn margin(&self) -> f64 {
        warp::support_of(self.resampler).unwrap_or(1) as f64
    }

    /// The first and last `i` and `j` whose copy of a cell on `r` may touch
    /// `out`, held to [`MAX_COPIES`].
    pub(crate) fn copies(&self, r: Rect, out: Rect) -> Result<([f64; 2], [f64; 2]), PixlError> {
        let inverse = self
            .inverse()
            .ok_or_else(|| PixlError::invalid("steps", "must span the plane"))?;
        let margin = self.margin();
        let low = [
            out.x as f64 - r.right() as f64 - margin - self.origin[0],
            out.y as f64 - r.bottom() as f64 - margin - self.origin[1],
        ];
        let high = [
            out.right() as f64 - r.x as f64 + margin - self.origin[0],
            out.bottom() as f64 - r.y as f64 + margin - self.origin[1],
        ];
        let (mut first, mut last) = ([f64::MAX; 2], [f64::MIN; 2]);
        for (x, y) in [
            (low[0], low[1]),
            (high[0], low[1]),
            (low[0], high[1]),
            (high[0], high[1]),
        ] {
            for k in 0..2 {
                let v = inverse[k * 3] * x + inverse[k * 3 + 1] * y;
                first[k] = first[k].min(v.floor());
                last[k] = last[k].max(v.ceil());
            }
        }
        let copies = (last[0] - first[0] + 1.0) * (last[1] - first[1] + 1.0);
        if copies.is_nan() || copies > MAX_COPIES as f64 {
            return Err(PixlError::invalid(
                "steps",
                format!("{copies} copies of the cell, more than {MAX_COPIES}"),
            ));
        }
        Ok((first, last))
    }
}
