//! `Liquify`: the layer's liquify dabs as a warp.

use serde::{Deserialize, Serialize};

use crate::color::mask_stroke::TILE;
use crate::document::{
    Content, LiquifyDab, LiquifyStroke, VectorPath, liquify_displacement, validate_liquify,
};
use crate::error::PixlError;
use crate::graph::nodes::place::warp_image;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::request::Resampler;
use crate::warp;

/// Each output pixel reads the input at `p − field(p)`, the dabs' summed
/// displacement field (smoothstep falloff, `push` in canvas pixels, dab
/// positions and radii as fractions of the box, total clamped to its
/// diagonal), through `crate::warp` — the sampler `Place` uses. The box is
/// the input's extent, or within it the geometry's on `box`. Output
/// extent is the input's grown by the largest possible push. Apply it after
/// `WarpGrid` and before the layer's `Place`, as the document samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Liquify {
    /// The dabs, whose displacements sum.
    pub strokes: Vec<LiquifyStroke>,
    /// Nearest, Bilinear, CatmullRom or Lanczos3.
    pub resampler: Resampler,
}

impl Liquify {
    fn bound(&self) -> usize {
        self.strokes
            .iter()
            .flat_map(|s| &s.dabs)
            .map(|d| f64::from(d.push[0]).hypot(f64::from(d.push[1])))
            .sum::<f64>()
            .ceil() as usize
    }
}

/// The output's tiles, each with the dabs that can reach a pixel of it, in
/// stroke order.
struct DabTiles<'a> {
    out: Rect,
    /// Pixels a tile is on a side: at most 16 tiles a side, which bounds the
    /// lists of dabs that each reach the whole picture.
    side: usize,
    across: usize,
    tiles: Vec<Vec<&'a LiquifyDab>>,
}

impl<'a> DabTiles<'a> {
    fn new(strokes: &'a [LiquifyStroke], content: &Content, out: Rect) -> DabTiles<'a> {
        let side = TILE.max(out.width.max(out.height).div_ceil(16)) as usize;
        let across = (out.width as usize).div_ceil(side);
        let down = (out.height as usize).div_ceil(side);
        let mut tiles = vec![Vec::new(); across * down];
        // The tiles along one axis whose pixel centres a dab at `c`, out to
        // `r`, can reach; a pixel to spare either side.
        let span = |c: f64, r: f64, origin: i64, len: u32| {
            let lo = (c - r - origin as f64 - 0.5).floor().max(0.0);
            let hi = (c + r - origin as f64 - 0.5)
                .ceil()
                .min(f64::from(len) - 1.0);
            (lo <= hi).then(|| lo as usize / side..=hi as usize / side)
        };
        for d in strokes.iter().flat_map(|s| &s.dabs) {
            let (c, r) = d.circle(content.rect());
            let (Some(xs), Some(ys)) = (
                span(c[0], r, out.x, out.width),
                span(c[1], r, out.y, out.height),
            ) else {
                continue;
            };
            for ty in ys {
                for tx in xs.clone() {
                    tiles[ty * across + tx].push(d);
                }
            }
        }
        DabTiles {
            out,
            side,
            across,
            tiles,
        }
    }

    /// The dabs for the output pixel whose centre is `(x, y)`.
    fn at(&self, x: f64, y: f64) -> &[&'a LiquifyDab] {
        let tx = (x - self.out.x as f64) as usize / self.side;
        let ty = (y - self.out.y as f64) as usize / self.side;
        &self.tiles[ty * self.across + tx]
    }
}

/// The pixels a path's knots and handles lie in, `grow` out on every side.
pub(crate) fn path_box(path: &VectorPath, grow: f64) -> Rect {
    let points = || {
        let knots = path.subpaths.iter().flat_map(|sp| &sp.knots);
        knots.flat_map(|k| [k.anchor, k.in_ctrl, k.out_ctrl])
    };
    let side = |axis: usize| {
        let at = || points().map(|p| f64::from(p[axis]));
        let low = (at().fold(f64::INFINITY, f64::min) - grow).floor();
        let high = (at().fold(f64::NEG_INFINITY, f64::max) + grow).ceil();
        (low as i64, (high - low).max(0.0) as u32)
    };
    let ((x, w), (y, h)) = (side(0), side(1));
    Rect::new(x, y, w, h)
}

/// The box a warp or a push is stated over, as the old `Content` the
/// displacement functions read: the input's extent, or within it the
/// [`path_box`] (a pixel out) of the geometry on the `box` port.
pub(crate) fn warp_box(cx: &PlanCx) -> Option<Content> {
    let mut e = cx.input_extent(0)?;
    if let Some(Value::Geometry(path)) = cx.value(BOX) {
        e = e.intersect(path_box(path, 1.0));
    }
    Some(Content {
        width: e.width,
        height: e.height,
        origin: [e.x as f64, e.y as f64],
        data: Vec::new(),
    })
}

const BOX: usize = 1;

/// The ports `Liquify` and `WarpGrid` share: the picture, and a path whose
/// box the displacement is stated over.
pub(crate) fn warp_ports() -> Vec<PortSpec> {
    vec![
        PortSpec::new("image", ValueType::Image, Arity::Required),
        PortSpec::new("box", ValueType::Geometry, Arity::Optional),
    ]
}

pub(crate) fn kernel_reach(r: Resampler) -> usize {
    warp::support_of(r).unwrap_or(1) + 2
}

impl Op for Liquify {
    fn ports(&self) -> Vec<PortSpec> {
        warp_ports()
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        if warp::support_of(self.resampler).is_none() && self.resampler != Resampler::Nearest {
            return Err(PixlError::invalid(
                "resampler",
                "state Nearest, Bilinear, CatmullRom or Lanczos3",
            ));
        }
        validate_liquify(&self.strokes, "strokes")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        super::unit_scale(cx.scale, "Liquify")?;
        Ok(cx.input_extent(0).map(|e| e.grow(self.bound())))
    }
    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out.grow(self.bound() + kernel_reach(self.resampler)))
    }
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Moved(0))
    }
    // No mark moves farther than the push, and no tap reads past the kernel.
    fn moved(&self, from: Rect, _cx: &PlanCx) -> Option<Rect> {
        Some(from.grow(self.bound() + kernel_reach(self.resampler)))
    }
    fn takes_short(&self, port: usize) -> Option<usize> {
        (port == 0).then_some(0)
    }
    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        self.strokes.iter().all(|s| s.dabs.is_empty()).then_some(0)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(out), Some(content)) = (inputs.image(0), cx.rect, warp_box(&cx.plan))
        else {
            return Err(PixlError::invariant(&cx.field, "no image to liquify"));
        };
        let dabs = DabTiles::new(&self.strokes, &content, out);
        Ok(Value::Image(warp_image(
            img,
            out,
            self.resampler,
            &cx.threads,
            |x, y| {
                let d = liquify_displacement([x, y], &content, dabs.at(x, y));
                ((x - d[0], y - d[1]), (1.0, 1.0))
            },
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pixel's tile gives the displacement every dab together gives, over
    /// dabs inside, across and outside the picture.
    #[test]
    fn a_tiles_dabs_displace_as_all_the_dabs_do() {
        let dabs = (0..60)
            .map(|i| LiquifyDab {
                x: (i * 7 % 23) as f32 / 16.0 - 0.2,
                y: (i * 11 % 19) as f32 / 14.0 - 0.2,
                radius: 0.02 + (i % 9) as f32 * 0.07,
                push: [(i % 5) as f32 - 2.0, (i % 3) as f32 - 1.0],
            })
            .collect();
        let strokes = [LiquifyStroke { dabs }];
        let content = Content {
            width: 300,
            height: 200,
            origin: [-10.0, 5.0],
            data: Vec::new(),
        };
        let all: Vec<&LiquifyDab> = strokes.iter().flat_map(|s| &s.dabs).collect();
        let out = Rect::new(-20, -5, 330, 220);
        let tiles = DabTiles::new(&strokes, &content, out);
        for j in 0..220 {
            for i in 0..330 {
                let p = [f64::from(i - 20) + 0.5, f64::from(j - 5) + 0.5];
                let near = liquify_displacement(p, &content, tiles.at(p[0], p[1]));
                let every = liquify_displacement(p, &content, &all);
                assert_eq!(near.map(f64::to_bits), every.map(f64::to_bits), "{p:?}");
            }
        }
    }
}
