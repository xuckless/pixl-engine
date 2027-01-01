//! `Displacement`: `out(x, y) = image(x + (map.r − 0.5)·scale, y +
//! (map.g − 0.5)·scale)`, bilinear, edge-clamped. The `map` picture is read
//! nearest by normalised position when its size differs, its R and G
//! **clamped to 0..=1** (linear PixlRGB values), so no pixel moves further
//! than `scale / 2`: that is the image's reach, and the map's reach is the
//! map pixels under the output.
use serde::{Deserialize, Serialize};

use super::{Rgba, at_least, grown};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Ink, Inputs, NodeKind, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::time::Rational;

/// The displacement's strength.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Displacement {
    /// Pixels of displacement for a map value of 0 or 1, at least 0.
    pub scale: f32,
}

const IMAGE: usize = 0;
const MAP: usize = 1;

impl Displacement {
    /// How far, in pixels, a pixel's taps may lie from it.
    fn taps(&self) -> usize {
        ((self.scale / 2.0).ceil() as usize).saturating_add(1)
    }

    /// The map pixel (canvas of the map's extent) under the frame pixel `x`
    /// of a frame `frame_len` long and a map `map_len` long starting at
    /// `map_start`; `local` is `x`'s offset from the frame's corner.
    fn map_index(local: i64, frame_len: u32, map_len: u32, map_start: i64) -> i64 {
        let m = ((local as f64 + 0.5) / f64::from(frame_len) * f64::from(map_len)) as i64;
        map_start + m.min(i64::from(map_len) - 1)
    }
}

impl Op for Displacement {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("map", ValueType::Image, Arity::Required),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::Displacement(Displacement {
            scale: (f64::from(self.scale) * scale.to_f64()) as f32,
        }))
    }
    fn validate(&self) -> Result<(), PixlError> {
        at_least(self.scale, 0.0, "scale")
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(IMAGE))
    }
    fn reach(&self, out: Rect, port: usize, cx: &PlanCx) -> Reach {
        let (Some(frame), Some(map)) = (cx.input_extent(IMAGE), cx.input_extent(MAP)) else {
            return Reach::Whole;
        };
        if port == IMAGE {
            let k = self.taps();
            return Reach::Rect(grown(out, k, k));
        }
        let at = |x: i64, y: i64| {
            (
                Displacement::map_index(x - frame.x, frame.width, map.width, map.x),
                Displacement::map_index(y - frame.y, frame.height, map.height, map.y),
            )
        };
        let (x0, y0) = at(out.x, out.y);
        let (x1, y1) = at(out.right() - 1, out.bottom() - 1);
        Reach::Rect(Rect::span(x0, y0, x1 + 1, y1 + 1))
    }
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Moved(IMAGE))
    }
    fn moved(&self, from: Rect, _cx: &PlanCx) -> Option<Rect> {
        Some(from.grow(self.taps()))
    }
    // The taps clamp to the rectangle given and mix straight colour, so a
    // clear pixel stays round the marks. The map is read for its colour, clear
    // or not.
    fn takes_short(&self, port: usize) -> Option<usize> {
        (port == IMAGE).then_some(1)
    }

    fn shows_hidden(&self) -> bool {
        true
    }
    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.scale == 0.0).then_some(IMAGE)
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(map_img), Some(frame), Some(map_rect)) = (
            inputs.image(IMAGE),
            inputs.image(MAP),
            cx.plan.input_extent(IMAGE),
            cx.plan.input_extent(MAP),
        ) else {
            return Err(PixlError::invariant(&cx.field, "image and map needed"));
        };
        let (src, map) = (Rgba::new(img)?, Rgba::new(map_img)?);
        let scale = f64::from(self.scale);
        let paint = move |x: i64, y: i64| {
            let m = map.at(
                Displacement::map_index(x - frame.x, frame.width, map_rect.width, map_rect.x),
                Displacement::map_index(y - frame.y, frame.height, map_rect.height, map_rect.y),
            );
            #[expect(clippy::manual_clamp)] // a NaN is 0 here, and stays one through `clamp`
            let shift = |v: f32| (f64::from(v.max(0.0).min(1.0)) - 0.5) * scale;
            src.bilinear(x as f64 + shift(m[0]), y as f64 + shift(m[1]))
        };
        super::render(cx, img, &paint)
    }
}
