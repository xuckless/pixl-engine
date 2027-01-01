//! `DeepFromImage`: a flat picture at a stated depth, or at the depth a plane
//! gives each pixel → a Deep picture of one fragment a sample.

use serde::{Deserialize, Serialize};

use super::super::scene::raster::SamplePattern;
use super::build;
use crate::color::grade::Blend;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Ports `image`, `depth` (a Plane, connected exactly when `depth` is
/// `Port`). A pixel of alpha 0 holds nothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeepFromImage {
    /// The pattern of the pictures it will be merged with; every sample of a
    /// pixel gets the pixel's fragment.
    pub pattern: SamplePattern,
    /// Where in depth each pixel's fragment lies.
    pub depth: DeepDepth,
}

/// Where a flat picture's fragments get their depth.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum DeepDepth {
    /// The whole picture at one depth, in world units from the camera.
    At {
        /// World units from the camera, finite.
        depth: f32,
    },
    /// Each pixel at the `depth` port's value (`SceneDepth`'s, a camera's
    /// depth map); a pixel past the plane is at its value there, 0.
    Port,
}

const IMAGE: usize = 0;
const DEPTH: usize = 1;

impl Op for DeepFromImage {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("depth", ValueType::Plane, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Deep
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.pattern.validate("pattern")?;
        match self.depth {
            DeepDepth::At { depth } if !depth.is_finite() => {
                Err(PixlError::invalid("depth.At.depth", "must be finite"))
            }
            DeepDepth::At { .. } | DeepDepth::Port => Ok(()),
        }
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(IMAGE))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(image), Some(rect)) = (inputs.image(IMAGE), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        let plane = match (self.depth, inputs.one(DEPTH)) {
            (DeepDepth::At { .. }, None) => None,
            (DeepDepth::Port, Some(Value::Plane(p))) => Some(p),
            (DeepDepth::At { .. }, Some(_)) => {
                return Err(PixlError::invalid(
                    "depth",
                    "At, but the depth port has an edge; state Port or remove the edge",
                ));
            }
            (DeepDepth::Port, _) => {
                return Err(PixlError::invalid(
                    "depth",
                    "Port, but the depth port has no edge",
                ));
            }
        };
        let depth_at = |(x, y): (i64, i64)| match (self.depth, plane) {
            (DeepDepth::At { depth }, _) => depth,
            (DeepDepth::Port, p) => p.map_or(0.0, |p| {
                let r = p.rect;
                if (r.x..r.right()).contains(&x) && (r.y..r.bottom()).contains(&y) {
                    p.data[(y - r.y) as usize * r.width as usize + (x - r.x) as usize]
                } else {
                    0.0
                }
            }),
        };
        let ch = usize::from(image.channels);
        let rgb = image.rgb.cpu()?;
        let alpha = match &image.alpha {
            Some(a) => Some(a.cpu()?),
            None => None,
        };
        let held = image.rect;
        build(
            rect,
            self.pattern,
            vec![Blend::NORMAL],
            &cx.threads,
            cx.cancel,
            &cx.field,
            |(x, y), _, out| {
                if !(held.x..held.right()).contains(&x) || !(held.y..held.bottom()).contains(&y) {
                    return;
                }
                let k = (y - held.y) as usize * held.width as usize + (x - held.x) as usize;
                let a = alpha.map_or(1.0, |a| a[k]);
                if a > 0.0 {
                    let px = &rgb[k * ch..(k + 1) * ch];
                    out.push(super::DeepFragment {
                        depth: depth_at((x, y)),
                        rgb: if ch == 1 {
                            [px[0]; 3]
                        } else {
                            [px[0], px[1], px[2]]
                        },
                        alpha: a,
                        blend: 0,
                    });
                }
            },
        )
    }
}
