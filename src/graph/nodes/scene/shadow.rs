//! Shadow maps: what each light sees first, drawn by the scene's own
//! rasteriser, and asked at every lit point.

use serde::{Deserialize, Serialize};

use super::super::transform3::IDENTITY;
use super::camera::Projector;
use super::shade::{Throw, V3, dot, point, sub, unit};
use crate::error::PixlError;
use crate::graph::Rect;
use crate::graph::value::{
    CameraValue, DepthOfField, FarPlane, FieldOfView, OrthographicDepth, Projection,
};

/// Whether a scene's lights are blocked.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Shadows {
    /// No light is blocked.
    None,
    /// By every `Opaque` and `Mask` surface; a `Blend` one lets light
    /// through. Ambient light and an environment throw none.
    Maps {
        /// Texels along a map's side, `16..=8192`. A directional light has one
        /// map over the whole scene, a spot one over its cone, a point six.
        size: u32,
        /// World units a surface is lifted off itself before it is asked, at
        /// least 0, on top of a texel's width: more if a surface shadows
        /// itself, less if a shadow leaves its object.
        bias: f64,
        /// Texels the edge is softened over on each side, `0..=16`.
        softness: u32,
    },
}

impl Shadows {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        let Shadows::Maps {
            size,
            bias,
            softness,
        } = *self
        else {
            return Ok(());
        };
        let refuse =
            |leaf: &str, why: &str| Err(PixlError::invalid(&format!("{field}.Maps.{leaf}"), why));
        if !(16..=8192).contains(&size) {
            return refuse("size", "must be in 16..=8192");
        }
        if !(bias.is_finite() && bias >= 0.0) {
            return refuse("bias", "must be finite and at least 0");
        }
        if softness > 16 {
            return refuse("softness", "must be in 0..=16");
        }
        Ok(())
    }
}

/// One light's maps.
pub(crate) struct Shadow {
    pub views: Vec<ShadowView>,
    pub size: u32,
    pub bias: f64,
    pub softness: u32,
}

/// The nearest depth over a square of texels, from one side of a light.
pub(crate) struct ShadowView {
    pub projector: Projector,
    /// Infinite where nothing is.
    pub depth: Vec<f32>,
}

/// A camera at `at` looking along `axis`, over `size × size` texels.
fn looking(at: V3, axis: V3, projection: Projection, size: u32) -> CameraValue {
    let back = axis.map(|c| -c);
    let cross = |a: V3, b: V3| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let up = if back[1].abs() < 0.99 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let right = unit(cross(up, back));
    let up = cross(back, right);
    let mut world = IDENTITY;
    for (row, axis) in world
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip([right, up, back, at])
    {
        row[..3].copy_from_slice(&axis);
    }
    CameraValue {
        world,
        projection,
        depth_of_field: DepthOfField::Off,
        frame: Rect::new(0, 0, size, size),
    }
}

/// The cameras a light's maps are drawn through. `ball` holds the scene.
pub(crate) fn cameras(throw: &Throw, (centre, radius): (V3, f64), size: u32) -> Vec<CameraValue> {
    let through = |degrees: f64| Projection::Perspective {
        field_of_view: FieldOfView::VerticalDegrees { degrees },
        near: radius.max(1e-9) * 1e-4,
        far: FarPlane::Infinite,
    };
    match *throw {
        Throw::Along(axis) => {
            let flat = Projection::Orthographic {
                height: 2.0 * radius.max(1e-9),
                depth: OrthographicDepth::Unclipped,
            };
            vec![looking(centre, axis, flat, size)]
        }
        // A cone too wide for one square of sight is seen all round.
        Throw::Cone {
            at,
            axis,
            half_angle,
        } if half_angle <= 60.0 => {
            vec![looking(
                at,
                axis,
                through((2.0 * half_angle).max(0.1)),
                size,
            )]
        }
        Throw::Cone { at, .. } | Throw::Round(at) => {
            let mut all = Vec::with_capacity(6);
            for c in 0..3 {
                for way in [1.0, -1.0] {
                    let mut axis = [0.0; 3];
                    axis[c] = way;
                    // A little past a right angle, so the edges overlap.
                    all.push(looking(at, axis, through(90.5), size));
                }
            }
            all
        }
    }
}

/// The words of [`view_words`].
const VIEW_WORDS: usize = 17;

/// A map's view as `ops/scene.wgsl` reads it, from points relative to
/// `origin`: the three rows of the way there, the pixels a unit, the centre,
/// the nearest depth and whether it is in perspective.
pub(crate) fn view_words(p: &Projector, origin: V3) -> [u32; VIEW_WORDS] {
    let m = &p.view;
    let start = point(m, origin);
    let mut words = [0; VIEW_WORDS];
    let rows = (0..3).flat_map(|r| [m[r], m[4 + r], m[8 + r], start[r]]);
    let rest = [p.k, p.centre[0], p.centre[1], p.near];
    for (w, v) in words.iter_mut().zip(rows.chain(rest)) {
        // The device's comparisons see no infinity.
        *w = (v as f32).clamp(f32::MIN, f32::MAX).to_bits();
    }
    words[VIEW_WORDS - 1] = u32::from(p.perspective);
    words
}

impl Shadow {
    /// How much of the light reaches the surface at `at` facing `normal`.
    pub(crate) fn open(&self, at: V3, normal: V3) -> f64 {
        let size = f64::from(self.size);
        for view in &self.views {
            let p = &view.projector;
            let seen = |at: V3| p.project(point(&p.view, at));
            let (_, _, depth) = seen(at);
            if !(depth.is_finite() && depth >= p.near) {
                continue;
            }
            let texel = if p.perspective {
                depth / p.k
            } else {
                1.0 / p.k
            };
            let lift = self.bias + texel * f64::from(1 + self.softness);
            let ([x, y], _, depth) = seen([0, 1, 2].map(|c| at[c] + normal[c] * lift));
            if !((0.0..size).contains(&x) && (0.0..size).contains(&y)) {
                continue;
            }
            let r = i64::from(self.softness);
            let (mut clear, mut asked) = (0u32, 0u32);
            for j in -r..=r {
                for i in -r..=r {
                    let (u, v) = (x as i64 + i, y as i64 + j);
                    let inside = (0..i64::from(self.size)).contains(&u)
                        && (0..i64::from(self.size)).contains(&v);
                    asked += 1;
                    let first = if inside {
                        view.depth[(v * i64::from(self.size) + u) as usize]
                    } else {
                        f32::INFINITY
                    };
                    clear += u32::from(f64::from(first) >= depth);
                }
            }
            return f64::from(clear) / f64::from(asked);
        }
        // No map looks there: nothing drawn is between.
        1.0
    }
}

/// The ball round `points`, from their box.
pub(crate) fn ball(points: impl Iterator<Item = V3>) -> (V3, f64) {
    let (mut low, mut high) = ([f64::MAX; 3], [f64::MIN; 3]);
    for p in points {
        for c in 0..3 {
            low[c] = low[c].min(p[c]);
            high[c] = high[c].max(p[c]);
        }
    }
    if low[0] > high[0] {
        return ([0.0; 3], 0.0);
    }
    let centre = [0, 1, 2].map(|c| 0.5 * (low[c] + high[c]));
    let out = sub(high, centre);
    (centre, dot(out, out).sqrt())
}
