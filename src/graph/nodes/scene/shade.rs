//! glTF 2.0's metallic-roughness BRDF (the specification's appendix B):
//! Lambert diffuse plus GGX specular with Smith height-correlated
//! visibility and Schlick's Fresnel, per light. A light's radiance in cd/m²
//! is divided by 203 (1.0 = SDR white, `crate::color::master::WHITE_NITS`).

use super::super::transform3::{IDENTITY, inv_affine};
use super::environment::{Environment, split_sum};
use super::scene_environment::EnvironmentBackground;
use super::shadow::Shadow;
use crate::graph::value::{LightKind, LightRange, SceneContent, SceneValue};

/// SDR white in cd/m²: what 1.0 means.
const WHITE: f64 = 203.0;

/// The floor under GGX's `α = roughness²` (a perfect mirror's
/// distribution is a spike no sampled pixel can show).
const ALPHA_FLOOR: f64 = 1e-3;

pub(crate) type V3 = [f64; 3];

pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `a` at unit length (`a` itself when it has none).
pub(crate) fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l > 0.0 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        a
    }
}

/// `m · (p, 1)` for a column-major affine 4×4.
pub(crate) fn point(m: &[f64; 16], p: V3) -> V3 {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

/// `m · (d, 0)`.
pub(crate) fn direction(m: &[f64; 16], d: V3) -> V3 {
    [
        m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
        m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
        m[2] * d[0] + m[6] * d[1] + m[10] * d[2],
    ]
}

/// An environment round a scene.
pub(crate) struct Around<'a> {
    pub light: &'a Environment,
    /// The way back from the world into its frame.
    pub into: [f64; 16],
    pub background: EnvironmentBackground,
}

impl Around<'_> {
    /// The world way `d` in the environment's frame, unit.
    pub(crate) fn turned(&self, d: V3) -> V3 {
        unit(direction(&self.into, d))
    }
}

/// Everything that lights a scene.
pub(crate) struct Lighting<'a> {
    pub lights: Vec<WorldLight>,
    /// One a light: what hides it, where that was asked for.
    pub shadows: Vec<Option<Shadow>>,
    /// Each environment.
    pub around: Vec<Around<'a>>,
}

impl<'a> Lighting<'a> {
    /// The scene's lights, nothing in their way.
    pub(crate) fn of(scene: &'a SceneValue) -> Lighting<'a> {
        let lights = world_lights(scene);
        Lighting {
            shadows: lights.iter().map(|_| None).collect(),
            lights,
            around: scene
                .nodes
                .iter()
                .filter_map(|n| match &n.content {
                    SceneContent::Environment { light, background } => Some(Around {
                        light: light.as_ref(),
                        into: inv_affine(&n.world).unwrap_or(IDENTITY),
                        background: *background,
                    }),
                    SceneContent::Mesh { .. }
                    | SceneContent::ImagePlane(_)
                    | SceneContent::Light(_) => None,
                })
                .collect(),
        }
    }
}

/// How a light throws its shadow: from where, and through which openings.
#[derive(Debug)]
pub(crate) enum Throw {
    /// Along `axis`, from infinity.
    Along(V3),
    /// From `at` round `axis`, `half_angle` degrees each way.
    Cone { at: V3, axis: V3, half_angle: f64 },
    /// From `at`, every way.
    Round(V3),
}

/// A light where the world has it, in cd/m²-ready numbers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WorldLight {
    colour: V3,
    kind: WorldLightKind,
}

#[derive(Debug, Clone, Copy)]
enum WorldLightKind {
    /// `to_light` unit; `e` lux.
    Directional {
        to_light: V3,
        e: f64,
    },
    Point {
        at: V3,
        i: f64,
        range: LightRange,
    },
    /// `axis` the unit direction it shines; the cone as glTF's scale and
    /// offset on the cosine.
    Spot {
        at: V3,
        axis: V3,
        i: f64,
        range: LightRange,
        scale: f64,
        offset: f64,
    },
    /// `l` cd/m² from everywhere.
    Ambient {
        l: f64,
    },
}

/// Every light of `scene`, in the world.
pub(crate) fn world_lights(scene: &SceneValue) -> Vec<WorldLight> {
    scene
        .nodes
        .iter()
        .filter_map(|n| match &n.content {
            SceneContent::Light(l) => Some((n.world, *l)),
            SceneContent::Mesh { .. }
            | SceneContent::ImagePlane(_)
            | SceneContent::Environment { .. } => None,
        })
        .map(|(w, l)| {
            let at = point(&w, [0.0; 3]);
            let axis = unit(direction(&w, [0.0, 0.0, -1.0]));
            let kind = match l.kind {
                LightKind::Directional { illuminance_lux } => WorldLightKind::Directional {
                    to_light: [-axis[0], -axis[1], -axis[2]],
                    e: f64::from(illuminance_lux),
                },
                LightKind::Point {
                    intensity_candela,
                    range,
                } => WorldLightKind::Point {
                    at,
                    i: f64::from(intensity_candela),
                    range,
                },
                LightKind::Spot {
                    intensity_candela,
                    range,
                    inner_cone_degrees,
                    outer_cone_degrees,
                } => {
                    let ci = f64::from(inner_cone_degrees).to_radians().cos();
                    let co = f64::from(outer_cone_degrees).to_radians().cos();
                    let scale = 1.0 / (ci - co).max(1e-3);
                    WorldLightKind::Spot {
                        at,
                        axis,
                        i: f64::from(intensity_candela),
                        range,
                        scale,
                        offset: -co * scale,
                    }
                }
                LightKind::Ambient { luminance_nits } => WorldLightKind::Ambient {
                    l: f64::from(luminance_nits),
                },
            };
            WorldLight {
                colour: l.colour.map(f64::from),
                kind,
            }
        })
        .collect()
}

impl WorldLight {
    /// How its shadow is thrown; an ambient light has none.
    pub(crate) fn throw(&self) -> Option<Throw> {
        match self.kind {
            WorldLightKind::Ambient { .. } => None,
            WorldLightKind::Directional { to_light, .. } => {
                Some(Throw::Along(to_light.map(|c| -c)))
            }
            WorldLightKind::Point { at, .. } => Some(Throw::Round(at)),
            WorldLightKind::Spot {
                at,
                axis,
                scale,
                offset,
                ..
            } => {
                let half_angle = (-offset / scale).clamp(-1.0, 1.0).acos().to_degrees();
                Some(Throw::Cone {
                    at,
                    axis,
                    half_angle,
                })
            }
        }
    }
}

impl WorldLight {
    /// The light as `ops/scene.wgsl` reads it, placed relative to `origin`:
    /// its kind, colour, place (or the way to it), axis, strength, window
    /// (0: unbounded), and its cone.
    pub(crate) fn words(&self, origin: V3) -> [u32; 16] {
        let reach = |r: LightRange| match r {
            LightRange::Unbounded => 0.0,
            LightRange::Window { distance } => f64::from(distance),
        };
        let none = [0.0; 3];
        let (kind, at, axis, e, range, cone) = match self.kind {
            WorldLightKind::Ambient { l } => (0, none, none, l, 0.0, [0.0; 2]),
            WorldLightKind::Directional { to_light, e } => (1, to_light, none, e, 0.0, [0.0; 2]),
            WorldLightKind::Point { at, i, range } => {
                (2, sub(at, origin), none, i, reach(range), [0.0; 2])
            }
            WorldLightKind::Spot {
                at,
                axis,
                i,
                range,
                scale,
                offset,
            } => (3, sub(at, origin), axis, i, reach(range), [scale, offset]),
        };
        let mut words = [0; 16];
        words[0] = kind;
        let numbers = [&self.colour[..], &at, &axis, &[e, range], &cone].concat();
        for (w, v) in words[1..].iter_mut().zip(numbers) {
            *w = (v as f32).to_bits();
        }
        words
    }
}

fn window(range: LightRange, d: f64) -> f64 {
    match range {
        LightRange::Unbounded => 1.0,
        LightRange::Window { distance } => {
            let r = d / f64::from(distance);
            (1.0 - r.powi(4)).clamp(0.0, 1.0)
        }
    }
}

/// One point of a surface, ready to light.
pub(crate) struct Surface {
    pub at: V3,
    /// Unit, facing the viewer's side.
    pub normal: V3,
    /// Unit, from the surface toward the eye.
    pub to_eye: V3,
    /// Linear PixlRGB, the texture applied.
    pub base: [f32; 3],
    pub metallic: f64,
    pub roughness: f64,
    pub emissive: [f32; 3],
    /// How much of the light from all round arrives, `0..=1`.
    pub open: f64,
    /// Whether the lights' shadows fall on it.
    pub shadowed: bool,
}

impl Surface {
    /// The cosine to the eye, above 0.
    fn n_v(&self) -> f64 {
        dot(self.normal, self.to_eye).max(1e-4)
    }

    /// The way it mirrors the eye's ray.
    pub(crate) fn off(&self) -> V3 {
        let n_v = self.n_v();
        [0, 1, 2].map(|c| 2.0 * n_v * self.normal[c] - self.to_eye[c])
    }
}

/// The surface's outgoing light in output units (1.0 = SDR white), before
/// the render's exposure. `seen` is what the surface mirrors when it was
/// traced; else it mirrors the environments' blurred maps.
pub(crate) fn shade(s: &Surface, by: &Lighting, seen: Option<V3>) -> [f32; 3] {
    let (metallic, roughness) = (s.metallic, s.roughness);
    let base = s.base.map(f64::from);
    let c_diff = base.map(|b| b * (1.0 - metallic));
    let f0 = base.map(|b| 0.04 + (b - 0.04) * metallic);
    let alpha = (roughness * roughness).max(ALPHA_FLOOR);
    let a2 = alpha * alpha;
    let (n, v) = (s.normal, s.to_eye);
    let n_v = s.n_v();
    let mut out = [0f64; 3];
    for (light, shadow) in by.lights.iter().zip(&by.shadows) {
        let (to_light, e) = match light.kind {
            WorldLightKind::Ambient { l } => {
                for c in 0..3 {
                    out[c] += c_diff[c] * l * light.colour[c] * s.open;
                }
                continue;
            }
            WorldLightKind::Directional { to_light, e } => (to_light, e),
            WorldLightKind::Point { at, i, range } => {
                let d = sub(at, s.at);
                let d2 = dot(d, d).max(1e-12);
                (unit(d), i / d2 * window(range, d2.sqrt()))
            }
            WorldLightKind::Spot {
                at,
                axis,
                i,
                range,
                scale,
                offset,
            } => {
                let d = sub(at, s.at);
                let d2 = dot(d, d).max(1e-12);
                let l = unit(d);
                let cd = -dot(axis, l);
                let cone = (cd * scale + offset).clamp(0.0, 1.0).powi(2);
                (l, i / d2 * window(range, d2.sqrt()) * cone)
            }
        };
        let n_l = dot(n, to_light);
        if n_l <= 0.0 || e <= 0.0 {
            continue;
        }
        let e = match shadow {
            Some(shadow) if s.shadowed => e * shadow.open(s.at, n),
            Some(_) | None => e,
        };
        if e <= 0.0 {
            continue;
        }
        let h = unit([to_light[0] + v[0], to_light[1] + v[1], to_light[2] + v[2]]);
        let n_h = dot(n, h).max(0.0);
        let v_h = dot(v, h).max(0.0);
        let d = a2 / (std::f64::consts::PI * (n_h * n_h * (a2 - 1.0) + 1.0).powi(2));
        let vis = 0.5
            / (n_l * (n_v * n_v * (1.0 - a2) + a2).sqrt()
                + n_v * (n_l * n_l * (1.0 - a2) + a2).sqrt());
        let schlick = (1.0 - v_h).powi(5);
        for c in 0..3 {
            let f = f0[c] + (1.0 - f0[c]) * schlick;
            let brdf = (1.0 - f) * c_diff[c] / std::f64::consts::PI + f * d * vis;
            out[c] += brdf * e * n_l * light.colour[c];
        }
    }
    let mut lit = [0, 1, 2].map(|c| (out[c] / WHITE) as f32 + s.emissive[c]);
    let (scale, offset) = split_sum(n_v, roughness);
    let mirrored = f0.map(|f| f * scale + offset);
    for around in &by.around {
        let diffuse = around.light.diffuse(around.turned(n));
        let back = match seen {
            Some(_) => [0.0; 3],
            None => around.light.mirror(around.turned(s.off()), roughness),
        };
        for c in 0..3 {
            lit[c] += ((c_diff[c] * diffuse[c] + mirrored[c] * back[c]) * s.open) as f32;
        }
    }
    if let Some(seen) = seen {
        for c in 0..3 {
            lit[c] += (mirrored[c] * seen[c] * s.open) as f32;
        }
    }
    lit
}
