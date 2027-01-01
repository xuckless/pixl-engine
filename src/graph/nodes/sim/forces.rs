//! What pushes a point about, and what it runs into: shared by `Particles`
//! and `Cloth`. World space, in the scene's units and seconds.

use serde::{Deserialize, Serialize};

use super::super::scene::shade::{V3, dot, sub, unit};
use super::{finite3, within};
use crate::error::PixlError;
use crate::expr::mix;

/// The farthest a stated place, and the most a stated vector, may be: past
/// these a mesh's `f32` numbers overflow within a run.
const PLACE: std::ops::RangeInclusive<f64> = -1e12..=1e12;
const STRONG: std::ops::RangeInclusive<f64> = -1e9..=1e9;

/// Added to a point's velocity over a step, in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Force {
    /// The same everywhere: `[0, −9.81, 0]` is the Earth's, in metres.
    Gravity {
        /// Units per second squared along x, y and z.
        acceleration: [f64; 3],
    },
    /// Air moving at `velocity`: a point nears it by `drag` of the
    /// difference a second (`0..=1000`). A still wind is plain drag.
    Wind {
        /// The air's velocity, units per second.
        velocity: [f64; 3],
        /// How fast a point takes on that velocity, per second, `0..=1000`.
        drag: f64,
    },
    /// Toward `at` (away from it below 0): `strength` at the point itself,
    /// a half at `radius`.
    Attract {
        /// The point pulled to.
        at: [f64; 3],
        /// Acceleration at the point itself, units per second squared; negative pushes.
        strength: f64,
        /// The distance at which the pull is half, above 0.
        radius: f64,
    },
    /// Round the line through `at` along `axis`: `strength` near it, a half
    /// at `radius`.
    Vortex {
        /// A point on the line turned round.
        at: [f64; 3],
        /// The line's direction; it must have a length.
        axis: [f64; 3],
        /// Acceleration near the line, units per second squared; negative turns the other way.
        strength: f64,
        /// The distance from the line at which it is half, above 0.
        radius: f64,
    },
    /// Smooth noise in space and time: up to `strength` along each axis,
    /// changing over about `scale` units and `seconds`.
    Turbulence {
        /// The most acceleration along each axis, units per second squared.
        strength: f64,
        /// The size of a swirl of the noise, in scene units, above 0.
        scale: f64,
        /// The time over which the noise changes, in seconds, above 0.
        seconds: f64,
        /// Keys the noise; the same seed gives the same noise.
        seed: u32,
    },
}

/// Something solid that does not move.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Collider {
    /// Where the solid is.
    pub shape: ColliderShape,
    /// How much of the speed into it comes back, `0..=1`.
    pub bounce: f64,
    /// How much of the speed along it is lost at a touch, `0..=1`.
    pub friction: f64,
}

/// The shape of a collider, in scene units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ColliderShape {
    /// Everything behind the plane through `point` facing `normal`.
    Plane {
        /// A point on the plane.
        point: [f64; 3],
        /// The side that is open; it must have a length.
        normal: [f64; 3],
    },
    /// A solid ball.
    Ball {
        /// The ball's centre.
        centre: [f64; 3],
        /// In scene units, at least 0.
        radius: f64,
    },
    /// Everything outside a ball: a round room.
    Room {
        /// The room's centre.
        centre: [f64; 3],
        /// In scene units, at least 0.
        radius: f64,
    },
}

pub(super) fn add(a: V3, b: V3, by: f64) -> V3 {
    [0, 1, 2].map(|c| a[c] + b[c] * by)
}

pub(super) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The keyed random number `draw` of thing `id`, `0..1`.
pub(super) fn random(seed: u32, id: u64, draw: u64) -> f64 {
    (mix(&[u64::from(seed), id, draw]) >> 11) as f64 / (1u64 << 53) as f64
}

/// Value noise over four coordinates, `−1..=1`.
fn noise(seed: u32, channel: u64, at: [f64; 4]) -> f64 {
    let cell = at.map(f64::floor);
    let part = [0, 1, 2, 3].map(|i| {
        let t = at[i] - cell[i];
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    });
    let mut sum = 0.0;
    for corner in 0..16u32 {
        let mut weight = 1.0;
        let mut key = [u64::from(seed), channel, 0, 0, 0, 0];
        for i in 0..4 {
            let up = corner >> i & 1;
            weight *= if up == 1 { part[i] } else { 1.0 - part[i] };
            key[i + 2] = (cell[i] as i64 + i64::from(up)) as u64;
        }
        let v = (mix(&key) >> 11) as f64 / (1u64 << 53) as f64;
        sum += weight * (2.0 * v - 1.0);
    }
    sum
}

impl Force {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        let f = |leaf: &str| format!("{field}.{leaf}");
        const LONG: std::ops::RangeInclusive<f64> = 1e-9..=1e12;
        match self {
            Force::Gravity { acceleration } => {
                within3(&f("Gravity.acceleration"), acceleration, STRONG)
            }
            Force::Wind { velocity, drag } => {
                within3(&f("Wind.velocity"), velocity, STRONG)?;
                within(&f("Wind.drag"), *drag, 0.0..=1000.0)
            }
            Force::Attract {
                at,
                strength,
                radius,
            } => {
                within3(&f("Attract.at"), at, PLACE)?;
                within(&f("Attract.strength"), *strength, STRONG)?;
                within(&f("Attract.radius"), *radius, LONG)
            }
            Force::Vortex {
                at,
                axis,
                strength,
                radius,
            } => {
                within3(&f("Vortex.at"), at, PLACE)?;
                has_length(&f("Vortex.axis"), axis)?;
                within(&f("Vortex.strength"), *strength, STRONG)?;
                within(&f("Vortex.radius"), *radius, LONG)
            }
            Force::Turbulence {
                strength,
                scale,
                seconds,
                seed: _,
            } => {
                within(&f("Turbulence.strength"), *strength, STRONG)?;
                within(&f("Turbulence.scale"), *scale, LONG)?;
                within(&f("Turbulence.seconds"), *seconds, LONG)
            }
        }
    }

    /// The velocity of a point at `p` moving at `v`, `dt` later.
    fn act(&self, p: V3, v: V3, time: f64, dt: f64) -> V3 {
        match self {
            Force::Gravity { acceleration } => add(v, *acceleration, dt),
            Force::Wind { velocity, drag } => {
                // Exact for a constant wind, so no drag overshoots.
                let kept = (-drag * dt).exp();
                [0, 1, 2].map(|c| velocity[c] + (v[c] - velocity[c]) * kept)
            }
            Force::Attract {
                at,
                strength,
                radius,
            } => {
                let to = sub(*at, p);
                let near = strength / (1.0 + dot(to, to) / (radius * radius));
                add(v, unit(to), near * dt)
            }
            Force::Vortex {
                at,
                axis,
                strength,
                radius,
            } => {
                let axis = unit(*axis);
                let out = sub(p, *at);
                let out = add(out, axis, -dot(out, axis));
                let near = strength / (1.0 + dot(out, out) / (radius * radius));
                add(v, unit(cross(axis, out)), near * dt)
            }
            Force::Turbulence {
                strength,
                scale,
                seconds,
                seed,
            } => {
                let at = [p[0] / scale, p[1] / scale, p[2] / scale, time / seconds];
                let push = [0, 1, 2].map(|c| noise(*seed, c, at));
                add(v, push, strength * dt)
            }
        }
    }
}

/// [`within`] on each of a vector's numbers.
fn within3(
    field: &str,
    v: &[f64; 3],
    range: std::ops::RangeInclusive<f64>,
) -> Result<(), PixlError> {
    v.iter()
        .enumerate()
        .try_for_each(|(i, c)| within(&format!("{field}[{i}]"), *c, range.clone()))
}

fn has_length(field: &str, v: &[f64; 3]) -> Result<(), PixlError> {
    finite3(field, v)?;
    if dot(*v, *v) > 0.0 {
        return Ok(());
    }
    Err(PixlError::invalid(field, "must have a length"))
}

impl Collider {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        match &self.shape {
            ColliderShape::Plane { point, normal } => {
                within3(&format!("{field}.shape.Plane.point"), point, PLACE)?;
                has_length(&format!("{field}.shape.Plane.normal"), normal)?;
            }
            ColliderShape::Ball { centre, radius } => {
                within3(&format!("{field}.shape.Ball.centre"), centre, PLACE)?;
                within(&format!("{field}.shape.Ball.radius"), *radius, 0.0..=1e12)?;
            }
            ColliderShape::Room { centre, radius } => {
                within3(&format!("{field}.shape.Room.centre"), centre, PLACE)?;
                within(&format!("{field}.shape.Room.radius"), *radius, 0.0..=1e12)?;
            }
        }
        within(&format!("{field}.bounce"), self.bounce, 0.0..=1.0)?;
        within(&format!("{field}.friction"), self.friction, 0.0..=1.0)
    }

    /// The way out at `p` and how far `p` is outside (negative inside).
    fn outside(&self, p: V3) -> (V3, f64) {
        let round = |centre: V3, radius: f64| {
            let out = sub(p, centre);
            let d = dot(out, out).sqrt();
            // The exact centre goes up.
            let way = if d > 0.0 { unit(out) } else { [0.0, 1.0, 0.0] };
            (way, d - radius)
        };
        match self.shape {
            ColliderShape::Plane { point, normal } => {
                let n = unit(normal);
                (n, dot(sub(p, point), n))
            }
            ColliderShape::Ball { centre, radius } => round(centre, radius),
            ColliderShape::Room { centre, radius } => {
                let (way, d) = round(centre, radius);
                (way.map(|c| -c), -d)
            }
        }
    }

    /// Move a point of radius `size` out of the collider.
    fn touch(&self, p: &mut V3, v: &mut V3, size: f64) {
        let (n, d) = self.outside(*p);
        if d >= size {
            return;
        }
        *p = add(*p, n, size - d);
        let into = dot(*v, n);
        if into < 0.0 {
            let along = add(*v, n, -into);
            *v = add(
                along.map(|c| c * (1.0 - self.friction)),
                n,
                -into * self.bounce,
            );
        }
    }
}

pub(super) fn validate(forces: &[Force], colliders: &[Collider]) -> Result<(), PixlError> {
    for (i, f) in forces.iter().enumerate() {
        f.validate(&format!("forces[{i}]"))?;
    }
    for (i, c) in colliders.iter().enumerate() {
        c.validate(&format!("colliders[{i}]"))?;
    }
    Ok(())
}

/// `v` after every force.
pub(super) fn push(forces: &[Force], p: V3, v: V3, time: f64, dt: f64) -> V3 {
    forces.iter().fold(v, |v, f| f.act(p, v, time, dt))
}

/// A point of radius `size` out of every collider.
pub(super) fn collide(colliders: &[Collider], p: &mut V3, v: &mut V3, size: f64) {
    for c in colliders {
        c.touch(p, v, size);
    }
}
