//! `Particles`: points born at an emitter, pushed by forces, stopped by
//! colliders and gone at the end of their lives → a Scene of small solids or
//! of pictures facing the camera.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::super::scene::primitives::Primitive;
use super::super::scene::scene_shadow::ShadowRole;
use super::super::scene::shade::{V3, direction, point, unit};
use super::super::scene::{MaterialSpec, texture_ports};
use super::super::transform3::IDENTITY;
use super::forces::{self, Collider, Force, add, cross, random};
use super::{SimClock, Simulation, Step, finite3, poses, run, within};
use crate::error::PixlError;
use crate::graph::value::{MeshGeometry, SceneContent, SceneNode, SceneValue};
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, RenderSpan, Value, ValueType,
};
use crate::par;
use crate::time::Time;

/// The parts of a life drawn alike: colour and alpha move in this many
/// steps, size smoothly.
const AGES: usize = 32;
/// The most vertices one render's particles may have.
const MAX_VERTICES: usize = 1 << 26;

/// A particle system. Ports: `transform` (optional, a Transform: the
/// emitter's place at every step; a born particle is free of it), `camera`
/// (needed by [`ParticleShape::Billboard`], refused otherwise), and
/// the material's textures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Particles {
    /// When the simulation starts and how it advances.
    pub clock: SimClock,
    /// Keys every random number: the same seed, the same particles.
    pub seed: u32,
    /// Where particles are born and how they leave.
    pub emitter: Emitter,
    /// What pushes them.
    pub forces: Vec<Force>,
    /// What they cannot pass through.
    pub colliders: Vec<Collider>,
    /// The most alive at once, `1..=1000000`; a birth past it does not
    /// happen, and the node's report counts them.
    pub max_particles: u32,
    /// What each particle is drawn as.
    pub shape: ParticleShape,
    /// Its size, colour and alpha are multiplied by `life`'s.
    pub material: MaterialSpec,
    /// How size, colour and alpha change from birth to death.
    pub life: Life,
}

/// Where particles are born and how they leave.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Emitter {
    /// The region particles are born in.
    pub shape: EmitterShape,
    /// Born at the clock's start, all at once.
    pub burst: u32,
    /// Born a second after that, `0..=1e7`.
    pub rate: f64,
    /// Half the angle of the cone round the emitter's +Y they leave in,
    /// `0..=180` degrees: 0 is a jet, 180 every way.
    pub spread_degrees: f64,
    /// Units a second, from the first to the second, evenly.
    pub speed: [f64; 2],
    /// Seconds, the same way; the first above 0.
    pub lifetime: [f64; 2],
}

/// A shape round the emitter's origin, filled evenly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum EmitterShape {
    /// Every particle at the emitter's origin.
    Point,
    /// Anywhere inside a ball.
    Ball {
        /// In scene units, at least 0.
        radius: f64,
    },
    /// Anywhere inside a box.
    Box {
        /// Edge lengths along x, y and z, in scene units.
        size: [f64; 3],
    },
    /// Flat, facing +Y.
    Disc {
        /// In scene units, at least 0.
        radius: f64,
    },
}

/// What a particle looks like at size 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ParticleShape {
    /// A small mesh, upright.
    Solid {
        /// The mesh, at size 1.
        geometry: Primitive,
    },
    /// A 1 × 1 square facing the camera, the whole texture on it.
    Billboard,
}

/// From birth to death, by a line.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Life {
    /// The shape's scale, at least 0; also twice the distance a particle
    /// keeps from a collider.
    pub size: [f64; 2],
    /// Multiplies the material's base colour, at least 0.
    pub colour: [[f32; 3]; 2],
    /// Multiplies its alpha, `0..=1`; seen when the material blends.
    pub alpha: [f32; 2],
}

const TRANSFORM: usize = 0;
const CAMERA: usize = 1;
const TEXTURE: usize = 2;

#[derive(Debug, Clone, Copy)]
struct Particle {
    p: V3,
    v: V3,
    age: f64,
    lifetime: f64,
}

impl Particle {
    /// How much of its life is over, `0..1`.
    fn over(&self) -> f64 {
        self.age / self.lifetime
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Swarm {
    alive: Vec<Particle>,
    /// Born so far: the next one's number.
    born: u64,
    /// Not born for want of room.
    missed: u64,
}

fn between(range: [f64; 2], t: f64) -> f64 {
    range[0] + (range[1] - range[0]) * t
}

impl Particles {
    /// Particle `id`, born at `pose`.
    fn birth(&self, id: u64, pose: &[f64; 16]) -> Particle {
        let r = |draw: u64| random(self.seed, id, draw);
        let e = &self.emitter;
        let turn = std::f64::consts::TAU * r(0);
        // Evenly over a ball's directions: the height is even.
        let up = 2.0 * r(1) - 1.0;
        let flat = (1.0 - up * up).max(0.0).sqrt();
        let at = match e.shape {
            EmitterShape::Point => [0.0; 3],
            EmitterShape::Ball { radius } => {
                let d = radius * r(2).cbrt();
                [d * flat * turn.cos(), d * up, d * flat * turn.sin()]
            }
            EmitterShape::Box { size } => [
                size[0] * (r(0) - 0.5),
                size[1] * (r(1) - 0.5),
                size[2] * (r(2) - 0.5),
            ],
            EmitterShape::Disc { radius } => {
                let d = radius * r(2).sqrt();
                [d * turn.cos(), 0.0, d * turn.sin()]
            }
        };
        let widest = e.spread_degrees.to_radians().cos();
        let y = 1.0 - (1.0 - widest) * r(3);
        let side = (1.0 - y * y).max(0.0).sqrt();
        let round = std::f64::consts::TAU * r(4);
        let way = [side * round.cos(), y, side * round.sin()];
        let speed = between(e.speed, r(5));
        Particle {
            p: point(pose, at),
            v: unit(direction(pose, way)).map(|c| c * speed),
            age: 0.0,
            lifetime: between(e.lifetime, r(6)),
        }
    }

    fn give_birth(&self, swarm: &mut Swarm, count: u64, pose: &[f64; 16]) {
        // Only the births there is room for are made: `count` has no bound,
        // as a step has none.
        let room = (self.max_particles as usize).saturating_sub(swarm.alive.len());
        let made = count.min(room as u64);
        for k in 0..made {
            let id = swarm.born.saturating_add(k);
            swarm.alive.push(self.birth(id, pose));
        }
        swarm.born = swarm.born.saturating_add(count);
        swarm.missed = swarm.missed.saturating_add(count - made);
    }

    /// One mesh of every particle in part `age` of its life, `shape` at each.
    fn mesh(&self, swarm: &Swarm, age: usize, shape: &MeshGeometry) -> MeshGeometry {
        let mut out = MeshGeometry {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            second_uvs: Vec::new(),
            indices: Vec::new(),
            skin: Vec::new(),
            targets: Vec::new(),
        };
        for p in swarm.alive.iter().filter(|p| age_of(p) == age) {
            let size = between(self.life.size, p.over());
            let first = out.positions.len() as u32;
            out.positions.extend(
                shape
                    .positions
                    .iter()
                    .map(|q| [0, 1, 2].map(|c| (p.p[c] + f64::from(q[c]) * size) as f32)),
            );
            out.normals.extend_from_slice(&shape.normals);
            out.uvs.extend_from_slice(&shape.uvs);
            out.second_uvs.extend_from_slice(&shape.second_uvs);
            out.indices.extend(shape.indices.iter().map(|i| first + i));
        }
        out
    }
}

fn age_of(p: &Particle) -> usize {
    ((p.over() * AGES as f64) as usize).min(AGES - 1)
}

impl Simulation for Particles {
    type State = Swarm;

    fn first(&self, pose: &[f64; 16]) -> Swarm {
        let mut swarm = Swarm {
            alive: Vec::new(),
            born: 0,
            missed: 0,
        };
        self.give_birth(&mut swarm, u64::from(self.emitter.burst), pose);
        swarm
    }

    fn step(&self, swarm: &mut Swarm, step: &Step) {
        par::for_each_run_min(&mut swarm.alive, 1, 1024, step.threads, |_, run| {
            for q in run {
                let before = q.over();
                q.v = forces::push(&self.forces, q.p, q.v, step.time - step.dt, step.dt);
                q.p = add(q.p, q.v, step.dt);
                let radius = 0.5 * between(self.life.size, before.min(1.0));
                forces::collide(&self.colliders, &mut q.p, &mut q.v, radius);
                q.age += step.dt;
            }
        });
        swarm.alive.retain(|q| q.age < q.lifetime);
        let due = |steps: u64| (self.emitter.rate * step.dt * steps as f64).floor() as u64;
        let count = due(step.number) - due(step.number - 1);
        self.give_birth(swarm, count, &step.pose[1]);
    }

    fn bytes(swarm: &Swarm) -> usize {
        swarm.alive.len() * std::mem::size_of::<Particle>()
    }
}

/// A unit square across the camera's view, facing it.
fn billboard(camera: &[f64; 16]) -> MeshGeometry {
    let (x, y) = (
        unit(direction(camera, [1.0, 0.0, 0.0])),
        unit(direction(camera, [0.0, 1.0, 0.0])),
    );
    let normal = unit(cross(x, y)).map(|c| c as f32);
    let corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)];
    MeshGeometry {
        positions: corners
            .iter()
            .map(|(a, b)| add(x.map(|c| c * a), y, *b).map(|c| c as f32))
            .collect(),
        normals: vec![normal; 4],
        uvs: corners
            .iter()
            .map(|(a, b)| [(a + 0.5) as f32, (0.5 - b) as f32])
            .collect(),
        second_uvs: Vec::new(),
        indices: vec![0, 1, 2, 0, 2, 3],
        skin: Vec::new(),
        targets: Vec::new(),
    }
}

impl Op for Particles {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("transform", ValueType::Transform, Arity::Optional),
            PortSpec::new("camera", ValueType::Camera, Arity::Optional),
        ]
        .into_iter()
        .chain(texture_ports())
        .collect()
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn validate(&self) -> Result<(), PixlError> {
        const SIZE: std::ops::RangeInclusive<f64> = 0.0..=1e12;
        self.clock.validate("clock")?;
        let e = &self.emitter;
        match e.shape {
            EmitterShape::Point => {}
            EmitterShape::Ball { radius } => within("emitter.shape.Ball.radius", radius, SIZE)?,
            EmitterShape::Disc { radius } => within("emitter.shape.Disc.radius", radius, SIZE)?,
            EmitterShape::Box { size } => {
                finite3("emitter.shape.Box.size", &size)?;
                for (i, s) in size.iter().enumerate() {
                    within(&format!("emitter.shape.Box.size[{i}]"), *s, SIZE)?;
                }
            }
        }
        within("emitter.rate", e.rate, 0.0..=1e7)?;
        within("emitter.spread_degrees", e.spread_degrees, 0.0..=180.0)?;
        for i in 0..2 {
            within(&format!("emitter.speed[{i}]"), e.speed[i], -1e9..=1e9)?;
            within(&format!("emitter.lifetime[{i}]"), e.lifetime[i], 1e-6..=1e9)?;
            within(&format!("life.size[{i}]"), self.life.size[i], SIZE)?;
            within(
                &format!("life.alpha[{i}]"),
                f64::from(self.life.alpha[i]),
                0.0..=1.0,
            )?;
            for (c, v) in self.life.colour[i].iter().enumerate() {
                within(&format!("life.colour[{i}][{c}]"), f64::from(*v), 0.0..=1e6)?;
            }
        }
        within(
            "max_particles",
            f64::from(self.max_particles),
            1.0..=1_000_000.0,
        )?;
        if let ParticleShape::Solid { geometry } = &self.shape {
            geometry.validate("shape.Solid.geometry")?;
        }
        forces::validate(&self.forces, &self.colliders)?;
        self.material.validate("material")
    }

    fn times(&self, at: Time, port: usize, _span: RenderSpan) -> Option<Vec<Time>> {
        if port == TRANSFORM {
            Some(self.clock.times(at))
        } else {
            None
        }
    }

    fn time_varying(&self) -> bool {
        true
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let shape = match (&self.shape, inputs.one(CAMERA)) {
            (ParticleShape::Solid { geometry }, None) => geometry.mesh(),
            (ParticleShape::Billboard, Some(Value::Camera(c))) => billboard(&c.world),
            (ParticleShape::Solid { .. }, Some(_)) => {
                return Err(PixlError::invalid(
                    "shape",
                    "Solid faces no camera; remove the camera edge or state Billboard",
                ));
            }
            (ParticleShape::Billboard, _) => {
                return Err(PixlError::invalid(
                    "shape",
                    "Billboard faces a camera; connect the camera port",
                ));
            }
        };
        let material = self
            .material
            .material(inputs, TEXTURE, &shape.second_uvs, "material")?;
        let swarm = run(
            self,
            "Particles",
            &self.clock,
            &poses(inputs, TRANSFORM),
            cx,
        )?;
        if swarm.alive.len().saturating_mul(shape.positions.len()) > MAX_VERTICES {
            return Err(PixlError::invalid(
                "shape",
                format!(
                    "{} particles of {} vertices are more than {MAX_VERTICES} in all",
                    swarm.alive.len(),
                    shape.positions.len()
                ),
            ));
        }
        let mut scene = SceneValue {
            materials: Vec::new(),
            nodes: Vec::new(),
        };
        for age in 0..AGES {
            cx.cancel.check(&cx.field)?;
            let mesh = self.mesh(&swarm, age, &shape);
            if mesh.indices.is_empty() {
                continue;
            }
            mesh.check(&cx.field)
                .map_err(|e| PixlError::invariant(&cx.field, e))?;
            let t = (age as f32 + 0.5) / AGES as f32;
            let mut m = material.clone();
            let [from, to] = self.life.colour;
            for c in 0..3 {
                m.base_colour[c] *= from[c] + (to[c] - from[c]) * t;
            }
            m.alpha *= self.life.alpha[0] + (self.life.alpha[1] - self.life.alpha[0]) * t;
            scene.nodes.push(SceneNode {
                shadow: ShadowRole::AS_MATERIAL,
                world: IDENTITY,
                content: SceneContent::Mesh {
                    geometry: Arc::new(mesh),
                    material: scene.materials.len(),
                },
            });
            scene.materials.push(m);
        }
        cx.detail = Some(match swarm.missed {
            0 => format!("{} particles", swarm.alive.len()),
            n => format!(
                "{} particles; {n} births past max_particles did not happen",
                swarm.alive.len()
            ),
        });
        Ok(Value::Scene(Arc::new(scene)))
    }
}
