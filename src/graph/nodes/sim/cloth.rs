//! `Cloth`: a hanging, blown or falling sheet → a Scene of one mesh.
//!
//! Points on a grid joined by distances they must keep, solved by extended
//! position-based dynamics (Macklin, Müller and Chentanez 2016, "XPBD") in
//! small steps (Macklin et al. 2019): each step is cut into `substeps` with
//! one pass over the constraints, in a fixed order. The sheet does not
//! collide with itself.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::super::scene::shade::{V3, dot, point, sub, unit};
use super::super::scene::{MaterialSpec, one_node, texture_ports};
use super::super::transform3::IDENTITY;
use super::forces::{self, Collider, Force, add, cross};
use super::{SimClock, Simulation, Step, poses, run, within};
use crate::error::PixlError;
use crate::graph::value::{MeshGeometry, SceneContent};
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, RenderSpan, Value, ValueType,
};
use crate::par;
use crate::time::Time;

/// A sheet, flat in the XY plane round the origin at rest, its top along +Y.
/// Ports: `transform` (optional, a Transform: where it starts, and at every
/// step where its pins are), and the material's textures (their top is the
/// sheet's).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Cloth {
    /// When the simulation starts and how it advances.
    pub clock: SimClock,
    /// Its width and height at rest, above 0.
    pub size: [f64; 2],
    /// Points across and down, `2..=1024` each.
    pub points: [u32; 2],
    /// Mass of a unit of area, above 0.
    pub density: f64,
    /// Which points are held.
    pub pins: Pins,
    /// How much a thread gives, in length per force: 0 does not stretch.
    pub stretch_compliance: f64,
    /// How easily it folds, the same way: 0 is as stiff as the grid allows.
    pub bend_compliance: f64,
    /// Parts of a step, `1..=256`: more is stiffer and slower.
    pub substeps: u32,
    /// How far it stays from a collider, at least 0.
    pub thickness: f64,
    /// What pushes the sheet.
    pub forces: Vec<Force>,
    /// What it cannot pass through.
    pub colliders: Vec<Collider>,
    /// What the sheet's surface is made of.
    pub material: MaterialSpec,
}

/// The points that stay where the `transform` port carries them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Pins {
    /// No point is held.
    Free,
    /// The two top corners.
    TopCorners,
    /// Every point of the top row.
    TopEdge,
    /// Stated points, `[column, row]` from the top left.
    Points(Vec<[u32; 2]>),
}

const TRANSFORM: usize = 0;
const TEXTURE: usize = 1;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Knot {
    p: V3,
    v: V3,
    pinned: bool,
}

impl Cloth {
    fn at(&self, x: usize, y: usize) -> usize {
        y * self.points[0] as usize + x
    }

    /// Point `i` at rest.
    fn rest(&self, i: usize) -> V3 {
        let (w, h) = (self.points[0] as usize, self.points[1] as usize);
        let (x, y) = ((i % w) as f64, (i / w) as f64);
        [
            self.size[0] * (x / (w - 1) as f64 - 0.5),
            self.size[1] * (0.5 - y / (h - 1) as f64),
            0.0,
        ]
    }

    fn is_pinned(&self, x: u32, y: u32) -> bool {
        match &self.pins {
            Pins::Free => false,
            Pins::TopCorners => y == 0 && (x == 0 || x == self.points[0] - 1),
            Pins::TopEdge => y == 0,
            Pins::Points(points) => points.contains(&[x, y]),
        }
    }

    /// One point's mass.
    fn mass(&self) -> f64 {
        self.density * self.size[0] * self.size[1]
            / (f64::from(self.points[0]) * f64::from(self.points[1]))
    }

    /// Pull every pair of points `(dx, dy)` apart on the grid toward their
    /// distance at rest. `give` is the compliance over the substep squared.
    fn hold(&self, knots: &mut [Knot], (dx, dy): (i64, i64), give: f64) {
        let (w, h) = (i64::from(self.points[0]), i64::from(self.points[1]));
        let d = sub(
            self.rest(self.at(dx.unsigned_abs() as usize, dy as usize)),
            self.rest(0),
        );
        let rest = dot(d, d).sqrt();
        let light = 1.0 / self.mass();
        for y in 0..h - dy {
            for x in (-dx).max(0)..(w - dx).min(w) {
                let a = self.at(x as usize, y as usize);
                let b = self.at((x + dx) as usize, (y + dy) as usize);
                let (ka, kb) = (knots[a], knots[b]);
                let free = |k: Knot| if k.pinned { 0.0 } else { light };
                let (wa, wb) = (free(ka), free(kb));
                let apart = sub(kb.p, ka.p);
                let length = dot(apart, apart).sqrt();
                if wa + wb == 0.0 || length == 0.0 {
                    continue;
                }
                let pull = (length - rest) / (wa + wb + give) / length;
                knots[a].p = add(ka.p, apart, pull * wa);
                knots[b].p = add(kb.p, apart, -pull * wb);
            }
        }
    }

    fn mesh(&self, knots: &[Knot]) -> MeshGeometry {
        let (w, h) = (self.points[0] as usize, self.points[1] as usize);
        let mut indices = Vec::with_capacity((w - 1) * (h - 1) * 6);
        for y in 0..h - 1 {
            for x in 0..w - 1 {
                let (a, b) = (self.at(x, y) as u32, self.at(x + 1, y) as u32);
                let (c, d) = (self.at(x, y + 1) as u32, self.at(x + 1, y + 1) as u32);
                indices.extend([a, c, d, a, d, b]);
            }
        }
        // A point's normal is its triangles', by area.
        let mut normals = vec![[0.0f64; 3]; knots.len()];
        for t in indices.as_chunks::<3>().0 {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| knots[i as usize].p);
            let n = cross(sub(b, a), sub(c, a));
            for i in t {
                normals[*i as usize] = add(normals[*i as usize], n, 1.0);
            }
        }
        MeshGeometry {
            positions: knots.iter().map(|k| k.p.map(|c| c as f32)).collect(),
            normals: normals.iter().map(|n| unit(*n).map(|c| c as f32)).collect(),
            uvs: (0..knots.len())
                .map(|i| {
                    [
                        (i % w) as f32 / (w - 1) as f32,
                        (i / w) as f32 / (h - 1) as f32,
                    ]
                })
                .collect(),
            second_uvs: Vec::new(),
            indices,
            skin: Vec::new(),
            targets: Vec::new(),
        }
    }
}

impl Simulation for Cloth {
    type State = Vec<Knot>;

    fn first(&self, pose: &[f64; 16]) -> Vec<Knot> {
        let w = self.points[0] as usize;
        (0..w * self.points[1] as usize)
            .map(|i| Knot {
                p: point(pose, self.rest(i)),
                v: [0.0; 3],
                pinned: self.is_pinned((i % w) as u32, (i / w) as u32),
            })
            .collect()
    }

    fn step(&self, knots: &mut Vec<Knot>, step: &Step) {
        // Threads along the grid, across it, and two apart.
        const STRETCH: [(i64, i64); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];
        const BEND: [(i64, i64); 2] = [(2, 0), (0, 2)];
        let parts = f64::from(self.substeps);
        let dt = step.dt / parts;
        for part in 1..=self.substeps {
            let done = f64::from(part) / parts;
            let time = step.time - step.dt + step.dt * (done - 1.0 / parts);
            let before = knots.clone();
            par::for_each_run_min(knots, 1, 1024, step.threads, |first, run| {
                for (i, k) in run.iter_mut().enumerate() {
                    if k.pinned {
                        let rest = self.rest(first + i);
                        let [from, to] = step.pose.map(|m| point(&m, rest));
                        k.p = add(from, sub(to, from), done);
                    } else {
                        k.v = forces::push(&self.forces, k.p, k.v, time, dt);
                        k.p = add(k.p, k.v, dt);
                    }
                }
            });
            for apart in STRETCH {
                self.hold(knots, apart, self.stretch_compliance / (dt * dt));
            }
            for apart in BEND {
                if i64::from(self.points[0]) > apart.0 && i64::from(self.points[1]) > apart.1 {
                    self.hold(knots, apart, self.bend_compliance / (dt * dt));
                }
            }
            for (k, was) in knots.iter_mut().zip(&before) {
                k.v = sub(k.p, was.p).map(|c| c / dt);
                if !k.pinned {
                    forces::collide(&self.colliders, &mut k.p, &mut k.v, self.thickness);
                }
            }
        }
    }

    fn bytes(knots: &Vec<Knot>) -> usize {
        knots.len() * std::mem::size_of::<Knot>()
    }
}

impl Op for Cloth {
    fn ports(&self) -> Vec<PortSpec> {
        [PortSpec::new(
            "transform",
            ValueType::Transform,
            Arity::Optional,
        )]
        .into_iter()
        .chain(texture_ports())
        .collect()
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.clock.validate("clock")?;
        for i in 0..2 {
            within(&format!("size[{i}]"), self.size[i], 1e-9..=1e9)?;
            within(
                &format!("points[{i}]"),
                f64::from(self.points[i]),
                2.0..=1024.0,
            )?;
        }
        within("density", self.density, 1e-12..=1e12)?;
        within("stretch_compliance", self.stretch_compliance, 0.0..=1e12)?;
        within("bend_compliance", self.bend_compliance, 0.0..=1e12)?;
        within("substeps", f64::from(self.substeps), 1.0..=256.0)?;
        within("thickness", self.thickness, 0.0..=1e9)?;
        if let Pins::Points(points) = &self.pins {
            for (i, p) in points.iter().enumerate() {
                if p[0] >= self.points[0] || p[1] >= self.points[1] {
                    return Err(PixlError::invalid(
                        &format!("pins.Points[{i}]"),
                        format!("{p:?} is off the {:?} points", self.points),
                    ));
                }
            }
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
        let material = self.material.material(inputs, TEXTURE, &[], "material")?;
        let knots = run(self, "Cloth", &self.clock, &poses(inputs, TRANSFORM), cx)?;
        let mesh = self.mesh(&knots);
        mesh.check(&cx.field)
            .map_err(|e| PixlError::invariant(&cx.field, e))?;
        Ok(one_node(
            IDENTITY,
            SceneContent::Mesh {
                geometry: Arc::new(mesh),
                material: 0,
            },
            vec![material],
        ))
    }
}
