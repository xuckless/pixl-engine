//! `Fluid`: smoke and flame in a box → a Scene of blended slices.
//!
//! An incompressible gas on a staggered grid (Harlow and Welch 1965): speeds
//! on the cells' faces, smoke and heat at their middles. A step adds the
//! sources, lets heat rise, feeds back the swirl the grid loses (Fedkiw, Stam
//! and Jensen 2001), carries everything backward along the flow (Stam 1999)
//! and takes the divergence out by Jacobi iterations. One cell deep it is a
//! 2D fluid. Liquids with a surface are not simulated.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::super::scene::scene_shadow::ShadowRole;
use super::super::scene::shade::{V3, direction, point};
use super::super::scene::validate_resampler;
use super::forces::{add, cross};
use super::{SimClock, Simulation, Step, finite3, poses, run, within};
use crate::error::PixlError;
use crate::graph::value::{ImagePlane, SceneContent, SceneNode, SceneValue, Shading};
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect,
    Referred, RenderSpan, Value, ValueType,
};
use crate::par;
use crate::request::Resampler;
use crate::time::Time;

/// The most cells a box may have.
const MAX_CELLS: u64 = 1 << 26;

/// A box of gas round the origin. Ports: `transform` (optional, a Transform:
/// moves the sources inside the box, at every step), `camera` (optional: the
/// slices then lie across the axis it looks along most, so they never show
/// edge-on; without it they lie across Z).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Fluid {
    /// When the simulation starts and how it advances.
    pub clock: SimClock,
    /// Cells along x, y and z, at least 1 each, `2^26` in all. `[w, h, 1]`
    /// is flat.
    pub cells: [u32; 3],
    /// A cell's side in scene units, above 0.
    pub cell: f64,
    /// Whether the box's sides hold the gas in.
    pub walls: Walls,
    /// Where smoke and heat are fed in.
    pub sources: Vec<FluidSource>,
    /// Upward acceleration (+Y) a unit of heat gives.
    pub lift: f64,
    /// Downward acceleration a unit of smoke gives.
    pub weight: f64,
    /// Swirl fed back, `0..=100`; 0 is the plain, soft solution.
    pub swirl: f64,
    /// Share of the smoke lost a second, `0..=1000`.
    pub fade: f64,
    /// Share of the heat lost a second, `0..=1000`.
    pub cooling: f64,
    /// Jacobi iterations a step, `1..=1000`: more holds volume better.
    pub iterations: u32,
    /// How the gas is drawn.
    pub look: FluidLook,
}

/// What the box's sides do. A box one cell deep is always closed in depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Walls {
    /// The gas stays inside.
    Closed,
    /// The gas leaves through them, and clear still air comes in.
    Open,
}

/// A ball that gives off gas all along.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FluidSource {
    /// `[x, y, z]` from the box's middle, in scene units.
    pub centre: [f64; 3],
    /// In scene units, above 0.
    pub radius: f64,
    /// Smoke added a second at its middle, fading to its edge; at least 0.
    pub smoke: f64,
    /// Heat, the same way.
    pub heat: f64,
    /// The speed of the gas inside it.
    pub velocity: [f64; 3],
}

/// How the gas looks: a medium that shows its own colour, unlit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FluidLook {
    /// Linear PixlRGB of the smoke, at least 0.
    pub colour: [f32; 3],
    /// How fast smoke hides what is behind: optical depth per unit of smoke
    /// and of length, at least 0.
    pub absorption: f64,
    /// Whether and how heat is seen.
    pub flame: Flame,
    /// How the slices are read between cells.
    pub resampler: Resampler,
}

/// Whether the gas burns visibly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Flame {
    /// Heat is not seen.
    Unseen,
    /// Heat shows as a second medium: its colour (may be above 1.0) and
    /// optical depth per unit of heat and of length.
    Lit {
        /// Linear PixlRGB of the flame, at least 0.
        colour: [f32; 3],
        /// Optical depth per unit of heat and of length, at least 0.
        absorption: f64,
    },
}

const TRANSFORM: usize = 0;
const CAMERA: usize = 1;

/// Numbers on a grid of `n` places; place `(i, j, k)` lies at `(i, j, k) +
/// at`, in cells from the box's corner.
#[derive(Debug, Clone)]
struct Field {
    n: [usize; 3],
    at: V3,
    v: Vec<f32>,
}

/// What a read past the grid finds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Beyond {
    /// The nearest place inside.
    Edge,
    /// Nothing, past the box itself.
    Clear,
}

impl Field {
    fn new(n: [usize; 3], at: V3) -> Field {
        Field {
            n,
            at,
            v: vec![0.0; n[0] * n[1] * n[2]],
        }
    }

    fn index(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.n[1] + j) * self.n[0] + i
    }

    /// Place `index`.
    fn place(&self, index: usize) -> [usize; 3] {
        let (row, i) = (index / self.n[0], index % self.n[0]);
        [i, row % self.n[1], row / self.n[1]]
    }

    fn position(&self, index: usize) -> V3 {
        let p = self.place(index);
        [0, 1, 2].map(|a| p[a] as f64 + self.at[a])
    }

    /// Between places by lines, at `p` in cells.
    fn read(&self, p: V3) -> f32 {
        let mut low = [0usize; 3];
        let mut high = [0usize; 3];
        let mut part = [0f32; 3];
        for a in 0..3 {
            let last = (self.n[a] - 1) as f64;
            let x = (p[a] - self.at[a]).clamp(0.0, last);
            low[a] = x as usize;
            high[a] = (low[a] + 1).min(self.n[a] - 1);
            part[a] = (x - low[a] as f64) as f32;
        }
        let line = |j: usize, k: usize| {
            let (a, b) = (
                self.v[self.index(low[0], j, k)],
                self.v[self.index(high[0], j, k)],
            );
            a + (b - a) * part[0]
        };
        let sheet = |k: usize| {
            let (a, b) = (line(low[1], k), line(high[1], k));
            a + (b - a) * part[1]
        };
        let (a, b) = (sheet(low[2]), sheet(high[2]));
        a + (b - a) * part[2]
    }

    /// Every place's number by `f(position in cells, index, old)`.
    fn each(&mut self, threads: &par::Threads, f: impl Fn(V3, usize, f32) -> f32 + Sync) {
        let mut v = std::mem::take(&mut self.v);
        par::for_each_run_min(&mut v, 1, 4096, threads, |first, run| {
            for (i, x) in run.iter_mut().enumerate() {
                *x = f(self.position(first + i), first + i, *x);
            }
        });
        self.v = v;
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Gas {
    /// Speeds in cells a second, each on the faces across its axis.
    speed: [Field; 3],
    smoke: Field,
    heat: Field,
}

impl Gas {
    fn velocity(&self, p: V3) -> V3 {
        [0, 1, 2].map(|a| f64::from(self.speed[a].read(p)))
    }

    /// Where the gas now at `p` was `dt` ago, by the midpoint; not finite
    /// where the flow ran away.
    fn origin(&self, p: V3, dt: f64) -> V3 {
        let half = add(p, self.velocity(p), -0.5 * dt);
        // A read holds a point past the grid at its edge, which would turn
        // an endless way back into a finite one.
        if half.iter().any(|c| !c.is_finite()) {
            return half;
        }
        add(p, self.velocity(half), -dt)
    }

    /// `field` carried by the flow.
    fn carried(&self, field: &Field, beyond: Beyond, dt: f64, threads: &par::Threads) -> Field {
        let mut out = field.clone();
        let n = self.smoke.n;
        out.each(threads, |p, _, _| {
            let from = self.origin(p, dt);
            // Not a number, never clear air: `eval` refuses it.
            if from.iter().any(|c| !c.is_finite()) {
                return f32::NAN;
            }
            let outside = (0..3).any(|a| n[a] > 1 && !(0.0..=n[a] as f64).contains(&from[a]));
            if outside && beyond == Beyond::Clear {
                0.0
            } else {
                field.read(from)
            }
        });
        out
    }
}

impl Fluid {
    fn n(&self) -> [usize; 3] {
        self.cells.map(|c| c as usize)
    }

    fn open(&self, axis: usize) -> bool {
        self.walls == Walls::Open && self.cells[axis] > 1
    }

    /// A place in cells as a place in the box's own units.
    fn in_units(&self, p: V3) -> V3 {
        [0, 1, 2].map(|a| (p[a] - 0.5 * f64::from(self.cells[a])) * self.cell)
    }

    /// Each source at `p` (in cells): how strongly it acts there.
    fn acting<'a>(
        &'a self,
        centres: &'a [V3],
        p: V3,
    ) -> impl Iterator<Item = (&'a FluidSource, f64)> + 'a {
        let p = self.in_units(p);
        self.sources.iter().zip(centres).filter_map(move |(s, c)| {
            // A flat box has every source in its plane.
            let depth = if self.cells[2] == 1 { 0.0 } else { p[2] - c[2] };
            let d = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + depth * depth).sqrt();
            let t = 1.0 - d / s.radius;
            (t > 0.0).then_some((s, t * t * (3.0 - 2.0 * t)))
        })
    }

    /// The push that feeds the flow's own swirl back, a cell.
    fn swirl(&self, gas: &Gas, threads: &par::Threads) -> [Field; 3] {
        let middle = [0.5; 3];
        let n = self.n();
        let mut curl = [0, 1, 2].map(|_| Field::new(n, middle));
        for (axis, field) in curl.iter_mut().enumerate() {
            let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
            field.each(threads, |p, _, _| {
                let along = |a: usize, by: f64| {
                    let mut q = p;
                    q[a] += by;
                    gas.velocity(q)
                };
                let (up, down) = (along(b, 1.0), along(b, -1.0));
                let (right, left) = (along(c, 1.0), along(c, -1.0));
                (0.5 * ((up[c] - down[c]) - (right[b] - left[b]))) as f32
            });
        }
        let strength = |p: V3| {
            let w = [0, 1, 2].map(|a| f64::from(curl[a].read(p)));
            (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt()
        };
        [0, 1, 2].map(|axis| {
            let mut push = Field::new(n, middle);
            push.each(threads, |p, _, _| {
                let toward = [0, 1, 2].map(|a| {
                    let (mut q, mut r) = (p, p);
                    q[a] += 1.0;
                    r[a] -= 1.0;
                    strength(q) - strength(r)
                });
                let l = (toward[0].powi(2) + toward[1].powi(2) + toward[2].powi(2)).sqrt();
                let toward = toward.map(|c| c / (l + 1e-9));
                let w = [0, 1, 2].map(|a| f64::from(curl[a].read(p)));
                (self.swirl * cross(toward, w)[axis]) as f32
            });
            push
        })
    }

    /// Close the closed sides.
    fn wall(&self, gas: &mut Gas, threads: &par::Threads) {
        for axis in 0..3 {
            if self.open(axis) {
                continue;
            }
            let last = f64::from(self.cells[axis]);
            gas.speed[axis].each(threads, |p, _, v| {
                if p[axis] == 0.0 || p[axis] == last {
                    0.0
                } else {
                    v
                }
            });
        }
    }

    /// Take the divergence out of the speeds.
    fn project(&self, gas: &mut Gas, threads: &par::Threads) {
        self.wall(gas, threads);
        let n = self.n();
        let stride = [1, n[0], n[0] * n[1]];
        let mut divergence = Field::new(n, [0.5; 3]);
        {
            let at = divergence.clone();
            let speed = &gas.speed;
            divergence.each(threads, |_, i, _| {
                let [x, y, z] = at.place(i);
                let far = [[x + 1, y, z], [x, y + 1, z], [x, y, z + 1]];
                (0..3)
                    .map(|a| {
                        let [i, j, k] = far[a];
                        let s = &speed[a];
                        s.v[s.index(i, j, k)] - s.v[s.index(x, y, z)]
                    })
                    .sum()
            });
        }
        let mut pressure = Field::new(n, [0.5; 3]);
        for _ in 0..self.iterations {
            let old = pressure.clone();
            pressure.each(threads, |_, i, _| {
                let place = old.place(i);
                let (mut sum, mut count) = (0.0f32, 0.0f32);
                for a in 0..3 {
                    for (inside, j) in [
                        (place[a] > 0, i.wrapping_sub(stride[a])),
                        (place[a] + 1 < n[a], i + stride[a]),
                    ] {
                        if inside {
                            sum += old.v[j];
                            count += 1.0;
                        } else if self.open(a) {
                            // Outside is at rest: its pressure is 0.
                            count += 1.0;
                        }
                    }
                }
                if count > 0.0 {
                    (sum - divergence.v[i]) / count
                } else {
                    0.0
                }
            });
        }
        for a in 0..3 {
            let open = self.open(a);
            let faces = gas.speed[a].clone();
            gas.speed[a].each(threads, |_, i, v| {
                let place = faces.place(i);
                let (first, last) = (place[a] == 0, place[a] == n[a]);
                if (first || last) && !open {
                    return 0.0;
                }
                let at =
                    |place: [usize; 3]| pressure.v[pressure.index(place[0], place[1], place[2])];
                let before = if first {
                    0.0
                } else {
                    let mut q = place;
                    q[a] -= 1;
                    at(q)
                };
                let after = if last { 0.0 } else { at(place) };
                v - (after - before)
            });
        }
    }

    /// The slices across `axis`: place, and what is seen in each.
    fn slices(&self, gas: &Gas, axis: usize, threads: &par::Threads) -> Vec<SceneNode> {
        // The picture's axes: across, and down.
        let (across, down) = [(2, 1), (0, 2), (0, 1)][axis];
        let n = self.n();
        let (w, h) = (n[across], n[down]);
        let flame = match self.look.flame {
            Flame::Unseen => ([0.0; 3], 0.0),
            Flame::Lit { colour, absorption } => (colour, absorption),
        };
        (0..n[axis])
            .map(|s| {
                let mut seen = vec![0f32; w * h * 4];
                par::for_each_run_min(&mut seen, 4, 4096, threads, |first, run| {
                    for (i, px) in run.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let (x, y) = ((first + i) % w, (first + i) / w);
                        let mut c = [0usize; 3];
                        c[axis] = s;
                        c[across] = x;
                        c[down] = h - 1 - y;
                        let i = gas.smoke.index(c[0], c[1], c[2]);
                        let smoke = self.look.absorption * f64::from(gas.smoke.v[i].max(0.0));
                        let fire = flame.1 * f64::from(gas.heat.v[i].max(0.0));
                        let depth = smoke + fire;
                        if depth <= 0.0 {
                            continue;
                        }
                        let t = (fire / depth) as f32;
                        for (k, v) in px[..3].iter_mut().enumerate() {
                            *v = self.look.colour[k] + (flame.0[k] - self.look.colour[k]) * t;
                        }
                        px[3] = (1.0 - (-depth * self.cell).exp()) as f32;
                    }
                });
                let mut rgb = Vec::with_capacity(w * h * 3);
                let mut alpha = Vec::with_capacity(w * h);
                for px in seen.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&px[..3]);
                    alpha.push(px[3]);
                }
                let colour = ColourState {
                    headroom_nits: None,
                    referred: Referred::Display,
                    unbounded: true,
                };
                let mut corner = [0.0; 3];
                corner[axis] = s as f64 + 0.5;
                corner[down] = f64::from(self.cells[down]);
                let corner = self.in_units(corner);
                let mut world = [0.0; 16];
                world[across] = self.cell;
                world[4 + down] = -self.cell;
                world[8 + axis] = self.cell;
                world[12..15].copy_from_slice(&corner);
                world[15] = 1.0;
                SceneNode {
                    shadow: ShadowRole::AS_MATERIAL,
                    world,
                    content: SceneContent::ImagePlane(ImagePlane {
                        image: Arc::new(ImageValue::new(
                            Rect::new(0, 0, w as u32, h as u32),
                            3,
                            Pixels::Cpu(rgb),
                            Some(Pixels::Cpu(alpha)),
                            colour,
                        )),
                        resampler: self.look.resampler,
                        opacity: 1.0,
                        shading: Shading::Unlit,
                    }),
                }
            })
            .collect()
    }
}

impl Simulation for Fluid {
    type State = Gas;

    fn first(&self, _pose: &[f64; 16]) -> Gas {
        let n = self.n();
        let middle = [0.5; 3];
        Gas {
            speed: [0, 1, 2].map(|a| {
                let (mut faces, mut at) = (n, middle);
                faces[a] += 1;
                at[a] = 0.0;
                Field::new(faces, at)
            }),
            smoke: Field::new(n, middle),
            heat: Field::new(n, middle),
        }
    }

    fn step(&self, gas: &mut Gas, step: &Step) {
        let (dt, threads) = (step.dt, step.threads);
        let centres: Vec<V3> = self
            .sources
            .iter()
            .map(|s| point(&step.pose[1], s.centre))
            .collect();
        gas.smoke.each(threads, |p, _, v| {
            let added: f64 = self.acting(&centres, p).map(|(s, t)| s.smoke * t).sum();
            v + (added * dt) as f32
        });
        gas.heat.each(threads, |p, _, v| {
            let added: f64 = self.acting(&centres, p).map(|(s, t)| s.heat * t).sum();
            v + (added * dt) as f32
        });
        let swirl = (self.swirl > 0.0).then(|| self.swirl(gas, threads));
        let Gas { speed, smoke, heat } = gas;
        for (axis, field) in speed.iter_mut().enumerate() {
            field.each(threads, |p, _, v| {
                let mut push = 0.0;
                if axis == 1 {
                    push += self.lift * f64::from(heat.read(p))
                        - self.weight * f64::from(smoke.read(p));
                }
                let mut v = f64::from(v) + push * dt / self.cell;
                if let Some(swirl) = &swirl {
                    v += f64::from(swirl[axis].read(p)) * dt;
                }
                for (s, t) in self.acting(&centres, p) {
                    v += (s.velocity[axis] / self.cell - v) * t;
                }
                v as f32
            });
        }
        self.project(gas, threads);
        let beyond = match self.walls {
            Walls::Closed => Beyond::Edge,
            Walls::Open => Beyond::Clear,
        };
        let speed = [0, 1, 2].map(|a| gas.carried(&gas.speed[a], Beyond::Edge, dt, threads));
        gas.speed = speed;
        self.project(gas, threads);
        let mut smoke = gas.carried(&gas.smoke, beyond, dt, threads);
        let mut heat = gas.carried(&gas.heat, beyond, dt, threads);
        let kept = |share: f64| (-share * dt).exp() as f32;
        for (field, kept) in [
            (&mut smoke, kept(self.fade)),
            (&mut heat, kept(self.cooling)),
        ] {
            field.v.iter_mut().for_each(|v| *v *= kept);
        }
        (gas.smoke, gas.heat) = (smoke, heat);
    }

    fn bytes(gas: &Gas) -> usize {
        let places = gas.speed.iter().map(|f| f.v.len()).sum::<usize>()
            + gas.smoke.v.len()
            + gas.heat.v.len();
        places * std::mem::size_of::<f32>()
    }
}

impl Op for Fluid {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("transform", ValueType::Transform, Arity::Optional),
            PortSpec::new("camera", ValueType::Camera, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Scene
    }

    fn validate(&self) -> Result<(), PixlError> {
        const STRONG: std::ops::RangeInclusive<f64> = -1e9..=1e9;
        self.clock.validate("clock")?;
        let all = self
            .cells
            .iter()
            .fold(1u64, |n, c| n.saturating_mul(u64::from(*c)));
        if !(1..=MAX_CELLS).contains(&all) {
            return Err(PixlError::invalid(
                "cells",
                format!("{all} cells; must be 1..={MAX_CELLS}"),
            ));
        }
        within("cell", self.cell, 1e-9..=1e9)?;
        for (i, s) in self.sources.iter().enumerate() {
            let f = |leaf: &str| format!("sources[{i}].{leaf}");
            finite3(&f("centre"), &s.centre)?;
            finite3(&f("velocity"), &s.velocity)?;
            within(&f("radius"), s.radius, 1e-9..=1e12)?;
            within(&f("smoke"), s.smoke, 0.0..=1e9)?;
            within(&f("heat"), s.heat, 0.0..=1e9)?;
        }
        within("lift", self.lift, STRONG)?;
        within("weight", self.weight, STRONG)?;
        within("swirl", self.swirl, 0.0..=100.0)?;
        within("fade", self.fade, 0.0..=1000.0)?;
        within("cooling", self.cooling, 0.0..=1000.0)?;
        within("iterations", f64::from(self.iterations), 1.0..=1000.0)?;
        within("look.absorption", self.look.absorption, 0.0..=1e12)?;
        let mut colours = vec![("look.colour", self.look.colour)];
        if let Flame::Lit { colour, absorption } = self.look.flame {
            within("look.flame.Lit.absorption", absorption, 0.0..=1e12)?;
            colours.push(("look.flame.Lit.colour", colour));
        }
        for (field, colour) in colours {
            for (c, v) in colour.iter().enumerate() {
                within(&format!("{field}[{c}]"), f64::from(*v), 0.0..=1e6)?;
            }
        }
        validate_resampler(self.look.resampler, "look.resampler")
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
        let gas = run(self, "Fluid", &self.clock, &poses(inputs, TRANSFORM), cx)?;
        if [
            &gas.speed[0],
            &gas.speed[1],
            &gas.speed[2],
            &gas.smoke,
            &gas.heat,
        ]
        .into_iter()
        .any(|f| f.v.iter().any(|v| !v.is_finite()))
        {
            return Err(PixlError::invalid(
                "clock.step",
                "the flow ran away; state a shorter step, or less swirl, lift or weight",
            ));
        }
        let axis = match inputs.one(CAMERA) {
            Some(Value::Camera(c)) => {
                let look = direction(&c.world, [0.0, 0.0, -1.0]).map(f64::abs);
                // Z where axes tie.
                [1, 0]
                    .iter()
                    .fold(2, |best, a| if look[*a] > look[best] { *a } else { best })
            }
            _ => 2,
        };
        cx.cancel.check(&cx.field)?;
        Ok(Value::Scene(Arc::new(SceneValue {
            materials: Vec::new(),
            nodes: self.slices(&gas, axis, &cx.threads),
        })))
    }
}
