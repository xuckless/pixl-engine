//! Simulations through the public graph API: closed forms, and the promise
//! that a time's state does not depend on what was asked before it.

use std::sync::Arc;

use pixl_engine::graph::nodes::scene::primitives::Primitive;
use pixl_engine::graph::nodes::scene::{MaterialMaps, MaterialSpec, TextureInput};
use pixl_engine::graph::nodes::sim::SimClock;
use pixl_engine::graph::nodes::sim::cloth::{Cloth, Pins};
use pixl_engine::graph::nodes::sim::fluid::{Flame, Fluid, FluidLook, FluidSource, Walls};
use pixl_engine::graph::nodes::sim::forces::{Collider, ColliderShape, Force};
use pixl_engine::graph::nodes::sim::particles::{
    Emitter, EmitterShape, Life, ParticleShape, Particles,
};
use pixl_engine::graph::value::{AlphaMode, Faces, SceneContent, SceneValue, Shading};
use pixl_engine::graph::{
    Graph, Node, NodeKind, Output, Placement, RenderCache, RenderRequest, RenderSpan, Resources,
    Uid, Value, render,
};
use pixl_engine::{PixlError, Rational, Resampler, Threads, Time};

fn seconds(num: i64, den: i64) -> Time {
    Time::seconds(Rational::new(num, den).unwrap())
}

const CLOCK: SimClock = SimClock {
    start: Time::ZERO,
    step: Time {
        ticks: 1,
        timescale: 100,
    },
    keep_every: 7,
};

const MATERIAL: MaterialSpec = MaterialSpec {
    base_colour: [1.0; 3],
    alpha: 1.0,
    base_colour_texture: TextureInput::Untextured,
    maps: MaterialMaps::NONE,
    shading: Shading::Unlit,
    alpha_mode: AlphaMode::Opaque,
    faces: Faces::Both,
};

fn at(
    kind: &NodeKind,
    time: Time,
    threads: u32,
    cache: Option<Arc<RenderCache>>,
) -> Arc<SceneValue> {
    asked(kind, time, threads, cache).unwrap()
}

fn asked(
    kind: &NodeKind,
    time: Time,
    threads: u32,
    cache: Option<Arc<RenderCache>>,
) -> Result<Arc<SceneValue>, PixlError> {
    let report = render(RenderRequest {
        graph: Graph {
            nodes: vec![Node {
                uid: Uid(1),
                name: "sim".into(),
                kind: kind.clone(),
                curves: Vec::new(),
                inputs: Vec::new(),
            }],
            outputs: vec![Output {
                name: "scene".into(),
                from: Uid(1),
            }],
        },
        outputs: vec!["scene".into()],
        at: time,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache,
        resources: Resources {
            stills: Default::default(),
            plugins: Default::default(),
            frame_sources: Default::default(),
            audio_sources: Default::default(),
            files: Default::default(),
            model_sessions: Vec::new(),
            fonts: Default::default(),
            gpu_frames: Default::default(),
            meshes: Default::default(),
            pixels: Default::default(),
        },
    })?;
    match &report.outputs[0].1 {
        Value::Scene(s) => Ok(s.clone()),
        other => panic!("expected a scene, got {other:?}"),
    }
}

/// Every number of a scene, bit for bit.
fn bits(scene: &SceneValue) -> Vec<u32> {
    let mut out = Vec::new();
    for n in &scene.nodes {
        match &n.content {
            SceneContent::Mesh { geometry, .. } => {
                out.extend(geometry.positions.iter().flatten().map(|v| v.to_bits()));
                out.extend(geometry.normals.iter().flatten().map(|v| v.to_bits()));
            }
            SceneContent::ImagePlane(p) => {
                out.extend(p.image.rgb.cpu().unwrap().iter().map(|v| v.to_bits()));
                let alpha = p.image.alpha.as_ref().unwrap();
                out.extend(alpha.cpu().unwrap().iter().map(|v| v.to_bits()));
            }
            SceneContent::Light(_) | SceneContent::Environment { .. } => {}
        }
    }
    out
}

fn particles() -> Particles {
    Particles {
        clock: CLOCK,
        seed: 5,
        emitter: Emitter {
            shape: EmitterShape::Ball { radius: 0.5 },
            burst: 20,
            rate: 333.0,
            spread_degrees: 30.0,
            speed: [1.0, 3.0],
            lifetime: [0.2, 0.9],
        },
        forces: vec![
            Force::Gravity {
                acceleration: [0.0, -9.81, 0.0],
            },
            Force::Turbulence {
                strength: 4.0,
                scale: 0.7,
                seconds: 0.5,
                seed: 1,
            },
        ],
        colliders: vec![Collider {
            shape: ColliderShape::Plane {
                point: [0.0, -1.0, 0.0],
                normal: [0.0, 1.0, 0.0],
            },
            bounce: 0.5,
            friction: 0.1,
        }],
        max_particles: 1000,
        shape: ParticleShape::Solid {
            geometry: Primitive::Box { size: [1.0; 3] },
        },
        material: MATERIAL,
        life: Life {
            size: [0.1, 0.02],
            colour: [[1.0; 3], [1.0, 0.0, 0.0]],
            alpha: [1.0, 0.0],
        },
    }
}

fn cloth() -> Cloth {
    Cloth {
        clock: CLOCK,
        size: [1.0, 1.0],
        points: [17, 17],
        density: 0.2,
        pins: Pins::TopEdge,
        stretch: 0.0,
        bend: 1e-3,
        substeps: 20,
        thickness: 0.01,
        forces: vec![Force::Gravity {
            acceleration: [0.0, -9.81, 0.0],
        }],
        colliders: Vec::new(),
        material: MATERIAL,
    }
}

fn fluid() -> Fluid {
    Fluid {
        clock: CLOCK,
        cells: [12, 20, 6],
        cell: 0.1,
        walls: Walls::Open,
        sources: vec![FluidSource {
            centre: [0.0, -0.7, 0.0],
            radius: 0.3,
            smoke: 5.0,
            heat: 10.0,
            velocity: [0.0, 0.5, 0.0],
        }],
        lift: 2.0,
        weight: 0.1,
        swirl: 1.0,
        fade: 0.1,
        cooling: 0.5,
        iterations: 30,
        look: FluidLook {
            colour: [0.5; 3],
            absorption: 3.0,
            flame: Flame::Lit {
                colour: [4.0, 1.0, 0.1],
                absorption: 1.0,
            },
            resampler: Resampler::Bilinear,
        },
    }
}

/// The same time is the same scene: with one thread or several, with no
/// cache, and through a cache asked forward, back and in between.
#[test]
fn a_time_does_not_depend_on_what_was_asked_before() {
    let kinds = [
        ("particles", NodeKind::Particles(particles())),
        ("cloth", NodeKind::Cloth(cloth())),
        ("fluid", NodeKind::Fluid(fluid())),
    ];
    for (name, kind) in kinds {
        let times = [seconds(3, 10), seconds(1, 10), seconds(1, 5), Time::ZERO];
        let alone: Vec<_> = times
            .iter()
            .map(|t| bits(&at(&kind, *t, 1, None)))
            .collect();
        assert!(alone[0] != alone[1], "{name} stands still");
        let cache = RenderCache::new(1 << 28);
        for (t, alone) in times.iter().zip(&alone) {
            let kept = bits(&at(&kind, *t, 4, Some(cache.clone())));
            assert!(kept == *alone, "{name} at {}s", t.to_f64());
        }
    }
}

/// One particle, thrown straight up: after n steps of h it is at
/// v·n·h − g·h²·n(n+1)/2. It is then 0.4 through its life of 1 s: its size is
/// 0.1 − 0.08·0.4, and its colour and alpha those at the middle of the 13th
/// of the life's 32 parts, 12.5/32 = 0.390625, times the material's.
#[test]
fn a_thrown_particle_follows_its_parabola() {
    let thrown = Particles {
        emitter: Emitter {
            shape: EmitterShape::Point,
            burst: 1,
            rate: 0.0,
            spread_degrees: 0.0,
            speed: [3.0, 3.0],
            lifetime: [1.0, 1.0],
        },
        forces: vec![Force::Gravity {
            acceleration: [0.0, -10.0, 0.0],
        }],
        colliders: Vec::new(),
        material: MaterialSpec {
            base_colour: [0.5, 1.0, 1.0],
            alpha: 0.8,
            ..MATERIAL
        },
        life: Life {
            size: [0.1, 0.02],
            colour: [[1.0, 0.5, 0.25], [0.0, 0.5, 0.75]],
            alpha: [1.0, 0.0],
        },
        ..particles()
    };
    let scene = at(&NodeKind::Particles(thrown), seconds(2, 5), 1, None);
    let SceneContent::Mesh { geometry, .. } = &scene.nodes[0].content else {
        panic!("no mesh");
    };
    let n = geometry.positions.len() as f32;
    let middle = [0, 1, 2].map(|c| geometry.positions.iter().map(|p| p[c]).sum::<f32>() / n);
    let height = 3.0 * 0.4 - 10.0 * 1e-4 * 40.0 * 41.0 / 2.0;
    assert!(middle[0].abs() < 1e-6 && middle[2].abs() < 1e-6);
    assert!(
        (middle[1] - height).abs() < 1e-5,
        "{middle:?}, not {height}"
    );
    for c in 0..3 {
        let along = || geometry.positions.iter().map(|p| p[c]);
        let wide = along().fold(f32::MIN, f32::max) - along().fold(f32::MAX, f32::min);
        assert!((wide - 0.068).abs() < 1e-5, "axis {c} is {wide} wide");
    }
    let seen = &scene.materials[0];
    let got = [
        seen.base_colour[0],
        seen.base_colour[1],
        seen.base_colour[2],
        seen.alpha,
    ];
    // 0.5·(1 − t), 0.5, 0.25 + 0.5·t and 0.8·(1 − t).
    for (g, w) in got.iter().zip([0.3046875, 0.5, 0.4453125, 0.4875]) {
        assert!((g - w).abs() < 1e-6, "{got:?}");
    }
}

/// A hanging sheet whose threads give nothing is as long as it was, and one
/// that nothing pushes does not move. One that nothing holds falls as one
/// point does: after n substeps of h it is g·h²·n(n+1)/2 lower.
#[test]
fn cloth_hangs_at_its_length() {
    let mesh = |c: Cloth, t: Time| {
        let scene = at(&NodeKind::Cloth(c), t, 1, None);
        match &scene.nodes[0].content {
            SceneContent::Mesh { geometry, .. } => geometry.clone(),
            other => panic!("{other:?}"),
        }
    };
    let hung = mesh(cloth(), seconds(1, 2));
    let bottom = hung.positions[16 * 17 + 8][1];
    assert!((-0.53..=-0.499).contains(&bottom), "bottom at {bottom}");
    let still = Cloth {
        forces: Vec::new(),
        ..cloth()
    };
    let (start, later) = (mesh(still.clone(), Time::ZERO), mesh(still, seconds(1, 2)));
    for (a, b) in start.positions.iter().zip(&later.positions) {
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < 1e-5, "{a:?} moved to {b:?}");
        }
    }
    let falling = |pins| Cloth {
        pins,
        substeps: 4,
        forces: vec![Force::Gravity {
            acceleration: [0.0, -10.0, 0.0],
        }],
        ..cloth()
    };
    // 50 steps of 4: n = 200, h = 0.0025.
    let fallen = 10.0 * 0.0025 * 0.0025 * 200.0 * 201.0 / 2.0;
    let free = mesh(falling(Pins::Free), seconds(1, 2));
    for (i, p) in free.positions.iter().enumerate() {
        let rest = [
            (i % 17) as f32 / 16.0 - 0.5,
            0.5 - (i / 17) as f32 / 16.0,
            0.0,
        ];
        for (c, want) in [rest[0], rest[1] - fallen, rest[2]].iter().enumerate() {
            assert!((p[c] - want).abs() < 1e-5, "point {i} at {p:?}");
        }
    }
    let held = mesh(falling(Pins::TopCorners), seconds(1, 2));
    assert_eq!(held.positions[0], [-0.5, 0.5, 0.0]);
    assert_eq!(held.positions[16], [0.5, 0.5, 0.0]);
}

/// Warm smoke rises: the middle of what is seen climbs.
#[test]
fn warm_smoke_rises() {
    let middle = |t: Time| {
        let scene = at(&NodeKind::Fluid(fluid()), t, 2, None);
        let (mut sum, mut height) = (0.0f64, 0.0f64);
        for n in &scene.nodes {
            let SceneContent::ImagePlane(p) = &n.content else {
                continue;
            };
            let w = p.image.rect.width as usize;
            let alpha = p.image.alpha.as_ref().unwrap();
            for (i, a) in alpha.cpu().unwrap().iter().enumerate() {
                sum += f64::from(*a);
                height -= f64::from(*a) * (i / w) as f64;
            }
        }
        height / sum
    };
    let (early, late) = (middle(seconds(1, 10)), middle(seconds(8, 10)));
    assert!(late > early + 1.0, "from {early} to {late} rows");
}

/// With nothing to move it, a cell gains its source's amount each step and
/// keeps e^(−fade·h) of what it has: after n steps of h it holds
/// a·h·Σ e^(−j·fade·h), j = 1..=n, times the source's smoothstep falloff (1 at
/// its middle, ½ half way out). It is seen as 1 − e^(−depth·cell), depth the
/// absorptions times smoke and heat, coloured by their shares of the depth.
#[test]
fn still_gas_gains_its_source_and_fades_at_its_rates() {
    let still = Fluid {
        cells: [5, 5, 1],
        sources: vec![FluidSource {
            centre: [0.0; 3],
            radius: 0.2,
            smoke: 20.0,
            heat: 10.0,
            velocity: [0.0; 3],
        }],
        lift: 0.0,
        weight: 0.0,
        swirl: 0.0,
        fade: 2.0,
        cooling: 4.0,
        look: FluidLook {
            colour: [0.5, 0.25, 0.125],
            absorption: 3.0,
            flame: Flame::Lit {
                colour: [4.0, 1.0, 0.0],
                absorption: 1.0,
            },
            resampler: Resampler::Bilinear,
        },
        ..fluid()
    };
    let scene = at(&NodeKind::Fluid(still), seconds(1, 2), 1, None);
    let SceneContent::ImagePlane(p) = &scene.nodes[0].content else {
        panic!("no slice");
    };
    let rgb = p.image.rgb.cpu().unwrap();
    let alpha = p.image.alpha.as_ref().unwrap().cpu().unwrap();
    let held = |rate: f64, fade: f64| {
        (1..=50)
            .map(|j| rate * 0.01 * (-fade * 0.01 * f64::from(j)).exp())
            .sum::<f64>()
    };
    let (smoke, fire) = (3.0 * held(20.0, 2.0), held(10.0, 4.0));
    let share = fire / (smoke + fire);
    // The middle, the cell beside it and the corner.
    for (i, falloff) in [(12, 1.0), (13, 0.5), (7, 0.5), (0, 0.0)] {
        let seen = 1.0 - (-(smoke + fire) * falloff * 0.1).exp();
        assert!((f64::from(alpha[i]) - seen).abs() < 1e-5, "cell {i}");
        if falloff > 0.0 {
            for (c, (cold, hot)) in [(0.5, 4.0), (0.25, 1.0), (0.125, 0.0)].iter().enumerate() {
                let want = cold + (hot - cold) * share;
                assert!(
                    (f64::from(rgb[i * 3 + c]) - want).abs() < 1e-5,
                    "cell {i} channel {c}"
                );
            }
        }
    }
}

/// A step of a million seconds owes ten million million births: only the one
/// there is room for is made.
#[test]
fn births_past_the_room_cost_nothing() {
    let crowd = Particles {
        clock: SimClock {
            step: seconds(1_000_000, 1),
            ..CLOCK
        },
        emitter: Emitter {
            burst: 0,
            rate: 1e7,
            ..particles().emitter
        },
        forces: Vec::new(),
        colliders: Vec::new(),
        max_particles: 1,
        ..particles()
    };
    let scene = at(&NodeKind::Particles(crowd), seconds(1_000_000, 1), 1, None);
    assert_eq!(scene.nodes.len(), 1);
}

/// A flow whose speeds overflow is refused, not shown as clear air.
#[test]
fn a_flow_that_runs_away_is_refused_by_the_step() {
    let mut wild = fluid();
    wild.clock.step = seconds(1_000_000_000, 1);
    wild.cells = [4, 4, 1];
    wild.cell = 1e-9;
    wild.lift = 1e9;
    wild.sources[0] = FluidSource {
        centre: [0.0; 3],
        radius: 2e-9,
        smoke: 1.0,
        heat: 1e9,
        velocity: [0.0; 3],
    };
    match asked(&NodeKind::Fluid(wild), seconds(1_000_000_000, 1), 1, None) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert!(field.ends_with("clock.step"), "{field}")
        }
        other => panic!("{:?}", other.map(|s| s.nodes.len())),
    }
}

/// A vector too large for a mesh's numbers is refused by its field.
#[test]
fn a_force_past_its_range_is_refused_by_field() {
    let mut fallen = particles();
    fallen.forces = vec![Force::Gravity {
        acceleration: [0.0, -1e308, 0.0],
    }];
    match asked(&NodeKind::Particles(fallen), seconds(1, 2), 1, None) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert!(
                field.ends_with("forces[0].Gravity.acceleration[1]"),
                "{field}"
            )
        }
        other => panic!("{:?}", other.map(|s| s.nodes.len())),
    }
}
