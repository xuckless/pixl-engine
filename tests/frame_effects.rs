//! The frame effects through the public graph API: closed forms on small
//! linear pictures, and a region equal to the full render, cut.

use std::collections::HashMap;
use std::sync::Arc;

use pixl_engine::graph::nodes::effects::displacement::Displacement;
use pixl_engine::graph::nodes::effects::fractal_noise::{FractalNoise, NoiseAnimation};
use pixl_engine::graph::nodes::effects::glitch::Glitch;
use pixl_engine::graph::nodes::effects::glow::Glow;
use pixl_engine::graph::nodes::effects::lens_flare::LensFlare;
use pixl_engine::graph::nodes::effects::light_rays::LightRays;
use pixl_engine::graph::nodes::effects::mesh_warp::MeshWarp;
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    ColourState, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred, RenderRequest,
    RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{Rational, Threads, Time};

fn node(uid: u128, kind: NodeKind, inputs: &[(&str, u128)]) -> Node {
    Node {
        uid: Uid(uid),
        name: String::new(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: inputs
            .iter()
            .map(|(port, from)| Input {
                port: (*port).into(),
                from: Uid(*from),
            })
            .collect(),
    }
}

/// `effect` over a `w × h` picture whose grey at `(x, y)` is `grey(x, y)`,
/// on `roi` (the whole picture when `None`): the red channel.
fn red(
    effect: NodeKind,
    [w, h]: [u32; 2],
    grey: &dyn Fn(u32, u32) -> f32,
    roi: Option<Rect>,
) -> Vec<f32> {
    let samples = (0..w * h)
        .flat_map(|i| [grey(i % w, i / w); 3])
        .collect::<Vec<f32>>();
    let pixels = CallerPixels {
        width: w,
        height: h,
        channels: 3,
        samples: PixelSamples::F32(samples),
    };
    let source = NodeKind::PixelSource(PixelSource {
        key: "p".into(),
        colour: PixelColour::WorkingLinear {
            peak_nits: 10_000.0,
        },
        range: SignalRange::Full,
        alpha: PixelAlpha::None,
    });
    let mut nodes = vec![node(1, source, &[])];
    let mut inputs = vec![("image", 1)];
    if let NodeKind::Displacement(_) = effect {
        // A map of R = 1, G = 0: the largest shift right and up.
        let map = Solid {
            rect: Rect::new(0, 0, w, h),
            rgb: [1.0, 0.0, 0.0],
            alpha: 1.0,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        };
        nodes.push(node(2, NodeKind::Solid(map), &[]));
        inputs.push(("map", 2));
    }
    nodes.push(node(3, effect, &inputs));
    let report = render(RenderRequest {
        graph: Arc::new(Graph {
            nodes,
            outputs: vec![Output {
                name: "image".into(),
                from: Uid(3),
            }],
        }),
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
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
            pixels: HashMap::from([("p".to_string(), Arc::new(pixels))]),
        },
    })
    .unwrap();
    let Value::Image(image) = &report.outputs[0].1 else {
        panic!("expected an image");
    };
    let rgb = image.rgb.cpu().unwrap();
    rgb.chunks_exact(image.channels as usize)
        .map(|p| p[0])
        .collect()
}

fn close(got: f32, want: f64, what: &str) {
    assert!(
        (f64::from(got) - want).abs() < 1e-5,
        "{what}: {got}, want {want}"
    );
}

fn ramp(x: u32, _: u32) -> f32 {
    x as f32 / 32.0
}

fn glow(radius: f32, strength: f32) -> NodeKind {
    NodeKind::Glow(Glow {
        radius,
        strength,
        colour: Some([1.0; 3]),
    })
}

#[test]
fn a_glow_screens_a_flat_picture_and_leaves_a_highlight_lit() {
    // (level, out): screen(c, c/2) up to 1, the larger of the two above it.
    for (level, want) in [(0.4, 1.0 - 0.6 * 0.8), (2.0, 2.0), (4.0, 4.0)] {
        for v in red(glow(2.0, 0.5), [12, 12], &|_, _| level, None) {
            close(v, want, "flat glow");
        }
    }
}

#[test]
fn a_glow_spreads_an_impulse_by_the_normalised_gaussian() {
    let out = red(
        glow(1.0, 1.0),
        [17, 17],
        &|x, y| f32::from(u8::from((x, y) == (8, 8))),
        None,
    );
    let total: f64 = (-3..=3).map(|j| (-f64::from(j * j) / 2.0).exp()).sum();
    let g = |j: i32| (-f64::from(j * j) / 2.0).exp() / total;
    for (dx, dy) in [(1, 0), (0, 2), (3, 3), (-2, 1)] {
        let at = ((8 + dy) * 17 + 8 + dx) as usize;
        close(out[at], g(dx) * g(dy), "impulse");
    }
    close(out[8 * 17 + 12], 0.0, "past the reach");
}

#[test]
fn the_shifts_and_streaks_have_their_closed_forms() {
    let held = |x: i64| x.clamp(0, 31) as f64 / 32.0;
    let cases: [(&str, NodeKind); 2] = [
        (
            "displacement",
            NodeKind::Displacement(Displacement { scale: 4.0 }),
        ),
        (
            "mesh warp",
            NodeKind::MeshWarp(MeshWarp {
                cols: 1,
                rows: 1,
                offsets: vec![[0.0625, 0.0]],
            }),
        ),
    ];
    // Both read two pixels to the right.
    for (name, effect) in cases {
        let out = red(effect, [32, 4], &ramp, None);
        for x in 0..32 {
            close(out[32 + x], held(x as i64 + 2), name);
        }
    }
    let rays = NodeKind::LightRays(LightRays {
        direction: [1.0, 0.0],
        length: 4.0,
        strength: 1.0,
    });
    let out = red(rays, [16, 1], &|x, _| f32::from(u8::from(x == 4)), None);
    for (x, v) in out.iter().enumerate() {
        let want = match x {
            4 => 1.0,
            5..=7 => 0.25,
            _ => 0.0,
        };
        close(*v, want, "light rays");
    }
}

#[test]
fn a_flare_adds_its_disc_at_the_light() {
    let flare = NodeKind::LensFlare(LensFlare {
        centre: [0.5, 0.5],
        strength: 1.0,
        ghosts: 1,
    });
    let out = red(flare, [32, 32], &|_, _| 0.5, None);
    // One ghost at t = 1/2: radius 32 · 0.1 · (1 − 0.3), gain 0.75, centred
    // on the frame; the light's luma is the grey.
    let r2 = (32.0f64 * 0.1 * 0.7).powi(2);
    let q = 0.5 / r2;
    close(
        out[16 * 32 + 16],
        0.5 + 0.75 * 0.5 * (1.0 - q) * (1.0 - q),
        "disc",
    );
    close(out[0], 0.5, "outside the disc");
}

#[test]
fn every_effects_region_is_the_full_render_cut() {
    let cases: [NodeKind; 6] = [
        glow(1.5, 0.7),
        NodeKind::Glitch(Glitch {
            amount: 1.0,
            seed: 7,
        }),
        NodeKind::LightRays(LightRays {
            direction: [1.0, 1.0],
            length: 5.5,
            strength: 0.6,
        }),
        NodeKind::LensFlare(LensFlare {
            centre: [0.1, 0.9],
            strength: 0.5,
            ghosts: 4,
        }),
        NodeKind::Displacement(Displacement { scale: 5.0 }),
        NodeKind::FractalNoise(FractalNoise {
            seed: 3,
            octaves: 4,
            scale: 5.0,
            gain: 0.5,
            animation: NoiseAnimation::Still,
        }),
    ];
    let grey = |x: u32, y: u32| ((x * 7 + y * 13) % 11) as f32 / 8.0;
    let roi = Rect::new(9, 6, 11, 7);
    for effect in cases {
        let full = red(effect.clone(), [32, 24], &grey, None);
        let part = red(effect.clone(), [32, 24], &grey, Some(roi));
        let cut: Vec<f32> = (6..13)
            .flat_map(|y| full[y * 32 + 9..y * 32 + 20].to_vec())
            .collect();
        assert_eq!(part, cut, "{effect:?}");
    }
}
