//! Frame effects, an Adjustment's Dissolve and the bounds on their parameters,
//! against closed forms on small synthetic pictures (CPU).

use std::collections::HashMap;
use std::sync::Arc;

use pixl_engine::graph::nodes::pixel_source::{CallerPixels, PixelSamples};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, Rect, RenderRequest, RenderSpan, Resources,
    Uid, Value, render,
};
use pixl_engine::{PixlError, Rational, Threads, Time};
use serde_json::{Value as Json, json};

/// `rgb` as linear PixlRGB, three equal channels of `value(x, y)`.
fn picture(w: u32, h: u32, value: impl Fn(u32, u32) -> f32) -> Arc<CallerPixels> {
    Arc::new(CallerPixels {
        width: w,
        height: h,
        channels: 3,
        samples: PixelSamples::F32(
            (0..h)
                .flat_map(|y| (0..w).map(move |x| (x, y)))
                .flat_map(|(x, y)| [value(x, y); 3])
                .collect(),
        ),
    })
}

fn node(uid: u64, kind: Json, edges: &[(&str, u64)]) -> Node {
    Node {
        uid: Uid(uid.into()),
        name: format!("n{uid}"),
        kind: serde_json::from_value::<NodeKind>(kind.clone())
            .unwrap_or_else(|e| panic!("{kind}: {e}"))
            .into(),
        curves: Vec::new(),
        inputs: edges
            .iter()
            .map(|(port, from)| Input {
                port: (*port).to_string(),
                from: Uid((*from).into()),
            })
            .collect(),
    }
}

fn source(uid: u64, key: &str) -> Node {
    node(
        uid,
        json!({"PixelSource": {"key": key, "colour": {"WorkingLinear": {"peak_nits": 203.0}},
            "range": "Full", "alpha": "None"}}),
        &[],
    )
}

/// The red channel of node `out` over `roi`.
fn red(
    nodes: Vec<Node>,
    out: u64,
    pixels: &[(&str, Arc<CallerPixels>)],
    roi: Option<Rect>,
) -> Result<Vec<f32>, PixlError> {
    Ok(rgb(nodes, out, pixels, roi)?
        .into_iter()
        .step_by(3)
        .collect())
}

/// Node `out`'s colour over `roi`.
fn rgb(
    nodes: Vec<Node>,
    out: u64,
    pixels: &[(&str, Arc<CallerPixels>)],
    roi: Option<Rect>,
) -> Result<Vec<f32>, PixlError> {
    let report = render(RenderRequest {
        graph: Arc::new(Graph {
            nodes,
            outputs: vec![Output {
                name: "out".into(),
                from: Uid(out.into()),
            }],
        }),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(3),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files: HashMap::new(),
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: pixels
                .iter()
                .map(|(k, p)| ((*k).to_string(), p.clone()))
                .collect(),
        },
    })?;
    match &report.outputs[0].1 {
        Value::Image(i) => Ok(i.rgb.cpu()?.to_vec()),
        other => panic!("expected an image, got {other:?}"),
    }
}

/// One effect over the picture `src`.
fn effect(kind: Json, src: &Arc<CallerPixels>, roi: Option<Rect>) -> Result<Vec<f32>, PixlError> {
    red(
        vec![source(1, "a"), node(2, kind, &[("image", 1)])],
        2,
        &[("a", src.clone())],
        roi,
    )
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-5, "{what}: pixel {i} is {g}, not {w}");
    }
}

#[test]
fn light_rays_screen_the_mean_of_the_taps_behind() {
    let impulse = picture(8, 1, |x, _| if x == 2 { 0.8 } else { 0.0 });
    let rays = json!({"LightRays": {"direction": [1.0, 0.0], "length": 4.0, "strength": 1.0}});
    // Four taps a pixel apart: the impulse is one of them at x = 2..=5, a
    // mean of 0.2; over itself screen(0.8, 0.2) = 1 − 0.2·0.8.
    let want = [0.0, 0.0, 0.84, 0.2, 0.2, 0.2, 0.0, 0.0];
    let full = effect(rays.clone(), &impulse, None).unwrap();
    close(&full, &want, "rays");
    let cut = effect(rays, &impulse, Some(Rect::new(3, 0, 4, 1))).unwrap();
    close(&cut, &want[3..7], "a region is the cut");
}

#[test]
fn a_shift_by_displacement_or_mesh_is_a_translation() {
    let ramp = picture(8, 1, |x, _| x as f32 / 8.0);
    // Two pixels: a map of 1 shifts by scale / 2, a mesh offset of 0.25 by a
    // quarter of the width; the edge is held.
    let want: Vec<f32> = (0..8).map(|x| (x + 2).min(7) as f32 / 8.0).collect();
    let mesh = json!({"MeshWarp": {"cols": 1, "rows": 1, "offsets": [[0.25, 0.0]]}});
    close(&effect(mesh, &ramp, None).unwrap(), &want, "mesh");
    let displaced = red(
        vec![
            source(1, "a"),
            source(2, "map"),
            node(
                3,
                json!({"Displacement": {"scale": 4.0}}),
                &[("image", 1), ("map", 2)],
            ),
        ],
        3,
        &[("a", ramp), ("map", picture(8, 1, |_, _| 1.0))],
        None,
    )
    .unwrap();
    close(&displaced, &want, "displacement");
}

#[test]
fn a_flare_ghost_adds_its_gain_times_the_lights_luma() {
    let grey = picture(64, 64, |_, _| 0.5);
    let flare = json!({"LensFlare": {"centre": [0.0, 0.0], "strength": 1.0, "ghosts": 1}});
    let got = effect(flare, &grey, None).unwrap();
    // One ghost halfway from the light to its mirror: centred (32, 32),
    // radius 64 · 0.1 · (1 − 0.6 · 0.5), gain 1 − 0.5 · 0.5.
    let r = 64.0 * 0.10 * 0.7_f64;
    let q = 0.5 / (r * r);
    let at = 0.5 + (0.75 * 0.5 * (1.0 - q) * (1.0 - q)) as f32;
    close(&got[32 * 64 + 32..][..1], &[at], "the ghost's centre");
    assert_eq!(got[0], 0.5, "past every ghost");
}

#[test]
fn a_glow_of_a_flat_picture_screens_it_with_itself() {
    let grey = picture(9, 7, |_, _| 0.5);
    let glow = json!({"Glow": {"radius": 1.0, "strength": 0.4, "colour": null}});
    // screen(0.5, 0.4 · 0.5) = 1 − 0.5 · 0.8.
    close(&effect(glow, &grey, None).unwrap(), &[0.6; 63], "glow");
}

/// SplitMix64 (Steele, Lea and Flood 2014).
fn split_mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// SplitMix64 of a pixel's index, as `BlendMode::Dissolve` states it.
fn dissolve_fraction(pixel: u64) -> f32 {
    (split_mix(pixel) >> 40) as f32 / (1u32 << 24) as f32
}

/// The frame effects' key of several numbers: SplitMix64 folded over them.
fn key(parts: &[u64]) -> u64 {
    parts
        .iter()
        .fold(0x2545_f491_4f6c_dd1d, |h, p| split_mix(h ^ split_mix(*p)))
}

/// A number's draw in `0..1`: the top 53 bits of its SplitMix64.
fn fraction(x: u64) -> f64 {
    (split_mix(x) >> 11) as f64 / (1u64 << 53) as f64
}

/// At a pixel on every octave's lattice (cell `scale / 2^k`) the noise is the
/// octaves' lattice values, weighted by `gain^k` and normalised; half way
/// between two lattice points it is their mean. It multiplies the colour.
#[test]
fn fractal_noise_is_its_lattice_values_weighted_by_the_gain() {
    let flat = picture(9, 9, |_, _| 0.8);
    let noise = json!({"FractalNoise": {"seed": 11, "octaves": 2, "scale": 4.0, "gain": 0.5,
        "animation": "Still"}});
    let got = effect(noise, &flat, None).unwrap();
    let lattice = |octave: u64, x: u64, y: u64| fraction(key(&[key(&[11, octave]), x, y]));
    let both = |first: f64, x: u64, y: u64| ((first + 0.5 * lattice(1, x / 2, y / 2)) / 1.5) * 0.8;
    for (x, y) in [(0, 0), (4, 0), (8, 4), (4, 8)] {
        let want = both(lattice(0, x / 4, y / 4), x, y) as f32;
        close(&[got[(y * 9 + x) as usize]], &[want], "a lattice point");
    }
    let mean = (lattice(0, 0, 0) + lattice(0, 1, 0)) / 2.0;
    close(&[got[2]], &[both(mean, 2, 0) as f32], "half way");
}

/// Row y glitches when its draw is under `amount`, shifts by up to width/8
/// (wrapped) and reads red and blue `round(amount·width/16)` either side.
#[test]
fn a_glitched_row_is_shifted_and_split_and_a_clean_one_is_left() {
    let ramp = picture(32, 16, |x, _| x as f32 / 32.0);
    let glitch = json!({"Glitch": {"amount": 0.5, "seed": 7}});
    let nodes = vec![source(1, "a"), node(2, glitch, &[("image", 1)])];
    let got = rgb(nodes, 2, &[("a", ramp)], None).unwrap();
    let want: Vec<f32> = (0..16u64)
        .flat_map(|y| {
            let on = fraction(key(&[7, y])) < 0.5;
            let u = fraction(key(&[7, 0x676c_6974, y]));
            let (shift, split) = if on {
                (((u - 0.5) * 8.0).round() as i64, 1)
            } else {
                (0, 0)
            };
            (0..32i64).flat_map(move |x| {
                [-split, 0, split].map(|d| (x - shift + d).rem_euclid(32) as f32 / 32.0)
            })
        })
        .collect();
    close(&got, &want, "glitch");
}

/// An Adjustment's own Dissolve is each pixel's choice, not a mix, and a
/// region chooses as the frame does.
#[test]
fn an_adjustments_dissolve_takes_or_keeps_each_pixel() {
    let grey = picture(32, 16, |_, _| 0.25);
    let layer = json!({"name": "up", "enabled": true, "opacity": 1.0, "mask": null,
        "blend": {"mode": "Normal", "space": "LinearWorking"},
        "stages": [{"space": "LinearWorking", "ops": [{"Primary": {"exposure": 1.0,
            "lift": {"r": 0.0, "g": 0.0, "b": 0.0}, "gamma": {"r": 1.0, "g": 1.0, "b": 1.0},
            "gain": {"r": 1.0, "g": 1.0, "b": 1.0}, "contrast": 1.0, "contrast_pivot": 0.18,
            "saturation": 1.0, "hue_shift": 0.0}}]}]});
    let kind = json!({"Adjustment": {"layer": layer, "opacity": 0.5,
        "blend": {"mode": "Dissolve", "space": "LinearWorking"}}});
    let run = |roi| {
        red(
            vec![source(1, "a"), node(2, kind.clone(), &[("backdrop", 1)])],
            2,
            &[("a", grey.clone())],
            roi,
        )
        .unwrap()
    };
    let want = |x: u64, y: u64| {
        if dissolve_fraction(y * 32 + x) < 0.5 {
            0.5
        } else {
            0.25
        }
    };
    let full: Vec<f32> = (0..16)
        .flat_map(|y| (0..32).map(move |x| want(x, y)))
        .collect();
    close(&run(None), &full, "dissolve");
    let part: Vec<f32> = (3..9)
        .flat_map(|y| (5..25).map(move |x| want(x, y)))
        .collect();
    close(&run(Some(Rect::new(5, 3, 20, 6))), &part, "a region");
}

#[test]
fn a_parameter_that_sizes_a_table_or_a_loop_is_bounded_by_field() {
    let grey = picture(8, 8, |_, _| 0.5);
    for (kind, field) in [
        (
            json!({"LensFlare": {"centre": [0.5, 0.5], "strength": 1.0, "ghosts": u32::MAX}}),
            "ghosts",
        ),
        (
            json!({"FractalNoise": {"seed": 1, "octaves": u32::MAX, "scale": 4.0, "gain": 0.5,
                "animation": "Still"}}),
            "octaves",
        ),
        (
            json!({"Glow": {"radius": 1e9, "strength": 1.0, "colour": null}}),
            "radius",
        ),
        (
            json!({"LightRays": {"direction": [1.0, 0.0], "length": 4294967296.0_f64,
                "strength": 1.0}}),
            "length",
        ),
    ] {
        match effect(kind, &grey, None) {
            Err(PixlError::InvalidRequest { field: got, .. }) => {
                assert!(got.ends_with(field), "{got} for {field}")
            }
            other => panic!("{field}: {other:?}"),
        }
    }
    for sigma in [1001.0, 1e30_f64] {
        let blurred = red(
            vec![
                source(1, "a"),
                node(2, json!({"AlphaToPlane": {}}), &[("image", 1)]),
                node(3, json!({"PlaneBlur": {"sigma": sigma}}), &[("plane", 2)]),
                node(4, json!({"SetAlpha": {}}), &[("image", 1), ("plane", 3)]),
            ],
            4,
            &[("a", grey.clone())],
            None,
        );
        match blurred {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert!(field.ends_with("sigma"), "{field}")
            }
            other => panic!("sigma {sigma}: {other:?}"),
        }
    }
}
