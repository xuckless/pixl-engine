//! Parts of a grade that measures (Dehaze's light, Denoise's noise), with its
//! measurements kept and not: each is the whole render's bits, cut, and one
//! whose measurements are kept asks its input for the grown part alone. Held
//! against the same placement's own whole render.

use std::sync::Arc;

use pixl_engine::graph::cache::RenderCache;
use pixl_engine::graph::nodes::pixel_source::{CallerPixels, PixelSamples};
use pixl_engine::graph::*;
// The layout module has a `Placement` too.
use pixl_engine::graph::Placement;
use pixl_engine::{Rational, Threads, Time};
use serde_json::{Value as Json, json};

pub const W: u32 = 192;
pub const H: u32 = 128;

const fn part(x: i64, y: i64, width: u32, height: u32) -> Rect {
    Rect {
        x,
        y,
        width,
        height,
    }
}

const PARTS: [Rect; 4] = [
    part(80, 52, 24, 16),
    part(0, 0, 24, 16),
    part(168, 112, 24, 16),
    part(0, 0, 96, 64),
];

/// The part that warms a cache for the others.
const ANOTHER: Rect = part(60, 30, 40, 20);

pub fn exposure(stops: f32) -> Json {
    let none = json!({"r": 0.0, "g": 0.0, "b": 0.0});
    let one = json!({"r": 1.0, "g": 1.0, "b": 1.0});
    json!({"Primary": {"exposure": stops, "lift": none, "gamma": one, "gain": one,
        "contrast": 1.0, "contrast_pivot": 0.4, "saturation": 1.0, "hue_shift": 0.0}})
}

pub fn dehaze(amount: f32, radius: f32) -> Json {
    json!({"Dehaze": {"amount": amount, "radius": radius, "smoothing": null}})
}

pub fn sharpen(amount: f32) -> Json {
    json!({"Sharpen": {"amount": amount, "radius": 1.0, "detail": 0.5, "masking": 0.3}})
}

fn denoise() -> Json {
    json!({"Denoise": {"luminance": 0.6, "luminance_detail": 0.5, "colour": 0.8,
        "colour_detail": 0.5, "reach": 0.02}})
}

/// A `GradeOps` of `ops`, as node 3 of [`graph_of`].
pub fn graded(ops: &[Json]) -> Json {
    json!({"GradeOps": {"space": "LinearWorking", "ops": ops}})
}

/// Every case: its name, node 3, and whether it takes a mask.
pub fn cases() -> Vec<(&'static str, Json, bool)> {
    let blur = json!({"GaussianBlur": {"sigma": 1.5}});
    let mask = json!({"edge": null, "invert": false, "components": [{"mode": "Add",
        "opacity": 1.0, "invert": false, "refine": null, "smooth": 0.0, "contrast": 0.0,
        "shift": 0.0, "feather": {"radius": 0.05, "edge": "Zero"},
        "shape": {"RadialGradient": {"centre": {"x": 0.5, "y": 0.5},
            "radii": {"x": 0.7, "y": 0.4}, "rotation": 15.0, "feather": 0.4,
            "ramp": "Smoothstep"}}}]});
    let group = json!({"Masked": {"mask": mask, "opacity": 0.8,
        "ops": [blur, dehaze(0.3, 0.01)]}});
    let layer = json!({"name": "", "enabled": true, "opacity": 1.0, "mask": null,
        "blend": {"mode": "Normal", "space": "LinearWorking"},
        "stages": [{"space": "LinearWorking",
            "ops": [exposure(0.2), dehaze(0.4, 0.01), sharpen(0.8)]}]});
    vec![
        (
            "dehaze between ops",
            graded(&[exposure(0.2), blur, dehaze(0.4, 0.01), sharpen(0.8)]),
            false,
        ),
        (
            "denoise between ops",
            graded(&[exposure(0.2), denoise(), sharpen(0.8)]),
            false,
        ),
        (
            "two measures and one in a group",
            graded(&[dehaze(0.4, 0.01), group, denoise(), sharpen(0.8)]),
            false,
        ),
        (
            "an adjustment under a mask",
            json!({"Adjustment": {"layer": layer, "opacity": 0.9,
                "blend": {"mode": "Normal", "space": "LinearWorking"}}}),
            true,
        ),
    ]
}

fn node(id: u64, kind: Json, inputs: &[(&str, u64)]) -> Node {
    let kind: NodeKind =
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"));
    Node {
        uid: Uid(u128::from(id)),
        name: String::new(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: inputs
            .iter()
            .map(|(port, from)| Input {
                port: (*port).into(),
                from: Uid(u128::from(*from)),
            })
            .collect(),
    }
}

/// The source (1), a grade before (2) that shows what is asked of it, the
/// `subject` (3) and, for a mask, its luma (4).
fn graph_of(subject: &Json, masked: bool, before: f32) -> Graph {
    let source = json!({"PixelSource": {"key": "in",
        "colour": {"WorkingLinear": {"peak_nits": 203.0}}, "range": "Full", "alpha": "None"}});
    let inputs: &[(&str, u64)] = match (subject.get("Adjustment"), masked) {
        (Some(_), true) => &[("backdrop", 2), ("mask", 4)],
        (Some(_), false) => &[("backdrop", 2)],
        (None, _) => &[("image", 2)],
    };
    let mut nodes = vec![
        node(1, source, &[]),
        node(2, graded(&[exposure(before)]), &[("image", 1)]),
        node(3, subject.clone(), inputs),
    ];
    if masked {
        nodes.push(node(4, json!({"LumaToPlane": {}}), &[("image", 2)]));
    }
    Graph {
        nodes,
        outputs: vec![Output {
            name: "out".into(),
            from: Uid(3),
        }],
    }
}

/// A picture with haze, noise and an edge.
fn pixels() -> Arc<CallerPixels> {
    let samples = (0..W * H)
        .flat_map(|i| {
            let (x, y) = ((i % W) as f32, (i / W) as f32);
            let noise = (i.wrapping_mul(2_654_435_761) >> 24) as f32 / 255.0 - 0.5;
            let edge = if x + y > 170.0 { 0.25 } else { 0.0 };
            [
                0.25 + 0.5 * x / W as f32 + edge + 0.05 * noise,
                0.30 + 0.4 * y / H as f32 + 0.04 * noise,
                0.55 - 0.3 * x / W as f32 + 0.06 * noise,
            ]
        })
        .collect();
    Arc::new(CallerPixels {
        width: W,
        height: H,
        channels: 3,
        samples: PixelSamples::F32(samples),
    })
}

/// One case's renders: its samples' bits, and how much of node 2 was made.
pub struct Subject {
    given: Arc<CallerPixels>,
    placement: Placement,
}

impl Subject {
    pub fn new(placement: Placement) -> Subject {
        Subject {
            given: pixels(),
            placement,
        }
    }

    pub fn render(
        &self,
        subject: &Json,
        masked: bool,
        before: f32,
        roi: Option<Rect>,
        cache: Option<&Arc<RenderCache>>,
    ) -> (Vec<u32>, Option<u64>) {
        let mut resources = Resources::empty();
        resources.pixels.insert("in".into(), self.given.clone());
        let report = render(RenderRequest {
            graph: graph_of(subject, masked, before).into(),
            outputs: vec!["out".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi,
            scale: Rational { num: 1, den: 1 },
            placement: self.placement.clone(),
            threads: Threads::Scoped(4),
            limits: None,
            cancel: None,
            cache: cache.cloned(),
            resources,
        })
        .expect("renders");
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let bits = img.rgb.cpu().expect("on the host");
        let bits = bits.iter().map(|v| v.to_bits()).collect();
        let before = report.nodes.iter().find(|n| n.uid == Uid(2));
        (bits, before.and_then(|n| n.rect).map(|r| r.pixels() as u64))
    }
}

/// `whole`'s samples (three a pixel) of `roi`.
fn cut(whole: &[u32], roi: Rect) -> Vec<u32> {
    (0..roi.height as i64)
        .flat_map(|y| {
            let at = ((roi.y + y) * i64::from(W) + roi.x) as usize * 3;
            whole[at..at + roi.width as usize * 3].iter().copied()
        })
        .collect()
}

/// Every case, part and state of the cache.
pub fn every_part_is_the_whole_cut(placement: Placement) {
    let subject = Subject::new(placement);
    let all = u64::from(W * H);
    for (name, node, masked) in cases() {
        let (whole, _) = subject.render(&node, masked, 0.1, None, None);
        for roi in PARTS {
            let want = cut(&whole, roi);
            // Whether there is a cache, and what is rendered into it first,
            // which keeps the measurements.
            let states: [(&str, bool, Option<Option<Rect>>); 4] = [
                ("no cache", false, None),
                ("an empty cache", true, None),
                ("warmed by the whole", true, Some(None)),
                ("warmed by another part", true, Some(Some(ANOTHER))),
            ];
            for (state, cached, warm) in states {
                let cache = cached.then(|| RenderCache::new(1 << 28));
                if let Some(first) = warm {
                    subject.render(&node, masked, 0.1, first, cache.as_ref());
                }
                let (got, asked) = subject.render(&node, masked, 0.1, Some(roi), cache.as_ref());
                assert!(got == want, "{name}, {roi:?}, {state}");
                let asked = asked.expect("node 2 is made");
                assert_eq!(
                    asked < all,
                    warm.is_some(),
                    "{name}, {roi:?}, {state}: {asked} px"
                );
            }
        }
    }
}
