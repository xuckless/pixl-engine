//! `changed_rect` of an edit to one item of a list (`Boxes`, `Shapes`,
//! `Sprites`) or to a layer's opacity: the rectangle is small, and outside it
//! the two pictures rendered whole are the same bits.

use std::sync::Arc;

use pixl_engine::graph::nodes::boxes::{BoxShape, Boxes, Shadow};
use pixl_engine::graph::nodes::composite::Composite;
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::nodes::shapes::{Shape, Shapes};
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::nodes::sprites::{Sprite, Sprites};
use pixl_engine::graph::{
    ColourState, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred, RenderRequest,
    RenderSpan, Resources, Uid, Value, changed_rect, render,
};
use pixl_engine::*;

const W: u32 = 96;
const H: u32 = 80;
const FULL: Rect = Rect {
    x: 0,
    y: 0,
    width: W,
    height: H,
};

fn node(uid: u128, kind: NodeKind, inputs: &[(&str, u128)]) -> Node {
    Node {
        uid: Uid(uid),
        name: String::new(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: inputs
            .iter()
            .map(|&(port, from)| Input {
                port: port.into(),
                from: Uid(from),
            })
            .collect(),
    }
}

fn solid(rect: Rect, red: f32) -> NodeKind {
    NodeKind::Solid(Solid {
        rect,
        rgb: [red, 0.3, 0.4],
        alpha: 1.0,
        colour: ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        },
    })
}

/// A ground (node 1), `over` on it (node 2), output `out`.
fn on_ground(over: NodeKind, inputs: &[(&str, u128)], mut also: Vec<Node>) -> Graph {
    also.push(node(1, solid(FULL, 0.1), &[]));
    also.push(node(2, over, inputs));
    Graph {
        nodes: also,
        outputs: vec![Output {
            name: "out".into(),
            from: Uid(2),
        }],
    }
}

fn request(graph: Graph, picture: &Arc<CallerPixels>) -> RenderRequest {
    let mut resources = Resources::empty();
    resources.pixels.insert("p".into(), picture.clone());
    RenderRequest {
        graph: graph.into(),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    }
}

/// The picture's colour then alpha, on the canvas.
fn drawn(req: RenderRequest) -> (Vec<u32>, Vec<u32>) {
    let report = render(req).expect("renders");
    let Value::Image(image) = &report.outputs[0].1 else {
        panic!("an image");
    };
    assert_eq!(image.rect, FULL);
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    // No alpha plane is alpha 1.
    let alpha = match &image.alpha {
        Some(alpha) => bits(alpha.cpu().expect("on the host")),
        None => vec![1.0f32.to_bits(); FULL.pixels()],
    };
    (bits(image.rgb.cpu().expect("on the host")), alpha)
}

fn holds(name: &str, before: Graph, after: Graph, picture: &Arc<CallerPixels>) {
    let rect = changed_rect(
        &request(before.clone(), picture),
        &request(after.clone(), picture),
    )
    .expect("two drawings");
    assert!(!rect.is_empty(), "{name}");
    assert!(rect.pixels() * 4 < FULL.pixels(), "{name}: {rect:?}");
    let old = drawn(request(before, picture));
    let new = drawn(request(after, picture));
    assert!(old != new, "{name}: nothing differs");
    for i in 0..FULL.pixels() {
        let (x, y) = (i as i64 % i64::from(W), i as i64 / i64::from(W));
        let at = Rect::new(x, y, 1, 1);
        if rect.intersect(at) != at {
            assert_eq!(
                old.0[i * 3..i * 3 + 3],
                new.0[i * 3..i * 3 + 3],
                "{name} {at:?}"
            );
            assert_eq!(old.1[i], new.1[i], "{name} {at:?}");
        }
    }
}

fn square(x: f32, y: f32, side: f32) -> Shape {
    let corners = [[x, y], [x + side, y], [x + side, y + side], [x, y + side]];
    let knots = corners.map(|[x, y]| Knot {
        anchor: [x, y],
        in_ctrl: [x, y],
        out_ctrl: [x, y],
    });
    Shape {
        path: VectorPath {
            subpaths: vec![Subpath {
                closed: true,
                knots: knots.to_vec(),
                op: PathOp::Combine,
            }],
            fill_rule: FillRule::NonZero,
            inverted: false,
        },
        fill: Some(VectorPaint::Solid([0.9, 0.5, 0.1])),
        stroke: None,
        opacity: 0.8,
    }
}

#[test]
fn an_edit_of_one_item_changes_its_own_rectangle() {
    let picture = Arc::new(CallerPixels {
        width: 8,
        height: 6,
        channels: 4,
        samples: PixelSamples::F32((0..8 * 6 * 4).map(|i| (i % 7) as f32 / 7.0).collect()),
    });

    let card = |k: u32, red: f32| BoxShape {
        rect: [4.5 + 30.0 * f64::from(k), 5.25, 20.0, 14.0],
        radii: [3.0; 4],
        fill: Some([red, 0.2, 0.3, 0.9]),
        border: None,
        shadow: Some(Shadow {
            offset: [2.0, 3.0],
            sigma: 1.5,
            spread: 1.0,
            colour: [0.0, 0.0, 0.0, 0.5],
        }),
    };
    let boxes = |cards: Vec<BoxShape>| {
        let kind = NodeKind::Boxes(Boxes {
            width: W,
            height: H,
            boxes: cards,
        });
        on_ground(kind, &[("under", 1)], Vec::new())
    };
    let two = || boxes(vec![card(0, 0.2), card(1, 0.2)]);
    let lit = boxes(vec![card(0, 0.2), card(1, 0.8)]);
    holds("a card lit", two(), lit, &picture);
    let three = boxes(vec![card(0, 0.2), card(1, 0.2), card(2, 0.2)]);
    holds("a card added", two(), three, &picture);
    holds("a card removed", two(), boxes(vec![card(0, 0.2)]), &picture);

    let shapes = |list: Vec<Shape>| {
        let kind = NodeKind::Shapes(Shapes {
            width: W,
            height: H,
            shapes: list.into_iter().map(Into::into).collect(),
        });
        on_ground(kind, &[("under", 1)], Vec::new())
    };
    let pair = || shapes(vec![square(5.0, 5.0, 12.0), square(40.0, 30.0, 12.0)]);
    let dragged = shapes(vec![square(5.0, 5.0, 12.0), square(44.5, 33.0, 12.0)]);
    holds("a shape dragged", pair(), dragged, &picture);
    let one = shapes(vec![square(5.0, 5.0, 12.0)]);
    holds("a shape removed", pair(), one, &picture);

    let source = || {
        let kind = NodeKind::PixelSource(PixelSource {
            key: "p".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::Straight,
        });
        vec![node(3, kind, &[])]
    };
    let sprite = |x: f64, opacity: f32| Sprite {
        picture: 0,
        part: None,
        transform: [1.5, 0.0, 0.0, 1.5, x, 10.25],
        opacity,
    };
    let sprites = |list: Vec<Sprite>| {
        let kind = NodeKind::Sprites(Sprites {
            width: W,
            height: H,
            resampler: Resampler::Bilinear,
            sprites: list,
        });
        on_ground(kind, &[("under", 1), ("pictures", 3)], source())
    };
    let both = || sprites(vec![sprite(5.0, 1.0), sprite(50.0, 1.0)]);
    let moved = sprites(vec![sprite(5.0, 1.0), sprite(55.5, 1.0)]);
    holds("a sprite moved", both(), moved, &picture);
    let faded = sprites(vec![sprite(5.0, 0.5), sprite(50.0, 1.0)]);
    holds("a sprite faded", both(), faded, &picture);
    let more = sprites(vec![sprite(5.0, 1.0), sprite(50.0, 1.0), sprite(70.0, 1.0)]);
    holds("a sprite added", both(), more, &picture);

    let layer = |opacity: f32| {
        let kind = NodeKind::Composite(Composite {
            blend: Blend {
                mode: BlendMode::Normal,
                space: GradeSpace::LinearWorking,
            },
            opacity,
        });
        let over = node(3, solid(Rect::new(8, 9, 20, 12), 0.9), &[]);
        on_ground(kind, &[("under", 1), ("over", 3)], vec![over])
    };
    holds("a layer's opacity", layer(0.8), layer(0.3), &picture);
}
