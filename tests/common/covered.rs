//! A picture wholly under an opaque one is not made, on whichever device the
//! caller places the nodes.

use pixl_engine::graph::nodes::comp::alpha_to_plane::AlphaToPlane;
use pixl_engine::graph::nodes::composite::Composite;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    ColourState, Graph, Input, Node, NodeKind, NodeReport, Output, Placement, Rect, Referred,
    RenderCache, RenderRequest, RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{Blend, BlendMode, GradeSpace, Rational, Threads, Time};

const CANVAS: Rect = Rect {
    x: 0,
    y: 0,
    width: 32,
    height: 24,
};

const TOP: [f32; 3] = [0.8, 0.3, 0.1];

pub fn node(uid: u128, kind: NodeKind, inputs: &[(&str, u128)]) -> Node {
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

pub fn solid(uid: u128, rect: Rect, rgb: [f32; 3], alpha: f32) -> Node {
    node(
        uid,
        NodeKind::Solid(Solid {
            rect,
            rgb,
            alpha,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        }),
        &[],
    )
}

pub fn over(uid: u128, mode: BlendMode, opacity: f32, inputs: &[(&str, u128)]) -> Node {
    node(
        uid,
        NodeKind::Composite(Composite {
            blend: Blend {
                mode,
                space: GradeSpace::LinearWorking,
            },
            opacity,
        }),
        inputs,
    )
}

/// `nodes`' picture of node `out` on `roi`: its colour and alpha as bits, and
/// the reports.
pub fn drawn(
    nodes: Vec<Node>,
    out: u128,
    roi: Rect,
    resources: Resources,
    placement: &Placement,
    cache: Option<std::sync::Arc<RenderCache>>,
) -> (Value, Vec<u32>, Vec<NodeReport>) {
    let report = render(RenderRequest {
        graph: std::sync::Arc::new(Graph {
            nodes,
            outputs: vec![Output {
                name: "out".into(),
                from: Uid(out),
            }],
        }),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: Some(roi),
        scale: Rational { num: 1, den: 1 },
        placement: placement.clone(),
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache,
        resources,
    })
    .expect("renders");
    let value = report.outputs[0].1.clone();
    let Value::Image(img) = &value else {
        panic!("an image");
    };
    // Colour, then the alpha plane, where there is one.
    let bits = [Some(&img.rgb), img.alpha.as_ref()]
        .into_iter()
        .flatten()
        .flat_map(|plane| plane.cpu().expect("on the host"))
        .map(|v| v.to_bits())
        .collect();
    (value, bits, report.nodes)
}

/// Node 5 lays node 4 on node 3 (a part solid over a full one). The same
/// picture comes with node 4 pinned to its own value, which states nothing
/// and so covers nothing; only a plain, whole, opaque cover leaves node 3
/// unmade.
pub fn a_covered_picture_is_not_made(placement: &Placement) {
    let short = Rect {
        width: CANVAS.width - 1,
        ..CANVAS
    };
    let inside = Rect::new(3, 2, 20, 15);
    // The name; node 2's alpha; node 4's rectangle and alpha; node 5's mode,
    // opacity and whether it is masked; the region; and whether node 3 is
    // left unmade.
    let normal = BlendMode::Normal;
    let cases = [
        ("plain", 1.0, CANVAS, 1.0, normal, 1.0, false, CANVAS, true),
        ("region", 1.0, short, 1.0, normal, 1.0, false, inside, true),
        (
            "pixel short",
            1.0,
            short,
            1.0,
            normal,
            1.0,
            false,
            CANVAS,
            false,
        ),
        (
            "faded", 1.0, CANVAS, 1.0, normal, 0.999, false, CANVAS, false,
        ),
        (
            "multiply",
            1.0,
            CANVAS,
            1.0,
            BlendMode::Multiply,
            1.0,
            false,
            CANVAS,
            false,
        ),
        ("masked", 1.0, CANVAS, 1.0, normal, 1.0, true, CANVAS, false),
        (
            "over alpha",
            1.0,
            CANVAS,
            0.5,
            normal,
            1.0,
            false,
            CANVAS,
            false,
        ),
        (
            "under alpha",
            0.5,
            CANVAS,
            1.0,
            normal,
            1.0,
            false,
            CANVAS,
            false,
        ),
    ];
    for (name, below, rect, alpha, mode, opacity, masked, roi, unmade) in cases {
        let graph = || {
            let mut inputs = vec![("under", 3), ("over", 4)];
            if masked {
                inputs.push(("mask", 6));
            }
            let mut nodes = vec![
                solid(1, CANVAS, [0.1, 0.2, 0.3], 1.0),
                solid(2, Rect::new(5, 4, 22, 17), [0.2, 0.9, 0.4], below),
                over(3, normal, 1.0, &[("under", 1), ("over", 2)]),
                solid(4, rect, TOP, alpha),
                over(5, mode, opacity, &inputs),
            ];
            if masked {
                nodes.push(node(
                    6,
                    NodeKind::AlphaToPlane(AlphaToPlane {}),
                    &[("image", 1)],
                ));
            }
            nodes
        };
        let run = |out, roi, cache| drawn(graph(), out, roi, Resources::empty(), placement, cache);
        let (_, bits, nodes) = run(5, roi, None);
        let made = |uid| nodes.iter().any(|n| n.uid == Uid(uid));
        assert_eq!(!made(3), unmade, "{name}");
        let top = nodes
            .iter()
            .find(|n| n.uid == Uid(5))
            .expect("the composite");
        assert_eq!(
            top.detail.as_deref() == Some("covers what is under it"),
            unmade,
            "{name}"
        );
        let cache = RenderCache::new(1 << 22);
        cache.pin(Uid(4), run(4, CANVAS.intersect(rect), None).0);
        let (_, pinned, nodes) = run(5, roi, Some(cache));
        assert!(nodes.iter().any(|n| n.uid == Uid(3)), "{name}");
        assert_eq!(bits, pinned, "{name}");
        if unmade {
            // The cover itself, opaque.
            let want: Vec<u32> = TOP
                .repeat(roi.pixels())
                .into_iter()
                .chain(vec![1.0; roi.pixels()])
                .map(f32::to_bits)
                .collect();
            assert_eq!(bits, want, "{name}");
        }
    }
}
