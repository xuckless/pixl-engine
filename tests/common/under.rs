//! Layers under one that changes, over a different region each render, on
//! whichever device the caller places them.

use pixl_engine::graph::nodes::composite::Composite;
use pixl_engine::graph::nodes::document::{path_literal::PathLiteral, vector_fill::VectorFill};
use pixl_engine::graph::nodes::grade_ops::GradeOps;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    ColourState, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred, RenderCache,
    RenderRequest, RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{
    Blend, BlendMode, FillRule, GaussianBlur, GradeOp, GradeSpace, Knot, PathOp, Rational, Subpath,
    Threads, Time, VectorPaint, VectorPath,
};

const CANVAS: [u32; 2] = [48, 32];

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

fn solid(uid: u128, rect: Rect, rgb: [f32; 3], alpha: f32) -> Node {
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

fn over(uid: u128, under: u128, laid: u128) -> Node {
    node(
        uid,
        NodeKind::Composite(Composite {
            blend: Blend {
                mode: BlendMode::Normal,
                space: GradeSpace::LinearWorking,
            },
            opacity: 0.9,
        }),
        &[("under", under), ("over", laid)],
    )
}

/// Six layers: three solids (the second of colour `lower`), a blur of the
/// picture so far between them, and on top a filled rectangle whose left edge
/// is at `left`. Node 10 is the picture under that one.
fn layered(lower: [f32; 3], left: f32) -> Graph {
    let [w, h] = CANVAS;
    let knot = |x, y| Knot {
        anchor: [x, y],
        in_ctrl: [x, y],
        out_ctrl: [x, y],
    };
    let right = left + 20.0;
    let path = VectorPath {
        subpaths: vec![Subpath {
            closed: true,
            knots: vec![
                knot(left, 5.0),
                knot(right, 7.0),
                knot(right, 25.0),
                knot(left, 22.0),
            ],
            op: PathOp::Combine,
        }],
        fill_rule: FillRule::NonZero,
        inverted: false,
    };
    let blur = GradeOps {
        space: GradeSpace::LinearWorking,
        ops: vec![GradeOp::GaussianBlur(GaussianBlur { sigma: 1.7 })],
    };
    let nodes = vec![
        solid(1, Rect::new(0, 0, w, h), [0.1, 0.2, 0.3], 1.0),
        solid(2, Rect::new(5, 4, 22, 17), [0.8, 0.3, 0.1], 0.7),
        over(3, 1, 2),
        solid(4, Rect::new(17, 11, 25, 16), lower, 0.6),
        over(5, 3, 4),
        node(6, NodeKind::GradeOps(blur), &[("image", 5)]),
        solid(7, Rect::new(2, 19, 15, 11), [0.9, 0.9, 0.2], 0.5),
        over(8, 6, 7),
        solid(9, Rect::new(30, 2, 14, 12), [0.2, 0.7, 0.9], 0.8),
        over(10, 8, 9),
        node(11, NodeKind::PathLiteral(PathLiteral { path }), &[]),
        node(
            12,
            NodeKind::VectorFill(VectorFill {
                canvas: CANVAS,
                paint: VectorPaint::Solid([0.6, 0.3, 0.1]),
            }),
            &[("geometry", 11)],
        ),
        over(13, 10, 12),
    ];
    Graph {
        nodes,
        outputs: vec![Output {
            name: "out".into(),
            from: Uid(13),
        }],
    }
}

/// With a cache, a change on top draws the layers under it once more, whole,
/// and then no more; a change lower down is seen. Every render is the one
/// without a cache, in a cache too small for the picture too.
pub fn a_change_on_top_leaves_the_layers_under_it(placement: &Placement) {
    const BLUE: [f32; 3] = [0.1, 0.1, 0.9];
    const RED: [f32; 3] = [0.9, 0.1, 0.1];
    // The lower colour, the top's left edge, the region, and whether nothing
    // under the top layer is made for it.
    let renders = [
        (BLUE, 3.0, Rect::new(4, 3, 16, 12), false),
        (BLUE, 6.0, Rect::new(20, 10, 18, 14), false),
        (BLUE, 9.0, Rect::new(0, 0, 12, 10), true),
        (BLUE, 12.0, Rect::new(30, 18, 18, 14), true),
        (RED, 12.0, Rect::new(8, 8, 24, 16), false),
        (RED, 15.0, Rect::new(2, 12, 20, 10), false),
        (RED, 18.0, Rect::new(25, 2, 15, 20), true),
    ];
    // The whole picture is 48 × 32 × 16 = 24 576 bytes.
    for (budget, fits) in [(1 << 22, true), (1000, false)] {
        let cache = RenderCache::new(budget);
        for (k, (lower, left, roi, kept)) in renders.into_iter().enumerate() {
            let run = |cache| {
                let report = render(RenderRequest {
                    graph: layered(lower, left),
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
                    resources: Resources::empty(),
                })
                .expect("renders");
                let Value::Image(img) = &report.outputs[0].1 else {
                    panic!("an image");
                };
                let bits: Vec<u32> = img
                    .rgb
                    .cpu()
                    .expect("on the host")
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                (bits, report.nodes)
            };
            let what = format!("budget {budget}, render {k}");
            let (cached, nodes) = run(Some(cache.clone()));
            assert_eq!(cached, run(None).0, "{what}");
            if fits && kept {
                // What is reported under the top layer came from the cache.
                let mut beneath = nodes.iter().filter(|n| n.uid.0 <= 10);
                assert!(beneath.all(|n| n.cache_hit), "{what}");
                assert!(nodes.iter().any(|n| n.uid == Uid(10)), "{what}");
            }
        }
    }
}
