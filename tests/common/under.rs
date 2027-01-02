//! Layered pictures: the layers under one that changes, over a different
//! region each render, and the rectangle a stack is made on, on whichever
//! device the caller places them.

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
                    graph: layered(lower, left).into(),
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

/// A filled rectangle, `200 + k`, of the path `100 + k`.
fn filled(k: u128, [x0, y0, x1, y1]: [f32; 4]) -> [Node; 2] {
    let knot = |x, y| Knot {
        anchor: [x, y],
        in_ctrl: [x, y],
        out_ctrl: [x, y],
    };
    let path = VectorPath {
        subpaths: vec![Subpath {
            closed: true,
            knots: vec![knot(x0, y0), knot(x1, y0), knot(x1, y1), knot(x0, y1)],
            op: PathOp::Combine,
        }],
        fill_rule: FillRule::NonZero,
        inverted: false,
    };
    [
        node(100 + k, NodeKind::PathLiteral(PathLiteral { path }), &[]),
        node(
            200 + k,
            NodeKind::VectorFill(VectorFill {
                canvas: CANVAS,
                paint: VectorPaint::Solid([0.1 * k as f32, 0.5, 0.3]),
            }),
            &[("geometry", 100 + k)],
        ),
    ]
}

/// A stack of shapes spread over the page is made on the rectangle it ends at
/// from its first step, a group inside it on its own ink alone, and both are
/// the pictures made alone (each step an output), with a cache or without.
pub fn a_stack_is_made_on_one_rectangle(placement: &Placement) {
    let [w, h] = CANVAS;
    let page = Rect::new(0, 0, w, h);
    // The first step: dissolved over nothing, smaller than the page.
    let dot = Rect::new(20, 10, 8, 6);
    // The group's three shapes, each grown by the canvas pixel a fill is.
    let group = Rect::new(3, 19, 12, 12);
    let stack = |left: f32| {
        let dissolve = Composite {
            blend: Blend {
                mode: BlendMode::Dissolve,
                space: GradeSpace::LinearWorking,
            },
            opacity: 0.5,
        };
        let mut nodes = vec![
            solid(1, dot, [0.8, 0.3, 0.1], 1.0),
            node(10, NodeKind::Composite(dissolve), &[("over", 1)]),
        ];
        for (k, shape) in [
            (1, [2.0, 2.0, 8.0, 8.0]),
            (2, [38.0, 22.0, 44.0, 28.0]),
            (3, [left, 4.0, left + 6.0, 12.0]),
            (4, [4.0, 20.0, 8.0, 24.0]),
            (5, [10.0, 22.0, 14.0, 28.0]),
            (6, [6.0, 24.0, 12.0, 30.0]),
        ] {
            nodes.extend(filled(k, shape));
        }
        // The page's chain, 10 to 13; the group, 20 and 21, laid on it by 14.
        nodes.extend([
            over(11, 10, 201),
            over(12, 11, 202),
            over(13, 12, 203),
            over(20, 204, 205),
            over(21, 20, 206),
            over(14, 13, 21),
        ]);
        nodes
    };
    let run = |left: f32, alone: bool, cache: Option<std::sync::Arc<RenderCache>>| {
        let mut outputs = vec![Output {
            name: "14".into(),
            from: Uid(14),
        }];
        if alone {
            outputs.extend([10, 11, 12, 13, 20, 21].map(|uid: u128| Output {
                name: uid.to_string(),
                from: Uid(uid),
            }));
        }
        let report = render(RenderRequest {
            outputs: outputs.iter().map(|o| o.name.clone()).collect(),
            graph: std::sync::Arc::new(Graph {
                nodes: stack(left),
                outputs,
            }),
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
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
        let bits: Vec<u32> = [Some(&img.rgb), img.alpha.as_ref()]
            .into_iter()
            .flatten()
            .flat_map(|plane| plane.cpu().expect("on the host"))
            .map(|v| v.to_bits())
            .collect();
        (bits, report.nodes)
    };
    let (bits, nodes) = run(20.0, false, None);
    let made = |uid: u128| {
        nodes
            .iter()
            .find(|n| n.uid == Uid(uid))
            .and_then(|n| n.rect)
    };
    match placement {
        // Each step new, no larger than what it holds.
        Placement::Cpu => assert_eq!(made(10), Some(dot)),
        Placement::Gpu(_) | Placement::PerNode { .. } => {
            for (uid, want) in [(10, page), (11, page), (12, page), (13, page), (20, group)] {
                assert_eq!(made(uid), Some(want), "node {uid}");
            }
        }
    }
    assert_eq!((made(14), made(21)), (Some(page), Some(group)));
    let (alone, nodes) = run(20.0, true, None);
    assert_eq!(bits, alone);
    let first = nodes.iter().find(|n| n.uid == Uid(10)).and_then(|n| n.rect);
    assert_eq!(first, Some(dot));
    let cache = RenderCache::new(1 << 22);
    for left in [20.0, 24.0, 28.0, 28.0] {
        let cached = run(left, false, Some(cache.clone())).0;
        assert_eq!(cached, run(left, false, None).0, "{left}");
    }
}
