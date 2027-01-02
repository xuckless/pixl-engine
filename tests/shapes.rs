//! `Shapes` is `PathLiteral`, `VectorFill` or `VectorStroke` and `Composite`
//! (Normal, the shape's opacity) of each in turn, bit for bit: the chain is the
//! expected value.

use std::sync::Arc;

use pixl_engine::graph::curve::{Curve, ParamCurve};
use pixl_engine::graph::nodes::composite::Composite;
use pixl_engine::graph::nodes::document::linear_gradient_fill::LinearGradientFill;
use pixl_engine::graph::nodes::document::path_literal::PathLiteral;
use pixl_engine::graph::nodes::document::vector_fill::VectorFill;
use pixl_engine::graph::nodes::document::vector_stroke::VectorStroke as StrokeNode;
use pixl_engine::graph::nodes::shapes::{Shape, Shapes};
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    ColourState, Edit, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred,
    RenderRequest, RenderSpan, Resources, Uid, Value, apply_edits, render,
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
const ONE: Rational = Rational { num: 1, den: 1 };
/// The node under the shapes, and the one that draws them.
const UNDER: u128 = 1;
const OUT: u128 = 900;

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

/// A closed loop through `points`, its handles `bulge` off each anchor.
fn path(points: &[[f32; 2]], bulge: f32, fill_rule: FillRule) -> VectorPath {
    let knots = points.iter().map(|&[x, y]| Knot {
        anchor: [x, y],
        in_ctrl: [x - bulge, y + bulge],
        out_ctrl: [x + bulge, y - bulge],
    });
    VectorPath {
        subpaths: vec![Subpath {
            closed: true,
            knots: knots.collect(),
            op: PathOp::Combine,
        }],
        fill_rule,
        inverted: false,
    }
}

fn stops() -> Vec<GradientStopPaint> {
    vec![
        GradientStopPaint {
            position: 0.0,
            colour: [0.9, 0.2, 0.05],
        },
        GradientStopPaint {
            position: 1.0,
            colour: [0.05, 0.1, 0.7],
        },
    ]
}

fn stroke(width: f32, paint: VectorPaint, align: StrokeAlign, dashes: Vec<f32>) -> VectorStroke {
    VectorStroke {
        width,
        paint,
        opacity: 0.8,
        align,
        cap: LineCap::Round,
        join: LineJoin::Miter,
        miter_limit: 4.0,
        dashes,
        dash_offset: 0.25,
        width_profile: None,
    }
}

/// Fills, strokes and both, over one another, across rows of tiles, off the
/// canvas, inverted, and one that does not show.
fn shapes() -> Vec<Shape> {
    let solid = |r, g, b| VectorPaint::Solid([r, g, b]);
    let linear = VectorPaint::LinearGradient {
        stops: stops(),
        start: [0.0, 0.0],
        end: [90.0, 70.0],
    };
    let radial = VectorPaint::RadialGradient {
        stops: stops(),
        centre: [40.0, 40.0],
        radius: 35.0,
    };
    let square = |x: f32, y: f32, s: f32| [[x, y], [x + s, y], [x + s, y + s], [x, y + s]];
    let shape = |path, fill, stroke, opacity| Shape {
        path,
        fill,
        stroke,
        opacity,
    };
    let mut inverted = path(&square(8.0, 8.0, 70.0), 6.0, FillRule::NonZero);
    inverted.inverted = true;
    let star = [
        [48.0, 4.0],
        [70.0, 72.0],
        [10.0, 28.0],
        [86.0, 28.0],
        [24.0, 72.0],
    ];
    vec![
        shape(
            path(&square(6.3, 5.7, 40.2), 3.0, FillRule::NonZero),
            Some(solid(0.8, 0.3, 0.1)),
            Some(stroke(
                3.0,
                solid(0.1, 0.9, 0.4),
                StrokeAlign::Centre,
                Vec::new(),
            )),
            0.75,
        ),
        shape(
            path(&star, 0.0, FillRule::EvenOdd),
            Some(linear.clone()),
            None,
            1.0,
        ),
        shape(
            path(&square(50.5, 40.25, 30.0), 8.0, FillRule::NonZero),
            None,
            Some(stroke(5.5, radial, StrokeAlign::Outside, vec![2.0, 1.0])),
            0.6,
        ),
        shape(inverted, Some(solid(0.2, 0.2, 0.6)), None, 0.25),
        shape(
            path(&square(300.0, 300.0, 20.0), 0.0, FillRule::NonZero),
            Some(solid(1.0, 1.0, 1.0)),
            None,
            1.0,
        ),
        shape(
            path(&square(12.0, 50.0, 22.0), 2.0, FillRule::NonZero),
            Some(solid(0.9, 0.9, 0.2)),
            Some(stroke(2.0, linear, StrokeAlign::Inside, Vec::new())),
            0.0,
        ),
        shape(
            path(&square(-10.0, 60.0, 35.0), 4.0, FillRule::NonZero),
            Some(solid(0.4, 0.05, 0.9)),
            None,
            0.9,
        ),
    ]
}

fn under_node(under: bool) -> Node {
    let kind = if under {
        NodeKind::LinearGradientFill(LinearGradientFill {
            canvas: [W, H],
            stops: stops(),
            start: [0.0, 80.0],
            end: [96.0, 0.0],
        })
    } else {
        NodeKind::Solid(Solid {
            rect: FULL,
            rgb: [0.0; 3],
            alpha: 0.0,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        })
    };
    node(UNDER, kind, &[])
}

/// `shapes` as a `Shapes` node, over the gradient or on clear.
fn one(shapes: Vec<Shape>, under: bool) -> Graph {
    let kind = NodeKind::Shapes(Shapes {
        width: W,
        height: H,
        shapes: shapes.into_iter().map(Into::into).collect(),
    });
    let mut nodes = Vec::new();
    let mut inputs = Vec::new();
    if under {
        nodes.push(under_node(true));
        inputs.push(("under", UNDER));
    }
    nodes.push(node(OUT, kind, &inputs));
    graph(nodes, OUT)
}

/// The same picture as a node of each kind a shape, over the gradient or a
/// clear canvas.
fn chain(shapes: &[Shape], under: bool) -> Graph {
    let mut nodes = vec![under_node(under)];
    let mut top = UNDER;
    for (k, s) in (1..).zip(shapes) {
        let literal = NodeKind::PathLiteral(PathLiteral {
            path: s.path.clone(),
        });
        let from = 1000 * k;
        nodes.push(node(from, literal, &[]));
        let fill = s.fill.clone().map(|paint| {
            NodeKind::VectorFill(VectorFill {
                canvas: [W, H],
                paint,
            })
        });
        let stroke = s.stroke.clone().map(|stroke| {
            NodeKind::VectorStroke(StrokeNode {
                canvas: [W, H],
                stroke,
            })
        });
        for (layer, kind) in (1..).zip(fill.into_iter().chain(stroke)) {
            nodes.push(node(from + layer, kind, &[("geometry", from)]));
            let over = NodeKind::Composite(Composite {
                blend: Blend {
                    mode: BlendMode::Normal,
                    space: GradeSpace::LinearWorking,
                },
                opacity: s.opacity,
            });
            let uid = from + 10 + layer;
            nodes.push(node(uid, over, &[("under", top), ("over", from + layer)]));
            top = uid;
        }
    }
    graph(nodes, top)
}

fn graph(nodes: Vec<Node>, out: u128) -> Graph {
    Graph {
        nodes,
        outputs: vec![Output {
            name: "out".into(),
            from: Uid(out),
        }],
    }
}

/// The picture of `graph` on `roi`: each pixel's colour and alpha as bits.
fn drawn(
    graph: Graph,
    roi: Rect,
    scale: Rational,
    threads: u32,
) -> Result<Vec<[u32; 4]>, PixlError> {
    let report = render(RenderRequest {
        graph: Arc::new(graph),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: Some(roi),
        scale,
        placement: Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources::empty(),
    })?;
    let Value::Image(img) = &report.outputs[0].1 else {
        panic!("an image");
    };
    let alpha = img.alpha.as_ref().expect("an alpha plane").cpu()?;
    let rgb = img.rgb.cpu()?.as_chunks::<3>().0;
    Ok(rgb
        .iter()
        .zip(alpha)
        .map(|(c, a)| [c[0], c[1], c[2], *a].map(f32::to_bits))
        .collect())
}

#[test]
fn shapes_are_fills_strokes_and_composites() {
    let whole = |n| Rect::new(0, 0, W / n, H / n);
    // The scale's denominator, the region, and the threads.
    let renders = [
        (1, whole(1), 1),
        (1, whole(1), 7),
        (1, Rect::new(13, 27, 41, 39), 3),
        (2, whole(2), 7),
        (2, Rect::new(5, 13, 21, 22), 1),
    ];
    for under in [false, true] {
        for (den, roi, threads) in renders {
            let scale = Rational { num: 1, den };
            let want = drawn(chain(&shapes(), under), roi, scale, 2).expect("renders");
            let got = drawn(one(shapes(), under), roi, scale, threads).expect("renders");
            assert!(
                got == want,
                "under {under} 1/{den} {roi:?} {threads} threads"
            );
        }
    }
}

#[test]
fn an_edit_changes_only_its_part() {
    let at = "/shapes/2/path/subpaths/0/knots/1/anchor";
    let before = one(shapes(), true);
    let set = Edit::SetParam {
        uid: Uid(OUT),
        path: at.into(),
        value: serde_json::json!([90.0, 36.0]),
    };
    let (after, inverse) = apply_edits(&before, &[set]).expect("applied");
    let mut moved = shapes();
    moved[2].path.subpaths[0].knots[1].anchor = [90.0, 36.0];
    let want = drawn(chain(&moved, true), FULL, ONE, 2).expect("renders");
    let got = drawn(after.clone(), FULL, ONE, 2).expect("renders");
    assert!(got == want, "the edited drawing");
    let was = drawn(before.clone(), FULL, ONE, 2).expect("renders");
    assert!(was != got, "the edit shows");
    // The shape's knots and handles, and its stroke's widest band.
    let part = Rect::new(36, 20, 60, 60);
    for (k, (a, b)) in was.iter().zip(&got).enumerate() {
        let at = Rect::new(k as i64 % i64::from(W), k as i64 / i64::from(W), 1, 1);
        assert!(
            a == b || part.intersect(at) == at,
            "{at:?} changed outside {part:?}"
        );
    }
    let (back, _) = apply_edits(&after, &inverse).expect("undone");
    assert!(drawn(back, FULL, ONE, 2).expect("renders") == was, "undone");

    // A curve on a leaf is that number stated.
    let mut driven = one(shapes(), true);
    let anchor = format!("{at}/0");
    driven.nodes[1].curves.push(ParamCurve {
        path: anchor,
        curve: Curve::Constant(90.0),
    });
    let mut stated = shapes();
    stated[2].path.subpaths[0].knots[1].anchor[0] = 90.0;
    assert!(
        drawn(driven, FULL, ONE, 2).expect("renders")
            == drawn(one(stated, true), FULL, ONE, 2).expect("renders"),
        "a curve"
    );
}

#[test]
fn what_cannot_be_drawn_is_refused_by_its_field() {
    let pattern = || VectorPaint::Pattern {
        source: RasterRef::Png("tile.png".into()),
        scale: [1.0, 1.0],
    };
    type Break = fn(&mut Vec<Shape>);
    let cases: [(&str, Break); 5] = [
        ("shapes[1].path.subpaths", |s| s[1].path.subpaths.clear()),
        ("shapes[0].path.subpaths[0].knots[0].anchor[0]", |s| {
            s[0].path.subpaths[0].knots[0].anchor[0] = f32::NAN
        }),
        ("shapes[0].stroke.width", |s| {
            s[0].stroke.as_mut().unwrap().width = 0.0
        }),
        ("shapes[2].stroke.opacity", |s| {
            s[2].stroke.as_mut().unwrap().opacity = 2.0
        }),
        ("shapes[3].opacity", |s| s[3].opacity = -0.5),
    ];
    let refused = |graph, want: &str| match drawn(graph, FULL, ONE, 1) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert!(field.ends_with(want), "{field} != {want}")
        }
        other => panic!("{want}: {other:?}"),
    };
    for (field, breaks) in cases {
        let mut s = shapes();
        breaks(&mut s);
        refused(one(s, false), field);
    }
    let mut filled = shapes();
    filled[1].fill = Some(pattern());
    refused(one(filled, false), "shapes[1].fill");
    let mut stroked = shapes();
    stroked[0].stroke.as_mut().expect("a stroke").paint = pattern();
    refused(one(stroked, false), "shapes[0].stroke.paint");
    let mut scene = one(shapes(), true);
    scene.nodes[0].kind = NodeKind::Solid(Solid {
        rect: FULL,
        rgb: [0.5; 3],
        alpha: 1.0,
        colour: ColourState {
            headroom_nits: None,
            referred: Referred::Scene,
            unbounded: false,
        },
    })
    .into();
    refused(scene, "inputs");
}
