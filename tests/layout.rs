//! Values of the layout solver: rectangles from stated sizes, by arithmetic.

#[path = "common/font.rs"]
mod font;
#[path = "common/graph.rs"]
mod graph;

use graph::*;
use pixl_engine::graph::nodes::composite::Composite;
use pixl_engine::graph::nodes::crop::Crop;
use pixl_engine::graph::nodes::document::vector_fill::VectorFill;
use pixl_engine::graph::nodes::document::vector_stroke::VectorStroke as StrokeNode;
use pixl_engine::graph::nodes::place::Place;
use pixl_engine::graph::nodes::still::Still;
use pixl_engine::graph::nodes::transform3::Transform3;
use pixl_engine::graph::query::{GraphView, RectF};
use pixl_engine::graph::{Graph, NodeKind, Rect, Resources, Uid, apply_edits};
use pixl_engine::*;
use std::sync::Arc;

/// The `Place` of leaf `n` is node `n`; its picture and transform are beside
/// it.
struct Scene {
    graph: Graph,
    resources: pixl_engine::graph::render::Resources,
}

const CANVAS: Rect = Rect {
    x: 0,
    y: 0,
    width: 400,
    height: 400,
};
const CROP: Uid = Uid(9000);

/// One leaf per `(width, height, translate, scale)`, numbered from 1.
fn scene(pictures: &[(u32, u32, [f64; 2], [f64; 2])]) -> Scene {
    let mut nodes = Vec::new();
    let mut res = Resources::empty();
    for (i, &(w, h, t, s)) in pictures.iter().enumerate() {
        let n = i as u128 + 1;
        let key = n.to_string();
        res.stills.insert(key.clone(), picture(w, h));
        nodes.push(node(100 + n, NodeKind::Still(Still { key }), &[]));
        let transform = Transform3 {
            translate: [t[0], t[1], 0.0],
            rotate: [0.0; 3],
            scale: [s[0], s[1], 1.0],
            anchor: [0.0; 3],
        };
        nodes.push(node(200 + n, NodeKind::Transform3(transform), &[]));
        let place = Place {
            resampler: Resampler::Bilinear,
        };
        nodes.push(node(
            n,
            NodeKind::Place(place),
            &[("image", 100 + n), ("transform", 200 + n)],
        ));
    }
    let crop = Crop {
        rect: Rect::new(0, 0, 1, 1),
    };
    nodes.push(node(CROP.0, NodeKind::Crop(crop), &[("image", 101)]));
    Scene {
        graph: Graph {
            nodes,
            outputs: Vec::new(),
        },
        resources: res,
    }
}

fn plain(sizes: &[(u32, u32)]) -> Scene {
    let pictures: Vec<_> = sizes
        .iter()
        .map(|&(w, h)| (w, h, [0.0, 0.0], [1.0, 1.0]))
        .collect();
    scene(&pictures)
}

fn size(width: SizeMode, height: SizeMode) -> SizeSpec {
    SizeSpec {
        width,
        height,
        min_width: None,
        max_width: None,
        min_height: None,
        max_height: None,
    }
}

const HUG: SizeMode = SizeMode::Hug;
const FILL: SizeMode = SizeMode::Fill;

const FLOW: Placement = Placement::Flow {
    constraint: Constraint {
        horizontal: ConstraintH::Left,
        vertical: ConstraintV::Top,
    },
};

fn leaf(n: u128, size: SizeSpec, placement: Placement) -> LayoutNode {
    LayoutNode::Leaf(LeafNode {
        node: Uid(n),
        size,
        placement,
    })
}

fn frame(name: &str, r: [f32; 4], layout: LayoutSpec, children: Vec<LayoutNode>) -> LayoutNode {
    LayoutNode::Frame(FrameNode {
        name: name.to_string(),
        rect: rectf(r),
        clip: FrameClip::Unclipped,
        layout,
        children,
    })
}

fn rectf([x, y, width, height]: [f32; 4]) -> RectF {
    RectF {
        x,
        y,
        width,
        height,
    }
}

fn row(gap: f32, padding: f32, wrap: bool, align_cross: CrossAlign) -> LayoutSpec {
    LayoutSpec::AutoLayout(AutoLayoutSpec {
        direction: Axis::Horizontal,
        gap,
        padding: [padding; 4],
        wrap,
        align_cross,
    })
}

/// The leaves' rectangles, in leaf order.
fn solve(s: &Scene, root: &LayoutNode, run: &LayoutRun) -> Result<Vec<[f32; 4]>, PixlError> {
    let view = GraphView::new(&s.graph, &s.resources);
    let report = layout(
        &LayoutScene {
            view: &view,
            at: Time::ZERO,
            canvas: CANVAS,
        },
        root,
        run,
    )?;
    let mut leaves: Vec<(u128, [f32; 4])> = report
        .rects
        .iter()
        .filter_map(|(k, r)| match k {
            LayoutKey::Leaf(u) => Some((u.0, [r.x, r.y, r.width, r.height])),
            LayoutKey::Frame(_) => None,
        })
        .collect();
    leaves.sort_by_key(|l| l.0);
    Ok(leaves.into_iter().map(|l| l.1).collect())
}

#[test]
fn fill_shares_are_equal_and_redistributed_past_a_clamp() {
    let s = plain(&[(10, 10), (10, 10), (10, 10)]);
    let mut capped = size(FILL, HUG);
    capped.max_width = Some(20.0);
    let root = frame(
        "f",
        [0., 0., 210., 50.],
        row(5.0, 10.0, false, CrossAlign::Start),
        vec![
            leaf(1, capped, FLOW),
            leaf(2, size(FILL, HUG), FLOW),
            leaf(3, size(FILL, HUG), FLOW),
        ],
    );
    // 210 − 20 padding − 10 gaps = 180: 20, then (180 − 20) / 2 each.
    let got = solve(&s, &root, &LayoutRun::Solve).unwrap();
    assert_eq!(
        got,
        [
            [10., 10., 20., 10.],
            [35., 10., 80., 10.],
            [120., 10., 80., 10.]
        ]
    );
}

#[test]
fn a_wrapped_line_aligns_within_its_tallest_item() {
    // Line one: a fill-height picture of natural 40 and a 10; line two: the
    // third.
    let s = plain(&[(60, 40), (30, 10), (60, 20)]);
    for (align, y, h) in [
        (CrossAlign::Start, [0., 0.], 40.),
        (CrossAlign::Centre, [0., 15.], 40.),
        (CrossAlign::End, [0., 30.], 40.),
        // Stretch: the fill takes the line, which only the fixed item sizes.
        (CrossAlign::Stretch, [0., 0.], 10.),
    ] {
        let root = frame(
            "f",
            [0., 0., 100., 200.],
            row(0.0, 0.0, true, align),
            vec![
                leaf(1, size(HUG, FILL), FLOW),
                leaf(2, size(HUG, HUG), FLOW),
                leaf(3, size(HUG, HUG), FLOW),
            ],
        );
        let got = solve(&s, &root, &LayoutRun::Solve).unwrap();
        assert_eq!(got[0], [0., y[0], 60., h], "{align:?}");
        assert_eq!(got[1], [60., y[1], 30., 10.], "{align:?}");
        assert_eq!(got[2], [0., h, 60., 20.], "{align:?}");
    }
}

fn grid(columns: Vec<GridTrack>, rows: Vec<GridTrack>) -> LayoutSpec {
    LayoutSpec::Grid(GridSpec {
        columns,
        rows,
        gap: [10.0, 10.0],
        padding: [0.0; 4],
    })
}

fn cell(column: u32, row: u32, col_span: u32, row_span: u32) -> Placement {
    Placement::Grid {
        column,
        row,
        col_span,
        row_span,
    }
}

#[test]
fn grid_tracks_spans_and_auto_placement() {
    let s = plain(&[(5, 5), (5, 5), (5, 5)]);
    let tracks = vec![
        GridTrack::Fixed(50.0),
        GridTrack::Percent(25.0),
        GridTrack::Flex(1.0),
    ];
    let root = frame(
        "g",
        [0., 0., 200., 110.],
        grid(tracks, vec![GridTrack::Flex(1.0), GridTrack::Flex(1.0)]),
        vec![
            leaf(1, size(FILL, FILL), cell(1, 0, 2, 2)),
            leaf(2, size(FILL, FILL), FLOW),
            leaf(3, size(FILL, FILL), FLOW),
        ],
    );
    // Columns 50, 50, 200 − 20 − 100 = 80; rows 50, 50. The span takes
    // columns 1–2; the flow leaves take column 0 of each row.
    let got = solve(&s, &root, &LayoutRun::Solve).unwrap();
    assert_eq!(
        got,
        [
            [60., 0., 140., 110.],
            [0., 0., 50., 50.],
            [0., 60., 50., 50.]
        ]
    );
}

#[test]
fn a_row_span_grows_its_own_rows_in_a_nested_grid() {
    let s = plain(&[(10, 100), (10, 10)]);
    let tracks = || vec![GridTrack::Flex(1.0), GridTrack::Flex(1.0)];
    let inner = frame(
        "inner",
        [0., 0., 1., 1.],
        grid(
            vec![GridTrack::Fixed(10.0), GridTrack::Fixed(10.0)],
            tracks(),
        ),
        vec![
            leaf(1, size(HUG, HUG), cell(1, 0, 1, 2)),
            leaf(2, size(HUG, HUG), cell(0, 0, 1, 1)),
        ],
    );
    let root = frame(
        "root",
        [0., 0., 300., 300.],
        row(0.0, 0.0, false, CrossAlign::Start),
        vec![inner],
    );
    // Row 0 holds 10, row 1 nothing; the span needs 100 − 10 gap − 10 = 80
    // more, 40 each: rows 50 and 40, a hug 100 tall.
    let got = solve(&s, &root, &LayoutRun::Solve).unwrap();
    assert_eq!(got[0], [20., 0., 10., 100.]);
}

#[test]
fn freeform_constraints_follow_a_resize() {
    let s = scene(&[(20, 10, [30.0, 40.0], [1.0, 1.0])]);
    for (h, v, want) in [
        (ConstraintH::Left, ConstraintV::Top, [30., 40., 20., 10.]),
        (
            ConstraintH::Right,
            ConstraintV::Bottom,
            [130., 140., 20., 10.],
        ),
        (
            ConstraintH::Centre,
            ConstraintV::Centre,
            [80., 90., 20., 10.],
        ),
        (
            ConstraintH::Stretch,
            ConstraintV::Stretch,
            [30., 40., 120., 110.],
        ),
        (ConstraintH::Scale, ConstraintV::Scale, [60., 80., 40., 20.]),
    ] {
        let constraint = Constraint {
            horizontal: h,
            vertical: v,
        };
        let root = frame(
            "f",
            [0., 0., 100., 100.],
            LayoutSpec::Freeform,
            vec![leaf(1, size(HUG, HUG), Placement::Flow { constraint })],
        );
        let run = LayoutRun::Resize {
            frame: "f".to_string(),
            rect: rectf([0., 0., 200., 200.]),
        };
        assert_eq!(solve(&s, &root, &run).unwrap(), [want], "{h:?}");
    }
}

/// An absolute child sits at its frame's origin plus its offset, out of the
/// flow, and keeps it when the frame resizes.
#[test]
fn absolute_children_keep_their_offset() {
    let s = plain(&[(20, 10), (20, 10), (20, 10)]);
    let offset = Placement::Absolute { offset: [7.0, 8.0] };
    let root = frame(
        "f",
        [100., 50., 100., 100.],
        row(10.0, 0.0, false, CrossAlign::Start),
        vec![
            leaf(1, size(HUG, HUG), FLOW),
            leaf(2, size(HUG, HUG), offset),
            leaf(3, size(HUG, HUG), FLOW),
        ],
    );
    let resize = LayoutRun::Resize {
        frame: "f".to_string(),
        rect: rectf([100., 50., 300., 100.]),
    };
    for run in [LayoutRun::Solve, resize] {
        let got = solve(&s, &root, &run).unwrap();
        assert_eq!(
            got,
            [
                [100., 50., 20., 10.],
                [107., 58., 20., 10.],
                [130., 50., 20., 10.]
            ]
        );
    }
}

fn fixed(width: f32, height: f32) -> SizeSpec {
    size(SizeMode::Fixed(width), SizeMode::Fixed(height))
}

#[test]
fn stated_sizes_pad_gap_fill_clamp_wrap_and_grid() {
    let auto = |gap: f32, padding: [f32; 4], wrap: bool| {
        LayoutSpec::AutoLayout(AutoLayoutSpec {
            direction: Axis::Horizontal,
            gap,
            padding,
            wrap,
            align_cross: CrossAlign::Start,
        })
    };
    let padded = [10.0, 5.0, 10.0, 5.0];
    let mut clamped = fixed(100.0, 10.0);
    clamped.max_width = Some(30.0);
    clamped.min_height = Some(25.0);
    let tracks = LayoutSpec::Grid(GridSpec {
        columns: vec![
            GridTrack::Fixed(50.0),
            GridTrack::Flex(1.0),
            GridTrack::Flex(1.0),
        ],
        rows: vec![GridTrack::Fixed(40.0), GridTrack::Flex(1.0)],
        gap: [20.0, 10.0],
        padding: [10.0; 4],
    });
    for (name, rect, spec, children, want) in [
        (
            "fixed sizes, padding and gaps",
            [0., 0., 200., 60.],
            auto(10.0, padded, false),
            vec![
                (fixed(40.0, 20.0), FLOW),
                (fixed(30.0, 20.0), FLOW),
                (fixed(30.0, 20.0), FLOW),
            ],
            vec![
                [10., 5., 40., 20.],
                [60., 5., 30., 20.],
                [100., 5., 30., 20.],
            ],
        ),
        (
            "a fill takes what a fixed one leaves",
            [0., 0., 200., 60.],
            auto(10.0, padded, false),
            vec![
                (fixed(40.0, 20.0), FLOW),
                (size(FILL, SizeMode::Fixed(20.0)), FLOW),
            ],
            vec![[10., 5., 40., 20.], [60., 5., 130., 20.]],
        ),
        (
            "a fixed size is held to its bounds",
            [0., 0., 200., 60.],
            auto(0.0, [0.0; 4], false),
            vec![(clamped, FLOW)],
            vec![[0., 0., 30., 25.]],
        ),
        (
            "a wrapped line starts a gap below",
            [0., 0., 100., 100.],
            auto(10.0, [0.0; 4], true),
            vec![(fixed(40.0, 10.0), FLOW); 3],
            vec![[0., 0., 40., 10.], [50., 0., 40., 10.], [0., 20., 40., 10.]],
        ),
        // Columns 50, 55, 55 from x = 10, 80, 155; rows 40, 50 from 10, 60.
        // The flow child takes the first free cell.
        (
            "grid gaps, padding and a span",
            [0., 0., 220., 120.],
            tracks,
            vec![
                (size(FILL, SizeMode::Fixed(10.0)), cell(0, 0, 2, 1)),
                (size(FILL, FILL), cell(2, 1, 1, 1)),
                (size(FILL, FILL), FLOW),
            ],
            vec![
                [10., 10., 125., 10.],
                [155., 60., 55., 50.],
                [155., 10., 55., 40.],
            ],
        ),
    ] {
        let s = plain(&vec![(5, 5); children.len()]);
        let leaves = (1..)
            .zip(children)
            .map(|(n, (size, placement))| leaf(n, size, placement))
            .collect();
        let root = frame("f", rect, spec, leaves);
        let got = solve(&s, &root, &LayoutRun::Solve).unwrap();
        assert_eq!(got, want, "{name}");
    }
}

/// A nested frame in a flow takes its hug extent, and the report lists the
/// tree in its own order.
#[test]
fn a_nested_frame_hugs_its_children_and_is_reported_in_tree_order() {
    let s = plain(&[(20, 20), (5, 5)]);
    let inner = frame(
        "inner",
        [0., 0., 1., 1.],
        row(0.0, 0.0, false, CrossAlign::Start),
        vec![leaf(2, fixed(50.0, 30.0), FLOW)],
    );
    let root = frame(
        "outer",
        [0., 0., 200., 60.],
        row(10.0, 0.0, false, CrossAlign::Start),
        vec![leaf(1, size(HUG, HUG), FLOW), inner],
    );
    let view = GraphView::new(&s.graph, &s.resources);
    let scene = LayoutScene {
        view: &view,
        at: Time::ZERO,
        canvas: CANVAS,
    };
    let report = layout(&scene, &root, &LayoutRun::Solve).unwrap();
    let inner = rectf([30., 0., 50., 30.]);
    assert_eq!(
        report.rects,
        [
            (
                LayoutKey::Frame("outer".to_string()),
                rectf([0., 0., 200., 60.])
            ),
            (LayoutKey::Leaf(Uid(1)), rectf([0., 0., 20., 20.])),
            (LayoutKey::Frame("inner".to_string()), inner),
            (LayoutKey::Leaf(Uid(2)), inner),
        ]
    );
}

/// A text hugs its laid line: two glyphs one em wide at 10 px, one line 1.25
/// times the size tall, rounded outward to whole pixels.
#[test]
fn a_text_hugs_its_laid_line() {
    let layer = serde_json::json!({"name": "t", "enabled": true, "opacity": 1.0,
        "blend": {"mode": "Normal", "space": "LinearWorking"}, "mask": null,
        "transform": {"offset": [1.0, 0.0], "scale": [1.0, 1.0], "rotation_degrees": 0.0,
            "anchor": [0.0, 0.0], "warp": null},
        "kind": {"Text": {"text": "AB", "at": [0.0, 0.0], "size_px": 10.0, "colour": [1.0, 0.0, 0.0],
            "font": {"Resource": {"key": "made", "fallback_fonts": []}}, "frames": []}},
        "styles": [], "liquify": []});
    let document = serde_json::json!({"width": 300, "height": 50, "layers": [layer]});
    let graph = pixl_engine::graph::lower::document::graph_from_document(
        &serde_json::from_value(document).unwrap(),
        Uid(0),
        None,
    )
    .unwrap();
    let place = graph
        .nodes
        .iter()
        .find(|n| matches!(*n.kind, NodeKind::Place(_)))
        .unwrap()
        .uid;
    let mut res = Resources::empty();
    let font = FontData::parse(font::colour_font(), FontFormat::OpenType, 0).unwrap();
    res.fonts.insert("made".to_string(), Arc::new(font));
    let s = Scene {
        graph,
        resources: res,
    };
    let root = frame(
        "f",
        [0., 0., 300., 50.],
        row(0.0, 0.0, false, CrossAlign::Start),
        vec![leaf(place.0, size(HUG, HUG), FLOW)],
    );
    let got = solve(&s, &root, &LayoutRun::Solve).unwrap();
    assert_eq!(got, [[0., 0., 20., 13.]]);
}

/// The edits carried into the graph put every picture on its rectangle,
/// mirrored or not, and the clip on the frame rounded outward.
#[test]
fn edits_put_mirrored_pictures_on_their_rectangles() {
    for scale in [[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]] {
        let s = scene(&[(10, 10, [0.0, 0.0], scale)]);
        let LayoutNode::Frame(mut f) = frame(
            "f",
            [100.5, 40.0, 20.0, 30.0],
            row(0.0, 0.0, false, CrossAlign::Stretch),
            vec![leaf(1, size(FILL, FILL), FLOW)],
        ) else {
            unreachable!()
        };
        f.clip = FrameClip::Crop(CROP);
        let edits = layout_edits(
            &s.graph,
            &s.resources,
            &LayoutNode::Frame(f),
            CANVAS,
            Time::ZERO,
            &LayoutRun::Solve,
        )
        .unwrap();
        let (after, _) = apply_edits(&s.graph, &edits).unwrap();
        let t = after
            .nodes
            .iter()
            .find_map(|n| match &*n.kind {
                NodeKind::Transform3(t) => Some(t.clone()),
                _ => None,
            })
            .unwrap();
        // Where the picture's two far corners land: x' = scale·x + translate.
        for (axis, (start, len)) in [(100.5, 20.0), (40.0, 30.0)].into_iter().enumerate() {
            let ends = [0.0, 10.0].map(|p| t.scale[axis] * p + t.translate[axis]);
            let (lo, hi) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
            assert!(
                (lo - start).abs() < 1e-4 && (hi - start - len).abs() < 1e-4,
                "{scale:?}"
            );
        }
        let crop = after
            .nodes
            .iter()
            .find_map(|n| match &*n.kind {
                NodeKind::Crop(c) => Some(c.rect),
                _ => None,
            })
            .unwrap();
        assert_eq!(crop, Rect::new(100, 40, 21, 30));
    }
}

#[test]
fn refusals_name_the_field() {
    let s = plain(&[(5, 5)]);
    let flow = |spec, placement| {
        frame(
            "f",
            [0., 0., 10., 10.],
            spec,
            vec![leaf(1, size(HUG, HUG), placement)],
        )
    };
    let one = || vec![GridTrack::Fixed(5.0)];
    let two = |children: [LayoutNode; 2]| {
        let spec = row(0.0, 0.0, false, CrossAlign::Start);
        frame("f", [0., 0., 10., 10.], spec, children.into())
    };
    for (root, field) in [
        (
            flow(grid(one(), one()), cell(0, 0, 2, 1)),
            "root.children[0].placement",
        ),
        (
            flow(row(0.0, 0.0, false, CrossAlign::Start), cell(0, 0, 1, 1)),
            "root.children[0].placement",
        ),
        (
            flow(row(-1.0, 0.0, false, CrossAlign::Start), FLOW),
            "root.layout.gap",
        ),
        (
            flow(grid(vec![GridTrack::Flex(0.0)], one()), FLOW),
            "root.layout.columns[0]",
        ),
        (
            two([leaf(1, size(HUG, HUG), FLOW), leaf(1, size(HUG, HUG), FLOW)]),
            "root.children[1].node",
        ),
        (
            two([
                leaf(1, size(HUG, HUG), FLOW),
                leaf(999, size(HUG, HUG), FLOW),
            ]),
            "root.children[1].node",
        ),
        // Node 101 is the picture, not the `Place` of it.
        (
            two([
                leaf(1, size(HUG, HUG), FLOW),
                leaf(101, size(HUG, HUG), FLOW),
            ]),
            "root.children[1].node",
        ),
        (
            two([
                leaf(1, size(HUG, HUG), FLOW),
                frame("f", [0., 0., 5., 5.], LayoutSpec::Freeform, Vec::new()),
            ]),
            "root.children[1].name",
        ),
    ] {
        let e = solve(&s, &root, &LayoutRun::Solve).unwrap_err().to_string();
        assert!(e.contains(field), "{field}: {e}");
    }
    let gone = LayoutRun::Resize {
        frame: "g".to_string(),
        rect: rectf([0., 0., 5., 5.]),
    };
    let root = flow(LayoutSpec::Freeform, FLOW);
    let e = solve(&s, &root, &gone).unwrap_err().to_string();
    assert!(e.contains("run.frame"), "{e}");
}

/// A vector leaf hugs its shape: the curve's extremum, not its control points
/// or its canvas, grown by the stroke's reach, and the edits put that box on
/// the leaf's rectangle.
#[test]
fn a_vector_layer_hugs_its_shape_and_lands_in_its_box() {
    // y(t) = 60(1−t)³ + 60(1−t)²t + 60(1−t)t² + 60t³ is 30 at t = ½; the
    // handles reach 20. x runs from 20 to 80 without turning.
    let dome = |closed: bool| {
        let mut dome = sub(&[[20., 60.], [80., 60.]], closed, PathOp::Combine);
        dome.knots[0].out_ctrl = [20., 20.];
        dome.knots[1].in_ctrl = [80., 20.];
        path(vec![dome])
    };
    let fill = || {
        NodeKind::VectorFill(VectorFill {
            canvas: [400, 400],
            paint: VectorPaint::Solid([1.0; 3]),
        })
    };
    let stroke = |align: StrokeAlign| {
        NodeKind::VectorStroke(StrokeNode {
            canvas: [400, 400],
            stroke: VectorStroke {
                width: 10.0,
                paint: VectorPaint::Solid([1.0; 3]),
                opacity: 1.0,
                align,
                cap: LineCap::Round,
                join: LineJoin::Round,
                miter_limit: 4.0,
                dashes: Vec::new(),
                dash_offset: 0.0,
                width_profile: None,
            },
        })
    };
    let both = || {
        NodeKind::Composite(Composite {
            blend: Blend::NORMAL,
            opacity: 1.0,
        })
    };
    let one = |kind: NodeKind| vec![node(11, kind, &[("geometry", 10)])];
    // (name, closed, the painters ending in node 11, the box)
    for (name, closed, painters, [x, y, w, h]) in [
        ("fill", true, one(fill()), [20., 30., 60., 30.]),
        (
            "centred stroke",
            true,
            one(stroke(StrokeAlign::Centre)),
            [15., 25., 70., 40.],
        ),
        (
            "inside stroke",
            true,
            one(stroke(StrokeAlign::Inside)),
            [20., 30., 60., 30.],
        ),
        (
            "outside stroke",
            true,
            one(stroke(StrokeAlign::Outside)),
            [10., 20., 80., 50.],
        ),
        (
            "an open stroke is centred",
            false,
            one(stroke(StrokeAlign::Outside)),
            [15., 25., 70., 40.],
        ),
        (
            "fill under stroke",
            true,
            vec![
                node(12, fill(), &[("geometry", 10)]),
                node(13, stroke(StrokeAlign::Outside), &[("geometry", 10)]),
                node(11, both(), &[("under", 12), ("over", 13)]),
            ],
            [10., 20., 80., 50.],
        ),
    ] {
        let transform = Transform3 {
            translate: [0.0; 3],
            rotate: [0.0; 3],
            scale: [1.0; 3],
            anchor: [0.0; 3],
        };
        let place = Place {
            resampler: Resampler::Bilinear,
        };
        let mut nodes = vec![literal(10, dome(closed))];
        nodes.extend(painters);
        nodes.push(node(20, NodeKind::Transform3(transform), &[]));
        nodes.push(node(
            1,
            NodeKind::Place(place),
            &[("image", 11), ("transform", 20)],
        ));
        let s = Scene {
            graph: Graph {
                nodes,
                outputs: Vec::new(),
            },
            resources: Resources::empty(),
        };
        let root = frame(
            "f",
            [100., 200., 300., 100.],
            row(0.0, 0.0, false, CrossAlign::Start),
            vec![leaf(1, size(HUG, HUG), FLOW)],
        );
        let got = solve(&s, &root, &LayoutRun::Solve).unwrap();
        assert_eq!(got, [[100., 200., w, h]], "{name}");
        let edits = layout_edits(
            &s.graph,
            &s.resources,
            &root,
            CANVAS,
            Time::ZERO,
            &LayoutRun::Solve,
        )
        .unwrap();
        let (after, _) = apply_edits(&s.graph, &edits).unwrap();
        let t = after
            .nodes
            .iter()
            .find_map(|n| match &*n.kind {
                NodeKind::Transform3(t) => Some(t.clone()),
                _ => None,
            })
            .unwrap();
        // Unscaled, so the box's corner (x, y) is carried to the rectangle's.
        assert_eq!(t.scale, [1.0; 3], "{name}");
        let corner = [100.0 - x, 200.0 - y, 0.0f32].map(f64::from);
        assert_eq!(t.translate, corner, "{name}");
    }
}
