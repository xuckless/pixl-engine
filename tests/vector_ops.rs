//! Values of the path nodes: `PathLiteral -> Path* -> VectorFill`, read as
//! coverage, areas and vertices against closed forms.

#[path = "common/graph.rs"]
mod graph;

use graph::*;
use pixl_engine::graph::lower::document::graph_from_document;
use pixl_engine::graph::nodes::document::path_arrowhead::{ArrowEnds, PathArrowhead};
use pixl_engine::graph::nodes::document::path_boolean::PathBoolean;
use pixl_engine::graph::nodes::document::path_live_shape::PathLiveShape;
use pixl_engine::graph::nodes::document::path_offset::PathOffset;
use pixl_engine::graph::nodes::document::path_outline_stroke::PathOutlineStroke;
use pixl_engine::graph::nodes::document::path_rounded_corners::PathRoundedCorners;
use pixl_engine::graph::nodes::document::path_simplify::PathSimplify;
use pixl_engine::graph::nodes::document::vector_fill::VectorFill;
use pixl_engine::graph::nodes::document::vector_stroke::VectorStroke as StrokeNode;
use pixl_engine::graph::{NodeKind, Uid, Value};
use pixl_engine::*;

fn boolean_nodes(a: VectorPath, b: VectorPath, op: BoolOp) -> Vec<pixl_engine::graph::Node> {
    let kind = NodeKind::PathBoolean(PathBoolean {
        op,
        resolution: 1.0,
    });
    vec![
        literal(1, a),
        literal(2, b),
        node(3, kind, &[("a", 1), ("b", 2)]),
    ]
}

fn one(x0: f32, y0: f32, x1: f32, y1: f32) -> VectorPath {
    path(vec![rect(x0, y0, x1, y1, PathOp::Combine)])
}

/// The area of a path's polygons, each signed by its winding.
fn shoelace(p: &VectorPath) -> f64 {
    anchors(p)
        .iter()
        .map(|s| {
            let twice: f64 = (0..s.len())
                .map(|i| {
                    let (a, b) = (s[i], s[(i + 1) % s.len()]);
                    f64::from(a[0]) * f64::from(b[1]) - f64::from(b[0]) * f64::from(a[1])
                })
                .sum();
            twice / 2.0
        })
        .sum()
}

#[test]
fn boolean_areas_of_two_overlapping_squares() {
    // 40² + 40² with a 20² overlap; the tolerance is a perimeter of cells.
    for (op, want) in [
        (BoolOp::Union, 2800.0),
        (BoolOp::Intersect, 400.0),
        (BoolOp::Subtract, 1200.0),
        (BoolOp::Xor, 2400.0),
    ] {
        let nodes = boolean_nodes(one(10., 10., 50., 50.), one(30., 30., 70., 70.), op);
        let got = area(&filled(nodes, 3));
        assert!((got - want).abs() < 60.0, "{op:?}: {got} for {want}");
    }
}

/// The same squares, 4 samples a pixel: every edge lands within a quarter of a
/// pixel, and a corner is cut by less than that cell's diagonal.
#[test]
fn a_booleans_result_lies_where_its_operands_edges_are() {
    let cases: [(BoolOp, [f32; 2], &[[f32; 2]]); 4] = [
        (BoolOp::Union, [10.0, 70.0], &[[50.0, 30.0], [30.0, 50.0]]),
        (
            BoolOp::Intersect,
            [30.0, 50.0],
            &[[30.0, 30.0], [50.0, 50.0]],
        ),
        (
            BoolOp::Subtract,
            [10.0, 50.0],
            &[[30.0, 30.0], [50.0, 10.0]],
        ),
        (BoolOp::Xor, [10.0, 70.0], &[[30.0, 30.0], [50.0, 50.0]]),
    ];
    for (op, [low, high], corners) in cases {
        let kind = NodeKind::PathBoolean(PathBoolean {
            op,
            resolution: 4.0,
        });
        let nodes = vec![
            literal(1, one(10., 10., 50., 50.)),
            literal(2, one(30., 30., 70., 70.)),
            node(3, kind, &[("a", 1), ("b", 2)]),
        ];
        let knots = anchors(&geometry(nodes, 3).unwrap()).concat();
        for axis in 0..2 {
            let along = knots.iter().map(|k| k[axis]);
            let min = along.clone().fold(f32::INFINITY, f32::min);
            let max = along.fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (min - low).abs() <= 0.26 && (max - high).abs() <= 0.26,
                "{op:?} axis {axis}: {min}..{max} for {low}..{high}"
            );
        }
        for c in corners {
            let near = knots.iter().map(|k| (k[0] - c[0]).hypot(k[1] - c[1]));
            let near = near.fold(f32::INFINITY, f32::min);
            assert!(near <= 0.36, "{op:?}: {near} from {c:?}");
        }
    }
}

#[test]
fn a_boolean_keeps_its_holes() {
    for op in [BoolOp::Subtract, BoolOp::Xor] {
        let nodes = boolean_nodes(one(10., 10., 110., 110.), one(35., 35., 85., 85.), op);
        let plane = filled(nodes.clone(), 3);
        assert_eq!(at(&plane, 60, 60), 0.0, "{op:?}: the hole");
        assert_eq!(at(&plane, 20, 60), 1.0, "{op:?}: the ring");
        assert!((area(&plane) - 7500.0).abs() < 100.0, "{op:?}");
        // Fed into another boolean, it is still a ring.
        let mut again = nodes;
        again.push(literal(4, one(0., 0., 5., 5.)));
        let kind = NodeKind::PathBoolean(PathBoolean {
            op: BoolOp::Union,
            resolution: 1.0,
        });
        again.push(node(5, kind, &[("a", 3), ("b", 4)]));
        assert_eq!(at(&filled(again, 5), 60, 60), 0.0, "{op:?}: again");
    }
}

#[test]
fn abutting_shapes_unite_into_one() {
    let square = geometry(
        boolean_nodes(one(0., 0., 10., 10.), one(10., 0., 20., 10.), BoolOp::Union),
        3,
    )
    .unwrap();
    assert_eq!(square.subpaths.len(), 1, "{square:?}");
    assert_eq!(square.fill_rule, FillRule::EvenOdd, "the output's rule");
    // Two triangles sharing a 45-degree edge through the grid's nodes.
    let half = |p: [[f32; 2]; 3]| path(vec![sub(&p, true, PathOp::Combine)]);
    let both = geometry(
        boolean_nodes(
            half([[0., 0.], [20., 0.], [20., 20.]]),
            half([[0., 0.], [20., 20.], [0., 20.]]),
            BoolOp::Union,
        ),
        3,
    )
    .unwrap();
    assert_eq!(both.subpaths.len(), 1, "{both:?}");
}

/// Both pairings of a marching-squares saddle: a cell whose corners alternate
/// joins the two that agree with its centre.
#[test]
fn a_saddle_joins_the_corners_its_centre_agrees_with() {
    // Corners (10,10) and (11,11) are barely inside, the centre is not:
    // two squares.
    let apart = geometry(
        boolean_nodes(
            one(6., 6., 10.2, 10.2),
            one(10.8, 10.8, 14., 14.),
            BoolOp::Union,
        ),
        3,
    )
    .unwrap();
    assert_eq!(apart.subpaths.len(), 2, "{apart:?}");
    // The same two corners are deep inside and (11,10), (10,11) barely
    // outside, so the centre is inside: the square and two separate holes.
    let holes = path(vec![
        rect(10.8, 6., 14., 10.2, PathOp::Combine),
        rect(6., 10.8, 10.2, 14., PathOp::Combine),
    ]);
    let cut = geometry(
        boolean_nodes(one(0., 0., 20., 20.), holes, BoolOp::Subtract),
        3,
    )
    .unwrap();
    assert_eq!(cut.subpaths.len(), 3, "{cut:?}");
}

#[test]
fn a_boolean_of_inverted_operands_is_inverted_where_unbounded() {
    let mut outside = one(20., 20., 40., 40.);
    outside.inverted = true;
    let plane = filled(
        boolean_nodes(outside.clone(), one(60., 60., 80., 80.), BoolOp::Union),
        3,
    );
    assert_eq!(at(&plane, 30, 30), 0.0);
    assert_eq!(at(&plane, 5, 5), 1.0);
    assert_eq!(at(&plane, 70, 70), 1.0);
    // Everything but the square, minus another square.
    let plane = filled(
        boolean_nodes(outside, one(60., 60., 80., 80.), BoolOp::Subtract),
        3,
    );
    assert_eq!(at(&plane, 30, 30), 0.0);
    assert_eq!(at(&plane, 70, 70), 0.0);
    assert_eq!(at(&plane, 5, 5), 1.0);
}

fn offset(p: VectorPath, distance: f32, join: LineJoin) -> Vec<pixl_engine::graph::Node> {
    let kind = NodeKind::PathOffset(PathOffset { distance, join });
    vec![literal(1, p), node(2, kind, &[("geometry", 1)])]
}

#[test]
fn offset_areas_of_a_square_by_join() {
    // Round is a 4-step fan per corner: 4 · 4 · ½ · 5² · sin 22.5°.
    let fan = 16.0 * 12.5 * (std::f64::consts::PI / 8.0).sin();
    for (join, want) in [
        (LineJoin::Miter, 4900.0),
        (LineJoin::Bevel, 4850.0),
        (LineJoin::Round, 4800.0 + fan),
    ] {
        let p = geometry(offset(one(20., 20., 80., 80.), 5.0, join), 2).unwrap();
        assert!((shoelace(&p).abs() - want).abs() < 0.01, "{join:?}");
    }
}

/// A square's offset moves every side by the distance, outward or in.
#[test]
fn an_offset_moves_the_bounds_by_its_distance_either_way() {
    for (distance, join, lo, hi) in [
        (-1.5, LineJoin::Miter, 1.5, 8.5),
        (2.0, LineJoin::Bevel, -2.0, 12.0),
    ] {
        let got = geometry(offset(one(0., 0., 10., 10.), distance, join), 2).unwrap();
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for [x, y] in anchors(&got).concat() {
            bounds = [
                bounds[0].min(x),
                bounds[1].min(y),
                bounds[2].max(x),
                bounds[3].max(y),
            ];
        }
        for (got, want) in bounds.iter().zip([lo, lo, hi, hi]) {
            assert!((got - want).abs() < 1e-4, "{distance}: {bounds:?}");
        }
    }
}

#[test]
fn an_offset_grows_the_filled_area_of_holes_and_inverted_paths() {
    let subtracted = path(vec![
        rect(20., 20., 80., 80., PathOp::Combine),
        rect(40., 40., 60., 60., PathOp::Subtract),
    ]);
    // The same ring as one component, the hole wound the other way.
    let wound = path(vec![
        rect(20., 20., 80., 80., PathOp::Combine),
        sub(
            &[[40., 40.], [40., 60.], [60., 60.], [60., 40.]],
            true,
            PathOp::Join,
        ),
    ]);
    for ring in [subtracted, wound] {
        let got = area(&filled(offset(ring, 5.0, LineJoin::Miter), 2));
        assert!((got - (4900.0 - 100.0)).abs() < 0.5, "{got}");
    }
    let mut outside = one(20., 20., 80., 80.);
    outside.inverted = true;
    let plane = filled(offset(outside, 5.0, LineJoin::Miter), 2);
    assert_eq!(at(&plane, 22, 22), 1.0);
    assert_eq!(at(&plane, 30, 30), 0.0);
}

fn stroke(width: f32, cap: LineCap, dashes: &[f32], dash_offset: f32) -> VectorStroke {
    VectorStroke {
        width,
        paint: VectorPaint::Solid([1.0; 3]),
        opacity: 1.0,
        align: StrokeAlign::Center,
        cap,
        join: LineJoin::Miter,
        miter_limit: 4.0,
        dashes: dashes.to_vec(),
        dash_offset,
        width_profile: None,
    }
}

fn outline(p: VectorPath, stroke: VectorStroke) -> Vec<pixl_engine::graph::Node> {
    let kind = NodeKind::PathOutlineStroke(PathOutlineStroke { stroke });
    vec![literal(1, p), node(2, kind, &[("geometry", 1)])]
}

fn line(a: [f32; 2], b: [f32; 2]) -> VectorPath {
    path(vec![sub(&[a, b], false, PathOp::Combine)])
}

fn stroked(p: VectorPath, stroke: VectorStroke) -> Vec<pixl_engine::graph::Node> {
    let kind = NodeKind::VectorStroke(StrokeNode {
        canvas: [SIDE; 2],
        stroke,
    });
    vec![literal(1, p), node(2, kind, &[("geometry", 1)])]
}

#[test]
fn outline_areas_of_a_line_by_cap_and_profile() {
    let fan = 4.0 * 12.5 * (std::f64::consts::PI / 4.0).sin();
    for (cap, want) in [
        (LineCap::Butt, 500.0),
        (LineCap::Square, 600.0),
        (LineCap::Round, 500.0 + 2.0 * fan),
    ] {
        let p = outline(line([10., 20.], [60., 20.]), stroke(10.0, cap, &[], 0.0));
        let got = shoelace(&geometry(p, 2).unwrap()).abs();
        assert!((got - want).abs() < 0.01, "{cap:?}: {got}");
    }
    // Width 10 at the start to 30 at the end over 100 px: a trapezium.
    let mut s = stroke(10.0, LineCap::Butt, &[], 0.0);
    s.width_profile = Some(WidthProfile {
        points: vec![(0.0, 1.0), (1.0, 3.0)],
    });
    let p = outline(line([10., 50.], [110., 50.]), s);
    let got = shoelace(&geometry(p, 2).unwrap()).abs();
    assert!((got - 2000.0).abs() < 0.01, "{got}");
}

#[test]
fn an_inner_ring_cuts_only_its_own_band() {
    let two = path(vec![
        rect(60., 60., 70., 70., PathOp::Combine),
        rect(15., 15., 115., 115., PathOp::Combine),
    ]);
    let plane = filled(outline(two, stroke(2.0, LineCap::Butt, &[], 0.0)), 2);
    assert_eq!(at(&plane, 60, 65), 1.0, "the small square's outline");
    assert_eq!(at(&plane, 65, 65), 0.0, "its inside");
    assert_eq!(at(&plane, 15, 65), 1.0, "the large square's outline");
    assert_eq!(at(&plane, 30, 30), 0.0, "between them");
}

/// A square's side is flattened into many short pieces; the band's inner
/// corner still sits half a width inside both sides.
#[test]
fn a_wide_stroke_keeps_its_inner_corners() {
    let p = one(20., 20., 80., 80.);
    let got = geometry(outline(p, stroke(20.0, LineCap::Butt, &[], 0.0)), 2).unwrap();
    // 80² outside less 40² inside, the inner ring wound the other way.
    let net = shoelace(&got).abs();
    assert!((net - 4800.0).abs() < 0.01, "{net}");
}

#[test]
fn a_stroke_wider_than_the_shape_is_solid() {
    for width in [30.0, 250.0] {
        let p = one(60., 60., 70., 70.);
        let plane = filled(outline(p, stroke(width, LineCap::Butt, &[], 0.0)), 2);
        assert_eq!(at(&plane, 65, 65), 1.0, "width {width}");
    }
}

#[test]
fn a_hairpin_has_no_spike() {
    let p = path(vec![sub(
        &[[0., 0.], [10., 0.], [0., 0.000_001]],
        false,
        PathOp::Combine,
    )]);
    let got = geometry(outline(p, stroke(2.0, LineCap::Butt, &[], 0.0)), 2).unwrap();
    let points = anchors(&got).concat();
    assert!(!points.is_empty(), "no outline");
    for [x, y] in points {
        assert!(
            (-1.01..=11.01).contains(&x) && (-1.01..=1.01).contains(&y),
            "({x}, {y})"
        );
    }
}

#[test]
fn a_dash_offset_passes_a_zero_entry() {
    // Widths of 2: a period of 6 px, entered 3 px in, half way through the
    // third entry.
    let s = stroke(2.0, LineCap::Butt, &[1.0, 0.0, 1.0, 1.0], 1.5);
    let got = geometry(outline(line([10., 20.], [20., 20.]), s), 2).unwrap();
    let spans: Vec<[f32; 2]> = anchors(&got)
        .iter()
        .map(|s| {
            s.iter().fold([f32::MAX, f32::MIN], |b, p| {
                [b[0].min(p[0]), b[1].max(p[0])]
            })
        })
        .collect();
    assert_eq!(spans, [[10., 11.], [13., 15.], [15., 17.], [19., 20.]]);
}

#[test]
fn an_odd_dash_pattern_repeats_to_alternate() {
    // One entry of 3 widths, 12 px: 12 on, 12 off, for both strokers.
    let s = stroke(4.0, LineCap::Butt, &[3.0], 0.0);
    let p = line([0., 20.], [100., 20.]);
    for plane in [
        alpha(stroked(p.clone(), s.clone()), 2),
        filled(outline(p, s), 2),
    ] {
        assert_eq!(at(&plane, 6, 20), 1.0);
        assert_eq!(at(&plane, 18, 20), 0.0);
        assert_eq!(at(&plane, 30, 20), 1.0);
    }
}

#[test]
fn a_dash_pattern_too_fine_is_refused() {
    for width in [1e-6, 1e-20] {
        let s = stroke(width, LineCap::Butt, &[1.0, 1.0], 0.0);
        let p = line([0., 0.], [100., 0.]);
        for nodes in [stroked(p.clone(), s.clone()), outline(p.clone(), s.clone())] {
            let e = value(nodes, 2).map(|_| ()).unwrap_err().to_string();
            assert!(e.contains("stroke.dashes"), "{e}");
        }
    }
}

#[test]
fn arrowhead_vertices() {
    let kind = NodeKind::PathArrowhead(PathArrowhead {
        ends: ArrowEnds::End,
        size: 5.0,
        wing_angle_degrees: 30.0,
    });
    let nodes = vec![
        literal(1, line([0., 0.], [10., 0.])),
        node(2, kind, &[("geometry", 1)]),
    ];
    let got = anchors(&geometry(nodes, 2).unwrap());
    let back = 10.0 - 5.0 * 30f32.to_radians().cos();
    // Wing, tip, wing, notch.
    let want = [[back, -2.5], [10.0, 0.0], [back, 2.5], [8.25, 0.0]];
    assert_eq!(got.len(), 1);
    for (p, w) in got[0].iter().zip(want) {
        assert!(
            (p[0] - w[0]).abs() < 1e-4 && (p[1] - w[1]).abs() < 1e-4,
            "{got:?}"
        );
    }
}

#[test]
fn simplify_stays_within_its_tolerance() {
    let zigzag: Vec<[f32; 2]> = (0..40)
        .map(|i| [i as f32 * 3.0, (i % 2) as f32 * 0.8 + i as f32 * 0.1])
        .collect();
    let kind = NodeKind::PathSimplify(PathSimplify { tolerance: 1.0 });
    let nodes = vec![
        literal(1, path(vec![sub(&zigzag, false, PathOp::Combine)])),
        node(2, kind, &[("geometry", 1)]),
    ];
    let out = anchors(&geometry(nodes, 2).unwrap()).remove(0);
    assert!(out.len() < zigzag.len());
    for p in zigzag {
        let near = out.windows(2).any(|w| {
            let (a, e) = (w[0], [w[1][0] - w[0][0], w[1][1] - w[0][1]]);
            let t = (((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / (e[0] * e[0] + e[1] * e[1]))
                .clamp(0.0, 1.0);
            (p[0] - a[0] - t * e[0]).hypot(p[1] - a[1] - t * e[1]) <= 1.0001
        });
        assert!(near, "{p:?}");
    }
}

#[test]
fn simplify_drops_what_is_within_its_tolerance() {
    let jitter: Vec<[f32; 2]> = (0..=10)
        .map(|i| [i as f32 * 2.0, if i % 2 == 0 { 0.2 } else { -0.2 }])
        .collect();
    let line = path(vec![sub(&jitter, false, PathOp::Combine)]);
    let simplified = |p: VectorPath, tolerance| {
        let kind = NodeKind::PathSimplify(PathSimplify { tolerance });
        geometry(vec![literal(1, p), node(2, kind, &[("geometry", 1)])], 2)
    };
    let loose = simplified(line.clone(), 0.5).unwrap();
    assert_eq!(anchors(&loose), [[[0.0, 0.2], [20.0, 0.2]]]);
    // A corner stands 14 off the chord and is kept; what lies 0.3 and 0.2 off
    // the two arms goes.
    let bent = [
        [10.0, 10.0],
        [20.0, 10.3],
        [30.0, 10.0],
        [30.0, 20.0],
        [30.2, 25.0],
        [30.0, 30.0],
    ];
    let bent = path(vec![sub(&bent, false, PathOp::Combine)]);
    assert_eq!(
        anchors(&simplified(bent, 1.0).unwrap()),
        [[[10.0, 10.0], [30.0, 10.0], [30.0, 30.0]]]
    );
    let tight = simplified(line.clone(), 0.01).unwrap();
    assert!(anchors(&tight)[0].len() > 5, "{tight:?}");
    // A closed loop stays closed.
    let square = simplified(one(5., 7., 25., 37.), 0.5).unwrap();
    assert!(square.subpaths[0].closed);
    assert_eq!(
        anchors(&square),
        [[[5.0, 7.0], [25.0, 7.0], [25.0, 37.0], [5.0, 37.0]]]
    );
    let e = simplified(line, 0.0).unwrap_err().to_string();
    assert!(e.contains("tolerance"), "{e}");
}

/// The straight colour and alpha of pixel `(x, y)` on a `w`-wide canvas.
fn pixel(nodes: Vec<pixl_engine::graph::Node>, uid: u128, w: u32, x: u32, y: u32) -> [f32; 4] {
    let Value::Image(img) = value(nodes, uid).unwrap() else {
        panic!("node {uid} made no picture")
    };
    let k = (y * w + x) as usize;
    let c = usize::from(img.channels);
    let rgb = img.rgb.cpu().unwrap();
    let a = img.alpha.as_ref().map_or(1.0, |a| a.cpu().unwrap()[k]);
    [rgb[k * c], rgb[k * c + 1], rgb[k * c + 2], a]
}

/// A `32 × 16` rectangle filled with `paint`.
fn painted(paint: VectorPaint) -> Vec<pixl_engine::graph::Node> {
    let kind = NodeKind::VectorFill(VectorFill {
        canvas: [32, 16],
        paint,
    });
    vec![
        literal(1, one(0., 0., 32., 16.)),
        node(2, kind, &[("geometry", 1)]),
    ]
}

fn two_stops(a: [f32; 3], b: [f32; 3]) -> Vec<GradientStopPaint> {
    vec![
        GradientStopPaint {
            position: 0.0,
            colour: a,
        },
        GradientStopPaint {
            position: 1.0,
            colour: b,
        },
    ]
}

#[test]
fn gradient_fills_ramp_in_canvas_pixels() {
    let linear = VectorPaint::LinearGradient {
        stops: two_stops([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        start: [2.0, 8.0],
        end: [30.0, 8.0],
    };
    let radial = VectorPaint::RadialGradient {
        stops: two_stops([1.0; 3], [0.0; 3]),
        centre: [16.0, 8.0],
        radius: 8.0,
    };
    // Pixel centres: t = 0.5 / 28 and 27.5 / 28 along the line; √0.5 / 8 and
    // past the radius from the centre.
    let (near, far) = (0.5 / 28.0, 27.5 / 28.0);
    let centre = 1.0 - 0.5f32.sqrt() / 8.0;
    for (name, paint, x, want) in [
        ("linear, first", linear.clone(), 2, [1.0 - near, 0.0, near]),
        ("linear, last", linear, 29, [1.0 - far, 0.0, far]),
        ("radial, centre", radial.clone(), 16, [centre; 3]),
        ("radial, outside", radial, 24, [0.0; 3]),
    ] {
        let got = pixel(painted(paint), 2, 32, x, 8);
        for (g, w) in got.iter().zip([want[0], want[1], want[2], 1.0]) {
            assert!((g - w).abs() < 1e-5, "{name}: {got:?}");
        }
    }
}

/// A 4 × 4 tile, red but for a green first texel, at two pixels a texel.
#[test]
fn a_pattern_fill_repeats_its_tile() {
    let mut texels = [255u8, 0, 0, 255].repeat(16);
    texels[..4].copy_from_slice(&[0, 255, 0, 255]);
    let mut tile = Vec::new();
    let mut enc = png::Encoder::new(&mut tile, 4, 4);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&texels).unwrap();
    writer.finish().unwrap();
    let nodes = painted(VectorPaint::Pattern {
        source: RasterRef::PngBytes(tile),
        scale: [2.0, 2.0],
    });
    let px = |x, y| pixel(nodes.clone(), 2, 32, x, y);
    let red = px(4, 4);
    assert_eq!(red, px(12, 4), "the next tile");
    assert_eq!(red, px(20, 4), "and the one after");
    assert!(
        red[0] > red[1] && red[0] > red[2] && red[3] == 1.0,
        "{red:?}"
    );
    let green = px(0, 0);
    assert!(green[1] > green[0] && green[3] == 1.0, "{green:?}");
    assert_eq!(green, px(9, 9), "the green texel again, a tile on");
}

/// A document's `VectorStack`: each fill over the last, the strokes on top.
#[test]
fn a_vector_stack_paints_fills_then_strokes_in_order() {
    let layer = |kind| DocumentLayer {
        name: "l".into(),
        enabled: true,
        opacity: 1.0,
        blend: Blend::NORMAL,
        mask: None,
        transform: LayerTransform {
            offset: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation_degrees: 0.0,
            anchor: [0.0, 0.0],
            warp: None,
        },
        kind,
        styles: Vec::new(),
        liquify: Vec::new(),
    };
    let mut red = stroke(2.0, LineCap::Butt, &[], 0.0);
    red.paint = VectorPaint::Solid([1.0, 0.0, 0.0]);
    let document = Document {
        width: 16,
        height: 16,
        layers: vec![
            layer(DocumentLayerKind::Solid {
                colour: [0.0, 0.0, 1.0],
            }),
            layer(DocumentLayerKind::VectorStack {
                path: one(2., 2., 14., 14.),
                fills: vec![
                    VectorPaint::Solid([1.0, 0.0, 0.0]),
                    VectorPaint::Solid([0.0, 1.0, 0.0]),
                ],
                strokes: vec![red],
            }),
        ],
    };
    let graph = graph_from_document(&document, Uid(0), None).unwrap();
    let out = graph.outputs[0].from.0;
    let px = |x, y| pixel(graph.nodes.clone(), out, 16, x, y);
    assert_eq!(px(8, 8), [0.0, 1.0, 0.0, 1.0], "the second fill");
    // Half a pixel inside the edge, the 2 px band covers it whole.
    assert_eq!(px(2, 8), [1.0, 0.0, 0.0, 1.0], "the stroke");
    assert_eq!(px(0, 8), [0.0, 0.0, 1.0, 1.0], "the backdrop");
}

/// A profile from nothing at the start to the whole width at the end.
#[test]
fn a_live_variable_width_stroke_tapers() {
    let mut s = stroke(6.0, LineCap::Butt, &[], 0.0);
    s.width_profile = Some(WidthProfile {
        points: vec![(0.0, 0.0), (1.0, 1.0)],
    });
    let plane = alpha(stroked(line([2., 8.], [30., 8.]), s), 2);
    // Two pixels off the centreline: half widths of 0.16 and 2.95.
    assert_eq!(at(&plane, 3, 10), 0.0, "the thin end");
    assert!(at(&plane, 29, 10) > 0.9, "the thick end");
}

#[test]
fn rounded_square_area() {
    let kind = NodeKind::PathRoundedCorners(PathRoundedCorners { radius: 10.0 });
    let nodes = vec![
        literal(1, one(0., 0., 40., 40.)),
        node(2, kind, &[("geometry", 1)]),
    ];
    let got = shoelace(&geometry(nodes, 2).unwrap()).abs();
    // Each corner loses r² less its 4-chord quarter disc.
    let lost = 100.0 - 4.0 * 50.0 * (std::f64::consts::PI / 8.0).sin();
    assert!((got - (1600.0 - 4.0 * lost)).abs() < 0.01, "{got}");
}

/// A 40 × 30 rectangle at `(5, 7)` with radius 10: each corner is the quarter
/// circle about the point 10 in from both sides, in four steps of 22.5°.
#[test]
fn rounded_corners_lie_on_their_circles() {
    let kind = NodeKind::PathRoundedCorners(PathRoundedCorners { radius: 10.0 });
    let nodes = vec![
        literal(1, one(5., 7., 45., 37.)),
        node(2, kind, &[("geometry", 1)]),
    ];
    let knots = anchors(&geometry(nodes, 2).unwrap()).concat();
    assert_eq!(knots.len(), 20);
    // Each corner's centre and the angle its arc starts at (y down).
    for ([x, y], from) in [
        ([15.0f64, 17.0f64], 180.0f64),
        ([35.0, 17.0], 270.0),
        ([35.0, 27.0], 0.0),
        ([15.0, 27.0], 90.0),
    ] {
        for step in 0..=4 {
            let (sin, cos) = (from + 22.5 * f64::from(step)).to_radians().sin_cos();
            let want = [(x + 10.0 * cos) as f32, (y + 10.0 * sin) as f32];
            assert!(
                knots
                    .iter()
                    .any(|k| (k[0] - want[0]).hypot(k[1] - want[1]) < 1e-3),
                "no knot at {want:?}"
            );
        }
    }
}

#[test]
fn a_live_shape_out_of_bounds_is_refused_by_field() {
    let polygon = |rect: [f32; 4], sides, star_ratio| LiveShape::Polygon {
        rect,
        sides,
        star_ratio,
    };
    let square = [0.0, 0.0, 10.0, 10.0];
    for (shape, field) in [
        (polygon(square, 4_000_000_000, 1.0), "shape.Polygon.sides"),
        (polygon(square, 2, 1.0), "shape.Polygon.sides"),
        (polygon(square, 5, f32::NAN), "shape.Polygon.star_ratio"),
        (
            LiveShape::Ellipse {
                rect: [0.0, 0.0, f32::INFINITY, 1.0],
            },
            "shape.Ellipse.rect",
        ),
        (
            LiveShape::Triangle {
                rect: [3e38, 0.0, 3e38, 1.0],
            },
            "shape.Triangle.rect",
        ),
        (
            LiveShape::Rect {
                rect: square,
                radii: [f32::NAN; 4],
            },
            "shape.Rect.radii",
        ),
    ] {
        let kind = NodeKind::PathLiveShape(PathLiveShape { shape });
        let e = geometry(vec![node(1, kind, &[])], 1)
            .unwrap_err()
            .to_string();
        assert!(e.contains(field), "{field}: {e}");
    }
}
