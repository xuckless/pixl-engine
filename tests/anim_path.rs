//! Values of `TrimPath`, `MorphPath`, `PathPoint`, `RepeaterTransform` and
//! `TextMetrics`.

#[path = "common/font.rs"]
mod font;
#[path = "common/graph.rs"]
mod graph;

use std::sync::Arc;

use graph::*;
use pixl_engine::graph::curve::{Curve, ParamCurve};
use pixl_engine::graph::lower::curve_from_bezier;
use pixl_engine::graph::nodes::anim::morph_path::MorphPath;
use pixl_engine::graph::nodes::anim::path_point::{PathAlong, PathPoint, PathRead};
use pixl_engine::graph::nodes::anim::repeater_transform::RepeaterTransform;
use pixl_engine::graph::nodes::anim::text_animator::TextAnimator;
use pixl_engine::graph::nodes::anim::text_animator_opacity::TextAnimatorOpacity;
use pixl_engine::graph::nodes::anim::trim_path::TrimPath;
use pixl_engine::graph::nodes::constant::Constant;
use pixl_engine::graph::nodes::text::glyph_outlines::GlyphOutlines;
use pixl_engine::graph::nodes::text::text_layout::{Frame, TextLayout};
use pixl_engine::graph::nodes::text::text_metrics::TextMetrics;
use pixl_engine::graph::nodes::text::text_shape::TextShape;
use pixl_engine::graph::query::GraphView;
use pixl_engine::graph::{Graph, Node, NodeKind, Op, Resources, Uid, Value};
use pixl_engine::*;

fn square(side: f32) -> VectorPath {
    path(vec![rect(0., 0., side, side, PathOp::Combine)])
}

#[test]
fn trim_cuts_a_square_by_arc_length() {
    let kind = NodeKind::TrimPath(TrimPath {
        start: 0.25,
        end: 0.75,
    });
    let nodes = vec![literal(1, square(40.)), node(2, kind, &[("path", 1)])];
    let got = geometry(nodes, 2).unwrap();
    assert!(!got.subpaths[0].closed);
    // Half way round from the top right corner: down the right side and back
    // along the bottom, the flattening's points between.
    let run = anchors(&got).remove(0);
    let near = |p: &[f32; 2], x: f32, y: f32| (p[0] - x).abs() < 1e-4 && (p[1] - y).abs() < 1e-4;
    assert!(near(&run[0], 40., 0.) && near(&run[run.len() - 1], 0., 40.));
    assert!(run.iter().any(|p| near(p, 40., 40.)));
    assert!(
        run.iter()
            .all(|p| (p[0] - 40.).abs() < 1e-4 || (p[1] - 40.).abs() < 1e-4),
        "{run:?}"
    );
}

#[test]
fn trim_keeps_the_stated_window_of_an_open_line_and_a_closed_path() {
    let line = path(vec![sub(&[[0., 0.], [100., 0.]], false, PathOp::Combine)]);
    let cut = |p: VectorPath, start: f32, end: f32| {
        let kind = NodeKind::TrimPath(TrimPath { start, end });
        geometry(vec![literal(1, p), node(2, kind, &[("path", 1)])], 2)
    };
    let got = cut(line.clone(), 0.25, 0.75).unwrap();
    assert!(!got.subpaths[0].closed);
    let knots = &got.subpaths[0].knots;
    assert!((knots[0].anchor[0] - 25.0).abs() < 1e-3);
    assert!((knots[knots.len() - 1].anchor[0] - 75.0).abs() < 1e-3);
    for k in knots {
        assert!(k.anchor[1].abs() < 1e-6 && k.in_ctrl == k.anchor && k.out_ctrl == k.anchor);
    }
    let whole = cut(square(10.), 0.0, 1.0).unwrap();
    assert!(whole.subpaths[0].closed && whole.subpaths[0].knots.len() >= 4);
    match cut(line, 0.75, 0.25) {
        Err(PixlError::InvalidRequest { field, .. }) => assert!(field.ends_with("start")),
        other => panic!("start past end: {other:?}"),
    }
}

#[test]
fn morph_ends_are_its_paths_and_a_mismatch_is_refused_by_field() {
    let open = |ends: &[[f32; 2]]| path(vec![sub(ends, false, PathOp::Combine)]);
    let a = open(&[[0., 0.], [10., 0.]]);
    let mut b = open(&[[0., 10.], [10., 20.]]);
    b.fill_rule = FillRule::EvenOdd;
    let morph = |b: &VectorPath, t: f32| {
        let kind = NodeKind::MorphPath(MorphPath { t });
        let nodes = vec![
            literal(1, a.clone()),
            literal(2, b.clone()),
            node(3, kind, &[("a", 1), ("b", 2)]),
        ];
        geometry(nodes, 3)
    };
    for (t, y) in [(0.0, 0.0), (0.5, 10.0), (1.0, 20.0)] {
        let got = morph(&b, t).unwrap();
        assert_eq!(got.subpaths[0].knots[1].anchor[1], y, "t {t}");
        assert_eq!(got.fill_rule, FillRule::NonZero, "the first path's");
    }
    for (other, t, want) in [
        (open(&[[0., 0.]]), 0.5, "b.subpaths[0].knots"),
        (b.clone(), 1.5, "t"),
    ] {
        match morph(&other, t) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert!(field.ends_with(want), "{field} for {want}")
            }
            got => panic!("{want}: {got:?}"),
        }
    }
}

#[test]
fn morph_midpoint_of_two_squares() {
    let kind = NodeKind::MorphPath(MorphPath { t: 0.5 });
    let nodes = vec![
        literal(1, square(10.)),
        literal(2, square(30.)),
        node(3, kind, &[("a", 1), ("b", 2)]),
    ];
    let got = geometry(nodes, 3).unwrap();
    assert_eq!(
        anchors(&got),
        [[[0., 0.], [20., 0.], [20., 20.], [0., 20.]]]
    );
}

/// Where `PathPoint` puts a thing, and its heading in degrees.
fn point(p: VectorPath, progress: f64) -> ([f64; 2], f64) {
    let kind = NodeKind::PathPoint(PathPoint {
        progress,
        orient: true,
    });
    let nodes = vec![literal(1, p), node(2, kind, &[("path", 1)])];
    let Value::Transform(m) = value(nodes, 2).unwrap() else {
        panic!("no transform")
    };
    ([m[12], m[13]], m[1].atan2(m[0]).to_degrees())
}

#[test]
fn path_point_on_a_line_and_a_square() {
    let line = path(vec![sub(&[[0., 0.], [30., 40.]], false, PathOp::Combine)]);
    let (p, heading) = point(line, 0.5);
    assert!((p[0] - 15.0).abs() < 1e-9 && (p[1] - 20.0).abs() < 1e-9);
    assert!((heading - (4.0f64 / 3.0).atan().to_degrees()).abs() < 1e-6);
    // A side and a half round, then the closed seam at both ends.
    for (progress, want, turn) in [
        (0.375, [40., 20.], 90.0),
        (0.0, [0., 0.], 0.0),
        (1.0, [0., 0.], -90.0),
    ] {
        let (p, heading) = point(square(40.), progress);
        assert!((p[0] - want[0]).abs() < 1e-9 && (p[1] - want[1]).abs() < 1e-9);
        assert!((heading - turn).abs() < 1e-6, "{progress}: {heading}");
    }
}

#[test]
fn path_point_on_a_circle() {
    let circle = pixl_engine::graph::nodes::document::path_live_shape::PathLiveShape {
        shape: LiveShape::Ellipse {
            rect: [0., 0., 200., 200.],
        },
    };
    let p = geometry(vec![node(1, NodeKind::PathLiveShape(circle), &[])], 1).unwrap();
    for progress in [0.0, 0.25, 0.5, 1.0] {
        let (got, _) = point(p.clone(), progress);
        let r = (got[0] - 100.0).hypot(got[1] - 100.0);
        // The cubic circle is within 0.03 % of the radius, its flattening
        // chords within 2 px of length.
        assert!((r - 100.0).abs() < 0.05, "{progress}: {r}");
    }
    let (start, _) = point(p.clone(), 0.0);
    let (end, _) = point(p, 1.0);
    assert!((start[0] - end[0]).hypot(start[1] - end[1]) < 1e-9);
}

#[test]
fn repeater_copy_n_is_the_step_n_times() {
    let copy = |copy, offset, rotation, scale| {
        let kind = NodeKind::RepeaterTransform(RepeaterTransform {
            copy,
            offset,
            rotation,
            scale,
            anchor: [0.0, 0.0],
        });
        match value(vec![node(1, kind, &[])], 1).unwrap() {
            Value::Transform(m) => [m[0], m[1], m[4], m[5], m[12], m[13]],
            _ => panic!("no transform"),
        }
    };
    let close = |got: [f64; 6], want: [f64; 6]| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-9, "{got:?} for {want:?}");
        }
    };
    close(
        copy(3, [5.0, 2.0], 0.0, [1.0, 1.0]),
        [1., 0., 0., 1., 15., 6.],
    );
    close(
        copy(3, [0.0, 0.0], 30.0, [1.0, 1.0]),
        [0., 1., -1., 0., 0., 0.],
    );
    close(
        copy(3, [0.0, 0.0], 0.0, [2.0, 3.0]),
        [8., 0., 0., 27., 0., 0.],
    );
    // The step turns the offsets before it: R90·(10, 0) + (10, 0), 180°.
    close(
        copy(2, [10.0, 0.0], 90.0, [1.0, 1.0]),
        [-1., 0., 0., -1., 10., 10.],
    );
    close(
        copy(0, [10.0, 0.0], 90.0, [2.0, 1.0]),
        [1., 0., 0., 1., 0., 0.],
    );
}

// ── Graph-editor curves ────────────────────────────────────────────────────

fn secs(s: i64) -> Time {
    Time::new(s, 1).unwrap()
}

fn key(at: i64, value: f64, in_handle: (f64, f64), out_handle: (f64, f64)) -> BezierKey {
    BezierKey {
        at: secs(at),
        value,
        in_handle,
        out_handle,
    }
}

fn near(a: f64, b: f64, eps: f64) {
    assert!((a - b).abs() <= eps, "{a} != {b} (eps {eps})");
}

/// What a `Constant` under `curve_from_bezier(curve)` is at `at`.
fn lowered(curve: &BezierCurve, at: Time) -> f64 {
    let mut constant: Node = node(1, NodeKind::Constant(Constant { value: 0.0 }), &[]);
    constant.curves.push(ParamCurve {
        path: "/value".into(),
        curve: curve_from_bezier(curve),
    });
    let graph = Graph {
        nodes: vec![constant],
        outputs: Vec::new(),
    };
    match GraphView::new(&graph, &Resources::empty())
        .value(Uid(1), at)
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("no scalar: {other:?}"),
    }
}

#[test]
fn bezier_endpoints_clamp_and_symmetric_midpoint() {
    let ease = BezierCurve {
        keys: vec![
            key(0, 0.0, (0.0, 0.0), (0.5, 0.0)),
            key(2, 10.0, (-0.5, 0.0), (0.0, 0.0)),
        ],
    };
    // Third handles along the line 0 → 10 over 2 s.
    let line = BezierCurve {
        keys: vec![
            key(0, 0.0, (0.0, 0.0), (2.0 / 3.0, 10.0 / 3.0)),
            key(2, 10.0, (-2.0 / 3.0, -10.0 / 3.0), (0.0, 0.0)),
        ],
    };
    ease.validate("curve").unwrap();
    for (curve, at, want) in [
        (&ease, secs(0), 0.0),
        (&ease, secs(1), 5.0),
        (&ease, secs(2), 10.0),
        (&ease, secs(-5), 0.0),
        (&ease, secs(99), 10.0),
        (&line, secs(1), 5.0),
        (&line, Time::from_seconds_f64(0.5), 2.5),
    ] {
        near(curve.sample(at), want, 1e-9);
        near(lowered(curve, at), want, 1e-9);
    }
}

#[test]
fn bezier_velocity_is_the_slope_inside_the_span_and_zero_outside() {
    let ramp = |from: f64, to: f64| BezierCurve {
        keys: vec![
            key(0, from, (0.0, 0.0), (2.0 / 3.0, (to - from) / 3.0)),
            key(2, to, (-2.0 / 3.0, (from - to) / 3.0), (0.0, 0.0)),
        ],
    };
    near(ramp(0.0, 10.0).velocity(secs(1)), 5.0, 1e-9);
    assert_eq!(ramp(0.0, 10.0).velocity(secs(99)), 0.0);
    assert!(ramp(10.0, 0.0).velocity(secs(1)) < 0.0);
}

#[test]
fn bezier_validate_refuses_by_field() {
    let pair = |first: (f64, f64), second: (f64, f64)| {
        vec![
            key(0, 0.0, (0.0, 0.0), first),
            key(2, 10.0, second, (0.0, 0.0)),
        ]
    };
    for (keys, want) in [
        (pair((3.0, 1.0), (-0.5, 0.0)), "out_handle.0"),
        (pair((0.5, 0.0), (0.5, 0.0)), "in_handle.0"),
        (
            vec![
                key(1, 0.0, (0.0, 0.0), (0.0, 0.0)),
                key(1, 1.0, (0.0, 0.0), (0.0, 0.0)),
            ],
            ".at",
        ),
        (Vec::new(), "curve"),
        (vec![key(0, f64::NAN, (0.0, 0.0), (0.0, 0.0))], ".value"),
    ] {
        match (BezierCurve { keys }).validate("curve") {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert!(field.ends_with(want), "{field} for {want}")
            }
            other => panic!("{want}: {other:?}"),
        }
    }
}

#[test]
fn a_track_and_its_bezier_curve_agree() {
    let track = |easing| Track {
        keys: [(0, 0.0f64), (2, 10.0)]
            .map(|(at, value)| Keyframe {
                at: secs(at),
                value,
                easing,
            })
            .to_vec(),
    };
    // Smoothstep's end slopes are its own handles, so both convert exactly.
    for easing in [Easing::Linear, Easing::Smoothstep] {
        let track = track(easing);
        let curve = BezierCurve::from_track(&track).unwrap();
        for s in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0] {
            let at = Time::from_seconds_f64(s);
            near(curve.sample(at), track.sample(at).unwrap(), 1e-6);
        }
    }
    let linear = BezierCurve::from_track(&track(Easing::Linear)).unwrap();
    near(linear.sample(Time::from_seconds_f64(0.5)), 2.5, 1e-9);
    let back = linear.to_track(Easing::Smoothstep);
    assert_eq!(back.keys.len(), 2);
    assert_eq!(back.keys[1].value, 10.0);
    assert_eq!(back.keys[0].easing, Easing::Smoothstep);
    match BezierCurve::from_track(&Track { keys: Vec::new() }) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "track"),
        other => panic!("empty track: {other:?}"),
    }
}

// ── Text animators ─────────────────────────────────────────────────────────

/// `text` at 100 px in the made font (every advance an em, "A" a square
/// 10..90 px of it on the baseline), laid at (10, 20): nodes 1 to 3, the
/// last the outlines; and the value of `more`, a node after them.
fn lettered(text: &str, more: Node) -> Value {
    let point = Frame::Point {
        origin: [10.0, 20.0],
    };
    set(text, point, Overflow::Refuse, more).unwrap()
}

/// [`lettered`] in `frame`, what does not fit done as `overflow` states.
fn set(text: &str, frame: Frame, overflow: Overflow, more: Node) -> Result<Value, PixlError> {
    let span = Span {
        text: text.into(),
        font: "made".into(),
        fallback_fonts: Vec::new(),
        size_px: 100.0,
        features: Vec::new(),
        variations: Vec::new(),
        language: Language::Unspecified,
        script: ScriptChoice::FromText,
        letter_spacing: 0.0,
        word_spacing: 0.0,
    };
    let shape = NodeKind::TextShape(TextShape {
        direction: Direction::LeftToRight,
        spans: vec![span],
    });
    let layout = NodeKind::TextLayout(TextLayout {
        frame,
        align: Alignment::Start,
        block_align: BlockAlign::Start,
        line_height: LineHeight::FromFontMetrics,
        paragraph_spacing: 0.0,
        first_line_indent: 0.0,
        tabs: TabStops {
            stops: Vec::new(),
            interval: 400.0,
        },
        overflow,
    });
    let uid = more.uid;
    let graph = Graph {
        nodes: vec![
            node(1, shape, &[]),
            node(2, layout, &[("glyphs", 1)]),
            node(
                3,
                NodeKind::GlyphOutlines(GlyphOutlines {}),
                &[("glyphs", 2)],
            ),
            more,
        ],
        outputs: Vec::new(),
    };
    let mut res = Resources::empty();
    let made = FontData::parse(font::spaced_font(), FontFormat::OpenType, 0).unwrap();
    res.fonts.insert("made".into(), Arc::new(made));
    GraphView::new(&graph, &res).value(uid, Time::ZERO)
}

/// The outlines of `text` as they stand, and each contour's box.
fn outlines(text: &str) -> (Vec<Vec<[f32; 2]>>, Vec<[f32; 4]>) {
    let again = node(
        4,
        NodeKind::GlyphOutlines(GlyphOutlines {}),
        &[("glyphs", 2)],
    );
    let Value::Geometry(g) = lettered(text, again) else {
        panic!("no outlines of {text}");
    };
    let contours = anchors(&g);
    let boxes = contours
        .iter()
        .map(|c| {
            c.iter()
                .fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |b, p| {
                    [
                        b[0].min(p[0]),
                        b[1].min(p[1]),
                        b[2].max(p[0]),
                        b[3].max(p[1]),
                    ]
                })
        })
        .collect();
    (contours, boxes)
}

/// Each selected glyph is scaled, turned about its own origin, then moved;
/// a space draws nothing and still advances.
#[test]
fn a_text_animator_moves_each_glyph_about_its_own_origin() {
    for (text, second) in [("AA", 100.0), ("A A", 200.0)] {
        let (before, boxes) = outlines(text);
        assert_eq!(before.len(), 2);
        // The square's left side is 0.1 em past its origin.
        let origin = |i: usize| [boxes[i][0] - 10.0, boxes[i][3]];
        assert!((origin(0)[0] - 10.0).abs() < 1e-4);
        assert!(
            (origin(1)[0] - origin(0)[0] - second).abs() < 1e-4,
            "{text}"
        );
        let animator = NodeKind::TextAnimator(TextAnimator {
            range_start: 0.0,
            range_end: 1.0,
            feather: 0.0,
            offset: [5.0, -5.0],
            rotation_degrees: 90.0,
            scale: [2.0, 1.0],
        });
        let moved = node(4, animator, &[("path", 3), ("glyphs", 2)]);
        let Value::Geometry(after) = lettered(text, moved) else {
            panic!("no geometry");
        };
        for (i, (was, is)) in before.iter().zip(anchors(&after)).enumerate() {
            let a = origin(i);
            assert_eq!(was.len(), is.len());
            for (p, q) in was.iter().zip(is) {
                let want = [a[0] - (p[1] - a[1]) + 5.0, a[1] + 2.0 * (p[0] - a[0]) - 5.0];
                assert!(
                    (q[0] - want[0]).abs() < 1e-3 && (q[1] - want[1]).abs() < 1e-3,
                    "{text} glyph {i}: {q:?}, want {want:?}"
                );
            }
        }
    }
}

/// The selector's weights, read as the coverage an opacity of 0 takes away:
/// centres at 0.1 to 0.9, a two-character feather centred on each edge, or a
/// hard band. A full weight at opacity 0.5 halves the glyph.
#[test]
fn a_text_animators_opacity_follows_the_selector_weights() {
    let (_, boxes) = outlines("AAAAA");
    let kind = |range_start, range_end, feather, opacity| TextAnimatorOpacity {
        canvas: [600, 200],
        range_start,
        range_end,
        feather,
        opacity,
    };
    for (selector, weights) in [
        (kind(0.3, 0.7, 2.0, 0.0), [0.0, 0.5, 1.0, 0.5, 0.0]),
        (kind(0.0, 0.6, 0.0, 0.0), [1.0, 1.0, 1.0, 0.0, 0.0]),
        (kind(0.0, 1.0, 0.0, 0.5), [1.0; 5]),
    ] {
        let opacity = selector.opacity;
        let plane = node(
            4,
            NodeKind::TextAnimatorOpacity(selector),
            &[("path", 3), ("glyphs", 2)],
        );
        let Value::Plane(plane) = lettered("AAAAA", plane) else {
            panic!("no plane");
        };
        assert_eq!(plane.data[0], 1.0, "outside every glyph");
        for (b, w) in boxes.iter().zip(weights) {
            let (x, y) = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0);
            let got = plane.data[y as usize * 600 + x as usize];
            let want: f32 = 1.0 + (opacity - 1.0) * w;
            assert!((got - want).abs() < 1e-6, "{got}, want {want}");
        }
    }
    for (refused, want) in [
        (kind(0.7, 0.3, 0.0, 0.5), "range_end"),
        (kind(0.0, 1.0, -1.0, 0.5), "feather"),
        (kind(0.0, 1.0, 0.0, 1.5), "opacity"),
    ] {
        match refused.validate() {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
            other => panic!("{want}: {other:?}"),
        }
    }
}

// ── Text metrics ───────────────────────────────────────────────────────────

/// The made font's ascender is 900 and its descender −200 of 1000 units to
/// the em, with no line gap, and every glyph advances an em: at 100 px a line
/// is 90 above its baseline and 20 below, 110 tall, and 100 wide a glyph.
#[test]
fn text_metrics_are_the_fonts_own_numbers() {
    let measure = |glyphs| {
        node(
            4,
            NodeKind::TextMetrics(TextMetrics {}),
            &[("glyphs", glyphs)],
        )
    };
    let point = || Frame::Point {
        origin: [10.0, 20.0],
    };
    let one_line_box = Frame::Box {
        origin: [10.0, 20.0],
        width: 400.0,
        height: BoxHeight::Fixed(110.0),
    };
    // Each line: its bytes (an empty line's are at its break), its glyphs and
    // its width. Lines stack 110 apart from y 20.
    type Line = ((usize, usize), (usize, usize), f32);
    let cases: [(&str, Frame, &[Line], Option<(usize, usize)>); 7] = [
        ("AA", point(), &[((0, 2), (0, 2), 200.0)], None),
        // A trailing space is hung: not placed, not measured.
        ("A ", point(), &[((0, 1), (0, 1), 100.0)], None),
        (
            "AA\nB",
            point(),
            &[((0, 2), (0, 2), 200.0), ((3, 4), (2, 3), 100.0)],
            None,
        ),
        (
            "A\n\nB",
            point(),
            &[
                ((0, 1), (0, 1), 100.0),
                ((2, 2), (1, 1), 0.0),
                ((3, 4), (1, 2), 100.0),
            ],
            None,
        ),
        // Two empty lines, one after the other, and two before any text; a
        // return and line feed is one break.
        (
            "A\r\n\r\n\nB",
            point(),
            &[
                ((0, 1), (0, 1), 100.0),
                ((3, 3), (1, 1), 0.0),
                ((5, 5), (1, 1), 0.0),
                ((6, 7), (1, 2), 100.0),
            ],
            None,
        ),
        (
            "\n\nB",
            point(),
            &[
                ((0, 0), (0, 0), 0.0),
                ((1, 1), (0, 0), 0.0),
                ((2, 3), (0, 1), 100.0),
            ],
            None,
        ),
        // The second line is past the box: reported and laid all the same.
        (
            "A\nB",
            one_line_box,
            &[((0, 1), (0, 1), 100.0), ((2, 3), (1, 2), 100.0)],
            Some((2, 3)),
        ),
    ];
    let near = |a: f32, b: f32| (a - b).abs() < 1e-3;
    for (text, frame, lines, overflow) in cases {
        let Ok(Value::Measurement(m)) = set(text, frame, Overflow::Report, measure(2)) else {
            panic!("{text:?}: no measurement");
        };
        let got = m.downcast_ref::<TextMetricsReport>().expect("metrics");
        assert_eq!(got.lines.len(), lines.len(), "{text:?}");
        let mut widest = 0.0f32;
        for (i, (line, (bytes, placed, width))) in got.lines.iter().zip(lines).enumerate() {
            let top = 20.0 + 110.0 * i as f32;
            widest = widest.max(*width);
            assert_eq!(line.text, bytes.0..bytes.1, "{text:?} {i}");
            assert_eq!(line.placed, placed.0..placed.1, "{text:?} {i}");
            assert_eq!((line.frame, line.rtl), (0, false), "{text:?} {i}");
            let want = [10.0, top, 10.0 + width, top + 110.0];
            assert!(
                line.bounds.iter().zip(want).all(|(&a, b)| near(a, b)),
                "{text:?} {i}: {:?}",
                line.bounds
            );
            assert!(
                matches!(line.baseline, Baseline::Horizontal(y) if near(y, top + 90.0)),
                "{text:?} {i}: {:?}",
                line.baseline
            );
            assert!(near(line.ascent, 90.0) && near(line.descent, 20.0));
            assert!(near(line.width, *width), "{text:?} {i}: {}", line.width);
        }
        let union = [10.0, 20.0, 10.0 + widest, 20.0 + 110.0 * lines.len() as f32];
        let bounds = got.bounds.expect("lines were laid");
        assert!(
            bounds.iter().zip(union).all(|(&a, b)| near(a, b)),
            "{text:?}: {bounds:?}"
        );
        let want: Vec<_> = overflow.iter().map(|&(from, to)| from..to).collect();
        assert_eq!(got.overflow, want, "{text:?}");
    }
    // Glyphs that are only shaped, and a text with no glyph to lay.
    for (text, glyphs) in [("AA", 1), ("\n", 2)] {
        match set(text, point(), Overflow::Report, measure(glyphs)) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert!(field.ends_with("glyphs"), "{text:?}: {field}");
            }
            other => panic!("{text:?}: {other:?}"),
        }
    }
}

/// A distance along a 30, 40, 50 line and round a square: the place and its
/// heading, and a parameter driven by it.
#[test]
fn path_along_reads_the_place_a_distance_along() {
    let line = || path(vec![sub(&[[0., 0.], [30., 40.]], false, PathOp::Combine)]);
    let read = |p: VectorPath, distance: f64, read: PathRead| {
        let kind = NodeKind::PathAlong(PathAlong { distance, read });
        let nodes = vec![literal(1, p), node(2, kind, &[("path", 1)])];
        match value(nodes, 2).unwrap() {
            Value::Scalar(v) => v,
            other => panic!("no scalar: {other:?}"),
        }
    };
    let heading = (4.0f64 / 3.0).atan().to_degrees();
    for (distance, x, y) in [
        (25.0, 15.0, 20.0),
        (-5.0, 0.0, 0.0),
        (80.0, 30.0, 40.0),
    ] {
        near(read(line(), distance, PathRead::X), x, 1e-9);
        near(read(line(), distance, PathRead::Y), y, 1e-9);
        near(read(line(), distance, PathRead::Angle), heading, 1e-6);
    }
    // Half way down the square's right side, heading down.
    near(read(square(10.), 15.0, PathRead::X), 10.0, 1e-9);
    near(read(square(10.), 15.0, PathRead::Y), 5.0, 1e-9);
    near(read(square(10.), 15.0, PathRead::Angle), 90.0, 1e-6);

    let along = NodeKind::PathAlong(PathAlong {
        distance: 25.0,
        read: PathRead::Y,
    });
    let mut driven = node(3, NodeKind::Constant(Constant { value: 0.0 }), &[]);
    driven.curves.push(ParamCurve {
        path: "/value".into(),
        curve: Curve::Driven(Uid(2)),
    });
    let nodes = vec![literal(1, line()), node(2, along, &[("path", 1)]), driven];
    match value(nodes, 3).unwrap() {
        Value::Scalar(v) => near(v, 20.0, 1e-9),
        other => panic!("no scalar: {other:?}"),
    }
}
