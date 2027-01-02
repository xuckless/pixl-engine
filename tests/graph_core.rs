//! The graph's core: subgraphs against the same nodes flat, the cache's keys,
//! edit inverses, long chains and the query layer.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pixl_engine::graph::nodes::anim::path_point::PathPoint;
use pixl_engine::graph::nodes::comp::alpha_to_plane::AlphaToPlane;
use pixl_engine::graph::nodes::comp::encoded_luma_to_plane::EncodedLumaToPlane;
use pixl_engine::graph::nodes::comp::luma_to_plane::LumaToPlane;
use pixl_engine::graph::nodes::comp::set_alpha::SetAlpha;
use pixl_engine::graph::nodes::constant::Constant;
use pixl_engine::graph::nodes::crop::Crop;
use pixl_engine::graph::nodes::document::path_group::{PathGroup, PathMeeting};
use pixl_engine::graph::nodes::document::path_literal::PathLiteral;
use pixl_engine::graph::nodes::document::plane_bevel::{BevelSide, PlaneBevel};
use pixl_engine::graph::nodes::document::plane_blur::PlaneBlur;
use pixl_engine::graph::nodes::document::plane_offset::PlaneOffset;
use pixl_engine::graph::nodes::document::plane_stroke_band::PlaneStrokeBand;
use pixl_engine::graph::nodes::document::vector_fill::VectorFill;
use pixl_engine::graph::nodes::math::Math;
use pixl_engine::graph::nodes::pipeline::channels::Channels;
use pixl_engine::graph::nodes::pipeline::display_tone_map::DisplayToneMap;
use pixl_engine::graph::nodes::pipeline::expand::Expand;
use pixl_engine::graph::nodes::pipeline::gamut_compression::{
    GamutCompression, GamutCompressionTarget,
};
use pixl_engine::graph::nodes::pipeline::headroom_ceiling::HeadroomCeiling;
use pixl_engine::graph::nodes::pipeline::peak_limit::PeakLimit;
use pixl_engine::graph::nodes::pipeline::tone_map::ToneMap;
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::nodes::planes::mask_from_plane::MaskFromPlane;
use pixl_engine::graph::nodes::planes::plane_combine::PlaneCombine;
use pixl_engine::graph::nodes::planes::plane_contrast::PlaneContrast;
use pixl_engine::graph::nodes::planes::plane_curve::PlaneCurve;
use pixl_engine::graph::nodes::planes::plane_invert::PlaneInvert;
use pixl_engine::graph::nodes::planes::plane_opacity::PlaneOpacity;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::nodes::still::Still;
use pixl_engine::graph::nodes::subgraph::{MAX_SUBGRAPH_DEPTH, Subgraph};
use pixl_engine::graph::nodes::subgraph_input::SubgraphInput;
use pixl_engine::graph::nodes::time::sequence::{EdgeTransition, Sequence, SequenceClip};
use pixl_engine::graph::query::{
    GraphView, HitRender, RectF, SnapLine, artboard_roi, hit_test_bounds, hit_test_exact,
    snap_candidates, snap_point,
};
use pixl_engine::graph::value::{ImagePlane, SceneContent, SceneNode, SceneValue, Shading};
use pixl_engine::graph::{
    Brings, ColourState, Curve, Edit, EvalCx, Graph, ImageValue, Input, Inputs, Node, NodeKind, Op,
    Output, ParamCurve, Pixels, Placement, PlanCx, PlaneRole, PlaneValue, PluginNode, PluginOp,
    PortSpec, Reach, Rect, Referred, RenderCache, RenderRequest, RenderSpan, Resources, Uid, Value,
    ValueType, apply_edits, render,
};
use pixl_engine::{
    BlendMode, Ceiling, Cicp, Depth, ExpandOperator, FillRule, HdrLimit, Image, Knot, MaskMode,
    MasterPeak, MasterReach, Meta, PathOp, PixlError, Rational, Resampler, StrokeAlign, Subpath,
    Threads, Time, ToneMapMode, ToneMapOperator, VectorPaint, VectorPath,
};

#[path = "common/covered.rs"]
mod covered;
#[path = "common/under.rs"]
mod under;
#[path = "common/zoomed.rs"]
mod zoomed;

const DISPLAY: ColourState = ColourState {
    headroom_nits: None,
    referred: Referred::Display,
    unbounded: false,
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

fn driven(mut n: Node, path: &str, by: u128) -> Node {
    n.curves.push(ParamCurve {
        path: path.into(),
        curve: Curve::Driven(Uid(by)),
    });
    n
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

fn request(graph: Graph, resources: Resources) -> RenderRequest {
    RenderRequest {
        graph: graph.into(),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    }
}

fn only(req: RenderRequest) -> Result<Value, PixlError> {
    Ok(render(req)?.outputs.remove(0).1)
}

fn samples(v: &Value) -> Vec<f32> {
    match v {
        Value::Image(i) => i.rgb.cpu().unwrap().to_vec(),
        Value::Plane(p) => p.data.to_vec(),
        other => panic!("{other:?}"),
    }
}

/// A `w × h` RGB ramp, linear PixlRGB as it stands.
fn pixels(w: u32, h: u32, scale: f32) -> Arc<CallerPixels> {
    let n = (w * h * 3) as usize;
    Arc::new(CallerPixels {
        width: w,
        height: h,
        channels: 3,
        samples: PixelSamples::F32((0..n).map(|i| scale * i as f32 / n as f32).collect()),
    })
}

fn with_pixels(p: Arc<CallerPixels>) -> Resources {
    Resources {
        pixels: HashMap::from([("frame".to_string(), p)]),
        ..Resources::empty()
    }
}

fn source() -> NodeKind {
    NodeKind::PixelSource(PixelSource {
        key: "frame".into(),
        colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
        range: SignalRange::Full,
        alpha: PixelAlpha::None,
    })
}

#[test]
fn a_new_resource_under_a_key_is_not_served_from_the_cache() {
    let cache = RenderCache::new(1 << 20);
    let run = |p: &Arc<CallerPixels>| {
        let mut req = request(
            graph(vec![node(1, source(), &[])], 1),
            with_pixels(p.clone()),
        );
        req.cache = Some(cache.clone());
        let report = render(req).unwrap();
        (samples(&report.outputs[0].1), report.nodes[0].cache_hit)
    };
    let (a, b) = (pixels(4, 4, 0.25), pixels(4, 4, 0.5));
    let first = run(&a);
    assert!(!first.1);
    assert_eq!(run(&a), (first.0.clone(), true), "the same resource");
    let second = run(&b);
    assert!(!second.1, "another resource under the key");
    let doubled: Vec<f32> = first.0.iter().map(|v| v * 2.0).collect();
    assert_eq!(second.0, doubled);
}

#[test]
fn a_caller_buffer_that_disagrees_with_itself_is_named() {
    let of = |channels, count| {
        with_pixels(Arc::new(CallerPixels {
            width: 2,
            height: 2,
            channels,
            samples: PixelSamples::F32(vec![0.0; count]),
        }))
    };
    for (res, field) in [
        (of(5, 20), "pixels/frame.channels"),
        (of(3, 11), "pixels/frame.samples"),
    ] {
        let got = refused_by(graph(vec![node(1, source(), &[])], 1), res);
        assert!(got.0.ends_with(field), "{field}: {got:?}");
    }
}

// ── Subgraphs ───────────────────────────────────────────────────────────────

fn input(uid: u128, name: &str, value_type: ValueType) -> Node {
    let kind = NodeKind::SubgraphInput(SubgraphInput {
        name: name.into(),
        value_type,
    });
    node(uid, kind, &[])
}

fn sub(inner: Graph) -> NodeKind {
    NodeKind::Subgraph(Subgraph {
        graph: Box::new(inner),
        output: "out".into(),
    })
}

fn blur() -> NodeKind {
    NodeKind::PlaneBlur(PlaneBlur { sigma: 0.0 })
}

fn sigma() -> NodeKind {
    NodeKind::Constant(Constant { value: 1.5 })
}

/// source → luma → blur (σ driven) flat, and the same wrapped with an Image,
/// a Plane and a Scalar input, one and two levels deep.
fn flat_and_wrapped() -> [(&'static str, Graph); 4] {
    let luma = || NodeKind::LumaToPlane(LumaToPlane {});
    let flat = graph(
        vec![
            node(1, source(), &[]),
            node(2, luma(), &[("image", 1)]),
            node(3, sigma(), &[]),
            driven(node(4, blur(), &[("plane", 2)]), "/sigma", 3),
        ],
        4,
    );
    let image_in = graph(
        vec![
            input(10, "image", ValueType::Image),
            input(11, "sigma", ValueType::Scalar),
            node(12, luma(), &[("image", 10)]),
            driven(node(13, blur(), &[("plane", 12)]), "/sigma", 11),
        ],
        13,
    );
    let plane_in = graph(
        vec![
            input(20, "plane", ValueType::Plane),
            input(21, "sigma", ValueType::Scalar),
            driven(node(22, blur(), &[("plane", 20)]), "/sigma", 21),
        ],
        22,
    );
    let deep = graph(
        vec![
            input(30, "image", ValueType::Image),
            input(31, "sigma", ValueType::Scalar),
            node(32, sub(image_in.clone()), &[("image", 30), ("sigma", 31)]),
        ],
        32,
    );
    let outer = |inner: Graph| {
        graph(
            vec![
                node(1, source(), &[]),
                node(3, sigma(), &[]),
                node(5, sub(inner), &[("image", 1), ("sigma", 3)]),
            ],
            5,
        )
    };
    let planes = graph(
        vec![
            node(1, source(), &[]),
            node(2, luma(), &[("image", 1)]),
            node(3, sigma(), &[]),
            node(5, sub(plane_in), &[("plane", 2), ("sigma", 3)]),
        ],
        5,
    );
    [
        ("flat", flat),
        ("image and scalar inputs", outer(image_in)),
        ("plane input", planes),
        ("two levels", outer(deep)),
    ]
}

#[test]
fn a_subgraph_makes_what_its_nodes_make_flat() {
    let res = with_pixels(pixels(16, 12, 1.0));
    let roi = Rect::new(3, 2, 7, 5);
    let [(_, flat), wrapped @ ..] = flat_and_wrapped();
    let full = only(request(flat, res.clone())).unwrap();
    let cut = match &full {
        Value::Plane(p) => PlaneValue::cut(p, roi).data.to_vec(),
        other => panic!("{other:?}"),
    };
    for (name, g) in wrapped {
        assert_eq!(
            samples(&only(request(g.clone(), res.clone())).unwrap()),
            samples(&full),
            "{name}"
        );
        let mut req = request(g, res.clone());
        req.roi = Some(roi);
        req.threads = Threads::Scoped(7);
        assert_eq!(samples(&only(req).unwrap()), cut, "{name}, a region");
    }
}

fn refused_by(g: Graph, res: Resources) -> (String, String) {
    match only(request(g, res)) {
        Err(PixlError::InvalidRequest { field, detail }) => (field, detail),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn subgraph_refusals_name_the_field() {
    let res = with_pixels(pixels(4, 4, 1.0));
    let with_inner = |inner: Graph, ports: &[(&str, u128)]| {
        graph(vec![node(1, source(), &[]), node(5, sub(inner), ports)], 5)
    };
    let plain = || graph(vec![input(10, "image", ValueType::Image)], 10);
    let mut twice = plain();
    twice.nodes.push(input(11, "image", ValueType::Image));
    let mut missing = plain();
    missing.outputs.clear();
    let mut nested = plain();
    for _ in 0..MAX_SUBGRAPH_DEPTH {
        nested = graph(
            vec![
                input(10, "image", ValueType::Image),
                node(12, sub(nested), &[("image", 10)]),
            ],
            12,
        );
    }
    for (name, inner, field) in [
        ("duplicate input name", twice, "nodes[5].graph"),
        ("missing output", missing, "nodes[5].output"),
        ("too deep", nested, "nodes[5].graph"),
    ] {
        let got = refused_by(with_inner(inner, &[("image", 1)]), res.clone());
        assert!(got.0.ends_with(&field[6..]), "{name}: {got:?}");
    }

    // A parameter computed from a geometry input, and read while planning:
    // the first point is the second's parent.
    let point = || {
        NodeKind::PathPoint(PathPoint {
            progress: 0.5,
            orient: false,
        })
    };
    let param = graph(
        vec![
            input(10, "path", ValueType::Geometry),
            node(11, point(), &[("path", 10)]),
            node(12, point(), &[("path", 10), ("parent", 11)]),
        ],
        12,
    );
    let knot = |x: f32| Knot {
        anchor: [x, 0.0],
        in_ctrl: [x, 0.0],
        out_ctrl: [x, 0.0],
    };
    let line = VectorPath {
        subpaths: vec![Subpath {
            closed: false,
            knots: vec![knot(0.0), knot(8.0)],
            op: PathOp::Combine,
        }],
        fill_rule: FillRule::NonZero,
        inverted: false,
    };
    let outer = graph(
        vec![
            node(1, NodeKind::PathLiteral(PathLiteral { path: line }), &[]),
            node(5, sub(param), &[("path", 1)]),
        ],
        5,
    );
    let (field, detail) = refused_by(outer, Resources::empty());
    assert!(field.ends_with("graph"), "{field}");
    assert!(detail.contains("feeds a parameter"), "{detail}");
}

/// Planning used to ask each level `1 + inputs` times: 3²⁰ plans here.
#[test]
fn nested_subgraphs_plan_once_a_level() {
    let mut inner = graph(
        vec![
            input(10, "plane", ValueType::Plane),
            input(11, "sigma", ValueType::Scalar),
            driven(node(12, blur(), &[("plane", 10)]), "/sigma", 11),
        ],
        12,
    );
    for _ in 0..20 {
        inner = graph(
            vec![
                input(10, "plane", ValueType::Plane),
                input(11, "sigma", ValueType::Scalar),
                node(12, sub(inner), &[("plane", 10), ("sigma", 11)]),
            ],
            12,
        );
    }
    let g = graph(
        vec![
            node(1, source(), &[]),
            node(2, NodeKind::LumaToPlane(LumaToPlane {}), &[("image", 1)]),
            node(3, sigma(), &[]),
            node(5, sub(inner), &[("plane", 2), ("sigma", 3)]),
        ],
        5,
    );
    only(request(g, with_pixels(pixels(8, 8, 1.0)))).unwrap();
}

/// A plug-in that makes a plane of ones.
struct Ones;

impl PluginOp for Ones {
    fn build(&self, _: &serde_json::Value) -> Result<Arc<dyn Op>, PixlError> {
        Ok(Arc::new(Ones))
    }
}

impl Op for Ones {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
    }
    fn extent(&self, _: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Rect::new(0, 0, 2, 2)))
    }
    fn reach(&self, _: Rect, _: usize, _: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, _: &Inputs) -> Result<Value, PixlError> {
        let rect = cx.rect.unwrap();
        Ok(Value::Plane(Arc::new(PlaneValue {
            rect,
            data: vec![1.0; 4],
            role: PlaneRole::Coverage,
        })))
    }
}

#[test]
fn a_subgraph_of_a_plugin_has_the_plugins_output_type() {
    let ones = NodeKind::Plugin(PluginNode {
        id: "ones".into(),
        params: serde_json::Value::Null,
    });
    let inner = graph(vec![node(10, ones, &[])], 10);
    let nested = graph(vec![node(20, sub(inner), &[])], 20);
    let g = graph(
        vec![
            node(1, sub(nested), &[]),
            node(2, NodeKind::PlaneInvert(PlaneInvert {}), &[("plane", 1)]),
        ],
        2,
    );
    let res = Resources {
        plugins: HashMap::from([("ones".to_string(), Arc::new(Ones) as Arc<dyn PluginOp>)]),
        ..Resources::empty()
    };
    assert_eq!(samples(&only(request(g, res)).unwrap()), vec![0.0; 4]);
}

// ── Cache budget ────────────────────────────────────────────────────────────

/// A scene holds its pictures: the budget must count them.
#[test]
fn a_scene_counts_the_pictures_it_holds() {
    let res = with_pixels(pixels(16, 12, 1.0));
    let Value::Image(image) = only(request(graph(vec![node(1, source(), &[])], 1), res)).unwrap()
    else {
        panic!("a picture");
    };
    let plane = SceneNode {
        world: [0.0; 16],
        shadow: pixl_engine::graph::nodes::scene::scene_shadow::ShadowRole {
            casts: pixl_engine::graph::nodes::scene::scene_shadow::ShadowCast::AsMaterial,
            receives: true,
        },
        content: SceneContent::ImagePlane(ImagePlane {
            image,
            resampler: Resampler::Bilinear,
            opacity: 1.0,
            shading: Shading::Unlit,
        }),
    };
    let scene = SceneValue {
        materials: Vec::new(),
        nodes: vec![plane],
    };
    assert_eq!(Value::Scene(Arc::new(scene)).bytes(), 16 * 12 * 3 * 4);
}

// ── Long chains ─────────────────────────────────────────────────────────────

/// On a small stack: planning must not recurse once a node.
#[test]
fn a_long_chain_does_not_grow_the_stack() {
    const LEN: u128 = 20_000;
    let mut curves = vec![node(1, sigma(), &[])];
    curves.extend((2..=LEN).map(|i| driven(node(i, sigma(), &[]), "/value", i - 1)));
    let black = NodeKind::Solid(Solid {
        rect: Rect::new(0, 0, 1, 1),
        rgb: [0.0; 3],
        alpha: 1.0,
        colour: DISPLAY,
    });
    let mut edges = vec![
        node(1, black, &[]),
        node(2, NodeKind::LumaToPlane(LumaToPlane {}), &[("image", 1)]),
    ];
    edges.extend((3..=LEN).map(|i| {
        node(
            i,
            NodeKind::PlaneInvert(PlaneInvert {}),
            &[("plane", i - 1)],
        )
    }));
    std::thread::Builder::new()
        .stack_size(1 << 20)
        .spawn(move || {
            let v = only(request(graph(curves, LEN), Resources::empty())).unwrap();
            assert!(matches!(v, Value::Scalar(x) if x == 1.5), "{v:?}");
            // An even number of inversions of black.
            let v = only(request(graph(edges, LEN), Resources::empty())).unwrap();
            assert_eq!(samples(&v), [0.0]);
        })
        .unwrap()
        .join()
        .unwrap();
}

// ── Edits ───────────────────────────────────────────────────────────────────

#[test]
fn every_edits_inverse_restores_the_graph() {
    let c = |uid| node(uid, sigma(), &[]);
    let luma = NodeKind::LumaToPlane(LumaToPlane {});
    let base = graph(
        vec![
            c(1),
            driven(c(2), "/value", 1),
            node(3, luma, &[("image", 9)]),
        ],
        2,
    );
    let uid = Uid(1);
    let add = |n: Node, index| Edit::AddNode { node: n, index };
    let curve = |uid: u128, curve| Edit::SetCurve {
        uid: Uid(uid),
        path: "/value".into(),
        curve,
    };
    let output = |name: &str, from: Option<u128>| Edit::SetOutput {
        name: name.into(),
        from: from.map(Uid),
    };
    let param = |path: &str, value| Edit::SetParam {
        uid,
        path: path.into(),
        value,
    };
    let connect = |from: Option<u128>| Edit::Connect {
        uid: Uid(3),
        port: "image".into(),
        from: from.map(Uid),
    };
    let rows: Vec<(&str, Vec<Edit>)> = vec![
        ("param", vec![param("/value", 4.0.into())]),
        (
            "whole payload",
            vec![param("", serde_json::json!({ "value": 4.0 }))],
        ),
        ("curve added", vec![curve(1, Some(Curve::Constant(2.0)))]),
        ("curve replaced", vec![curve(2, Some(Curve::Constant(2.0)))]),
        ("curve removed", vec![curve(2, None)]),
        ("no curve removed", vec![curve(1, None)]),
        ("add", vec![add(c(4), 1)]),
        // `3` already names 9: undoing the add must leave that edge.
        ("add a node an edge already names", vec![add(c(9), 0)]),
        (
            "add the driven before its driver",
            vec![add(driven(c(4), "/value", 5), 0), add(c(5), 0)],
        ),
        (
            "curve before its driver",
            vec![curve(1, Some(Curve::Driven(Uid(5)))), add(c(5), 0)],
        ),
        (
            "remove with edges and outputs",
            vec![connect(Some(2)), Edit::RemoveNode { uid: Uid(2) }],
        ),
        ("take", vec![Edit::TakeNode { uid }]),
        ("connect", vec![connect(Some(1))]),
        ("disconnect", vec![connect(None)]),
        (
            "rename",
            vec![Edit::Rename {
                uid,
                name: "a".into(),
            }],
        ),
        ("move down", vec![Edit::MoveNode { uid, index: 2 }]),
        (
            "move up",
            vec![Edit::MoveNode {
                uid: Uid(3),
                index: 0,
            }],
        ),
        ("output added", vec![output("b", Some(1))]),
        ("output moved", vec![output("out", Some(1))]),
        ("output removed", vec![output("out", None)]),
        (
            "replace",
            vec![Edit::ReplaceNode {
                uid,
                node: node(1, sigma(), &[("x", 2)]),
            }],
        ),
        (
            "outputs",
            vec![Edit::SetOutputs {
                outputs: Vec::new(),
            }],
        ),
    ];
    for (name, edits) in rows {
        let (made, undo) = apply_edits(&base, &edits).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (back, redo) = apply_edits(&made, &undo).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(back, base, "{name}");
        assert_eq!(apply_edits(&back, &redo).unwrap().0, made, "{name}, redone");
    }
    for (name, edit, field) in [
        ("remove a driver", Edit::RemoveNode { uid }, "edits[0].uid"),
        ("add twice", add(c(1), 0), "edits[0].node.uid"),
        ("add past the end", add(c(4), 9), "edits[0].index"),
    ] {
        match apply_edits(&base, &[edit]) {
            Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field, "{name}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn an_edit_with_a_misspelled_or_missing_field_is_not_read() {
    let uid = serde_json::to_value(Uid(1)).unwrap();
    let rows = [
        serde_json::json!({ "SetCurve": { "uid": uid, "path": "/value", "curv": null } }),
        serde_json::json!({ "SetCurve": { "uid": uid, "path": "/value" } }),
        serde_json::json!({ "Connect": { "uid": uid, "port": "image", "form": uid } }),
        serde_json::json!({ "SetOutput": { "name": "out" } }),
    ];
    for row in rows {
        assert!(
            serde_json::from_value::<Edit>(row.clone()).is_err(),
            "{row}"
        );
    }
    let stated = serde_json::json!({ "SetOutput": { "name": "out", "from": null } });
    assert!(serde_json::from_value::<Edit>(stated).is_ok());
}

// ── Queries ─────────────────────────────────────────────────────────────────

#[test]
fn bounds_hits_and_snapping() {
    let solid = |x, alpha| {
        NodeKind::Solid(Solid {
            rect: Rect::new(x, 0, 10, 10),
            rgb: [0.5; 3],
            alpha,
            colour: DISPLAY,
        })
    };
    let g = graph(
        vec![node(1, solid(0, 1.0), &[]), node(2, solid(5, 0.0), &[])],
        1,
    );
    let view = GraphView::new(&g, &Resources::empty());
    let layers = [Uid(1), Uid(2)];
    let at = Time::ZERO;
    assert_eq!(view.bounds(Uid(2), at).unwrap(), Rect::new(5, 0, 10, 10));
    let with = HitRender {
        threads: 1,
        limits: None,
        cancel: None,
    };
    // (point, hit by bounds, hit by alpha): bounds are half open.
    for (p, bounds, exact) in [
        ([7.0, 5.0], Some(2), Some(1)),
        ([10.0, 5.0], Some(2), None),
        ([15.0, 5.0], None, None),
        ([0.0, 0.0], Some(1), Some(1)),
    ] {
        let got = hit_test_bounds(&view, &layers, at, p[0], p[1]).unwrap();
        assert_eq!(got, bounds.map(Uid), "{p:?} bounds");
        let got = hit_test_exact(&view, &layers, at, p[0], p[1], &with).unwrap();
        assert_eq!(got, exact.map(Uid), "{p:?} exact");
    }
    let lines = snap_candidates(&view, &[Uid(2)], at, Rect::new(0, 0, 100, 50)).unwrap();
    for line in [
        SnapLine::Vertical(50.0),
        SnapLine::Horizontal(25.0),
        SnapLine::Vertical(5.0),
        SnapLine::Vertical(10.0),
        SnapLine::Vertical(15.0),
    ] {
        assert!(lines.contains(&line), "{line:?}");
    }
    // x is within 2 of the line at 15; y has none within 2.
    assert_eq!(snap_point(&lines, [16.0, 33.0], 2.0).unwrap(), [15.0, 33.0]);
    assert_eq!(snap_point(&lines, [18.0, 33.0], 2.0).unwrap(), [18.0, 33.0]);
    assert!(snap_point(&lines, [0.0, 0.0], -1.0).is_err());

    let canvas = Rect::new(0, 0, 100, 50);
    let rect = |x, y, width, height| RectF {
        x,
        y,
        width,
        height,
    };
    assert_eq!(
        artboard_roi(canvas, rect(-4.0, 10.4, 20.0, 10.0)).unwrap(),
        Rect::new(0, 10, 16, 10)
    );
    for bad in [
        rect(200.0, 0.0, 5.0, 5.0),
        rect(0.0, 0.0, 0.0, 5.0),
        rect(f32::NAN, 0.0, 5.0, 5.0),
    ] {
        assert!(artboard_roi(canvas, bad).is_err(), "{bad:?}");
    }
}

// ── A source kept whole ─────────────────────────────────────────────────────

/// With a cache that holds it, a source is read once whatever rectangles are
/// asked of it, and each of them is what a render with no cache makes, by
/// itself and through a reader; a cache too small for the whole keeps the
/// rectangle in the key.
#[test]
fn a_cached_source_is_read_once_and_cut_to_what_is_asked() {
    const W: u32 = 16;
    const H: u32 = 12;
    let frame = pixels(W, H, 0.75);
    let read = || graph(vec![node(1, source(), &[])], 1);
    let through = || {
        let luma = node(2, NodeKind::LumaToPlane(LumaToPlane {}), &[("image", 1)]);
        graph(vec![node(1, source(), &[]), luma], 2)
    };
    // The proxy's denominator and three rectangles of its canvas.
    let scales = [
        (
            1,
            [
                Rect::new(3, 2, 5, 4),
                Rect::new(0, 0, 2, 2),
                Rect::new(9, 7, 7, 5),
            ],
        ),
        (
            2,
            [
                Rect::new(1, 1, 3, 2),
                Rect::new(0, 0, 2, 2),
                Rect::new(4, 3, 4, 3),
            ],
        ),
    ];
    // The budget, and whether the whole picture (3072 bytes at 16 a pixel,
    // 768 at half scale) fits it.
    for (budget, fits) in [(1 << 20, true), (700, false)] {
        for (den, rois) in scales {
            for (name, graph_of) in [
                ("the source", &read as &dyn Fn() -> Graph),
                ("its reader", &through),
            ] {
                let cache = RenderCache::new(budget);
                for (k, roi) in rois.into_iter().enumerate() {
                    let run = |cache: Option<Arc<RenderCache>>| {
                        let mut req = request(graph_of(), with_pixels(frame.clone()));
                        req.roi = Some(roi);
                        req.scale = Rational { num: 1, den };
                        req.cache = cache;
                        let report = render(req).unwrap();
                        (samples(&report.outputs[0].1), report.nodes[0].cache_hit)
                    };
                    let (kept, hit) = run(Some(cache.clone()));
                    let what = format!("{name}, 1/{den}, budget {budget}, {roi:?}");
                    assert_eq!(kept, run(None).0, "{what}");
                    assert_eq!(hit, fits && k > 0, "{what}");
                    if name == "the source" && den == 1 {
                        // The ramp of `pixels`, cut.
                        let n = (W * H * 3) as usize;
                        let want: Vec<f32> = (roi.y..roi.y + i64::from(roi.height))
                            .flat_map(|y| {
                                let row = (y * i64::from(W) + roi.x) as usize * 3;
                                row..row + roi.width as usize * 3
                            })
                            .map(|i| 0.75 * i as f32 / n as f32)
                            .collect();
                        assert_eq!(kept, want, "{what}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_layers_under_a_change_are_drawn_once() {
    under::a_change_on_top_leaves_the_layers_under_it(&Placement::Cpu);
}

#[test]
fn a_stack_is_made_on_one_rectangle() {
    under::a_stack_is_made_on_one_rectangle(&Placement::Cpu);
}

#[test]
fn a_picture_under_an_opaque_one_is_not_made() {
    covered::a_covered_picture_is_not_made(&Placement::Cpu);
}

/// A timeline's shape, two tracks of one opaque clip each over a clear canvas:
/// the lower track is not made, and the picture is the one a cover that states
/// nothing (pinned) gives.
#[test]
fn a_track_under_an_opaque_one_is_not_made() {
    let canvas = Rect::new(0, 0, 8, 6);
    let track = |uid, clip| {
        node(
            uid,
            NodeKind::Sequence(Sequence {
                canvas: [8, 6],
                colour: DISPLAY,
                clips: vec![SequenceClip {
                    start: Time::ZERO,
                    duration: Time::new(1, 1).expect("a time"),
                    opacity: 1.0,
                    transition_in: EdgeTransition::Cut,
                    transition_out: EdgeTransition::Cut,
                }],
            }),
            &[("clip0", clip)],
        )
    };
    let still = |uid, key: &str| node(uid, NodeKind::Still(Still { key: key.into() }), &[]);
    let graph = || {
        let normal = BlendMode::Normal;
        vec![
            covered::solid(1, canvas, [0.0; 3], 0.0),
            still(2, "low"),
            track(3, 2),
            covered::over(4, normal, 1.0, &[("under", 1), ("over", 3)]),
            still(5, "high"),
            track(6, 5),
            covered::over(7, normal, 1.0, &[("under", 4), ("over", 6)]),
        ]
    };
    let resources = || {
        let mut res = Resources::empty();
        for (key, code) in [("low", 40), ("high", 200)] {
            let picture = Image {
                width: 8,
                height: 6,
                channels: 3,
                depth: Depth::Eight,
                data: vec![code; 8 * 6 * 3],
                meta: Meta {
                    cicp: Some(Cicp::SRGB),
                    ..Meta::default()
                },
            };
            res.stills.insert(key.into(), Arc::new(picture));
        }
        res
    };
    let run =
        |out, cache| covered::drawn(graph(), out, canvas, resources(), &Placement::Cpu, cache);
    let (_, bits, nodes) = run(7, None);
    let mut made: Vec<u128> = nodes.iter().map(|n| n.uid.0).collect();
    made.sort_unstable();
    assert_eq!(made, [5, 6, 7]);
    let cache = RenderCache::new(1 << 20);
    cache.pin(Uid(6), run(6, None).0);
    let (_, pinned, nodes) = run(7, Some(cache));
    assert!(nodes.iter().any(|n| n.uid == Uid(2)));
    assert_eq!(bits, pinned);
}

// ── A source over zooms ─────────────────────────────────────────────────────

/// A 16 × 12 source that counts its reads and says it was counted.
struct Counted(Arc<AtomicUsize>);

impl PluginOp for Counted {
    fn build(&self, _: &serde_json::Value) -> Result<Arc<dyn Op>, PixlError> {
        Ok(Arc::new(Counted(self.0.clone())))
    }
}

impl Op for Counted {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn extent(&self, _: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Rect::new(0, 0, 16, 12)))
    }
    fn reach(&self, _: Rect, _: usize, _: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn brings(&self) -> Brings {
        Brings::Whole
    }
    fn eval(&self, cx: &mut EvalCx, _: &Inputs) -> Result<Value, PixlError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        cx.detail = Some("counted".into());
        let rect = cx.rect.unwrap();
        let rgb = (0..rect.pixels() * 3).map(|i| (i % 7) as f32 / 7.0);
        Ok(Value::Image(Arc::new(ImageValue::new(
            rect,
            3,
            Pixels::Cpu(rgb.collect()),
            None,
            DISPLAY,
        ))))
    }
}

/// With room for its own size, a source is read once whatever proxy scales and
/// full sizes are rendered, in either order, to the bits a render without a
/// cache makes; without that room each new scale reads it.
#[test]
fn a_source_is_read_once_over_zooms() {
    let zoomed = [(1, 2), (1, 4), (3, 4), (1, 1)];
    let full_first = [(1, 1), (1, 2), (1, 4), (3, 4)];
    // The budget, and whether the whole (16 × 12 × 16 = 3072 bytes) fits it.
    for (budget, fits) in [(1 << 20, true), (3000, false)] {
        for scales in [zoomed, full_first] {
            let reads = Arc::new(AtomicUsize::new(0));
            let counted = Arc::new(Counted(reads.clone())) as Arc<dyn PluginOp>;
            let cache = RenderCache::new(budget);
            let run = |(num, den): (i64, i64), op: &Arc<dyn PluginOp>, cache| {
                let source = NodeKind::Plugin(PluginNode {
                    id: "counted".into(),
                    params: serde_json::Value::Null,
                });
                let res = Resources {
                    plugins: HashMap::from([("counted".to_string(), op.clone())]),
                    ..Resources::empty()
                };
                let mut req = request(graph(vec![node(1, source, &[])], 1), res);
                req.scale = Rational { num, den };
                req.cache = cache;
                let mut report = render(req).unwrap();
                let made = samples(&report.outputs.remove(0).1);
                (made, report.nodes.remove(0))
            };
            for (k, scale) in scales.into_iter().enumerate() {
                let what = format!("budget {budget}, {scales:?}, {scale:?}");
                let (kept, said) = run(scale, &counted, Some(cache.clone()));
                let fresh = Arc::new(Counted(Arc::new(AtomicUsize::new(0)))) as Arc<dyn PluginOp>;
                assert_eq!(kept, run(scale, &fresh, None).0, "{what}");
                let want = if fits { 1 } else { k + 1 };
                assert_eq!(reads.load(Ordering::SeqCst), want, "{what}");
                // Only the full size after a zoom is the node's own kept output.
                let hit = fits && scale == (1, 1) && k > 0;
                assert_eq!(said.cache_hit, hit, "{what}");
                let detail = (!hit).then_some("counted");
                assert_eq!(said.detail.as_deref(), detail, "{what}");
            }
        }
    }
}

/// A scale that makes a source larger than it is keeps no picture but the one
/// at its own size: one read serves every such scale and region, each to the
/// bits of a render without a cache, and a region's are the whole's, cut.
#[test]
fn a_source_grown_is_read_once_and_made_where_asked() {
    let reads = Arc::new(AtomicUsize::new(0));
    // The one source throughout: another would be another key.
    let counted = Arc::new(Counted(reads.clone())) as Arc<dyn PluginOp>;
    let cache = RenderCache::new(1 << 20);
    let run = |(num, den): (i64, i64), roi: Option<Rect>, cache: Option<Arc<RenderCache>>| {
        let plugin = match &cache {
            Some(_) => counted.clone(),
            None => Arc::new(Counted(Arc::new(AtomicUsize::new(0)))) as Arc<dyn PluginOp>,
        };
        let source = NodeKind::Plugin(PluginNode {
            id: "counted".into(),
            params: serde_json::Value::Null,
        });
        let res = Resources {
            plugins: HashMap::from([("counted".to_string(), plugin)]),
            ..Resources::empty()
        };
        let mut req = request(graph(vec![node(1, source, &[])], 1), res);
        req.scale = Rational { num, den };
        req.roi = roi;
        req.cache = cache;
        let mut report = render(req).unwrap();
        let made = samples(&report.outputs.remove(0).1);
        (made, report.nodes.remove(0).detail)
    };
    let region = Rect::new(5, 7, 11, 8);
    for scale in [(3, 2), (2, 1), (5, 4), (3, 2)] {
        let (whole, said) = run(scale, None, Some(cache.clone()));
        assert_eq!(said.as_deref(), Some("counted"), "{scale:?}");
        assert_eq!(whole, run(scale, None, None).0, "{scale:?}");
        let (part, _) = run(scale, Some(region), Some(cache.clone()));
        let width = (16 * scale.0 / scale.1) as usize;
        let cut: Vec<f32> = (7..15)
            .flat_map(|y| whole[(y * width + 5) * 3..(y * width + 16) * 3].to_vec())
            .collect();
        assert_eq!(part, cut, "{scale:?}");
        assert_eq!(reads.load(Ordering::SeqCst), 1, "{scale:?}");
    }
}

/// An outline, a path's own or one made of paths that a transform moved, is the
/// same value at every scale, so what it was flattened to is made once.
#[test]
fn an_outline_is_kept_over_zooms() {
    let knot = |x: f32, y: f32| Knot {
        anchor: [x, y],
        in_ctrl: [x, y],
        out_ctrl: [x, y],
    };
    let path = VectorPath {
        subpaths: vec![Subpath {
            closed: true,
            knots: vec![knot(1.0, 1.0), knot(30.0, 2.0), knot(9.0, 20.0)],
            op: PathOp::Combine,
        }],
        fill_rule: FillRule::NonZero,
        inverted: false,
    };
    let group = PathGroup {
        meeting: PathMeeting::AsStated,
    };
    let moved = NodeKind::Transform3(pixl_engine::graph::nodes::transform3::Transform3 {
        translate: [3.0, 4.0, 0.0],
        rotate: [0.0; 3],
        scale: [1.5, 1.5, 1.0],
        anchor: [0.0; 3],
    });
    let cache = RenderCache::new(1 << 20);
    for out in [1, 2, 4] {
        let outline = |num| {
            let nodes = vec![
                node(
                    1,
                    NodeKind::PathLiteral(PathLiteral { path: path.clone() }),
                    &[],
                ),
                node(2, NodeKind::PathGroup(group.clone()), &[("paths", 1)]),
                node(3, moved.clone(), &[]),
                node(
                    4,
                    NodeKind::PathGroup(group.clone()),
                    &[("paths", 2), ("transform", 3)],
                ),
            ];
            let mut req = request(graph(nodes, out), Resources::empty());
            req.scale = Rational { num, den: 1 };
            req.cache = Some(cache.clone());
            match only(req).unwrap() {
                Value::Geometry(outline) => outline,
                other => panic!("{other:?}"),
            }
        };
        let full = outline(1);
        for num in [3, 2, 3] {
            assert!(Arc::ptr_eq(&full, &outline(num)), "node {out} at {num}");
        }
    }
}

/// A shape's paint and mask are made around the shape alone, and the picture is
/// bit for bit the one made with them over the whole page.
#[test]
fn a_masked_paint_is_made_where_its_mask_can_show() {
    // The scale, and a region of the scaled page.
    let views = [(1, None), (3, None), (3, Some(Rect::new(60, 45, 120, 90)))];
    for (name, g) in zoomed::cases() {
        for (num, roi) in views {
            let run = |graph: Graph| {
                let mut req = request(graph, Resources::empty());
                req.outputs = vec!["picture".into()];
                req.scale = Rational { num, den: 1 };
                req.roi = roi;
                let report = render(req).unwrap();
                let Value::Image(img) = &report.outputs[0].1 else {
                    panic!("a picture");
                };
                let bits: Vec<u32> = [Some(&img.rgb), img.alpha.as_ref()]
                    .into_iter()
                    .flatten()
                    .flat_map(|plane| plane.cpu().unwrap())
                    .map(|v| v.to_bits())
                    .collect();
                let paints: Vec<Rect> = report
                    .nodes
                    .iter()
                    .filter(|n| n.kind == "RampFill")
                    .filter_map(|n| n.rect)
                    .collect();
                (bits, paints)
            };
            let (bounded, paints) = run(g.clone());
            let what = format!("{name}, {num}×, {roi:?}");
            assert_eq!(bounded, run(unbounded(&g)).0, "{what}");
            // The 20 × 10 rectangle at (10, 10), a canvas pixel out.
            if name == "linear" && num == 1 {
                assert_eq!(paints, [Rect::new(9, 9, 22, 12)], "{what}");
            }
            // Nothing of it is on the page: one clear pixel.
            if name == "off_page" {
                assert!(paints.iter().all(|r| r.pixels() == 1), "{what}: {paints:?}");
            }
        }
    }
}

/// `graph` with every mask added to a plane of zeros the plan knows no ink of
/// (a full plane inverted): the same mask, and a composite asks what it lays
/// over the whole rectangle.
fn unbounded(graph: &Graph) -> Graph {
    let mut graph = graph.clone();
    let mut wraps = Vec::new();
    for n in &mut graph.nodes {
        if let NodeKind::Subgraph(s) = &mut *n.kind {
            *s.graph = unbounded(&s.graph);
        }
        for input in n.inputs.iter_mut().filter(|i| i.port == "mask") {
            let [full, ones, zeros, sum] =
                ["full", "ones", "zeros", "whole"].map(|name| Uid::derive(n.uid, name));
            let page = NodeKind::Solid(Solid {
                rect: Rect::new(0, 0, 100, 80),
                rgb: [0.0; 3],
                alpha: 1.0,
                colour: DISPLAY,
            });
            let add = NodeKind::PlaneCombine(PlaneCombine {
                mode: MaskMode::Add,
            });
            for (uid, kind, inputs) in [
                (full, page, vec![]),
                (
                    ones,
                    NodeKind::AlphaToPlane(AlphaToPlane {}),
                    vec![("image", full)],
                ),
                (
                    zeros,
                    NodeKind::PlaneInvert(PlaneInvert {}),
                    vec![("plane", ones)],
                ),
                (sum, add, vec![("base", zeros), ("layer", input.from)]),
            ] {
                wraps.push(Node {
                    uid,
                    name: String::new(),
                    kind: kind.into(),
                    curves: Vec::new(),
                    inputs: inputs
                        .into_iter()
                        .map(|(port, from)| Input {
                            port: port.into(),
                            from,
                        })
                        .collect(),
                });
            }
            input.from = sum;
        }
    }
    graph.nodes.extend(wraps);
    graph
}

/// `expr` over `x` and `y`, two `Constant`s each set by a curve, read at 2 s
/// through a curve that `Math` drives.
fn math(expr: &str, vars: [&str; 2], x: f64, y: f64) -> Result<Value, PixlError> {
    let constant = |uid, value| {
        let mut n = node(uid, NodeKind::Constant(Constant { value: 0.0 }), &[]);
        n.curves.push(ParamCurve {
            path: "/value".into(),
            curve: Curve::Constant(value),
        });
        n
    };
    let kind = NodeKind::Math(Math {
        expr: expr.into(),
        vars: vars.map(String::from).to_vec(),
        seed: 7,
    });
    let nodes = vec![
        constant(1, x),
        constant(2, y),
        node(3, kind, &[(vars[0], 1), (vars[1], 2)]),
        driven(
            node(4, NodeKind::Constant(Constant { value: 0.0 }), &[]),
            "/value",
            3,
        ),
    ];
    let mut req = request(graph(nodes, 4), Resources::empty());
    req.at = Time::new(2, 1).unwrap();
    only(req)
}

#[test]
fn math_works_out_each_operation_of_its_curve_fed_inputs() {
    let (x, y) = (-7.5f64, 2.0f64);
    let number = |expr: &str| match math(expr, ["x", "y"], x, y) {
        Ok(Value::Scalar(v)) => v,
        other => panic!("{expr}: {other:?}"),
    };
    for (expr, want) in [
        ("x + y", -5.5),
        ("x - y", -9.5),
        ("x * y", -15.0),
        ("x / y", -3.75),
        // The remainder keeps the dividend's sign.
        ("x % y", -1.5),
        ("x ^ y", 56.25),
        ("pow(y, 3)", 8.0),
        ("-2 ^ 2", -4.0),
        ("2 ^ 3 ^ 2", 512.0),
        ("2 ^ -2", 0.25),
        ("-x", 7.5),
        ("!x", 0.0),
        ("!0", 1.0),
        ("x == y", 0.0),
        ("x != y", 1.0),
        ("x < y", 1.0),
        ("x <= y", 1.0),
        ("x > y", 0.0),
        ("x >= y", 0.0),
        ("x && y", 1.0),
        ("x || 0", 1.0),
        ("0 && 1 / 0", 0.0),
        ("x < 0 ? y : 1 / 0", 2.0),
        ("pi", std::f64::consts::PI),
        ("e", std::f64::consts::E),
        ("time", 2.0),
        ("clamp(x, -1, 1)", -1.0),
        ("lerp(x, y, 0.5)", -2.75),
        ("mix(x, y, 2)", 11.5),
        // 3t² − 2t³ at a quarter.
        ("smoothstep(0, 8, y)", 0.15625),
        ("sin(y)", y.sin()),
        ("cos(y)", y.cos()),
        ("tan(y)", y.tan()),
        ("asin(0.5)", std::f64::consts::FRAC_PI_6),
        ("acos(0.5)", std::f64::consts::FRAC_PI_3),
        ("atan(y)", y.atan()),
        ("atan2(y, x)", y.atan2(x)),
        ("exp(y)", y.exp()),
        ("log(y)", std::f64::consts::LN_2),
        ("ln(y)", std::f64::consts::LN_2),
        ("sqrt(y)", std::f64::consts::SQRT_2),
        ("abs(x)", 7.5),
        ("floor(x)", -8.0),
        ("ceil(x)", -7.0),
        // Half goes away from zero.
        ("round(x)", -8.0),
        ("trunc(x)", -7.0),
        ("sign(x)", -1.0),
        ("sign(0)", 0.0),
        ("min(x, y, 0)", -7.5),
        ("max(x, y, 0)", 2.0),
    ] {
        let got = number(expr);
        assert!((got - want).abs() < 1e-12, "{expr}: {got} for {want}");
    }
    // The random ones are held to their stated ranges.
    for (expr, from, to) in [
        ("noise1(x)", -1.0, 1.0),
        ("wiggle(3, y)", -2.0, 2.0),
        ("random()", 0.0, 1.0),
        ("random(5, 6)", 5.0, 6.0),
    ] {
        let got = number(expr);
        assert!((from..=to).contains(&got), "{expr}: {got}");
        assert_eq!(got, number(expr), "{expr} repeats");
    }
}

#[test]
fn math_refuses_by_field() {
    for (expr, vars, field) in [
        ("x / 0", ["x", "y"], "expr"),
        ("x % 0", ["x", "y"], "expr"),
        ("sqrt(x)", ["x", "y"], "expr"),
        ("log(0)", ["x", "y"], "expr"),
        ("ln(x)", ["x", "y"], "expr"),
        ("asin(y)", ["x", "y"], "expr"),
        ("exp(1000)", ["x", "y"], "expr"),
        ("smoothstep(1, 1, x)", ["x", "y"], "expr"),
        ("clamp(x, 1, -1)", ["x", "y"], "expr"),
        // No cycle reaches a node.
        ("loopOut()", ["x", "y"], "expr"),
        ("x + z", ["x", "y"], "expr"),
        ("1 +", ["x", "y"], "expr"),
        ("nope(x)", ["x", "y"], "expr"),
        ("random(x)", ["x", "y"], "expr"),
    ] {
        match math(expr, vars, -7.5, 2.0) {
            Err(PixlError::InvalidRequest { field: got, .. }) => {
                assert!(got.ends_with(field), "{expr} {vars:?}: {got}");
            }
            other => panic!("{expr} {vars:?}: {other:?}"),
        }
    }
    // Asked of the node itself: in a graph a port named twice is refused first,
    // by its edges.
    for (vars, field) in [
        (["x", "x"], "vars[1]"),
        (["", "y"], "vars[0]"),
        (["x", "time"], "vars[1]"),
    ] {
        let node = Math {
            expr: "x".into(),
            vars: vars.map(String::from).to_vec(),
            seed: 7,
        };
        match node.validate() {
            Err(PixlError::InvalidRequest { field: got, .. }) => assert_eq!(got, field),
            other => panic!("{vars:?}: {other:?}"),
        }
    }
}

/// Planes and masks of two small shapes on a large page: what feeds a node is
/// made around the shapes, and the node makes what it makes of it made whole.
#[test]
fn a_plane_is_made_where_its_shape_has_paint() {
    const PAGE: u32 = 400;
    let shape = |uid: u128, [x, y]: [f32; 2], rgb: [f32; 3]| {
        let knots = [[x, y], [x + 40.0, y], [x + 40.0, y + 30.0], [x, y + 30.0]]
            .map(|p| Knot {
                anchor: p,
                in_ctrl: p,
                out_ctrl: p,
            })
            .to_vec();
        let path = VectorPath {
            subpaths: vec![Subpath {
                closed: true,
                knots,
                op: PathOp::Combine,
            }],
            fill_rule: FillRule::NonZero,
            inverted: false,
        };
        let fill = VectorFill {
            canvas: [PAGE, PAGE],
            paint: VectorPaint::Solid(rgb),
        };
        [
            node(uid - 1, NodeKind::PathLiteral(PathLiteral { path }), &[]),
            node(uid, NodeKind::VectorFill(fill), &[("geometry", uid - 1)]),
        ]
    };
    // 2 and 4 are the shapes, 5 and 6 their alphas.
    let mut base = Vec::new();
    base.extend(shape(2, [200.0, 150.0], [0.9, 0.2, 0.1]));
    base.extend(shape(4, [220.0, 165.0], [0.1, 0.3, 0.8]));
    let alpha = || NodeKind::AlphaToPlane(AlphaToPlane {});
    base.push(node(5, alpha(), &[("image", 2)]));
    base.push(node(6, alpha(), &[("image", 4)]));

    let opacity = || NodeKind::PlaneOpacity(PlaneOpacity { opacity: 0.6 });
    let blur = || NodeKind::PlaneBlur(PlaneBlur { sigma: 2.0 });
    let offset = || {
        NodeKind::PlaneOffset(PlaneOffset {
            offset: [13.5, -7.25],
        })
    };
    let band = |align| NodeKind::PlaneStrokeBand(PlaneStrokeBand { width: 5.0, align });
    let bevel = || {
        NodeKind::PlaneBevel(PlaneBevel {
            size: 2.0,
            angle_degrees: 270.0,
            side: BevelSide::Highlight,
        })
    };
    let combine = |mode| NodeKind::PlaneCombine(PlaneCombine { mode });
    let invert = |invert| NodeKind::MaskFromPlane(MaskFromPlane { invert });
    let encoded = || {
        NodeKind::EncodedLumaToPlane(EncodedLumaToPlane {
            weights: [0.3, 0.59, 0.11],
        })
    };
    let tone = || {
        NodeKind::ToneMap(ToneMap {
            operator: ToneMapOperator::Clip,
            mode: ToneMapMode::PerChannel,
            source_peak_nits: 1000.0,
            target_peak_nits: 203.0,
        })
    };

    // The node asked for is 10, what lies under it 11; and which nodes are
    // made around the shapes alone.
    let mut cases: Vec<(&str, Vec<Node>, Vec<u128>)> = Vec::new();
    for (name, kind) in [
        ("opacity", opacity()),
        (
            "curve",
            NodeKind::PlaneCurve(PlaneCurve {
                values: vec![0.0, 0.8, 1.0],
            }),
        ),
        (
            "contrast",
            NodeKind::PlaneContrast(PlaneContrast { contrast: 0.4 }),
        ),
        ("mask", invert(false)),
        ("inverted mask", invert(true)),
        ("blur", blur()),
        ("offset", offset()),
        ("band outside", band(StrokeAlign::Outside)),
        ("band centre", band(StrokeAlign::Centre)),
        ("band inside", band(StrokeAlign::Inside)),
    ] {
        cases.push((name, vec![node(10, kind, &[("plane", 5)])], vec![5]));
    }
    for (name, kind) in [
        ("blur under", blur()),
        ("offset under", offset()),
        ("band under", band(StrokeAlign::Outside)),
    ] {
        let nodes = vec![
            node(11, kind, &[("plane", 5)]),
            node(10, opacity(), &[("plane", 11)]),
        ];
        cases.push((name, nodes, vec![5, 11]));
    }
    for (name, mode) in [
        ("add", MaskMode::Add),
        ("subtract", MaskMode::Subtract),
        ("intersect", MaskMode::Intersect),
    ] {
        let ports = [("base", 5), ("layer", 6)];
        cases.push((name, vec![node(10, combine(mode), &ports)], vec![5, 6]));
        let nodes = vec![
            node(11, combine(mode), &ports),
            node(10, opacity(), &[("plane", 11)]),
        ];
        cases.push((name, nodes, vec![5, 6, 11]));
    }
    let blurred = [("plane", 5), ("blurred", 11)];
    let nodes = vec![
        node(11, blur(), &[("plane", 5)]),
        node(10, bevel(), &blurred),
    ];
    cases.push(("bevel", nodes, vec![5, 11]));
    let nodes = vec![
        node(11, blur(), &[("plane", 5)]),
        node(12, bevel(), &blurred),
        node(10, opacity(), &[("plane", 12)]),
    ];
    cases.push(("bevel under", nodes, vec![5, 11, 12]));
    for (name, kind) in [
        (
            "crop",
            NodeKind::Crop(Crop {
                rect: Rect::new(100, 100, 210, 220),
            }),
        ),
        ("channels", NodeKind::Channels(Channels { channels: 3 })),
        ("tone map", tone()),
        (
            "expand",
            NodeKind::Expand(Expand {
                operator: ExpandOperator::Linear {
                    sdr_white_nits: 406.0,
                },
                peak_nits: 1000.0,
            }),
        ),
        (
            "peak limit",
            NodeKind::PeakLimit(PeakLimit {
                peak_nits: 400.0,
                limit: HdrLimit::Clip,
            }),
        ),
        (
            "ceiling",
            NodeKind::HeadroomCeiling(HeadroomCeiling {
                peak: MasterPeak::Nits(1000.0),
                ceiling: Ceiling::Nits(600.0),
            }),
        ),
        (
            "display tone map",
            NodeKind::DisplayToneMap(DisplayToneMap {
                peak: MasterPeak::Nits(1000.0),
            }),
        ),
        (
            "gamut",
            NodeKind::GamutCompression(GamutCompression {
                target: GamutCompressionTarget::Rec2020,
                reach: MasterReach::Stated(2.0),
            }),
        ),
    ] {
        // Its picture's hidden colour may be shown: asked for, it reads the
        // whole; under a node that shows none, nothing but the shape.
        let under = |kind| node(11, kind, &[("image", 2)]);
        let lit = vec![under(kind.clone()), node(10, alpha(), &[("image", 11)])];
        cases.push((name, lit, vec![2, 11]));
        let shown = [("image", 11), ("plane", 6)];
        let set = node(10, NodeKind::SetAlpha(SetAlpha {}), &shown);
        cases.push((name, vec![under(kind), set], vec![6]));
    }
    for (name, kind) in [
        ("alpha", alpha()),
        ("luma", NodeKind::LumaToPlane(LumaToPlane {})),
        ("encoded luma", encoded()),
    ] {
        cases.push((name, vec![node(10, kind, &[("image", 2)])], vec![2]));
    }
    // What lies under another node: its ink is what makes it small.
    let nodes = vec![
        node(11, NodeKind::LumaToPlane(LumaToPlane {}), &[("image", 2)]),
        node(10, opacity(), &[("plane", 11)]),
    ];
    cases.push(("luma under", nodes, vec![2, 11]));
    // The picture is painted whole; only its new alpha may be short, and the
    // alpha is the plane's wherever the picture's own was.
    let laid = [("image", 2), ("plane", 6)];
    let set = || NodeKind::SetAlpha(SetAlpha {});
    cases.push(("set alpha", vec![node(10, set(), &laid)], vec![6]));
    let nodes = vec![node(11, set(), &laid), node(10, alpha(), &[("image", 11)])];
    cases.push(("set alpha under", nodes, vec![6, 11]));

    for (name, nodes, small) in cases {
        let nodes: Vec<Node> = base.iter().cloned().chain(nodes).collect();
        let run = |whole: bool| {
            let mut req = request(graph(nodes.clone(), 10), Resources::empty());
            if whole {
                // An output is made as asked.
                for n in nodes.iter().filter(|n| ![1, 3, 10].contains(&n.uid.0)) {
                    let named = format!("whole{}", n.uid);
                    std::sync::Arc::make_mut(&mut req.graph)
                        .outputs
                        .push(Output {
                            name: named.clone(),
                            from: n.uid,
                        });
                    req.outputs.push(named);
                }
            }
            let report = render(req).expect(name);
            let made = match &report.outputs[0].1 {
                Value::Image(i) => {
                    let alpha = match &i.alpha {
                        Some(a) => a.cpu().unwrap().to_vec(),
                        None => vec![1.0; i.rect.pixels()],
                    };
                    [i.rgb.cpu().unwrap().to_vec(), alpha].concat()
                }
                other => samples(other),
            };
            let pixels = |uid: u128| {
                let of = report.nodes.iter().find(|n| n.uid == Uid(uid));
                of.and_then(|n| n.rect).expect(name).pixels()
            };
            (made, small.iter().map(|&u| pixels(u)).collect::<Vec<_>>())
        };
        let (made, around) = run(false);
        let (whole, _) = run(true);
        // Of 160,000.
        assert!(around.iter().all(|&n| n <= 10_000), "{name}: {around:?}");
        assert!(made.iter().any(|&v| v > 0.01), "{name}: nothing is drawn");
        assert_eq!(made.len(), whole.len(), "{name}");
        for (k, (a, b)) in made.iter().zip(&whole).enumerate() {
            assert!((a - b).abs() <= 2e-6, "{name}, sample {k}: {a} for {b}");
        }
    }
}
