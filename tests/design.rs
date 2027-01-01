//! Values of design tokens, components, vector networks, hit tests and
//! snapping.

#[path = "common/font.rs"]
mod font;
#[path = "common/graph.rs"]
mod graph;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use graph::*;
use pixl_engine::graph::lower::LowerBuilder;
use pixl_engine::graph::lower::document::graph_from_document;
use pixl_engine::graph::nodes::document::vector_fill::VectorFill;
use pixl_engine::graph::nodes::document::vector_network_paths::{NetworkPart, VectorNetworkPaths};
use pixl_engine::graph::nodes::subgraph_input::SubgraphInput;
use pixl_engine::graph::query::{
    GraphView, HitRender, RectF, SnapLine, artboard_roi, hit_test_bounds, hit_test_exact,
    snap_point,
};
use pixl_engine::graph::{
    Edit, Graph, NodeKind, Output, Rect, Resources, Uid, Value, ValueType, apply_edits,
};
use pixl_engine::*;
use serde_json::json;

fn variable(name: &str, value: TokenValue, scope: Option<&str>) -> Variable {
    Variable {
        name: name.to_string(),
        value_type: TokenKind::Number,
        values: HashMap::from([(String::new(), value)]),
        alias: None,
        scope: scope.map(str::to_string),
    }
}

fn fill_graph() -> Graph {
    let fill = VectorFill {
        canvas: [32, 32],
        paint: VectorPaint::Solid([1.0; 3]),
    };
    let triangle = path(vec![sub(
        &[[0., 0.], [32., 32.], [0., 32.]],
        true,
        PathOp::Combine,
    )]);
    Graph {
        nodes: vec![
            literal(1, triangle),
            node(2, NodeKind::VectorFill(fill), &[("geometry", 1)]),
        ],
        outputs: vec![Output {
            name: "picture".to_string(),
            from: Uid(2),
        }],
    }
}

#[test]
fn tokens_follow_aliases_and_refuse_cycles_scopes_and_kinds() {
    let tokens = TokenSet {
        modes: Vec::new(),
        variables: vec![
            variable("size", TokenValue::Alias("base".to_string()), None),
            variable("base", TokenValue::Number(0.5), Some("light")),
            variable("a", TokenValue::Alias("b".to_string()), None),
            variable("b", TokenValue::Alias("a".to_string()), None),
        ],
    };
    let bind = |token: &str, path: &str, scope| {
        let bindings = [GraphBinding {
            node: Uid(2),
            path: path.to_string(),
            token: token.to_string(),
            scope,
        }];
        token_edits(&fill_graph(), &tokens, &Default::default(), &bindings)
    };
    let edits = bind("size", "/paint/Solid/0", ScopeRule::Any).unwrap();
    let (after, _) = apply_edits(&fill_graph(), &edits).unwrap();
    assert!(
        matches!(&*after.nodes[1].kind, NodeKind::VectorFill(f) if f.paint == VectorPaint::Solid([0.5, 1.0, 1.0]))
    );
    for (token, at, scope, field) in [
        ("a", "/paint/Solid/0", ScopeRule::Any, "bindings[0].token"),
        (
            "base",
            "/paint/Solid/0",
            ScopeRule::Exactly("opacity".to_string()),
            "bindings[0].token",
        ),
        ("base", "/paint/Solid", ScopeRule::Any, "bindings[0].path"),
        ("base", "/nothing", ScopeRule::Any, "bindings[0].path"),
    ] {
        let e = bind(token, at, scope).unwrap_err().to_string();
        assert!(e.contains(field), "{token} {at}: {e}");
    }
}

#[test]
fn a_detached_instance_renders_as_the_instance() {
    let gone = Edit::RemoveNode { uid: Uid(77) };
    let (subgraph, report) =
        instantiate_component(&fill_graph(), "picture", std::slice::from_ref(&gone)).unwrap();
    assert_eq!((report.applied, report.dangling.len()), (0, 1));
    assert_eq!(report.dangling[0].index, 0);
    let outer = Graph {
        nodes: vec![node(5, NodeKind::Subgraph(subgraph), &[])],
        outputs: vec![Output {
            name: "out".to_string(),
            from: Uid(5),
        }],
    };
    let edits = detach_instance(&outer, Uid(5)).unwrap();
    let (flat, _) = apply_edits(&outer, &edits).unwrap();
    let before = alpha(outer.nodes.clone(), 5);
    let result = flat.outputs[0].from.0;
    assert_eq!(before, alpha(flat.nodes, result));
}

#[test]
fn a_network_strokes_its_segments_and_discs_its_junctions() {
    // A T: three segments meet at point 1.
    let segment = |from, to| NetSegment {
        from,
        to,
        curve: None,
    };
    let network = VectorNetwork {
        points: vec![[0., 10.], [10., 10.], [20., 10.], [10., 20.]],
        segments: vec![segment(0, 1), segment(1, 2), segment(1, 3)],
    };
    let part = |part| {
        let kind = NodeKind::VectorNetworkPaths(VectorNetworkPaths {
            network: network.clone(),
            part,
        });
        geometry(vec![node(1, kind, &[])], 1).unwrap()
    };
    let lines = part(NetworkPart::Segments);
    assert_eq!(
        anchors(&lines),
        [
            vec![[0., 10.], [10., 10.]],
            vec![[10., 10.], [20., 10.]],
            vec![[10., 10.], [10., 20.]]
        ]
    );
    let discs = part(NetworkPart::Junctions { radius: 3.0 });
    assert_eq!(
        anchors(&discs),
        [[[10., 7.], [13., 10.], [10., 13.], [7., 10.]]]
    );
}

#[test]
fn an_exact_hit_misses_where_bounds_hit() {
    let graph = fill_graph();
    let view = GraphView::new(&graph, &Resources::empty());
    let with = HitRender {
        threads: 1,
        limits: None,
        cancel: None,
    };
    let layers = [Uid(2)];
    // Above the diagonal of the triangle.
    let at = Time::ZERO;
    assert_eq!(
        hit_test_bounds(&view, &layers, at, 28.0, 3.0).unwrap(),
        Some(Uid(2))
    );
    assert_eq!(
        hit_test_exact(&view, &layers, at, 28.0, 3.0, &with).unwrap(),
        None
    );
    assert_eq!(
        hit_test_exact(&view, &layers, at, 3.0, 28.0, &with).unwrap(),
        Some(Uid(2))
    );
    assert!(matches!(view.value(Uid(2), at).unwrap(), Value::Image(_)));
}

#[test]
fn snapping_and_artboards() {
    let lines = [
        SnapLine::Vertical(10.0),
        SnapLine::Vertical(14.0),
        SnapLine::Horizontal(5.0),
    ];
    let snap = |p| snap_point(&lines, p, 2.0).unwrap();
    assert_eq!(snap([11.0, 6.5]), [10.0, 5.0]);
    assert_eq!(snap([12.0, 8.0]), [10.0, 8.0], "a tie takes the first line");
    assert_eq!(snap([16.0, 7.0]), [14.0, 5.0], "the tolerance is inclusive");
    assert_eq!(snap([16.5, 7.5]), [16.5, 7.5]);
    let canvas = Rect::new(0, 0, 100, 100);
    let rect = |x, y, width, height| RectF {
        x,
        y,
        width,
        height,
    };
    assert_eq!(
        artboard_roi(canvas, rect(-5.0, 10.4, 20.0, 20.0)).unwrap(),
        Rect::new(0, 10, 15, 20)
    );
    assert!(artboard_roi(canvas, rect(200.0, 0.0, 5.0, 5.0)).is_err());
}

fn colour(name: &str, values: &[(&str, TokenValue)]) -> Variable {
    Variable {
        name: name.to_string(),
        value_type: TokenKind::Colour,
        values: values
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
        alias: None,
        scope: None,
    }
}

fn design_tokens() -> TokenSet {
    let c = TokenValue::Colour;
    let mode = |group: &str, a: &str, b: &str| ModeDef {
        group: group.to_string(),
        options: vec![a.to_string(), b.to_string()],
    };
    let mut whole = colour("whole", &[]);
    whole.alias = Some("brand".to_string());
    let scalar = |name: &str, value_type, value| Variable {
        value_type,
        ..colour(name, &[("", value)])
    };
    TokenSet {
        modes: vec![
            mode("theme", "light", "dark"),
            mode("density", "cozy", "roomy"),
        ],
        variables: vec![
            colour(
                "accent",
                &[
                    ("", c([0.0, 0.0, 0.0])),
                    ("theme=dark", c([0.1, 0.0, 0.0])),
                    ("density=roomy;theme=dark", c([0.2, 0.0, 0.0])),
                ],
            ),
            colour("brand", &[("", c([0.0, 0.3, 0.0]))]),
            colour(
                "accent-alias",
                &[("", TokenValue::Alias("brand".to_string()))],
            ),
            whole,
            scalar("half", TokenKind::Number, TokenValue::Number(0.5)),
            scalar("label", TokenKind::Text, TokenValue::Text("B".to_string())),
            colour("paint", &[("", TokenValue::Alias("half".to_string()))]),
        ],
    }
}

/// `token` bound to the leaf `path` of node `node` of `fill_graph`.
fn bound(
    selection: &[(&str, &str)],
    token: &str,
    node: u128,
    path: &str,
) -> Result<Vec<Edit>, PixlError> {
    let mode: BTreeMap<String, String> = selection
        .iter()
        .map(|(g, o)| (g.to_string(), o.to_string()))
        .collect();
    let binding = GraphBinding {
        node: Uid(node),
        path: path.to_string(),
        token: token.to_string(),
        scope: ScopeRule::Any,
    };
    token_edits(&fill_graph(), &design_tokens(), &mode, &[binding])
}

#[test]
fn tokens_resolve_by_the_exact_mode_key_and_refuse_by_binding() {
    let dark: &[(&str, &str)] = &[("theme", "dark")];
    let roomy: &[(&str, &str)] = &[("theme", "dark"), ("density", "roomy")];
    for (token, selection, want) in [
        ("accent", &[] as &[_], [0.0, 0.0, 0.0]),
        ("accent", dark, [0.1, 0.0, 0.0]),
        ("accent", roomy, [0.2, 0.0, 0.0]),
        ("accent-alias", &[], [0.0, 0.3, 0.0]),
        ("whole", &[], [0.0, 0.3, 0.0]),
    ] {
        let edits = bound(selection, token, 2, "/paint/Solid").unwrap();
        let (after, _) = apply_edits(&fill_graph(), &edits).unwrap();
        assert!(
            matches!(&*after.nodes[1].kind, NodeKind::VectorFill(f) if f.paint == VectorPaint::Solid(want)),
            "{token} {selection:?}"
        );
    }
    for (name, selection, token, node, path, field, says) in [
        (
            "unknown token",
            &[] as &[(&str, &str)],
            "nope",
            2,
            "/paint/Solid",
            "token",
            &["nope"] as &[&str],
        ),
        (
            "unknown option",
            &[("theme", "neon")],
            "accent",
            2,
            "/paint/Solid",
            "token",
            &["neon"],
        ),
        (
            "unknown group",
            &[("mood", "dark")],
            "accent",
            2,
            "/paint/Solid",
            "token",
            &["mood"],
        ),
        (
            "no value for the key, and no fallback",
            &[("theme", "light")],
            "accent",
            2,
            "/paint/Solid",
            "token",
            &["theme=light"],
        ),
        (
            "an alias of another kind",
            &[],
            "paint",
            2,
            "/paint/Solid",
            "token",
            &["paint", "half", "kind"],
        ),
        (
            "a colour into a number",
            &[],
            "brand",
            2,
            "/paint/Solid/0",
            "path",
            &[],
        ),
        (
            "a text into a colour",
            &[],
            "label",
            2,
            "/paint/Solid",
            "path",
            &[],
        ),
        (
            "no such node",
            &[],
            "brand",
            77,
            "/paint/Solid",
            "node",
            &[],
        ),
    ] {
        match bound(selection, token, node, path) {
            Err(PixlError::InvalidRequest { field: f, detail }) => {
                assert_eq!(f, format!("bindings[0].{field}"), "{name}");
                assert!(says.iter().all(|s| detail.contains(s)), "{name}: {detail}");
            }
            other => panic!("{name}: {other:?}"),
        }
    }
}

/// An alias cycle names its chain, and a scoped variable binds for its own
/// scope only.
#[test]
fn an_alias_cycle_is_named_and_a_scope_is_held() {
    let tokens = TokenSet {
        modes: Vec::new(),
        variables: vec![
            variable("a", TokenValue::Alias("b".to_string()), None),
            variable("b", TokenValue::Alias("a".to_string()), None),
            variable("fade", TokenValue::Number(0.5), Some("opacity")),
        ],
    };
    let bind = |token: &str, scope: &str| {
        let binding = GraphBinding {
            node: Uid(2),
            path: "/paint/Solid/0".to_string(),
            token: token.to_string(),
            scope: ScopeRule::Exactly(scope.to_string()),
        };
        let any = GraphBinding {
            scope: ScopeRule::Any,
            ..binding.clone()
        };
        let chosen = if scope.is_empty() { any } else { binding };
        token_edits(&fill_graph(), &tokens, &Default::default(), &[chosen])
    };
    assert_eq!(bind("fade", "opacity").unwrap().len(), 1);
    assert_eq!(bind("fade", "").unwrap().len(), 1);
    for (token, scope, says) in [
        ("fade", "frame", ["scope", "fade"]),
        ("a", "", ["cycle", "a -> b -> a"]),
    ] {
        let e = bind(token, scope).unwrap_err().to_string();
        assert!(says.iter().all(|s| e.contains(s)), "{token}: {e}");
    }
}

/// The picture of output 0 of `graph`, with the made font.
fn rendered(graph: Graph) -> Arc<pixl_engine::graph::ImageValue> {
    let mut res = Resources::empty();
    let font = FontData::parse(font::colour_font(), FontFormat::OpenType, 0).unwrap();
    res.fonts.insert("made".to_string(), Arc::new(font));
    let from = graph.outputs[0].from;
    match GraphView::new(&graph, &res)
        .value(from, Time::ZERO)
        .unwrap()
    {
        Value::Image(i) => i,
        other => panic!("not a picture: {other:?}"),
    }
}

#[test]
fn bound_tokens_drive_opacity_colour_and_text_in_the_render() {
    let layer = |kind: serde_json::Value| {
        json!({"name": "l", "enabled": true, "opacity": 1.0,
            "blend": {"mode": "Normal", "space": "LinearWorking"}, "mask": null,
            "transform": {"offset": [0.0, 0.0], "scale": [1.0, 1.0], "rotation_degrees": 0.0,
                "anchor": [0.0, 0.0], "warp": null},
            "kind": kind, "styles": [], "liquify": []})
    };
    let lowered = |size: u32, layers: Vec<serde_json::Value>| {
        let d = json!({"width": size, "height": size, "layers": layers});
        graph_from_document(&serde_json::from_value(d).unwrap(), Uid(0), None).unwrap()
    };
    let bind = |graph: &Graph, rows: &[(Uid, &str, &str)]| {
        let bindings: Vec<GraphBinding> = rows
            .iter()
            .map(|&(node, path, token)| GraphBinding {
                node,
                path: path.to_string(),
                token: token.to_string(),
                scope: ScopeRule::Any,
            })
            .collect();
        let edits = token_edits(graph, &design_tokens(), &Default::default(), &bindings).unwrap();
        apply_edits(graph, &edits).unwrap().0
    };
    let solid = |c: [f32; 3]| layer(json!({"Solid": {"colour": c}}));

    let graph = lowered(4, vec![solid([0.0; 3]), solid([1.0; 3])]);
    let solid_of = |c: f32| {
        let is =
            |k: &NodeKind| matches!(k, NodeKind::Solid(s) if s.rgb == [c; 3] && s.alpha == 1.0);
        graph.nodes.iter().find(|n| is(&n.kind)).unwrap().uid
    };
    let (bg, veil) = (solid_of(0.0), solid_of(1.0));
    let veiled = graph
        .nodes
        .iter()
        .find(|n| {
            matches!(*n.kind, NodeKind::Composite(_))
                && n.inputs.iter().any(|i| i.port == "over" && i.from == veil)
        })
        .unwrap()
        .uid;
    let after = bind(
        &graph,
        &[(veiled, "/opacity", "half"), (bg, "/rgb", "accent-alias")],
    );
    // White at alpha 0.5 over the brand green [0, 0.3, 0].
    let i = rendered(after);
    let got = i.rgb.cpu().unwrap();
    for (k, want) in [0.5f32, 0.65, 0.5].into_iter().enumerate() {
        assert!((got[k] - want).abs() < 1e-6, "{k}: {}", got[k]);
    }
    assert!(i.alpha.as_ref().is_none_or(|a| a.cpu().unwrap()[0] == 1.0));

    let title = layer(
        json!({"Text": {"text": "A", "at": [0.0, 0.0], "size_px": 8.0,
        "colour": [1.0, 1.0, 1.0], "font": {"Resource": {"key": "made", "fallback_fonts": []}},
        "frames": []}}),
    );
    let graph = lowered(16, vec![solid([0.0; 3]), title]);
    let uid = |want: fn(&NodeKind) -> bool| graph.nodes.iter().find(|n| want(&n.kind)).unwrap().uid;
    let shape = uid(|k| matches!(k, NodeKind::TextShape(_)));
    let fill =
        uid(|k| matches!(k, NodeKind::VectorFill(f) if f.paint == VectorPaint::Solid([1.0; 3])));
    let after = bind(
        &graph,
        &[
            (shape, "/spans/0/text", "label"),
            (fill, "/paint/Solid", "brand"),
        ],
    );
    assert!(
        after
            .nodes
            .iter()
            .any(|n| matches!(&*n.kind, NodeKind::TextShape(t) if t.spans[0].text == "B"))
    );
    let i = rendered(after);
    let greenest = i
        .rgb
        .cpu()
        .unwrap()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| p[1])
        .fold(0.0f32, f32::max);
    assert!(greenest > 0.15, "the bound colour renders: {greenest}");
}

/// An override on one leaf of the component's fill.
fn set(uid: u128, path: &str, value: serde_json::Value) -> Edit {
    Edit::SetParam {
        uid: Uid(uid),
        path: path.to_string(),
        value,
    }
}

#[test]
fn overrides_survive_a_changed_main_reset_by_scope_and_push_to_it() {
    let main = fill_graph();
    let green = set(2, "/paint/Solid", json!([0.0, 1.0, 0.0]));
    let ghost = set(77, "/paint/Solid", json!([1.0, 0.0, 0.0]));
    let (plain, report) = instantiate_component(&main, "picture", &[]).unwrap();
    assert_eq!(*plain.graph, main);
    assert_eq!((report.applied, report.dangling.len()), (0, 0));
    let e = instantiate_component(&main, "nope", &[])
        .unwrap_err()
        .to_string();
    assert!(e.contains("output"), "{e}");

    // The main changes its shape; the override still applies to it.
    let mut changed = main.clone();
    changed.nodes[0] = literal(
        1,
        path(vec![sub(
            &[[0., 0.], [16., 16.], [0., 16.]],
            true,
            PathOp::Combine,
        )]),
    );
    let overrides = [green.clone(), ghost];
    for (name, main) in [("first", &main), ("changed", &changed)] {
        let (instance, report) = instantiate_component(main, "picture", &overrides).unwrap();
        assert_eq!(instance.graph.nodes[0], main.nodes[0], "{name}");
        assert!(
            matches!(&*instance.graph.nodes[1].kind, NodeKind::VectorFill(f) if f.paint == VectorPaint::Solid([0.0, 1.0, 0.0])),
            "{name}"
        );
        assert_eq!((report.applied, report.dangling.len()), (1, 1), "{name}");
        assert_eq!(report.dangling[0].index, 1, "{name}");
        let (pushed, pushed_report) = push_overrides_to_main(main, &overrides);
        assert_eq!((pushed, pushed_report), (*instance.graph, report), "{name}");
    }

    let canvas = set(2, "/canvas", json!([64, 64]));
    let shape = Edit::Rename {
        uid: Uid(1),
        name: "shape".to_string(),
    };
    let all = [green.clone(), canvas.clone(), shape.clone()];
    for (name, scope, left) in [
        ("all", ResetScope::All, vec![]),
        ("node", ResetScope::Node(Uid(2)), vec![shape.clone()]),
        (
            "leaf",
            ResetScope::Leaf {
                node: Uid(2),
                path: "/canvas".to_string(),
            },
            vec![green, shape],
        ),
    ] {
        assert_eq!(reset_overrides(&all, &scope), left, "{name}");
    }
}

/// A component's slot is a `SubgraphInput`: the instance shows what is wired
/// to it, detached or not, and an unwired one is refused.
#[test]
fn a_slot_takes_what_the_instance_is_wired_to() {
    let solid = |c: [f32; 3]| -> NodeKind {
        serde_json::from_value(json!({"Solid": {
            "rect": {"x": 0, "y": 0, "width": 4, "height": 4}, "rgb": c, "alpha": 1.0,
            "colour": {"headroom_nits": null, "referred": "Display", "unbounded": false}}}))
        .unwrap()
    };
    let slot = NodeKind::SubgraphInput(SubgraphInput {
        name: "content".to_string(),
        value_type: ValueType::Image,
    });
    let over: NodeKind = serde_json::from_value(
        json!({"Composite": {"blend": {"mode": "Normal", "space": "LinearWorking"}, "opacity": 1.0}}),
    )
    .unwrap();
    let main = Graph {
        nodes: vec![
            node(1, solid([0.0; 3]), &[]),
            node(2, slot, &[]),
            node(3, over, &[("under", 1), ("over", 2)]),
        ],
        outputs: vec![Output {
            name: "picture".to_string(),
            from: Uid(3),
        }],
    };
    let (instance, _) = instantiate_component(&main, "picture", &[]).unwrap();
    let outer = |wired: &[(&str, u128)]| Graph {
        nodes: vec![
            node(20, solid([1.0, 0.0, 0.0]), &[]),
            node(5, NodeKind::Subgraph(instance.clone()), wired),
        ],
        outputs: vec![Output {
            name: "out".to_string(),
            from: Uid(5),
        }],
    };
    let wired = outer(&[("content", 20)]);
    let edits = detach_instance(&wired, Uid(5)).unwrap();
    let (flat, _) = apply_edits(&wired, &edits).unwrap();
    for (name, graph) in [("instance", wired), ("detached", flat)] {
        let i = rendered(graph);
        assert_eq!(&i.rgb.cpu().unwrap()[..3], [1.0, 0.0, 0.0], "{name}");
    }
    let e = detach_instance(&outer(&[]), Uid(5))
        .unwrap_err()
        .to_string();
    assert!(e.contains("instance") && e.contains("content"), "{e}");
}

#[test]
fn a_network_paints_its_strokes_under_its_junction_discs() {
    let segment = |from, to| NetSegment {
        from,
        to,
        curve: None,
    };
    let net = VectorNetwork {
        points: vec![[8.0, 2.0], [2.0, 8.0], [14.0, 8.0], [8.0, 8.0]],
        segments: vec![segment(3, 0), segment(3, 1), segment(3, 2)],
    };
    let stroke = VectorStroke {
        width: 4.0,
        paint: VectorPaint::Solid([1.0, 0.0, 0.0]),
        opacity: 1.0,
        align: StrokeAlign::Centre,
        cap: LineCap::Round,
        join: LineJoin::Round,
        miter_limit: 10.0,
        dashes: Vec::new(),
        dash_offset: 0.0,
        width_profile: None,
    };
    let fill = VectorPaint::Solid([0.0, 1.0, 0.0]);
    let made = |net: &VectorNetwork, stroke: &VectorStroke| {
        let mut b = LowerBuilder::new(Uid(0));
        network_to_nodes(net, &fill, stroke, [16, 16], "net", &mut b)
            .map(|out| out.map(|o| b.finish(&[("out", o)])))
    };
    let i = rendered(made(&net, &stroke).unwrap().unwrap());
    let rgb = i.rgb.cpu().unwrap();
    let most = |c: usize, xs: std::ops::Range<usize>, ys: std::ops::Range<usize>| {
        ys.flat_map(|y| xs.clone().map(move |x| rgb[(y * 16 + x) * 3 + c]))
            .fold(0.0f32, f32::max)
    };
    assert!(most(1, 6..11, 6..11) > 0.9, "the junction in the fill");
    assert!(most(0, 6..11, 2..6) > 0.9, "a segment in the stroke");

    let empty = VectorNetwork {
        segments: Vec::new(),
        ..net.clone()
    };
    assert!(made(&empty, &stroke).unwrap().is_none());
    let own = |to| VectorNetwork {
        segments: vec![segment(0, to)],
        ..net.clone()
    };
    let flat = VectorStroke {
        width: 0.0,
        ..stroke.clone()
    };
    for (name, net, stroke, field) in [
        ("a point to itself", own(0), &stroke, "segments[0]"),
        ("out of range", own(9), &stroke, "segments[0]"),
        ("no width", net.clone(), &flat, "stroke.width"),
    ] {
        match made(&net, stroke) {
            Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field, "{name}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

fn refused_by<T: std::fmt::Debug>(result: Result<T, PixlError>) -> (String, String) {
    match result {
        Err(PixlError::InvalidRequest { field, detail }) => (field, detail),
        other => panic!("not refused: {other:?}"),
    }
}

#[test]
fn canvas_margins_grow_only_the_short_side() {
    use CanvasAlign::{Centre, End, Start};
    for (canvas, ratio, align, [left, top, right, bottom]) in [
        // 1000 × 1000 to 16:9: ⌈16000 / 9⌉ = 1778 wide, 778 to add.
        ([1000, 1000], [16, 9], [Centre, Centre], [389, 0, 389, 0]),
        // 1001 × 1000 adds 777: the odd pixel goes right.
        ([1001, 1000], [16, 9], [Centre, Start], [388, 0, 389, 0]),
        ([1000, 1000], [16, 9], [Start, End], [0, 0, 778, 0]),
        // 1920 × 1080 to square: 840 rows.
        ([1920, 1080], [1, 1], [End, Start], [0, 0, 0, 840]),
        ([1920, 1080], [1, 1], [Start, End], [0, 840, 0, 0]),
        ([1920, 1080], [16, 9], [Centre, Centre], [0, 0, 0, 0]),
    ] {
        let want = Margins {
            left,
            top,
            right,
            bottom,
        };
        let got = aspect_margins(canvas, ratio, align).unwrap();
        assert_eq!(got, want, "{canvas:?} to {ratio:?}");
    }
    for (canvas, ratio, field) in [
        ([0, 10], [1, 1], "canvas[0]"),
        ([10, 0], [1, 1], "canvas[1]"),
        ([10, 10], [0, 1], "ratio[0]"),
        ([10, 10], [1, 0], "ratio[1]"),
        ([10, u32::MAX], [2, 1], "ratio"),
    ] {
        let got = refused_by(aspect_margins(canvas, ratio, [Start, Start]));
        assert_eq!(got.0, field);
    }
}

fn curve(a: [f32; 2], b: [f32; 2]) -> Option<NetCurve> {
    Some(NetCurve {
        ctrl_a: a,
        ctrl_b: b,
    })
}

fn segment(from: usize, to: usize, curve: Option<NetCurve>) -> NetSegment {
    NetSegment { from, to, curve }
}

/// Point 1 is a junction of a curve, a straight segment and a curve.
fn junction() -> VectorNetwork {
    VectorNetwork {
        points: vec![[0., 0.], [10., 0.], [10., 10.], [20., 0.]],
        segments: vec![
            segment(0, 1, curve([2., 4.], [8., 4.])),
            segment(1, 2, None),
            segment(3, 1, curve([18., 2.], [10., -10.])),
        ],
    }
}

fn network_graph(network: VectorNetwork) -> Graph {
    let paths = VectorNetworkPaths {
        network,
        part: NetworkPart::Segments,
    };
    Graph {
        nodes: vec![node(1, NodeKind::VectorNetworkPaths(paths), &[])],
        outputs: Vec::new(),
    }
}

/// `change` applied, checking that the inverse edits restore the input.
fn changed(network: VectorNetwork, change: NetworkChange) -> VectorNetwork {
    let graph = network_graph(network);
    let edits = network_edits(&graph, &[Uid(1)], &change).unwrap();
    let (after, undo) = apply_edits(&graph, &edits).unwrap();
    assert_eq!(apply_edits(&after, &undo).unwrap().0, graph, "{change:?}");
    match &*after.nodes[0].kind {
        NodeKind::VectorNetworkPaths(p) => p.network.clone(),
        other => panic!("{other:?}"),
    }
}

#[test]
fn network_edits_change_only_what_they_name() {
    let handle = |segment, end, to, coupling| NetworkChange::MoveHandle {
        segment,
        end,
        to,
        coupling,
    };
    type Change = fn(&mut VectorNetwork);
    let rows: [(NetworkChange, Change); 8] = [
        (
            NetworkChange::MovePoint {
                point: 1,
                to: [11., 2.],
            },
            |n| {
                n.points[1] = [11., 2.];
                n.segments[0].curve = curve([2., 4.], [9., 6.]);
                n.segments[2].curve = curve([18., 2.], [11., -8.]);
            },
        ),
        (
            handle(0, SegmentEnd::To, [7., 4.], HandleCoupling::Free),
            |n| n.segments[0].curve = curve([2., 4.], [7., 4.]),
        ),
        // The moved handle is (−3, 4) from point 1, so the other turns to
        // (3, −4) at its own length 10, or takes the length 5.
        (
            handle(
                0,
                SegmentEnd::To,
                [7., 4.],
                HandleCoupling::Angle { with: 2 },
            ),
            |n| {
                n.segments[0].curve = curve([2., 4.], [7., 4.]);
                n.segments[2].curve = curve([18., 2.], [16., -8.]);
            },
        ),
        (
            handle(
                0,
                SegmentEnd::To,
                [7., 4.],
                HandleCoupling::AngleAndLength { with: 2 },
            ),
            |n| {
                n.segments[0].curve = curve([2., 4.], [7., 4.]);
                n.segments[2].curve = curve([18., 2.], [13., -4.]);
            },
        ),
        // A straight neighbour has no handle length to turn: it stays straight.
        (
            handle(
                0,
                SegmentEnd::To,
                [7., 4.],
                HandleCoupling::Angle { with: 1 },
            ),
            |n| n.segments[0].curve = curve([2., 4.], [7., 4.]),
        ),
        (NetworkChange::InsertPoint { segment: 1, t: 0.5 }, |n| {
            n.points.push([10., 5.]);
            n.segments[1] = segment(1, 4, None);
            n.segments.push(segment(4, 2, None));
        }),
        (
            NetworkChange::RemovePoint {
                point: 2,
                segments: PointRemoval::Delete,
            },
            |n| {
                n.points.remove(2);
                n.segments.remove(1);
                n.segments[1].from = 2;
            },
        ),
        (
            NetworkChange::RemovePoint {
                point: 1,
                segments: PointRemoval::Delete,
            },
            |n| {
                n.points.remove(1);
                n.segments.clear();
            },
        ),
    ];
    for (change, expect) in rows {
        let mut want = junction();
        expect(&mut want);
        assert_eq!(changed(junction(), change), want, "{change:?}");
    }

    // Degree 2: the two segments become one, with the neighbours' handles.
    let mut two = junction();
    two.segments.truncate(2);
    let joined = changed(
        two,
        NetworkChange::RemovePoint {
            point: 1,
            segments: PointRemoval::Join,
        },
    );
    assert_eq!(joined.points, [[0., 0.], [10., 10.], [20., 0.]]);
    assert_eq!(
        joined.segments,
        [segment(0, 1, curve([2., 4.], [10., 10.]))]
    );
}

/// De Casteljau leaves the curve where it was: each half, at any `u`, is the
/// original at the matching parameter.
#[test]
fn an_inserted_point_does_not_change_the_shape() {
    let at = |n: &VectorNetwork, s: usize, t: f64| {
        let seg = n.segments[s];
        let c = seg.curve.unwrap();
        let p = [n.points[seg.from], c.ctrl_a, c.ctrl_b, n.points[seg.to]];
        let u = 1.0 - t;
        let w = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
        [0, 1].map(|axis| (0..4).map(|k| w[k] * f64::from(p[k][axis])).sum::<f64>())
    };
    let original = junction();
    for split in [0.25f32, 0.5, 0.9] {
        let change = NetworkChange::InsertPoint {
            segment: 0,
            t: split,
        };
        let net = changed(original.clone(), change);
        assert_eq!(net.segments[1..3], original.segments[1..3]);
        let split = f64::from(split);
        for i in 0..=16 {
            let u = f64::from(i) / 16.0;
            for (half, t) in [(0, u * split), (3, split + u * (1.0 - split))] {
                let (got, want) = (at(&net, half, u), at(&original, 0, t));
                assert!(
                    (got[0] - want[0]).hypot(got[1] - want[1]) < 1e-5,
                    "split {split}, half {half}, u {u}: {got:?} {want:?}"
                );
            }
        }
    }
}

#[test]
fn network_edits_refuse_by_field() {
    let graph = network_graph(junction());
    let coupled = |with| NetworkChange::MoveHandle {
        segment: 0,
        end: SegmentEnd::To,
        to: [1., 1.],
        coupling: HandleCoupling::Angle { with },
    };
    let removed = |point, segments| NetworkChange::RemovePoint { point, segments };
    for (node, change, field) in [
        (
            1,
            NetworkChange::MovePoint {
                point: 4,
                to: [0., 0.],
            },
            "change.point",
        ),
        (
            1,
            NetworkChange::InsertPoint { segment: 3, t: 0.5 },
            "change.segment",
        ),
        (
            1,
            NetworkChange::InsertPoint { segment: 0, t: 1.0 },
            "change.t",
        ),
        (1, coupled(0), "change.coupling.with"),
        (1, coupled(9), "change.coupling.with"),
        (1, removed(9, PointRemoval::Delete), "change.point"),
        (1, removed(1, PointRemoval::Join), "change.segments"),
        (9, removed(1, PointRemoval::Delete), "nodes[0]"),
    ] {
        let got = refused_by(network_edits(&graph, &[Uid(node)], &change));
        assert_eq!(got.0, field, "{change:?}");
    }
}

#[test]
fn a_token_lists_who_uses_it_and_its_value_per_mode() {
    let theme = |o: &str| BTreeMap::from([("theme".to_string(), o.to_string())]);
    let number = |name: &str, light: TokenValue, dark: TokenValue| {
        let mut v = variable(name, light.clone(), None);
        v.values = HashMap::from([
            ("theme=light".to_string(), light),
            ("theme=dark".to_string(), dark),
        ]);
        v
    };
    let n = TokenValue::Number;
    let mut whole = variable("whole", n(0.0), None);
    whole.alias = Some("accent".to_string());
    let mut tokens = TokenSet {
        modes: vec![ModeDef {
            group: "theme".to_string(),
            options: vec!["light".to_string(), "dark".to_string()],
        }],
        variables: vec![
            number("base", n(0.25), n(0.5)),
            // Aliases the base in the dark only.
            number("accent", n(0.75), TokenValue::Alias("base".to_string())),
            whole,
            number("other", n(1.0), n(1.0)),
        ],
    };
    let bindings: Vec<GraphBinding> = ["other", "base", "accent", "whole"]
        .iter()
        .map(|token| GraphBinding {
            node: Uid(2),
            path: "/opacity".to_string(),
            token: token.to_string(),
            scope: ScopeRule::Any,
        })
        .collect();
    let graph = fill_graph();
    for (modes, uses, values) in [
        (vec![theme("light")], vec![(1, true)], vec![n(0.25)]),
        (
            vec![theme("light"), theme("dark")],
            vec![(1, true), (2, false), (3, false)],
            vec![n(0.25), n(0.5)],
        ),
    ] {
        let usage = token_usage(&graph, &tokens, &modes, &bindings, "base").unwrap();
        let got: Vec<(usize, bool)> = usage.uses.iter().map(|u| (u.binding, u.direct)).collect();
        assert_eq!(got, uses, "{modes:?}");
        assert_eq!(usage.values, values, "{modes:?}");
    }
    for (modes, token, field) in [
        (vec![], "base", "modes"),
        (vec![theme("light")], "none", "token"),
        (vec![theme("neon")], "base", "modes[0]"),
    ] {
        let got = refused_by(token_usage(&graph, &tokens, &modes, &bindings, token));
        assert_eq!(got.0, field);
    }

    // A second token of a name is refused, naming both.
    tokens.variables.push(number("base", n(0.0), n(0.0)));
    let light = theme("light");
    let modes = [light.clone()];
    for (field, detail) in [
        refused_by(token_usage(&graph, &tokens, &modes, &bindings, "base")),
        refused_by(token_edits(&graph, &tokens, &light, &bindings)),
    ] {
        assert_eq!(field, "tokens.variables[4].name");
        assert!(detail.contains("tokens.variables[0]"), "{detail}");
    }
}
