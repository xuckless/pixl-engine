//! A comp lowered to the graph and rendered on a small canvas: expected
//! pixels from the formulas `comp` states.

#[path = "common/graph.rs"]
mod graph;

use pixl_engine::graph::lower::comp::{CompOptions, graph_from_comp_with};
use pixl_engine::graph::nodes::comp::matrix4::Matrix4;
use pixl_engine::graph::{
    ImageValue, NodeKind, Placement, RenderRequest, RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{
    AnimLayer, Blend, Camera, Comp, CompKind, CompLayer, CompLibrary, DocumentLayer,
    DocumentLayerKind, Easing, Feather, FeatherEdge, FillRule, Keyframe, Knot, LayerOrdering,
    LayerTransform, LinearGradient, Mask, MaskComponent, MaskMode, MaskShape, MatteMode, MatteRef,
    Param, ParamBinding, ParamTarget, PathOp, PixlError, Point, Ramp, Rational, Shutter, Subpath,
    Threads, Time, Track, VectorPaint, VectorPath,
};
use std::sync::Arc;

const RED: [f32; 3] = [1.0, 0.0, 0.0];
const GREEN: [f32; 3] = [0.0, 1.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];
const BLACK: [f32; 3] = [0.0; 3];

fn layer(name: &str, kind: CompKind) -> CompLayer {
    CompLayer {
        name: name.into(),
        kind,
        parent: None,
        matte: None,
        depth: None,
        transform4: None,
        animation: AnimLayer {
            opacity: None,
            offset: None,
            scale: None,
            rotation_degrees: None,
        },
        expressions: Vec::new(),
        motion_blur: None,
        enabled: true,
    }
}

fn document(name: &str, kind: DocumentLayerKind) -> CompLayer {
    let layer_of = DocumentLayer {
        name: name.into(),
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
        styles: Vec::new(),
        liquify: Vec::new(),
        kind,
    };
    layer(name, CompKind::Document(layer_of))
}

fn solid(name: &str, colour: [f32; 3]) -> CompLayer {
    document(name, DocumentLayerKind::Solid { colour })
}

/// A red square from (4, 4) to (8, 8).
fn square(name: &str) -> CompLayer {
    let knots = [[4.0, 4.0], [8.0, 4.0], [8.0, 8.0], [4.0, 8.0]]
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
    let kind = DocumentLayerKind::Vector {
        path,
        fill: Some(VectorPaint::Solid(RED)),
        stroke: None,
    };
    document(name, kind)
}

fn comp(name: &str, layers: Vec<CompLayer>) -> Comp {
    Comp {
        name: name.into(),
        width: 16,
        height: 16,
        layers,
        ordering: LayerOrdering::Painter,
    }
}

/// From `from` at 0 s to `to` at 1 s, linear.
fn over_a_second<T: pixl_engine::Lerp>(from: T, to: T) -> Param<T> {
    Param::Animated(Track {
        keys: [(0, from), (1, to)]
            .map(|(ticks, value)| Keyframe {
                at: Time {
                    ticks,
                    timescale: 1,
                },
                value,
                easing: Easing::Linear,
            })
            .to_vec(),
    })
}

const HALF: Time = Time {
    ticks: 1,
    timescale: 2,
};

fn rendered(
    comp: &Comp,
    library: &CompLibrary,
    camera: Option<Camera>,
    at: Time,
) -> Result<Arc<ImageValue>, PixlError> {
    let options = CompOptions {
        camera,
        audio: None,
    };
    let report = render(RenderRequest {
        graph: graph_from_comp_with(comp, library, Uid(0), &options)?,
        outputs: vec!["image".into()],
        at,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources::empty(),
    })?;
    match &report.outputs[0].1 {
        Value::Image(image) => Ok(image.clone()),
        other => panic!("expected an image, got {other:?}"),
    }
}

/// Linear red, green, blue and alpha at `(x, y)` of the 16×16 canvas.
fn px(image: &ImageValue, x: usize, y: usize) -> [f32; 4] {
    let i = y * 16 + x;
    let c = usize::from(image.channels);
    let rgb = image.rgb.cpu().unwrap();
    let alpha = image.alpha.as_ref().map_or(1.0, |a| a.cpu().unwrap()[i]);
    [rgb[i * c], rgb[i * c + 1], rgb[i * c + 2], alpha]
}

/// A pixel and what its channels are; `None` is not looked at.
type Probe = (usize, usize, [Option<f32>; 4]);

const CLEAR: [Option<f32>; 4] = [None, None, None, Some(0.0)];

fn of(colour: [f32; 3]) -> [Option<f32>; 4] {
    [Some(colour[0]), Some(colour[1]), Some(colour[2]), Some(1.0)]
}

#[test]
fn a_comps_layers_land_where_its_formulas_say() {
    // A null moved 8 right by an expression carries its child with it.
    let mut rig = layer("rig", CompKind::Null);
    rig.expressions.push(ParamBinding {
        target: ParamTarget::OffsetX,
        expr: "8".into(),
    });
    let mut child = solid("child", RED);
    child.parent = Some("rig".into());

    let matted = |mode| {
        let mut blue = solid("blue", BLUE);
        blue.matte = Some(MatteRef {
            source: "shape".into(),
            mode,
        });
        vec![square("shape"), blue]
    };

    let expressed = |name: &str, colour, expr: &str| {
        let mut l = solid(name, colour);
        l.expressions.push(ParamBinding {
            target: ParamTarget::Opacity,
            expr: expr.into(),
        });
        l
    };

    // A translation of 8 in x, column-major.
    let mut moved = solid("s", RED);
    let mut m = [0.0f32; 16];
    (m[0], m[5], m[10], m[15], m[12]) = (1.0, 1.0, 1.0, 1.0, 8.0);
    moved.transform4 = Some(m);

    // Offset 0 → 8 over a second, two samples across a one-second shutter.
    let mut blurred = solid("red", RED);
    blurred.animation.offset = Some(over_a_second([0.0, 0.0], [8.0, 0.0]));
    blurred.motion_blur = Some(Shutter {
        span_secs: 1.0,
        samples: 2,
    });

    let mut fading = solid("red", RED);
    fading.animation.opacity = Some(over_a_second(1.0, 0.0));

    // The eye is 4 right of the canvas centre, at x = 12, focal 100 in front:
    // the canvas plane shows x − 4 (−4..12), and a plane 100 behind it, at
    // half the size, x/2 + 2 (2..10) and y/2 + 4 (4..12).
    let mut far = solid("far", BLUE);
    far.depth = Some(100.0);
    let camera = Camera {
        focal_px: 100.0,
        position: [4.0, 0.0, 0.0],
    };
    let depths = vec![solid("near", RED), far];

    let half_red = [Some(0.5), Some(0.0), Some(0.0), Some(1.0)];
    let cases: [(&str, Vec<CompLayer>, Option<Camera>, Time, Vec<Probe>); 10] = [
        (
            "parented",
            vec![rig, child],
            None,
            Time::ZERO,
            vec![(4, 8, CLEAR), (12, 8, of(RED))],
        ),
        (
            "alpha matte",
            matted(MatteMode::Alpha),
            None,
            Time::ZERO,
            vec![(6, 6, of(BLUE)), (2, 2, CLEAR)],
        ),
        (
            "inverted matte",
            matted(MatteMode::AlphaInverted),
            None,
            Time::ZERO,
            vec![(2, 2, of(BLUE)), (6, 6, CLEAR)],
        ),
        (
            "opacity = time",
            vec![solid("bg", BLACK), expressed("red", RED, "time")],
            None,
            HALF,
            vec![(8, 8, half_red)],
        ),
        (
            "an expression reads a layer above",
            vec![
                solid("bg", BLACK),
                expressed("top", RED, "layer:base.opacity"),
                expressed("base", GREEN, "0.25"),
            ],
            None,
            Time::ZERO,
            vec![(8, 8, [Some(0.1875), Some(0.25), Some(0.0), Some(1.0)])],
        ),
        (
            "transform4",
            vec![moved],
            None,
            Time::ZERO,
            vec![(4, 8, CLEAR), (12, 8, of(RED))],
        ),
        (
            "motion blur",
            vec![blurred],
            None,
            HALF,
            vec![(4, 8, [Some(1.0), None, None, Some(0.5)]), (12, 8, of(RED))],
        ),
        (
            "animated opacity",
            vec![solid("bg", BLACK), fading],
            None,
            HALF,
            vec![(8, 8, half_red)],
        ),
        (
            "parallax",
            depths.clone(),
            Some(camera),
            Time::ZERO,
            vec![
                (0, 8, of(RED)),
                (5, 8, of(BLUE)),
                (5, 1, of(RED)),
                (11, 8, of(RED)),
                (14, 8, CLEAR),
            ],
        ),
        (
            "no camera",
            depths,
            None,
            Time::ZERO,
            vec![(12, 8, of(BLUE))],
        ),
    ];
    for (name, layers, camera, at, probes) in cases {
        let image = rendered(&comp("main", layers), &CompLibrary::empty(), camera, at).unwrap();
        for (x, y, want) in probes {
            let got = px(&image, x, y);
            for (g, w) in got.iter().zip(want) {
                assert!(
                    w.is_none_or(|w| (g - w).abs() <= 1e-4),
                    "{name} at {x},{y}: {got:?}"
                );
            }
        }
    }
}

/// A nested comp composites in the same graph, linear and unquantised.
/// A mask's fractions are of the canvas, whatever below it hangs over the edge.
#[test]
fn a_layers_mask_stays_on_the_canvas() {
    let masked = |below: CompLayer| {
        let mut top = solid("top", GREEN);
        let CompKind::Document(layer) = &mut top.kind else {
            panic!("a solid is a document layer");
        };
        layer.mask = Some(Mask {
            components: vec![MaskComponent {
                shape: MaskShape::LinearGradient(LinearGradient {
                    from: Point { x: 0.0, y: 0.5 },
                    to: Point { x: 1.0, y: 0.5 },
                    ramp: Ramp::Linear,
                }),
                mode: MaskMode::Add,
                invert: false,
                opacity: 1.0,
                smooth: 0.0,
                feather: Feather {
                    radius: 0.0,
                    edge: FeatherEdge::Zero,
                },
                refine: None,
                contrast: 0.0,
                shift: 0.0,
            }],
            edge: None,
            invert: false,
            space: None,
        });
        let comp = comp("masked", vec![below, top]);
        rendered(&comp, &CompLibrary::empty(), None, Time::ZERO).unwrap()
    };
    let inside = square("below");
    let mut over_the_edge = inside.clone();
    let CompKind::Document(layer) = &mut over_the_edge.kind else {
        panic!("a square is a document layer");
    };
    layer.transform.offset = [10.0, 0.0];
    let (inside, over_the_edge) = (masked(inside), masked(over_the_edge));
    for x in 0..16 {
        assert_eq!(px(&inside, x, 12), px(&over_the_edge, x, 12), "x {x}");
    }
}

#[test]
fn a_nested_comp_renders_over_the_layers_below() {
    let mut library = CompLibrary::empty();
    library
        .add(comp("inner", vec![solid("green", GREEN)]))
        .unwrap();
    let nested = layer("nested", CompKind::CompRef("inner".into()));
    let outer = comp("outer", vec![solid("backdrop", RED), nested]);
    let image = rendered(&outer, &library, None, Time::ZERO).unwrap();
    for (got, want) in px(&image, 8, 8).iter().zip([0.0, 1.0, 0.0, 1.0]) {
        assert!((got - want).abs() < 1e-6, "{got}, want {want}");
    }
}

#[test]
fn a_comp_is_refused_by_the_field_to_change() {
    let parented = |name: &str, by: &str| {
        let mut l = layer(name, CompKind::Null);
        l.parent = Some(by.into());
        l
    };
    let mut perspective = solid("s", RED);
    let mut m = [0.0f32; 16];
    (m[0], m[5], m[10], m[15], m[3]) = (1.0, 1.0, 1.0, 1.0, 0.1);
    perspective.transform4 = Some(m);
    for (layers, field, says) in [
        (
            vec![parented("a", "b"), parented("b", "a"), solid("s", RED)],
            "graph",
            "a -> b -> a",
        ),
        (
            vec![solid("dup", RED), solid("dup", BLUE)],
            "layers[1].name",
            "dup",
        ),
        (vec![perspective], "layers[0].transform4", "perspective"),
    ] {
        let c = comp("main", layers);
        match rendered(&c, &CompLibrary::empty(), None, Time::ZERO) {
            Err(PixlError::InvalidRequest { field: got, detail }) => {
                assert_eq!(got, field);
                assert!(detail.contains(says), "{detail}");
            }
            other => panic!("{field}: {:?}", other.map(|_| "rendered")),
        }
    }
}

/// `matrix` sends `(x, y, z)` to `(5 − 3y, 2x + 7, z)` and its parent sends
/// that to `(x + y/2 + 10, y − 1, z + 2)`: `(1, 2, 3)` is at `(−1, 9, 3)`, then
/// at `(13.5, 8, 5)`.
#[test]
fn a_matrix_places_a_point_under_its_parent() {
    let stated = |columns: [[f64; 4]; 4]| {
        NodeKind::Matrix4(Matrix4 {
            matrix: std::array::from_fn(|i| columns[i / 4][i % 4]),
        })
    };
    let child = stated([
        [0.0, 2.0, 0.0, 0.0],
        [-3.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [5.0, 7.0, 0.0, 1.0],
    ]);
    let parent = stated([
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [10.0, -1.0, 2.0, 1.0],
    ]);
    let alone: (&[(&str, u128)], _) = (&[], [-1.0, 9.0, 3.0]);
    let under: (&[(&str, u128)], _) = (&[("parent", 1)], [13.5, 8.0, 5.0]);
    for (edges, want) in [alone, under] {
        let nodes = vec![
            graph::node(1, parent.clone(), &[]),
            graph::node(2, child.clone(), edges),
        ];
        let Value::Transform(m) = graph::value(nodes, 2).unwrap() else {
            panic!("no transform");
        };
        let got: [f64; 3] =
            std::array::from_fn(|r| m[r] + 2.0 * m[4 + r] + 3.0 * m[8 + r] + m[12 + r]);
        assert_eq!(got, want, "{edges:?}");
    }
}
