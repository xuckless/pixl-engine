//! On the CPU a chain of composites of paths is laid as one (`plan::folded`).
//! With every raster node an output as well none is folded: those nodes, made
//! one at a time, are the expected values.

use std::sync::Arc;

use pixl_engine::graph::nodes::comp::alpha_to_plane::AlphaToPlane;
use pixl_engine::graph::nodes::composite::Composite;
use pixl_engine::graph::nodes::document::path_literal::PathLiteral;
use pixl_engine::graph::nodes::document::vector_fill::VectorFill;
use pixl_engine::graph::nodes::document::vector_stroke::VectorStroke as StrokeNode;
use pixl_engine::graph::nodes::planes::plane_combine::PlaneCombine;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::nodes::text::glyph_outlines::GlyphOutlines;
use pixl_engine::graph::nodes::text::glyph_run::{GlyphRun, RunGlyph};
use pixl_engine::graph::{
    ColourState, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred, RenderReport,
    RenderRequest, RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::*;

#[path = "common/font.rs"]
mod font;

const W: u32 = 96;
const H: u32 = 80;
const FULL: Rect = Rect {
    x: 0,
    y: 0,
    width: W,
    height: H,
};
const ONE: Rational = Rational { num: 1, den: 1 };

/// A graph in the making: each node's uid is its place, from 1.
#[derive(Default)]
struct Made {
    nodes: Vec<Node>,
}

impl Made {
    fn add(&mut self, kind: NodeKind, inputs: &[(&str, u128)]) -> u128 {
        let uid = self.nodes.len() as u128 + 1;
        self.nodes.push(Node {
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
        });
        uid
    }

    fn solid(&mut self, rgb: [f32; 3], alpha: f32) -> u128 {
        let colour = ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        };
        let solid = Solid {
            rect: FULL,
            rgb,
            alpha,
            colour,
        };
        self.add(NodeKind::Solid(solid), &[])
    }

    fn path(&mut self, path: VectorPath) -> u128 {
        self.add(NodeKind::PathLiteral(PathLiteral { path }), &[])
    }

    fn fill(&mut self, geometry: u128, paint: VectorPaint) -> u128 {
        let fill = VectorFill {
            canvas: [W, H],
            paint,
        };
        self.add(NodeKind::VectorFill(fill), &[("geometry", geometry)])
    }

    fn stroke(&mut self, geometry: u128, stroke: VectorStroke) -> u128 {
        let stroke = StrokeNode {
            canvas: [W, H],
            stroke,
        };
        self.add(NodeKind::VectorStroke(stroke), &[("geometry", geometry)])
    }

    fn lay(&mut self, under: u128, over: u128, opacity: f32, mask: Option<u128>) -> u128 {
        let (mode, space) = (BlendMode::Normal, GradeSpace::LinearWorking);
        let lay = NodeKind::Composite(Composite {
            blend: Blend { mode, space },
            opacity,
        });
        let mut inputs = vec![("under", under), ("over", over)];
        inputs.extend(mask.map(|m| ("mask", m)));
        self.add(lay, &inputs)
    }

    fn matte(&mut self, image: u128) -> u128 {
        let matte = NodeKind::AlphaToPlane(AlphaToPlane {});
        self.add(matte, &[("image", image)])
    }

    fn graph(&self, out: u128, every: bool) -> Graph {
        let raster = |n: &Node| {
            !matches!(
                &*n.kind,
                NodeKind::PathLiteral(_) | NodeKind::GlyphRun(_) | NodeKind::GlyphOutlines(_)
            )
        };
        let mut outputs = vec![Output {
            name: "out".into(),
            from: Uid(out),
        }];
        outputs.extend(
            self.nodes
                .iter()
                .filter(|n| every && raster(n))
                .map(|n| Output {
                    name: n.uid.to_string(),
                    from: n.uid,
                }),
        );
        Graph {
            nodes: self.nodes.clone(),
            outputs,
        }
    }
}

/// A square of side `s` from `(x, y)`, its handles `bulge` off each anchor.
fn square(x: f32, y: f32, s: f32, bulge: f32) -> VectorPath {
    let knots = [[x, y], [x + s, y], [x + s, y + s], [x, y + s]].map(|[x, y]| Knot {
        anchor: [x, y],
        in_ctrl: [x - bulge, y + bulge],
        out_ctrl: [x + bulge, y - bulge],
    });
    VectorPath {
        subpaths: vec![Subpath {
            closed: true,
            knots: knots.to_vec(),
            op: PathOp::Combine,
        }],
        fill_rule: FillRule::NonZero,
        inverted: false,
    }
}

fn gradient() -> VectorPaint {
    VectorPaint::LinearGradient {
        stops: vec![
            GradientStopPaint {
                position: 0.0,
                colour: [0.9, 0.2, 0.05],
            },
            GradientStopPaint {
                position: 1.0,
                colour: [0.05, 0.1, 0.7],
            },
        ],
        start: [0.0, 0.0],
        end: [90.0, 70.0],
    }
}

fn pen(paint: VectorPaint) -> VectorStroke {
    VectorStroke {
        width: 4.5,
        paint,
        opacity: 0.8,
        align: StrokeAlign::Centre,
        cap: LineCap::Round,
        join: LineJoin::Round,
        miter_limit: 4.0,
        dashes: vec![2.0, 1.0],
        dash_offset: 0.25,
        width_profile: None,
    }
}

/// Fills, strokes, text, opacities and clips over a ground of `alpha`, or
/// over nothing but the first path.
fn drawing(alpha: f32) -> (Made, u128) {
    let mut m = Made::default();
    let mut top = m.solid([0.2, 0.3, 0.4], alpha);
    let a = m.path(square(6.3, 5.7, 40.2, 3.0));
    let b = m.path(square(30.5, 20.25, 45.0, 8.0));
    let mut hole = square(8.0, 8.0, 70.0, 6.0);
    hole.inverted = true;
    let hole = m.path(hole);
    let off = m.path(square(300.0, 300.0, 20.0, 0.0));

    let over = m.fill(a, VectorPaint::Solid([0.8, 0.3, 0.1]));
    top = m.lay(top, over, 0.75, None);
    let over = m.stroke(a, pen(VectorPaint::Solid([0.1, 0.9, 0.4])));
    top = m.lay(top, over, 1.0, None);
    let over = m.fill(b, gradient());
    top = m.lay(top, over, 0.6, None);
    let over = m.fill(hole, VectorPaint::Solid([0.2, 0.2, 0.6]));
    top = m.lay(top, over, 0.25, None);
    let over = m.fill(off, VectorPaint::Solid([1.0; 3]));
    top = m.lay(top, over, 1.0, None);

    // A clip laid on nothing first, and one crossed with a stroke's.
    let clear = m.solid([0.0; 3], 0.0);
    let shape = m.fill(b, VectorPaint::Solid([1.0; 3]));
    let shape = m.lay(clear, shape, 1.0, None);
    let clip = m.matte(shape);
    let band = m.stroke(b, pen(gradient()));
    let band = m.matte(band);
    let crossed = m.add(
        NodeKind::PlaneCombine(PlaneCombine {
            mode: MaskMode::Intersect,
        }),
        &[("base", clip), ("layer", band)],
    );
    for (mask, opacity) in [(clip, 1.0), (crossed, 0.9), (clip, 0.4)] {
        let over = m.fill(a, gradient());
        top = m.lay(top, over, opacity, Some(mask));
    }

    let glyphs = [(1, 4.3), (2, 35.6), (1, 67.1)].map(|(glyph_id, x)| RunGlyph {
        font: "made".into(),
        glyph_id,
        origin: [x, 60.4],
        size_px: 24.0,
        rotation_radians: 0.0,
    });
    let run = m.add(
        NodeKind::GlyphRun(GlyphRun {
            glyphs: glyphs.to_vec(),
        }),
        &[],
    );
    let outlines = m.add(
        NodeKind::GlyphOutlines(GlyphOutlines {}),
        &[("glyphs", run)],
    );
    let over = m.fill(outlines, VectorPaint::Solid([0.6, 0.3, 0.1]));
    top = m.lay(top, over, 1.0, None);
    (m, top)
}

fn rendered(
    graph: Graph,
    roi: Rect,
    scale: Rational,
    threads: u32,
) -> Result<RenderReport, PixlError> {
    let mut resources = Resources::empty();
    let font =
        FontData::parse(font::colour_font(), FontFormat::OpenType, 0).expect("the made font");
    resources.fonts.insert("made".into(), Arc::new(font));
    let outputs = graph.outputs.iter().map(|o| o.name.clone()).collect();
    render(RenderRequest {
        graph: Arc::new(graph),
        outputs,
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: Some(roi),
        scale,
        placement: Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
}

/// The first output's colour and alpha as bits.
fn bits(graph: Graph, roi: Rect, scale: Rational, threads: u32) -> (Vec<u32>, Vec<u32>, usize) {
    let report = rendered(graph, roi, scale, threads).expect("renders");
    let folded = report
        .nodes
        .iter()
        .filter(|n| n.detail.as_deref() == Some("drawn with its reader"))
        .count();
    let Value::Image(img) = &report.outputs[0].1 else {
        panic!("an image");
    };
    let bits = |p: &[f32]| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let alpha = img.alpha.as_ref().expect("an alpha plane");
    (
        bits(img.rgb.cpu().expect("colour")),
        bits(alpha.cpu().expect("alpha")),
        folded,
    )
}

#[test]
fn a_folded_chain_is_its_nodes_one_at_a_time() {
    let whole = |n| Rect::new(0, 0, W / n, H / n);
    // The scale's denominator, the region, and the threads.
    let renders = [
        (1, whole(1), 1),
        (1, whole(1), 7),
        (1, Rect::new(13, 27, 41, 39), 7),
        (2, whole(2), 7),
        (2, Rect::new(5, 13, 21, 22), 1),
    ];
    for alpha in [0.0, 0.5, 1.0] {
        let (m, top) = drawing(alpha);
        for (den, roi, threads) in renders {
            let scale = Rational { num: 1, den };
            let (rgb, cover, made) = bits(m.graph(top, true), roi, scale, 1);
            let (got_rgb, got_cover, folded) = bits(m.graph(top, false), roi, scale, threads);
            let case = format!("ground {alpha} 1/{den} {roi:?} {threads} threads");
            assert_eq!(made, 0, "{case}");
            assert!(folded > 0, "{case}");
            assert!(got_rgb == rgb && got_cover == cover, "{case}");
        }
    }
}

#[test]
fn two_thousand_layers_are_laid() {
    let mut m = Made::default();
    let mut top = m.solid([0.0; 3], 0.0);
    for k in 0..2000u32 {
        let (x, y) = ((k * 7 % 90) as f32, (k * 11 % 74) as f32);
        let path = m.path(square(x, y, 5.0, 0.5));
        let over = m.fill(path, VectorPaint::Solid([0.5, 0.25, 0.125]));
        top = m.lay(top, over, 0.5, None);
    }
    let (_, cover, folded) = bits(m.graph(top, false), FULL, ONE, 7);
    assert!(folded >= 2000);
    assert!(cover.iter().any(|&a| a != 0));
}

#[test]
fn a_sample_that_is_no_number_names_its_composite() {
    let mut m = Made::default();
    // Source-over at 0.5 of the largest number on itself, under an alpha of
    // 0.75 + 2⁻²⁴: the alpha made rounds down to 0.875, the colour's sum does
    // not, and their quotient is 2¹²⁸.
    let alpha = f32::from_bits(0.75f32.to_bits() + 1);
    let ground = m.solid([f32::MAX; 3], alpha);
    let path = m.path(square(10.0, 10.0, 40.0, 0.0));
    let over = m.fill(path, VectorPaint::Solid([f32::MAX; 3]));
    let first = m.lay(ground, over, 0.5, None);
    let path = m.path(square(60.0, 10.0, 20.0, 0.0));
    let over = m.fill(path, VectorPaint::Solid([0.5; 3]));
    let top = m.lay(first, over, 1.0, None);
    for every in [true, false] {
        match rendered(m.graph(top, every), FULL, ONE, 3) {
            Err(PixlError::Invariant { stage, .. }) => {
                assert_eq!(stage, format!("nodes[{}]", Uid(first)), "every {every}");
            }
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("an infinity is rendered"),
        }
    }
}
