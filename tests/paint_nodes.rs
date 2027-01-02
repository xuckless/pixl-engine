//! Brush-stroke nodes (`PaintStrokes`, `Smudge`, `Mixer`) under a region
//! render: the ROI render is the full render cut, bit for bit, for every
//! node — including a pickup stroke that starts outside the ROI (its
//! out-of-ROI segments evolve the pickup it lays down inside), an
//! off-canvas dab clamped to the edge pixel, the `Square`/`Flat` tips
//! clipped at the ROI edge, non-identity dynamics, and at any thread
//! count. The backdrop is a gradient fill, so a pickup sample taken at
//! the wrong place is a wrong colour, not a silent pass.

use std::sync::Arc;

use pixl_engine::graph::live::{LiveBrush, LiveDevice, LiveStroke};
use pixl_engine::graph::nodes::document::erase_strokes::EraseStrokes;
use pixl_engine::graph::nodes::document::linear_gradient_fill::LinearGradientFill;
use pixl_engine::graph::nodes::document::mixer::Mixer;
use pixl_engine::graph::nodes::document::paint_strokes::PaintStrokes;
use pixl_engine::graph::nodes::document::pattern_paint::PatternPaint;
use pixl_engine::graph::nodes::document::smudge::Smudge;
use pixl_engine::graph::render::{
    Placement as GraphPlacement, RenderReport, RenderRequest, RenderSpan, Resources, render,
};
use pixl_engine::graph::{
    Graph, ImageValue, Input, Node, NodeKind, Output, Rect, RenderCache, Uid, Value, copy_overlap,
};
use pixl_engine::{
    BrushStroke, BrushStrokes, Dab, GradientStopPaint, PaintDynamics, PaintTip, Pen, Threads, *,
};

const W: u32 = 64;
const H: u32 = 48;
const BACKDROP: Uid = Uid(1);
const PAINT: Uid = Uid(2);
/// The region most rows render: interior, away from every canvas edge.
const ROI: Rect = Rect {
    x: 32,
    y: 12,
    width: 24,
    height: 24,
};

fn dab(px: f64, py: f64, radius_px: f64) -> Dab {
    Dab {
        x: (px / f64::from(W)) as f32,
        y: (py / f64::from(H)) as f32,
        radius: (radius_px / f64::from(H.min(W))) as f32,
        pressure: 1.0,
    }
}

fn stroke(points: &[(f64, f64)], radius_px: f64) -> BrushStroke {
    BrushStroke {
        dabs: points.iter().map(|&(x, y)| dab(x, y, radius_px)).collect(),
        softness: 0.3,
        flow: 0.8,
    }
}

fn hard(points: &[(f64, f64)], radius_px: f64) -> BrushStroke {
    BrushStroke {
        softness: 0.0,
        ..stroke(points, radius_px)
    }
}

/// A wide grey ramp.
fn tip_png() -> Vec<u8> {
    let samples: Vec<u8> = (0..12 * 8).map(|i| (i % 12) * 20).collect();
    let mut bytes = Vec::new();
    let mut e = png::Encoder::new(&mut bytes, 12, 8);
    e.set_color(png::ColorType::Grayscale);
    e.set_depth(png::BitDepth::Eight);
    let mut writer = e.write_header().unwrap();
    writer.write_image_data(&samples).unwrap();
    writer.finish().unwrap();
    bytes
}

fn pen_states(n: usize) -> Vec<PenState> {
    (0..n)
        .map(|k| PenState {
            tilt_degrees: 20.0 * k as f32,
            azimuth_degrees: 35.0 * k as f32,
            rotation_degrees: 0.0,
            speed: 0.5 * k as f32,
        })
        .collect()
}

const RESPONSE: PenResponse = PenResponse {
    turn: TipTurn::Travel,
    tilt_size: 0.5,
    tilt_opacity: -0.3,
    speed_size: -0.2,
    speed_opacity: 0.1,
    full_speed: 2.0,
};

const IDENTITY: PaintDynamics = PaintDynamics {
    seed: 7,
    size_jitter: 0.0,
    opacity_jitter: 0.0,
    scatter: 0.0,
};

enum Kind {
    Paint {
        tip: PaintTip,
        dynamics: PaintDynamics,
        pen: Pen,
    },
    Erase {
        opacity: f32,
    },
    Smudge {
        strength: f32,
    },
    Mixer {
        colour: [f32; 3],
        strength: f32,
    },
}

struct Case {
    name: &'static str,
    kind: Kind,
    strokes: BrushStrokes,
    roi: Rect,
    /// The ROI holds painted pixels in the full render (the row bites).
    painted: bool,
}

fn backdrop_node() -> Node {
    Node {
        uid: BACKDROP,
        name: "backdrop".into(),
        kind: NodeKind::LinearGradientFill(LinearGradientFill {
            canvas: [W, H],
            stops: vec![
                GradientStopPaint {
                    position: 0.0,
                    colour: [1.0, 0.0, 0.0],
                },
                GradientStopPaint {
                    position: 1.0,
                    colour: [0.0, 0.0, 1.0],
                },
            ],
            start: [0.0, 0.0],
            end: [f64::from(W) as f32, 0.0],
        })
        .into(),
        curves: Vec::new(),
        inputs: Vec::new(),
    }
}

fn graph(case: &Case) -> Graph {
    let (kind, inputs) = match &case.kind {
        Kind::Paint { tip, dynamics, pen } => (
            NodeKind::PaintStrokes(PaintStrokes {
                canvas: [W, H],
                colour: [0.2, 0.5, 0.8],
                strokes: case.strokes.clone(),
                pen: pen.clone(),
                dynamics: *dynamics,
                tip: tip.clone(),
            }),
            Vec::new(),
        ),
        Kind::Erase { opacity } => (
            NodeKind::EraseStrokes(EraseStrokes {
                canvas: [W, H],
                strokes: case.strokes.clone(),
                opacity: *opacity,
            }),
            vec![Input {
                port: "backdrop".into(),
                from: BACKDROP,
            }],
        ),
        Kind::Smudge { strength } => (
            NodeKind::Smudge(Smudge {
                canvas: [W, H],
                strokes: case.strokes.clone(),
                strength: *strength,
            }),
            vec![Input {
                port: "backdrop".into(),
                from: BACKDROP,
            }],
        ),
        Kind::Mixer { colour, strength } => (
            NodeKind::Mixer(Mixer {
                canvas: [W, H],
                colour: *colour,
                strokes: case.strokes.clone(),
                mix_strength: *strength,
            }),
            vec![Input {
                port: "backdrop".into(),
                from: BACKDROP,
            }],
        ),
    };
    let mut nodes = Vec::new();
    if !matches!(case.kind, Kind::Paint { .. }) {
        nodes.push(backdrop_node());
    }
    nodes.push(Node {
        uid: PAINT,
        name: "paint".into(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs,
    });
    Graph {
        nodes,
        outputs: vec![Output {
            name: "image".into(),
            from: PAINT,
        }],
    }
}

fn try_render(g: &Graph, roi: Option<Rect>, threads: Threads) -> Result<RenderReport, PixlError> {
    render(RenderRequest {
        graph: g.clone().into(),
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: GraphPlacement::Cpu,
        threads,
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources::empty(),
    })
}

fn render_graph(g: &Graph, roi: Option<Rect>, threads: Threads) -> RenderReport {
    try_render(g, roi, threads).unwrap_or_else(|e| panic!("{e:?}"))
}

fn image_of(report: &RenderReport) -> ImageValue {
    match report
        .outputs
        .iter()
        .find(|(n, _)| n == "image")
        .map(|(_, v)| v)
    {
        Some(Value::Image(img)) => (**img).clone(),
        other => panic!("no image output: {other:?}"),
    }
}

fn alpha_of(img: &ImageValue) -> Vec<f32> {
    match &img.alpha {
        Some(a) => a.cpu().unwrap().to_vec(),
        None => vec![1.0; img.rect.pixels()],
    }
}

/// `part` is `full` cut at `part.rect`, bit for bit (colour and alpha).
fn assert_cut(full: &ImageValue, part: &ImageValue, what: &str) {
    let (fr, pr) = (&full.rect, &part.rect);
    let ch = full.channels as usize;
    let fd = full.rgb.cpu().unwrap();
    let pd = part.rgb.cpu().unwrap();
    let (fa, pa) = (alpha_of(full), alpha_of(part));
    for yy in 0..pr.height as i64 {
        for xx in 0..pr.width as i64 {
            let fi = (((pr.y - fr.y + yy) * fr.width as i64 + (pr.x - fr.x + xx)) as usize) * ch;
            let pi = ((yy * pr.width as i64 + xx) as usize) * ch;
            for k in 0..ch {
                assert_eq!(
                    fd[fi + k].to_bits(),
                    pd[pi + k].to_bits(),
                    "{what}: rgb at {xx},{yy}"
                );
            }
            let (fk, pk) = (fi / ch, pi / ch);
            assert_eq!(
                fa[fk].to_bits(),
                pa[pk].to_bits(),
                "{what}: alpha at {xx},{yy}"
            );
        }
    }
}

fn assert_same(a: &ImageValue, b: &ImageValue, what: &str) {
    assert_eq!(a.rect, b.rect, "{what}");
    assert_cut(a, b, what);
}

fn node_rect(report: &RenderReport, uid: Uid) -> Option<Rect> {
    report
        .nodes
        .iter()
        .find(|n| n.uid == uid)
        .and_then(|n| n.rect)
}

fn cases() -> Vec<Case> {
    let scattered: Vec<(f64, f64)> = (0..10).map(|i| (31.0, 6.0 + 4.0 * f64::from(i))).collect();
    vec![
        Case {
            name: "paint round, strokes overlapping across the ROI edge",
            kind: Kind::Paint {
                tip: PaintTip::Round,
                dynamics: IDENTITY,
                pen: Pen::Unstated,
            },
            strokes: BrushStrokes {
                strokes: vec![
                    stroke(&[(30.0, 20.0), (58.0, 20.0)], 5.0),
                    stroke(&[(44.0, 8.0), (44.0, 40.0)], 4.0),
                ],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            name: "paint square tip clipped at the ROI edge",
            kind: Kind::Paint {
                tip: PaintTip::Square { angle_degrees: 0.0 },
                dynamics: IDENTITY,
                pen: Pen::Unstated,
            },
            strokes: BrushStrokes {
                strokes: vec![stroke(&[(28.0, 24.0), (60.0, 24.0)], 5.0)],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            name: "paint flat tip inside the ROI",
            kind: Kind::Paint {
                tip: PaintTip::Flat {
                    angle_degrees: 90.0,
                },
                dynamics: IDENTITY,
                pen: Pen::Unstated,
            },
            strokes: BrushStrokes {
                strokes: vec![stroke(&[(40.0, 10.0), (40.0, 44.0)], 6.0)],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            name: "paint dynamics scatter at the ROI edge",
            kind: Kind::Paint {
                tip: PaintTip::Round,
                dynamics: PaintDynamics {
                    seed: 3,
                    size_jitter: 0.5,
                    opacity_jitter: 0.5,
                    scatter: 0.25,
                },
                pen: Pen::Unstated,
            },
            strokes: BrushStrokes {
                strokes: vec![stroke(&scattered, 4.0)],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            name: "paint stroke disjoint from the ROI",
            kind: Kind::Paint {
                tip: PaintTip::Round,
                dynamics: IDENTITY,
                pen: Pen::Unstated,
            },
            strokes: BrushStrokes {
                strokes: vec![stroke(&[(4.0, 4.0), (10.0, 8.0)], 3.0)],
            },
            roi: ROI,
            painted: false,
        },
        Case {
            name: "smudge overlapping strokes across the ROI edge",
            kind: Kind::Smudge { strength: 0.6 },
            strokes: BrushStrokes {
                strokes: vec![
                    stroke(&[(30.0, 20.0), (58.0, 20.0)], 5.0),
                    stroke(&[(44.0, 8.0), (44.0, 40.0)], 4.0),
                ],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            // The first dabs sample the backdrop left of the ROI and
            // evolve the pickup before any segment paints inside it.
            name: "smudge stroke starting outside the ROI",
            kind: Kind::Smudge { strength: 0.7 },
            strokes: BrushStrokes {
                strokes: vec![stroke(
                    &[(4.0, 24.0), (20.0, 24.0), (40.0, 24.0), (56.0, 24.0)],
                    4.0,
                )],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            name: "mixer stroke starting outside the ROI",
            kind: Kind::Mixer {
                colour: [0.1, 0.9, 0.2],
                strength: 0.5,
            },
            strokes: BrushStrokes {
                strokes: vec![stroke(&[(60.0, 24.0), (48.0, 24.0), (36.0, 24.0)], 4.0)],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            // The off-canvas dab samples the clamped edge pixel (x = 0).
            name: "smudge off-canvas dab, edge-clamped pickup",
            kind: Kind::Smudge { strength: 0.8 },
            strokes: BrushStrokes {
                strokes: vec![stroke(&[(-16.0, 24.0), (16.0, 24.0), (44.0, 24.0)], 4.0)],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            name: "a grained bitmap tip turned, sized and pressed by the pen",
            kind: Kind::Paint {
                tip: PaintTip::Bitmap(BitmapTip {
                    source: RasterRef::PngBytes(tip_png()),
                    ink: TipInk::Dark,
                    angle_degrees: 15.0,
                    grain: Some(TipGrain {
                        source: RasterRef::PngBytes(tip_png()),
                        ink: TipInk::Light,
                        scale: 1.7,
                        depth: 0.6,
                    }),
                }),
                dynamics: PaintDynamics {
                    seed: 11,
                    size_jitter: 0.2,
                    opacity_jitter: 0.2,
                    scatter: 0.02,
                },
                pen: Pen::Stated {
                    states: vec![pen_states(3), pen_states(4)],
                    response: RESPONSE,
                },
            },
            strokes: BrushStrokes {
                strokes: vec![
                    hard(&[(20.0, 20.0), (40.0, 24.0), (50.0, 20.0)], 9.0),
                    hard(
                        &[(36.0, 6.0), (44.0, 18.0), (44.0, 30.0), (36.0, 40.0)],
                        8.0,
                    ),
                ],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            name: "a flat tip turning along the stroke",
            kind: Kind::Paint {
                tip: PaintTip::Flat {
                    angle_degrees: 90.0,
                },
                dynamics: IDENTITY,
                pen: Pen::Stated {
                    states: vec![pen_states(3)],
                    response: RESPONSE,
                },
            },
            strokes: BrushStrokes {
                strokes: vec![stroke(&[(24.0, 14.0), (48.0, 18.0), (40.0, 34.0)], 6.0)],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            name: "two erased strokes",
            kind: Kind::Erase { opacity: 0.7 },
            strokes: BrushStrokes {
                strokes: vec![
                    stroke(&[(30.0, 20.0), (58.0, 20.0)], 5.0),
                    stroke(&[(44.0, 8.0), (44.0, 40.0), (30.0, 30.0)], 4.0),
                ],
            },
            roi: ROI,
            painted: true,
        },
        Case {
            name: "mixer off-canvas dab above the canvas",
            kind: Kind::Mixer {
                colour: [0.9, 0.4, 0.1],
                strength: 0.4,
            },
            strokes: BrushStrokes {
                strokes: vec![stroke(&[(44.0, -12.0), (44.0, 20.0), (44.0, 44.0)], 4.0)],
            },
            roi: ROI,
            painted: true,
        },
    ]
}

#[test]
fn every_paint_node_roi_render_is_the_full_render_cut() {
    for case in cases() {
        let g = graph(&case);
        let full_report = render_graph(&g, None, Threads::Scoped(4));
        let roi_report = render_graph(&g, Some(case.roi), Threads::Scoped(4));
        assert!(
            roi_report.nodes.iter().all(|n| n.exact),
            "{}: a paint node reported exact: false",
            case.name
        );
        assert_eq!(
            node_rect(&roi_report, PAINT),
            Some(case.roi),
            "{}",
            case.name
        );
        let full = image_of(&full_report);
        let part = image_of(&roi_report);
        assert_eq!(part.rect, case.roi, "{}", case.name);
        assert_cut(&full, &part, case.name);
        if case.painted {
            assert!(
                alpha_of(&part).iter().any(|&a| a > 0.0),
                "{}: nothing painted in the ROI; the row does not bite",
                case.name
            );
        }
    }
}

/// Every case's last stroke drawn live, its dabs in groups of one and of two
/// and on one thread and on four: patching each dirty rectangle into the
/// picture gives the node's own, bit for bit, after every group.
#[test]
fn a_live_stroke_is_the_node_replayed() {
    for case in cases() {
        let mut earlier = case.strokes.clone();
        let last = earlier.strokes.pop().unwrap();
        let mut started = Case {
            name: case.name,
            kind: case.kind,
            strokes: earlier,
            roi: case.roi,
            painted: case.painted,
        };
        let mut pens = Vec::new();
        if let Kind::Paint {
            pen: Pen::Stated { states, .. },
            ..
        } = &mut started.kind
        {
            pens = states.pop().unwrap();
        }
        let backdrop = || {
            let g = Graph {
                nodes: vec![backdrop_node()],
                outputs: vec![Output {
                    name: "image".into(),
                    from: BACKDROP,
                }],
            };
            std::sync::Arc::new(image_of(&render_graph(&g, None, Threads::Scoped(1))))
        };
        let node = graph(&started).nodes.pop().unwrap().kind;
        let brush = match (*node).clone() {
            NodeKind::PaintStrokes(n) => LiveBrush::Paint(n),
            NodeKind::EraseStrokes(node) => LiveBrush::Erase {
                node,
                backdrop: backdrop(),
                mask: None,
            },
            NodeKind::Smudge(node) => LiveBrush::Smudge {
                node,
                backdrop: backdrop(),
            },
            NodeKind::Mixer(node) => LiveBrush::Mixer {
                node,
                backdrop: backdrop(),
            },
            other => panic!("{} is no brush", other.name()),
        };
        for (group, threads) in [(1, 1), (2, 4)] {
            let threads = Threads::Scoped(threads);
            let mut live = LiveStroke::begin(
                brush.clone(),
                last.softness,
                last.flow,
                &LiveDevice::Cpu,
                None,
                &threads,
            )
            .unwrap();
            let canvas = Rect::new(0, 0, W, H);
            let first = live.image(canvas, &threads).unwrap();
            let mut rgb = first.rgb.cpu().unwrap().to_vec();
            let mut alpha = alpha_of(&first);
            for from in (0..last.dabs.len()).step_by(group) {
                let to = (from + group).min(last.dabs.len());
                let update = live
                    .stamp(
                        &last.dabs[from..to],
                        pens.get(from..to).unwrap_or(&[]),
                        &threads,
                        None,
                    )
                    .unwrap();
                let (image, dirty) = (&update.image, update.dirty);
                copy_overlap(image.rgb.cpu().unwrap(), dirty, &mut rgb, canvas, 3);
                copy_overlap(&alpha_of(image), dirty, &mut alpha, canvas, 1);
                // What a full replay of the dabs so far makes.
                let mut so_far = graph(&started);
                let mut stroke = last.clone();
                stroke.dabs.truncate(to);
                match &mut *so_far.nodes.last_mut().unwrap().kind {
                    NodeKind::PaintStrokes(n) => {
                        n.strokes.strokes.push(stroke);
                        if let Pen::Stated { states, .. } = &mut n.pen {
                            states.push(pens[..to].to_vec());
                        }
                    }
                    NodeKind::EraseStrokes(n) => n.strokes.strokes.push(stroke),
                    NodeKind::Smudge(n) => n.strokes.strokes.push(stroke),
                    NodeKind::Mixer(n) => n.strokes.strokes.push(stroke),
                    other => panic!("{} is no brush", other.name()),
                }
                let replay = image_of(&render_graph(&so_far, None, Threads::Scoped(1)));
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let what = format!("{}: dab {to} in groups of {group}", case.name);
                assert_eq!(bits(&alpha), bits(&alpha_of(&replay)), "{what}: alpha");
                assert_eq!(
                    bits(&rgb),
                    bits(replay.rgb.cpu().unwrap()),
                    "{what}: colour"
                );
            }
            let finished = match live.finish() {
                NodeKind::PaintStrokes(n) => n.strokes,
                NodeKind::EraseStrokes(n) => n.strokes,
                NodeKind::Smudge(n) => n.strokes,
                NodeKind::Mixer(n) => n.strokes,
                other => panic!("{} is no brush", other.name()),
            };
            assert_eq!(finished, case.strokes, "{}", case.name);
        }
    }
}

#[test]
fn paint_nodes_are_thread_count_independent() {
    for case in cases() {
        let g = graph(&case);
        let one_full = image_of(&render_graph(&g, None, Threads::Scoped(1)));
        let eight_full = image_of(&render_graph(&g, None, Threads::Scoped(8)));
        assert_same(&one_full, &eight_full, &format!("{} (full)", case.name));
        let one_roi = image_of(&render_graph(&g, Some(case.roi), Threads::Scoped(1)));
        let eight_roi = image_of(&render_graph(&g, Some(case.roi), Threads::Scoped(8)));
        assert_same(&one_roi, &eight_roi, &format!("{} (roi)", case.name));
    }
}

/// The backdrop a pickup node reads is planned at the dabs' clamped
/// bilinear footprint — not the canvas, and not the ROI: dabs at x =
/// 8/20/56, y = 24 sample pixels x 7..57, y 23..25.
#[test]
fn the_pickup_backdrop_is_planned_at_the_dab_footprint() {
    let strokes = BrushStrokes {
        strokes: vec![stroke(&[(8.0, 24.0), (20.0, 24.0), (56.0, 24.0)], 4.0)],
    };
    let footprint = Rect::new(7, 23, 50, 2);
    for kind in [
        Kind::Smudge { strength: 0.5 },
        Kind::Mixer {
            colour: [0.3, 0.3, 0.3],
            strength: 0.5,
        },
    ] {
        let case = Case {
            name: "footprint",
            kind,
            strokes: strokes.clone(),
            roi: ROI,
            painted: true,
        };
        let g = graph(&case);
        for roi in [None, Some(ROI)] {
            let report = render_graph(&g, roi, Threads::Scoped(2));
            assert_eq!(
                node_rect(&report, BACKDROP),
                Some(footprint),
                "roi {roi:?}: the backdrop producer's rect is not the dab footprint"
            );
            assert!(
                report.nodes.iter().all(|n| n.exact),
                "roi {roi:?}: a pickup node reported exact: false"
            );
        }
    }
}

#[test]
fn brush_payloads_are_refused_by_field() {
    let paint = |tip: PaintTip, dynamics: PaintDynamics| Kind::Paint {
        tip,
        dynamics,
        pen: Pen::Unstated,
    };
    let jitter = |size_jitter, opacity_jitter, scatter| PaintDynamics {
        size_jitter,
        opacity_jitter,
        scatter,
        ..IDENTITY
    };
    for (kind, field) in [
        (
            paint(PaintTip::Round, jitter(1.5, 0.0, 0.0)),
            "dynamics.size_jitter",
        ),
        (
            paint(PaintTip::Round, jitter(0.0, f32::NAN, 0.0)),
            "dynamics.opacity_jitter",
        ),
        (
            paint(PaintTip::Round, jitter(0.0, 0.0, 0.6)),
            "dynamics.scatter",
        ),
        (
            paint(
                PaintTip::Flat {
                    angle_degrees: f32::INFINITY,
                },
                IDENTITY,
            ),
            "tip.angle_degrees",
        ),
        (Kind::Smudge { strength: 1.5 }, "strength"),
        (
            Kind::Mixer {
                colour: [0.0, 1.0, 0.0],
                strength: 1.5,
            },
            "mix_strength",
        ),
    ] {
        let case = Case {
            name: field,
            kind,
            strokes: BrushStrokes {
                strokes: vec![stroke(&[(32.0, 24.0)], 4.0)],
            },
            roi: ROI,
            painted: false,
        };
        let result = try_render(&graph(&case), None, Threads::Scoped(1));
        match result {
            Err(PixlError::InvalidRequest { field: f, .. }) => {
                assert!(f.ends_with(field), "{field}: {f}")
            }
            Err(other) => panic!("{field}: {other}"),
            Ok(_) => panic!("{field}: rendered"),
        }
    }
}

/// A tile or a tip read once and kept gives the bits a fresh read gives: with
/// no cache, a cold one, and a warm one under a node output made anew; a file
/// of other bytes is read as itself.
#[test]
fn a_kept_tile_or_tip_changes_no_sample() {
    let png = |side: u32, step: u8| {
        let samples: Vec<u8> = (0..side * side).map(|i| (i % 13) as u8 * step).collect();
        let mut bytes = Vec::new();
        let mut e = png::Encoder::new(&mut bytes, side, side);
        e.set_color(png::ColorType::Grayscale);
        e.set_depth(png::BitDepth::Eight);
        let mut writer = e.write_header().unwrap();
        writer.write_image_data(&samples).unwrap();
        writer.finish().unwrap();
        bytes
    };
    let strokes = || BrushStrokes {
        strokes: vec![stroke(&[(8.0, 8.0), (50.0, 36.0)], 9.0)],
    };
    // Each kind reads `file`; `other` changes its picture but not the reading.
    let tile = |file: Vec<u8>, other: f32| {
        NodeKind::PatternPaint(PatternPaint {
            canvas: [W, H],
            source: RasterRef::PngBytes(file),
            strokes: strokes(),
            scale: 1.0 + other,
        })
    };
    let tip = |file: Vec<u8>, other: f32| {
        let picture = |bytes: Vec<u8>| RasterRef::PngBytes(bytes);
        NodeKind::PaintStrokes(PaintStrokes {
            canvas: [W, H],
            colour: [0.2, 0.5, other],
            strokes: strokes(),
            pen: Pen::Unstated,
            dynamics: IDENTITY,
            tip: PaintTip::Bitmap(BitmapTip {
                source: picture(file.clone()),
                ink: TipInk::Light,
                angle_degrees: 0.0,
                turn: TipTurn::Fixed,
                grain: Some(TipGrain {
                    source: picture(file),
                    ink: TipInk::Dark,
                    scale: 2.0,
                    depth: 0.5,
                }),
            }),
        })
    };
    let run = |kind: NodeKind, cache: Option<&Arc<RenderCache>>, limits: Option<Limits>| {
        let paint = Node {
            uid: PAINT,
            name: "paint".into(),
            kind: kind.into(),
            curves: Vec::new(),
            inputs: Vec::new(),
        };
        let g = Graph {
            nodes: vec![paint],
            outputs: vec![Output {
                name: "image".into(),
                from: PAINT,
            }],
        };
        render(RenderRequest {
            graph: g.into(),
            outputs: vec!["image".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: GraphPlacement::Cpu,
            threads: Threads::Scoped(3),
            limits,
            cancel: None,
            cache: cache.cloned(),
            resources: Resources::empty(),
        })
    };
    type Make<'a> = &'a dyn Fn(Vec<u8>, f32) -> NodeKind;
    for (name, make) in [("tile", &tile as Make), ("tip", &tip as Make)] {
        let cache = RenderCache::new(1 << 24);
        let steps = [
            ("cold", png(64, 19), 0.0),
            ("warm", png(64, 19), 0.5),
            ("another file", png(64, 7), 0.5),
        ];
        for (step, file, other) in steps {
            let fresh = run(make(file.clone(), other), None, None).unwrap();
            let kept = run(make(file, other), Some(&cache), None).unwrap();
            assert_same(
                &image_of(&fresh),
                &image_of(&kept),
                &format!("{name}, {step}"),
            );
        }
        // A kept picture is held to the limits of the render that reads it.
        let tight = Some(Limits {
            max_pixels: 3500,
            max_side: 1000,
        });
        let node = make(png(64, 19), 0.25);
        let fresh = run(node.clone(), None, tight).unwrap_err();
        let kept = run(node, Some(&cache), tight).unwrap_err();
        assert_eq!(fresh, kept, "{name}");
    }
}
