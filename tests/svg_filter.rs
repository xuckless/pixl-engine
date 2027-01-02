//! `SvgFilter`'s passes against the Gaussian worked out here, and a region
//! render against the full one.

use pixl_engine::graph::nodes::effects::svg_filter::{
    EdgeMode, FilterBlend, FilterIn, FilterOp, FilterOperator, FilterSpace, FilterStep, Morphology,
    SvgFilter, TransferFunction,
};
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    ColourState, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred, RenderRequest,
    RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{Rational, Threads, Time};

const W: u32 = 40;
const H: u32 = 32;
const REGION: [f32; 4] = [0.0, 0.0, W as f32, H as f32];
const FULL: Rect = Rect {
    x: 0,
    y: 0,
    width: W,
    height: H,
};
/// The source: an orange rectangle at alpha 0.8, clear around it.
const INK: Rect = Rect {
    x: 11,
    y: 9,
    width: 14,
    height: 10,
};
const ALPHA: f32 = 0.8;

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

/// The filter's picture on `roi`: its colour and alpha.
fn drawn(steps: Vec<FilterStep>, roi: Rect, threads: u32) -> (Vec<f32>, Vec<f32>) {
    let source = Solid {
        rect: INK,
        rgb: [0.9, 0.4, 0.1],
        alpha: ALPHA,
        colour: ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        },
    };
    let filter = SvgFilter {
        region: REGION,
        steps,
    };
    let report = render(RenderRequest {
        graph: Graph {
            nodes: vec![
                node(1, NodeKind::Solid(source), &[]),
                node(2, NodeKind::SvgFilter(filter), &[("source", 1)]),
            ],
            outputs: vec![Output {
                name: "out".into(),
                from: Uid(2),
            }],
        }
        .into(),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: Some(roi),
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources::empty(),
    })
    .expect("renders");
    let Value::Image(img) = &report.outputs[0].1 else {
        panic!("an image");
    };
    assert_eq!(img.rect, roi);
    (
        img.rgb.cpu().expect("on the host").to_vec(),
        img.alpha
            .as_ref()
            .expect("an alpha")
            .cpu()
            .expect("on the host")
            .to_vec(),
    )
}

fn step(op: FilterOp) -> FilterStep {
    FilterStep {
        rect: REGION,
        space: FilterSpace::LinearRgb,
        op,
    }
}

/// `exp(−j²/2σ²)` for `|j| ≤ ⌈3σ⌉`, normalised, along `len` samples `stride`
/// apart, read past the ends as `edge` says.
fn gauss(line: &[f32], stride: usize, len: i64, at: i64, sigma: f64, edge: EdgeMode) -> f32 {
    let k = ((3.0 * sigma).ceil() as i64).max(1);
    let weight = |j: i64| (-((j * j) as f64) / (2.0 * sigma * sigma)).exp();
    let total: f64 = (-k..=k).map(weight).sum();
    let mut sum = 0.0f64;
    for j in -k..=k {
        let v = at + j;
        let v = match edge {
            EdgeMode::Duplicate => Some(v.clamp(0, len - 1)),
            EdgeMode::Wrap => Some(v.rem_euclid(len)),
            EdgeMode::None => (0..len).contains(&v).then_some(v),
        };
        if let Some(v) = v {
            sum += weight(j) / total * f64::from(line[v as usize * stride]);
        }
    }
    sum as f32
}

/// The blur's alpha is the source's, convolved along x then y, whatever is
/// clear of it and wherever its taps fall.
#[test]
fn a_blur_is_the_gaussian_along_each_axis() {
    let (w, h) = (W as usize, H as usize);
    let source: Vec<f32> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let inside = (INK.x..INK.right()).contains(&x) && (INK.y..INK.bottom()).contains(&y);
            if inside { ALPHA } else { 0.0 }
        })
        .collect();
    for edge in [EdgeMode::None, EdgeMode::Duplicate, EdgeMode::Wrap] {
        for sigma in [[1.5f32, 2.5], [9.0, 0.0], [0.0, 4.0]] {
            let mut want = source.clone();
            if sigma[0] > 0.0 {
                let from = want.clone();
                for (i, v) in want.iter_mut().enumerate() {
                    let line = &from[i / w * w..];
                    *v = gauss(line, 1, w as i64, (i % w) as i64, f64::from(sigma[0]), edge);
                }
            }
            if sigma[1] > 0.0 {
                let from = want.clone();
                for (i, v) in want.iter_mut().enumerate() {
                    let line = &from[i % w..];
                    *v = gauss(line, w, h as i64, (i / w) as i64, f64::from(sigma[1]), edge);
                }
            }
            let blur = step(FilterOp::Blur {
                input: FilterIn::Source,
                sigma,
                edge,
            });
            let (_, alpha) = drawn(vec![blur], FULL, 3);
            for (i, (got, want)) in alpha.iter().zip(&want).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "{edge:?} {sigma:?} at {i}");
            }
        }
    }
}

/// Every primitive that reads its input at another place, and the ones that
/// read it where they are.
fn chain(edge: EdgeMode) -> Vec<FilterStep> {
    let blur = |input, sigma| FilterOp::Blur { input, sigma, edge };
    let mut steps = vec![
        step(blur(FilterIn::SourceAlpha, [2.0, 1.0])),
        step(FilterOp::Offset {
            input: FilterIn::Step(0),
            by: [3.25, -2.5],
        }),
        step(FilterOp::Flood {
            colour: [0.1, 0.2, 0.6, 0.7],
        }),
        step(FilterOp::Composite {
            input: FilterIn::Step(2),
            under: FilterIn::Step(1),
            operator: FilterOperator::In,
        }),
        step(FilterOp::Merge {
            inputs: vec![FilterIn::Step(3), FilterIn::Source],
        }),
        step(FilterOp::ColourMatrix {
            input: FilterIn::Step(4),
            matrix: [
                0.5, 0.3, 0.1, 0.0, 0.05, 0.1, 0.7, 0.1, 0.0, 0.0, 0.2, 0.1, 0.6, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.9, 0.0,
            ],
        }),
        step(FilterOp::Transfer {
            input: FilterIn::Step(5),
            functions: [
                TransferFunction::Gamma {
                    amplitude: 1.0,
                    exponent: 2.0,
                    offset: 0.0,
                },
                TransferFunction::Table(vec![0.0, 0.7, 1.0]),
                TransferFunction::Discrete(vec![0.1, 0.5, 0.9]),
                TransferFunction::Identity,
            ],
        }),
        step(FilterOp::Blend {
            input: FilterIn::Step(6),
            under: FilterIn::Source,
            mode: FilterBlend::Multiply,
        }),
        step(FilterOp::Morphology {
            input: FilterIn::Step(7),
            operator: Morphology::Dilate,
            radius: [1.0, 2.0],
        }),
        step(FilterOp::Tile {
            input: FilterIn::Step(8),
        }),
        step(blur(FilterIn::Step(9), [1.0, 1.5])),
    ];
    // In sRGB codes, and one step's rectangle inside the region.
    steps[5].space = FilterSpace::Srgb;
    steps[1].rect = [4.0, 3.0, 30.0, 25.0];
    steps[8].rect = [6.0, 5.0, 24.0, 20.0];
    steps
}

#[test]
fn a_region_is_the_full_render_cut_at_any_thread_count() {
    for edge in [EdgeMode::None, EdgeMode::Duplicate, EdgeMode::Wrap] {
        for len in [2, 5, 8, 11] {
            let steps = chain(edge)[..len].to_vec();
            let (rgb, alpha) = drawn(steps.clone(), FULL, 1);
            assert_eq!(
                (rgb.clone(), alpha.clone()),
                drawn(steps.clone(), FULL, 7),
                "{edge:?} {len} on 7 threads"
            );
            for roi in [Rect::new(13, 11, 9, 7), Rect::new(0, 27, 40, 5)] {
                let (part_rgb, part_alpha) = drawn(steps.clone(), roi, 2);
                for (i, a) in part_alpha.iter().enumerate() {
                    let x = roi.x as usize + i % roi.width as usize;
                    let y = roi.y as usize + i / roi.width as usize;
                    let at = y * W as usize + x;
                    assert_eq!(a.to_bits(), alpha[at].to_bits(), "{edge:?} {len} {x},{y}");
                    assert_eq!(
                        part_rgb[3 * i..3 * i + 3],
                        rgb[3 * at..3 * at + 3],
                        "{edge:?} {len} {x},{y}"
                    );
                }
            }
        }
    }
}

/// An offset by whole pixels is the source moved, clear where nothing came
/// from, on a region of it too.
#[test]
fn a_whole_offset_moves_the_rows() {
    for by in [[3.0f32, -2.0], [-7.0, 5.0], [100.0, 0.0]] {
        let offset = step(FilterOp::Offset {
            input: FilterIn::Source,
            by,
        });
        for roi in [FULL, Rect::new(9, 4, 13, 17)] {
            let (_, alpha) = drawn(vec![offset.clone()], roi, 3);
            for (i, a) in alpha.iter().enumerate() {
                let x = roi.x + (i % roi.width as usize) as i64 - by[0] as i64;
                let y = roi.y + (i / roi.width as usize) as i64 - by[1] as i64;
                let inside =
                    (INK.x..INK.right()).contains(&x) && (INK.y..INK.bottom()).contains(&y);
                let want = if inside { ALPHA } else { 0.0 };
                assert_eq!(a.to_bits(), want.to_bits(), "{by:?} {roi:?} at {i}");
            }
        }
    }
}
