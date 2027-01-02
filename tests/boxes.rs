//! `Boxes` against areas and Gaussians worked out here.

use std::f64::consts::PI;

use pixl_engine::graph::nodes::boxes::{Border, BoxShape, Boxes, Shadow};
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    ColourState, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred, RenderRequest,
    RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{PixlError, Rational, Threads, Time};

const W: u32 = 40;
const H: u32 = 70;
const FULL: Rect = Rect {
    x: 0,
    y: 0,
    width: W,
    height: H,
};
const ONE: Rational = Rational { num: 1, den: 1 };
const WHITE: [f32; 4] = [1.0; 4];

fn boxes(shapes: Vec<BoxShape>) -> Boxes {
    Boxes {
        width: W,
        height: H,
        boxes: shapes,
    }
}

fn filled(rect: [f64; 4], radii: [f64; 4]) -> BoxShape {
    BoxShape {
        rect,
        radii,
        fill: Some(WHITE),
        border: None,
        shadow: None,
    }
}

/// `node`'s picture on `roi`, over a solid of `under` where there is one.
fn drawn(
    node: Boxes,
    under: Option<([f32; 3], Referred)>,
    scale: Rational,
    roi: Rect,
    threads: u32,
) -> Result<(Vec<f32>, Vec<f32>), PixlError> {
    let mut nodes = Vec::new();
    let mut inputs = Vec::new();
    if let Some((rgb, referred)) = under {
        let colour = ColourState {
            headroom_nits: None,
            referred,
            unbounded: false,
        };
        nodes.push(Node {
            uid: Uid(1),
            name: String::new(),
            kind: NodeKind::Solid(Solid {
                rect: Rect::new(0, 0, node.width, node.height),
                rgb,
                alpha: 1.0,
                colour,
            })
            .into(),
            curves: Vec::new(),
            inputs: Vec::new(),
        });
        inputs.push(Input {
            port: "under".into(),
            from: Uid(1),
        });
    }
    nodes.push(Node {
        uid: Uid(2),
        name: String::new(),
        kind: NodeKind::Boxes(node).into(),
        curves: Vec::new(),
        inputs,
    });
    let report = render(RenderRequest {
        graph: Graph {
            nodes,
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
        scale,
        placement: Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources::empty(),
    })?;
    let Value::Image(image) = &report.outputs[0].1 else {
        panic!("an image");
    };
    let alpha = image.alpha.as_ref().expect("an alpha plane");
    Ok((
        image.rgb.cpu()?.to_vec(),
        alpha.cpu().expect("on the host").to_vec(),
    ))
}

/// The coverage of each pixel: the alpha of white layers drawn on clear.
fn coverage(shapes: Vec<BoxShape>) -> Vec<f32> {
    drawn(boxes(shapes), None, ONE, FULL, 2).expect("renders").1
}

/// Whether `(x, y)` lies in the box `[x0, y0, x1, y1]` whose corners, top left
/// then clockwise, are quarter ellipses.
fn inside(x: f64, y: f64, [x0, y0, x1, y1]: [f64; 4], radii: [[f64; 2]; 4]) -> bool {
    if x < x0 || x > x1 || y < y0 || y > y1 {
        return false;
    }
    let centres = [
        (x0 + radii[0][0], y0 + radii[0][1], -1.0, -1.0),
        (x1 - radii[1][0], y0 + radii[1][1], 1.0, -1.0),
        (x1 - radii[2][0], y1 - radii[2][1], 1.0, 1.0),
        (x0 + radii[3][0], y1 - radii[3][1], -1.0, 1.0),
    ];
    centres
        .iter()
        .zip(radii)
        .all(|(&(cx, cy, sx, sy), [rx, ry])| {
            let (u, v) = ((x - cx) * sx, (y - cy) * sy);
            u <= 0.0 || v <= 0.0 || (u / rx).powi(2) + (v / ry).powi(2) <= 1.0
        })
}

/// A 64 × 64 grid of points in each pixel. A monotone arc of the edge through a
/// pixel is sampled to within 1/64 of its area; a fill's pixel holds one such
/// arc (two straight edges make one), a border's two.
#[test]
fn coverage_is_the_area_of_the_pixel_inside() {
    let circles = |r: [f64; 4]| r.map(|r| [r; 2]);
    let cases = [
        (
            "unequal corners",
            [3.3, 2.6, 20.5, 17.2],
            [7.0, 2.5, 5.5, 0.0],
            None,
        ),
        (
            "a border of four widths",
            [5.25, 3.75, 22.0, 18.5],
            [9.0, 8.0, 7.0, 6.0],
            Some([1.5, 4.0, 2.25, 3.0]),
        ),
    ];
    for (name, rect, radii, widths) in cases {
        let mut shape = filled(rect, radii);
        let [x, y, w, h] = rect;
        let outer = [x, y, x + w, y + h];
        let inner = widths.map(|[t, r, b, l]: [f64; 4]| {
            let less = |v: f64| v.max(0.0);
            let [tl, tr, br, bl] = radii;
            shape.fill = None;
            shape.border = Some(Border {
                widths: [t, r, b, l],
                colour: WHITE,
            });
            (
                [outer[0] + l, outer[1] + t, outer[2] - r, outer[3] - b],
                [
                    [less(tl - l), less(tl - t)],
                    [less(tr - r), less(tr - t)],
                    [less(br - r), less(br - b)],
                    [less(bl - l), less(bl - b)],
                ],
            )
        });
        let got = coverage(vec![shape]);
        let bound = if widths.is_some() { 2.0 } else { 1.0 } / 64.0;
        for (k, &a) in got.iter().enumerate() {
            let (px, py) = ((k as u32 % W) as f64, (k as u32 / W) as f64);
            let mut hit = 0;
            for j in 0..64 {
                for i in 0..64 {
                    let (sx, sy) = (
                        px + (f64::from(i) + 0.5) / 64.0,
                        py + (f64::from(j) + 0.5) / 64.0,
                    );
                    let within = inside(sx, sy, outer, circles(radii))
                        && !inner.is_some_and(|(e, r)| inside(sx, sy, e, r));
                    hit += u32::from(within);
                }
            }
            let want = f64::from(hit) / 4096.0;
            assert!(
                (f64::from(a) - want).abs() <= bound,
                "{name} at ({px}, {py}): {a} != {want}"
            );
        }
    }
}

/// The coverages of a box sum to its area: `w h`, less `(1 − π/4) rx ry` at
/// each corner.
#[test]
fn coverage_sums_to_the_box_s_area() {
    let cut = |rx: f64, ry: f64| (1.0 - PI / 4.0) * rx * ry;
    let ring = |radius: f64| {
        let mut b = filled([4.2, 5.7, 24.0, 30.0], [radius; 4]);
        b.fill = None;
        b.border = Some(Border {
            widths: [2.0, 3.0, 4.0, 5.0],
            colour: WHITE,
        });
        b
    };
    let r = 9.0;
    let inner = (24.0 - 8.0) * (30.0 - 6.0)
        - cut(r - 5.0, r - 2.0)
        - cut(r - 3.0, r - 2.0)
        - cut(r - 3.0, r - 4.0)
        - cut(r - 5.0, r - 4.0);
    let cases = [
        (
            "a circle",
            filled([10.35, 7.8, 14.6, 14.6], [7.3; 4]),
            PI * 7.3 * 7.3,
        ),
        // Radii of 10 on a 20 × 8 box shrink by 8 / 20 to 4.
        (
            "radii that overlap",
            filled([1.5, 2.25, 20.0, 8.0], [10.0; 4]),
            160.0 - 4.0 * cut(4.0, 4.0),
        ),
        ("a border", ring(r), 720.0 - 4.0 * cut(r, r) - inner),
    ];
    for (name, shape, area) in cases {
        let got: f64 = coverage(vec![shape]).iter().map(|&a| f64::from(a)).sum();
        assert!((got - area).abs() < 1e-3, "{name}: {got} != {area}");
    }
}

#[test]
fn a_box_at_whole_pixels_is_exact() {
    let mut shape = filled([3.0, 4.0, 10.0, 6.0], [0.0; 4]);
    shape.fill = Some([1.0, 0.0, 0.0, 0.5]);
    let under = Some(([0.0, 1.0, 0.0], Referred::Display));
    let (rgb, alpha) = drawn(boxes(vec![shape]), under, ONE, FULL, 2).expect("renders");
    for (k, (&a, c)) in alpha.iter().zip(rgb.as_chunks::<3>().0).enumerate() {
        let (x, y) = (k as u32 % W, k as u32 / W);
        let within = (3..13).contains(&x) && (4..10).contains(&y);
        let want = if within {
            [0.5, 0.5, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        assert_eq!((a, &c[..]), (1.0, &want[..]), "({x}, {y})");
    }
}

#[test]
fn abutting_boxes_share_their_edge_pixels_whole() {
    let a = coverage(vec![filled([2.0, 3.0, 7.3, 5.0], [0.0; 4])]);
    let b = coverage(vec![filled([9.3, 3.0, 8.7, 5.0], [0.0; 4])]);
    for y in 3..8 {
        for x in 2..18 {
            let k = (y * W + x) as usize;
            assert!((a[k] + b[k] - 1.0).abs() < 1e-6, "({x}, {y})");
        }
    }
}

/// The Gaussian's mass in `[a, b]` round 0, by Simpson's rule.
fn mass(a: f64, b: f64, sigma: f64) -> f64 {
    const N: usize = 400;
    let density = |t: f64| (-0.5 * (t / sigma).powi(2)).exp() / (sigma * (2.0 * PI).sqrt());
    let step = (b - a) / N as f64;
    let sum: f64 = (0..=N)
        .map(|i| {
            let weight = match i {
                0 | N => 1.0,
                _ => [2.0, 4.0][i % 2],
            };
            weight * density(a + i as f64 * step)
        })
        .sum();
    sum * step / 3.0
}

#[test]
fn a_shadow_is_the_box_under_a_gaussian() {
    let sigma = 2.0;
    // The shadow lies 30 px from its box, clear of it.
    let cast = |radius: f64| {
        let mut b = filled([4.3, 4.6, 12.0, 10.0], [radius; 4]);
        b.fill = None;
        b.shadow = Some(Shadow {
            offset: [17.0, 25.0],
            sigma,
            spread: 0.0,
            colour: WHITE,
        });
        b
    };
    let [x0, y0, x1, y1] = [21.3, 29.6, 33.3, 39.6];
    let sharp = coverage(vec![cast(0.0)]);
    for (k, &a) in sharp.iter().enumerate() {
        let (cx, cy) = ((k as u32 % W) as f64 + 0.5, (k as u32 / W) as f64 + 0.5);
        let want = mass(x0 - cx, x1 - cx, sigma) * mass(y0 - cy, y1 - cy, sigma);
        assert!(
            (f64::from(a) - want).abs() < 1e-4,
            "({cx}, {cy}): {a} != {want}"
        );
    }
    // Rounded: the mass over the shape, cell by cell, at the corners, edges
    // and middle.
    let round = coverage(vec![cast(4.0)]);
    let pixels = [
        (21, 29),
        (23, 31),
        (27, 29),
        (21, 34),
        (27, 34),
        (32, 38),
        (35, 41),
    ];
    for (x, y) in pixels {
        let (cx, cy) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
        const CELL: f64 = 0.04;
        let mut want = 0.0;
        for j in 0..250 {
            let v = y0 + (f64::from(j) + 0.5) * CELL;
            for i in 0..300 {
                let u = x0 + (f64::from(i) + 0.5) * CELL;
                if inside(u, v, [x0, y0, x1, y1], [[4.0; 2]; 4]) {
                    let d2 = (u - cx).powi(2) + (v - cy).powi(2);
                    want += (-d2 / (2.0 * sigma * sigma)).exp();
                }
            }
        }
        want *= CELL * CELL / (2.0 * PI * sigma * sigma);
        let a = f64::from(round[(y * W + x) as usize]);
        assert!((a - want).abs() < 0.01, "({x}, {y}): {a} != {want}");
    }
}

/// A page with every layer, over more than one band of rows.
fn page(s: f64) -> Boxes {
    let shapes = (0..12u32)
        .map(|k| {
            let at = f64::from(k);
            BoxShape {
                rect: [2.5 + at, 5.25 * at, 22.0, 13.5].map(|v| v * s),
                radii: [4.0, 6.5, 3.0, 5.0].map(|v| v * s),
                fill: Some([0.8, 0.2, 0.1 * (k % 5) as f32, 0.75]),
                border: Some(Border {
                    widths: [1.0, 2.0, 1.5, 0.5].map(|v| v * s),
                    colour: [0.1, 0.1, 0.9, 1.0],
                }),
                shadow: Some(Shadow {
                    offset: [2.0, 3.0].map(|v| v * s),
                    sigma: 1.5 * s,
                    spread: 1.0 * s,
                    colour: [0.0, 0.0, 0.0, 0.5],
                }),
            }
        })
        .collect();
    Boxes {
        width: (f64::from(W) * s) as u32,
        height: (f64::from(H) * s) as u32,
        boxes: shapes,
    }
}

#[test]
fn a_region_a_thread_count_and_a_scale_draw_the_same() {
    let under = Some(([0.3, 0.4, 0.5], Referred::Display));
    let draw = |node, scale, roi, threads| {
        let (rgb, alpha) = drawn(node, under, scale, roi, threads).expect("renders");
        let bits: Vec<[u32; 4]> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .zip(alpha)
            .map(|(c, a)| [c[0], c[1], c[2], a].map(f32::to_bits))
            .collect();
        bits
    };
    let full = draw(page(1.0), ONE, FULL, 1);
    assert!(full == draw(page(1.0), ONE, FULL, 4), "four threads");
    let roi = Rect::new(7, 27, 19, 38);
    let cut: Vec<[u32; 4]> = (roi.y..roi.y + i64::from(roi.height))
        .flat_map(|y| {
            let from = y as usize * W as usize + roi.x as usize;
            full[from..from + roi.width as usize].to_vec()
        })
        .collect();
    assert!(
        cut == draw(page(1.0), ONE, roi, 3),
        "a region is the render cut"
    );
    let half = Rational { num: 1, den: 2 };
    let small = Rect::new(0, 0, W / 2, H / 2);
    assert!(
        draw(page(1.0), half, small, 2) == draw(page(0.5), ONE, small, 2),
        "at half scale the lengths are halved"
    );
}

#[test]
fn what_cannot_be_drawn_is_refused_by_its_field() {
    let good = || {
        let mut b = page(1.0);
        b.boxes.truncate(2);
        b
    };
    type Break = fn(&mut Boxes);
    let cases: [(&str, Break); 9] = [
        ("width", |b| b.width = 0),
        ("boxes[1].rect", |b| b.boxes[1].rect[2] = -1.0),
        ("boxes[0].radii", |b| b.boxes[0].radii[3] = f64::NAN),
        ("boxes[1].fill", |b| {
            b.boxes[1].fill = Some([0.0, 0.0, 0.0, 1.5])
        }),
        ("boxes[0].border.widths", |b| {
            b.boxes[0].border.as_mut().unwrap().widths[0] = -0.5
        }),
        ("boxes[0].border.colour", |b| {
            b.boxes[0].border.as_mut().unwrap().colour[0] = f32::INFINITY
        }),
        ("boxes[0].shadow.sigma", |b| {
            b.boxes[0].shadow.as_mut().unwrap().sigma = -1.0
        }),
        ("boxes[0].shadow.spread", |b| {
            b.boxes[0].shadow.as_mut().unwrap().spread = f64::NAN
        }),
        ("boxes[0].shadow.offset", |b| {
            b.boxes[0].shadow.as_mut().unwrap().offset[1] = f64::INFINITY
        }),
    ];
    let refused = |node, under: Option<([f32; 3], Referred)>, want: &str| match drawn(
        node, under, ONE, FULL, 1,
    ) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert!(field.ends_with(want), "{field} != {want}")
        }
        other => panic!("{want}: {other:?}"),
    };
    for (field, breaks) in cases {
        let mut node = good();
        breaks(&mut node);
        refused(node, None, field);
    }
    refused(good(), Some(([0.5; 3], Referred::Scene)), "inputs");
}

/// A white border 0.5 wide on a red box from 2.25: in the edge's pixel the
/// border covers a half, the fill inside it a quarter, and the rest is clear;
/// half the border's pixel past it is border, none of it red.
#[test]
fn a_border_and_its_fill_share_a_pixel_by_area() {
    let shape = |x: f64| {
        let mut b = filled([x, 2.0, 10.0, 10.0], [0.0; 4]);
        b.fill = Some([1.0, 0.0, 0.0, 1.0]);
        b.border = Some(Border {
            widths: [0.0, 0.0, 0.0, 0.5],
            colour: WHITE,
        });
        b
    };
    for (x, green, alpha) in [(2.25, 0.5 / 0.75, 0.75), (2.5, 1.0, 0.5)] {
        let (rgb, a) = drawn(boxes(vec![shape(x)]), None, ONE, FULL, 1).expect("renders");
        let k = (5 * W + 2) as usize;
        assert!(
            (f64::from(a[k]) - alpha).abs() < 1e-6,
            "{x}: alpha {}",
            a[k]
        );
        let [r, g] = [rgb[3 * k], rgb[3 * k + 1]].map(f64::from);
        assert!(
            (r - 1.0).abs() < 1e-6 && (g - green).abs() < 1e-6,
            "{x}: {r} {g}"
        );
    }
}
