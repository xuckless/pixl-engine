//! `MaskMeasure` (Pass 97): a mask's shape, its agreement with other
//! masks, and how its edges sit on depth, on planes whose answers are known
//! by construction. Every refusal names its field.
//!
//! Planes enter the graph as `MaskRaster` coverage planes: `MaskMeasure`
//! takes `Plane` inputs, and the public plane sources are the mask nodes.
//! A 16-bit greyscale PNG therefore holds every plane the tests build; its
//! samples are `code / 65535` in `f32`.

use pixl_engine::graph::Placement;
use pixl_engine::graph::nodes::pipeline::mask_measure::{DepthEdges, MaskMeasure};
use pixl_engine::graph::nodes::planes::mask_raster::MaskRaster;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;

const W: u32 = 64;
const H: u32 = 48;

/// A plane as 16-bit codes, row-major.
#[derive(Clone, Debug)]
struct Plane {
    w: u32,
    h: u32,
    codes: Vec<u16>,
}

/// A plane from a function of the pixel, quantised to 16-bit codes.
fn plane(f: impl Fn(u32, u32) -> f32) -> Plane {
    Plane {
        w: W,
        h: H,
        codes: (0..W * H)
            .map(|i| (f(i % W, i / W).clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect(),
    }
}

/// A plane of explicit 16-bit codes.
fn codes(codes: Vec<u16>) -> Plane {
    Plane { w: W, h: H, codes }
}

/// `f32` value a 16-bit code reaches the graph's plane as.
fn value(code: u16) -> f64 {
    f64::from(code as f32 / 65535.0)
}

/// The quantised value `plane` puts in a sample for `v` in `0..=1`.
fn q(v: f32) -> f64 {
    let code = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
    value(code)
}

/// 1 inside `x0..x1` by `y0..y1`, 0 elsewhere.
fn rect(x0: u32, x1: u32, y0: u32, y1: u32) -> Plane {
    plane(|x, y| f32::from((x0..x1).contains(&x) && (y0..y1).contains(&y)))
}

/// A one-channel 16-bit greyscale PNG of `p`.
fn png16(p: &Plane) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, p.w, p.h);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Sixteen);
    let mut writer = enc.write_header().unwrap();
    let bytes: Vec<u8> = p.codes.iter().flat_map(|c| c.to_be_bytes()).collect();
    writer.write_image_data(&bytes).unwrap();
    drop(writer);
    out
}

/// A leaf of the mask graph: a plane on the `MaskRaster` path, or a field
/// refusal to check before a render.
struct MeasureRequest {
    mask: Plane,
    threshold: f32,
    compare: Vec<(Plane, f32)>,
    boundary_tolerance: u32,
    depth: Option<(Plane, f32, u32)>,
    threads: u32,
    limits: Option<Limits>,
}

impl MeasureRequest {
    fn raw(mask: Plane) -> MeasureRequest {
        MeasureRequest {
            mask,
            threshold: 0.5,
            compare: Vec::new(),
            boundary_tolerance: 1,
            depth: None,
            threads: 4,
            limits: None,
        }
    }
}

fn request(m: Plane) -> MeasureRequest {
    MeasureRequest::raw(m)
}

fn compare(m: Plane) -> (Plane, f32) {
    (m, 0.5)
}

/// One `MaskRaster` node per plane, all against a solid frame of the same
/// rectangle, measured by one `MaskMeasure` node.
fn measure(req: MeasureRequest) -> Result<MaskMeasureReport, PixlError> {
    let (depth_plane, edges) = match req.depth {
        Some((p, percentile, tolerance)) => (
            Some(p),
            Some(DepthEdges {
                edge_percentile: percentile,
                edge_tolerance: tolerance,
            }),
        ),
        None => (None, None),
    };
    measure_raw(
        &req.mask,
        req.threshold,
        &req.compare,
        req.boundary_tolerance,
        depth_plane.as_ref(),
        edges,
        req.threads,
        req.limits,
    )
}

#[allow(clippy::too_many_arguments)]
fn measure_raw(
    mask: &Plane,
    threshold: f32,
    compare: &[(Plane, f32)],
    boundary_tolerance: u32,
    depth_plane: Option<&Plane>,
    depth: Option<DepthEdges>,
    threads: u32,
    limits: Option<Limits>,
) -> Result<MaskMeasureReport, PixlError> {
    let mut nodes = Vec::new();
    let mut next = 1u128;
    let mut uid = || {
        let u = Uid(next);
        next += 1;
        u
    };
    let frame = uid();
    nodes.push(Node {
        uid: frame,
        name: "frame".into(),
        kind: NodeKind::Solid(Solid {
            rect: Rect::new(0, 0, mask.w, mask.h),
            rgb: [0.5; 3],
            alpha: 1.0,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        }),
        curves: Vec::new(),
        inputs: Vec::new(),
    });
    let mut plane_node = |p: &Plane, name: &str| -> Uid {
        // A plane's rectangle is its frame's: a plane of another geometry
        // needs a frame of that geometry.
        let on = if p.w == mask.w && p.h == mask.h {
            frame
        } else {
            let f = uid();
            nodes.push(Node {
                uid: f,
                name: format!("{name}_frame"),
                kind: NodeKind::Solid(Solid {
                    rect: Rect::new(0, 0, p.w, p.h),
                    rgb: [0.5; 3],
                    alpha: 1.0,
                    colour: ColourState {
                        headroom_nits: None,
                        referred: Referred::Display,
                        unbounded: false,
                    },
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            });
            f
        };
        let u = uid();
        nodes.push(Node {
            uid: u,
            name: name.into(),
            kind: NodeKind::MaskRaster(MaskRaster {
                raster: RasterMask {
                    source: RasterRef::PngBytes(png16(p)),
                    resampler: Resampler::Nearest,
                },
            }),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "frame".into(),
                from: on,
            }],
        });
        u
    };
    let mask_uid = plane_node(mask, "mask");
    let mut inputs = vec![Input {
        port: "mask".into(),
        from: mask_uid,
    }];
    for (i, (p, _)) in compare.iter().enumerate() {
        let u = plane_node(p, &format!("compare{i}"));
        inputs.push(Input {
            port: "compare".into(),
            from: u,
        });
    }
    if let Some(p) = depth_plane {
        let u = plane_node(p, "depth");
        inputs.push(Input {
            port: "depth".into(),
            from: u,
        });
    }
    let measure = uid();
    nodes.push(Node {
        uid: measure,
        name: "measure".into(),
        kind: NodeKind::MaskMeasure(MaskMeasure {
            threshold,
            compare: compare.iter().map(|(_, t)| *t).collect(),
            boundary_tolerance,
            depth,
        }),
        curves: Vec::new(),
        inputs,
    });
    let report = render(RenderRequest {
        graph: Graph {
            nodes,
            outputs: vec![Output {
                name: "measure".into(),
                from: measure,
            }],
        },
        outputs: vec!["measure".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files: HashMap::new(),
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })
    .map_err(bare_error)?;
    match &report.outputs[0].1 {
        Value::Measurement(m) => m
            .downcast_ref::<MaskMeasureReport>()
            .cloned()
            .ok_or_else(|| PixlError::Invariant {
                stage: "test".into(),
                detail: "the measurement is not a MaskMeasureReport".into(),
            }),
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("expected a measurement, got {other:?}"),
        }),
    }
}

/// Strip the graph executor's `nodes[<uid>].` prefix from a field refusal.
fn bare_error(e: PixlError) -> PixlError {
    match e {
        PixlError::InvalidRequest { field, detail } => {
            let field = field
                .strip_prefix("nodes[")
                .and_then(|rest| rest.find("].").map(|i| rest[i + 2..].to_string()))
                .unwrap_or(field);
            PixlError::InvalidRequest { field, detail }
        }
        other => other,
    }
}

fn refused_at(r: Result<impl std::fmt::Debug, PixlError>, field: &str) {
    match r {
        Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field),
        other => panic!("expected a refusal at {field}, got {other:?}"),
    }
}

#[test]
fn a_rectangle_with_a_hole_and_a_speck() {
    // A 20 × 10 block with a 4 × 2 hole, and one pixel apart from it.
    let r = measure(request(plane(|x, y| {
        let block = (10..30).contains(&x) && (10..20).contains(&y);
        let hole = (15..19).contains(&x) && (14..16).contains(&y);
        f32::from((block && !hole) || (x, y) == (40, 30))
    })))
    .unwrap();
    let s = &r.shape;
    assert_eq!((r.width, r.height), (W, H));
    assert_eq!(s.pixels, 200 - 8 + 1);
    assert_eq!(s.area_fraction, 193.0 / (W * H) as f64);
    assert_eq!((s.components, s.holes, s.hole_pixels), (2, 1, 8));
    assert_eq!(s.largest_share, Some(192.0 / 193.0));
    // The block's 60, the hole's 12, the speck's 4.
    assert_eq!(s.perimeter, 60 + 12 + 4);
    assert_eq!(s.fragmentation, Some(76.0 * 76.0 / 193.0));
    assert_eq!(
        s.bounds,
        Some(MaskBounds {
            x: 10,
            y: 10,
            width: 31,
            height: 21
        })
    );
    let n = s.bounds_normalised.unwrap();
    assert_eq!((n.x, n.width), (10.0 / 64.0, 31.0 / 64.0));
}

#[test]
fn an_empty_mask_reports_nothing_rather_than_dividing_by_zero() {
    let r = measure(MeasureRequest {
        compare: vec![compare(rect(0, 0, 0, 0))],
        ..request(rect(0, 0, 0, 0))
    })
    .unwrap();
    assert_eq!(r.shape.pixels, 0);
    assert_eq!(r.shape.components, 0);
    assert_eq!(
        (r.shape.largest_share, r.shape.fragmentation, r.shape.bounds),
        (None, None, None)
    );
    let c = &r.compare[0];
    assert_eq!((c.iou, c.boundary_f), (None, None));
}

#[test]
fn iou_and_boundary_f_against_a_shifted_copy() {
    // The same 10 × 10 square two pixels to the right: IoU 80/120. Each has
    // 36 boundary pixels. Exactly on the other's: the 8 + 8 of the top and
    // bottom rows they share. Within 1, 20: those 16, the row pixel beside
    // each of the other's corners (2), and the far column's pixel next to
    // each shared row (2). The near column (10) and the far column's middle
    // 6 lie 2 away. Within 2: all of them. (Checked by brute force in
    // Python before the run.)
    let at = |tol| {
        measure(MeasureRequest {
            compare: vec![compare(rect(22, 32, 10, 20)), compare(rect(20, 30, 10, 20))],
            boundary_tolerance: tol,
            ..request(rect(20, 30, 10, 20))
        })
        .unwrap()
    };
    let one = at(1);
    let c = &one.compare[0];
    assert_eq!(c.iou, Some(80.0 / 120.0));
    assert_eq!(c.boundary_precision, Some(20.0 / 36.0));
    assert_eq!(c.boundary_recall, Some(20.0 / 36.0));
    let p = 20.0 / 36.0;
    assert_eq!(c.boundary_f, Some(2.0 * p * p / (p + p)));
    let same = &one.compare[1];
    assert_eq!((same.iou, same.boundary_f), (Some(1.0), Some(1.0)));
    assert_eq!(at(2).compare[0].boundary_f, Some(1.0));
    let p = 16.0 / 36.0;
    assert_eq!(at(0).compare[0].boundary_f, Some(2.0 * p * p / (p + p)));
}

#[test]
fn a_frame_edge_is_no_boundary() {
    // The left half of the frame: its boundary is the one column at x = 31.
    let r = measure(MeasureRequest {
        compare: vec![compare(rect(0, 31, 0, H))],
        boundary_tolerance: 0,
        ..request(rect(0, 32, 0, H))
    })
    .unwrap();
    assert_eq!(r.compare[0].boundary_f, Some(0.0));
    assert_eq!(r.shape.perimeter, 2 * (32 + H as u64));
}

#[test]
fn a_16_bit_plane_is_selected_by_segments_rule() {
    // t = 0.5: ⌈0.5 × 65535⌉ = 32768 is selected, 32767 is not. The plane
    // reaches `MaskMeasure` as `code / 65535` in f32, where 32768 / 65535 is
    // 0.50000763 and 32767 / 65535 is 0.49999237.
    let samples: Vec<u16> = (0..W * H)
        .map(|i| match i % 3 {
            0 => 32767,
            1 => 32768,
            _ => 0,
        })
        .collect();
    let r = measure(request(codes(samples))).unwrap();
    assert_eq!(r.shape.pixels, (W * H / 3) as u64);
}

#[test]
fn depth_inside_and_outside_and_the_edges_alignment() {
    // Depth 0.8 on the square, 0.2 around it: a step exactly at the mask's
    // edge. A step 6 pixels out is not aligned within 2, and is within 7.
    let square = rect(20, 30, 10, 20);
    let step = |grow: u32| {
        plane(move |x, y| {
            if (20 - grow..30 + grow).contains(&x) && (10 - grow..20 + grow).contains(&y) {
                0.8
            } else {
                0.2
            }
        })
    };
    let at = |depth: Plane, tol| {
        measure(MeasureRequest {
            depth: Some((depth, 90.0, tol)),
            ..request(square.clone())
        })
        .unwrap()
        .depth
        .unwrap()
    };
    let (v8, v2) = (q(0.8), q(0.2));
    let d = at(step(0), 1);
    assert_eq!(d.inside.unwrap().median, v8);
    assert_eq!(d.outside.unwrap().median, v2);
    assert_eq!(d.inside.unwrap().iqr, 0.0);
    assert_eq!(d.median_ratio, Some(v8 / v2));
    // Both IQRs are 0: no ratio.
    assert_eq!(d.iqr_ratio, None);
    assert!(d.depth_edges > 0);
    assert_eq!(d.boundary_alignment, Some(1.0));
    assert_eq!(at(step(6), 2).boundary_alignment, Some(0.0));
    assert_eq!(at(step(6), 7).boundary_alignment, Some(1.0));
    // A flat plane has no depth edge at all.
    let flat = at(plane(|_, _| 0.5), 3);
    assert_eq!((flat.depth_edges, flat.boundary_alignment), (0, Some(0.0)));
}

#[test]
fn the_report_is_the_same_at_any_thread_count() {
    let blob = |seed: u32| {
        plane(move |x, y| {
            let (dx, dy) = (x as f32 - 31.0, y as f32 - 23.0);
            let wobble = ((x * 7 + y * 13 + seed) % 11) as f32 / 11.0;
            f32::from(dx * dx + dy * dy < 300.0 + 120.0 * wobble)
        })
    };
    let run = |threads| {
        measure(MeasureRequest {
            compare: vec![compare(blob(3))],
            boundary_tolerance: 2,
            depth: Some((plane(|x, y| ((x * x + 3 * y) % 17) as f32), 80.0, 2)),
            threads,
            ..request(blob(0))
        })
        .unwrap()
    };
    let one = run(1);
    for threads in [2, 5, 7, 16] {
        assert_eq!(run(threads), one);
    }
}

#[test]
fn every_refusal_names_its_field() {
    let base = || request(rect(20, 30, 10, 20));
    refused_at(
        measure(MeasureRequest {
            threads: 0,
            ..base()
        }),
        "threads",
    );
    refused_at(
        measure(MeasureRequest {
            threshold: 0.0,
            ..base()
        }),
        "mask.threshold",
    );
    refused_at(
        measure(MeasureRequest {
            depth: Some((rect(0, 1, 0, 1), 101.0, 1)),
            ..base()
        }),
        "depth.edge_percentile",
    );
    // A compare plane of another geometry is refused (the graph's planes
    // meet by rectangle; `MaskMeasure` names the field `inputs`).
    refused_at(
        measure(MeasureRequest {
            compare: vec![compare(Plane {
                w: W / 2,
                h: H / 2,
                codes: vec![0; (W * H / 4) as usize],
            })],
            ..base()
        }),
        "inputs",
    );
}

#[test]
fn depth_check_requires_a_depth_plane_and_vice_versa() {
    // `MaskMeasure.depth` is Some exactly when port `depth` has an edge.
    let m = rect(20, 30, 10, 20);
    let plane = rect(0, 1, 0, 1);
    let edges = DepthEdges {
        edge_percentile: 90.0,
        edge_tolerance: 1,
    };
    let base = |depth_plane, depth| measure_raw(&m, 0.5, &[], 1, depth_plane, depth, 4, None);
    refused_at(base(None, Some(edges)), "depth");
    refused_at(base(Some(&plane), None), "depth");
    assert!(base(Some(&plane), Some(edges)).is_ok());
}
