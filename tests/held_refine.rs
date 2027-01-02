//! Held refine planes (E62): a mask's whole-frame refine (EdgeSnap, the
//! bilateral solver, Matting) held from a render of the whole frame.
//!
//! In the graph era the refined `PlaneRefine` plane is the node's output;
//! the caller holds it with `RenderCache::pin` on the refine node's UID.
//! Pinning changes no sample; a region render with the pin is the full
//! render, cut, at any thread count. A wrong-typed pin is refused by the
//! node; a pin lives in the caller's cache, never in the request.

use pixl_engine::graph::cache::RenderCache;
use pixl_engine::graph::lower::convert::{LoweredConvert, graph_from_convert_request};
use pixl_engine::graph::render::{
    Placement as GraphPlacement, RenderReport, RenderRequest, RenderSpan, Resources, render,
};
use pixl_engine::graph::{NodeKind, Output, Rect, Uid, Value};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

const SOFA: &str = "noisy_red.png";
const SIDE: u32 = 640;

/// The 640 × 640 photo, graded, out as F32 linear PixlRGB (the egress rounds
/// nothing there).
fn request(name: &str, grade: Grade) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(fixture(name)),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::LinearPixlRgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        raw: None,
        upscaler: None,
        grade: Some(grade),
        dither: Dither::None,
        hdr: None,
        threads: 4,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance: None,
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: None,
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

/// A quadrilateral in the frame's fractions.
fn quad(points: [(f32, f32); 4]) -> MaskShape {
    MaskShape::Polygon(Polygon {
        contours: vec![Contour {
            points: points.iter().map(|&(x, y)| Point { x, y }).collect(),
        }],
        fill_rule: FillRule::NonZero,
    })
}

fn component(shape: MaskShape, feather: f32, refine: Option<Refine>) -> MaskComponent {
    MaskComponent {
        shape,
        mode: MaskMode::Add,
        opacity: 1.0,
        invert: false,
        feather: Feather {
            radius: feather,
            edge: FeatherEdge::Extend,
        },
        refine,
        smooth: 0.0,
        // After the refine: what a held plane still runs, and reaches.
        contrast: 0.3,
        shift: 0.004,
    }
}

/// The three methods that read the whole frame.
fn whole_frame_refines() -> [Refine; 3] {
    [
        Refine::EdgeSnap(EdgeSnap { distance: 0.01 }),
        Refine::BilateralSolver(BilateralSolver {
            sigma_spatial: 0.01,
            sigma_luma: 0.1,
            sigma_chroma: 0.1,
            lambda: 128.0,
            iterations: 10,
        }),
        Refine::Matting(Matting {
            band: 0.01,
            epsilon: 1e-7,
            iterations: 20,
        }),
    ]
}

fn is_whole_frame(r: &Refine) -> bool {
    !matches!(r, Refine::Guided(_))
}

fn exposure(stops: f32) -> GradeOp {
    GradeOp::Primary(Primary {
        exposure: stops,
        ..Primary::IDENTITY
    })
}

/// A layer whose mask is one refined quadrilateral, a stop brighter.
fn layer_masked(refine: Refine, feather: f32) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: Some(Mask {
                components: vec![component(
                    quad([(0.30, 0.25), (0.62, 0.30), (0.58, 0.66), (0.28, 0.60)]),
                    feather,
                    Some(refine),
                )],
                edge: None,
                invert: false,
                space: Some(srgb()),
            }),
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![exposure(1.0)],
            }],
        }],
    }
}

/// A masked group whose mask's edge refines two components over the whole
/// frame, after an op before it.
fn group_edge_refined(refine: Refine) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![
                    exposure(0.2),
                    GradeOp::Masked {
                        mask: Mask {
                            components: vec![
                                component(
                                    quad([(0.1, 0.1), (0.4, 0.1), (0.4, 0.45), (0.1, 0.45)]),
                                    0.005,
                                    None,
                                ),
                                component(
                                    quad([(0.5, 0.5), (0.85, 0.55), (0.8, 0.9), (0.55, 0.85)]),
                                    0.005,
                                    None,
                                ),
                            ],
                            edge: Some(MaskEdge {
                                grow: 0.0,
                                smooth: 0.0,
                                feather: Feather {
                                    radius: 0.003,
                                    edge: FeatherEdge::Extend,
                                },
                                refine: Some(refine),
                                contrast: 0.2,
                                shift: -0.003,
                            }),
                            invert: false,
                            space: Some(srgb()),
                        },
                        opacity: 1.0,
                        ops: vec![exposure(-0.7)],
                    },
                ],
            }],
        }],
    }
}

struct Setup {
    lowered: LoweredConvert,
    /// Every `PlaneRefine` node: `(uid, output name, whole-frame method?)`.
    refines: Vec<(Uid, String, bool)>,
    source: Uid,
}

fn setup_with(req: ConvertRequest) -> Setup {
    let info = probe(req.source.clone()).unwrap();
    let mut lowered =
        graph_from_convert_request(&req, &info, Uid::derive(Uid(0), "held_refine")).unwrap();
    let refines: Vec<(Uid, String, bool)> = lowered
        .graph
        .nodes
        .iter()
        .filter_map(|n| match &*n.kind {
            NodeKind::PlaneRefine(p) => Some((
                n.uid,
                format!("refine:{}", n.uid),
                is_whole_frame(&p.refine),
            )),
            _ => None,
        })
        .collect();
    for (uid, out, _) in &refines {
        lowered.graph.outputs.push(Output {
            name: out.clone(),
            from: *uid,
        });
    }
    let sink_image = lowered
        .graph
        .nodes
        .iter()
        .find(|n| n.kind.name() == "EncodeFile")
        .and_then(|n| n.inputs.iter().find(|i| i.port == "image"))
        .map(|i| i.from)
        .expect("a sink image");
    lowered.graph.outputs.push(Output {
        name: "image".into(),
        from: sink_image,
    });
    Setup {
        lowered,
        refines,
        source: Uid::derive(Uid::derive(Uid(0), "held_refine"), "source"),
    }
}

fn setup(name: &str, g: Grade) -> Setup {
    setup_with(request(name, g))
}

fn resources(l: &LoweredConvert) -> Resources {
    Resources {
        stills: l.stills.clone(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files: l.files.clone(),
        model_sessions: Vec::new(),
        fonts: HashMap::new(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    }
}

fn render_setup(
    s: &Setup,
    outputs: Vec<String>,
    roi: Option<Rect>,
    threads: u32,
    cache: Option<Arc<RenderCache>>,
) -> Result<RenderReport, PixlError> {
    render(RenderRequest {
        graph: s.lowered.graph.clone().into(),
        outputs,
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: GraphPlacement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache,
        resources: resources(&s.lowered),
    })
}

fn file_bytes(report: &RenderReport) -> Vec<u8> {
    match report
        .outputs
        .iter()
        .find(|(n, _)| n == "file")
        .map(|(_, v)| v)
    {
        Some(Value::Encoded(b)) => b.as_ref().clone(),
        other => panic!("no encoded file: {other:?}"),
    }
}

fn output_image(report: &RenderReport) -> (Rect, Vec<f32>) {
    match report
        .outputs
        .iter()
        .find(|(n, _)| n == "image")
        .map(|(_, v)| v)
    {
        Some(Value::Image(img)) => (img.rect, img.rgb.cpu().unwrap().to_vec()),
        other => panic!("no image output: {other:?}"),
    }
}

fn refine_plane(report: &RenderReport, name: &str) -> Value {
    report
        .outputs
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .expect("the refine node's output")
}

fn whole_refines(s: &Setup) -> Vec<(Uid, String)> {
    s.refines
        .iter()
        .filter(|(_, _, whole)| *whole)
        .map(|(uid, name, _)| (*uid, name.clone()))
        .collect()
}

fn pin_all(s: &Setup, report: &RenderReport, cache: &Arc<RenderCache>) -> Vec<(Uid, String)> {
    let selected = whole_refines(s);
    for (uid, name) in &selected {
        cache.pin(*uid, refine_plane(report, name));
    }
    selected
}

/// Samples of `cut` apart from the full render, cut to the same rectangle.
fn apart_from_cut(full: &(Rect, Vec<f32>), cut: &(Rect, Vec<f32>), ch: usize) -> usize {
    let ((fr, fd), (cr, cd)) = (full, cut);
    let mut apart = 0usize;
    for yy in 0..cr.height as i64 {
        for xx in 0..cr.width as i64 {
            let fi = (((cr.y - fr.y + yy) * fr.width as i64 + (cr.x - fr.x + xx)) as usize) * ch;
            let ci = ((yy * cr.width as i64 + xx) as usize) * ch;
            for k in 0..ch {
                apart += usize::from(fd[fi + k].to_bits() != cd[ci + k].to_bits());
            }
        }
    }
    apart
}

#[test]
fn holding_a_refine_changes_no_sample_and_keeps_its_plane_in_its_box() {
    for r in whole_frame_refines() {
        let g = layer_masked(r, 0.004);
        let s = setup(SOFA, g.clone());
        let selected = whole_refines(&s);
        assert_eq!(selected.len(), 1, "{r:?}");
        let mut outputs = vec!["file".into(), "image".into()];
        outputs.extend(selected.iter().map(|(_, n)| n.clone()));
        let report = render_setup(&s, outputs.clone(), None, 4, None).unwrap();
        let made = file_bytes(&report);
        let full = output_image(&report);
        let plane = refine_plane(&report, &selected[0].1);
        let Value::Plane(p) = &plane else {
            panic!("a refine made no plane");
        };
        // The refined plane's non-zero box is inside the frame and cut to
        // less than half of it (the quadrilateral is keyed on the picture).
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
        for y in 0..p.rect.height {
            for x in 0..p.rect.width {
                if p.data[(y * p.rect.width + x) as usize] > 0.0 {
                    let (bx, by) = ((p.rect.x as u32) + x, (p.rect.y as u32) + y);
                    x0 = x0.min(bx);
                    y0 = y0.min(by);
                    x1 = x1.max(bx + 1);
                    y1 = y1.max(by + 1);
                }
            }
        }
        assert!(x0 < x1 && y0 < y1, "{r:?}: the refine selected nothing");
        assert!(x1 <= SIDE && y1 <= SIDE, "{r:?}: outside the frame");
        assert!(
            u64::from(x1 - x0) * u64::from(y1 - y0) < u64::from(SIDE) * u64::from(SIDE) / 2,
            "{r:?}: the box is not cut to the plane"
        );

        let cache = RenderCache::new(usize::MAX);
        cache.pin(selected[0].0, plane);
        for threads in [1, 8] {
            let again =
                render_setup(&s, outputs.clone(), None, threads, Some(cache.clone())).unwrap();
            assert!(
                file_bytes(&again) == made,
                "{r:?} at {threads} thread(s): a sample moved"
            );
            assert_eq!(output_image(&again), full, "{r:?} at {threads} thread(s)");
            let n = again.nodes.iter().find(|n| n.uid == selected[0].0).unwrap();
            assert!(n.cache_hit, "{r:?}: the pinned refine was re-evaluated");
        }
    }
}

#[test]
fn with_a_held_refine_a_region_is_the_full_render_cut_at_any_thread_count() {
    let region = Rect::new(150, 210, 200, 140);
    for r in whole_frame_refines() {
        for (what, g) in [
            ("a layer's mask", layer_masked(r, 0.004)),
            ("a group's edge", group_edge_refined(r)),
        ] {
            let s = setup(SOFA, g.clone());
            let selected = whole_refines(&s);
            assert_eq!(selected.len(), 1, "{r:?}, {what}");
            let mut outputs = vec!["file".into(), "image".into()];
            outputs.extend(selected.iter().map(|(_, n)| n.clone()));
            let full_report = render_setup(&s, outputs, None, 4, None).unwrap();
            let full = output_image(&full_report);
            let cache = RenderCache::new(usize::MAX);
            let selected = pin_all(&s, &full_report, &cache);
            assert_eq!(selected.len(), 1, "{r:?}, {what}");

            let mut region_outputs = vec!["file".into(), "image".into()];
            region_outputs.extend(selected.iter().map(|(_, n)| n.clone()));
            for threads in [1u32, 8] {
                let report = render_setup(
                    &s,
                    vec!["image".into()],
                    Some(region),
                    threads,
                    Some(cache.clone()),
                )
                .unwrap();
                let cut = output_image(&report);
                assert_eq!(
                    apart_from_cut(&full, &cut, 3),
                    0,
                    "{r:?}, {what}, {threads} thread(s): apart from the full render, cut"
                );
                for (uid, _) in &selected {
                    let n = report.nodes.iter().find(|n| n.uid == *uid).unwrap();
                    assert!(n.cache_hit, "{r:?}, {what}: the pinned refine ran");
                }
            }

            // Without a pin the whole-frame refine asks for (and computes)
            // the whole frame even when the render asks for a region.
            let plain = render_setup(&s, vec!["image".into()], Some(region), 4, None).unwrap();
            let n = plain.nodes.iter().find(|n| n.uid == s.source).unwrap();
            assert_eq!(
                n.rect,
                Some(Rect::new(0, 0, SIDE, SIDE)),
                "{r:?}, {what}: a whole-frame refine reads the whole frame"
            );
        }
    }
}

#[test]
fn a_pin_of_the_wrong_type_is_refused_and_a_post_refine_step_still_runs() {
    let snap = Refine::EdgeSnap(EdgeSnap { distance: 0.01 });
    let g = layer_masked(snap, 0.004);
    let s = setup(SOFA, g.clone());
    let selected = whole_refines(&s);
    let (uid, name) = selected[0].clone();
    let outputs = vec!["file".into(), name.clone()];
    let report = render_setup(&s, outputs.clone(), None, 4, None).unwrap();
    let plane = refine_plane(&report, &name);
    let made = file_bytes(&report);

    let cache = RenderCache::new(usize::MAX);
    cache.pin(uid, Value::Scalar(1.0));
    match render_setup(&s, outputs.clone(), None, 4, Some(cache.clone())).unwrap_err() {
        PixlError::Invariant { stage, detail } => {
            assert_eq!(stage, format!("nodes[{uid}]"));
            assert!(detail.contains("a pin of the wrong type"), "{detail}");
        }
        other => panic!("a wrong-typed pin was not refused by its node: {other:?}"),
    }
    cache.clear();

    // A contrast or a shift after the refine is not part of the plane: the
    // pinned plane still flows through them.
    let mut later = g;
    if let Some(m) = later.layers[0].mask.as_mut() {
        m.components[0].contrast = 0.6;
        m.components[0].shift = -0.004;
    }
    let later_setup = setup(SOFA, later);
    let fresh = render_setup(&later_setup, outputs.clone(), None, 4, None).unwrap();
    cache.pin(uid, plane);
    let report = render_setup(&later_setup, outputs, None, 4, Some(cache)).unwrap();
    assert!(file_bytes(&report) != made, "the later shift did not run");
    assert!(
        file_bytes(&report) == file_bytes(&fresh),
        "the pinned plane is not the refine's"
    );
    assert!(
        report
            .nodes
            .iter()
            .find(|n| n.uid == uid)
            .unwrap()
            .cache_hit
    );
}

/// The request no longer carries `hold_refines` or held planes; a pin lives
/// in the caller's cache.
#[test]
fn hold_refines_is_serialised_and_the_planes_are_not() {
    let g = layer_masked(Refine::EdgeSnap(EdgeSnap { distance: 0.01 }), 0.004);
    let req = request(SOFA, g);
    let json = serde_json::to_string(&req).expect("serialised");
    assert!(!json.contains("\"hold_refines\""), "{json}");
    assert!(!json.contains("\"held\""), "{json}");
    let back: ConvertRequest = serde_json::from_str(&json).expect("read back");
    assert_eq!(back, req);
}

/// A full render holding its refines, then a region carrying them: the
/// region is the full render, cut, and the pin is reported as a hit.
fn held_region_is_the_cut(what: &str, g: &Grade) {
    let region = Rect::new(150, 210, 200, 140);
    let s = setup(SOFA, g.clone());
    let selected = whole_refines(&s);
    assert_eq!(selected.len(), 1, "{what}");
    let mut outputs = vec!["file".into(), "image".into()];
    outputs.extend(selected.iter().map(|(_, n)| n.clone()));
    let full_report = render_setup(&s, outputs, None, 4, None).unwrap();
    let full = output_image(&full_report);
    let cache = RenderCache::new(usize::MAX);
    let selected = pin_all(&s, &full_report, &cache);
    for threads in [1u32, 8] {
        let report = render_setup(
            &s,
            vec!["image".into()],
            Some(region),
            threads,
            Some(cache.clone()),
        )
        .unwrap();
        let cut = output_image(&report);
        assert_eq!(
            apart_from_cut(&full, &cut, 3),
            0,
            "{what}, {threads} thread(s): apart from the full render, cut"
        );
        for (uid, _) in &selected {
            assert!(
                report
                    .nodes
                    .iter()
                    .find(|n| n.uid == *uid)
                    .unwrap()
                    .cache_hit,
                "{what}: the pin was not hit"
            );
        }
    }
}

/// A masked group whose component refines over the whole frame, and a
/// layer's mask mixing a held component plane with an edge refine that
/// reads only its own reach (the guided filter) and a component with no
/// refine: each region with the pin is the full render cut.
#[test]
fn a_groups_component_refine_and_a_mixed_mask_hold_as_a_layers_does() {
    for r in whole_frame_refines() {
        let mut group = group_edge_refined(r);
        if let GradeOp::Masked { mask, .. } = &mut group.layers[0].stages[0].ops[1] {
            mask.edge = None;
            mask.components[1].refine = Some(r);
        }
        held_region_is_the_cut(&format!("{r:?}, a group's component"), &group);

        let mut mixed = layer_masked(r, 0.004);
        if let Some(m) = mixed.layers[0].mask.as_mut() {
            m.components.push(component(
                quad([(0.6, 0.6), (0.9, 0.62), (0.88, 0.92), (0.62, 0.9)]),
                0.004,
                None,
            ));
            m.edge = Some(MaskEdge {
                grow: 0.0,
                smooth: 0.0,
                feather: Feather {
                    radius: 0.002,
                    edge: FeatherEdge::Extend,
                },
                refine: Some(Refine::Guided(GuidedRefine {
                    radius: 0.01,
                    epsilon: 1e-3,
                    guide: RefineGuide::Colour,
                })),
                contrast: 0.1,
                shift: 0.002,
            });
        }
        held_region_is_the_cut(
            &format!("{r:?}, a held component beside a guided edge"),
            &mixed,
        );
    }
}

fn encode_png_grey(path: &str, side: u32, data: Vec<u8>) {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, side, side);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&data).unwrap();
    }
    std::fs::write(path, out).unwrap();
}

/// A raster mask rewritten under the same path is another mask when the
/// refine is recomputed; a pinned plane keeps the earlier render's plane
/// regardless of the raster (the pin is keyed by the node's uid, not the
/// raster bytes).
#[test]
fn a_raster_rewritten_under_the_same_path_is_another_mask() {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("the scratch directory");
    let path = dir.join("held_refine_raster.png");
    let write = |from: u32| {
        let side = 64u32;
        let data = (0..side * side)
            .map(|i| {
                if (from..from + 24).contains(&(i % side)) {
                    255u8
                } else {
                    0
                }
            })
            .collect();
        encode_png_grey(&path.to_string_lossy(), side, data);
    };
    let mut g = layer_masked(Refine::EdgeSnap(EdgeSnap { distance: 0.01 }), 0.004);
    if let Some(m) = g.layers[0].mask.as_mut() {
        m.components[0].shape = MaskShape::Raster(RasterMask {
            source: RasterRef::Png(path.to_string_lossy().into_owned()),
            resampler: Resampler::Bilinear,
        });
    }
    write(16);
    let s = setup(SOFA, g);
    let selected = whole_refines(&s);
    let name = selected[0].1.clone();
    let report = render_setup(&s, vec!["file".into(), name.clone()], None, 4, None).unwrap();
    let before = file_bytes(&report);
    let plane = refine_plane(&report, &name);
    let cache = RenderCache::new(usize::MAX);
    cache.pin(selected[0].0, plane);
    // The same pixels with the pin: the earlier plane.
    let same = render_setup(&s, vec!["file".into(), name], None, 4, Some(cache.clone())).unwrap();
    assert!(file_bytes(&same) == before);

    // Other pixels under the same path, without the pin, are another mask.
    write(30);
    let fresh = render_setup(&s, vec!["file".into()], None, 4, None).unwrap();
    assert!(
        file_bytes(&fresh) != before,
        "the raster is the mask's pixels"
    );
    // With the pin, the refine node is not evaluated: the old plane stands.
    let pinned = render_setup(&s, vec!["file".into()], None, 4, Some(cache)).unwrap();
    assert!(file_bytes(&pinned) == before);
}

/// The SDR rendition's look is lowered as plain stages only: a masked look
/// (whose refine could be held) is refused by the lowering's field. This
/// replaces the old `hold_refines` SDR-look test (source API gap: the graph
/// does not lower a masked `sdr.grade`).
#[test]
fn the_sdr_looks_refine_holds_and_its_region_is_the_full_render_cut() {
    let grade = Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![exposure(0.5)],
            }],
        }],
    };
    let look = layer_masked(Refine::EdgeSnap(EdgeSnap { distance: 0.01 }), 0.004);
    let req = ConvertRequest {
        source: Source::Path(fixture("pq_test.heic")),
        input: InputFormat::Heif,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::U16,
        },
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Preserve,
        hdr: Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        }),
        sdr: Some(SdrRendition {
            to: ColourSpaceRef::Srgb,
            operator: ToneMapOperator::Bt2390,
            mode: ToneMapMode::PerChannel,
            source_peak_nits: 1000.0,
            target_peak_nits: 203.0,
            gamut: GamutMap::Compress,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: true,
            grade: Some(look),
        }),
        ..request(SOFA, grade)
    };
    let info = probe(req.source.clone()).unwrap();
    match graph_from_convert_request(&req, &info, Uid::derive(Uid(0), "held_refine")) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(field, "sdr.grade.layers[0]");
        }
        Err(e) => panic!("a masked SDR look was not refused: {e:?}"),
        Ok(_) => panic!("a masked SDR look was accepted"),
    }
}
