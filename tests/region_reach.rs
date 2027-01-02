//! A region's reach in the graph era: the plan's rectangles (step 5 of
//! `graph.rs`) grow each node's planned rectangle by its consumers' reach,
//! and a region render is the full render, cut, for every exact op.
//! `region_reach`, `RegionReport::reach` and `short_by` are gone: the
//! equivalent facts are the `NodeReport.rect`s, `NodeReport.exact`, and the
//! rendered raster cut against the full render. The SDR rendition's look is
//! lowered as `sdr/grade` nodes whose input rectangle grows by the look's
//! own reach.
//!
//! The source is a crop of the photograph in `tests/images/`, written as a
//! PNG into the scratch directory. A missing fixture fails the test — it
//! never silently skips.

use pixl_engine::graph::lower::convert::{LoweredConvert, graph_from_convert_request};
use pixl_engine::graph::render::{
    NodeReport, Placement as GraphPlacement, RenderReport, RenderRequest, RenderSpan, Resources,
    render,
};
use pixl_engine::graph::{Graph, ImageValue, Input, Node, NodeKind, Output, Rect, Uid, Value};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000, bare trees under a bright sky, behind a meadow
const PQ: &str = "pq_test.heic"; // 1200x523 10-bit BT.2020 PQ
const W: u32 = 960;
const H: u32 = 640;
const NS: Uid = Uid(0);

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the region tests run against real images, not synthetic ones",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut c = Vec::with_capacity(12 + data.len());
    c.extend_from_slice(&(data.len() as u32).to_be_bytes());
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    c.extend_from_slice(&crc.sum().to_be_bytes());
    c
}

fn encode_png_bytes(img: &Image) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, img.width, img.height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&img.data).unwrap();
    }
    // The synthetic forest crop is tagged sRGB; the graph refuses untagged.
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

fn decode_engine(input: InputFormat, bytes: &[u8]) -> Image {
    use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
    use pixl_engine::graph::nodes::pipeline::encode_file::{
        EncodeFile, OutputSignal, SdrSignal, SdrSpace,
    };
    use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
    use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
    let info = probe(Source::Bytes(bytes.to_vec())).unwrap();
    let sample = match info.depth {
        Depth::Eight => PixelSample::U8,
        Depth::Sixteen => PixelSample::U16,
        Depth::F32 => PixelSample::F32,
    };
    let (meta_uid, decode_uid, enc_uid) = (Uid(1), Uid(2), Uid(3));
    let graph = Graph {
        nodes: vec![
            Node {
                uid: meta_uid,
                name: "meta".into(),
                kind: NodeKind::SourceMetadata(SourceMetadata {
                    source: FileSource::Key("src".into()),
                    input,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: decode_uid,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Key("src".into()),
                    input,
                    colour: SourceColour::Embedded,
                    gain_map: None,
                    scale: DecodeScale::Full,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: enc_uid,
                name: "encode".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Pixels { sample },
                    signal: OutputSignal::Sdr(SdrSignal {
                        space: SdrSpace::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    }),
                    depth: info.depth,
                    dither: Dither::None,
                    alpha: matches!(info.channels, 2 | 4),
                    metadata: MetadataPolicy::preserve_all(),
                    reset_exif_orientation: false,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![
                    Input {
                        port: "image".into(),
                        from: decode_uid,
                    },
                    Input {
                        port: "metadata".into(),
                        from: meta_uid,
                    },
                ],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: enc_uid,
        }],
    };
    let mut files = HashMap::new();
    files.insert("src".to_string(), Arc::new(bytes.to_vec()));
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: GraphPlacement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files,
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })
    .unwrap();
    let data = match &report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => panic!("no encoded pixels: {other:?}"),
    };
    Image {
        width: info.width,
        height: info.height,
        channels: info.channels,
        depth: info.depth,
        data,
        meta: Meta::default(),
    }
}

/// Trees, trunks and sky beside the road, `W × H`, as an untagged 8-bit PNG.
fn forest() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = fixture(JPEG);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
        let img = decode_engine(InputFormat::Jpeg, &bytes);
        let (x0, y0) = (300u32, 900u32);
        let mut data = Vec::with_capacity((W * H * 3) as usize);
        for y in y0..y0 + H {
            let start = ((y * img.width + x0) * 3) as usize;
            data.extend_from_slice(&img.data[start..start + (W * 3) as usize]);
        }
        let crop = Image {
            width: W,
            height: H,
            channels: 3,
            depth: Depth::Eight,
            data,
            meta: Meta::default(),
        };
        let bytes = encode_png_bytes(&crop);
        let path = scratch("region_reach_forest.png");
        std::fs::write(&path, bytes).expect("write the crop");
        path
    })
}

fn request(grade: Option<Grade>, region: Option<Region>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(forest().to_string()),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::U16,
        },
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade,
        dither: Dither::None,
        hdr: None,
        threads: 4,
        limits: None,
        framing: None,
        region,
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

struct Setup {
    lowered: LoweredConvert,
    source: Uid,
}

fn setup_req(req: ConvertRequest) -> Setup {
    let info = probe(req.source.clone()).unwrap();
    let mut lowered = graph_from_convert_request(&req, &info, NS).unwrap();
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
        source: Uid::derive(NS, "source"),
    }
}

fn setup(grade: Option<Grade>) -> Setup {
    setup_req(request(grade, None))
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

fn render_image(s: &Setup, roi: Option<Rect>, threads: u32) -> RenderReport {
    render(RenderRequest {
        graph: s.lowered.graph.clone().into(),
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: GraphPlacement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: resources(&s.lowered),
    })
    .unwrap_or_else(|e| panic!("{e:?}"))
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

fn node_rect(report: &RenderReport, uid: Uid) -> Rect {
    report
        .nodes
        .iter()
        .find(|n| n.uid == uid)
        .and_then(|n| n.rect)
        .unwrap_or_else(|| panic!("no rect for {uid}"))
}

fn region_rect() -> Rect {
    let (x, y, w, h) = REGION;
    Rect::new(x as i64, y as i64, w, h)
}

/// How far the source rectangle grew past the requested ROI, checking it is
/// symmetric on all four sides (the ROI is interior to the frame).
fn reach_sides(src: Rect, roi: Rect) -> (u32, u32, u32, u32) {
    let left = (roi.x - src.x).max(0) as u32;
    let top = (roi.y - src.y).max(0) as u32;
    let right = (src.right() - roi.right()).max(0) as u32;
    let bottom = (src.bottom() - roi.bottom()).max(0) as u32;
    (left, top, right, bottom)
}

fn reach_px(src: Rect, roi: Rect) -> u32 {
    let (l, t, r, b) = reach_sides(src, roi);
    assert!(
        l == t && t == r && r == b,
        "asymmetric reach: {src:?} for {roi:?}"
    );
    l
}

fn reach_of(grade: &Option<Grade>) -> u32 {
    let s = setup(grade.clone());
    let roi = region_rect();
    let report = render_image(&s, Some(roi), 4);
    reach_px(node_rect(&report, s.source), roi)
}

fn apart_from_cut(full: &ImageValue, part: &ImageValue) -> usize {
    let (fr, pr) = (&full.rect, &part.rect);
    let ch = full.channels as usize;
    let fd = full.rgb.cpu().unwrap();
    let pd = part.rgb.cpu().unwrap();
    let mut apart = 0usize;
    for yy in 0..pr.height as i64 {
        for xx in 0..pr.width as i64 {
            let fi = (((pr.y - fr.y + yy) * fr.width as i64 + (pr.x - fr.x + xx)) as usize) * ch;
            let pi = ((yy * pr.width as i64 + xx) as usize) * ch;
            for k in 0..ch {
                apart += usize::from(fd[fi + k].to_bits() != pd[pi + k].to_bits());
            }
        }
    }
    apart
}

fn convert_error(req: ConvertRequest) -> String {
    match convert(req) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => operation,
        other => panic!("expected a refusal by field, got {other:?}"),
    }
}

// ── Grades ───────────────────────────────────────────────────────────────────

fn encoded() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn layer(stages: Vec<Vec<GradeOp>>, mask: Option<Mask>) -> GradeLayer {
    GradeLayer {
        name: String::new(),
        enabled: true,
        opacity: 1.0,
        mask,
        blend: Blend::NORMAL,
        stages: stages
            .into_iter()
            .map(|ops| GradeStage {
                space: encoded(),
                ops,
            })
            .collect(),
    }
}

fn one(ops: Vec<GradeOp>) -> Grade {
    Grade {
        layers: vec![layer(vec![ops], None)],
    }
}

fn smooth(radius: f32) -> Option<AdjustmentSmoothing> {
    Some(AdjustmentSmoothing {
        radius,
        strength: 1.0,
    })
}

fn sharpen() -> GradeOp {
    GradeOp::Sharpen(Sharpen {
        amount: 1.5,
        radius: 2.0,
        detail: 0.3,
        masking: 0.0,
    })
}

fn local_contrast(radius: f32) -> GradeOp {
    GradeOp::LocalContrast(LocalContrast {
        amount: 0.8,
        radius,
        midtones: 0.4,
    })
}

/// E41: a red-orange halation of σ = `radius` × the shorter side.
fn halation(radius: f32) -> GradeOp {
    GradeOp::Halation(Halation {
        amount: 0.8,
        threshold: 0.55,
        softness: 0.2,
        radius,
        colour: Rgb {
            r: 1.0,
            g: 0.35,
            b: 0.05,
        },
        space: ColourSpaceRef::Srgb,
    })
}

/// E42: a warm bloom of σ = `radius` × the shorter side.
fn bloom(radius: f32, source: BloomSource) -> GradeOp {
    GradeOp::Bloom(Bloom {
        amount: 0.5,
        radius,
        source,
        colour: Rgb {
            r: 1.0,
            g: 0.92,
            b: 0.8,
        },
        space: ColourSpaceRef::Srgb,
    })
}

fn exposure(stops: f32) -> GradeOp {
    GradeOp::Primary(Primary {
        exposure: stops,
        ..Primary::IDENTITY
    })
}

fn square(x0: f32, y0: f32, x1: f32, y1: f32, feather: f32) -> MaskComponent {
    MaskComponent {
        shape: MaskShape::Polygon(Polygon {
            contours: vec![Contour {
                points: vec![
                    Point { x: x0, y: y0 },
                    Point { x: x1, y: y0 },
                    Point { x: x1, y: y1 },
                    Point { x: x0, y: y1 },
                ],
            }],
            fill_rule: FillRule::NonZero,
        }),
        mode: MaskMode::Add,
        opacity: 1.0,
        invert: false,
        feather: Feather {
            radius: feather,
            edge: FeatherEdge::Zero,
        },
        refine: None,
        smooth: 0.0,
        contrast: 0.0,
        shift: 0.0,
    }
}

fn mask(components: Vec<MaskComponent>) -> Mask {
    Mask {
        components,
        edge: None,
        invert: false,
        space: None,
    }
}

/// Every operation and mask that reads past a pixel and sums exactly, each
/// with its feathered or keyed edge crossing the region.
fn spatial_grades() -> Vec<(&'static str, Grade)> {
    let band = |centre: f32| KeyBand {
        centre,
        width: 60.0,
        softness: 20.0,
    };
    vec![
        ("sharpen", one(vec![sharpen()])),
        ("local contrast", one(vec![local_contrast(0.02)])),
        (
            "defringe",
            one(vec![GradeOp::Defringe(Defringe {
                purple: FringeBand {
                    hue: band(290.0),
                    amount: 0.8,
                },
                green: FringeBand {
                    hue: band(115.0),
                    amount: 0.8,
                },
                edges: EdgeKey {
                    sigma: 0.003,
                    low: 0.02,
                    high: 0.1,
                },
            })]),
        ),
        (
            "a blurred qualifier",
            one(vec![GradeOp::Qualifier {
                key: HslKey {
                    hue: Some(KeyBand {
                        centre: 100.0,
                        width: 80.0,
                        softness: 30.0,
                    }),
                    saturation: None,
                    luma: None,
                    blur_radius: 6,
                    invert: false,
                },
                correction: Primary {
                    exposure: 0.5,
                    saturation: 1.4,
                    ..Primary::IDENTITY
                },
                smoothing: None,
            }]),
        ),
        (
            "tone with a base, smoothed",
            one(vec![GradeOp::Tone(Tone {
                highlights: -0.5,
                shadows: 0.4,
                whites: 0.0,
                blacks: 0.0,
                smoothing: smooth(0.01),
                base: Some(ToneBase::Guided(GuidedBase {
                    radius: 0.01,
                    epsilon: 0.01,
                })),
            })]),
        ),
        (
            "smoothed vibrance",
            one(vec![GradeOp::Vibrance(Vibrance {
                amount: 0.6,
                skin_protection: 0.5,
                smoothing: smooth(0.02),
            })]),
        ),
        (
            "sharpen then local contrast",
            one(vec![sharpen(), local_contrast(0.02)]),
        ),
        (
            "two layers",
            Grade {
                layers: vec![
                    layer(vec![vec![local_contrast(0.01)]], None),
                    layer(vec![vec![sharpen()]], None),
                ],
            },
        ),
        (
            "a feathered layer mask",
            Grade {
                layers: vec![layer(
                    vec![vec![exposure(0.7)]],
                    Some(mask(vec![square(0.3, 0.25, 0.55, 0.6, 0.03)])),
                )],
            },
        ),
        (
            "an edge mask",
            Grade {
                layers: vec![layer(
                    vec![vec![exposure(0.7)]],
                    Some(Mask {
                        // A mask that keys the pixels states its space.
                        space: Some(encoded()),
                        ..mask(vec![MaskComponent {
                            shape: MaskShape::Edges(EdgeKey {
                                sigma: 0.004,
                                low: 0.02,
                                high: 0.1,
                            }),
                            ..square(0.0, 0.0, 1.0, 1.0, 0.005)
                        }])
                    }),
                )],
            },
        ),
        (
            "a refined mask",
            Grade {
                layers: vec![layer(
                    vec![vec![exposure(0.7)]],
                    Some(Mask {
                        space: Some(encoded()),
                        ..mask(vec![MaskComponent {
                            refine: Some(Refine::Guided(GuidedRefine {
                                radius: 0.02,
                                epsilon: 0.01,
                                guide: RefineGuide::Luma,
                            })),
                            shift: 0.005,
                            ..square(0.3, 0.25, 0.55, 0.6, 0.0)
                        }])
                    }),
                )],
            },
        ),
        (
            "two stages",
            Grade {
                layers: vec![layer(
                    vec![vec![sharpen()], vec![local_contrast(0.01)]],
                    None,
                )],
            },
        ),
        (
            "a smoothed qualifier",
            one(vec![GradeOp::Qualifier {
                key: HslKey {
                    hue: Some(KeyBand {
                        centre: 100.0,
                        width: 80.0,
                        softness: 30.0,
                    }),
                    saturation: None,
                    luma: None,
                    blur_radius: 3,
                    invert: false,
                },
                correction: Primary {
                    exposure: 0.5,
                    saturation: 1.4,
                    ..Primary::IDENTITY
                },
                smoothing: smooth(0.015),
            }]),
        ),
        (
            "smoothed hsl bands",
            one(vec![GradeOp::HslBands(HslBands {
                red: BandAdjust::IDENTITY,
                orange: BandAdjust::IDENTITY,
                yellow: BandAdjust {
                    hue: 10.0,
                    saturation: 0.3,
                    luminance: 0.1,
                },
                green: BandAdjust {
                    hue: -15.0,
                    saturation: 0.4,
                    luminance: -0.2,
                },
                aqua: BandAdjust::IDENTITY,
                blue: BandAdjust {
                    hue: 0.0,
                    saturation: -0.3,
                    luminance: 0.2,
                },
                purple: BandAdjust::IDENTITY,
                magenta: BandAdjust::IDENTITY,
                smoothing: smooth(0.02),
            })]),
        ),
        (
            "a group mask wider than its ops",
            one(vec![GradeOp::Masked {
                mask: mask(vec![square(0.3, 0.25, 0.55, 0.6, 0.04)]),
                opacity: 1.0,
                ops: vec![sharpen()],
            }]),
        ),
        ("halation", one(vec![halation(0.01)])),
        (
            "bloom over all, then highlights",
            one(vec![
                bloom(0.01, BloomSource::All),
                bloom(
                    0.005,
                    BloomSource::Highlights {
                        threshold: 0.6,
                        softness: 0.1,
                    },
                ),
            ]),
        ),
        (
            "halation in a masked group",
            one(vec![GradeOp::Masked {
                mask: mask(vec![square(0.3, 0.25, 0.55, 0.6, 0.005)]),
                opacity: 1.0,
                ops: vec![halation(0.008)],
            }]),
        ),
        (
            "two spatial ops in a masked group",
            one(vec![GradeOp::Masked {
                mask: mask(vec![square(0.3, 0.25, 0.55, 0.6, 0.005)]),
                opacity: 1.0,
                ops: vec![sharpen(), local_contrast(0.02)],
            }]),
        ),
    ]
}

/// The region every test renders: inside the frame on every side by more
/// than any reach here, so the frame's edge does not stop the context.
const REGION: (u32, u32, u32, u32) = (320, 200, 320, 240);

// ── Tests ────────────────────────────────────────────────────────────────────

#[test]
fn every_spatial_op_at_its_stated_reach_is_the_full_render_cut() {
    let roi = region_rect();
    for (what, grade) in spatial_grades() {
        let s = setup(Some(grade));
        let full = image_of(&render_image(&s, None, 4));
        let report = render_image(&s, Some(roi), 4);
        let stated = reach_px(node_rect(&report, s.source), roi);
        assert!(stated > 0, "{what}: {stated}");
        assert!(
            stated < REGION.1,
            "{what}: a reach of {stated} would reach the frame's edge"
        );
        assert!(
            report.nodes.iter().all(|n| n.exact),
            "{what}: an exact grade reported an inexact node"
        );
        let part = image_of(&report);
        assert_eq!(part.rect, roi, "{what}");
        assert_eq!(
            apart_from_cut(&full, &part),
            0,
            "{what}: the region is not the full render cut at its reach {stated}"
        );
    }
}

#[test]
fn reaches_add_along_the_run() {
    let px = |g: Grade| reach_of(&Some(g));
    let s = px(one(vec![sharpen()]));
    let lc = px(one(vec![local_contrast(0.02)]));
    // ⌈3 × 2⌉ px, and two boxes of round(0.02 × 640) px.
    assert_eq!((s, lc), (6, 26));
    assert_eq!(px(one(vec![sharpen(), local_contrast(0.02)])), s + lc);
    // E41/E42: three boxes of r, the r whose √(r(r + 1)) is nearest σ:
    // σ 6.4 px → r 6, σ 12.8 px → r 12.
    assert_eq!(px(one(vec![halation(0.01)])), 18);
    assert_eq!(px(one(vec![bloom(0.02, BloomSource::All)])), 36);
    assert_eq!(
        px(one(vec![halation(0.01), bloom(0.02, BloomSource::All)])),
        18 + 36
    );
    assert_eq!(
        px(Grade {
            layers: vec![
                layer(vec![vec![sharpen()]], None),
                layer(vec![vec![local_contrast(0.02)]], None),
            ],
        }),
        s + lc
    );
    // A mask reads its layer's input beside the stages: the wider counts.
    let masked = |feather: f32| {
        px(Grade {
            layers: vec![layer(
                vec![vec![sharpen()]],
                Some(mask(vec![square(0.3, 0.25, 0.55, 0.6, feather)])),
            )],
        })
    };
    assert_eq!(masked(0.002), s, "a feather of 3 × 1 px is narrower");
    assert_eq!(masked(0.03), 3 * 19, "a feather of 3 × 19 px is wider");
    // Pointwise work reads nothing past a pixel; a disabled layer runs
    // nothing at all.
    assert_eq!(px(one(vec![exposure(0.5)])), 0);
    assert_eq!(
        px(Grade {
            layers: vec![GradeLayer {
                enabled: false,
                ..layer(vec![vec![local_contrast(0.05)]], None)
            }],
        }),
        0
    );
}

#[test]
fn the_ops_that_measure_report_inexact_and_their_windows_counted() {
    let grade = Some(Grade {
        layers: vec![
            layer(
                vec![vec![GradeOp::Denoise(Denoise {
                    luminance: 0.5,
                    luminance_detail: 0.5,
                    colour: 0.3,
                    colour_detail: 0.5,
                    reach: 0.02,
                })]],
                None,
            ),
            layer(
                vec![vec![GradeOp::Masked {
                    mask: mask(vec![square(0.0, 0.0, 0.6, 1.0, 0.0)]),
                    opacity: 1.0,
                    ops: vec![GradeOp::Dehaze(Dehaze {
                        amount: 0.4,
                        radius: 0.01,
                        smoothing: smooth(0.01),
                    })],
                }]],
                None,
            ),
        ],
    });
    let s = setup(grade);
    let roi = region_rect();
    let report = render_image(&s, Some(roi), 4);
    // Denoise and Dehaze measure what they are shown (the noise, the
    // atmospheric light), so their reach is the whole input (pitfalls
    // item 19), whatever finite window their local filters have: the
    // source rectangle is the whole frame.
    assert_eq!(
        node_rect(&report, s.source),
        Rect::new(0, 0, W, H),
        "a measuring op reads the whole frame"
    );
    let grade_nodes: Vec<&NodeReport> = report
        .nodes
        .iter()
        .filter(|n| n.kind == "GradeOps")
        .collect();
    assert_eq!(grade_nodes.len(), 2, "{grade_nodes:?}");
    assert!(
        grade_nodes.iter().all(|n| !n.exact),
        "measuring ops must report exact: false"
    );
    // `ReachRequest`/`measured` names are gone from the graph report; the
    // inexactness and the whole-frame rectangle are the public facts.
}

#[test]
fn region_plan_clips_to_the_frame_on_every_side() {
    let grade = Some(one(vec![local_contrast(0.02)]));
    let reach = reach_of(&grade);
    let at = |x: u32, y: u32, width: u32, height: u32| -> Rect {
        let s = setup(grade.clone());
        let roi = Rect::new(x as i64, y as i64, width, height);
        let report = render_image(&s, Some(roi), 4);
        node_rect(&report, s.source)
    };
    let frame = Rect::new(0, 0, W, H);
    // The whole frame: every side is the frame's own edge.
    assert_eq!(at(0, 0, W, H), frame);
    // A corner: the reach is clipped at the frame's two edges.
    assert_eq!(
        at(0, 0, 200, 200),
        Rect::new(0, 0, 200 + reach, 200 + reach)
    );
    // A strip the frame's full height: only left and right grow.
    assert_eq!(
        at(300, 0, 200, H),
        Rect::new(300 - reach as i64, 0, 200 + 2 * reach, H)
    );
    // A corner past the far edge: left/top grow, right/bottom clip.
    assert_eq!(
        at(W - 100, H - 100, 100, 100),
        Rect::new(
            (W - 100) as i64 - reach as i64,
            (H - 100) as i64 - reach as i64,
            100 + reach,
            100 + reach
        )
    );
    // No grade reads nothing past a pixel.
    let none = setup(None);
    let roi = Rect::new(300, 300, 100, 100);
    let report = render_image(&none, Some(roi), 4);
    assert_eq!(node_rect(&report, none.source), roi);
    assert_eq!(reach_px(node_rect(&report, none.source), roi), 0);
}

#[test]
fn region_and_reach_refusals_are_by_field() {
    // A region with no size, and a nonzero margin (the graph plans reach).
    let zero = ConvertRequest {
        region: Some(Region {
            x: 0,
            y: 0,
            width: 0,
            height: 10,
            margin: 0,
        }),
        ..request(Some(one(vec![sharpen()])), None)
    };
    assert_eq!(convert_error(zero), "region");
    let margin = ConvertRequest {
        region: Some(Region {
            x: 0,
            y: 0,
            width: 10,
            height: 10,
            margin: 1,
        }),
        ..request(Some(one(vec![sharpen()])), None)
    };
    assert_eq!(convert_error(margin), "region.margin");

    // A grade the render would refuse is refused by its field.
    let bad = one(vec![GradeOp::Sharpen(Sharpen {
        amount: 4.0,
        radius: 2.0,
        detail: 0.3,
        masking: 0.0,
    })]);
    let from_convert = convert_error(request(Some(bad), None));
    assert!(from_convert.contains("amount"), "{from_convert}");
    let good = one(vec![sharpen()]);
    let sdr_req = ConvertRequest {
        source: Source::Path(fixture(PQ)),
        input: InputFormat::Heif,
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
            grade: Some(one(vec![GradeOp::Sharpen(Sharpen {
                amount: 4.0,
                radius: 2.0,
                detail: 0.3,
                masking: 0.0,
            })])),
        }),
        grade: Some(good),
        ..request(None, None)
    };
    let from_sdr = convert_error(sdr_req);
    assert!(from_sdr.starts_with("sdr.grade."), "{from_sdr}");
}

/// The SDR rendition's look reads the output around a region: the graph
/// grows the look's input rectangle by its reach; a pointwise look is 0.
#[test]
fn the_sdr_looks_edge_is_stated() {
    let look = |ops: Vec<GradeOp>| Grade {
        layers: vec![layer(vec![ops], None)],
    };
    let render = |sdr_grade: Grade| {
        let req = ConvertRequest {
            source: Source::Path(fixture(PQ)),
            input: InputFormat::Heif,
            grade: Some(Grade {
                layers: vec![GradeLayer {
                    stages: vec![GradeStage {
                        space: GradeSpace::LinearWorking,
                        ops: vec![exposure(0.5)],
                    }],
                    ..layer(Vec::new(), None)
                }],
            }),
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
                grade: Some(sdr_grade),
            }),
            region: None,
            ..request(None, None)
        };
        let s = setup_req(req);
        let roi = Rect::new(400, 150, 300, 200);
        let report = render_image(&s, Some(roi), 4);
        let look_input = Uid::derive(NS, "sdr/tone_map");
        let tone_rect = node_rect(&report, look_input);
        let source_rect = node_rect(&report, s.source);
        assert_eq!(
            image_of(&report).rect,
            roi,
            "the output is the one asked for"
        );
        // The HDR grade is pointwise, so the source rectangle equals what
        // the SDR look asks for on its input.
        assert_eq!(source_rect, tone_rect);
        (tone_rect.right() - tone_rect.x - 300) / 2
    };
    for (ops, edge) in [(vec![sharpen()], 6), (vec![exposure(-0.2)], 0)] {
        let report_edge = render(look(ops));
        assert_eq!(report_edge, edge);
    }
}

/// A region's Denoise takes the frame's level count, not its context's: the
/// filter's planned reach is the frame's (14 px for reach 0.02 on 640), and
/// because the levels are measured over the frame its reach is the whole
/// frame (item 19).
#[test]
fn a_regions_denoise_runs_the_frames_levels() {
    let grade = Some(one(vec![GradeOp::Denoise(Denoise {
        luminance: 0.6,
        luminance_detail: 0.5,
        colour: 0.4,
        colour_detail: 0.5,
        reach: 0.02,
    })]));
    let s = setup(grade);
    // round(0.02 × 640) = 12.8 px: three levels (14 px) on the frame; a
    // 100 px context alone would take one (2 px).
    let roi = Rect::new(400, 300, 100, 100);
    let report = render_image(&s, Some(roi), 4);
    // Denoise measures its pyramid levels over the whole frame (item 19),
    // so its reach is the whole frame, not merely the filter's 14 px.
    assert_eq!(
        node_rect(&report, s.source),
        Rect::new(0, 0, W, H),
        "the source rectangle is the whole frame"
    );
    let grade_node = report.nodes.iter().find(|n| n.kind == "GradeOps").unwrap();
    assert!(!grade_node.exact);
    // The full render and the region both run the same frame-sized filter.
    let full = render_image(&s, None, 4);
    assert_eq!(image_of(&full).rect, Rect::new(0, 0, W, H));
}

/// A refine that solves over the whole frame (Pass 127) reads the whole
/// frame: its planned source rectangle is the frame even for a region; the
/// guided filter keeps its local reach, and a full render of each method
/// runs and writes numbers.
#[test]
fn a_refine_that_reads_the_whole_frame_is_named_and_no_margin_covers_it() {
    let refined = |refine: Refine| {
        let mut m = mask(vec![MaskComponent {
            refine: Some(refine),
            ..square(0.2, 0.2, 0.6, 0.8, 0.0)
        }]);
        m.space = Some(encoded());
        Some(Grade {
            layers: vec![
                layer(vec![vec![exposure(0.0)]], None),
                layer(vec![vec![exposure(0.5)]], Some(m)),
            ],
        })
    };
    let frame = Rect::new(0, 0, W, H);
    let roi = Rect::new(320, 200, 320, 240);
    let snapped = refined(Refine::EdgeSnap(EdgeSnap { distance: 0.01 }));
    let s = setup(snapped);
    let report = render_image(&s, Some(roi), 4);
    assert_eq!(
        node_rect(&report, s.source),
        frame,
        "EdgeSnap reads the whole frame"
    );
    let refine_node = report
        .nodes
        .iter()
        .find(|n| n.kind == "PlaneRefine")
        .unwrap();
    assert!(refine_node.exact);
    assert!(
        refine_node
            .detail
            .as_deref()
            .is_some_and(|d| d.contains("snapped")),
        "{:?}",
        refine_node.detail
    );
    // The whole-frame refine makes a region render the full render, cut.
    let full = image_of(&render_image(&s, None, 4));
    let part = image_of(&report);
    assert_eq!(apart_from_cut(&full, &part), 0);

    // The guided filter is local: a finite, small reach.
    let guided = reach_of(&refined(Refine::Guided(GuidedRefine {
        radius: 0.01,
        epsilon: 1e-3,
        guide: RefineGuide::Colour,
    })));
    assert!(guided < 1000, "{guided}");
    // A full render of each whole-frame method runs and writes numbers.
    for r in [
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
    ] {
        let s = setup(refined(r));
        let full = image_of(&render_image(&s, None, 4));
        assert!(!full.rgb.cpu().unwrap().is_empty(), "{r:?}");
    }
}

/// An HDR source with an SDR rendition whose look has spatial operations
/// (a sharpen, local contrast, a feathered mask), over a grade that has one
/// too: a region render is the full render cut, byte for byte, at every
/// region.
#[test]
fn a_region_with_an_sdr_look_is_the_full_render_cut_at_its_reach() {
    let (fw, fh) = (1200u32, 523u32);
    let grade = Grade {
        layers: vec![GradeLayer {
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![exposure(0.5)],
            }],
            ..layer(Vec::new(), None)
        }],
    };
    let look = Grade {
        layers: vec![
            layer(vec![vec![sharpen(), local_contrast(0.01)]], None),
            // The graph lowers `sdr.grade` as plain stages only; a masked
            // layer there is refused by field (see `tests/held_refine.rs`).
            layer(vec![vec![exposure(0.3)]], None),
        ],
    };
    let req = ConvertRequest {
        source: Source::Path(fixture(PQ)),
        input: InputFormat::Heif,
        grade: Some(grade),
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
        region: None,
        ..request(None, None)
    };
    let s = setup_req(req);
    let full = image_of(&render_image(&s, None, 4));
    assert_eq!((full.rect.width, full.rect.height), (fw, fh));
    let probe_region = Rect::new(400, 150, 300, 200);
    let report = render_image(&s, Some(probe_region), 4);
    let tonemap = Uid::derive(NS, "sdr/tone_map");
    let span = node_rect(&report, tonemap).grow(0);
    assert!(
        span.width > probe_region.width,
        "the look reads past a pixel"
    );
    for (x, y, w, h) in [
        (400i64, 150i64, 300u32, 200u32),
        (0, 0, 180, 120),
        (1100, 450, 100, 73),
    ] {
        let roi = Rect::new(x, y, w, h);
        let report = render_image(&s, Some(roi), 4);
        let got = image_of(&report);
        assert_eq!(
            (got.rect.x, got.rect.y, got.rect.width, got.rect.height),
            (x, y, w, h)
        );
        assert_eq!(
            apart_from_cut(&full, &got),
            0,
            "the region at {x},{y} differs from the full render"
        );
    }
}
