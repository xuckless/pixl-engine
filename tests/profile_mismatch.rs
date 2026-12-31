//! Item 79 (Pass 112): an embedded ICC profile that doesn't describe the
//! pixels' colour model is refused by field, before Little CMS is asked.
//!
//! Two fixtures, both made from `jpeg_test.jpeg` with profiles PIXL wrote
//! (`tests/images/README.md`): an RGB JPEG carrying a Gray profile, and a
//! grey PNG carrying an RGB one (Display P3). Every call that reads the
//! source's own description refuses them: `DecodeFile` by its `colour` field,
//! an overlay's `Still` by its own source. `convert` with `Assign` reads them,
//! and what it writes reads back. A missing fixture fails the test, it never
//! skips.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::measure::Measure as MeasureNode;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid,
    render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;

const RGB_GREY_ICC: &str = "rgb_grey_icc.jpg"; // 48x32 RGB, the Gray profile 'gray built-in'
const GREY_RGB_ICC: &str = "grey_rgb_icc.png"; // 48x32 grey, the RGB profile 'Display P3'
const BASE: &str = "test222.png"; // a valid base for the overlay

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

/// The two mismatched files: (path, input, what the refusal says).
fn mismatched() -> [(String, InputFormat, &'static str); 2] {
    [
        (
            fixture(RGB_GREY_ICC),
            InputFormat::Jpeg,
            "the embedded ICC profile ('gray built-in') describes Gray data, and the pixels are RGB",
        ),
        (
            fixture(GREY_RGB_ICC),
            InputFormat::Png,
            "the embedded ICC profile ('RGB built-in') describes RGB data, and the pixels are grey",
        ),
    ]
}

/// The refusal's detail, after checking it names `field` and says `what`.
fn refused<T: std::fmt::Debug>(r: Result<T, PixlError>, field: &str, what: &str) -> String {
    match r {
        Err(PixlError::InvalidRequest { field: f, detail }) => {
            assert_eq!(f, field, "{detail}");
            assert!(detail.contains(what), "{detail}");
            detail
        }
        other => panic!("expected InvalidRequest on `{field}`, got {other:?}"),
    }
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn request(source: &str, input: InputFormat, color: ColorPolicy) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
        metadata: MetadataPolicy::strip_all(),
        color,
        raw: None,
        upscaler: None,
        grade: None,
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

fn written(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

fn encode_detail(report: &ConvertGraphReport) -> &str {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output")
}

fn output_dims(report: &ConvertGraphReport) -> (u32, u32, u8) {
    let sizes = encode_detail(report)
        .split_whitespace()
        .nth(1)
        .expect("dimensions");
    let mut parts = sizes.split('×');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

/// `convert`'s source node refusal field (`nodes[<uid>].colour`).
fn convert_source_field() -> String {
    let namespace = Uid::derive(Uid(0), "convert");
    format!("nodes[{}].colour", Uid::derive(namespace, "source"))
}

fn empty_resources() -> Resources {
    Resources {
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
    }
}

/// A `DecodeFile` of `path` (node uid 1), then one node on its image.
fn decode_then(
    path: &str,
    input: InputFormat,
    second: NodeKind,
    name: &str,
) -> Result<pixl_engine::graph::RenderReport, PixlError> {
    let src = Uid(1);
    let next = Uid(2);
    render(RenderRequest {
        graph: Graph {
            nodes: vec![
                Node {
                    uid: src,
                    name: "source".into(),
                    kind: NodeKind::DecodeFile(DecodeFile {
                        source: FileSource::Path(path.to_string()),
                        input,
                        colour: SourceColour::Embedded,
                        gain_map: None,
                        scale: DecodeScale::Full,
                    }),
                    curves: Vec::new(),
                    inputs: Vec::new(),
                },
                Node {
                    uid: next,
                    name: name.into(),
                    kind: second,
                    curves: Vec::new(),
                    inputs: vec![Input {
                        port: "image".into(),
                        from: src,
                    }],
                },
            ],
            outputs: vec![Output {
                name: name.into(),
                from: next,
            }],
        },
        outputs: vec![name.into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources: empty_resources(),
    })
}

fn source_field() -> String {
    format!("nodes[{}].colour", Uid(1))
}

fn measure_knobs() -> Measure {
    Measure {
        at: MeasureAt::Working,
        domain: AnalysisDomain::Linear,
        bins: 256,
        percentiles: vec![50.0],
        clip_low: 0.0,
        clip_high: 1.0,
        hue_bins: 36,
        stride: 1,
        transparent: TransparentPixels::Exclude,
        noise: false,
        scopes: None,
    }
}

fn analysis_kind(kind: ImageAnalysisKind) -> NodeKind {
    NodeKind::ImageAnalysis(ImageAnalysis { analysis: kind })
}

/// The copy path (Preserve, no float pass) would have written the profile
/// as it is: a file whose description lies. Every other policy that reads
/// the profile is refused the same way.
#[test]
fn convert_refuses_a_profile_that_does_not_describe_the_pixels_by_color() {
    for (src, input, what) in mismatched() {
        for policy in [
            ColorPolicy::Preserve,
            ColorPolicy::ConvertTo {
                to: ColorSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
        ] {
            let detail = refused(
                convert(request(&src, input, policy)),
                &convert_source_field(),
                what,
            );
            assert!(detail.contains("SourceColour::Stated"), "{detail}");
        }
    }
}

/// `Assign` is the override: the file's claim is not read, the pixels are
/// what the caller states, and the file written reads back under Preserve.
#[test]
fn assign_states_what_the_pixels_are_and_its_output_reads_back() {
    for (src, input, to) in [
        (
            fixture(RGB_GREY_ICC),
            InputFormat::Jpeg,
            ColorSpaceRef::Srgb,
        ),
        (
            fixture(GREY_RGB_ICC),
            InputFormat::Png,
            ColorSpaceRef::GenericGray22,
        ),
    ] {
        let mut req = request(&src, input, ColorPolicy::Assign { to });
        req.metadata = MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        };
        let report = convert(req).unwrap();
        let (_, _, channels) = output_dims(&report);
        let mut again = request(&src, InputFormat::Png, ColorPolicy::Preserve);
        again.source = Source::Bytes(written(report));
        let back = convert(again).unwrap();
        let (w, h, back_channels) = output_dims(&back);
        assert_eq!((w, h), (48, 32));
        assert_eq!(back_channels, channels);
    }
}

/// The JPEG repack keeps the description bit for bit, so it is refused by
/// `encode`, pointing at a re-encode with Assign.
#[test]
fn the_jpeg_repack_refuses_a_profile_it_would_carry_unchanged() {
    let mut req = request(
        &fixture(RGB_GREY_ICC),
        InputFormat::Jpeg,
        ColorPolicy::Preserve,
    );
    req.encode = Encode::JxlJpegRepack {
        effort: 3,
        threads: 1,
    };
    req.metadata = MetadataPolicy::preserve_all();
    let detail = refused(
        transcode(req),
        "encode",
        "describes Gray data, and the pixels are RGB",
    );
    assert!(detail.contains("Encode::JxlLossless"), "{detail}");
}

/// Every graph reading call refuses by its source's `colour` field, before
/// the profile reaches Little CMS.
#[test]
fn decode_measure_and_analysis_refuse_by_source() {
    for (src, input, what) in mismatched() {
        let measure = decode_then(
            &src,
            input,
            NodeKind::Measure(MeasureNode {
                measure: measure_knobs(),
                signal: None,
            }),
            "measure",
        );
        let detail = refused(measure, &source_field(), what);
        assert!(detail.contains("SourceColour::Stated"), "{detail}");

        let upright = decode_then(
            &src,
            input,
            analysis_kind(ImageAnalysisKind::Upright {
                mode: UprightMode::Level,
                focal: 0.9,
            }),
            "analysis",
        );
        refused(upright, &source_field(), what);
    }
}

#[test]
fn the_suggestions_refuse_by_source() {
    for (src, input, what) in mismatched() {
        let cases = [
            ImageAnalysisKind::Upright {
                mode: UprightMode::Level,
                focal: 0.9,
            },
            ImageAnalysisKind::LateralCa {
                geometry: LensGeometry {
                    centre: Point { x: 0.5, y: 0.5 },
                    unit: RadiusUnit::HalfDiagonal,
                },
                model: LateralCaFit::Scale,
                planes: ChannelPlanes::Frame,
            },
            ImageAnalysisKind::HealSource {
                shape: SpotShape::Circle {
                    centre: Point { x: 0.5, y: 0.5 },
                    radius: 0.1,
                },
                feather: Feather::NONE,
                refine: None,
                score: HealSourceScore::Difference,
            },
        ];
        for kind in cases {
            refused(
                decode_then(&src, input, analysis_kind(kind), "analysis"),
                &source_field(),
                what,
            );
        }
    }
}

/// An overlay's own profile must describe its own pixels; the base is valid.
#[test]
fn an_overlay_is_refused_by_its_own_source() {
    let mut req = request(&fixture(BASE), InputFormat::Png, ColorPolicy::Preserve);
    req.overlays = Some(vec![Overlay {
        source: RasterRef::Png(fixture(GREY_RGB_ICC)),
        rect: OverlayRect {
            x: 0.1,
            y: 0.1,
            width: 0.2,
        },
        opacity: 1.0,
        blend: Blend::NORMAL,
        resampler: Resampler::Lanczos3,
    }]);
    let namespace = Uid::derive(Uid(0), "convert");
    let still = Uid::derive(namespace, "overlays[0]/still");
    let field = format!("nodes[{still}].key");
    let detail = refused(
        convert(req),
        &field,
        "describes RGB data, and the pixels are grey",
    );
    assert!(detail.contains("SourceColour::Stated"), "{detail}");
}

/// The model calls read their frame through one reader (`ai/frame.rs`), so
/// one check covers segment, the prompt embedding and faces.
#[cfg(feature = "enhance")]
mod models {
    use super::*;

    fn asset(name: &str) -> String {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/models")
            .join(name);
        assert!(
            path.exists(),
            "missing {}: run tests/models/fetch.sh",
            path.display()
        );
        path.to_string_lossy().into_owned()
    }

    fn runtime_library() -> String {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/models/onnxruntime/lib");
        for name in [
            "libonnxruntime.dylib",
            "libonnxruntime.so",
            "onnxruntime.dll",
        ] {
            let candidate = dir.join(name);
            if candidate.exists() {
                return candidate.to_string_lossy().into_owned();
            }
        }
        panic!(
            "no ONNX Runtime library under {}: run tests/models/fetch.sh",
            dir.display()
        );
    }

    fn model(name: &str) -> ModelRef {
        ModelRef::Onnx(OnnxModel {
            model_path: asset(name),
            runtime_library: runtime_library(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: 4,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        })
    }

    const FIXED: SegmentSize = SegmentSize::Fixed {
        width: 64,
        height: 64,
    };

    #[test]
    fn segment_the_prompt_embedding_and_faces_refuse_by_source() {
        for (src, input, what) in mismatched() {
            let cases = [
                ImageAnalysisKind::Segment(SegmentFrame {
                    region: None,
                    segmenter: Segmenter::Classes(ClassSegmenter {
                        model: model("synthetic/identity1_nchw_f32.onnx"),
                        model_space: ModelSpace::Srgb,
                        input: TensorSpec::nchw_rgb_unit("input"),
                        scale: InputScale::Unit,
                        size: FIXED,
                        fit: SegmentFit::Stretch,
                        resampler: Resampler::Nearest,
                        outputs: vec![PlaneSource {
                            tensor: "output".into(),
                            layout: TensorLayout::Nchw,
                            activation: Activation::None,
                            quantity: PlaneQuantity::Coverage,
                            planes: vec![PlaneName {
                                indices: vec![0],
                                name: "red".into(),
                            }],
                        }],
                    }),
                    upsample: PlaneUpsample::Resample {
                        kernel: Resampler::Nearest,
                    },
                    refine: None,
                    bounds_at: None,
                    png: PlanePng {
                        compression: PngCompression::Fast,
                        filter: PngFilter::NoFilter,
                    },
                    plane_longest: None,
                }),
                ImageAnalysisKind::PromptEmbedding {
                    encoder: PromptEncoder {
                        model: model("synthetic/sam_encoder_pool.onnx"),
                        model_space: ModelSpace::Srgb,
                        input: TensorSpec::nchw_rgb_unit("image"),
                        scale: InputScale::Unit,
                        size: FIXED,
                        fit: SegmentFit::Stretch,
                        resampler: Resampler::Bilinear,
                        embedding: vec![
                            "high_res_feats_0".into(),
                            "high_res_feats_1".into(),
                            "image_embed".into(),
                        ],
                    },
                    guide: false,
                },
                ImageAnalysisKind::Faces(FacesFrame {
                    region: None,
                    detector: FaceDetector {
                        model: model("face_detection_yunet_2023mar.onnx"),
                        decoder: FaceDecoder::YuNet2023,
                        model_space: ModelSpace::Srgb,
                        grid: 640,
                        resampler: Resampler::Bilinear,
                        score: 0.9,
                        nms_iou: 0.3,
                        top_k: 5000,
                        max_faces: 64,
                    },
                    landmarks: None,
                }),
            ];
            for kind in cases {
                refused(
                    decode_then(&src, input, analysis_kind(kind), "analysis"),
                    &source_field(),
                    what,
                );
            }
        }
    }
}
