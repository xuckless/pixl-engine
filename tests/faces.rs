//! `faces()`: YuNet, Face Mesh v2 and the blendshapes, against the
//! reference Pass 95e made once in the dev container
//! (`tests/fixtures/faces_reference.py` → `tests/images/faces/reference.json`):
//! OpenCV's own `FaceDetectorYN`, and the Python pipeline the bars measured.
//!
//! The photographs are public domain (`tests/images/faces/SOURCES.md`), each
//! at most 640 on its longer side, so the fit into YuNet's 640² grid moves no
//! pixel and the engine and OpenCV see the same samples. The bars were set
//! before the code.
//!
//! Needs the `enhance` feature and `sh tests/models/fetch.sh`; a missing
//! asset fails the test, it never skips.

#![cfg(feature = "enhance")]

use pixl_engine::graph::Placement;
use pixl_engine::graph::Value as GraphValue;
use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::framing::Framing as FramingNode;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

fn bare(mut e: PixlError) -> PixlError {
    match &mut e {
        PixlError::InvalidRequest { field, .. } => {
            if let Some(rest) = field.strip_prefix("nodes[")
                && let Some(end) = rest.find("].")
            {
                *field = rest[end + 2..].to_string();
            }
        }
        PixlError::Cancelled { stage } if stage.starts_with("nodes[") => {
            *stage = "decode".into();
        }
        _ => {}
    }
    e
}

fn resources(files: HashMap<String, Arc<Vec<u8>>>, sessions: Vec<Arc<ModelSession>>) -> Resources {
    Resources {
        stills: HashMap::new(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files,
        model_sessions: sessions,
        fonts: HashMap::new(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    }
}

fn add_node(nodes: &mut Vec<Node>, path: &str, kind: NodeKind, inputs: &[(&str, Uid)]) -> Uid {
    let uid = Uid::derive(Uid(91), path);
    nodes.push(Node {
        uid,
        name: path.into(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: inputs
            .iter()
            .map(|(port, from)| Input {
                port: (*port).into(),
                from: *from,
            })
            .collect(),
    });
    uid
}

#[derive(Clone)]
struct SegmentRequest {
    source: Source,
    input: InputFormat,
    raw: Option<RawMode>,
    gain_map: Option<GainMapMode>,
    orientation: Orientation,
    lens: Option<LensCorrection>,
    region: Option<Region>,
    segmenter: Segmenter,
    upsample: PlaneUpsample,
    refine: Option<Refine>,
    png: PlanePng,
    threads: u32,
    limits: Option<Limits>,
    sessions: Vec<Arc<ModelSession>>,
    bounds_at: Option<f32>,
    plane_longest: Option<u32>,
    cancel: Option<Arc<CancelToken>>,
}

#[allow(clippy::too_many_arguments)]
fn source_chain(
    nodes: &mut Vec<Node>,
    files: &mut HashMap<String, Arc<Vec<u8>>>,
    source: Source,
    input: InputFormat,
    raw: Option<&RawMode>,
    gain_map: Option<&GainMapMode>,
    orientation: Orientation,
    lens: Option<&LensCorrection>,
    cancel: Option<&Arc<CancelToken>>,
    what: &str,
) -> Result<Uid, PixlError> {
    if cancel.is_some_and(|t| t.is_cancelled()) {
        return Err(PixlError::Cancelled {
            stage: "decode".into(),
        });
    }
    let probe_source = source.clone();
    let file = match source {
        Source::Path(p) => FileSource::Path(p),
        Source::Bytes(b) => {
            files.insert("src".into(), Arc::new(b));
            FileSource::Key("src".into())
        }
    };
    let mut info = None;
    let mut cur = match (raw, input) {
        (Some(RawMode::EmbeddedPreview), InputFormat::Raw) => add_node(
            nodes,
            "source",
            NodeKind::RawEmbeddedPreview(RawEmbeddedPreview {
                source: file,
                colour: SourceColour::Embedded,
                scale: DecodeScale::Full,
            }),
            &[],
        ),
        (
            Some(RawMode::Develop {
                scaling,
                demosaic,
                white_balance,
                calibrate,
                srgb_gamma,
                crop,
                resolution,
                colour,
                dng_opcodes,
            }),
            InputFormat::Raw,
        ) => {
            let decode = add_node(
                nodes,
                "raw/decode",
                NodeKind::RawDecode(RawDecode {
                    source: file,
                    dng_opcodes: *dng_opcodes,
                    frame: RawFrame {
                        crop: *crop,
                        resolution: *resolution,
                        upright: true,
                    },
                }),
                &[],
            );
            add_node(
                nodes,
                "raw/develop",
                NodeKind::RawDevelop(RawDevelop {
                    mode: RawDevelopMode::Clamped {
                        scaling: *scaling,
                        demosaic: *demosaic,
                        white_balance: *white_balance,
                        calibrate: *calibrate,
                        srgb_gamma: *srgb_gamma,
                        colour: colour.clone(),
                    },
                    colour: SourceColour::Embedded,
                }),
                &[("mosaic", decode)],
            )
        }
        (Some(RawMode::Scene { .. }), InputFormat::Raw) => {
            return Err(PixlError::InvalidRequest {
                field: "raw".into(),
                detail: format!(
                    "{what} reads display-referred pixels — develop with RawMode::Develop or RawMode::EmbeddedPreview"
                ),
            });
        }
        (Some(_), _) => {
            return Err(PixlError::InvalidRequest {
                field: "raw".into(),
                detail: format!("a raw mode only applies to a RAW source, but input is {input:?}"),
            });
        }
        (None, InputFormat::Raw) => {
            return Err(PixlError::InvalidRequest {
                field: "raw".into(),
                detail: "a RAW source cannot be analysed without a raw mode".into(),
            });
        }
        (None, input) => {
            let p = probe(probe_source)?;
            if p.transfer != SignalTransfer::Sdr {
                return Err(PixlError::Unsupported {
                    operation: format!("{what} of an hdr source"),
                    detail: "the source is HDR; this analysis reads display-referred pixels — tone map it to SDR first".into(),
                });
            }
            let colour = if p.has_icc || p.has_cicp {
                SourceColour::Embedded
            } else {
                SourceColour::Stated {
                    space: ColourSpaceRef::Srgb,
                }
            };
            let gain_map = gain_map.map(|m| match m {
                GainMapMode::Base => SourceGainMap::Base,
                GainMapMode::Apply { headroom_stops, .. } => SourceGainMap::Apply {
                    headroom_stops: *headroom_stops,
                },
            });
            info = Some(p);
            add_node(
                nodes,
                "source",
                NodeKind::DecodeFile(DecodeFile {
                    source: file,
                    input,
                    colour,
                    gain_map,
                    scale: DecodeScale::Full,
                }),
                &[],
            )
        }
    };
    if orientation != Orientation::Normal {
        cur = add_node(
            nodes,
            "framing",
            NodeKind::Framing(FramingNode {
                exif_orientation_reset: false,
                framing: Framing {
                    orientation,
                    rotate_degrees: 0.0,
                    rotate_resampler: Resampler::Lanczos3,
                    crop: None,
                    transform: None,
                    outside: None,
                },
            }),
            &[("image", cur)],
        );
    }
    if let Some(lens) = lens {
        let channels = match &info {
            Some(i) if matches!(i.channels, 1 | 2) => 1,
            _ => 3,
        };
        cur = add_node(
            nodes,
            "lens",
            NodeKind::LensCorrection(LensNode {
                lens: lens.clone(),
                channels,
            }),
            &[("image", cur)],
        );
    }
    Ok(cur)
}

fn segment(r: SegmentRequest) -> Result<SegmentReport, PixlError> {
    let SegmentRequest {
        source,
        input,
        raw,
        gain_map,
        orientation,
        lens,
        region,
        segmenter,
        upsample,
        refine,
        png,
        threads,
        limits,
        sessions,
        bounds_at,
        plane_longest,
        cancel,
    } = r;
    let mut nodes = Vec::new();
    let mut files = HashMap::new();
    let image = source_chain(
        &mut nodes,
        &mut files,
        source,
        input,
        raw.as_ref(),
        gain_map.as_ref(),
        orientation,
        lens.as_ref(),
        cancel.as_ref(),
        "segment",
    )?;
    let analysis = add_node(
        &mut nodes,
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysis {
            analysis: ImageAnalysisKind::Segment(SegmentFrame {
                region,
                segmenter,
                upsample,
                refine,
                bounds_at,
                png,
                plane_longest,
            }),
        }),
        &[("image", image)],
    );
    let graph = Graph {
        nodes,
        outputs: vec![Output {
            name: "analysis".into(),
            from: analysis,
        }],
    };
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["analysis".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits,
        cancel,
        cache: None,
        resources: resources(files, sessions),
    })
    .map_err(bare)?;
    match &report.outputs[0].1 {
        GraphValue::Measurement(m) => {
            m.downcast_ref::<SegmentReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not SegmentReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("the analysis output is {other:?}, not a Measurement"),
        }),
    }
}

#[derive(Clone)]
struct FaceRequest {
    source: Source,
    input: InputFormat,
    raw: Option<RawMode>,
    gain_map: Option<GainMapMode>,
    orientation: Orientation,
    lens: Option<LensCorrection>,
    region: Option<Region>,
    detector: FaceDetector,
    landmarks: Option<FaceLandmarker>,
    threads: u32,
    limits: Option<Limits>,
    sessions: Vec<Arc<ModelSession>>,
    cancel: Option<Arc<CancelToken>>,
}

fn faces(r: FaceRequest) -> Result<FaceReport, PixlError> {
    let FaceRequest {
        source,
        input,
        raw,
        gain_map,
        orientation,
        lens,
        region,
        detector,
        landmarks,
        threads,
        limits,
        sessions,
        cancel,
    } = r;
    let mut nodes = Vec::new();
    let mut files = HashMap::new();
    let image = source_chain(
        &mut nodes,
        &mut files,
        source,
        input,
        raw.as_ref(),
        gain_map.as_ref(),
        orientation,
        lens.as_ref(),
        cancel.as_ref(),
        "faces",
    )?;
    let analysis = add_node(
        &mut nodes,
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysis {
            analysis: ImageAnalysisKind::Faces(FacesFrame {
                region,
                detector,
                landmarks,
            }),
        }),
        &[("image", image)],
    );
    let graph = Graph {
        nodes,
        outputs: vec![Output {
            name: "analysis".into(),
            from: analysis,
        }],
    };
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["analysis".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits,
        cancel,
        cache: None,
        resources: resources(files, sessions),
    })
    .map_err(bare)?;
    match &report.outputs[0].1 {
        GraphValue::Measurement(m) => {
            m.downcast_ref::<FaceReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not FaceReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("the analysis output is {other:?}, not a Measurement"),
        }),
    }
}
fn encode_png_image(img: &Image, compression: PngCompression, filter: PngFilter) -> Vec<u8> {
    let color_type = match img.channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        n => panic!("png channels {n}"),
    };
    let mut info = png::Info::default();
    info.width = img.width;
    info.height = img.height;
    info.color_type = color_type;
    info.bit_depth = match img.depth {
        Depth::Eight => png::BitDepth::Eight,
        Depth::Sixteen => png::BitDepth::Sixteen,
        Depth::F32 => panic!("f32 png"),
    };
    let mut out = Vec::new();
    let mut encoder = png::Encoder::with_info(&mut out, info).unwrap();
    encoder.set_compression(match compression {
        PngCompression::Fast => png::Compression::Fast,
        PngCompression::Balanced => png::Compression::Balanced,
        PngCompression::Best => png::Compression::High,
    });
    encoder.set_filter(match filter {
        PngFilter::NoFilter => png::Filter::NoFilter,
        PngFilter::Sub => png::Filter::Sub,
        PngFilter::Up => png::Filter::Up,
        PngFilter::Average => png::Filter::Avg,
        PngFilter::Paeth => png::Filter::Paeth,
        PngFilter::Adaptive => png::Filter::Adaptive,
    });
    let mut writer = encoder.write_header().unwrap();
    if img.depth == Depth::Sixteen && cfg!(target_endian = "little") {
        let mut be = img.data.clone();
        for pair in be.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        writer.write_image_data(&be).unwrap();
    } else {
        writer.write_image_data(&img.data).unwrap();
    }
    writer.finish().unwrap();
    out
}

fn decode_png(png_bytes: &[u8]) -> Image {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buf).unwrap();
    buf.truncate(frame.buffer_size());
    let info = reader.info();
    let channels = match frame.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => panic!("expanded PNG has no palette"),
    };
    let depth = match frame.bit_depth {
        png::BitDepth::Eight => Depth::Eight,
        png::BitDepth::Sixteen => Depth::Sixteen,
        other => panic!("png bit depth {other:?}"),
    };
    let mut data = buf;
    if depth == Depth::Sixteen && cfg!(target_endian = "little") {
        for pair in data.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    Image {
        width: info.width,
        height: info.height,
        channels,
        depth,
        data,
        meta: Meta::default(),
    }
}

const PHOTOS: [&str; 3] = ["artemis2_crew.png", "cristoforetti.png", "melvin_dogs.png"];

fn root(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn photo(name: &str) -> String {
    let path = root("tests/images/faces").join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn asset(name: &str) -> String {
    let path = root("tests/models").join(name);
    assert!(
        path.exists(),
        "missing {}: run tests/models/fetch.sh to download the models and ONNX Runtime",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn runtime_library() -> String {
    let dir = root("tests/models/onnxruntime/lib");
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

fn detector() -> FaceDetector {
    FaceDetector {
        model: model("face_detection_yunet_2023mar.onnx"),
        decoder: FaceDecoder::YuNet2023,
        model_space: ModelSpace::Srgb,
        grid: 640,
        resampler: Resampler::Bilinear,
        score: 0.9,
        nms_iou: 0.3,
        top_k: 5000,
        max_faces: 64,
    }
}

fn landmarker() -> FaceLandmarker {
    FaceLandmarker {
        model: model("face_landmarks.onnx"),
        decoder: LandmarkDecoder::FaceMeshV2,
        crop_scale: 1.5,
        blendshapes: Some(model("face_blendshapes.onnx")),
    }
}

fn request(source: Source, landmarks: Option<FaceLandmarker>, threads: u32) -> FaceRequest {
    FaceRequest {
        source,
        input: InputFormat::Png,
        raw: None,
        gain_map: None,
        orientation: Orientation::Normal,
        lens: None,
        region: None,
        detector: detector(),
        landmarks,
        threads,
        limits: None,
        sessions: Vec::new(),
        cancel: None,
    }
}

fn reference() -> Value {
    let path = root("tests/images/faces/reference.json");
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn row(f: &Face) -> Vec<f64> {
    let mut r: Vec<f64> = f.bounds.iter().map(|&v| v as f64).collect();
    for k in f.keypoints {
        r.extend([k[0] as f64, k[1] as f64]);
    }
    r
}

/// Bar 1 (decode parity): the same faces as OpenCV's `FaceDetectorYN`, in
/// its order, boxes and keypoints to 1e-3 px and scores to 1e-5 (ONNX Runtime
/// against OpenCV's network measured 2.4e-4 px in Pass 95e).
#[test]
fn the_faces_are_opencvs() {
    let r = reference();
    let mut total = 0;
    for name in PHOTOS {
        let want = r["images"][name].as_array().unwrap();
        let got = faces(request(Source::Path(photo(name)), None, 4)).unwrap();
        assert_eq!(got.faces.len(), want.len(), "{name}: face count");
        for (f, w) in got.faces.iter().zip(want) {
            let w = floats(&w["face"]);
            let worst = row(f)
                .iter()
                .zip(&w[..14])
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);
            println!(
                "{name}: box/keypoint {worst:e} px, score {:e}",
                (f.score as f64 - w[14]).abs()
            );
            assert!(worst <= 1e-3, "{name}: box/keypoint off by {worst:e} px");
            let ds = (f.score as f64 - w[14]).abs();
            assert!(ds <= 1e-5, "{name}: score off by {ds:e}");
        }
        assert_eq!(
            (got.frame_width.max(got.frame_height), got.grid),
            (640, 640)
        );
        total += got.faces.len();
    }
    assert!(
        total >= 6,
        "the photographs hold at least six faces between them, found {total}"
    );
}

/// Bar 2: landmarks against the Python pipeline the bars measured (mean
/// 0.5 px, worst 2 px), blendshapes to 0.02 — room for `warp`'s bilinear
/// against torch's `grid_sample`, and for a detection 1e-3 px apart.
#[test]
fn the_landmarks_and_blendshapes_are_the_measured_pipelines() {
    let r = reference();
    for name in PHOTOS {
        let want = r["images"][name].as_array().unwrap();
        let got = faces(request(Source::Path(photo(name)), Some(landmarker()), 4)).unwrap();
        assert_eq!(got.faces.len(), want.len(), "{name}");
        for (i, (f, w)) in got.faces.iter().zip(want).enumerate() {
            let marks = f.landmarks.as_ref().unwrap();
            assert_eq!(marks.len(), 478);
            let ref_marks: Vec<Vec<f64>> = w["landmarks"]
                .as_array()
                .unwrap()
                .iter()
                .map(floats)
                .collect();
            let d: Vec<f64> = marks
                .iter()
                .zip(&ref_marks)
                .map(|(m, r)| ((m[0] as f64 - r[0]).powi(2) + (m[1] as f64 - r[1]).powi(2)).sqrt())
                .collect();
            let mean = d.iter().sum::<f64>() / d.len() as f64;
            let worst = d.iter().copied().fold(0f64, f64::max);
            println!("{name} face {i}: landmarks mean {mean:.4} px, worst {worst:.4} px");
            assert!(
                mean <= 0.5 && worst <= 2.0,
                "{name} face {i}: landmarks mean {mean:.3} px, worst {worst:.3} px"
            );
            let shapes = f.blendshapes.as_ref().unwrap();
            assert_eq!(shapes.len(), 52);
            let bw = floats(&w["blendshapes"]);
            let worst = shapes
                .iter()
                .zip(&bw)
                .map(|(s, b)| (s.score as f64 - b).abs())
                .fold(0f64, f64::max);
            println!("{name} face {i}: blendshapes worst {worst:.5}");
            assert!(
                worst <= 0.02,
                "{name} face {i}: a blendshape off by {worst:.4}"
            );
            assert!(shapes.iter().all(|s| (0.0..=1.0).contains(&s.score)));
            // Every outline is a valid mask polygon, the subject's left eye on
            // the image's right of these upright faces (item 78).
            let o = f.outlines.as_ref().unwrap();
            let mean_x = |p: &Polygon| {
                p.contours[0].points.iter().map(|q| q.x as f64).sum::<f64>()
                    / p.contours[0].points.len() as f64
            };
            assert!(
                mean_x(&o.left_eye) > mean_x(&o.right_eye),
                "{name} face {i}: sidedness"
            );
            for p in [
                &o.left_eye,
                &o.right_eye,
                &o.left_brow,
                &o.right_brow,
                &o.lips,
                &o.inner_mouth,
                &o.oval,
            ] {
                assert!(
                    p.contours
                        .iter()
                        .flat_map(|c| &c.points)
                        .all(|q| (0.0..=1.0).contains(&q.x) && (0.0..=1.0).contains(&q.y))
                );
            }
        }
    }
}

/// Bar 3: the thread count changes nothing, bit for bit.
#[test]
fn threads_change_nothing() {
    for name in PHOTOS {
        let one = faces(request(Source::Path(photo(name)), Some(landmarker()), 1)).unwrap();
        let eight = faces(request(Source::Path(photo(name)), Some(landmarker()), 8)).unwrap();
        assert_eq!(one.faces, eight.faces, "{name}");
    }
}

/// Bar 4: faces in a region are the faces of the same pixels cut to a file,
/// moved by the region's corner, to 1e-3 px.
#[test]
fn a_region_is_its_pixels_cut() {
    let bytes = std::fs::read(photo("artemis2_crew.png")).unwrap();
    let img = decode_png(&bytes);
    let (x, y, w, h) = (64u32, 96u32, 400u32, 360u32);
    let ch = img.channels as usize;
    let mut data = Vec::new();
    for row in y..y + h {
        let at = (row as usize * img.width as usize + x as usize) * ch;
        data.extend_from_slice(&img.data[at..at + w as usize * ch]);
    }
    let cut = Image {
        width: w,
        height: h,
        data,
        ..img.clone()
    };
    let cut_png = encode_png_image(&cut, PngCompression::Fast, PngFilter::NoFilter);
    let mut whole = request(Source::Path(photo("artemis2_crew.png")), None, 4);
    whole.region = Some(Region {
        x,
        y,
        width: w,
        height: h,
        margin: 0,
    });
    let a = faces(whole).unwrap();
    let b = faces(request(Source::Bytes(cut_png), None, 4)).unwrap();
    assert!(!a.faces.is_empty());
    assert_eq!(a.faces.len(), b.faces.len());
    assert_eq!(
        a.shown,
        MaskBounds {
            x,
            y,
            width: w,
            height: h
        }
    );
    for (fa, fb) in a.faces.iter().zip(&b.faces) {
        // Row: x, y, width, height, then five (x, y) keypoints. Every x and y
        // moves by the region's corner; the size does not.
        let (ra, mut rb) = (row(fa), row(fb));
        for (k, v) in rb.iter_mut().enumerate() {
            match k {
                2 | 3 => {}
                k if k % 2 == 0 => *v += x as f64,
                _ => *v += y as f64,
            }
        }
        let worst = ra
            .iter()
            .zip(&rb)
            .map(|(p, q)| (p - q).abs())
            .fold(0f64, f64::max);
        assert!(worst <= 1e-3, "region off by {worst:e} px");
        // The two paths resize differently (a rectangle of the frame, a whole
        // file), so the score is held to bar 1's 1e-5, not to the bit.
        let ds = (fa.score - fb.score).abs();
        assert!(ds <= 1e-5, "region score off by {ds:e}");
    }
    // A region past the frame is refused by name.
    let mut out = request(Source::Path(photo("artemis2_crew.png")), None, 4);
    out.region = Some(Region {
        x: 500,
        y: 0,
        width: 100,
        height: 100,
        margin: 0,
    });
    assert!(
        matches!(faces(out), Err(PixlError::InvalidRequest { field, .. }) if field == "region")
    );
}

/// A region that is exactly the whole frame is no region, bit for bit
/// (0.21.0, OBS-6): without landmarks it is shown through the whole frame's
/// resize, as `region: None` is (before 0.21.0 it went through the
/// rectangle's resize and its bytes could differ); with landmarks both keep
/// the frame and were already the same path.
#[test]
fn a_region_that_is_the_whole_frame_is_no_region() {
    for name in PHOTOS {
        let bytes = std::fs::read(photo(name)).unwrap();
        let img = decode_png(&bytes);
        for landmarks in [None, Some(landmarker())] {
            let none = faces(request(Source::Path(photo(name)), landmarks.clone(), 4)).unwrap();
            let mut whole = request(Source::Path(photo(name)), landmarks.clone(), 4);
            whole.region = Some(Region {
                x: 0,
                y: 0,
                width: img.width,
                height: img.height,
                margin: 0,
            });
            let whole = faces(whole).unwrap();
            assert_eq!(
                none.faces,
                whole.faces,
                "{name}, landmarks {}",
                landmarks.is_some()
            );
            assert_eq!(none.shown, whole.shown, "{name}");
        }
    }
}

/// The graphs against their descriptions, refused by field.
#[test]
fn a_graph_that_is_not_its_description_is_refused_by_field() {
    let field = |r: FaceRequest| match faces(r) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    };
    let mut r = request(Source::Path(photo("cristoforetti.png")), None, 4);
    r.detector.grid = 320;
    assert_eq!(field(r), "detector.grid");
    let mut r = request(Source::Path(photo("cristoforetti.png")), None, 4);
    r.detector.model = model("face_landmarks.onnx");
    assert_eq!(field(r), "detector.grid");
    let mut l = landmarker();
    l.model = model("face_blendshapes.onnx");
    assert_eq!(
        field(request(
            Source::Path(photo("cristoforetti.png")),
            Some(l),
            4
        )),
        "landmarks.decoder"
    );
    let mut l = landmarker();
    l.blendshapes = Some(model("face_detection_yunet_2023mar.onnx"));
    assert_eq!(
        field(request(
            Source::Path(photo("cristoforetti.png")),
            Some(l),
            4
        )),
        "landmarks.blendshapes"
    );
}

/// `PlaneName::indices`: a plane summed from two classes is the sum of the
/// two one-class planes, to one 16-bit step (Selfie Multiclass, softmax).
#[test]
fn a_plane_of_two_classes_is_their_sum() {
    let seg = |planes: Vec<PlaneName>| SegmentRequest {
        source: Source::Path(photo("cristoforetti.png")),
        input: InputFormat::Png,
        raw: None,
        gain_map: None,
        orientation: Orientation::Normal,
        lens: None,
        region: None,
        segmenter: Segmenter::Classes(ClassSegmenter {
            model: model("selfie_multiclass_256x256.onnx"),
            model_space: ModelSpace::Srgb,
            input: TensorSpec {
                name: "input_29".into(),
                layout: TensorLayout::Nhwc,
                order: ChannelOrder::Rgb,
                element: TensorElement::F32,
                mean: Rgb {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                },
                std: Rgb {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                },
            },
            scale: InputScale::Unit,
            size: SegmentSize::Fixed {
                width: 256,
                height: 256,
            },
            fit: SegmentFit::Stretch,
            resampler: Resampler::Bilinear,
            outputs: vec![PlaneSource {
                tensor: "Identity".into(),
                layout: TensorLayout::Nhwc,
                activation: Activation::Softmax,
                quantity: PlaneQuantity::Coverage,
                planes,
            }],
        }),
        upsample: PlaneUpsample::Resample {
            kernel: Resampler::Bilinear,
        },
        refine: None,
        bounds_at: None,
        png: PlanePng {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        threads: 4,
        limits: None,
        sessions: Vec::new(),
        plane_longest: None,
        cancel: None,
    };
    let name = |indices: Vec<u32>, n: &str| PlaneName {
        indices,
        name: n.into(),
    };
    let report = segment(seg(vec![
        name(vec![1], "hair"),
        name(vec![3], "face"),
        name(vec![1, 3], "head"),
    ]))
    .unwrap();
    let values = |png: &[u8]| -> Vec<i32> {
        let img = decode_png(png);
        img.data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes([c[0], c[1]]) as i32)
            .collect()
    };
    let (hair, face, head) = (
        values(&report.planes[0].png),
        values(&report.planes[1].png),
        values(&report.planes[2].png),
    );
    assert_eq!(report.planes[2].indices, vec![1, 3]);
    let worst = hair
        .iter()
        .zip(&face)
        .zip(&head)
        .map(|((a, b), c)| ((a + b).min(65535) - c).abs())
        .max()
        .unwrap();
    assert!(
        worst <= 1,
        "two classes summed differ from their sum by {worst} steps"
    );
    assert!(
        report.planes[2].coverage > 0.05,
        "the portrait has hair and a face"
    );
}

#[test]
fn a_landmarker_pinned_to_another_space_is_refused_by_field() {
    // The landmarker reads crops from the frame as the detector was shown
    // it, and states no space of its own: under the log curve nothing holds
    // its graph to it, whatever the detector's states.
    let mut req = request(Source::Path(photo(PHOTOS[0])), None, 4);
    req.detector.model_space = ModelSpace::PixlRgb {
        encoding: ModelEncoding::Log {
            gain: 64.0,
            peak: 64.0,
        },
    };
    req.landmarks = Some(FaceLandmarker {
        model: model("synthetic/identity1_srgb_pinned.onnx"),
        decoder: LandmarkDecoder::FaceMeshV2,
        crop_scale: 1.5,
        blendshapes: None,
    });
    match faces(req) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(field, "landmarks");
        }
        other => panic!("expected a refusal by landmarks, got {other:?}"),
    }
}
