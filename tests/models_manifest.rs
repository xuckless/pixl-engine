//! `bindings/models/roster.json` against the engine: every model's `ref` is
//! the engine's own request type, filled with a host's values it deserialises
//! and passes validation; every file is pinned the same in
//! `tests/models/fetch.sh`; every licence text is there. So the manifest a
//! host installs cannot drift from `src/request.rs` or from what the tests run.
//!
//! Reads files only: no model is loaded and nothing is downloaded. Each
//! graph's dimension names are checked where the graphs are, in
//! `tests/roster_graphs.rs`.

#![cfg(feature = "enhance")]

use pixl_engine::graph::Placement;
use pixl_engine::graph::Value as GraphValue;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::prompt_segment::PromptSegment;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::*;
use pixl_engine::*;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn roster() -> Value {
    serde_json::from_str(&std::fs::read_to_string(repo("bindings/models/roster.json")).unwrap())
        .unwrap()
}

/// `value` with every `{"$file": name}` made a path and every
/// `{"$host": key}` the host's value for `key`, as `index.js`'s `ref()` does.
fn fill(value: &Value, files: &[String], host: &Value, at: &str) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$file") => {
            let name = map["$file"].as_str().unwrap();
            assert!(
                files.iter().any(|f| f == name),
                "{at}: $file {name} is not one of the entry's files"
            );
            json!(format!("/opt/models/{name}"))
        }
        Value::Object(map) if map.len() == 1 && map.contains_key("$host") => {
            let key = map["$host"].as_str().unwrap();
            host.get(key)
                .unwrap_or_else(|| panic!("{at}: $host {key} is not in the roster's host list"))
                .clone()
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), fill(v, files, host, &format!("{at}.{k}"))))
                .collect(),
        ),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .enumerate()
                .map(|(i, v)| fill(v, files, host, &format!("{at}[{i}]")))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// What a host fills in, one value per `$host` key the roster names.
fn host_values() -> Value {
    json!({
        "runtime_library": "/opt/onnxruntime/libonnxruntime.so",
        "provider": "Cpu",
        "session": { "threads": 4, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] },
        "noise": { "Stated": { "value": 0.03 } },
        "quality": { "Stated": { "value": 0.8 } },
        "tiling": { "Fixed": { "width": 1024, "height": 1024, "overlap": 128 } },
        "conditioning": [],
    })
}

/// The host values model `m` is checked with: `host` alone, or, for an
/// entry with `levels`, `host` with each level's own values in turn (the
/// only values such a model takes).
fn hosts_for(m: &Value, host: &Value, id: &str) -> Vec<(String, Value)> {
    let Some(levels) = m["levels"].as_array() else {
        return vec![(format!("{id}.ref"), host.clone())];
    };
    assert!(!levels.is_empty(), "{id}: levels is empty");
    let mut seen = Vec::new();
    levels
        .iter()
        .enumerate()
        .map(|(i, l)| {
            assert_eq!(l["level"], i, "{id}: levels in order from 0");
            assert!(
                l["name"].is_string() && l["what"].is_string(),
                "{id} level {i}: a name and what it does"
            );
            let mut h = host.clone();
            let own: Vec<&str> = l
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .filter(|k| !["level", "name", "what"].contains(k))
                .collect();
            for key in &own {
                assert!(
                    host.get(*key).is_some(),
                    "{id} level {i}: {key} is not a host key"
                );
                h[*key] = l[*key].clone();
            }
            assert!(
                !seen.contains(&own.iter().map(|k| l[*k].clone()).collect::<Vec<_>>()),
                "{id} level {i}: the same values as an earlier level"
            );
            seen.push(own.iter().map(|k| l[*k].clone()).collect());
            // Every `$host` key the ref names past the session's is a level's.
            for key in host_keys(&m["ref"]) {
                assert!(
                    ["runtime_library", "provider", "session"].contains(&key.as_str())
                        || own.contains(&key.as_str()),
                    "{id} level {i}: $host {key} is not stated by the level"
                );
            }
            (format!("{id}.levels[{i}]"), h)
        })
        .collect()
}

/// Every `{"$host": key}` in `value`.
fn host_keys(value: &Value) -> Vec<String> {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$host") => {
            vec![map["$host"].as_str().unwrap().to_string()]
        }
        Value::Object(map) => map.values().flat_map(host_keys).collect(),
        Value::Array(items) => items.iter().flat_map(host_keys).collect(),
        _ => Vec::new(),
    }
}

fn convert_request(
    enhance: Option<Vec<EnhanceStep>>,
    upscaler: Option<UpscalerRef>,
) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path("/nonexistent/photo.png".into()),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: match &upscaler {
            Some(up) => Resize::Scale {
                factor: up.scale as f32,
            },
            None => Resize::None,
        },
        resampler: if upscaler.is_some() {
            Resampler::Ai
        } else {
            Resampler::Lanczos3
        },
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::preserve_all(),
        color: ColorPolicy::Preserve,
        raw: None,
        upscaler,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 4,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance,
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

/// The smallest embedding the format allows, stamped with the encoder file's `sha256`:
/// one tensor of one value. Enough for a decode to pass validation, which
/// does not look inside the tensors.
fn sentinel_embedding(sha256: &str) -> std::sync::Arc<PromptEmbedding> {
    use sha2::Digest;
    let mut b = Vec::new();
    let u32le = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    b.extend_from_slice(b"PIXLEMB\0");
    u32le(&mut b, 2);
    u32le(&mut b, 0);
    b.push(0);
    for i in 0..32 {
        b.push(u8::from_str_radix(&sha256[i * 2..i * 2 + 2], 16).unwrap());
    }
    u32le(&mut b, 4);
    u32le(&mut b, 4);
    b.extend_from_slice(&[1, 0, 0]);
    u32le(&mut b, 0);
    for v in [4, 4, 0, 0, 4, 4] {
        u32le(&mut b, v);
    }
    u32le(&mut b, 1);
    u32le(&mut b, 1);
    b.push(b'e');
    u32le(&mut b, 1);
    u32le(&mut b, 1);
    b.extend_from_slice(&0f32.to_le_bytes());
    let sum = sha2::Sha256::digest(&b);
    b.extend_from_slice(&sum);
    PromptEmbedding::from_bytes(b).unwrap()
}

/// Validation is the first thing each call does; a request that passes it
/// goes on to read its source, which does not exist.
fn validates(result: PixlError, id: &str) {
    match result {
        PixlError::Io { path, .. } => assert_eq!(path, "/nonexistent/photo.png", "{id}"),
        other => panic!("{id}: the filled ref did not validate: {other:?}"),
    }
}

fn solid_frame(nodes: &mut Vec<Node>, next: &mut u128) -> Uid {
    let uid = Uid(*next);
    *next += 1;
    nodes.push(Node {
        uid,
        name: "frame".into(),
        kind: NodeKind::Solid(Solid {
            rect: Rect::new(0, 0, 2, 2),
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
    uid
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

fn render_validation(
    graph: Graph,
    out: &str,
    resources: Resources,
) -> Result<RenderReport, PixlError> {
    render(RenderRequest {
        graph,
        outputs: vec![out.into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
}

fn validates_runtime(result: Result<RenderReport, PixlError>, runtime: &str, id: &str) {
    match result {
        Err(PixlError::Io { path, .. }) => assert_eq!(path, runtime, "{id}"),
        other => panic!("{id}: the filled ref did not validate: {other:?}"),
    }
}

fn validate_analysis(analysis: ImageAnalysisKind, runtime: &str, id: &str) {
    let mut nodes = Vec::new();
    let mut next = 1;
    let image = solid_frame(&mut nodes, &mut next);
    let uid = Uid(next);
    nodes.push(Node {
        uid,
        name: "analysis".into(),
        kind: NodeKind::ImageAnalysis(ImageAnalysis { analysis }),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: image,
        }],
    });
    let graph = Graph {
        nodes,
        outputs: vec![Output {
            name: "analysis".into(),
            from: uid,
        }],
    };
    validates_runtime(
        render_validation(graph, "analysis", empty_resources()),
        runtime,
        id,
    );
}

struct EmbeddingPlugin(Arc<PromptEmbedding>);

impl PluginOp for EmbeddingPlugin {
    fn build(&self, _params: &serde_json::Value) -> Result<Arc<dyn Op>, PixlError> {
        Ok(Arc::new(EmbeddingOp(self.0.clone())))
    }
}

struct EmbeddingOp(Arc<PromptEmbedding>);

impl Op for EmbeddingOp {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Measurement
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<GraphValue, PixlError> {
        Ok(GraphValue::Measurement(
            self.0.clone() as Arc<dyn std::any::Any + Send + Sync>
        ))
    }
}

fn validate_prompt_segment(request: PromptSegmentRequest, runtime: &str, id: &str) {
    let Some(embedding) = request.embedding.clone() else {
        panic!("{id}: no sentinel embedding");
    };
    let mut nodes = Vec::new();
    let embed = Uid(1);
    let seg = Uid(2);
    nodes.push(Node {
        uid: embed,
        name: "embedding".into(),
        kind: NodeKind::Plugin(PluginNode {
            id: "embedding".into(),
            params: json!({}),
        }),
        curves: Vec::new(),
        inputs: Vec::new(),
    });
    nodes.push(Node {
        uid: seg,
        name: "prompt_segment".into(),
        kind: NodeKind::PromptSegment(PromptSegment { request }),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "embedding".into(),
            from: embed,
        }],
    });
    let graph = Graph {
        nodes,
        outputs: vec![Output {
            name: "out".into(),
            from: seg,
        }],
    };
    let mut res = empty_resources();
    res.plugins.insert(
        "embedding".into(),
        Arc::new(EmbeddingPlugin(embedding)) as Arc<dyn PluginOp>,
    );
    validates_runtime(render_validation(graph, "out", res), runtime, id);
}

#[test]
fn every_ref_is_the_engines_own_request_and_validates() {
    let r = roster();
    let host = host_values();
    let declared: HashSet<&str> = r["host"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let supplied: HashSet<&str> = host
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(declared, supplied, "the roster's host keys and this test's");
    let mut ids = HashSet::new();
    for m in r["models"].as_array().unwrap() {
        let id = m["id"].as_str().unwrap();
        assert!(ids.insert(id), "{id} twice");
        assert!(
            id.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'),
            "{id} is not a package-name suffix"
        );
        let version = m["version"].as_str().unwrap();
        assert!(
            version.split('.').count() == 3 && version.split('.').all(|p| p.parse::<u32>().is_ok()),
            "{id}: version {version}"
        );
        let files: Vec<String> = m["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["name"].as_str().unwrap().to_string())
            .collect();
        let text = m["licence"]["text"].as_str().unwrap();
        assert!(
            repo("bindings/models/licences").join(text).exists(),
            "{id}: no licence text {text}"
        );
        if let Some(also) = m["licence"]["also"].as_str() {
            assert!(
                repo("bindings/models/licences").join(also).exists(),
                "{id}: no {also}"
            );
        }
        for (at, host) in hosts_for(m, &host, id) {
            let filled = fill(&m["ref"], &files, &host, &at);
            match m["kind"].as_str().unwrap() {
                "upscaler" => {
                    let up: UpscalerRef = serde_json::from_value(filled).unwrap();
                    validates(
                        convert(convert_request(Some(vec![EnhanceStep::Upscale(up)]), None))
                            .unwrap_err(),
                        id,
                    );
                }
                "enhancer" => {
                    let e: EnhancerRef = serde_json::from_value(filled).unwrap();
                    validates(
                        convert(convert_request(Some(vec![EnhanceStep::Model(e)]), None))
                            .unwrap_err(),
                        id,
                    );
                }
                "raw_denoiser" => {
                    let model: RawDenoiserRef = serde_json::from_value(filled).unwrap();
                    validates(
                        convert(ConvertRequest {
                            input: InputFormat::Raw,
                            raw: Some(RawMode::Scene {
                                white_balance: RawWhiteBalance::AsShot,
                                highlights: Highlights::Clip,
                                crop: DngCrop::Best,
                                denoise: None,
                                resolution: RawResolution::Full,
                                colour: CameraColour::Container,
                                dng_opcodes: DngOpcodes::APPLY,
                                mosaic_denoise: Some(MosaicDenoise {
                                    model,
                                    noise: MosaicNoise::Measured,
                                }),
                                demosaic: SceneDemosaic::Classic,
                            }),
                            // A Scene develop is floats, and a PNG has none.
                            pixel: PixelSpec {
                                depth: Some(Depth::Sixteen),
                                ..PixelSpec::keep()
                            },
                            ..convert_request(None, None)
                        })
                        .unwrap_err(),
                        id,
                    );
                }
                "demosaicker" => {
                    let dm: DemosaicModel = serde_json::from_value(filled).unwrap();
                    validates(
                        convert(ConvertRequest {
                            input: InputFormat::Raw,
                            raw: Some(RawMode::Scene {
                                white_balance: RawWhiteBalance::AsShot,
                                highlights: Highlights::Clip,
                                crop: DngCrop::Best,
                                denoise: None,
                                resolution: RawResolution::Full,
                                colour: CameraColour::Container,
                                dng_opcodes: DngOpcodes::APPLY,
                                mosaic_denoise: None,
                                demosaic: SceneDemosaic::Model(dm),
                            }),
                            // A Scene develop is floats, and a PNG has none.
                            pixel: PixelSpec {
                                depth: Some(Depth::Sixteen),
                                ..PixelSpec::keep()
                            },
                            ..convert_request(None, None)
                        })
                        .unwrap_err(),
                        id,
                    );
                }
                "segmenter" => {
                    let s: ClassSegmenter = serde_json::from_value(filled).unwrap();
                    validate_analysis(
                        ImageAnalysisKind::Segment(SegmentFrame {
                            region: None,
                            segmenter: Segmenter::Classes(s),
                            upsample: PlaneUpsample::Guided {
                                radius: 0.02,
                                epsilon: 1e-3,
                            },
                            refine: None,
                            bounds_at: None,
                            png: PlanePng {
                                compression: PngCompression::Fast,
                                filter: PngFilter::NoFilter,
                            },
                            plane_longest: None,
                        }),
                        host["runtime_library"].as_str().unwrap(),
                        id,
                    );
                }
                "face_detector" => {
                    let d: FaceDetector = serde_json::from_value(filled).unwrap();
                    validate_analysis(
                        ImageAnalysisKind::Faces(FacesFrame {
                            region: None,
                            detector: d,
                            landmarks: None,
                        }),
                        host["runtime_library"].as_str().unwrap(),
                        id,
                    );
                }
                "face_landmarker" => {
                    let l: FaceLandmarker = serde_json::from_value(filled).unwrap();
                    // Any detector: the landmarker's own fields are what is checked.
                    let d = FaceDetector {
                        model: l.model.clone(),
                        decoder: FaceDecoder::YuNet2023,
                        model_space: ModelSpace::Srgb,
                        grid: 640,
                        resampler: Resampler::Bilinear,
                        score: 0.9,
                        nms_iou: 0.3,
                        top_k: 5000,
                        max_faces: 1,
                    };
                    validate_analysis(
                        ImageAnalysisKind::Faces(FacesFrame {
                            region: None,
                            detector: d,
                            landmarks: Some(l),
                        }),
                        host["runtime_library"].as_str().unwrap(),
                        id,
                    );
                }
                "inpainter" => {
                    let model: InpainterRef = serde_json::from_value(filled).unwrap();
                    let err = convert(ConvertRequest {
                        retouch: Some(Retouch {
                            space: GradeSpace::LinearWorking,
                            steps: vec![RetouchStep::Remove(AiRemove {
                                shape: SpotShape::Circle {
                                    centre: Point { x: 0.5, y: 0.5 },
                                    radius: 0.05,
                                },
                                feather: Feather::NONE,
                                refine: None,
                                opacity: 1.0,
                                context: 1.0,
                                model,
                            })],
                        }),
                        ..convert_request(None, None)
                    })
                    .unwrap_err();
                    validates(err, id);
                }
                "prompt_segmenter" => {
                    let encoder: PromptEncoder =
                        serde_json::from_value(filled["encoder"].clone()).unwrap();
                    let decoder: PromptDecoder =
                        serde_json::from_value(filled["decoder"].clone()).unwrap();
                    // The decoder pairs with the entry's own encoder file.
                    let encoder_file = m["ref"]["encoder"]["model"]["Onnx"]["model_path"]["$file"]
                        .as_str()
                        .unwrap();
                    let pinned = m["files"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|f| f["name"] == encoder_file)
                        .unwrap()["sha256"]
                        .as_str()
                        .unwrap();
                    assert_eq!(
                        decoder.encoder,
                        ModelIdentity::File {
                            sha256: pinned.into()
                        },
                        "{id}"
                    );
                    validate_analysis(
                        ImageAnalysisKind::PromptEmbedding {
                            encoder,
                            guide: true,
                        },
                        host["runtime_library"].as_str().unwrap(),
                        id,
                    );
                    validate_prompt_segment(
                        PromptSegmentRequest {
                            embedding: Some(sentinel_embedding(pinned)),
                            decoder,
                            prompt: Prompt {
                                rect: Some(CropRect {
                                    x: 0.25,
                                    y: 0.25,
                                    width: 0.5,
                                    height: 0.5,
                                }),
                                points: vec![],
                                mask_input: None,
                            },
                            candidates: Candidates::HighestPredictedIou,
                            activation: Activation::Sigmoid,
                            upsample: PlaneUpsample::Resample {
                                kernel: Resampler::Bilinear,
                            },
                            bounds_at: Some(0.5),
                            png: PlanePng {
                                compression: PngCompression::Fast,
                                filter: PngFilter::NoFilter,
                            },
                            threads: 4,
                            sessions: Vec::new(),
                            plane_longest: None,
                            cancel: None,
                        },
                        host["runtime_library"].as_str().unwrap(),
                        id,
                    );
                }
                other => panic!("{id}: unknown kind {other}"),
            }
        }
    }
}

/// `fetch <file> <url> <sha256>` and `fetch_release <file> <sha256>` lines of
/// fetch.sh, joined across its `\` continuations.
fn fetch_pins() -> Vec<(String, Option<String>, String)> {
    let script = std::fs::read_to_string(repo("tests/models/fetch.sh")).unwrap();
    let joined = script.replace("\\\n", " ");
    joined
        .lines()
        .filter_map(|l| {
            let words: Vec<&str> = l.split_whitespace().collect();
            match words.as_slice() {
                ["fetch", file, url, sha]
                    if file.ends_with(".onnx")
                        || file.ends_with(".data")
                        || file.ends_with(".gz") =>
                {
                    Some((
                        file.to_string(),
                        Some(url.trim_matches('"').to_string()),
                        sha.to_string(),
                    ))
                }
                ["fetch_release", file, sha] => Some((file.to_string(), None, sha.to_string())),
                _ => None,
            }
        })
        .collect()
}

#[test]
fn fetch_sh_pins_exactly_the_rosters_files() {
    let pins = fetch_pins();
    let r = roster();
    let mut listed = Vec::new();
    for m in r["models"].as_array().unwrap() {
        for f in m["files"].as_array().unwrap() {
            let name = f["name"].as_str().unwrap();
            let sha = f["sha256"].as_str().unwrap();
            let (url, release) = (f["url"].as_str(), f["release"].as_str());
            assert!(
                url.is_some() != release.is_some(),
                "{name}: a url or a release asset, not both"
            );
            if let Some(asset) = release {
                assert_eq!(
                    asset, name,
                    "{name}: fetch.sh names release assets by their file name"
                );
            }
            let pin = pins
                .iter()
                .find(|(file, _, _)| file == name)
                .unwrap_or_else(|| panic!("fetch.sh does not fetch {name}"));
            assert_eq!(pin.2, sha, "{name}: fetch.sh pins another hash");
            assert_eq!(
                pin.1.as_deref(),
                url,
                "{name}: fetch.sh fetches it from elsewhere"
            );
            listed.push(name.to_string());
        }
    }
    // Files a model reads beside its graphs (a tokenizer's vocabulary),
    // pinned the same way.
    for f in r["support"].as_array().into_iter().flatten() {
        let name = f["name"].as_str().unwrap();
        let pin = pins
            .iter()
            .find(|(file, _, _)| file == name)
            .unwrap_or_else(|| panic!("fetch.sh does not fetch {name}"));
        assert_eq!(
            pin.2,
            f["sha256"].as_str().unwrap(),
            "{name}: fetch.sh pins another hash"
        );
        assert_eq!(
            pin.1.as_deref(),
            f["url"].as_str(),
            "{name}: fetch.sh fetches it from elsewhere"
        );
        listed.push(name.to_string());
    }
    // A pending or on-demand entry's fetched files (Pass 91: on `models-r1`
    // or at their authors' URLs, for their tests; SAM 3 and EfficientSAM3
    // from PIXL's Hugging Face repositories, opt-in), pinned the same way.
    // A local-only file names neither and is never fetched.
    for m in ["pending", "on_demand"]
        .iter()
        .flat_map(|list| r[*list].as_array().unwrap())
    {
        for f in m["files"].as_array().unwrap() {
            let name = f["name"].as_str().unwrap();
            let (url, release) = (f["url"].as_str(), f["release"].as_str());
            if url.is_none() && release.is_none() {
                continue;
            }
            assert!(
                url.is_some() != release.is_some(),
                "{name}: a url or a release asset, not both"
            );
            if let Some(asset) = release {
                assert_eq!(
                    asset, name,
                    "{name}: fetch.sh names release assets by their file name"
                );
            }
            let pin = pins
                .iter()
                .find(|(file, _, _)| file == name)
                .unwrap_or_else(|| panic!("fetch.sh does not fetch {name}"));
            assert_eq!(
                Some(pin.2.as_str()),
                f["sha256"].as_str(),
                "{name}: fetch.sh pins another hash"
            );
            assert_eq!(
                pin.1.as_deref(),
                url,
                "{name}: fetch.sh fetches it from elsewhere"
            );
            listed.push(name.to_string());
        }
    }
    for (file, _, _) in &pins {
        assert!(
            listed.contains(file),
            "fetch.sh fetches {file}, which the roster does not list"
        );
    }
}

/// The `pending` entries (not exported or pinned yet) and the `on_demand`
/// ones (downloads, never packages): every ref there is already the
/// engine's own type for its kind, so it is ready the day its files are.
/// `{"$sha256": file}` stands for a hash not known yet; a kind with no
/// engine type yet (a RAW denoiser, a demosaic) has a null ref and an
/// `interface` in words.
#[test]
fn every_pending_ref_is_the_engines_type() {
    let r = roster();
    let host = host_values();
    for m in ["pending", "on_demand"]
        .iter()
        .flat_map(|list| r[*list].as_array().unwrap())
    {
        let id = m["id"].as_str().unwrap();
        let files: Vec<String> = m["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["name"].as_str().unwrap().to_string())
            .collect();
        let text = m["ref"].to_string();
        let unhashed = regex_free_sha_holes(&text);
        let filled = fill(&serde_json::from_str(&unhashed).unwrap(), &files, &host, id);
        match m["kind"].as_str().unwrap() {
            "upscaler" => {
                serde_json::from_value::<UpscalerRef>(filled).unwrap();
            }
            "enhancer" => {
                serde_json::from_value::<EnhancerRef>(filled).unwrap();
            }
            "segmenter" => {
                serde_json::from_value::<ClassSegmenter>(filled).unwrap();
            }
            "inpainter" => {
                serde_json::from_value::<InpainterRef>(filled).unwrap();
            }
            "face_detector" => {
                serde_json::from_value::<FaceDetector>(filled).unwrap();
            }
            "face_landmarker" => {
                serde_json::from_value::<FaceLandmarker>(filled).unwrap();
            }
            "concept_segmenter" => {
                serde_json::from_value::<PromptEncoder>(filled["encoder"].clone()).unwrap();
                serde_json::from_value::<ConceptTextEncoder>(filled["text_encoder"].clone())
                    .unwrap();
                serde_json::from_value::<ConceptDecoder>(filled["decoder"].clone()).unwrap();
                serde_json::from_value::<Activation>(filled["segment"]["activation"].clone())
                    .unwrap();
            }
            "raw_denoiser" => {
                serde_json::from_value::<RawDenoiserRef>(filled).unwrap();
            }
            "demosaicker" => {
                serde_json::from_value::<DemosaicModel>(filled).unwrap();
            }
            other => panic!("{id}: unknown kind {other}"),
        }
    }
}

/// The `retired` entries (2026-10-04): each says when and why,
/// is listed nowhere else, ships nothing and is not fetched. Each names the
/// folder that keeps it as a distillation teacher (2026-10-07:
/// a retired model is kept locally, never deleted).
#[test]
fn a_retired_model_says_why_and_is_nowhere_else() {
    let r = roster();
    let pins = fetch_pins();
    let live: Vec<&str> = ["models", "pending", "on_demand"]
        .iter()
        .flat_map(|list| r[*list].as_array().unwrap())
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    let retired = r["retired"].as_array().unwrap();
    assert!(!retired.is_empty());
    for m in retired {
        let id = m["id"].as_str().unwrap();
        let why = &m["retired"];
        for field in ["date", "by", "reason", "measured", "kept_as_teacher"] {
            assert!(
                why[field].as_str().is_some_and(|s| !s.is_empty()),
                "{id}: retired.{field}"
            );
        }
        assert_eq!(
            why["kept_as_teacher"].as_str().unwrap(),
            format!("teachers/{id}/"),
            "{id}: the teacher archive's folder"
        );
        assert!(!live.contains(&id), "{id} is retired and listed again");
        assert_eq!(m["ship"], false, "{id}: a retired model ships nothing");
        for f in m["files"].as_array().unwrap() {
            let name = f["name"].as_str().unwrap();
            assert!(
                pins.iter().all(|(file, _, _)| file != name),
                "fetch.sh still fetches {name}, of retired {id}"
            );
        }
    }
}

/// The `on_demand` entries (2026-10-06; Pass 95a): offered as
/// downloads, never packed. Each is listed once across every list, ships
/// nothing, has every file pinned (a support file through `support`, which
/// names it), states `hosted` on each of its own files (null while it is
/// not hosted, else an https URL), and has its licence texts. A hosted
/// file is fetched from where a host downloads it: its `url`, pinned to a
/// Hugging Face commit (PIXL's exports). A file with
/// no upstream `url` is never fetched.
#[test]
fn an_on_demand_model_is_pinned_listed_once_and_says_where_it_is_hosted() {
    let r = roster();
    let pins = fetch_pins();
    let mut seen = HashSet::new();
    for list in ["models", "pending", "retired"] {
        for m in r[list].as_array().unwrap() {
            seen.insert(m["id"].as_str().unwrap().to_string());
        }
    }
    let on_demand = r["on_demand"].as_array().unwrap();
    assert!(!on_demand.is_empty());
    let licences = repo("bindings/models/licences");
    for m in on_demand {
        let id = m["id"].as_str().unwrap();
        assert!(seen.insert(id.to_string()), "{id} is listed twice");
        assert_eq!(m["ship"], false, "{id}: an on-demand model is never packed");
        let version = m["version"].as_str().unwrap();
        assert!(
            version.split('.').count() == 3 && version.split('.').all(|p| p.parse::<u32>().is_ok()),
            "{id}: version {version}"
        );
        for key in ["text", "also"] {
            if let Some(text) = m["licence"][key].as_str() {
                assert!(licences.join(text).exists(), "{id}: no licence text {text}");
            }
        }
        for f in m["files"].as_array().unwrap() {
            let name = f["name"].as_str().unwrap();
            if f["support"] == true {
                let s = r["support"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|s| s["name"] == name)
                    .unwrap_or_else(|| panic!("{id}: {name} is not in support"));
                assert!(
                    s["for"].as_array().unwrap().iter().any(|x| x == id),
                    "{id}: support's {name} does not name it"
                );
                continue;
            }
            let sha = f["sha256"].as_str().unwrap_or("");
            assert!(
                sha.len() == 64 && sha.chars().all(|c| c.is_ascii_hexdigit()),
                "{id}: {name} is pinned"
            );
            assert!(
                f["bytes"].as_u64().is_some_and(|b| b > 0),
                "{id}: {name}'s size"
            );
            let hosted = &f["hosted"];
            assert!(
                hosted.is_null() || hosted.as_str().is_some_and(|u| u.starts_with("https://")),
                "{id}: {name}'s hosted is null or an https URL, stated"
            );
            assert!(
                f.as_object().unwrap().contains_key("hosted"),
                "{id}: {name} states hosted"
            );
            if let Some(hosted) = hosted.as_str() {
                assert_eq!(
                    f["url"].as_str(),
                    Some(hosted),
                    "{id}: {name} is fetched from where it is hosted"
                );
                let pinned = hosted
                    .strip_prefix("https://huggingface.co/")
                    .and_then(|rest| rest.split("/resolve/").nth(1))
                    .and_then(|rest| rest.split('/').next())
                    .is_some_and(|rev| {
                        rev.len() == 40 && rev.chars().all(|c| c.is_ascii_hexdigit())
                    });
                assert!(
                    pinned,
                    "{id}: {name} is hosted at a Hugging Face commit, not a branch"
                );
            }
            if f["url"].is_null() && f["release"].is_null() {
                assert!(
                    pins.iter().all(|(file, _, _)| file != name),
                    "fetch.sh fetches {name}, which is local only"
                );
            }
        }
    }
}

/// `{"$sha256":"<file>"}` → 64 zeros, the shape a pinned hash will have.
fn regex_free_sha_holes(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find("{\"$sha256\":") {
        out.push_str(&rest[..i]);
        let end = rest[i..].find('}').unwrap() + i + 1;
        out.push_str(&format!("\"{}\"", "0".repeat(64)));
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}
