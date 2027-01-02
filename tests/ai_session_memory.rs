//! Pass 130: a closed model session gives its memory back. Five cycles in
//! one process of loading SAM 3's image encoder (`ModelSession::load`),
//! making ten embeddings on it and dropping both, with the process's
//! resident memory (`VmRSS`) read at each step. The bar: after a cycle's
//! drop, RSS within 10% of what it was before that cycle's load, for
//! cycles 2–5. Cycle 1 is reported, not held: it also loads ONNX Runtime
//! itself, once per process (item 10), which stays.
//!
//! The engine trims the C allocator once a session it built has dropped;
//! `PIXL_MEM_ARENA=0` runs the cycles with `SessionSpec.cpu_arena` off (on
//! otherwise). Step 1's variants without the trim are in
//! `docs/engine/enhance-ai.md`.
//!
//! Linux only (it reads `/proc/self/status`), ignored, one test per process
//! (RSS is the process's), SAM 3 from `tests/models` (`PIXL_FETCH_SAM3=1 sh
//! tests/models/fetch.sh`) or the directory `PIXL_SAM3_DIR` names:
//!
//! ```sh
//! cargo test --profile ci --features enhance --test ai_session_memory -- --ignored --nocapture
//! ```

#![cfg(all(feature = "enhance", target_os = "linux"))]

use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::framing::Framing as FramingNode;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::graph::{Placement, Value as GraphValue};
use pixl_engine::*;
use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value, json};
use std::path::PathBuf;

fn bare(mut e: PixlError, plan_stage: &str) -> PixlError {
    match &mut e {
        PixlError::InvalidRequest { field, .. } => {
            if let Some(rest) = field.strip_prefix("nodes[")
                && let Some(end) = rest.find("].")
            {
                *field = rest[end + 2..].to_string();
            }
        }
        PixlError::Cancelled { stage } if stage.starts_with("nodes[") => {
            *stage = plan_stage.into();
        }
        _ => {}
    }
    e
}

fn resources(
    files: HashMap<String, Arc<Vec<u8>>>,
    sessions: Vec<Arc<ModelSession>>,
    plugins: HashMap<String, Arc<dyn PluginOp>>,
) -> Resources {
    Resources {
        stills: HashMap::new(),
        plugins,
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
    let uid = Uid::derive(Uid(92), path);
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
struct PromptEmbeddingRequest {
    source: Source,
    input: InputFormat,
    raw: Option<RawMode>,
    gain_map: Option<GainMapMode>,
    orientation: Orientation,
    lens: Option<LensCorrection>,
    encoder: PromptEncoder,
    guide: bool,
    threads: u32,
    limits: Option<Limits>,
    sessions: Vec<Arc<ModelSession>>,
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
        (Some(_), InputFormat::Raw) => {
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

fn prompt_embedding(r: PromptEmbeddingRequest) -> Result<Arc<PromptEmbedding>, PixlError> {
    let PromptEmbeddingRequest {
        source,
        input,
        raw,
        gain_map,
        orientation,
        lens,
        encoder,
        guide,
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
        "prompt embedding",
    )?;
    let analysis = add_node(
        &mut nodes,
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysis {
            analysis: ImageAnalysisKind::PromptEmbedding { encoder, guide },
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
        resources: resources(files, sessions, HashMap::new()),
    })
    .map_err(|e| bare(e, "decode"))?;
    match &report.outputs[0].1 {
        GraphValue::Measurement(m) => {
            Arc::clone(m)
                .downcast::<PromptEmbedding>()
                .map_err(|_| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not PromptEmbedding".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("the analysis output is {other:?}, not a Measurement"),
        }),
    }
}

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn asset(name: &str) -> String {
    // SAM 3's files from `PIXL_SAM3_DIR` when it has them, the rest of the
    // ref (the tokenizer) from tests/models.
    let path = std::env::var_os("PIXL_SAM3_DIR")
        .map(|d| PathBuf::from(d).join(name))
        .filter(|p| p.exists())
        .unwrap_or_else(|| repo("tests/models").join(name));
    assert!(
        path.exists(),
        "missing {}: SAM 3 comes from tests/models/fetch.sh with PIXL_FETCH_SAM3=1",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn runtime_library() -> String {
    let path = repo("tests/models/onnxruntime/lib/libonnxruntime.so");
    assert!(path.exists(), "no ONNX Runtime: run tests/models/fetch.sh");
    path.to_string_lossy().into_owned()
}

/// SAM 3's image encoder as the roster states it, filled for this machine.
fn encoder(arena: bool) -> PromptEncoder {
    fn fill(value: &Value, host: &Value) -> Value {
        match value {
            Value::Object(map) if map.len() == 1 && map.contains_key("$file") => {
                json!(asset(map["$file"].as_str().unwrap()))
            }
            Value::Object(map) if map.len() == 1 && map.contains_key("$host") => {
                host[map["$host"].as_str().unwrap()].clone()
            }
            Value::Object(map) => Value::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), fill(v, host)))
                    .collect(),
            ),
            Value::Array(items) => Value::Array(items.iter().map(|v| fill(v, host)).collect()),
            other => other.clone(),
        }
    }
    let roster: Value =
        serde_json::from_str(&std::fs::read_to_string(repo("tests/models/roster.json")).unwrap())
            .unwrap();
    let entry = ["models", "pending", "on_demand"]
        .iter()
        .flat_map(|l| roster[*l].as_array().unwrap().clone())
        .find(|m| m["id"] == "sam3")
        .expect("the roster's sam3");
    let host = json!({
        "runtime_library": runtime_library(),
        "provider": "Cpu",
        "session": { "threads": 8, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": arena, "dimensions": [] },
    });
    let reference = fill(&entry["ref"], &host);
    serde_json::from_value(reference["encoder"].clone()).expect("the encoder")
}

fn model_of(encoder: &PromptEncoder) -> ModelRef {
    let v = serde_json::to_value(encoder).unwrap();
    let found = find_model(&v).expect("a ModelRef in the encoder");
    serde_json::from_value(found).unwrap()
}

/// The first object holding an ONNX model: the encoder's `ModelRef`, wherever
/// its variant keeps it.
fn find_model(v: &Value) -> Option<Value> {
    match v {
        Value::Object(map) if map.get("Onnx").is_some_and(|m| m.get("session").is_some()) => {
            Some(v.clone())
        }
        Value::Object(map) => map.values().find_map(find_model),
        Value::Array(items) => items.iter().find_map(find_model),
        _ => None,
    }
}

/// The process's resident memory, in GB.
fn rss() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kb: f64 = status
        .lines()
        .find(|l| l.starts_with("VmRSS:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
        .unwrap();
    kb / (1024.0 * 1024.0)
}

#[test]
#[ignore]
fn a_closed_session_gives_its_memory_back() {
    let arena = std::env::var_os("PIXL_MEM_ARENA").as_deref() != Some(std::ffi::OsStr::new("0"));
    let encoder = encoder(arena);
    let model = model_of(&encoder);
    let png = std::fs::read(repo("tests/images/png_test.png")).unwrap();
    println!("start {:.2} GB (cpu_arena {arena})", rss());
    let mut worst: f64 = 0.0;
    for cycle in 1..=5 {
        let before = rss();
        let session = ModelSession::load(model.clone(), None).expect("the encoder loads");
        let loaded = rss();
        let embeddings: Vec<_> = (0..10)
            .map(|_| {
                prompt_embedding(PromptEmbeddingRequest {
                    source: Source::Bytes(png.clone()),
                    input: InputFormat::Png,
                    raw: None,
                    gain_map: None,
                    orientation: Orientation::Normal,
                    lens: None,
                    encoder: encoder.clone(),
                    guide: false,
                    threads: 8,
                    limits: None,
                    sessions: vec![session.clone()],
                    cancel: None,
                })
                .expect("an embedding")
            })
            .collect();
        let ran = rss();
        drop(embeddings);
        drop(session);
        let after = rss();
        let over = (after - before) / before.max(0.05);
        if cycle > 1 {
            worst = worst.max(over);
        }
        println!(
            "cycle {cycle}: before {before:.2} GB, loaded {loaded:.2}, 10 embeddings {ran:.2}, dropped {after:.2} ({:+.0}%)",
            100.0 * over
        );
    }
    println!(
        "worst after-drop growth, cycles 2–5: {:+.0}%",
        100.0 * worst
    );
    assert!(
        worst <= 0.10,
        "a cycle kept {:+.0}% after its drop",
        100.0 * worst
    );
}
