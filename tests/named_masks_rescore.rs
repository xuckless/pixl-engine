//! Pass 95e's rescore through the engine's own `segment` (2026-10-07): the planes a host gets from the roster's `ref`, written as
//! PNGs for `.claude/samples/95e/scripts/score_rescore.py` to score against
//! the evaluation sets (which never leave the machine they are on).
//!
//! Ignored: it is a measurement, run by hand in the dev container:
//!
//! ```sh
//! PIXL_RESCORE_ID=dinov2-s-ade PIXL_RESCORE_LIST=list.txt PIXL_RESCORE_OUT=out/ \
//!   PIXL_RESCORE_LONGEST=512 cargo test --profile ci --features enhance \
//!   --test named_masks_rescore -- --ignored --nocapture
//! ```
//!
//! `PIXL_RESCORE_LIST` names one image per line; each plane is written to
//! `PIXL_RESCORE_OUT/<file stem>-<plane>.png`. The upsample is bilinear
//! (`PlaneUpsample::Resample`); `PIXL_RESCORE_LONGEST`, when set, makes the
//! planes at that longer side (`plane_longest`).

#![cfg(feature = "enhance")]

use pixl_engine::graph::Placement;
use pixl_engine::graph::Value as GraphValue;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn root(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn runtime_library() -> String {
    let dir = root("tests/models/onnxruntime/lib");
    [
        "libonnxruntime.dylib",
        "libonnxruntime.so",
        "onnxruntime.dll",
    ]
    .iter()
    .map(|n| dir.join(n))
    .find(|p| p.exists())
    .unwrap_or_else(|| {
        panic!(
            "no ONNX Runtime under {}: run tests/models/fetch.sh",
            dir.display()
        )
    })
    .to_string_lossy()
    .into_owned()
}

#[allow(clippy::too_many_arguments)]
fn segment_path(
    source: &str,
    input: InputFormat,
    segmenter: ClassSegmenter,
    upsample: PlaneUpsample,
    png: PlanePng,
    plane_longest: Option<u32>,
    threads: u32,
    sessions: Vec<Arc<ModelSession>>,
) -> Result<SegmentReport, PixlError> {
    let path = source.to_string();
    let info = probe(Source::Path(path.clone()))?;
    let colour = if info.has_icc || info.has_cicp {
        SourceColour::Embedded
    } else {
        SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        }
    };
    let image = Uid(1);
    let analysis = Uid(2);
    let nodes = vec![
        Node {
            uid: image,
            name: "source".into(),
            kind: NodeKind::DecodeFile(DecodeFile {
                source: FileSource::Path(path),
                input,
                colour,
                gain_map: None,
                scale: DecodeScale::Full,
            })
            .into(),
            curves: Vec::new(),
            inputs: Vec::new(),
        },
        Node {
            uid: analysis,
            name: "analysis".into(),
            kind: NodeKind::ImageAnalysis(ImageAnalysis {
                analysis: ImageAnalysisKind::Segment(SegmentFrame {
                    region: None,
                    segmenter: Segmenter::Classes(segmenter),
                    upsample,
                    refine: None,
                    bounds_at: None,
                    png,
                    plane_longest,
                }),
            })
            .into(),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "image".into(),
                from: image,
            }],
        },
    ];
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
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files: HashMap::new(),
            model_sessions: sessions,
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })?;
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

/// The roster's `ref` with its files in tests/models/ and the host's values
/// a CPU host gives.
fn fill(value: &Value) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$file") => {
            let name = map["$file"].as_str().unwrap();
            json!(root("tests/models").join(name).to_string_lossy())
        }
        Value::Object(map) if map.len() == 1 && map.contains_key("$host") => {
            match map["$host"].as_str().unwrap() {
                "runtime_library" => json!(runtime_library()),
                "provider" => json!("Cpu"),
                "session" => {
                    json!({ "threads": 8, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] })
                }
                other => panic!("no host value for {other}"),
            }
        }
        Value::Object(map) => {
            Value::Object(map.iter().map(|(k, v)| (k.clone(), fill(v))).collect())
        }
        Value::Array(a) => Value::Array(a.iter().map(fill).collect()),
        other => other.clone(),
    }
}

#[test]
#[ignore = "Pass 95e's engine-path rescore: a measurement, run by hand"]
fn rescore() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let id = var("PIXL_RESCORE_ID");
    let out = PathBuf::from(var("PIXL_RESCORE_OUT"));
    let longest = std::env::var("PIXL_RESCORE_LONGEST")
        .ok()
        .map(|v| v.parse::<u32>().unwrap());
    let roster: Value =
        serde_json::from_str(&std::fs::read_to_string(root("tests/models/roster.json")).unwrap())
            .unwrap();
    let entry = roster["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == id.as_str())
        .unwrap_or_else(|| panic!("{id} is not in the roster"));
    let seg: ClassSegmenter = serde_json::from_value(fill(&entry["ref"])).unwrap();
    let session = ModelSession::load(seg.model.clone(), None).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let list = std::fs::read_to_string(var("PIXL_RESCORE_LIST")).unwrap();
    let started = std::time::Instant::now();
    let mut n = 0;
    for line in list.lines().filter(|l| !l.trim().is_empty()) {
        let path = Path::new(line.trim());
        let input = match path.extension().and_then(|e| e.to_str()) {
            Some("png") => InputFormat::Png,
            _ => InputFormat::Jpeg,
        };
        let report = segment_path(
            line.trim(),
            input,
            seg.clone(),
            PlaneUpsample::Resample {
                kernel: Resampler::Bilinear,
            },
            PlanePng {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
            longest,
            8,
            vec![session.clone()],
        )
        .unwrap_or_else(|e| panic!("{line}: {e}"));
        let stem = path.file_stem().unwrap().to_string_lossy();
        for p in &report.planes {
            std::fs::write(out.join(format!("{stem}-{}.png", p.name)), &p.png).unwrap();
        }
        n += 1;
        if n == 10 {
            let per = started.elapsed().as_secs_f64() / 10.0;
            println!("{id}: 10 frames in {:.1} s, {per:.2} s each", per * 10.0);
        }
    }
    println!(
        "{id}: {n} frames in {:.1} s",
        started.elapsed().as_secs_f64()
    );
}
