//! Timing on a MacBook M2 Pro 16 GB (Pass 95a, "Mac timing (M2
//! Pro)"), run by hand,
//! never by CI. Nothing here asserts a time: each figure is
//! printed for the pass block, labelled "M2 Pro 16 GB", beside the budget
//! set on the M1 8 GB base machine, which no runner measures (the
//! M2 Pro is the optimistic side; the M1 stays "unmeasured").
//!
//! - The shipped AI denoiser, NAFNet SIDD (2026-10-07; SCUNet,
//!   first timed beside it, was retired for its speed), by the roster's ref:
//!   - `benchmark()` on one 256² tile, CPU and CoreML, five runs: load, the
//!     first run (CoreML compiles there), the median of the rest, memory;
//!   - the whole 24 MP test photo (6000 × 4000) through `convert` with the
//!     model step, CPU and CoreML: wall time and the step's model time,
//!     against the budget of ≤ 20 s for an AI denoise at 24 MP.
//! - The HSL drag at Playroom's 2560 px proxy, bare and smoothed,
//!   against ≤ 100 ms per grade op while dragging.
//! - Pass 95c, CoreML with static shapes through the engine
//!   (`SessionSpec::dimensions`): NAFNet SIDD at `Fixed` 512², CPU against
//!   CoreML `CpuAndGpu`.
//! - Pass 95's rest C, Scene's learned demosaic: demosaicnet Bayer on the
//!   24 MP CR2, Classic, CPU and CoreML static `CpuAndGpu`
//! - Decision 46, A2: the subject model to ship, BiRefNet general (fp32,
//!   and onnx-community's fp16) or lite, one model and provider a process
//!   (`PIXL_SUBJECT_MODEL`, `PIXL_SUBJECT_PROVIDER`) so `/usr/bin/time -l`
//!   reads each one's peak memory; against the bar of ≤ 3 GB peak
//!   and ≤ 2 s at 1024² (`the_subject_model_at_1024`).
//!
//! ```sh
//! cargo test --profile ci --features enhance --test mac_timing -- --ignored --nocapture
//! ```

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::onnx_mut;

use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderReport, RenderRequest, RenderSpan,
    Resources, Uid, Value as GraphValue, render,
};
use pixl_engine::*;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
struct ModelTiming {
    model_ms: u64,
    model_load_ms: u64,
    tiles: u32,
}

struct TimedReport {
    bytes: Vec<u8>,
    enhance: Option<ModelTiming>,
    raw_model: Option<ModelTiming>,
}

fn detail_u64(detail: &str, key: &str) -> Option<u64> {
    let pat = format!("{key}: ");
    let i = detail.find(&pat)? + pat.len();
    let rest = &detail[i..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn enhance_timing(render: &RenderReport) -> Option<ModelTiming> {
    let detail = render
        .nodes
        .iter()
        .find(|n| n.kind == "Enhance")?
        .detail
        .as_deref()?;
    Some(ModelTiming {
        model_ms: detail_u64(detail, "model_ms")?,
        model_load_ms: detail_u64(detail, "model_load_ms").unwrap_or(0),
        tiles: detail_u64(detail, "tiles").unwrap_or(0) as u32,
    })
}

fn timed_convert(mut r: ConvertRequest) -> Result<TimedReport, PixlError> {
    let wants_raw = matches!(
        r.raw,
        Some(RawMode::Scene {
            demosaic: SceneDemosaic::Model(_),
            ..
        })
    );
    let token = CancelToken::new();
    if wants_raw {
        r.cancel = Some(token.clone());
    }
    let report = convert(r)?;
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => std::fs::read(path).map_err(|e| PixlError::Io {
            path: path.to_string(),
            detail: e.to_string(),
        })?,
    };
    let enhance = enhance_timing(&report.render);
    let raw_model = wants_raw.then(|| ModelTiming {
        model_ms: report
            .render
            .nodes
            .iter()
            .find(|n| n.kind == "RawDevelop")
            .map(|n| n.micros / 1000)
            .unwrap_or(0),
        model_load_ms: 0,
        tiles: token.progress().done as u32,
    });
    Ok(TimedReport {
        bytes,
        enhance,
        raw_model,
    })
}

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn asset(name: &str) -> String {
    let path = repo("tests/models").join(name);
    assert!(
        path.exists(),
        "missing {}: tests/models/fetch.sh fetches it",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn runtime_library() -> String {
    let dir = repo("tests/models/onnxruntime/lib");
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

/// The roster entry `id`, from `models` or `pending`.
fn entry(id: &str) -> Value {
    let roster: Value = serde_json::from_str(
        &std::fs::read_to_string(repo("bindings/models/roster.json")).unwrap(),
    )
    .unwrap();
    ["models", "pending", "on_demand"]
        .iter()
        .flat_map(|l| roster[*l].as_array().unwrap().clone())
        .find(|m| m["id"] == id)
        .unwrap_or_else(|| panic!("no roster entry {id}"))
}

/// `{"$file": name}` made the file's path, `{"$host": key}` the host's value.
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

/// The two providers measured: CPU, and CoreML on every unit as an ML
/// Program with dynamic shapes (a tiled step's edge tiles differ in size).
fn providers() -> [(&'static str, Value); 2] {
    [
        ("CPU", json!("Cpu")),
        (
            "CoreML",
            json!({ "CoreMl": { "units": "All", "format": "MlProgram",
                                "static_shapes": false, "low_precision_gpu": false, "cache": null } }),
        ),
    ]
}

/// Model `id`'s `EnhancerRef` on `provider`, 8 session threads.
fn enhancer(id: &str, provider: &Value) -> EnhancerRef {
    let host = json!({
        "runtime_library": runtime_library(),
        "provider": provider,
        "session": { "threads": 8, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] },
    });
    serde_json::from_value(fill(&entry(id)["ref"], &host))
        .unwrap_or_else(|e| panic!("{id}'s ref: {e}"))
}

/// SCUNet was the second until it was retired (2026-10-07, too slow to
/// ship; kept as a distillation teacher).
const DENOISERS: [&str; 1] = ["nafnet-sidd-w32"];

#[test]
#[ignore = "a timing, on the MacBook by macos.yml's [mac-test timing] step"]
fn the_ai_denoisers_per_tile_and_at_24_mp() {
    eprintln!("Mac timing (M2 Pro 16 GB). Budgets are for an M1 8 GB, unmeasured here.");

    // One 256² tile through benchmark(): what a host would tile at.
    let mut cases = Vec::new();
    for id in DENOISERS {
        for (label, provider) in providers() {
            let r = enhancer(id, &provider);
            cases.push(BenchmarkCase {
                name: format!("{id} {label}"),
                model: r.model.clone(),
                feed: BenchmarkFeed::Image {
                    input: r.input.clone(),
                    width: 256,
                    height: 256,
                    conditioning: vec![],
                },
            });
        }
    }
    let report = benchmark(BenchmarkRequest {
        cases,
        repeats: 5,
        budgets: Budgets {
            max_load_ms: 60_000,
            max_run_ms: 60_000,
            max_memory_mb: 16_384,
        },
        cancel: None,
        sessions: Vec::new(),
    })
    .expect("benchmark");
    eprintln!(
        "ONNX Runtime {}",
        report.runtime_version.as_deref().unwrap_or("none")
    );
    eprintln!(
        "| case (one 256² tile) | registered | load ms | first run ms | median run ms | memory MB | error |"
    );
    for c in &report.cases {
        eprintln!(
            "| {} | {} | {:?} | {:?} | {:?} | {:?} | {} |",
            c.name,
            c.registered,
            c.load_ms,
            c.first_run_ms,
            c.median_run_ms,
            c.peak_memory_delta_mb,
            c.error.as_deref().unwrap_or("")
        );
    }

    // The whole 24 MP photograph, once per model and provider.
    eprintln!(
        "\n| 24 MP denoise (6000 × 4000) | wall s | model s | load s | tiles | budget (M1 8 GB) |"
    );
    for id in DENOISERS {
        for (label, provider) in providers() {
            let start = Instant::now();
            let report = timed_convert(photo_through(enhancer(id, &provider)));
            let wall = start.elapsed().as_secs_f64();
            match report {
                Ok(r) => {
                    let Some(m) = r.enhance else {
                        panic!("a model step reports as one");
                    };
                    eprintln!(
                        "| {id} {label} | {wall:.1} | {:.1} | {:.1} | {} | ≤ 20 s |",
                        m.model_ms as f64 / 1000.0,
                        m.model_load_ms as f64 / 1000.0,
                        m.tiles
                    );
                }
                Err(e) => {
                    eprintln!("| {id} {label} | failed after {wall:.1} s: {e} | | | | ≤ 20 s |")
                }
            }
        }
    }
}

/// The 24 MP test photograph (6000 × 4000) through `step`, to 8-bit PNG.
fn photo_through(step: EnhancerRef) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(
            repo("tests/images/jpeg_test.jpeg")
                .to_string_lossy()
                .into_owned(),
        ),
        sink: Sink::Bytes,
        input: InputFormat::Jpeg,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::strip_all(),
        color: ColorPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 8,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance: Some(vec![EnhanceStep::Model(step)]),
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

/// CoreML with static shapes through the engine (Pass 95c), on GPU and CPU.
fn coreml_static() -> ExecutionProvider {
    ExecutionProvider::CoreMl {
        units: CoreMlUnits::CpuAndGpu,
        format: CoreMlFormat::MlProgram,
        static_shapes: true,
        low_precision_gpu: false,
        cache: None,
    }
}

/// `step` tiled at `Fixed` `tile`², on `provider`, with each of `names`
/// fixed in `session.dimensions`: a batch at 1, the rest at `tile`.
fn fixed_static(
    mut step: EnhancerRef,
    names: &[String],
    tile: u32,
    provider: ExecutionProvider,
) -> EnhancerRef {
    step.tiling = ModelInput::Fixed {
        width: tile,
        height: tile,
        overlap: 32,
    };
    onnx_mut(&mut step.model).provider = provider;
    onnx_mut(&mut step.model).session.dimensions = names
        .iter()
        .map(|n| DimensionOverride {
            name: n.clone(),
            value: if n.contains("batch") { 1 } else { tile },
        })
        .collect();
    step
}

/// The roster's `dimensions` for model `id`'s graph `file`.
fn roster_dimensions(id: &str, file: &str) -> Vec<String> {
    entry(id)["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["name"] == file)
        .and_then(|f| f["dimensions"].as_array())
        .unwrap_or_else(|| panic!("{id}: no dimensions for {file}"))
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

/// One 512² tile through `benchmark()` and the 24 MP photograph through
/// `convert`, for each `(label, step)`; the second, third, … outputs
/// compared with the first by PSNR (8-bit).
fn time_static(cases: Vec<(String, EnhancerRef)>) {
    let report = benchmark(BenchmarkRequest {
        cases: cases
            .iter()
            .map(|(name, r)| BenchmarkCase {
                name: name.clone(),
                model: r.model.clone(),
                feed: BenchmarkFeed::Image {
                    input: r.input.clone(),
                    width: 512,
                    height: 512,
                    conditioning: vec![],
                },
            })
            .collect(),
        repeats: 5,
        budgets: Budgets {
            max_load_ms: 120_000,
            max_run_ms: 120_000,
            max_memory_mb: 16_384,
        },
        cancel: None,
        sessions: Vec::new(),
    })
    .expect("benchmark");
    eprintln!(
        "ONNX Runtime {}",
        report.runtime_version.as_deref().unwrap_or("none")
    );
    eprintln!(
        "| case (one 512² tile) | registered | load ms | first run ms | median run ms | memory MB | error |"
    );
    for c in &report.cases {
        eprintln!(
            "| {} | {} | {:?} | {:?} | {:?} | {:?} | {} |",
            c.name,
            c.registered,
            c.load_ms,
            c.first_run_ms,
            c.median_run_ms,
            c.peak_memory_delta_mb,
            c.error.as_deref().unwrap_or("")
        );
    }
    eprintln!(
        "\n| 24 MP denoise (6000 × 4000), Fixed 512² | wall s | model s | load s | tiles | PSNR against the first | budget (M1 8 GB) |"
    );
    let mut first: Option<Vec<u8>> = None;
    for (name, step) in cases {
        let start = Instant::now();
        let report = timed_convert(photo_through(step));
        let wall = start.elapsed().as_secs_f64();
        match report {
            Ok(r) => {
                let Some(m) = r.enhance else {
                    panic!("a model step reports as one");
                };
                let png = r.bytes;
                let psnr = match &first {
                    None => "—".to_string(),
                    Some(f) => format!("{:.2} dB", psnr8(f, &png)),
                };
                first.get_or_insert(png);
                eprintln!(
                    "| {name} | {wall:.1} | {:.1} | {:.1} | {} | {psnr} | ≤ 20 s |",
                    m.model_ms as f64 / 1000.0,
                    m.model_load_ms as f64 / 1000.0,
                    m.tiles
                );
            }
            Err(e) => eprintln!("| {name} | failed after {wall:.1} s: {e} | | | | | ≤ 20 s |"),
        }
    }
}

/// PSNR between two 8-bit PNGs of one size.
fn psnr8(a: &[u8], b: &[u8]) -> f64 {
    let decode = |bytes: &[u8]| -> (u32, u32, Vec<u8>) {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        buf.truncate(info.buffer_size());
        (info.width, info.height, buf)
    };
    let (aw, ah, a) = decode(a);
    let (bw, bh, b) = decode(b);
    assert_eq!((aw, ah, a.len()), (bw, bh, b.len()));
    let mse = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }
}

/// Pass 95c on the Mac: NAFNet SIDD through the engine at `Fixed` 512², its
/// `height`/`width` fixed by the roster's names, CoreML `CpuAndGpu` with
/// static shapes against the CPU on the same tiles (95a's 16.2 s was ort
/// alone, outside the engine). First, the refusal: static shapes with the
/// dimensions left free is refused by `model.provider` before CoreML
/// compiles anything, on a machine where CoreML registers.
#[test]
#[ignore = "a timing, on the MacBook by macos.yml's [mac-test timing nafnet_coreml_static] step"]
fn nafnet_coreml_static_through_the_engine() {
    eprintln!("Mac timing (M2 Pro 16 GB), Pass 95c. Budgets are for an M1 8 GB, unmeasured here.");
    let id = "nafnet-sidd-w32";
    let names = roster_dimensions(id, "nafnet_sidd_w32.onnx");
    let base = enhancer(id, &json!("Cpu"));

    let free = fixed_static(base.clone(), &[], 512, coreml_static());
    match convert(photo_through(free)) {
        Err(PixlError::InvalidRequest { field, detail })
            if field.ends_with("steps[0].model.provider")
                || field == "enhance[0].model.provider" =>
        {
            eprintln!("static with free dimensions: refused by {field}: {detail}")
        }
        other => panic!("static with free dimensions: {other:?}"),
    }

    time_static(vec![
        (
            format!("{id} CPU, 8 threads"),
            fixed_static(base.clone(), &names, 512, ExecutionProvider::Cpu),
        ),
        (
            format!("{id} CoreML static CpuAndGpu"),
            fixed_static(base, &names, 512, coreml_static()),
        ),
    ]);
}

/// The 24 MP CR2 (`raw_test.CR2`, 6000 × 4000) developed by Scene with
/// `demosaic`, into linear PixlRGB `f32`.
fn raw_through(demosaic: SceneDemosaic) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(
            repo("tests/images/raw_test.CR2")
                .to_string_lossy()
                .into_owned(),
        ),
        input: InputFormat::Raw,
        resampler: Resampler::Bilinear,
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
        raw: Some(RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Clip,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic,
        }),
        sink: Sink::Bytes,
        resize: Resize::None,
        color: ColorPolicy::Preserve,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 8,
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

/// Pass 95's rest C: Scene's learned demosaic (demosaicnet Bayer, by the
/// roster's ref, `Fixed` 512² with overlap 32) on the 24 MP CR2: the classic
/// demosaic, the model on the CPU, and the model through CoreML with
/// static shapes (`CpuAndGpu`, `height`/`width` fixed at 512). The
/// develop's wall time, the model's own time and its load (CoreML compiles
/// there), the passes, and the largest difference from the CPU's answer.
/// Printed, never asserted.
#[test]
#[ignore = "a timing, on the MacBook by macos.yml's [mac-test timing demosaicnet] step"]
fn demosaicnet_on_the_mac() {
    eprintln!(
        "Mac timing (M2 Pro 16 GB), Pass 95's rest C. Budgets are for an M1 8 GB, unmeasured here."
    );
    let id = "demosaicnet-bayer";
    let names = roster_dimensions(id, "demosaicnet_bayer.onnx");
    let model = |provider: ExecutionProvider| -> DemosaicModel {
        let host = json!({
            "runtime_library": runtime_library(),
            "provider": "Cpu",
            "session": { "threads": 8, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] },
        });
        let mut dm: DemosaicModel = serde_json::from_value(fill(&entry(id)["ref"], &host))
            .unwrap_or_else(|e| panic!("{id}'s ref: {e}"));
        if provider != ExecutionProvider::Cpu {
            onnx_mut(&mut dm.model).session.dimensions = names
                .iter()
                .map(|n| DimensionOverride {
                    name: n.clone(),
                    value: if n.contains("batch") { 1 } else { 512 },
                })
                .collect();
        }
        onnx_mut(&mut dm.model).provider = provider;
        dm
    };
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    eprintln!(
        "\n| 24 MP Scene develop (6000 × 4000) | wall s | model s | load s | passes | max abs diff against the CPU's | budget (M1 8 GB) |"
    );
    let mut cpu: Option<Vec<f32>> = None;
    for (name, demosaic) in [
        ("Classic (PPG)", SceneDemosaic::Classic),
        (
            "demosaicnet CPU, 8 threads",
            SceneDemosaic::Model(model(ExecutionProvider::Cpu)),
        ),
        (
            "demosaicnet CoreML static CpuAndGpu",
            SceneDemosaic::Model(model(coreml_static())),
        ),
    ] {
        let start = Instant::now();
        match timed_convert(raw_through(demosaic)) {
            Ok(r) => {
                let wall = start.elapsed().as_secs_f64();
                let out = floats(&r.bytes);
                let Some(m) = r.raw_model else {
                    eprintln!("| {name} | {wall:.1} | — | — | — | — | — |");
                    continue;
                };
                let diff = match &cpu {
                    None => "—".to_string(),
                    Some(c) => format!(
                        "{:e}",
                        c.iter()
                            .zip(&out)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max)
                    ),
                };
                cpu.get_or_insert(out);
                eprintln!(
                    "| {name} | {wall:.1} | {:.1} | {:.1} | {} | {diff} | — |",
                    m.model_ms as f64 / 1000.0,
                    m.model_load_ms as f64 / 1000.0,
                    m.tiles
                );
            }
            Err(e) => eprintln!(
                "| {name} | failed after {:.1} s: {e} | | | | | |",
                start.elapsed().as_secs_f64()
            ),
        }
    }
}

// Pass 95c's SCUNet half (its rank-4 export through CoreML static against
// today's graph) was here until SCUNet was retired (2026-10-07, too slow
// to ship): the export is kept as a teacher-format file, never timed.

/// The smoothing suite's grade stage (tests/smoothing.rs, `p3_stage`): one layer, one
/// stage encoded in Display P3.
fn p3_grade(op: GradeOp) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::Encoded {
                    space: ColorSpaceRef::DisplayP3,
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false,
                },
                ops: vec![op],
            }],
        }],
    }
}

/// The smoothing suite's `darker_blues(false)`: aqua and blue at luminance −1, classic
/// HSL, smoothed or bare.
fn darker_blues(smoothing: Option<AdjustmentSmoothing>) -> GradeOp {
    let band = BandAdjust {
        luminance: -1.0,
        ..BandAdjust::IDENTITY
    };
    GradeOp::HslBands(HslBands {
        red: BandAdjust::IDENTITY,
        orange: BandAdjust::IDENTITY,
        yellow: BandAdjust::IDENTITY,
        green: BandAdjust::IDENTITY,
        aqua: band,
        blue: band,
        purple: BandAdjust::IDENTITY,
        magenta: BandAdjust::IDENTITY,
        smoothing,
    })
}

/// The smoothing suite's drag render (tests/smoothing.rs, `render_as`, 8 threads):
/// the 16-bit P3 proxy into P3 floats through the Pixels sink.
fn hsl_render(tiff: &str, grade: Option<Grade>) -> f64 {
    let start = Instant::now();
    convert(ConvertRequest {
        source: Source::Path(tiff.to_string()),
        sink: Sink::Bytes,
        input: InputFormat::Tiff,
        resize: Resize::None,
        resampler: Resampler::Bilinear,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        metadata: MetadataPolicy::preserve_all(),
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        raw: None,
        upscaler: None,
        grade,
        dither: Dither::None,
        hdr: None,
        threads: 8,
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
    })
    .expect("the drag render");
    start.elapsed().as_secs_f64() * 1e3
}

/// One warm-up dropped, then the median of five.
fn median_of_five(mut run: impl FnMut() -> f64) -> f64 {
    run();
    let mut t: Vec<f64> = (0..5).map(|_| run()).collect();
    t.sort_by(f64::total_cmp);
    t[2]
}

/// The 2560 px proxy of the repository's 24 MP test photo, made as the smoothing
/// measurement made its own (2560 × 1707, linear resample, 16-bit P3 TIFF), carrying
/// its P3 profile when `tagged`, none otherwise (the same samples).
fn photo_proxy(tagged: bool) -> String {
    let path = std::env::temp_dir().join(format!("pixl-mac-timing-photo-2560-{tagged}.tif"));
    let path = path.to_string_lossy().into_owned();
    convert(ConvertRequest {
        source: Source::Path(
            repo("tests/images/jpeg_test.jpeg")
                .to_string_lossy()
                .into_owned(),
        ),
        sink: Sink::Path(path.clone()),
        input: InputFormat::Jpeg,
        resize: Resize::Exact {
            width: 2560,
            height: 1707,
        },
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        encode: Encode::Tiff {
            compression: TiffCompression::None,
        },
        metadata: if tagged {
            MetadataPolicy::preserve_all()
        } else {
            MetadataPolicy::strip_all()
        },
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 8,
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
    })
    .expect("the photo's 2560 px proxy");
    path
}

/// The HSL drag at Playroom's 2560 px proxy (Pass 96: 84–102 ms
/// bare and 247–280 ms smoothed on Linux, `--cpus=8`, one run each). The op's
/// cost is the render with the grade less the same render without it
/// (ingest, the P3 floats and the Pixels sink both ways), against the
/// ≤ 100 ms per grade op while dragging.
///
/// The figure depends on the proxy carrying its P3 profile: on Linux an
/// untagged 16-bit TIFF cost the op 16–27 ms, a P3-tagged one 82–99 ms (the
/// grade stage's way in and out is in the difference). The private proxy
/// is not a fixture, so this makes one from the
/// repository's test photo the same way, and times it both ways,
/// P3-tagged and untagged, to show what the transforms cost; a host dragging
/// renders from a working-space draft, not a tagged file each time.
/// `PIXL_HSL_SOURCE` adds a named TIFF (one made on Linux, to compare).
#[test]
#[ignore = "a timing, on the MacBook by macos.yml's [mac-test timing] step"]
fn the_hsl_drag_at_the_2560_proxy() {
    let mut sources = vec![
        ("the test photo, P3-tagged", photo_proxy(true)),
        ("the test photo, untagged", photo_proxy(false)),
    ];
    if let Ok(path) = std::env::var("PIXL_HSL_SOURCE") {
        sources.push(("PIXL_HSL_SOURCE", path));
    }
    eprintln!("Mac timing (M2 Pro 16 GB). Budgets are for an M1 8 GB, unmeasured here.");
    eprintln!(
        "HSL drag (aqua and blue luminance −1) at 2560 × 1707, 8 threads; one warm-up dropped, the median of 5"
    );
    eprintln!(
        "| source | no grade ms | bare: wall / the op ms | smoothed (0.02, 1.0): wall / the op ms | budget (M1 8 GB) |"
    );
    for (label, tiff) in &sources {
        let none = median_of_five(|| hsl_render(tiff, None));
        let bare = median_of_five(|| hsl_render(tiff, Some(p3_grade(darker_blues(None)))));
        let smoothed = median_of_five(|| {
            hsl_render(
                tiff,
                Some(p3_grade(darker_blues(Some(AdjustmentSmoothing {
                    radius: 0.02,
                    strength: 1.0,
                })))),
            )
        });
        eprintln!(
            "| {label} | {none:.1} | {bare:.1} / {:.1} | {smoothed:.1} / {:.1} | bare ≤ 100 ms |",
            bare - none,
            smoothed - none
        );
    }
}

/// The provider `PIXL_SUBJECT_PROVIDER` names: `cpu` (8 threads), or CoreML
/// as an ML Program with the 1024² shape fixed on every unit (`coreml-all`),
/// on the CPU and GPU (`coreml-gpu`), or there in half precision
/// (`coreml-gpu-half`). `PIXL_SUBJECT_ARENA=off` turns ONNX Runtime's CPU
/// arena off, to read the least memory a CPU run needs.
fn subject_provider(name: &str) -> Value {
    let coreml = |units: &str, half: bool| {
        json!({ "CoreMl": { "units": units, "format": "MlProgram",
                            "static_shapes": true, "low_precision_gpu": half, "cache": null } })
    };
    match name {
        "cpu" => json!("Cpu"),
        "coreml-all" => coreml("All", false),
        "coreml-gpu" => coreml("CpuAndGpu", false),
        "coreml-gpu-half" => coreml("CpuAndGpu", true),
        other => {
            panic!("PIXL_SUBJECT_PROVIDER {other}: cpu, coreml-all, coreml-gpu or coreml-gpu-half")
        }
    }
}

/// Decision 46, A2. BiRefNet lite's roster ref with its file swapped for
/// `PIXL_SUBJECT_MODEL` (general fp32 and onnx-community's fp16 take the same
/// `input_image` and give the same `output_image`, f32, 1024²): one 1024²
/// run through `benchmark()` (load, the first run, where CoreML compiles,
/// and the median of the rest), then the 24 MP test photograph through
/// `segment`. Peak memory is the process's, read by `/usr/bin/time -l`
/// around one model and provider:
///
/// ```sh
/// PIXL_SUBJECT_MODEL=/path/model.onnx PIXL_SUBJECT_PROVIDER=coreml-all /usr/bin/time -l \
///     target/ci/build/pixl-engine/*/out/mac_timing-* --ignored --nocapture the_subject_model_at_1024
/// ```
#[test]
#[ignore = "a timing, on the MacBook over ssh (decision 46, A2)"]
fn the_subject_model_at_1024() {
    let model = std::env::var("PIXL_SUBJECT_MODEL").expect("PIXL_SUBJECT_MODEL");
    let label = std::env::var("PIXL_SUBJECT_PROVIDER").expect("PIXL_SUBJECT_PROVIDER");
    let host = json!({
        "runtime_library": runtime_library(),
        "provider": subject_provider(&label),
        "session": { "threads": 8, "optimisation": "All", "deterministic": true, "intra_op_spinning": false,
                     "cpu_arena": std::env::var("PIXL_SUBJECT_ARENA").map_or(true, |v| v != "off"),
                     "dimensions": [] },
    });
    let mut r = entry("birefnet-lite")["ref"].clone();
    r["model"]["model_path"] = json!(model);
    let segmenter: ClassSegmenter =
        serde_json::from_value(fill(&r, &host)).unwrap_or_else(|e| panic!("the ref: {e}"));
    let name = std::path::Path::new(&model)
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();

    let report = benchmark(BenchmarkRequest {
        cases: vec![BenchmarkCase {
            name: format!("{name} {label}"),
            model: segmenter.model.clone(),
            feed: BenchmarkFeed::Image {
                input: segmenter.input.clone(),
                width: 1024,
                height: 1024,
                conditioning: vec![],
            },
        }],
        repeats: 5,
        budgets: Budgets {
            max_load_ms: 600_000,
            max_run_ms: 600_000,
            max_memory_mb: 16_384,
        },
        cancel: None,
        sessions: Vec::new(),
    })
    .expect("benchmark");
    let c = &report.cases[0];
    eprintln!(
        "SUBJECT benchmark | {} | ORT {} | registered {} | load ms {:?} | first run ms {:?} | median run ms {:?} | memory delta MB {:?} | {}",
        c.name,
        report.runtime_version.as_deref().unwrap_or("none"),
        c.registered,
        c.load_ms,
        c.first_run_ms,
        c.median_run_ms,
        c.peak_memory_delta_mb,
        c.error.as_deref().unwrap_or("")
    );

    let start = Instant::now();
    let path = repo("tests/images/jpeg_test.jpeg")
        .to_string_lossy()
        .into_owned();
    let info = probe(Source::Path(path.clone())).expect("probe");
    let colour = if info.has_icc || info.has_cicp {
        SourceColour::Embedded
    } else {
        SourceColour::Stated {
            space: ColorSpaceRef::Srgb,
        }
    };
    let image = Uid(1);
    let analysis = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: image,
                name: "source".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Path(path),
                    input: InputFormat::Jpeg,
                    colour,
                    gain_map: None,
                    scale: DecodeScale::Full,
                }),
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
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: image,
                }],
            },
        ],
        outputs: vec![Output {
            name: "analysis".into(),
            from: analysis,
        }],
    };
    let report = render(RenderRequest {
        graph,
        outputs: vec!["analysis".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(8),
        limits: None,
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
    .expect("render");
    let s = match &report.outputs[0].1 {
        GraphValue::Measurement(m) => m
            .downcast_ref::<SegmentReport>()
            .cloned()
            .expect("not SegmentReport"),
        other => panic!("expected a measurement, got {other:?}"),
    };
    eprintln!(
        "SUBJECT segment 24 MP | {name} {label} | wall ms {} | decode ms {} | load ms {} | model ms {} | planes ms {} | coverage {:.4}",
        start.elapsed().as_millis(),
        s.decode_ms,
        s.model_load_ms,
        s.model_ms,
        s.planes_ms,
        s.planes[0].coverage
    );
}
