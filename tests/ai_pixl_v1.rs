//! PIXL's own v1 models (0.20.0, decision 35) through the public
//! API, each from its roster ref: `pixl-demosaic-v1-bayer`,
//! `pixl-demosaic-v1-xtrans` and `pixl-enhance-v1` at its three `levels`.
//! What they must do:
//! - leave a flat area flat (Playroom's E55, where NAFNet SIDD turns flat
//!   dark into a bright checkerboard): nothing clamped and no sample that is
//!   not a number at any level; at levels 1 and 2 every sample within 0.02
//!   of a flat input from 0 to 0.5 (in a 16-bit file, within 0.01: these
//!   `f32` samples keep the undershoot a file clamps at 0, at most 0.0113 at
//!   level 2, on flat 0.03). Level 0 lifts perfectly flat black a little:
//!   held under 0.05 here. E55's errors
//!   were 0.4 to 0.77, so either bound fails a regression to its size;
//! - develop the CR2 and the X-Trans RAF near the classic demosaic's
//!   colour (each channel's mean within 2%, the bar demosaicnet's suite
//!   set), telling the model the noise the frame measures, with the floor;
//! - run a RAW through our demosaic then level 2 in one convert (Playroom's
//!   "AI sharpening"), giving the same bytes at 1 and 8 threads.
//!
//! Needs `tests/models/fetch.sh` (the three files and ONNX Runtime).

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::onnx;

use pixl_engine::*;
use serde_json::{Value, json};
use std::path::PathBuf;

#[path = "common/convert.rs"]
mod harness;
use harness::{ConvertReport, EnhanceStepReport, ModelStepReport, convert, encode_pixels};

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn existing(path: PathBuf, fetch: &str) -> String {
    assert!(path.exists(), "missing {}: {fetch}", path.display());
    path.to_string_lossy().into_owned()
}

/// `tests/images/<name>`.
fn image(name: &str) -> String {
    existing(repo("tests/images").join(name), "a committed fixture")
}

const CR2: &str = "raw_test.CR2";
const RAF: &str = "xtrans_test.RAF";

fn runtime_library() -> String {
    let dir = repo("tests/models/onnxruntime/lib");
    [
        "libonnxruntime.so",
        "libonnxruntime.dylib",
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

/// `{"$file"}` and `{"$host"}` holes filled.
fn fill(value: &Value, host: &Value) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$file") => json!(existing(
            repo("tests/models").join(map["$file"].as_str().unwrap()),
            "run tests/models/fetch.sh"
        )),
        Value::Object(map) if map.len() == 1 && map.contains_key("$host") => {
            let key = map["$host"].as_str().unwrap();
            assert!(!host[key].is_null(), "no host value for {key}");
            host[key].clone()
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

/// Model `id`'s roster entry.
fn entry(id: &str) -> Value {
    let roster: Value =
        serde_json::from_str(&std::fs::read_to_string(repo("tests/models/roster.json")).unwrap())
            .unwrap();
    roster["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == id)
        .unwrap_or_else(|| panic!("{id} in the roster's models"))
        .clone()
}

/// The CPU, eight session threads, deterministic.
fn host() -> Value {
    json!({
        "runtime_library": runtime_library(),
        "provider": "Cpu",
        "session": { "threads": 8, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] },
    })
}

/// `pixl-enhance-v1` at one of its `levels`, its conditioning and tiling
/// the level's own, as a host fills them.
fn enhancer(level: usize) -> EnhancerRef {
    let e = entry("pixl-enhance-v1");
    let l = &e["levels"][level];
    assert_eq!(l["level"], level, "the levels in order");
    let mut h = host();
    h["conditioning"] = l["conditioning"].clone();
    h["tiling"] = l["tiling"].clone();
    serde_json::from_value(fill(&e["ref"], &h)).unwrap()
}

fn demosaic(id: &str) -> DemosaicModel {
    serde_json::from_value(fill(&entry(id)["ref"], &host())).unwrap()
}

/// A 512 × 512 16-bit PNG, untagged (so sRGB), every sample `q`.
fn flat_png(q: u16) -> Vec<u8> {
    let img = Image {
        width: 512,
        height: 512,
        channels: 3,
        depth: Depth::Sixteen,
        data: q.to_ne_bytes().repeat(512 * 512 * 3),
        meta: Default::default(),
    };
    let encode = Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    };
    encode_pixels(&img, &encode, &img.meta).unwrap()
}

/// A request that answers `f32` samples in the source's own colour.
fn request(source: Source, input: InputFormat, threads: u32) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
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
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads,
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

/// The samples and the report.
fn run(r: ConvertRequest) -> (Vec<f32>, ConvertReport) {
    let mut report = convert(r).expect("the convert");
    let samples = report
        .output
        .take()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    (samples, report)
}

/// The enhance chain's one model step.
fn model_step(report: &ConvertReport) -> &ModelStepReport {
    match report.enhance.as_slice() {
        [EnhanceStepReport::Model(m)] => m,
        other => panic!("one model step, not {other:?}"),
    }
}

#[test]
fn flat_dark_areas_stay_flat_at_every_level() {
    for level in 0..3 {
        let e = enhancer(level);
        for value in [0.0f32, 0.005, 0.03, 0.1, 0.5] {
            let q = (value * 65535.0).round() as u16;
            let want = f32::from(q) / 65535.0;
            let (out, report) = run(ConvertRequest {
                enhance: Some(vec![EnhanceStep::Model(e.clone())]),
                ..request(Source::Bytes(flat_png(q)), InputFormat::Png, 8)
            });
            let m = model_step(&report);
            let worst = out.iter().map(|v| (v - want).abs()).fold(0.0f32, f32::max);
            let mean = out.iter().sum::<f32>() / out.len() as f32;
            eprintln!(
                "level {level}, flat {value}: mean {mean:.4}, worst {worst:.4}, {} clamped, {} ms",
                m.output_clamped, m.model_ms
            );
            assert!(out.iter().all(|v| v.is_finite()), "level {level}, {value}");
            assert_eq!(m.non_finite, 0, "level {level}, {value}");
            assert_eq!(m.output_clamped, 0, "level {level}, {value}: clamped");
            let bound = if level == 0 { 0.05 } else { 0.02 };
            assert!(
                worst <= bound,
                "level {level}, flat {value}: a sample {worst} away (at most {bound})"
            );
        }
    }
}

/// A 300 × 200 cut of each RAW. A Scene develop runs the whole frame and the
/// cut is taken after (docs/engine/raw.md), so a cut costs a full develop.
const REGION: Region = Region {
    x: 1200,
    y: 804,
    width: 300,
    height: 200,
    margin: 0,
};

fn scene(demosaic: SceneDemosaic) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Clip,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic,
    }
}

fn raw_region(file: &str, demosaic: SceneDemosaic, threads: u32) -> ConvertRequest {
    ConvertRequest {
        raw: Some(scene(demosaic)),
        region: Some(REGION),
        ..request(Source::Path(image(file)), InputFormat::Raw, threads)
    }
}

#[test]
fn the_v1_demosaics_develop_near_the_classic_colour() {
    for (file, id) in [
        (CR2, "pixl-demosaic-v1-bayer"),
        (RAF, "pixl-demosaic-v1-xtrans"),
    ] {
        let dm = demosaic(id);
        let (classic, _) = run(raw_region(file, SceneDemosaic::Classic, 8));
        let (learned, report) = run(raw_region(file, SceneDemosaic::Model(dm.clone()), 8));
        assert_eq!(classic.len(), learned.len(), "{id}: the same cut");
        assert!(learned.iter().all(|v| v.is_finite()), "{id}");
        let raw = report.raw.unwrap();
        let m = raw.demosaic_model.expect("the model's report");
        let name = std::path::Path::new(&onnx(&dm.model).model_path)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(m.model, name, "{id}");
        assert!(m.tiles > 0, "{id}");
        assert_eq!(
            m.noise_from.as_deref(),
            Some("measured from green, with the floor"),
            "{id}: MeasuredGreenFloor"
        );
        let mean = |v: &[f32], c: usize| {
            v.iter()
                .skip(c)
                .step_by(3)
                .map(|&s| f64::from(s))
                .sum::<f64>()
                / (v.len() / 3) as f64
        };
        for c in 0..3 {
            let (a, b) = (mean(&classic, c), mean(&learned, c));
            eprintln!("{id} channel {c}: classic {a:.5}, model {b:.5}");
            assert!(
                (b - a).abs() <= 0.02 * a.abs(),
                "{id} channel {c}: the model's mean {b} against the classic {a}"
            );
        }
        eprintln!(
            "{id}: {} passes, {} ms, noise {:?}",
            m.tiles, m.model_ms, m.noise_planes
        );
    }
}

#[test]
fn a_raw_through_our_demosaic_then_level_2_is_the_same_at_1_and_8_threads() {
    let chain = |threads| ConvertRequest {
        enhance: Some(vec![EnhanceStep::Model(enhancer(2))]),
        ..raw_region(
            CR2,
            SceneDemosaic::Model(demosaic("pixl-demosaic-v1-bayer")),
            threads,
        )
    };
    let (eight, report) = run(chain(8));
    let (one, _) = run(chain(1));
    let m = model_step(&report);
    eprintln!(
        "CR2 cut, our demosaic then level 2: {} passes, {} ms, {} clamped, largest sample {}",
        m.tiles,
        m.model_ms,
        m.output_clamped,
        eight.iter().cloned().fold(f32::MIN, f32::max)
    );
    assert!(eight.iter().all(|v| v.is_finite()));
    assert_eq!(m.non_finite, 0);
    assert!(
        one.iter()
            .zip(&eight)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "1 thread and 8 differ"
    );
}
