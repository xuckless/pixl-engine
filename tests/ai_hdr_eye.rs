//! F7 by eye and by number (decision 46, F4): an HDR photo through pixl
//! enhance as a host sends it. A gain-map file (`GainMapMode::Apply`, so the
//! frame is HDR above the base's white) is written once as the PQ master
//! (a 16-bit PQ PNG), and the master is sent through one enhance step shown
//! `ModelSpace::PixlRgb` under `Preserve` with the same `hdr` (F7), at each
//! told level and for each graph, every frame as 16-bit PQ. What is printed
//! and written to `stats.json`, per frame, in luminance (Rec. 2020's Y, cd/m²):
//! how much lies above white before and after, the top percentiles, how far
//! the highlights and the rest moved, and how many highlights came back at
//! white (what a chain that clipped would do). The frames go beside it as
//! 16-bit PPMs of the PQ signal, for the eye's sheets.
//!
//! By hand, ignored: `PIXL_HDR_EYE` names a JSON file:
//!
//! ```json
//! {"out": "/rt", "white": 203.0, "peak": 1000.0, "stops": 2.0, "scale": 0.5,
//!  "sources": [{"name": "ultrahdr", "path": "tests/images/ultrahdr_test.jpg", "format": "jpeg"}],
//!  "graphs": [{"name": "enhance-02", "path": "/x/pixl_enhance.onnx"}],
//!  "levels": [[0.0, 0.0], [1.0, 0.0]]}
//! ```

#![cfg(feature = "enhance")]

use pixl_engine::*;
use std::path::PathBuf;

#[path = "common/convert.rs"]
mod harness;
use harness::{EnhanceStepReport, convert, decode_png, pq_eotf};

const LOG64_PEAK8: ModelSpace = ModelSpace::PixlRgb {
    encoding: ModelEncoding::Log {
        gain: 64.0,
        peak: 8.0,
    },
};
/// Rec. 2020's luminance weights: the PQ PNG's primaries.
const Y2020: [f32; 3] = [0.2627, 0.6780, 0.0593];

fn runtime_library() -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/models/onnxruntime/lib");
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

fn request(path: &str, format: InputFormat, spec: &serde_json::Value) -> ConvertRequest {
    let num = |k: &str| spec[k].as_f64().unwrap_or_else(|| panic!("{k}: a number")) as f32;
    ConvertRequest {
        source: Source::Path(path.to_string()),
        sink: Sink::Bytes,
        input: format,
        resize: Resize::Scale {
            factor: num("scale"),
        },
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        // The master is read back: its cICP (PQ) is its colour description.
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: Some(HdrWorking {
            reference_white_nits: num("white"),
            peak_nits: num("peak"),
            limit: HdrLimit::Clip,
        }),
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
        gain_map: Some(GainMapMode::Apply {
            headroom_stops: num("stops"),
            signal: ColourSpaceRef::Rec2100Pq,
        }),
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

fn enhancer(graph: &str, planes: &[f32]) -> EnhanceStep {
    EnhanceStep::Model(EnhancerRef {
        model: ModelRef::Onnx(OnnxModel {
            model_path: graph.to_string(),
            runtime_library: runtime_library(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: 8,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        }),
        model_space: LOG64_PEAK8,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        tiling: ModelInput::Fixed {
            width: 1024,
            height: 1024,
            overlap: 128,
        },
        strength: 1.0,
        conditioning: planes
            .iter()
            .map(|&value| Conditioning::Channel {
                value: ConditionValue::Stated { value },
            })
            .collect(),
    })
}

/// A 16-bit PQ PNG: its size, its samples as code values, and each pixel's luminance in cd/m².
fn decode(png: &[u8]) -> ((u32, u32), Vec<u16>, Vec<f32>) {
    let img = decode_png(png).unwrap();
    let codes: Vec<u16> = img
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect();
    let y = codes
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            (0..3)
                .map(|c| Y2020[c] * pq_eotf(f32::from(p[c]) / 65535.0))
                .sum()
        })
        .collect();
    ((img.width, img.height), codes, y)
}

fn ppm(path: &PathBuf, (w, h): (u32, u32), codes: &[u16]) {
    let mut out = format!("P6\n{w} {h}\n65535\n").into_bytes();
    out.extend(codes.iter().flat_map(|v| v.to_be_bytes()));
    std::fs::write(path, out).unwrap();
}

fn percentile(sorted: &[f32], p: f64) -> f32 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// What a frame holds above white, and how far it moved from the master.
fn figures(master: &[f32], frame: &[f32], white: f32) -> serde_json::Value {
    let mut sorted = frame.to_vec();
    sorted.sort_by(f32::total_cmp);
    let above = frame.iter().filter(|&&y| y > white).count();
    let (mut high, mut high_n, mut low, mut low_n, mut at_white) =
        (0.0f64, 0usize, 0.0f64, 0usize, 0usize);
    for (&a, &b) in master.iter().zip(frame) {
        if a > white {
            high += f64::from((b - a).abs() / a);
            high_n += 1;
            if a > 1.5 * white && b <= 1.02 * white {
                at_white += 1;
            }
        } else {
            low += f64::from((b - a).abs() / a.max(1.0));
            low_n += 1;
        }
    }
    serde_json::json!({
        "above_white": above as f64 / frame.len() as f64,
        "p99": percentile(&sorted, 0.99),
        "p999": percentile(&sorted, 0.999),
        "max": sorted[sorted.len() - 1],
        "highlights_moved": if high_n > 0 { high / high_n as f64 } else { 0.0 },
        "rest_moved": if low_n > 0 { low / low_n as f64 } else { 0.0 },
        "highlights_back_at_white": at_white,
    })
}

#[test]
#[ignore = "by hand: PIXL_HDR_EYE names the sources and the graphs (F4)"]
fn an_hdr_photo_through_pixl_enhance() {
    let spec: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::env::var("PIXL_HDR_EYE").expect("PIXL_HDR_EYE: the spec's path"),
        )
        .unwrap(),
    )
    .unwrap();
    let out = PathBuf::from(spec["out"].as_str().unwrap());
    let white = spec["white"].as_f64().unwrap() as f32;
    let levels: Vec<Vec<f32>> = serde_json::from_value(spec["levels"].clone()).unwrap();
    let mut stats = serde_json::Map::new();
    for source in spec["sources"].as_array().unwrap() {
        let name = source["name"].as_str().unwrap();
        let format = match source["format"].as_str().unwrap() {
            "jpeg" => InputFormat::Jpeg,
            "heif" => InputFormat::Heif,
            f => panic!("format {f}: jpeg or heif"),
        };
        let path = source["path"].as_str().unwrap();
        let master = convert(request(path, format, &spec)).expect("the master");
        let (size, codes, y_master) = decode(master.output.as_ref().unwrap());
        ppm(&out.join(format!("{name}-master.ppm")), size, &codes);
        stats.insert(
            format!("{name} master"),
            figures(&y_master, &y_master, white),
        );
        for graph in spec["graphs"].as_array().unwrap() {
            let graph_name = graph["name"].as_str().unwrap();
            for (level, planes) in levels.iter().enumerate() {
                // The master as a host keeps it (a PQ PNG), sent on under Preserve with the same hdr:
                // the engine refuses a chain on an applied gain map in the same conversion (`enhance`).
                let mut r = request(path, InputFormat::Png, &spec);
                r.source = Source::Bytes(master.output.clone().unwrap());
                r.resize = Resize::None;
                r.gain_map = None;
                r.enhance = Some(vec![enhancer(graph["path"].as_str().unwrap(), planes)]);
                let report = convert(r).expect("the chain on an HDR source");
                let step = &report.enhance[0];
                let (s, codes, y) = decode(report.output.as_ref().unwrap());
                assert_eq!(s, size);
                ppm(
                    &out.join(format!("{name}-{graph_name}-l{level}.ppm")),
                    size,
                    &codes,
                );
                let mut f = figures(&y_master, &y, white);
                if let EnhanceStepReport::Model(m) = step {
                    f["input_clipped"] = m.input_clipped.into();
                    f["output_clamped"] = m.output_clamped.into();
                }
                println!("{name} {graph_name} level {level}: {f}");
                stats.insert(format!("{name} {graph_name} level {level}"), f);
            }
        }
        println!("{name} master: {}", stats[&format!("{name} master")]);
    }
    std::fs::write(
        out.join("stats.json"),
        serde_json::to_string_pretty(&stats).unwrap(),
    )
    .unwrap();
}
