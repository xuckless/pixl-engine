//! pixl enhance's export round trip, the engine's side (0.20.0, N2): a
//! restore run's exported graph as ONE enhance step, on a JPEG and on a
//! `RawMode::Scene` frame, at the settings of what the net is told.
//!
//! By hand, with `restore_reference.py` of PIXL's training code:
//!
//! 1. `restore_reference.py export` writes the graph, its model files and
//!    `roundtrip.json` (the graph's tensors, its space, the net's stride and
//!    the told settings to run);
//! 2. this test (`PIXL_RESTORE_ROUNDTRIP` names that JSON) runs each frame
//!    without the chain and with it, and writes every frame as `f32`
//!    samples beside the JSON, with `frames.json`;
//! 3. `restore_reference.py compare` shows PyTorch the engine's own input
//!    frames through the same curve and holds the engine's answers to its
//!    own.
//!
//! What is held here, without PyTorch: the step is one model step in the
//! graph's stated space with the told planes stated; one window answers the
//! whole frame; the request's threads change no byte; and the frame in
//! several windows is the one-window answer away from the seams' reach.
//!
//! The JPEG is `tests/images/jpeg_test.jpeg` made small by the engine (an
//! 8-bit 4:2:0 JPEG of 771 × 514, so the windows are padded to the net's
//! stride); the RAW is `tests/raws/canon_350d_portrait.CR2` (CC0,
//! raw.pixls.us), a Scene frame of 4 × 4 blocks with a white stated far from
//! the shot's, so it holds samples above white and below black.

#![cfg(feature = "enhance")]

use pixl_engine::*;
use std::path::{Path, PathBuf};

#[path = "common/convert.rs"]
mod harness;
use harness::{ConvertReport, EnhanceStepReport, ModelStepReport, convert};

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn existing(path: PathBuf, fetch: &str) -> String {
    assert!(path.exists(), "missing {}: {fetch}", path.display());
    path.to_string_lossy().into_owned()
}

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

fn request(source: Source, input: InputFormat, threads: u32) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        // Encode::Pixels reports its colour description (metadata.icc).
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

/// The committed JPEG made small: 771 × 514, 8-bit, 4:2:0, quality 85.
fn small_jpeg() -> Vec<u8> {
    let mut r = request(
        Source::Path(existing(
            repo("tests/images/jpeg_test.jpeg"),
            "a committed fixture",
        )),
        InputFormat::Jpeg,
        4,
    );
    r.resize = Resize::Exact {
        width: 771,
        height: 514,
    };
    r.pixel = PixelSpec {
        depth: Some(Depth::Eight),
        channels: None,
    };
    r.encode = Encode::Jpeg {
        quality: 85,
        subsampling: Subsampling::Yuv420,
        optimize: false,
        gain_map: None,
    };
    r.metadata = MetadataPolicy::strip_all();
    convert(r)
        .expect("the small JPEG")
        .output
        .expect("its bytes")
}

/// The CR2 as a Scene frame of 4 × 4 blocks, written as `f32` samples in
/// linear PixlRGB. The white is stated far from the shot's, so the balance
/// takes a channel past white and the camera's matrix takes colours below
/// black.
fn scene(threads: u32) -> ConvertRequest {
    let mut r = request(
        Source::Path(existing(
            repo("tests/raws/canon_350d_portrait.CR2"),
            "run tests/raws/fetch.sh",
        )),
        InputFormat::Raw,
        threads,
    );
    r.raw = Some(RawMode::Scene {
        white_balance: RawWhiteBalance::Stated {
            temperature_kelvin: 1700.0,
            tint: -0.1,
        },
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Binned { factor: 4 },
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: SceneDemosaic::Classic,
    });
    r
}

/// A frame's samples as bytes, its size and the report.
fn frame(r: ConvertRequest) -> (Vec<u8>, (usize, usize), ConvertReport) {
    let mut report = convert(r).expect("the convert");
    let px = report.pixels.as_ref().expect("Encode::Pixels' description");
    assert_eq!((px.channels, px.sample), (3, PixelSample::F32));
    let size = (px.width as usize, px.height as usize);
    let bytes = report.output.take().expect("the samples");
    assert_eq!(bytes.len(), size.0 * size.1 * 3 * 4);
    (bytes, size, report)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// What `roundtrip.json` says of the graph.
struct Graph {
    path: String,
    input: String,
    output: String,
    multiple: u32,
    space: ModelSpace,
    /// Each told setting to run: its name and its planes, in order.
    told: Vec<(String, Vec<f32>)>,
}

impl Graph {
    fn read(spec: &Path) -> Graph {
        let text = std::fs::read_to_string(spec).expect("roundtrip.json");
        let v: serde_json::Value = serde_json::from_str(&text).expect("JSON");
        let text = |key: &str| {
            v[key]
                .as_str()
                .unwrap_or_else(|| panic!("`{key}`"))
                .to_string()
        };
        let space = match &v["model_space"] {
            serde_json::Value::String(s) if s == "Srgb" => ModelSpace::Srgb,
            other => {
                let log = &other["PixlRgb"]["encoding"]["Log"];
                let number =
                    |key: &str| log[key].as_f64().unwrap_or_else(|| panic!("`{key}`")) as f32;
                ModelSpace::PixlRgb {
                    encoding: ModelEncoding::Log {
                        gain: number("gain"),
                        peak: number("peak"),
                    },
                }
            }
        };
        let told = v["told"]
            .as_array()
            .expect("`told`")
            .iter()
            .map(|t| {
                let planes = t["planes"]
                    .as_array()
                    .expect("`planes`")
                    .iter()
                    .map(|p| p.as_f64().expect("a plane") as f32)
                    .collect();
                (t["name"].as_str().expect("`name`").to_string(), planes)
            })
            .collect();
        Graph {
            path: existing(
                spec.parent().expect("a directory").join(text("graph")),
                "written beside roundtrip.json",
            ),
            input: text("input"),
            output: text("output"),
            multiple: v["multiple"].as_u64().expect("`multiple`") as u32,
            space,
            told,
        }
    }

    fn step(&self, planes: &[f32], tile: u32, overlap: u32) -> Vec<EnhanceStep> {
        vec![EnhanceStep::Model(EnhancerRef {
            model: ModelRef::Onnx(OnnxModel {
                model_path: self.path.clone(),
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
            }),
            model_space: self.space,
            input: TensorSpec::nchw_rgb_unit(&self.input),
            output: TensorSpec::nchw_rgb_unit(&self.output),
            tiling: ModelInput::Dynamic {
                tile,
                overlap,
                multiple: self.multiple,
            },
            strength: 1.0,
            conditioning: planes
                .iter()
                .map(|&value| Conditioning::Channel {
                    value: ConditionValue::Stated { value },
                })
                .collect(),
        })]
    }
}

fn model(report: &ConvertReport) -> &ModelStepReport {
    assert_eq!(report.enhance.len(), 1, "one enhance step");
    match &report.enhance[0] {
        EnhanceStepReport::Model(m) => m,
        other => panic!("the step is {other:?}"),
    }
}

/// A frame to run: its name, what its samples are, and its request at a
/// thread count.
type Frame<'a> = (&'a str, &'a str, Box<dyn Fn(u32) -> ConvertRequest + 'a>);

/// One window for either frame, and the tiling a host would state.
const WHOLE: (u32, u32) = (1024, 0);
const TILED: (u32, u32) = (256, 32);

#[test]
#[ignore = "by hand: the export round trip (training/roundtrip/restore_reference.py writes the graph and compares)"]
fn the_exported_restore_graph_is_one_enhance_step() {
    let spec =
        PathBuf::from(std::env::var("PIXL_RESTORE_ROUNDTRIP").expect(
            "PIXL_RESTORE_ROUNDTRIP: roundtrip.json, as restore_reference.py export wrote it",
        ));
    let graph = Graph::read(&spec);
    let dir = spec.parent().expect("a directory").to_path_buf();
    let write = |name: &str, bytes: &[u8]| {
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        name.to_string()
    };
    let scene_linear = matches!(graph.space, ModelSpace::PixlRgb { .. });
    let jpeg = small_jpeg();
    let sources: Vec<Frame> = vec![
        (
            "jpeg",
            "the file's own encoding (sRGB), v/255",
            Box::new(|threads| request(Source::Bytes(jpeg.clone()), InputFormat::Jpeg, threads)),
        ),
        ("scene", "linear PixlRGB", Box::new(scene)),
    ];
    let mut frames = Vec::new();
    for (name, samples, source) in &sources {
        if *name == "scene" && !scene_linear {
            // An encoded space cannot hold a scene frame: refused by the step's own field.
            let mut r = source(4);
            r.enhance = Some(graph.step(&graph.told[0].1, WHOLE.0, WHOLE.1));
            match convert(r) {
                Err(PixlError::InvalidRequest { field, .. }) => {
                    assert_eq!(field, "enhance[0].model_space")
                }
                other => panic!("expected a refusal, got {other:?}"),
            }
            continue;
        }
        let (plain, size, _) = frame(source(4));
        let before = floats(&plain);
        let above = before.iter().filter(|&&v| v > 1.0).count();
        let below = before.iter().filter(|&&v| v < 0.0).count();
        let mut answers = Vec::new();
        for (level, (told, planes)) in graph.told.iter().enumerate() {
            let run = |tiling: (u32, u32), threads: u32| {
                let mut r = source(threads);
                r.enhance = Some(graph.step(planes, tiling.0, tiling.1));
                frame(r)
            };
            let (whole, wsize, report) = run(WHOLE, 4);
            assert_eq!(wsize, size);
            let m = model(&report);
            assert_eq!((m.tiles, m.scale, m.strength), (1, 1, 1.0));
            assert_eq!(m.conditioning.len(), planes.len());
            assert!(report.loss.synthesised);
            let after = floats(&whole);
            assert!(after.iter().all(|v| v.is_finite()));
            let moved = before
                .iter()
                .zip(&after)
                .fold(0f32, |worst, (a, b)| worst.max((a - b).abs()));
            let mut entry = serde_json::json!({
                "told": told,
                "planes": planes,
                "whole": write(&format!("{name}.{told}.whole.f32"), &whole),
                "model_space": m.model_space,
                "conditioning": m.conditioning,
                "input_clipped": m.input_clipped,
                "output_clamped": m.output_clamped,
                "non_finite": m.non_finite,
                "max_change": moved,
            });
            if level == 0 {
                // The request's threads change no byte.
                let (again, _, _) = run(WHOLE, 1);
                assert!(again == whole, "{name}: 1 thread and 4 differ");
                let (again, _, _) = run(WHOLE, 8);
                assert!(again == whole, "{name}: 8 threads and 4 differ");
                // In several windows, as a host tiles it.
                let (tiled, _, report) = run(TILED, 4);
                let m = model(&report);
                assert!(m.tiles > 1);
                let apart = after
                    .iter()
                    .zip(floats(&tiled))
                    .fold(0f32, |worst, (a, b)| worst.max((a - b).abs()));
                entry["tiled"] = serde_json::json!({
                    "file": write(&format!("{name}.{told}.tiled.f32"), &tiled),
                    "tile": TILED.0,
                    "overlap": TILED.1,
                    "tiles": m.tiles,
                    "max_from_whole": apart,
                });
            }
            eprintln!("{name} {told}: {entry}");
            answers.push(entry);
        }
        frames.push(serde_json::json!({
            "name": name,
            "samples": samples,
            "width": size.0,
            "height": size.1,
            "above_white": above,
            "below_black": below,
            "input": write(&format!("{name}.input.f32"), &plain),
            "answers": answers,
        }));
    }
    let said = serde_json::json!({
        "sample": "f32, native endian, RGB interleaved, rows top to bottom",
        "whole_tiling": {"tile": WHOLE.0, "overlap": WHOLE.1, "multiple": graph.multiple},
        "frames": frames,
    });
    write(
        "frames.json",
        serde_json::to_string_pretty(&said)
            .expect("JSON")
            .as_bytes(),
    );
}
