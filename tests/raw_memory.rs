//! A RAW develop's time and peak memory on large sensors (Pass 6c), held to
//! the budget: **under 2 GB at 100 MP**, the decoder's mosaic and the frame
//! included, the file's own bytes not. Linux only: the peak is the process's
//! resident high-water mark (`VmHWM`), reset before each case through
//! `/proc/self/clear_refs`, so this file holds one test and nothing runs
//! beside it.

#![cfg(target_os = "linux")]

use pixl_engine::graph::nodes::pipeline::encode_file::{EncodeFile, LinearSpace, OutputSignal};
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::{FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid,
    render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

fn raws(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/raws")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: run `sh tests/raws/fetch.sh`",
        path.display()
    );
    std::fs::read(path).unwrap()
}

fn status(field: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = s.lines().find(|l| l.starts_with(field)).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        * 1024
}

/// Run `f`, and return the peak resident memory above what was resident
/// before it, in bytes.
/// What `f` returns, its peak resident memory above the start, and the
/// start itself (what an earlier case left resident moves the peak).
fn peak_above<T>(f: impl FnOnce() -> T) -> (T, u64, u64) {
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
    let before = status("VmRSS:");
    let out = f();
    (out, status("VmHWM:").saturating_sub(before), before)
}

const BUDGET_AT_100_MP: u64 = 2_000_000_000;

/// The GFX 100S as a DNG with its white lowered ([`clipped_dng`]).
const CLIPPED: &str = "fujifilm_gfx100s.RAF as a DNG, its white at 1/5";

fn scene(highlights: Highlights, denoise: bool, resolution: RawResolution) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights,
        crop: DngCrop::Best,
        denoise: denoise.then_some(Denoise {
            luminance: 0.6,
            luminance_detail: 0.5,
            colour: 0.8,
            colour_detail: 0.5,
            reach: 0.007, // 61 px of 8736: five levels
        }),
        resolution,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    }
}

/// Scene with the learned demosaic (Pass 95's rest): demosaicnet Bayer on
/// the CPU, made band by band.
#[cfg(feature = "enhance")]
fn learned(highlights: Highlights) -> RawMode {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/models");
    let runtime = [
        "libonnxruntime.so",
        "libonnxruntime.dylib",
        "onnxruntime.dll",
    ]
    .iter()
    .map(|n| models.join("onnxruntime/lib").join(n))
    .find(|p| p.exists())
    .expect("ONNX Runtime: run tests/models/fetch.sh");
    let file = models.join("demosaicnet_bayer.onnx");
    assert!(
        file.exists(),
        "missing {}: run tests/models/fetch.sh",
        file.display()
    );
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: SceneDemosaic::Model(DemosaicModel {
            model: ModelRef::Onnx(OnnxModel {
                model_path: file.to_string_lossy().into_owned(),
                runtime_library: runtime.to_string_lossy().into_owned(),
                provider: ExecutionProvider::Cpu,
                session: SessionSpec {
                    threads: 8,
                    optimisation: GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: false,
                    // Playroom's M1 setting. The arena adds about 130-150 MB
                    // at 100 MP (0.19's demosaic ran without it): with it on,
                    // the GFX as a DNG at 1/5 peaked at 2019 MB against 2000,
                    // and 1867 MB without (2026-10-11).
                    cpu_arena: false,
                    dimensions: Vec::new(),
                },
            }),
            cfa: RawCfa::Bayer,
            input: "mosaic".into(),
            output: "rgb".into(),
            tiling: ModelInput::Fixed {
                width: 512,
                height: 512,
                overlap: 32,
            },
            encoding: MosaicEncoding::Demosaicnet,
            noise: DemosaicNoise::None,
        }),
    }
}

/// `raw` (a RAW file's bytes) as an uncompressed DNG through PIXL's
/// writer, its `WhiteLevel` lowered to 1/5 of itself: the old white reads
/// 5 times white, past the learned demosaic's scale cap (4), so the classic
/// develop runs beside the model's band for the pixels near the samples
/// above it.
#[cfg(feature = "enhance")]
fn clipped_dng(raw: Vec<u8>) -> Vec<u8> {
    let report = transcode(ConvertRequest {
        source: Source::Bytes(raw),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Bilinear,
        pixel: PixelSpec {
            depth: None,
            channels: None,
        },
        encode: Encode::Dng {
            compression: DngCompression::Uncompressed,
            embed_original: false,
            preview: false,
            thumbnail: false,
            crop: DngCrop::Best,
            apply_scaling: false,
            predictor: 1,
            index: 0,
        },
        metadata: MetadataPolicy::dng(),
        colour: ColourPolicy::Preserve,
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
    .expect("the RAW as a DNG");
    let mut b = report.output.unwrap();
    assert_eq!(&b[..2], b"II", "PIXL writes little-endian DNGs");
    let u16_at = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let u32_at = |b: &[u8], o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let (mut todo, mut seen, mut patched) = (vec![u32_at(&b, 4) as usize], Vec::new(), 0);
    while let Some(off) = todo.pop() {
        if off == 0 || off + 2 > b.len() || seen.contains(&off) {
            continue;
        }
        seen.push(off);
        let n = u16_at(&b, off) as usize;
        for i in 0..n {
            let e = off + 2 + 12 * i;
            match (u16_at(&b, e), u16_at(&b, e + 2), u32_at(&b, e + 4)) {
                (330, _, 1) => todo.push(u32_at(&b, e + 8) as usize),
                (330, _, count) => {
                    let at = u32_at(&b, e + 8) as usize;
                    todo.extend((0..count as usize).map(|k| u32_at(&b, at + 4 * k) as usize));
                }
                (50717, 3, 1) => {
                    let new = u16_at(&b, e + 8) / 5;
                    b[e + 8..e + 10].copy_from_slice(&new.to_le_bytes());
                    patched += 1;
                }
                (50717, 4, 1) => {
                    let new = u32_at(&b, e + 8) / 5;
                    b[e + 8..e + 12].copy_from_slice(&new.to_le_bytes());
                    patched += 1;
                }
                _ => {}
            }
        }
        todo.push(u32_at(&b, off + 2 + 12 * n) as usize);
    }
    assert!(patched > 0, "no WhiteLevel to lower");
    b
}

fn develop(resolution: RawResolution) -> RawMode {
    RawMode::Develop {
        scaling: true,
        demosaic: true,
        white_balance: true,
        calibrate: true,
        srgb_gamma: true,
        crop: DngCrop::Best,
        resolution,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
    }
}

fn raw_develop_mode(mode: &RawMode) -> RawDevelopMode {
    match mode {
        RawMode::Develop {
            scaling,
            demosaic,
            white_balance,
            calibrate,
            srgb_gamma,
            colour,
            ..
        } => RawDevelopMode::Clamped {
            scaling: *scaling,
            demosaic: *demosaic,
            white_balance: *white_balance,
            calibrate: *calibrate,
            srgb_gamma: *srgb_gamma,
            colour: colour.clone(),
        },
        RawMode::Scene {
            white_balance,
            highlights,
            denoise,
            colour,
            demosaic,
            ..
        } => RawDevelopMode::Scene {
            white_balance: *white_balance,
            highlights: *highlights,
            denoise: *denoise,
            colour: colour.clone(),
            demosaic: demosaic.clone(),
        },
        RawMode::EmbeddedPreview => panic!("a preview is not a develop"),
    }
}

fn frame_of(mode: &RawMode) -> (DngCrop, RawResolution, DngOpcodes) {
    match mode {
        RawMode::Develop {
            crop,
            resolution,
            dng_opcodes,
            ..
        }
        | RawMode::Scene {
            crop,
            resolution,
            dng_opcodes,
            ..
        } => (*crop, *resolution, *dng_opcodes),
        RawMode::EmbeddedPreview => panic!("a preview is not a develop"),
    }
}

/// Run `mode` over `data` as the graph's `RawDecode -> RawDevelop ->
/// EncodeFile` pipeline and return the developed frame's size.
fn render_case(data: Arc<Vec<u8>>, mode: &RawMode) -> (u32, u32) {
    let (crop, resolution, dng_opcodes) = frame_of(mode);
    let decode = Uid(1);
    let develop = Uid(2);
    let sink = Uid(3);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: decode,
                name: "raw/decode".into(),
                kind: NodeKind::RawDecode(RawDecode {
                    source: FileSource::Key("src".into()),
                    dng_opcodes,
                    frame: RawFrame {
                        crop,
                        resolution,
                        upright: true,
                    },
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: develop,
                name: "raw/develop".into(),
                kind: NodeKind::RawDevelop(RawDevelop {
                    mode: raw_develop_mode(mode),
                    colour: SourceColour::Embedded,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "mosaic".into(),
                    from: decode,
                }],
            },
            Node {
                uid: sink,
                name: "encode".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Pixels {
                        sample: PixelSample::U16,
                    },
                    signal: OutputSignal::Linear {
                        space: LinearSpace::PixlRgb,
                    },
                    depth: Depth::Sixteen,
                    dither: Dither::None,
                    alpha: false,
                    metadata: MetadataPolicy::strip_all(),
                    reset_exif_orientation: false,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: develop,
                }],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: sink,
        }],
    };
    let mut files = HashMap::new();
    files.insert("src".to_string(), data);
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["file".into()],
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
            files,
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })
    .unwrap();
    let rect = report
        .nodes
        .iter()
        .find(|n| n.kind == "RawDevelop")
        .and_then(|n| n.rect)
        .expect("RawDevelop reports its frame");
    (rect.width, rect.height)
}

#[test]
fn a_100_mp_develop_stays_under_2_gb() {
    #[allow(unused_mut)]
    let mut cases: Vec<(&str, RawMode)> = vec![
        (
            "canon_r5.CR3",
            scene(Highlights::Clip, false, RawResolution::Full),
        ),
        (
            "sony_a7r4.ARW",
            scene(Highlights::Clip, false, RawResolution::Full),
        ),
        (
            "fujifilm_gfx100s.RAF",
            scene(Highlights::Clip, false, RawResolution::Full),
        ),
        (
            "fujifilm_gfx100s.RAF",
            scene(Highlights::InpaintOpposed, true, RawResolution::Full),
        ),
        ("fujifilm_gfx100s.RAF", develop(RawResolution::Full)),
        (
            "fujifilm_gfx100s.RAF",
            scene(Highlights::Clip, false, RawResolution::Cell),
        ),
        ("fujifilm_gfx100s.RAF", develop(RawResolution::Cell)),
    ];
    // The learned demosaic holds the area's mosaic after the band steps
    // (f32) and one band of the model's answer (Pass 95's rest).
    // On the GFX as a DNG with its white lowered past the scale cap, the
    // classic develop runs beside the model's band (case (a),
    // 2026-10-07); the classic develop of the same DNG beside it.
    #[cfg(feature = "enhance")]
    cases.extend([
        ("fujifilm_gfx100s.RAF", learned(Highlights::Clip)),
        ("fujifilm_gfx100s.RAF", learned(Highlights::InpaintOpposed)),
        (
            CLIPPED,
            scene(Highlights::InpaintOpposed, false, RawResolution::Full),
        ),
        (CLIPPED, learned(Highlights::InpaintOpposed)),
    ]);
    let mut last = String::new();
    let mut data = Arc::new(Vec::new());
    for (name, mode) in cases {
        if name != last {
            data = Arc::new(match name {
                #[cfg(feature = "enhance")]
                CLIPPED => clipped_dng(raws("fujifilm_gfx100s.RAF")),
                _ => raws(name),
            });
            last = name.to_string();
        }
        let start = std::time::Instant::now();
        let ((width, height), peak, resident) =
            peak_above(|| render_case(Arc::clone(&data), &mode));
        let ms = start.elapsed().as_millis();
        let mp = f64::from(width) * f64::from(height) / 1e6;
        let bytes_per_sample = match mode {
            RawMode::Scene { .. } => 4.0,
            RawMode::Develop { .. } | RawMode::EmbeddedPreview => 2.0,
        };
        eprintln!(
            "{name} {mode:?}: {width}×{height} ({mp:.1} MP) in {ms} ms, peak {:.0} MB above the start (resident then {:.0} MB; the frame alone {:.0} MB)",
            peak as f64 / 1e6,
            resident as f64 / 1e6,
            f64::from(width) * f64::from(height) * 3.0 * bytes_per_sample / 1e6
        );
        if name == "fujifilm_gfx100s.RAF" || name == CLIPPED {
            assert!(
                peak < BUDGET_AT_100_MP,
                "{mode:?} peaked at {} MB",
                peak / 1_000_000
            );
        }
    }
}
