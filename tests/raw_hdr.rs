//! A RAW edited into headroom, carried to every HDR output family (Pass 6c):
//! `RawMode::Scene` → a +1 EV grade in linear light → each way HDR leaves
//! PIXL. One master, read back from each container and compared with it.
//!
//! - **PQ and HLG** (`Expand`): PNG, AVIF and JXL, each read back to the
//!   master's samples within the container's depth, its CICP and its light
//!   level stated.
//! - **Gain maps** (`sdr` + `GainMapEncode`): an UltraHDR JPEG and a HEIF
//!   `tmap`, each applied back to the master.
//! - **Float** (`Depth::F32`): a float TIFF and `Encode::Pixels` F32, the
//!   same samples, light above 1.0 kept.

use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Node, NodeKind, Output, Placement, RenderReport, RenderRequest, RenderSpan, Resources,
    Uid, Value, render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

const RAW: &str = "../raws/nikon_df_portrait.NEF";
const WHITE: f32 = 203.0;
const PEAK: f32 = 1000.0;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn scene() -> Option<RawMode> {
    Some(RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    })
}

/// A stop up, in scene-linear light: what pushes the picture into headroom.
fn lift() -> Option<Grade> {
    Some(Grade {
        layers: vec![GradeLayer {
            name: "lift".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: 1.0,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    })
}

/// The master: the CR2 developed scene-linear, a quarter of its size in
/// linear light, lifted a stop, SDR white at 203 cd/m², into `to` with a
/// roll-off to a 1000 cd/m² peak.
fn master(to: ColourSpaceRef, encode: Encode, pixel: PixelSpec) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(fixture(RAW)),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::Scale { factor: 0.25 },
        resampler: Resampler::Lanczos3,
        pixel,
        encode,
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Expand {
            to,
            operator: ExpandOperator::Linear {
                sdr_white_nits: WHITE,
            },
            peak_nits: PEAK,
            limit: HdrLimit::Rolloff {
                knee_nits: 500.0,
                source_max_nits: 2000.0,
            },
        },
        raw: scene(),
        upscaler: None,
        grade: lift(),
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

fn depth(depth: Depth) -> PixelSpec {
    PixelSpec {
        depth: Some(depth),
        channels: None,
    }
}

/// The result of a conversion, with the written bytes lifted out.
struct ConvertReport {
    output: Option<Vec<u8>>,
    render: RenderReport,
}

fn convert(request: ConvertRequest) -> Result<ConvertReport, PixlError> {
    let report = pixl_engine::convert(request)?;
    let output = match report.written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    };
    Ok(ConvertReport {
        output: Some(output),
        render: report.render,
    })
}

fn u16s(report: &ConvertReport) -> Vec<u16> {
    report
        .output
        .as_ref()
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn pixels16() -> Encode {
    Encode::Pixels {
        sample: PixelSample::U16,
    }
}

/// The output's size from the sink's report line (`"pixels W×H×C ..."`).
fn dimensions(report: &RenderReport) -> (u32, u32) {
    let detail = report
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("the sink reports its output");
    let dims = detail
        .split_whitespace()
        .find(|w| w.contains('×'))
        .expect("a W×H×C dimension in the sink's line");
    let mut it = dims.split('×').map(|s| s.parse::<u32>().unwrap());
    (it.next().unwrap(), it.next().unwrap())
}

/// A file read back as it stands: its samples at 16 bits, nothing moved.
fn read_back(input: InputFormat, file: Vec<u8>) -> Vec<u16> {
    let report = convert(ConvertRequest {
        source: Source::Bytes(file),
        input,
        resize: Resize::None,
        colour: ColourPolicy::Preserve,
        raw: None,
        pixel: depth(Depth::Sixteen),
        hdr: Some(HdrWorking {
            reference_white_nits: WHITE,
            peak_nits: PEAK,
            limit: HdrLimit::Clip,
        }),
        grade: Some(Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: false,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Primary(Primary::IDENTITY)],
                }],
            }],
        }),
        ..master(ColourSpaceRef::Rec2100Pq, pixels16(), depth(Depth::Sixteen))
    })
    .unwrap();
    u16s(&report)
}

/// The largest |a − b| in codes of `bits`.
fn largest_in(bits: u32, a: &[u16], b: &[u16]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = f64::from((1u32 << bits) - 1) / 65535.0;
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs() * scale)
        .fold(0.0, f64::max)
}

fn written(r: ConvertRequest) -> Option<(Vec<u8>, ConvertReport)> {
    match convert(r) {
        Ok(mut report) => Some((report.output.take().unwrap(), report)),
        // A build without the AV1 encoder reads AVIF and refuses to write one.
        Err(PixlError::EncoderUnavailable { .. }) => None,
        Err(e) => panic!("{e}"),
    }
}

// PQ (SMPTE ST 2084), the same numbers as the engine's own EOTF/inverse.
const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;
const PQ_PEAK_NITS: f32 = 10_000.0;

fn pq_eotf(e: f32) -> f32 {
    let e = e.clamp(0.0, 1.0);
    let p = e.powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = PQ_C2 - PQ_C3 * p;
    if den <= 0.0 {
        return PQ_PEAK_NITS;
    }
    PQ_PEAK_NITS * (num / den).powf(1.0 / PQ_M1)
}

fn pq_inverse_eotf(nits: f32) -> f32 {
    let y = (nits / PQ_PEAK_NITS).clamp(0.0, 1.0).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y)).powf(PQ_M2)
}

#[derive(Debug)]
struct Light {
    max_cll_nits: f32,
    headroom_stops: Option<f32>,
}

/// An HLG pixel's display light on a `PEAK` display, cd/m² (BT.2100: the
/// inverse OETF, then the OOTF, whose system gamma at 1000 cd/m² is 1.2).
fn hlg_eotf(px: [f32; 3]) -> [f32; 3] {
    const A: f32 = 0.178_832_77;
    let c = 0.5 - A * (4.0 * A).ln();
    let scene = px.map(|e| match e <= 0.5 {
        true => e * e / 3.0,
        false => (((e - c) / A).exp() + 1.0 - 4.0 * A) / 12.0,
    });
    let luma = 0.2627 * scene[0] + 0.678 * scene[1] + 0.0593 * scene[2];
    scene.map(|v| PEAK * luma.powf(0.2) * v)
}

/// The light level of an RGB buffer, from its encoded samples: the brightest
/// channel in cd/m² and how many stops above SDR white it reaches.
fn light_of(samples: &[u16], to: &ColourSpaceRef) -> Light {
    let max_cll_nits = samples
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| {
            let e = [0, 1, 2].map(|k| f32::from(p[k]) / 65535.0);
            match to {
                ColourSpaceRef::Rec2100Hlg => hlg_eotf(e),
                _ => e.map(pq_eotf),
            }
        })
        .fold(0.0f32, f32::max);
    Light {
        max_cll_nits,
        headroom_stops: (max_cll_nits > 0.0).then(|| (max_cll_nits / WHITE).log2()),
    }
}

#[test]
fn a_raw_in_headroom_reaches_every_pq_and_hlg_container() {
    for (to, transfer) in [
        (ColourSpaceRef::Rec2100Pq, 16u8),
        (ColourSpaceRef::Rec2100Hlg, 18),
    ] {
        let truth_report = convert(master(to.clone(), pixels16(), depth(Depth::Sixteen))).unwrap();
        let truth = u16s(&truth_report);
        let light = light_of(&truth, &to);
        let (width, height) = dimensions(&truth_report.render);
        assert!(width > 0 && height > 0);
        assert!(light.headroom_stops.unwrap() > 0.5, "{light:?}");
        eprintln!(
            "{to:?}: {width}×{height}, MaxCLL {:.1} cd/m² ({:.2} stops above white)",
            light.max_cll_nits,
            light.headroom_stops.unwrap()
        );

        let containers: Vec<(&str, InputFormat, Encode, PixelSpec, u32)> = vec![
            (
                "png",
                InputFormat::Png,
                Encode::Png {
                    compression: PngCompression::Fast,
                    filter: PngFilter::NoFilter,
                },
                depth(Depth::Sixteen),
                16,
            ),
            (
                "jxl",
                InputFormat::Jxl,
                Encode::JxlLossless {
                    effort: 1,
                    threads: 4,
                },
                depth(Depth::Sixteen),
                16,
            ),
            (
                "avif",
                InputFormat::Heif,
                Encode::Avif {
                    quality: 100,
                    lossless: true,
                    bit_depth: 10,
                    chroma: Chroma::Yuv444,
                    speed: 9,
                    matrix: YCbCrMatrix::Identity,
                    gain_map: None,
                    threads: 4,
                    tune: AvifTune::Ssim,
                    tiling: AvifTiling::Single,
                },
                depth(Depth::Sixteen),
                10,
            ),
        ];
        for (name, input, encode, pixel, bits) in containers {
            let Some((file, _report)) = written(master(to.clone(), encode, pixel)) else {
                eprintln!("{to:?} {name}: no encoder in this build");
                continue;
            };
            let info = probe(Source::Bytes(file.clone())).unwrap();
            assert!(info.transfer.is_hdr(), "{to:?} {name}: {}", info.colour);
            assert_eq!(
                info.transfer == SignalTransfer::Pq,
                transfer == 16,
                "{to:?} {name}"
            );
            assert!(info.has_cicp, "{to:?} {name}");
            // The light level the egress measured, where the container has
            // a place for it (HEIF rounds to whole cd/m²).
            let stated = info.peak_nits.expect("a light level");
            assert!(
                (stated - light.max_cll_nits).abs() <= 0.5,
                "{to:?} {name}: {stated} against {}",
                light.max_cll_nits
            );
            let back = read_back(input, file.clone());
            let off = largest_in(bits, &back, &truth);
            eprintln!(
                "{to:?} {name}: {} bytes, read back within {off:.3} codes of {bits} bits",
                file.len()
            );
            // Lossless containers: exact at 16 bits; at 10, the rounding to
            // 10 bits and the decoder's spread back to 16 (bit replication,
            // within a 16-bit code of `v × 65535 / 1023`).
            let bound = if bits == 16 { 0.0 } else { 0.5 + 1.0 / 64.0 };
            assert!(off <= bound, "{to:?} {name}: {off}");
        }
    }
}

// ── Gain maps ─────────────────────────────────────────────────────────────────

fn rendition() -> Option<SdrRendition> {
    Some(SdrRendition {
        to: ColourSpaceRef::Srgb,
        operator: ToneMapOperator::Bt2390,
        mode: ToneMapMode::PerChannel,
        source_peak_nits: PEAK,
        target_peak_nits: WHITE,
        gamut: GamutMap::Compress,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: true,
        grade: None,
    })
}

fn map_spec(scale: u8, channels: u8, quality: u8) -> GainMapEncode {
    GainMapEncode {
        scale,
        channels,
        quality,
        gamma: 1.0,
        offset_sdr: 1.0 / 64.0,
        offset_hdr: 1.0 / 64.0,
        gain_min_log2: -2.0,
        gain_max_log2: 3.0,
        hdr_capacity_min: 0.0,
        hdr_capacity_max: 3.0,
    }
}

/// The master rendered for SDR with a map beside it.
fn with_map(encode: Encode) -> ConvertRequest {
    ConvertRequest {
        sdr: rendition(),
        ..master(ColourSpaceRef::Rec2100Pq, encode, depth(Depth::Eight))
    }
}

/// A written gain-map file applied to its full headroom, as 16-bit PQ.
fn applied(input: InputFormat, file: Vec<u8>) -> Vec<u16> {
    let gm = probe(Source::Bytes(file.clone()))
        .unwrap()
        .gain_map
        .unwrap();
    assert!(
        gm.alternate_headroom_stops.is_some_and(|h| h <= 16.0),
        "{gm:?}"
    );
    let report = convert(ConvertRequest {
        source: Source::Bytes(file),
        input,
        resize: Resize::None,
        colour: ColourPolicy::Preserve,
        raw: None,
        grade: None,
        hdr: Some(HdrWorking {
            reference_white_nits: WHITE,
            peak_nits: PEAK,
            limit: HdrLimit::Clip,
        }),
        gain_map: Some(GainMapMode::Apply {
            headroom_stops: 16.0,
            signal: ColourSpaceRef::Rec2100Pq,
        }),
        ..master(ColourSpaceRef::Rec2100Pq, pixels16(), depth(Depth::Sixteen))
    })
    .unwrap();
    u16s(&report)
}

/// Mean and 99th percentile of |ΔY| per pixel of two Rec.2020 PQ buffers,
/// in 10-bit PQ codes of the luminance.
fn luminance_off(a: &[u16], b: &[u16]) -> (f64, f64) {
    let y = |p: &[u16]| -> f32 {
        let w = [0.2627f32, 0.6780, 0.0593];
        (0..3)
            .map(|k| w[k] * pq_eotf(f32::from(p[k]) / 65535.0))
            .sum()
    };
    let mut d: Vec<f64> = a
        .as_chunks::<3>()
        .0
        .iter()
        .zip(b.as_chunks::<3>().0)
        .map(|(p, q)| (f64::from(pq_inverse_eotf(y(p)) - pq_inverse_eotf(y(q))) * 1023.0).abs())
        .collect();
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    d.sort_by(f64::total_cmp);
    (mean, d[(d.len() as f64 * 0.99) as usize])
}

#[test]
fn a_raw_in_headroom_reads_back_from_its_gain_map_files() {
    let truth = u16s(
        &convert(master(
            ColourSpaceRef::Rec2100Pq,
            pixels16(),
            depth(Depth::Sixteen),
        ))
        .unwrap(),
    );
    let files: Vec<(&str, InputFormat, Encode, f64)> = vec![
        (
            "UltraHDR JPEG",
            InputFormat::Jpeg,
            Encode::Jpeg {
                quality: 100,
                subsampling: Subsampling::Yuv444,
                optimize: true,
                gain_map: Some(map_spec(1, 3, 100)),
            },
            1.2,
        ),
        (
            "AVIF tmap",
            InputFormat::Heif,
            Encode::Avif {
                quality: 100,
                lossless: true,
                bit_depth: 8,
                chroma: Chroma::Yuv444,
                speed: 9,
                matrix: YCbCrMatrix::Identity,
                gain_map: Some(map_spec(1, 3, 100)),
                threads: 4,
                tune: AvifTune::Ssim,
                tiling: AvifTiling::Single,
            },
            0.5,
        ),
    ];
    for (name, input, encode, bound) in files {
        let Some((file, report)) = written(with_map(encode)) else {
            eprintln!("{name}: no encoder in this build");
            continue;
        };
        // The base is the SDR rendition; the master is never written.
        assert!(
            report
                .render
                .nodes
                .iter()
                .any(|n| n.kind == "EncodeGainMapFile"),
            "{name}: the gain-map sink ran"
        );
        let info = probe(Source::Bytes(file.clone())).unwrap();
        assert_eq!(info.gain_map.unwrap().kind, GainMapKind::Iso21496, "{name}");
        let back = applied(input, file.clone());
        let (mean, p99) = luminance_off(&back, &truth);
        eprintln!(
            "{name}: {} bytes, the map applied comes back within a mean of {mean:.2} / p99 {p99:.2} ten-bit PQ codes of the master's luminance",
            file.len()
        );
        // Measured: JPEG 0.89 / p99 3.5 (a q100 4:4:4 base, an 8-bit
        // map); AVIF 0.29 / 0.63 (a lossless base).
        assert!(mean < bound, "{name}: mean {mean}, p99 {p99}");
    }
}

// ── Float ─────────────────────────────────────────────────────────────────────

fn resources(files: HashMap<String, Arc<Vec<u8>>>) -> Resources {
    Resources {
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
    }
}

/// Decode a TIFF of linear PixlRGB floats exactly as PIXL wrote it.
fn decode_f32_tiff(bytes: Vec<u8>) -> (u32, u32, Vec<f32>) {
    let mut files = HashMap::new();
    files.insert("src".to_string(), Arc::new(bytes));
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "decode".into(),
            kind: NodeKind::DecodeFile(DecodeFile {
                source: FileSource::Key("src".into()),
                input: InputFormat::Tiff,
                colour: SourceColour::Stated {
                    space: ColourSpaceRef::LinearPixlRgb,
                },
                gain_map: None,
                scale: DecodeScale::Full,
            })
            .into(),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "image".into(),
            from: uid,
        }],
    };
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: resources(files),
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Image(img) => (
            img.rect.width,
            img.rect.height,
            img.rgb.cpu().unwrap().to_vec(),
        ),
        other => panic!("not an image: {other:?}"),
    }
}

#[test]
fn a_raw_in_headroom_stays_float_in_a_float_tiff_and_raw_samples() {
    // Preserve: the scene-linear frame's own description (linear PixlRGB, by
    // PIXL's ICC profile: no CICP code names it), nothing rounded, light
    // above white kept as values above 1.
    let float = |encode: Encode| ConvertRequest {
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::LinearPixlRgb,
        },
        ..master(ColourSpaceRef::Rec2100Pq, encode, depth(Depth::F32))
    };
    let samples = convert(float(Encode::Pixels {
        sample: PixelSample::F32,
    }))
    .unwrap();
    assert!(
        samples
            .render
            .nodes
            .iter()
            .find(|n| n.kind == "EncodeFile")
            .and_then(|n| n.detail.as_deref())
            .is_some_and(|d| d.contains("F32")),
        "nothing rounds into F32"
    );
    let (width, height) = dimensions(&samples.render);
    let raw: Vec<f32> = samples
        .output
        .as_ref()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let above = raw.iter().filter(|&&v| v > 1.0).count();
    let max = raw.iter().copied().fold(f32::MIN, f32::max);
    eprintln!("float: {width}×{height}, {above} samples above 1.0, the largest {max:.3}");
    assert!(above > 1000 && max > 1.5, "{above} above 1, max {max}");

    let tiff = convert(float(Encode::Tiff {
        compression: TiffCompression::Deflate,
    }))
    .unwrap();
    let bytes = tiff.output.as_ref().unwrap().clone();
    let info = probe(Source::Bytes(bytes.clone())).unwrap();
    assert_eq!((info.depth, info.bits), (Depth::F32, 32));
    let (_w, _h, back) = decode_f32_tiff(bytes);
    assert!(
        back.iter()
            .zip(&raw)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the TIFF holds the same samples, bit for bit"
    );
    assert!(
        tiff.render
            .nodes
            .iter()
            .find(|n| n.kind == "EncodeFile")
            .and_then(|n| n.detail.as_deref())
            .is_some_and(|d| d.contains("F32")),
        "nothing rounds into a float TIFF"
    );
}
