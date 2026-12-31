//! LibRaw as PIXL's RAW decoder (Pass 6a), on real files from raw.pixls.us
//! (`tests/raws/fetch.sh`, provenance in `tests/raws/README.md`) and the two
//! committed fixtures:
//!
//! - every fetched file develops in each mode, or is refused by name (the
//!   DNGs through PIXL's own reader since Pass 6b, `tests/dng.rs`);
//! - a portrait shot comes out upright in every mode, and nothing it writes
//!   carries an Orientation tag to turn it twice;
//! - the black level a camera measures from its masked photosites leaves
//!   them at 0, noise kept on both sides;
//! - a developed frame carries the camera's own EXIF;
//! - a damaged file is an error, never a crash;
//! - decodes on several threads at once agree byte for byte;
//! - a TIFF PIXL wrote, carrying a camera's EXIF, is still a TIFF to probe.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::FileSource;
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::{
    Graph, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid, Value,
    render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

fn raws(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/raws")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: run `sh tests/raws/fetch.sh`",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn images(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn linear_pixlrgb_icc() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/pixlrgb/PixlRGB-linear.icc");
    std::fs::read(path).unwrap()
}

fn request(source: Source, raw: RawMode, encode: Encode) -> ConvertRequest {
    let (depth, color) = match &raw {
        RawMode::Scene { .. } => (
            Some(Depth::F32),
            ColorPolicy::Assign {
                to: ColorSpaceRef::Icc(linear_pixlrgb_icc()),
            },
        ),
        RawMode::Develop { srgb_gamma, .. } => (
            None,
            ColorPolicy::Assign {
                to: if *srgb_gamma {
                    ColorSpaceRef::Srgb
                } else {
                    ColorSpaceRef::LinearSrgb
                },
            },
        ),
        RawMode::EmbeddedPreview => (
            Some(Depth::Eight),
            ColorPolicy::Assign {
                to: ColorSpaceRef::Srgb,
            },
        ),
    };
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth,
            channels: None,
        },
        encode,
        metadata: MetadataPolicy::strip_all(),
        color,
        raw: Some(raw),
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

const SCENE: RawMode = RawMode::Scene {
    white_balance: RawWhiteBalance::AsShot,
    highlights: Highlights::Unclipped,
    crop: DngCrop::Best,
    denoise: None,
    resolution: RawResolution::Full,
    colour: CameraColour::Container,
    dng_opcodes: DngOpcodes::APPLY,
    mosaic_denoise: None,
    demosaic: pixl_engine::SceneDemosaic::Classic,
};

const DEVELOP: RawMode = RawMode::Develop {
    scaling: true,
    demosaic: true,
    white_balance: true,
    calibrate: true,
    srgb_gamma: true,
    crop: DngCrop::Best,
    resolution: RawResolution::Full,
    colour: CameraColour::Container,
    dng_opcodes: DngOpcodes::APPLY,
};

fn pixels(sample: PixelSample) -> Encode {
    Encode::Pixels { sample }
}

/// Run `mode` on `file` into raw samples.
fn run(file: &str, mode: RawMode) -> Result<ConvertGraphReport, PixlError> {
    let sample = match mode {
        RawMode::Scene { .. } => PixelSample::F32,
        RawMode::Develop { .. } => PixelSample::U16,
        RawMode::EmbeddedPreview => PixelSample::U8,
    };
    convert(ConvertRequest {
        metadata: PIXELS_METADATA,
        ..request(Source::Path(file.to_string()), mode, pixels(sample))
    })
}

/// `Encode::Pixels` states its colour in the report, which `metadata.icc`
/// asks for.
const PIXELS_METADATA: MetadataPolicy = MetadataPolicy {
    exif: false,
    icc: true,
    xmp: false,
    iptc: false,
};

fn written(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

fn encode_detail(report: &ConvertGraphReport) -> &str {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output")
}

/// The output's `(width, height, channels)`, from the sink's report line.
fn output_dims(report: &ConvertGraphReport) -> (u32, u32, u8) {
    let sizes = encode_detail(report)
        .split_whitespace()
        .nth(1)
        .expect("dimensions");
    let mut parts = sizes.split('×');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

fn decode_ms(report: &ConvertGraphReport) -> f64 {
    report
        .render
        .nodes
        .iter()
        .filter(|n| {
            matches!(
                n.kind,
                "RawDecode" | "RawDevelop" | "RawEmbeddedPreview" | "DecodeFile"
            )
        })
        .map(|n| n.micros)
        .sum::<u64>() as f64
        / 1000.0
}

fn floats(report: &ConvertGraphReport) -> Vec<f32> {
    written_bytes(report)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A written report's bytes, without consuming it.
fn written_bytes(report: &ConvertGraphReport) -> &[u8] {
    match &report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

/// The metadata a file carries, through `SourceMetadata`.
fn meta_of(input: InputFormat, bytes: &[u8]) -> Meta {
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "meta".into(),
            kind: NodeKind::SourceMetadata(SourceMetadata {
                source: FileSource::Key("src".into()),
                input,
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "meta".into(),
            from: uid,
        }],
    };
    let mut resources = Resources {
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
    };
    resources
        .files
        .insert("src".into(), Arc::new(bytes.to_vec()));
    let report = render(RenderRequest {
        graph,
        outputs: vec!["meta".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .expect("render SourceMetadata");
    match &report.outputs[0].1 {
        Value::Measurement(m) => (**m).downcast_ref::<Meta>().unwrap().clone(),
        other => panic!("expected Meta, got {other:?}"),
    }
}

/// The EXIF orientation from a TIFF/EXIF blob (0 absent).
fn exif_orientation(blob: &[u8]) -> u16 {
    let Some(blob) = blob.strip_prefix(b"Exif\0\0").or(Some(blob)) else {
        return 0;
    };
    let exif = Exif::read(blob);
    exif.ifd0_u16(0x0112).unwrap_or(0)
}

/// A small TIFF/EXIF reader for the few tags these tests check.
struct Exif {
    blob: Vec<u8>,
    big: bool,
    ifd0: Vec<ExifEntry>,
    exif: Vec<ExifEntry>,
}

#[derive(Clone, Copy)]
struct ExifEntry {
    tag: u16,
    kind: u16,
    count: u32,
    value: [u8; 4],
}

impl Exif {
    fn read(blob: &[u8]) -> Exif {
        let big = match blob.get(..2) {
            Some(b"MM") => true,
            Some(b"II") => false,
            _ => {
                return Exif {
                    blob: Vec::new(),
                    big: false,
                    ifd0: Vec::new(),
                    exif: Vec::new(),
                };
            }
        };
        let mut exif = Exif {
            blob: blob.to_vec(),
            big,
            ifd0: Vec::new(),
            exif: Vec::new(),
        };
        let Some(offset) = exif.u32_at(4) else {
            return exif;
        };
        exif.ifd0 = exif.entries(offset as usize);
        if let Some(e) = exif.ifd0.iter().find(|e| e.tag == 0x8769)
            && let Some(off) = exif.entry_u32(e)
        {
            exif.exif = exif.entries(off as usize);
        }
        exif
    }

    fn u16_at(&self, o: usize) -> Option<u16> {
        let b = self.blob.get(o..o + 2)?;
        Some(if self.big {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    }

    fn u32_at(&self, o: usize) -> Option<u32> {
        let b = self.blob.get(o..o + 4)?;
        Some(if self.big {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    }

    fn entries(&self, offset: usize) -> Vec<ExifEntry> {
        let Some(count) = self.u16_at(offset) else {
            return Vec::new();
        };
        (0..count as usize)
            .filter_map(|i| {
                let at = offset + 2 + i * 12;
                let b = self.blob.get(at..at + 12)?;
                Some(ExifEntry {
                    tag: self.u16_at(at)?,
                    kind: self.u16_at(at + 2)?,
                    count: self.u32_at(at + 4)?,
                    value: [b[8], b[9], b[10], b[11]],
                })
            })
            .collect()
    }

    fn entry_u16(&self, e: &ExifEntry) -> Option<u16> {
        if e.kind == 4 {
            return self.entry_u32(e).and_then(|v| u16::try_from(v).ok());
        }
        Some(if self.big {
            u16::from_be_bytes([e.value[0], e.value[1]])
        } else {
            u16::from_le_bytes([e.value[0], e.value[1]])
        })
    }

    fn entry_u32(&self, e: &ExifEntry) -> Option<u32> {
        Some(if self.big {
            u32::from_be_bytes(e.value)
        } else {
            u32::from_le_bytes(e.value)
        })
    }

    fn ifd0_u16(&self, tag: u16) -> Option<u16> {
        let e = self.ifd0.iter().find(|e| e.tag == tag)?;
        self.entry_u16(e)
    }

    fn text(&self, entries: &[ExifEntry], tag: u16) -> Option<String> {
        let e = entries.iter().find(|e| e.tag == tag)?;
        let n = e.count as usize;
        let bytes = if n <= 4 {
            e.value[..n].to_vec()
        } else {
            let off = self.entry_u32(e)? as usize;
            self.blob.get(off..off + n)?.to_vec()
        };
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        Some(String::from_utf8_lossy(&bytes[..end]).into_owned())
    }

    fn has(&self, entries: &[ExifEntry], tag: u16) -> bool {
        entries.iter().any(|e| e.tag == tag)
    }
}

/// What a mode must do with a file: develop (and how many channels), or be
/// refused with an `Unsupported` naming this operation.
#[derive(Clone, Copy, Debug)]
enum Want {
    Ok(u8),
    Refused(&'static str),
}

#[test]
fn every_fetched_raw_develops_or_is_refused_by_name() {
    use Want::*;
    // (file, Scene, Develop, EmbeddedPreview)
    let table: &[(&str, Want, Want, Want)] = &[
        ("canon_r6m2.CR3", Ok(3), Ok(3), Ok(3)),
        ("canon_r5.CR3", Ok(3), Ok(3), Ok(3)),
        // A dual pixel RAW: two frames, never reduced to one silently.
        (
            "canon_r5_dualpixel.CR3",
            Refused("raw frames"),
            Refused("raw frames"),
            Ok(3),
        ),
        ("sony_a7r4.ARW", Ok(3), Ok(3), Ok(3)),
        ("canon_350d_portrait.CR2", Ok(3), Ok(3), Ok(3)),
        ("nikon_df_portrait.NEF", Ok(3), Ok(3), Ok(3)),
        ("sony_a7m4.ARW", Ok(3), Ok(3), Ok(3)),
        ("panasonic_lx7.RW2", Ok(3), Ok(3), Ok(3)),
        ("olympus_e410.ORF", Ok(3), Ok(3), Ok(3)),
        ("pentax_kx.DNG", Ok(3), Ok(3), Ok(3)),
        ("leica_m9.DNG", Ok(3), Ok(3), Ok(3)),
        // A cinema-style DNG with no preview in it.
        (
            "sigma_fp_12bit.DNG",
            Ok(3),
            Ok(3),
            Refused("raw embedded preview"),
        ),
        // A monochrome sensor: no colour filter array for Scene; Develop
        // gives its one grey channel.
        (
            "leica_monochrom.DNG",
            Refused("raw scene develop"),
            Ok(1),
            Ok(3),
        ),
        // Lossy-JPEG DNGs (Adobe's converter): linear frames, 8-bit JPEG
        // tiles, read by PIXL's own DNG reader since Pass 6b. Scene reads
        // colour filter arrays only (linear DNG is Pass 28's).
        (
            "adobe_lossy_cfa.DNG",
            Refused("raw scene develop"),
            Ok(3),
            Ok(3),
        ),
        (
            "adobe_lossy_rgb.DNG",
            Refused("raw scene develop"),
            Ok(3),
            Ok(3),
        ),
        // Apple's ProRAW (2020): a linear DNG, lossless JPEG. Scene reads
        // colour filter arrays only (linear DNG is Pass 28's); Develop
        // calibrates it without a demosaic.
        (
            "iphone12pro_proraw.DNG",
            Refused("raw scene develop"),
            Ok(3),
            Ok(3),
        ),
    ];
    for &(name, scene, develop, preview) in table {
        let file = raws(name);
        let probed = probe(Source::Path(file.clone()));
        match (&probed, develop) {
            (Result::Ok(info), _) => {
                assert_eq!(info.input, InputFormat::Raw, "{name}");
                // DNG is PIXL's own reader's; the rest LibRaw's.
                assert_eq!(info.dng.is_some(), name.ends_with(".DNG"), "{name}");
                if !matches!(scene, Refused(_)) {
                    // The Scene develop reads a Bayer CFA.
                    assert_eq!(info.raw_cfa, Some(RawCfa::Bayer), "{name}");
                }
            }
            // A DNG LibRaw cannot read is refused by probe too, by name.
            (Err(PixlError::Unsupported { operation, .. }), Refused("raw decode")) => {
                assert_eq!(operation, "raw decode", "{name}")
            }
            (other, _) => panic!("{name}: probe gave {other:?}"),
        }
        for (mode, want) in [
            (SCENE, scene),
            (DEVELOP, develop),
            (RawMode::EmbeddedPreview, preview),
        ] {
            let got = run(&file, mode.clone());
            match (want, &got) {
                (Ok(channels), Result::Ok(report)) => {
                    let (width, height, got_channels) = output_dims(report);
                    assert_eq!(got_channels, channels, "{name} {mode:?}");
                    assert!(width > 0 && height > 0, "{name} {mode:?}");
                    if let RawMode::Scene { .. } = mode {
                        let v = floats(report);
                        assert!(
                            v.iter().all(|s| s.is_finite()),
                            "{name}: a sample is not finite"
                        );
                    }
                    eprintln!(
                        "{name} {}: {width}×{height}, decode {:.1} ms",
                        match mode {
                            RawMode::Scene { .. } => "scene",
                            RawMode::Develop { .. } => "develop",
                            RawMode::EmbeddedPreview => "preview",
                        },
                        decode_ms(report)
                    );
                }
                (Refused(op), Err(PixlError::Unsupported { operation, .. })) => {
                    assert_eq!(operation, op, "{name} {mode:?}: {got:?}")
                }
                _ => panic!("{name} {mode:?}: wanted {want:?}, got {got:?}"),
            }
        }
    }
}

#[test]
fn a_portrait_raw_is_upright_in_every_mode_and_says_no_orientation() {
    // A Nikon held one way (EXIF 6) and a Canon the other (EXIF 8).
    for (name, orientation) in [("nikon_df_portrait.NEF", 6), ("canon_350d_portrait.CR2", 8)] {
        let file = raws(name);
        let info = probe(Source::Path(file.clone())).unwrap();
        // The camera's value beside it; nothing left to apply.
        assert_eq!(
            (info.orientation, info.exif_orientation),
            (1, orientation),
            "{name}"
        );
        // The landscape sensor, reported as the upright frame it develops to.
        assert!(info.height > info.width, "{name}: probe reports it upright");
        let mut sizes = Vec::new();
        for mode in [
            SCENE,
            DEVELOP,
            RawMode::EmbeddedPreview,
            RawMode::Scene {
                white_balance: RawWhiteBalance::AsShot,
                highlights: Highlights::Unclipped,
                crop: DngCrop::Best,
                denoise: None,
                resolution: RawResolution::Cell,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
                mosaic_denoise: None,
                demosaic: pixl_engine::SceneDemosaic::Classic,
            },
        ] {
            let report = run(&file, mode.clone()).unwrap();
            let (width, height, _) = output_dims(&report);
            assert!(
                height > width,
                "{name} {mode:?}: {width}×{height} is not upright"
            );
            sizes.push((width, height));
        }
        // The half-size develop is the full one's frame at half the size,
        // turned the same way.
        let ((w, h), (cw, ch)) = (sizes[0], sizes[3]);
        assert!(
            w / 2 - cw <= 1 && h / 2 - ch <= 1,
            "{name}: {w}×{h} → {cw}×{ch}"
        );
        // The written frame carries the camera's EXIF without the tag.
        let png = convert(ConvertRequest {
            metadata: MetadataPolicy::preserve_all(),
            ..request(
                Source::Path(file),
                DEVELOP,
                Encode::Png {
                    compression: PngCompression::Fast,
                    filter: PngFilter::NoFilter,
                },
            )
        })
        .unwrap();
        let bytes = written_bytes(&png);
        let meta = meta_of(InputFormat::Png, bytes);
        let blob = meta.exif.expect("the camera's EXIF");
        assert_eq!(exif_orientation(&blob), 0, "{name}");
    }
}

#[test]
fn the_masked_photosites_read_zero_with_their_noise_on_both_sides() {
    // The CR2 carries 264 masked columns at its left (rawler and LibRaw
    // agree on the area); LibRaw measures the black level from them. Scene
    // over the whole sensor keeps the negatives, so their mean is the
    // black's own rounding — a hair from 0 — and noise falls on both sides.
    let report = convert(ConvertRequest {
        metadata: PIXELS_METADATA,
        ..request(
            Source::Path(images("raw_test.CR2")),
            RawMode::Scene {
                white_balance: RawWhiteBalance::AsShot,
                highlights: Highlights::Unclipped,
                crop: DngCrop::None,
                denoise: None,
                resolution: RawResolution::Full,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
                mosaic_denoise: None,
                demosaic: pixl_engine::SceneDemosaic::Classic,
            },
            pixels(PixelSample::F32),
        )
    })
    .unwrap();
    let (width, height, _) = output_dims(&report);
    let w = width as usize;
    let v = floats(&report);
    let (mut sum, mut neg, mut n) = ([0f64; 3], 0usize, 0usize);
    for row in 60..height as usize - 60 {
        for col in 8..240 {
            for c in 0..3 {
                let s = f64::from(v[3 * (row * w + col) + c]);
                sum[c] += s;
                neg += usize::from(s < 0.0);
                n += 1;
            }
        }
    }
    let means = sum.map(|s| s / (n / 3) as f64);
    eprintln!(
        "masked area: means {means:?}, {:.1}% negative",
        100.0 * neg as f64 / n as f64
    );
    for m in means {
        assert!(m.abs() < 2e-4, "{means:?}");
    }
    assert!(neg as f64 > 0.3 * n as f64, "{neg} of {n} negative");
}

#[test]
fn a_developed_frame_carries_the_cameras_own_exif() {
    for file in [
        images("raw_test.CR2"),
        raws("canon_r6m2.CR3"),
        raws("nikon_df_portrait.NEF"),
    ] {
        let png = convert(ConvertRequest {
            metadata: MetadataPolicy::preserve_all(),
            ..request(
                Source::Path(file.clone()),
                DEVELOP,
                Encode::Png {
                    compression: PngCompression::Fast,
                    filter: PngFilter::NoFilter,
                },
            )
        })
        .unwrap();
        let meta = meta_of(InputFormat::Png, written_bytes(&png));
        let blob = meta.exif.expect("the camera's EXIF");
        let exif = Exif::read(&blob);
        let make = exif.text(&exif.ifd0, 0x010F);
        let want = if file.ends_with(".NEF") {
            "NIKON CORPORATION"
        } else {
            "Canon"
        };
        assert_eq!(make.as_deref(), Some(want), "{file}: the camera's own Make");
        assert!(!exif.has(&exif.ifd0, 0x0112), "{file}: no Orientation");
        // Exposure time, f-number, ISO, exposure program, flash, date: the
        // camera's own entries, not a reconstruction.
        for tag in [0x829A, 0x829D, 0x8827, 0x8822, 0x9209, 0x9003] {
            assert!(exif.has(&exif.exif, tag), "{file}: tag {tag:#06x}");
        }
        // The makernote stays with the RAW: its offsets point into that file.
        assert!(!exif.has(&exif.exif, 0x927C), "{file}");
    }
}

/// A seeded byte stream for the damaged-file test.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn a_damaged_raw_is_an_error_not_a_crash() {
    // LibRaw is C++ parsing untrusted bytes inside the host's process: a cut
    // file and flipped bytes in its headers must come back as an error (or a
    // frame), never take the process down.
    for name in ["panasonic_lx7.RW2", "canon_r6m2.CR3", "pentax_kx.DNG"] {
        let data = std::fs::read(raws(name)).unwrap();
        let mut cases: Vec<Vec<u8>> = [16, 4, 2]
            .iter()
            .map(|d| data[..data.len() / d].to_vec())
            .collect();
        cases.push(data[..data.len() - data.len() / 16].to_vec());
        for k in 0..6u64 {
            let mut bad = data.clone();
            let span = bad.len().min(256 * 1024);
            for j in 0..8u64 {
                let at = (mix(k * 64 + j) % span as u64) as usize;
                bad[at] ^= (mix(k * 64 + j + 32) & 0xff) as u8 | 1;
            }
            cases.push(bad);
        }
        let (mut ok, mut err) = (0, 0);
        for bytes in cases {
            let _ = probe(Source::Bytes(bytes.clone()));
            match convert(ConvertRequest {
                metadata: PIXELS_METADATA,
                ..request(Source::Bytes(bytes), SCENE, pixels(PixelSample::F32))
            }) {
                Result::Ok(_) => ok += 1,
                Err(_) => err += 1,
            }
        }
        eprintln!("{name}: {ok} developed, {err} refused");
    }
}

#[test]
fn a_file_cut_short_is_refused_not_developed_from_stale_bytes() {
    // LibRaw's Panasonic and Olympus loaders read a cut file's missing bytes
    // as nothing and carry on, counting no data error: the shim counts what
    // `unpack` asked for past the end. Cuts of the RW2 and the ORF (which
    // would otherwise develop) and of a CR2, from a half to the last
    // sixteenth.
    for name in [
        "panasonic_lx7.RW2",
        "canon_350d_portrait.CR2",
        "olympus_e410.ORF",
    ] {
        let data = std::fs::read(raws(name)).unwrap();
        // The whole file develops: what its loader reads ahead is allowed.
        assert!(
            convert(ConvertRequest {
                metadata: PIXELS_METADATA,
                ..request(Source::Bytes(data.clone()), SCENE, pixels(PixelSample::F32))
            })
            .is_ok(),
            "{name}"
        );
        for keep in [8, 12, 15] {
            let cut = data[..data.len() * keep / 16].to_vec();
            match convert(ConvertRequest {
                metadata: PIXELS_METADATA,
                ..request(Source::Bytes(cut), SCENE, pixels(PixelSample::F32))
            }) {
                // The CR2's loader fails a cut itself; the RW2's and the
                // ORF's are caught by the count.
                Err(PixlError::Decode { detail, .. }) => {
                    if !name.ends_with(".CR2") {
                        assert!(
                            detail.contains("ends before"),
                            "{name} at {keep}/16: {detail}"
                        );
                    }
                    eprintln!("{name} at {keep}/16: {detail}");
                }
                other => panic!("{name} at {keep}/16: {other:?}"),
            }
        }
    }
}

#[test]
fn decodes_on_several_threads_at_once_agree() {
    let file = raws("canon_r6m2.CR3");
    let alone = written(run(&file, SCENE).unwrap());
    let together: Vec<Vec<u8>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| s.spawn(|| written(run(&file, SCENE).unwrap())))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for out in together {
        assert!(out == alone, "a concurrent decode differs");
    }
}

#[test]
fn a_tiff_carrying_a_cameras_exif_is_still_a_tiff() {
    // LibRaw would claim some TIFFs as RAWs; a TIFF PIXL writes from a camera
    // frame (its Make and Model in IFD0) must probe as what it is.
    // Colour channels the develop makes (3); a stated count that changes
    // them is refused by `pixel.channels` (docs/engine/surface.md), so the
    // grey cases the pre-graph engine converted to are not stated here.
    let cases: [(Option<u8>, Option<Depth>); 2] = [
        (Some(3), Some(Depth::Sixteen)),
        (Some(3), Some(Depth::Eight)),
    ];
    for (channels, depth) in cases {
        let tiff = convert(ConvertRequest {
            metadata: MetadataPolicy::preserve_all(),
            pixel: PixelSpec { depth, channels },
            ..request(
                Source::Path(images("raw_test.CR2")),
                DEVELOP,
                Encode::Tiff {
                    compression: TiffCompression::None,
                },
            )
        })
        .unwrap();
        let info = probe(Source::Bytes(written(tiff))).unwrap();
        assert_eq!(info.input, InputFormat::Tiff, "{channels:?} {depth:?}");
        assert!(!info.is_raw_mosaic);
        assert!(info.has_exif, "the camera's EXIF went in");
    }
}

#[test]
fn a_panasonic_and_an_olympus_raw_probe_as_raw() {
    for name in ["panasonic_lx7.RW2", "olympus_e410.ORF"] {
        let info = probe(Source::Path(raws(name))).unwrap();
        assert_eq!(
            (info.input, info.format.as_str()),
            (InputFormat::Raw, "raw"),
            "{name}"
        );
        assert!(
            info.is_raw_mosaic && info.has_exif && info.as_shot_white.is_some(),
            "{name}"
        );
    }
}
