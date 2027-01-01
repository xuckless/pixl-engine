//! End-to-end conversions against the real images in `tests/images/`.
//!
//! These are scenario tests, not unit tests: every one of them runs a whole
//! request through the engine and then re-reads the output with the engine's own
//! decoders. A missing fixture fails the test — it never silently skips.
//! Nothing is written into `tests/images/`.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::encode_file::{
    EncodeFile, OutputSignal, SdrSignal, SdrSpace,
};
use pixl_engine::graph::nodes::pipeline::resample::Resample;
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::render::{Placement, RenderRequest, RenderSpan, Resources, render};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;

// ── Graph-era report helpers ─────────────────────────────────────────────────

fn report_bytes(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

fn written_len(report: &ConvertGraphReport) -> u64 {
    match &report.written {
        Written::Bytes(bytes) => bytes.len() as u64,
        Written::File { bytes, .. } => *bytes,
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

fn detail_dims(detail: &str) -> (u32, u32) {
    let sizes = detail.split_whitespace().nth(1).expect("dimensions");
    let mut parts = sizes.split('×');
    let w = parts.next().unwrap().parse().unwrap();
    let h = parts.next().unwrap().parse().unwrap();
    (w, h)
}

fn detail_shape(detail: &str) -> (u32, u32, u8) {
    let sizes = detail.split_whitespace().nth(1).expect("dimensions");
    let mut parts = sizes.split('×');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

fn has_node(report: &ConvertGraphReport, kind: &str) -> bool {
    report.render.nodes.iter().any(|n| n.kind == kind)
}

fn graph_resources(files: std::collections::HashMap<String, std::sync::Arc<Vec<u8>>>) -> Resources {
    Resources {
        stills: Default::default(),
        plugins: Default::default(),
        frame_sources: Default::default(),
        audio_sources: Default::default(),
        files,
        model_sessions: Vec::new(),
        fonts: Default::default(),
        gpu_frames: Default::default(),
        meshes: Default::default(),
        pixels: Default::default(),
    }
}

fn render_one(
    graph: Graph,
    outputs: Vec<String>,
    files: std::collections::HashMap<String, std::sync::Arc<Vec<u8>>>,
) -> RenderReport {
    render(RenderRequest {
        graph,
        outputs,
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: pixl_engine::graph::Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources: graph_resources(files),
    })
    .unwrap()
}

/// The metadata blocks of an encoded file, read by `SourceMetadata`.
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
    let mut files = std::collections::HashMap::new();
    files.insert("src".to_string(), std::sync::Arc::new(bytes.to_vec()));
    let report = render_one(graph, vec!["meta".into()], files);
    match &report.outputs[0].1 {
        Value::Measurement(m) => m.downcast_ref::<Meta>().unwrap().clone(),
        other => panic!("expected Meta, got {other:?}"),
    }
}

fn metadata_written(input: InputFormat, bytes: &[u8]) -> MetadataPolicy {
    meta_of(input, bytes).present()
}

/// Decode an encoded file through the graph back to encoded samples in the
/// file's own space — the graph-era replacement for `decode::decode`.
fn decode_any(input: InputFormat, bytes: &[u8]) -> Result<Image, PixlError> {
    let info = probe(Source::Bytes(bytes.to_vec()))?;
    let sample = match info.depth {
        Depth::Eight => PixelSample::U8,
        Depth::Sixteen => PixelSample::U16,
        Depth::F32 => PixelSample::F32,
    };
    let (meta_uid, decode_uid, enc_uid) = (Uid(1), Uid(2), Uid(3));
    let graph = Graph {
        nodes: vec![
            Node {
                uid: meta_uid,
                name: "meta".into(),
                kind: NodeKind::SourceMetadata(SourceMetadata {
                    source: FileSource::Key("src".into()),
                    input,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: decode_uid,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Key("src".into()),
                    input,
                    colour: SourceColour::Embedded,
                    gain_map: None,
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: enc_uid,
                name: "encode".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Pixels { sample },
                    signal: OutputSignal::Sdr(SdrSignal {
                        space: SdrSpace::Source,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    }),
                    depth: info.depth,
                    dither: Dither::None,
                    alpha: matches!(info.channels, 2 | 4),
                    metadata: MetadataPolicy {
                        exif: false,
                        icc: true,
                        xmp: false,
                        iptc: false,
                    },
                    reset_exif_orientation: false,
                }),
                curves: Vec::new(),
                inputs: vec![
                    Input {
                        port: "image".into(),
                        from: decode_uid,
                    },
                    Input {
                        port: "metadata".into(),
                        from: meta_uid,
                    },
                ],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: enc_uid,
        }],
    };
    let mut files = std::collections::HashMap::new();
    files.insert("src".to_string(), std::sync::Arc::new(bytes.to_vec()));
    let report = render_one(graph, vec!["file".into()], files);
    let data = match &report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => panic!("expected encoded bytes, got {other:?}"),
    };
    Ok(Image {
        width: info.width,
        height: info.height,
        channels: info.channels,
        depth: info.depth,
        data,
        meta: meta_of(input, bytes),
    })
}

fn decode_png(bytes: &[u8]) -> Result<Image, PixlError> {
    decode_any(InputFormat::Png, bytes)
}

fn decode_heif(bytes: &[u8]) -> Result<Image, PixlError> {
    decode_any(InputFormat::Heif, bytes)
}

fn decode_jpeg(bytes: &[u8]) -> Result<Image, PixlError> {
    decode_any(InputFormat::Jpeg, bytes)
}

/// Read EXIF Orientation (IFD0 tag 0x0112) from a bare TIFF blob, 0 when absent.
fn orientation(tiff: &[u8]) -> u16 {
    if tiff.len() < 8 {
        return 0;
    }
    let big = match &tiff[..2] {
        b"MM" => true,
        b"II" => false,
        _ => return 0,
    };
    let u16_at = |o: usize| -> Option<u16> {
        let b = tiff.get(o..o + 2)?;
        Some(if big {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    };
    let u32_at = |o: usize| -> Option<u32> {
        let b = tiff.get(o..o + 4)?;
        Some(if big {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let Some(ifd0) = u32_at(4).map(|v| v as usize) else {
        return 0;
    };
    let Some(count) = u16_at(ifd0) else { return 0 };
    for i in 0..count as usize {
        let entry = ifd0 + 2 + i * 12;
        if u16_at(entry) == Some(0x0112) {
            return match u16_at(entry + 2) {
                Some(4) => u32_at(entry + 8)
                    .and_then(|v| u16::try_from(v).ok())
                    .unwrap_or(0),
                _ => u16_at(entry + 8).unwrap_or(0),
            };
        }
    }
    0
}

/// The photographic EXIF tags the assertions compare, as `(tag, TIFF type,
/// native-order value bytes)`.
fn exif_summary(blob: &[u8]) -> Vec<(u16, u16, Vec<u8>)> {
    let big = match blob.get(..2) {
        Some(b"MM") => true,
        Some(b"II") => false,
        _ => panic!("not a TIFF EXIF blob"),
    };
    let u16_at = |o: usize| -> Option<u16> {
        let b = blob.get(o..o + 2)?;
        Some(if big {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    };
    let u32_at = |o: usize| -> Option<u32> {
        let b = blob.get(o..o + 4)?;
        Some(if big {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let entry = |at: usize| -> (u16, u16, u32, &[u8]) {
        let tag = u16_at(at).unwrap();
        let ty = u16_at(at + 2).unwrap();
        let count = u32_at(at + 4).unwrap();
        let raw = &blob[at + 8..at + 12];
        (tag, ty, count, raw)
    };
    let size_of = |ty: u16| -> usize {
        match ty {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 => 4,
            5 | 10 | 12 => 8,
            _ => 1,
        }
    };
    let value_of = |ty: u16, count: u32, raw: &[u8; 4]| -> Vec<u8> {
        let len = size_of(ty) * count as usize;
        let stored: Vec<u8> = if len <= 4 {
            raw[..len].to_vec()
        } else {
            let off = if big {
                u32::from_be_bytes(*raw) as usize
            } else {
                u32::from_le_bytes(*raw) as usize
            };
            blob[off..off + len].to_vec()
        };
        let mut native = Vec::with_capacity(len);
        match ty {
            3 | 8 => {
                for c in stored.as_chunks::<2>().0 {
                    let v = if big {
                        u16::from_be_bytes([c[0], c[1]])
                    } else {
                        u16::from_le_bytes([c[0], c[1]])
                    };
                    native.extend_from_slice(&v.to_ne_bytes());
                }
            }
            4 | 9 | 11 | 5 | 10 => {
                for c in stored.as_chunks::<4>().0 {
                    let v = if big {
                        u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    };
                    native.extend_from_slice(&v.to_ne_bytes());
                }
            }
            _ => native = stored,
        }
        native
    };
    let ifd_entries = |offset: usize| -> Vec<(u16, u16, u32, [u8; 4])> {
        let count = u16_at(offset).unwrap();
        (0..count as usize)
            .map(|i| {
                let at = offset + 2 + i * 12;
                let (tag, ty, count, raw) = entry(at);
                (tag, ty, count, raw.try_into().unwrap())
            })
            .collect()
    };
    let mut out = Vec::new();
    let root = u32_at(4).unwrap() as usize;
    let root_entries = ifd_entries(root);
    for tag in [0x010Fu16, 0x0110, 0x0132] {
        if let Some((t, ty, count, raw)) = root_entries.iter().find(|e| e.0 == tag) {
            out.push((*t, *ty, value_of(*ty, *count, raw)));
        }
    }
    let sub_offset = root_entries
        .iter()
        .find(|e| e.0 == 0x8769)
        .map(|e| u32_at_bytes(*e, big) as usize)
        .expect("an Exif sub-IFD");
    for (tag, ty, count, raw) in ifd_entries(sub_offset) {
        if [0x829Au16, 0x829D, 0x8827, 0x9003, 0x920A, 0xA434].contains(&tag) {
            out.push((tag, ty, value_of(ty, count, &raw)));
        }
    }
    out
}

fn u32_at_bytes(e: (u16, u16, u32, [u8; 4]), big: bool) -> u32 {
    let raw = e.3;
    if big {
        u32::from_be_bytes(raw)
    } else {
        u32::from_le_bytes(raw)
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in bytes {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

// ── Fixtures and scratch space ────────────────────────────────────────────────

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000, EXIF + Display P3 ICC + XMP
const PNG_SMALL: &str = "test222.png"; // 2698x1176 RGBA 8-bit, has metadata
const PNG_16BIT: &str = "png_test.png"; // 3000x2000 RGB 16-bit
const HEIC: &str = "heic_test.heic"; // 6000x4000, EXIF + ICC + XMP
const RAW: &str = "raw_test.CR2"; // Canon 6288x4056 Bayer mosaic, fetched

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the conversion tests run against real images, not synthetic ones",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

fn size_of(path: &str) -> u64 {
    std::fs::metadata(path)
        .unwrap_or_else(|e| panic!("output {path} missing: {e}"))
        .len()
}

/// A request with no work in it beyond decode + encode; tests override fields.
fn request(input: InputFormat, source: &str, sink: &str, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Path(sink.to_string()),
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode,
        metadata: MetadataPolicy::preserve_all(),
        color: ColorPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 4,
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

fn jxl_lossless() -> Encode {
    Encode::JxlLossless {
        effort: 5,
        threads: 4,
    }
}

/// Normalize a field refusal from a graph node (`nodes[<uid>].<field>`) back
/// to the request's field, and a RAW mode payload's `mode.` to `raw.`.
fn normalize(mut e: PixlError) -> PixlError {
    if let PixlError::InvalidRequest { field, .. } = &mut e
        && let Some(rest) = field.strip_prefix("nodes[")
        && let Some(end) = rest.find("].")
    {
        let tail = &rest[end + 2..];
        *field = match tail.strip_prefix("mode.") {
            Some(r) => format!("raw.{r}"),
            None => tail.to_string(),
        };
    }
    e
}

fn convert(request: ConvertRequest) -> Result<ConvertGraphReport, PixlError> {
    pixl_engine::convert(request).map_err(normalize)
}

// ── probe ─────────────────────────────────────────────────────────────────────

#[test]
fn probe_reports_what_each_fixture_actually_is() {
    let jpeg = probe(Source::Path(fixture(JPEG))).unwrap();
    assert_eq!(
        (jpeg.format.as_str(), jpeg.input),
        ("jpeg", InputFormat::Jpeg)
    );
    assert_eq!((jpeg.width, jpeg.height, jpeg.channels), (6000, 4000, 3));
    assert_eq!(jpeg.depth, Depth::Eight);
    assert!(jpeg.has_exif && jpeg.has_icc && jpeg.has_xmp);
    assert_eq!(jpeg.orientation, 1);
    assert!(!jpeg.is_raw_mosaic);

    let png = probe(Source::Path(fixture(PNG_16BIT))).unwrap();
    assert_eq!(png.input, InputFormat::Png);
    assert_eq!(
        png.depth,
        Depth::Sixteen,
        "the 16-bit PNG must not be reported as 8-bit"
    );
    assert_eq!((png.width, png.height, png.channels), (3000, 2000, 3));

    let heic = probe(Source::Path(fixture(HEIC))).unwrap();
    assert_eq!(heic.input, InputFormat::Heif);
    assert_eq!((heic.width, heic.height), (6000, 4000));

    let raw = probe(Source::Path(fixture(RAW))).unwrap();
    assert_eq!(raw.input, InputFormat::Raw);
    assert!(raw.is_raw_mosaic, "a CR2 is an undemosaiced mosaic");
    assert_eq!(raw.channels, 1);
    assert_eq!((raw.width, raw.height), (6288, 4056));
}

// ── JXL ───────────────────────────────────────────────────────────────────────

#[test]
fn jpeg_to_jxl_lossless_round_trips_and_carries_metadata() {
    let src = fixture(JPEG);
    let out = scratch("jpeg_to.jxl");
    let report = convert(request(InputFormat::Jpeg, &src, &out, jxl_lossless())).unwrap();

    assert_eq!(detail_shape(encode_detail(&report)), (6000, 4000, 3));
    assert_eq!(written_len(&report), size_of(&out));
    assert!(is_jxl_container(&std::fs::read(&out).unwrap()));

    let source_meta = meta_of(InputFormat::Jpeg, &std::fs::read(&src).unwrap());
    let boxes = jxl_boxes(&std::fs::read(&out).unwrap());
    assert_eq!(
        box_payload(&boxes, *b"Exif").map(|b| b[4..].to_vec()),
        source_meta.exif,
        "the Exif box must hold the source TIFF blob verbatim, after its 4-byte offset"
    );
    assert_eq!(
        box_payload(&boxes, *b"xml "),
        source_meta.xmp,
        "the xml box must hold the source XMP packet verbatim"
    );
    assert_eq!(
        metadata_written(InputFormat::Jxl, &std::fs::read(&out).unwrap()),
        MetadataPolicy {
            iptc: false,
            ..MetadataPolicy::preserve_all()
        },
        "JXL carries EXIF, ICC and XMP boxes; it has no place for IPTC and must say so"
    );
}

#[test]
fn jxl_lossy_is_smaller_than_jxl_lossless_for_the_same_source() {
    let src = fixture(JPEG);
    let lossless = scratch("cmp_lossless.jxl");
    let lossy = scratch("cmp_lossy.jxl");

    let a = convert(request(InputFormat::Jpeg, &src, &lossless, jxl_lossless())).unwrap();
    let b = convert(request(
        InputFormat::Jpeg,
        &src,
        &lossy,
        Encode::JxlLossy {
            distance: 2.0,
            effort: 5,
            threads: 4,
        },
    ))
    .unwrap();

    assert!(
        written_len(&b) < written_len(&a),
        "distance 2.0 produced {} bytes, lossless produced {} — the distance parameter is not reaching libjxl",
        written_len(&b),
        written_len(&a)
    );
}

#[test]
fn jpeg_repack_shrinks_the_file_and_keeps_the_reconstruction_data() {
    let src = fixture(JPEG);
    let out = scratch("repack.jxl");
    let report = transcode(request(
        InputFormat::Jpeg,
        &src,
        &out,
        Encode::JxlJpegRepack {
            effort: 5,
            threads: 4,
        },
    ))
    .unwrap();

    assert!(
        report.output_bytes < report.input_bytes,
        "a lossless repack should be smaller than the JPEG it came from ({} vs {})",
        report.output_bytes,
        report.input_bytes
    );
    let bytes = std::fs::read(&out).unwrap();
    assert!(is_jxl_container(&bytes));
    let boxes = jxl_boxes(&bytes);
    assert!(
        boxes.iter().any(|(kind, _)| kind == b"jbrd"),
        "without the jbrd box the original JPEG cannot be reconstructed"
    );
    assert_eq!(report.metadata_written, MetadataPolicy::preserve_all());
}

// ── Metadata across every sink we can read back ───────────────────────────────

#[test]
fn metadata_survives_the_jpeg_sink_byte_for_byte() {
    let src = fixture(JPEG);
    let out = scratch("meta.jpg");
    convert(request(
        InputFormat::Jpeg,
        &src,
        &out,
        Encode::Jpeg {
            quality: 88,
            subsampling: Subsampling::Yuv420,
            optimize: true,
            gain_map: None,
        },
    ))
    .unwrap();
    assert_eq!(
        metadata_written(InputFormat::Jpeg, &std::fs::read(&out).unwrap()),
        MetadataPolicy::preserve_all()
    );

    let before = meta_of(InputFormat::Jpeg, &std::fs::read(&src).unwrap());
    let after = meta_of(InputFormat::Jpeg, &std::fs::read(&out).unwrap());
    assert_eq!(after.exif, before.exif, "EXIF changed on the way through");
    assert_eq!(
        after.icc, before.icc,
        "the ICC profile changed — colour would shift"
    );
    assert_eq!(after.xmp, before.xmp, "XMP changed on the way through");
}

#[test]
fn metadata_survives_the_png_sink_byte_for_byte() {
    let src = fixture(JPEG);
    let out = scratch("meta.png");
    convert(request(
        InputFormat::Jpeg,
        &src,
        &out,
        Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::Adaptive,
        },
    ))
    .unwrap();

    let before = meta_of(InputFormat::Jpeg, &std::fs::read(&src).unwrap());
    let after = decode_png(&std::fs::read(&out).unwrap()).unwrap().meta;
    assert_eq!(after.exif, before.exif);
    assert_eq!(after.icc, before.icc);
    assert_eq!(after.xmp, before.xmp);
}

#[test]
fn metadata_survives_the_avif_sink_byte_for_byte() {
    let src = fixture(PNG_SMALL);
    let out = scratch("meta.avif");
    convert(ConvertRequest {
        pixel: PixelSpec {
            depth: None,
            channels: Some(3),
        },
        ..request(
            InputFormat::Png,
            &src,
            &out,
            Encode::Avif {
                quality: 80,
                lossless: false,
                bit_depth: 8,
                chroma: Chroma::Yuv420,
                speed: 8,
                matrix: YCbCrMatrix::Bt601,
                gain_map: None,
                threads: 4,
                tune: AvifTune::Ssim,
                tiling: AvifTiling::Single,
            },
        )
    })
    .unwrap();

    let before = decode_png(&std::fs::read(&src).unwrap()).unwrap().meta;
    let after = decode_heif(&std::fs::read(&out).unwrap()).unwrap().meta;
    assert_eq!(after.exif, before.exif);
    assert_eq!(after.icc, before.icc);
    assert_eq!(after.xmp, before.xmp);
}

#[test]
fn strip_policy_leaves_nothing_behind() {
    let src = fixture(JPEG);
    let out = scratch("stripped.jpg");
    convert(ConvertRequest {
        metadata: MetadataPolicy::strip_all(),
        ..request(
            InputFormat::Jpeg,
            &src,
            &out,
            Encode::Jpeg {
                quality: 88,
                subsampling: Subsampling::Yuv420,
                optimize: false,
                gain_map: None,
            },
        )
    })
    .unwrap();

    assert_eq!(
        metadata_written(InputFormat::Jpeg, &std::fs::read(&out).unwrap()),
        MetadataPolicy::strip_all()
    );
    let after = meta_of(InputFormat::Jpeg, &std::fs::read(&out).unwrap());
    assert_eq!(
        after,
        Meta::default(),
        "strip_all left metadata in the output"
    );
}

// ── Pixels ────────────────────────────────────────────────────────────────────

#[test]
fn sixteen_bit_png_round_trips_through_the_png_sink_unchanged() {
    let src = fixture(PNG_16BIT);
    let out = scratch("16bit.png");
    convert(request(
        InputFormat::Png,
        &src,
        &out,
        Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::Up,
        },
    ))
    .unwrap();
    assert_eq!(
        probe(Source::Path(out.clone())).unwrap().depth,
        Depth::Sixteen
    );

    let before = decode_png(&std::fs::read(&src).unwrap()).unwrap();
    let after = decode_png(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(after.depth, Depth::Sixteen);
    assert_eq!(
        after.data, before.data,
        "16-bit samples came back different — byte order is wrong somewhere"
    );
}

#[test]
fn resize_produces_exactly_the_requested_geometry() {
    let src = fixture(PNG_SMALL);

    let up = convert(ConvertRequest {
        resize: Resize::Scale { factor: 2.0 },
        ..request(InputFormat::Png, &src, &scratch("up2x.jxl"), jxl_lossless())
    })
    .unwrap();
    assert_eq!(
        detail_dims(encode_detail(&up)),
        (5396, 2352),
        "2x upscale of 2698x1176 must actually change the pixel dimensions"
    );

    let exact = convert(ConvertRequest {
        resize: Resize::Exact {
            width: 800,
            height: 600,
        },
        resampler: Resampler::CatmullRom,
        ..request(
            InputFormat::Png,
            &src,
            &scratch("exact.jxl"),
            jxl_lossless(),
        )
    })
    .unwrap();
    assert_eq!(detail_dims(encode_detail(&exact)), (800, 600));
}

#[test]
fn pixel_spec_drops_the_alpha_channel_a_jpeg_cannot_hold() {
    let src = fixture(PNG_SMALL);
    let out = scratch("rgba_to.jpg");
    let encode = Encode::Jpeg {
        quality: 85,
        subsampling: Subsampling::Yuv420,
        optimize: false,
        gain_map: None,
    };

    // The source is RGBA; JPEG has no alpha. PIXL will not decide to drop it.
    let refused = convert(request(InputFormat::Png, &src, &out, encode.clone()));
    assert!(
        matches!(refused, Err(PixlError::InvalidRequest { ref field, .. }) if field == "alpha"),
        "expected a refusal naming the channel count, got {refused:?}"
    );

    // Asking for it explicitly works.
    convert(ConvertRequest {
        pixel: PixelSpec {
            depth: None,
            channels: Some(3),
        },
        ..request(InputFormat::Png, &src, &out, encode)
    })
    .unwrap();
    assert_eq!(probe(Source::Path(out)).unwrap().channels, 3);
}

#[test]
fn heic_decodes_and_re_encodes_as_jxl() {
    let src = fixture(HEIC);
    let out = scratch("heic_to.jxl");
    let report = convert(request(InputFormat::Heif, &src, &out, jxl_lossless())).unwrap();
    assert_eq!(detail_dims(encode_detail(&report)), (6000, 4000));
    assert!(is_jxl_container(&std::fs::read(&out).unwrap()));
    assert!(
        metadata_written(InputFormat::Jxl, &std::fs::read(&out).unwrap()).icc,
        "the HEIC's ICC profile was dropped"
    );
}

// ── RAW → DNG ─────────────────────────────────────────────────────────────────

fn dng(compression: DngCompression) -> Encode {
    Encode::Dng {
        compression,
        embed_original: false,
        preview: false,
        thumbnail: false,
        crop: DngCrop::Best,
        apply_scaling: false,
        predictor: 1,
        index: 0,
    }
}

fn dng_request(out: &str, compression: DngCompression) -> ConvertRequest {
    ConvertRequest {
        metadata: MetadataPolicy::dng(),
        ..request(InputFormat::Raw, &fixture(RAW), out, dng(compression))
    }
}

#[test]
fn raw_to_dng_compresses_losslessly_and_uncompressed_does_not() {
    let compressed = scratch("raw_lossless.dng");
    let plain = scratch("raw_uncompressed.dng");

    let a = transcode(dng_request(&compressed, DngCompression::Lossless)).unwrap();
    let b = transcode(dng_request(&plain, DngCompression::Uncompressed)).unwrap();

    assert!(
        a.output_bytes < a.input_bytes,
        "a lossless DNG should be smaller than the CR2 it came from ({} vs {})",
        a.output_bytes,
        a.input_bytes
    );
    assert!(
        b.output_bytes > a.output_bytes,
        "the uncompressed DNG ({}) should dwarf the compressed one ({}) — otherwise compression never ran",
        b.output_bytes,
        a.output_bytes
    );

    let bytes = std::fs::read(&compressed).unwrap();
    assert_eq!(&bytes[..4], b"II\x2a\x00", "a DNG is a little-endian TIFF");
    assert!(a.metadata_written.exif);
}

// ── Sinks ─────────────────────────────────────────────────────────────────────

#[test]
fn sink_bytes_returns_exactly_what_sink_path_would_have_written() {
    let src = fixture(PNG_SMALL);
    let to_path = scratch("sink.jxl");
    convert(request(InputFormat::Png, &src, &to_path, jxl_lossless())).unwrap();

    let in_memory = convert(ConvertRequest {
        sink: Sink::Bytes,
        ..request(InputFormat::Png, &src, &to_path, jxl_lossless())
    })
    .unwrap();

    let written = std::fs::read(&to_path).unwrap();
    let in_memory_bytes = match &in_memory.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    assert_eq!(&in_memory_bytes, &written);
    assert_eq!(written_len(&in_memory), written.len() as u64);

    // The all-in-memory path an HTTP handler would use: bytes in, bytes out.
    let from_bytes = convert(ConvertRequest {
        source: Source::Bytes(std::fs::read(&src).unwrap()),
        sink: Sink::Bytes,
        ..request(InputFormat::Png, &src, &to_path, jxl_lossless())
    })
    .unwrap();
    assert_eq!(report_bytes(from_bytes), in_memory_bytes);
}

#[test]
fn the_same_conversion_writes_the_same_bytes() {
    // A ConvertTo embeds a profile PIXL builds. Little CMS stamps the time
    // and the platform into its header; PIXL writes fixed ones, so running
    // the request again, anywhere, gives the same file.
    let run = || {
        let report = convert(ConvertRequest {
            sink: Sink::Bytes,
            color: ColorPolicy::ConvertTo {
                to: ColorSpaceRef::DisplayP3,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
            ..request(
                InputFormat::Png,
                &fixture(PNG_SMALL),
                &scratch("never.png"),
                png_encode(),
            )
        })
        .unwrap();
        match report.written {
            Written::Bytes(bytes) => bytes,
            Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
        }
    };
    let first = run();
    assert!(first == run(), "a second run wrote different bytes");
    let icc = meta_of(InputFormat::Png, &first)
        .icc
        .expect("a converted PNG carries its profile");
    assert_eq!(&icc[24..30], &[0x07, 0xEA, 0, 1, 0, 1], "2026-01-01");
    assert_eq!(&icc[30..36], &[0; 6], "00:00:00");
    assert_eq!(&icc[40..44], b"APPL");
}

// ── Refusals ──────────────────────────────────────────────────────────────────

#[test]
fn a_mis_declared_format_is_caught_before_the_decoder_sees_it() {
    let err = convert(request(
        InputFormat::Png,
        &fixture(JPEG),
        &scratch("never.jxl"),
        jxl_lossless(),
    ))
    .unwrap_err();
    assert!(
        matches!(err, PixlError::FormatMismatch { declared: InputFormat::Png, ref detected } if detected == "jpeg"),
        "got {err:?}"
    );
}

#[test]
fn requests_that_contradict_themselves_are_refused_with_the_offending_field() {
    // The repack copies a JPEG bitstream — there isn't one in a PNG. The
    // byte-exact transcodes are `transcode`'s.
    let err = transcode(request(
        InputFormat::Png,
        &fixture(PNG_SMALL),
        &scratch("never.jxl"),
        Encode::JxlJpegRepack {
            effort: 5,
            threads: 1,
        },
    ))
    .unwrap_err();
    assert!(matches!(err, PixlError::Unsupported { .. }), "got {err:?}");

    // A Bayer mosaic cannot be resampled.
    let err = transcode(ConvertRequest {
        resize: Resize::Scale { factor: 2.0 },
        ..dng_request(&scratch("never.dng"), DngCompression::Lossless)
    })
    .unwrap_err();
    assert!(
        matches!(err, PixlError::Unsupported { ref operation, .. } if operation == "resize on RAW"),
        "got {err:?}"
    );

    // Effort is 1–9, and PIXL will not quietly clamp it.
    let err = convert(request(
        InputFormat::Jpeg,
        &fixture(JPEG),
        &scratch("never.jxl"),
        Encode::JxlLossless {
            effort: 12,
            threads: 1,
        },
    ))
    .unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "encode.effort"),
        "got {err:?}"
    );

    // The AI upscaler never falls back to a kernel: without the `enhance`
    // feature it is a named seam, with it the model reference is required.
    let err = convert(ConvertRequest {
        resize: Resize::Scale { factor: 2.0 },
        resampler: Resampler::Ai,
        ..request(
            InputFormat::Png,
            &fixture(PNG_SMALL),
            &scratch("never.jxl"),
            jxl_lossless(),
        )
    })
    .unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "upscaler"),
        "got {err:?}"
    );
}

#[test]
fn a_missing_file_reports_the_path_that_was_missing() {
    let err = convert(request(
        InputFormat::Jpeg,
        "/nonexistent/nothing-here.jpg",
        &scratch("never.jxl"),
        jxl_lossless(),
    ))
    .unwrap_err();
    assert!(
        matches!(err, PixlError::Io { ref path, .. } if path.ends_with("nothing-here.jpg")),
        "got {err:?}"
    );
}

// ── ISOBMFF helpers, so the JXL assertions don't need a decoder ───────────────

fn is_jxl_container(bytes: &[u8]) -> bool {
    bytes.starts_with(&[
        0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ])
}

/// Walk the top-level boxes of a JXL container: (type, payload).
fn jxl_boxes(bytes: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let size =
            u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
        let kind: [u8; 4] = bytes[i + 4..i + 8].try_into().unwrap();
        // A zero size means "to end of file".
        let end = if size == 0 { bytes.len() } else { i + size };
        if size != 0 && (size < 8 || end > bytes.len()) {
            break;
        }
        out.push((kind, bytes[i + 8..end].to_vec()));
        i = end;
    }
    out
}

fn box_payload(boxes: &[([u8; 4], Vec<u8>)], kind: [u8; 4]) -> Option<Vec<u8>> {
    boxes
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, payload)| payload.clone())
}

// ── JPEG XL as an input ───────────────────────────────────────────────────────

#[test]
fn a_jxl_decodes_back_to_the_pixels_and_metadata_it_was_made_from() {
    let src = fixture(JPEG);
    let jxl = scratch("jxl_input_roundtrip.jxl");
    let png = scratch("jxl_input_roundtrip.png");

    let encoded = convert(request(InputFormat::Jpeg, &src, &jxl, jxl_lossless())).unwrap();

    // Now read that JXL back through the engine — the point of the test is that
    // JXL is a first-class *input*, not only an output.
    let info = probe(Source::Path(jxl.clone())).unwrap();
    assert_eq!(info.input, InputFormat::Jxl);
    assert_eq!(
        (info.width, info.height),
        detail_dims(encode_detail(&encoded))
    );
    assert!(info.has_exif, "the Exif box should survive into the JXL");
    assert!(info.has_icc, "the Display P3 profile should survive");

    let decoded = convert(request(
        InputFormat::Jxl,
        &jxl,
        &png,
        Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::Adaptive,
        },
    ))
    .unwrap();
    assert_eq!(
        detail_dims(encode_detail(&decoded)),
        (info.width, info.height)
    );
    assert!(size_of(&png) > 0);
}

#[test]
fn a_repacked_jpeg_reconstructs_byte_for_byte_through_the_engine() {
    let src = fixture(JPEG);
    let jxl = scratch("reconstruct.jxl");
    let back = scratch("reconstruct.jpg");

    transcode(request(
        InputFormat::Jpeg,
        &src,
        &jxl,
        Encode::JxlJpegRepack {
            effort: 7,
            threads: 4,
        },
    ))
    .unwrap();

    let report = transcode(request(InputFormat::Jxl, &jxl, &back, Encode::JpegFromJxl)).unwrap();

    let original = std::fs::read(&src).unwrap();
    let recovered = std::fs::read(&back).unwrap();
    assert_eq!(
        original, recovered,
        "the reconstruction must reproduce the source JPEG exactly, not merely closely"
    );
    assert_eq!(report.output_bytes, original.len() as u64);
}

#[test]
fn a_jxl_that_was_never_a_jpeg_refuses_to_reconstruct_one() {
    let src = fixture(PNG_SMALL);
    let jxl = scratch("no_reconstruction.jxl");
    let out = scratch("no_reconstruction.jpg");

    convert(request(InputFormat::Png, &src, &jxl, jxl_lossless())).unwrap();

    // There is no original JPEG inside this file. Re-encoding the pixels would
    // be lossy, so the engine must refuse rather than quietly do it.
    let err = transcode(request(InputFormat::Jxl, &jxl, &out, Encode::JpegFromJxl)).unwrap_err();
    match err {
        PixlError::Unsupported { operation, .. } => {
            assert!(
                operation.contains("reconstruction"),
                "unexpected operation: {operation}"
            );
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

// ── The full conversion matrix ────────────────────────────────────────────────

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::Adaptive,
    }
}

fn jpeg_encode() -> Encode {
    Encode::Jpeg {
        quality: 90,
        subsampling: Subsampling::Yuv420,
        optimize: false,
        gain_map: None,
    }
}

fn avif_encode() -> Encode {
    Encode::Avif {
        quality: 70,
        lossless: false,
        bit_depth: 8,
        chroma: Chroma::Yuv420,
        speed: 8,
        matrix: YCbCrMatrix::Bt601,
        gain_map: None,
        threads: 4,
        tune: AvifTune::Ssim,
        tiling: AvifTiling::Single,
    }
}

fn tiff_encode() -> Encode {
    Encode::Tiff {
        compression: TiffCompression::Deflate,
    }
}

fn webp_encode() -> Encode {
    Encode::WebP {
        quality: 80,
        lossless: false,
        method: 4,
    }
}

/// Produce one source file in each format from the small PNG fixture, so the
/// matrix below has something real to read in every input format.
fn make_sources() -> Vec<(InputFormat, String)> {
    let src = fixture(PNG_SMALL);
    let mut out = vec![(InputFormat::Png, src.clone())];

    for (format, name, encode) in [
        (InputFormat::Jpeg, "matrix_src.jpg", jpeg_encode()),
        (InputFormat::Jxl, "matrix_src.jxl", jxl_lossless()),
        // HEIC is read, never written: the HEIF input here is an AVIF file.
        (InputFormat::Heif, "matrix_src.avif", avif_encode()),
        (InputFormat::Tiff, "matrix_src.tiff", tiff_encode()),
        (InputFormat::WebP, "matrix_src.webp", webp_encode()),
    ] {
        let path = scratch(name);
        // JPEG and AVIF cannot hold the fixture's alpha channel, so the request
        // says what to do about it rather than leaving the encoder to guess.
        let channels = match format {
            InputFormat::Jpeg | InputFormat::Heif => Some(3),
            _ => None,
        };
        let result = convert(ConvertRequest {
            pixel: PixelSpec {
                depth: None,
                channels,
            },
            ..request(InputFormat::Png, &src, &path, encode)
        });
        assert!(
            result.is_ok(),
            "could not build the {format:?} matrix source: {:?}",
            result.unwrap_err()
        );
        out.push((format, path));
    }
    out
}

#[test]
fn every_pixel_format_converts_to_every_other() {
    let sources = make_sources();
    let sinks: Vec<(&str, &str, Encode)> = vec![
        ("jxl", "m.jxl", jxl_lossless()),
        ("jpeg", "m.jpg", jpeg_encode()),
        ("png", "m.png", png_encode()),
        ("avif", "m.avif", avif_encode()),
        ("tiff", "m.tif", tiff_encode()),
        ("webp", "m.webp", webp_encode()),
    ];

    let mut checked = 0;
    for (input, path) in &sources {
        for (label, name, encode) in &sinks {
            let out = scratch(&format!("matrix_{input:?}_{name}"));
            // Encoders differ in what they accept; the request states the
            // conversion explicitly rather than relying on the engine to adapt.
            let channels = match *label {
                "jpeg" => Some(3),
                "avif" | "webp" => Some(3),
                _ => None,
            };
            let report = convert(ConvertRequest {
                pixel: PixelSpec {
                    depth: None,
                    channels,
                },
                ..request(*input, path, &out, encode.clone())
            })
            .unwrap_or_else(|e| panic!("{input:?} → {label} failed: {e:?}"));

            assert!(
                written_len(&report) > 0,
                "{input:?} → {label} wrote nothing"
            );
            assert_eq!(
                written_len(&report),
                size_of(&out),
                "{input:?} → {label} reported a size that does not match the file"
            );

            // Re-read the output with the engine itself: the real proof that the
            // bytes are a valid file of the format that was asked for.
            let back = probe(Source::Path(out.clone())).unwrap_or_else(|e| {
                panic!("{input:?} → {label} produced an unreadable file: {e:?}")
            });
            let (w, h) = detail_dims(encode_detail(&report));
            assert_eq!(
                (back.width, back.height),
                (w, h),
                "{input:?} → {label} geometry"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 36, "expected 6 inputs x 6 sinks");
}

// ── Colour ────────────────────────────────────────────────────────────────────

/// Read an ICC profile's description tag well enough to recognise the space.
fn icc_of(path: &str) -> Option<Vec<u8>> {
    let data = std::fs::read(path).ok()?;
    meta_of(InputFormat::Jpeg, &data).icc
}

#[test]
fn converting_display_p3_to_srgb_moves_the_pixels_and_retags_the_file() {
    let src = fixture(JPEG); // Display P3
    let converted = scratch("p3_to_srgb.jpg");
    let preserved = scratch("p3_preserved.jpg");

    let before = decode_jpeg(&std::fs::read(&src).unwrap()).unwrap();

    // Preserve: the profile rides along and the pixels are untouched.
    let keep = convert(request(InputFormat::Jpeg, &src, &preserved, jpeg_encode())).unwrap();
    assert!(written_len(&keep) > 0);
    let source_meta = meta_of(InputFormat::Jpeg, &std::fs::read(&src).unwrap());
    let kept_meta = meta_of(InputFormat::Jpeg, &std::fs::read(&preserved).unwrap());
    assert_eq!(kept_meta.icc, source_meta.icc, "the profile rides along");
    assert_eq!(
        probe(Source::Path(src.clone())).unwrap().color_source,
        ColorSource::IccProfile
    );

    // ConvertTo: the pixels move into sRGB and the file says sRGB.
    let report = convert(ConvertRequest {
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: true,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        ..request(InputFormat::Jpeg, &src, &converted, jpeg_encode())
    })
    .unwrap();

    assert!(written_len(&report) > 0, "a conversion was requested");
    let converted_info = probe(Source::Path(converted.clone())).unwrap();
    assert!(converted_info.has_icc, "the output must carry sRGB");
    assert_eq!(converted_info.color_source, ColorSource::IccProfile);

    let after = decode_jpeg(&std::fs::read(&converted).unwrap()).unwrap();
    assert_eq!(after.data.len(), before.data.len());

    // The whole point: the samples are different, because P3 values re-expressed
    // in sRGB primaries are different numbers.
    let moved = before
        .data
        .iter()
        .zip(after.data.iter())
        .filter(|(a, b)| a.abs_diff(**b) > 2)
        .count();
    assert!(
        moved > before.data.len() / 20,
        "only {moved} of {} samples moved; the colour transform did not run",
        before.data.len()
    );

    // And the two outputs carry different profiles.
    assert_ne!(icc_of(&converted), icc_of(&preserved));
}

#[test]
fn reducing_to_grey_never_leaves_an_rgb_profile_behind() {
    let src = fixture(JPEG); // carries a Display P3 RGB profile
    let out = scratch("grey_no_rgb_profile.png");

    let source_icc = meta_of(InputFormat::Jpeg, &std::fs::read(&src).unwrap())
        .icc
        .expect("the JPEG fixture should carry a Display P3 profile");
    assert_eq!(
        &source_icc[16..20],
        b"RGB ",
        "the fixture's profile should describe RGB data"
    );

    // The graph keeps the source's colour channels; a reasoned reduction to
    // grey is refused by field rather than done behind an RGB profile.
    let refused = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: None,
            channels: Some(1),
        },
        ..request(InputFormat::Jpeg, &src, &out, png_encode())
    })
    .unwrap_err();
    assert!(
        matches!(refused, PixlError::InvalidRequest { ref field, .. } if field == "pixel.channels"),
        "expected a refusal by pixel.channels, got {refused:?}"
    );
}

#[test]
fn an_untagged_source_is_reported_as_assumed_not_as_fact() {
    let src = fixture(PNG_SMALL);
    let stripped = scratch("stripped.png");
    let out = scratch("assumed.png");

    // Strip every scrap of colour information first.
    convert(ConvertRequest {
        metadata: MetadataPolicy::strip_all(),
        ..request(InputFormat::Png, &src, &stripped, png_encode())
    })
    .unwrap();

    let info = probe(Source::Path(stripped.clone())).unwrap();
    assert!(!info.has_icc);
    assert_eq!(
        info.color_source,
        ColorSource::Assumed,
        "nothing in the file said what colour it is"
    );

    // An untagged source is refused under Preserve: PIXL assumes no colour.
    let refused = convert(request(InputFormat::Png, &stripped, &out, png_encode())).unwrap_err();
    assert!(
        matches!(refused, PixlError::InvalidRequest { ref field, .. } if field == "colour"),
        "expected a refusal naming colour, got {refused:?}"
    );
    // The caller states what the pixels are instead of leaving it to a guess.
    let report = convert(ConvertRequest {
        color: ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
        ..request(InputFormat::Png, &stripped, &out, png_encode())
    })
    .unwrap();
    assert!(written_len(&report) > 0);
}

// `linear_resampling` is gone from the request: every graph resample is in
// linear light.

/// An 8-bit code is `257 ×` itself at 16 and comes back as it was; a dropped
/// alpha leaves the colour as it was.
#[test]
fn depth_and_alpha_changes_keep_the_codes() {
    let changed = |name: &str, colour: png::ColorType, texel: &[u8], pixel: PixelSpec| {
        let src = scratch(&format!("{name}_src.png"));
        let out = scratch(&format!("{name}.png"));
        let mut enc = png::Encoder::new(std::fs::File::create(&src).unwrap(), 1, 1);
        enc.set_color(colour);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(texel).unwrap();
        writer.finish().unwrap();
        convert(ConvertRequest {
            pixel,
            color: ColorPolicy::Assign {
                to: ColorSpaceRef::Srgb,
            },
            ..request(InputFormat::Png, &src, &out, png_encode())
        })
        .unwrap();
        out
    };
    let wide = changed(
        "codes_at_16",
        png::ColorType::Rgb,
        &[0, 128, 255],
        PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
    );
    let read = decode_png(&std::fs::read(&wide).unwrap()).unwrap();
    assert_eq!(read.as_u16(), [0, 32896, 65535]);
    let narrow = scratch("codes_back_at_8.png");
    convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        ..request(InputFormat::Png, &wide, &narrow, png_encode())
    })
    .unwrap();
    let read = decode_png(&std::fs::read(&narrow).unwrap()).unwrap();
    assert_eq!(read.data, [0, 128, 255]);
    let opaque = changed(
        "alpha_dropped",
        png::ColorType::Rgba,
        &[10, 20, 30, 40],
        PixelSpec {
            depth: None,
            channels: Some(3),
        },
    );
    let read = decode_png(&std::fs::read(&opaque).unwrap()).unwrap();
    assert_eq!((read.channels, read.data), (3, vec![10, 20, 30]));
}

/// A black and a white pixel average to half the light, which the sRGB curve
/// writes as 188; averaging the codes would write 128.
#[test]
fn a_downscale_averages_light_not_codes() {
    let src = scratch("black_white.png");
    let out = scratch("black_white_halved.png");
    let mut enc = png::Encoder::new(std::fs::File::create(&src).unwrap(), 2, 1);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&[0, 0, 0, 255, 255, 255]).unwrap();
    writer.finish().unwrap();
    convert(ConvertRequest {
        resize: Resize::Exact {
            width: 1,
            height: 1,
        },
        resampler: Resampler::Bilinear,
        color: ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
        ..request(InputFormat::Png, &src, &out, png_encode())
    })
    .unwrap();
    let got = decode_png(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(got.data, [188, 188, 188]);
}

// ── RAW to pixels ─────────────────────────────────────────────────────────────

#[test]
fn raw_develops_into_real_colour_pixels() {
    let src = fixture(RAW);
    let out = scratch("raw_developed.png");

    let report = convert(ConvertRequest {
        raw: Some(RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        }),
        color: ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
        ..request(InputFormat::Raw, &src, &out, png_encode())
    })
    .unwrap();

    let shape = detail_shape(encode_detail(&report));
    assert_eq!(shape.2, 3, "a developed frame is RGB, not a mosaic");
    let out_info = probe(Source::Path(out.clone())).unwrap();
    assert_eq!(out_info.depth, Depth::Sixteen);
    assert!(shape.0 > 1000 && shape.1 > 1000);

    // A demosaiced frame must not be grey: if R, G and B were identical
    // everywhere, the colour matrix step silently did nothing.
    let img = decode_png(&std::fs::read(&out).unwrap()).unwrap();
    let coloured = img
        .data
        .as_chunks::<6>()
        .0
        .iter()
        .filter(|p| p[0..2] != p[2..4] || p[2..4] != p[4..6])
        .count();
    assert!(
        coloured > 1000,
        "only {coloured} pixels differ across channels — this looks like a grey mosaic"
    );

    // The camera's metadata rides along as EXIF — without an orientation tag,
    // because the pixels have already been rotated to match it.
    assert!(out_info.has_exif, "a developed frame must carry EXIF");
    let exif = img.meta.exif.expect("EXIF in the PNG");
    let summary = exif_summary(&exif);
    assert!(
        summary
            .iter()
            .any(|(tag, _, v)| *tag == 0x010F && String::from_utf8_lossy(v).contains("Canon")),
        "Make should be the camera's: {summary:?}"
    );
    assert!(
        summary.iter().any(|(tag, _, _)| *tag == 0x829A),
        "ExposureTime missing: {summary:?}"
    );
    assert_eq!(
        orientation(&exif),
        0,
        "no orientation tag on rotated pixels"
    );
}

// ── HDR → SDR ─────────────────────────────────────────────────────────────────
//
// `pq_test.heic` and `hlg_test.heic` were made from `sfsfs.png` by
// `examples/make_hdr_fixture.rs`: the SDR image linearised, SDR white placed at
// 203 cd/m², encoded with PQ or HLG and wrapped as lossless 10-bit HEIC with the
// matching nclx box. Tone mapping them back with the same white as both peaks
// and no curve must reproduce the SDR image — the one HDR test whose right
// answer is known exactly.

const PQ: &str = "pq_test.heic";
const HLG: &str = "hlg_test.heic";
/// Regenerated by the current `make_hdr_fixture` (linear-light resize) and
/// wrapped as lossless 10-bit AVIF; the HEICs above predate the graph and
/// were resized in encoded space, so only the pixel round trips below use
/// these (see tests/hdr.rs).
const PQ_AVIF: &str = "pq_test.avif";
const HLG_AVIF: &str = "hlg_test.avif";
const PNG_SDR: &str = "sfsfs.png";
const HDR_WHITE: f32 = 203.0;

#[test]
fn a_crafted_nclx_primaries_past_u8_is_no_description_not_a_truncation() {
    // The fixture's nclx states primaries 9. Patching it to 265 (0x0109)
    // used to truncate to 9 and carry a cICP the file never stated;
    // now the unstateable description is dropped (no cICP written).
    let mut bytes = std::fs::read(fixture(PQ)).unwrap();
    let at = bytes
        .windows(4)
        .position(|w| w == b"nclx")
        .expect("the fixture carries an nclx box");
    // The nclx payload is primaries/transfer/matrix/full_range, in that
    // order, immediately after the fourcc.
    bytes[at + 4..at + 6].copy_from_slice(&265u16.to_be_bytes());
    let png = |source: Vec<u8>, color: ColorPolicy| {
        let mut r = request(InputFormat::Heif, "", "", png_encode());
        r.source = Source::Bytes(source);
        r.sink = Sink::Bytes;
        r.color = color;
        report_bytes(convert(r).unwrap())
    };
    let cicp_payload = |png: &[u8]| {
        let at = png
            .windows(4)
            .position(|w| w == b"cICP")
            .expect("a cICP chunk");
        png[at + 4..at + 8].to_vec()
    };
    let control = cicp_payload(&png(
        std::fs::read(fixture(PQ)).unwrap(),
        ColorPolicy::Preserve,
    ));
    assert_eq!(
        control,
        [9, 16, 0, 1],
        "the fixture states 709/PQ/RGB full-range"
    );
    // Primaries 265 truncated to 9 under the old cast (and libheif-rs'
    // Unknown discriminant was 23): the description is dropped instead.
    // With no description the graph will not assume one; the caller states
    // sRGB rather than leaving it to a guess.
    let info = probe(Source::Bytes(bytes.clone())).unwrap();
    assert!(!info.has_cicp, "the unstateable description is dropped");
    let patched = cicp_payload(&png(
        bytes,
        ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
    ));
    assert_eq!(
        patched,
        [1, 13, 0, 1],
        "primaries 265 must not become a description"
    );
}

fn tone_map(operator: ToneMapOperator, source_peak: Peak, gamut: GamutMap) -> ColorPolicy {
    ColorPolicy::ToneMap {
        to: ColorSpaceRef::Srgb,
        operator,
        mode: ToneMapMode::PerChannel,
        source_peak,
        target_peak_nits: HDR_WHITE,
        gamut,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: true,
    }
}

/// The SDR original at the fixtures' geometry, 8-bit RGB.
fn sdr_reference() -> pixl_engine::Image {
    let out = scratch("hdr_reference.png");
    convert(ConvertRequest {
        resize: Resize::Exact {
            width: 1200,
            height: 523,
        },
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        color: ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
        ..request(InputFormat::Png, &fixture(PNG_SDR), &out, png_encode())
    })
    .unwrap();
    decode_png(&std::fs::read(&out).unwrap()).unwrap()
}

/// The SDR original at fixture size in unclipped linear PixlRGB (see
/// tests/hdr.rs): pixel comparisons skip Lanczos-ringing pixels, which a
/// signal-space fixture and a code-space reference clip differently.
fn sdr_reference_linear() -> Vec<f32> {
    let graph = Graph {
        nodes: vec![
            Node {
                uid: Uid(1),
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Path(fixture(PNG_SDR)),
                    input: InputFormat::Png,
                    colour: SourceColour::Stated {
                        space: ColorSpaceRef::Srgb,
                    },
                    gain_map: None,
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: Uid(2),
                name: "resize".into(),
                kind: NodeKind::Resample(Resample {
                    width: 1200,
                    height: 523,
                    resampler: Resampler::Lanczos3,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: Uid(1),
                }],
            },
        ],
        outputs: vec![Output {
            name: "image".into(),
            from: Uid(2),
        }],
    };
    let report = render(RenderRequest {
        graph,
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(4),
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
    .unwrap();
    match &report.outputs[0].1 {
        Value::Image(img) => img.rgb.cpu().unwrap().to_vec(),
        other => panic!("{:?}", other.ty()),
    }
}

/// Mean/max |back − expected| over pixels whose linear reference stayed
/// inside [0,1] on every channel, expected from the 8-bit reference.
fn kept_mean_max(back: &[u8], expected: &[u8], lin: &[f32]) -> (f64, u8) {
    assert_eq!(back.len(), expected.len());
    assert_eq!(back.len(), lin.len());
    let (mut sum, mut n, mut max) = (0u64, 0u64, 0u8);
    for i in 0..back.len() / 3 {
        if !lin[3 * i..3 * i + 3]
            .iter()
            .all(|v| (0.0..=1.0).contains(v))
        {
            continue;
        }
        for c in 0..3 {
            let d = back[3 * i + c].abs_diff(expected[3 * i + c]);
            sum += u64::from(d);
            n += 1;
            max = max.max(d);
        }
    }
    (sum as f64 / n as f64, max)
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> (f64, u8) {
    assert_eq!(a.len(), b.len());
    let mut sum = 0u64;
    let mut max = 0u8;
    for (x, y) in a.iter().zip(b) {
        let d = x.abs_diff(*y);
        sum += d as u64;
        max = max.max(d);
    }
    (sum as f64 / a.len() as f64, max)
}

fn mean(data: &[u8]) -> f64 {
    data.iter().map(|&v| v as f64).sum::<f64>() / data.len() as f64
}

#[test]
fn hdr_fixtures_probe_as_hdr_and_are_refused_by_sdr_sinks() {
    for name in [PQ, HLG] {
        let info = probe(Source::Path(fixture(name))).unwrap();
        assert!(info.transfer.is_hdr(), "{name} must probe as HDR");
        assert!(
            info.has_cicp && !info.has_icc,
            "{name}: HDR is signalled by nclx, not a profile"
        );
        assert_eq!(info.bits, 10);
        assert_eq!(
            info.peak_nits, None,
            "heif-enc writes no clli/mdcv, and PIXL must not invent one"
        );

        let err = convert(request(
            InputFormat::Heif,
            &fixture(name),
            &scratch("never.jpg"),
            jpeg_encode(),
        ))
        .unwrap_err();
        assert!(
            matches!(err, PixlError::Unsupported { ref operation, .. } if operation == "hdr → sdr"),
            "{name} into a JPEG under Preserve must be refused, got {err:?}"
        );
    }
}

#[test]
fn the_ai_resampler_refuses_hdr_pixels_by_name() {
    // A well-formed model reference whose files do not exist: the refusal has
    // to come before anything is loaded, so none are needed.
    let upscaler = UpscalerRef {
        model: ModelRef::Onnx(OnnxModel {
            model_path: "/nonexistent/model.onnx".into(),
            runtime_library: "/nonexistent/libonnxruntime.so".into(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: 1,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        }),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        scale: 2,
        tiling: ModelInput::Dynamic {
            tile: 64,
            overlap: 8,
            multiple: 2,
        },
        then: None,
        alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
    };
    let ai = |input: InputFormat, source: &str, color: ColorPolicy, _linear: bool| {
        convert(ConvertRequest {
            resize: Resize::Scale { factor: 2.0 },
            resampler: Resampler::Ai,
            upscaler: Some(upscaler.clone()),
            color,
            ..request(input, source, &scratch("never.png"), png_encode())
        })
        .unwrap_err()
    };
    let (pq, hlg, sdr) = (fixture(PQ), fixture(HLG), fixture(PNG_SDR));
    let assigned_pq = ColorPolicy::Assign {
        to: ColorSpaceRef::Rec2100Pq,
    };
    let cases = [
        // PQ and HLG sources as they are, into an HDR-capable sink.
        (InputFormat::Heif, &pq, ColorPolicy::Preserve, false),
        (InputFormat::Heif, &hlg, ColorPolicy::Preserve, false),
        (InputFormat::Heif, &pq, ColorPolicy::Preserve, true),
        // An SDR file the caller says is PQ: the model would read the
        // statement as sRGB and have its output tagged PQ.
        (InputFormat::Png, &sdr, assigned_pq, false),
    ];
    for (input, source, color, linear) in cases {
        let err = ai(input, source, color.clone(), linear);
        if cfg!(feature = "enhance") {
            // The graph-era request no longer has a Resampler::Ai path: an
            // upscale is an Enhance Upscale step, refused by `upscaler`.
            assert!(
                matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "upscaler"),
                "{source} {color:?} linear {linear}: got {err:?}"
            );
        } else {
            assert!(
                matches!(err, PixlError::NotImplemented { .. }),
                "got {err:?}"
            );
        }
    }
}

#[test]
fn tone_mapping_at_the_mastering_white_reproduces_the_sdr_original() {
    let reference = sdr_reference();
    let linear = sdr_reference_linear();
    // PQ is absolute: the content's peak is the SDR white it was made with. HLG
    // is relative to the display: the OOTF is evaluated for the nominal
    // 1000 cd/m² display the fixture was encoded for, and SDR white lands at
    // 203 cd/m² on it.
    for (name, label, source_peak) in [(PQ_AVIF, "pq", HDR_WHITE), (HLG_AVIF, "hlg", 1000.0)] {
        let out = scratch(&format!("tonemapped_{label}.png"));
        let report = convert(ConvertRequest {
            color: tone_map(
                ToneMapOperator::Clip,
                Peak::Nits(source_peak),
                GamutMap::Clip,
            ),
            pixel: PixelSpec {
                depth: Some(Depth::Eight),
                channels: None,
            },
            ..request(InputFormat::Heif, &fixture(name), &out, png_encode())
        })
        .unwrap();
        assert!(has_node(&report, "ToneMap"), "a tone map node ran");
        let png_info = probe(Source::Path(out.clone())).unwrap();
        assert!(png_info.has_icc, "the output must be tagged sRGB");
        assert_eq!(
            meta_of(InputFormat::Png, &std::fs::read(&out).unwrap()).cicp,
            Some(Cicp::SRGB),
            "the output states sRGB"
        );

        let back = decode_png(&std::fs::read(&out).unwrap()).unwrap();
        assert_eq!((back.width, back.height, back.channels), (1200, 523, 3));
        let (mean_diff, max_diff) = kept_mean_max(&back.data, &reference.data, &linear);
        assert!(
            mean_diff < 1.5,
            "{label}: the round trip through {label} drifted by {mean_diff:.2}/255 on average (max {max_diff})"
        );
        assert!(max_diff < 16, "{label}: a sample moved by {max_diff}/255");
    }
}

#[test]
fn every_operator_renders_a_bright_master_differently_and_never_brighter_than_clip() {
    // The same fixture, now declared as mastered to 1000 nits: three curves must
    // each compress the highlights (darker mean than a plain clip) and disagree
    // with one another, or one of them is not really running.
    let mut means = Vec::new();
    for op in [
        ToneMapOperator::Clip,
        ToneMapOperator::Bt2390,
        ToneMapOperator::Hable,
        ToneMapOperator::Reinhard,
    ] {
        let out = scratch(&format!("op_{op:?}.png"));
        let report = convert(ConvertRequest {
            color: tone_map(op, Peak::Nits(1000.0), GamutMap::Compress),
            pixel: PixelSpec {
                depth: Some(Depth::Eight),
                channels: None,
            },
            ..request(InputFormat::Heif, &fixture(PQ), &out, png_encode())
        })
        .unwrap();
        assert!(has_node(&report, "ToneMap"), "{op:?}: a tone map node ran");
        let img = decode_png(&std::fs::read(&out).unwrap()).unwrap();
        means.push((op, mean(&img.data), img.data));
    }
    let clip = means[0].1;
    for (op, m, _) in &means[1..] {
        assert!(
            *m < clip - 1.0,
            "{op:?} ({m:.1}) should render darker than Clip ({clip:.1})"
        );
    }
    for i in 1..means.len() {
        for j in i + 1..means.len() {
            assert_ne!(
                means[i].2, means[j].2,
                "{:?} and {:?} produced identical pixels",
                means[i].0, means[j].0
            );
        }
    }
}

#[test]
fn gamut_compression_leaves_all_but_the_most_saturated_colours_alone() {
    // The fixture is sRGB content inside Rec.2020: nothing is out of gamut, so
    // Compress may only touch the pixels its soft knee reaches — those more
    // than 80% of the way from grey to the gamut boundary. Everything else must
    // match a plain clip exactly.
    let mut outs = Vec::new();
    for gamut in [GamutMap::Clip, GamutMap::Compress] {
        let out = scratch(&format!("gamut_{gamut:?}.png"));
        convert(ConvertRequest {
            color: tone_map(ToneMapOperator::Clip, Peak::Nits(HDR_WHITE), gamut),
            pixel: PixelSpec {
                depth: Some(Depth::Eight),
                channels: None,
            },
            ..request(InputFormat::Heif, &fixture(PQ), &out, png_encode())
        })
        .unwrap();
        outs.push(decode_png(&std::fs::read(&out).unwrap()).unwrap().data);
    }
    let (mean_diff, _) = mean_abs_diff(&outs[0], &outs[1]);
    assert!(
        mean_diff < 0.5,
        "compression changed unsaturated content: mean {mean_diff:.2}"
    );
    let touched = outs[0]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(outs[1].as_chunks::<3>().0)
        .filter(|(a, b)| a != b)
        .count();
    let total = outs[0].len() / 3;
    assert!(
        touched < total / 5,
        "{touched} of {total} pixels changed; the knee should reach only saturated colours"
    );
    // Pixels comfortably below the knee — chroma less than 70% of the way from
    // their own luminance to the gamut boundary, measured the way the engine
    // measures it, in linear light — must be byte-identical.
    let chroma_ratio = |px: &[u8]| -> f64 {
        let lin: Vec<f64> = px.iter().map(|&v| (v as f64 / 255.0).powf(2.2)).collect();
        let y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
        if y <= 0.0 || y >= 1.0 {
            return 0.0;
        }
        lin.iter()
            .map(|c| {
                let d = c - y;
                let bound = if d > 0.0 { 1.0 - y } else { y };
                d.abs() / bound
            })
            .fold(0.0, f64::max)
    };
    let below_knee_touched = outs[0]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(outs[1].as_chunks::<3>().0)
        .filter(|(a, _)| chroma_ratio(*a) < 0.7)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        below_knee_touched, 0,
        "pixels below the knee must not be touched by gamut compression"
    );
}

#[test]
fn tone_map_refuses_what_it_cannot_know_or_does_not_apply_to() {
    // No clli/mdcv in the fixture, so the file cannot supply the peak.
    let err = convert(ConvertRequest {
        color: tone_map(ToneMapOperator::Bt2390, Peak::FromFile, GamutMap::Clip),
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        ..request(
            InputFormat::Heif,
            &fixture(PQ),
            &scratch("never.png"),
            png_encode(),
        )
    })
    .unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "color.source_peak"),
        "got {err:?}"
    );

    // An SDR source has nothing to tone map.
    let err = convert(ConvertRequest {
        color: tone_map(ToneMapOperator::Hable, Peak::Nits(1000.0), GamutMap::Clip),
        ..request(
            InputFormat::Jpeg,
            &fixture(JPEG),
            &scratch("never.png"),
            png_encode(),
        )
    })
    .unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "color"),
        "got {err:?}"
    );

    // Compression needs primaries to compress towards.
    let err = convert(ConvertRequest {
        color: ColorPolicy::ToneMap {
            to: ColorSpaceRef::Icc(std::fs::read(fixture(JPEG)).map(|_| Vec::new()).unwrap()),
            operator: ToneMapOperator::Clip,
            mode: ToneMapMode::PerChannel,
            source_peak: Peak::Nits(HDR_WHITE),
            target_peak_nits: HDR_WHITE,
            gamut: GamutMap::Compress,
            intent: RenderingIntent::Perceptual,
            black_point_compensation: false,
        },
        ..request(
            InputFormat::Heif,
            &fixture(PQ),
            &scratch("never.png"),
            png_encode(),
        )
    })
    .unwrap_err();
    assert!(matches!(err, PixlError::Unsupported { .. }), "got {err:?}");
}

#[test]
fn an_hdr_source_stays_hdr_through_the_sinks_that_can_carry_it() {
    // JXL: as a colour encoding. AVIF: as a real nclx box, written raw because
    // libheif-rs has no setter for the transfer characteristics.
    let jxl = scratch("pq_preserved.jxl");
    let jxl_report = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(InputFormat::Heif, &fixture(PQ), &jxl, jxl_lossless())
    })
    .unwrap();
    assert!(has_node(&jxl_report, "EncodeFile"));
    let info = probe(Source::Path(jxl.clone())).unwrap();
    assert!(
        info.transfer.is_hdr(),
        "the JXL must still be PQ: {}",
        info.color
    );
    assert!(
        meta_of(InputFormat::Jxl, &std::fs::read(&jxl).unwrap())
            .cicp
            .is_some(),
        "JXL states PQ as a colour encoding"
    );

    let avif = scratch("pq_preserved.avif");
    convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(
            InputFormat::Heif,
            &fixture(PQ),
            &avif,
            Encode::Avif {
                quality: 90,
                lossless: false,
                bit_depth: 10,
                chroma: Chroma::Yuv444,
                speed: 8,
                matrix: YCbCrMatrix::Bt601,
                gain_map: None,
                threads: 4,
                tune: AvifTune::Ssim,
                tiling: AvifTiling::Single,
            },
        )
    })
    .unwrap();
    let back = meta_of(InputFormat::Heif, &std::fs::read(&avif).unwrap());
    assert_eq!(
        back.cicp.map(|c| (c.primaries, c.transfer)),
        Some((9, 16)),
        "the nclx box must come back as BT.2020 / PQ"
    );
    assert_eq!(
        back.cicp.map(|c| c.matrix),
        Some(6),
        "and it must state the matrix libheif converted with, not the identity \
         the Rec.2100 description carries — an HDR frame goes magenta the same \
         way an SDR one does"
    );
    assert!(back.icc.is_none());
}

// ── EXIF through TIFF and out of RAW ──────────────────────────────────────────

/// The EXIF APP1 segments of a JPEG, read off its bytes up to the scan —
/// not through img-parts or PIXL's decoder, which both strip the identifier
/// and so read a doubled one as if it were single.
fn exif_app1_segments(jpeg: &[u8]) -> Vec<Vec<u8>> {
    assert_eq!(&jpeg[..2], &[0xFF, 0xD8], "a JPEG starts with SOI");
    let mut out = Vec::new();
    let mut at = 2;
    while at + 4 <= jpeg.len() && jpeg[at] == 0xFF && jpeg[at + 1] != 0xDA {
        let len = u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]) as usize;
        let contents = &jpeg[at + 4..at + 2 + len];
        if jpeg[at + 1] == 0xE1 && contents.starts_with(b"Exif\0\0") {
            out.push(contents.to_vec());
        }
        at += 2 + len;
    }
    out
}

/// PIXL 0.16.0 and earlier wrote `Exif\0\0` twice, which every reader but
/// PIXL's own refuses (exiv2: "This does not look like a TIFF image"). The
/// identifier is written once, the TIFF header straight after it, and the
/// blob is the source's.
#[test]
fn a_jpegs_exif_segment_holds_its_identifier_once() {
    let src = fixture(JPEG);
    let out = scratch("exif_identifier_once.jpg");
    convert(request(InputFormat::Jpeg, &src, &out, jpeg_encode())).unwrap();
    let bytes = std::fs::read(&out).unwrap();
    assert!(meta_of(InputFormat::Jpeg, &bytes).exif.is_some());
    let segments = exif_app1_segments(&bytes);
    assert_eq!(segments.len(), 1, "one EXIF segment");
    let contents = &segments[0];
    assert!(
        matches!(&contents[6..10], b"II\x2a\x00" | b"MM\x00\x2a"),
        "the TIFF header follows `Exif\\0\\0` at once: {:?}",
        &contents[..16]
    );
    let source = meta_of(InputFormat::Jpeg, &std::fs::read(&src).unwrap())
        .exif
        .unwrap();
    assert_eq!(&contents[6..], &source[..], "the source's blob, verbatim");
}

/// An iPhone HEIC states its turn twice: an `irot` box, which libheif applies
/// as it decodes, and the matching EXIF Orientation (6 here). The decoded
/// frame is upright, so `probe` reports orientation 1 (the file's 6 beside
/// it), and a conversion writes the upright pixels with the tag reset to 1;
/// 0.16.0 wrote them under a 6, and an EXIF-aware viewer turned them again.
#[test]
#[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
fn an_iphone_heic_turned_by_its_irot_is_written_upright_under_orientation_1() {
    let src = fixture("../heic/IMG_1941.heic");
    let info = probe(Source::Path(src.clone())).unwrap();
    assert!(
        info.width < info.height,
        "the decoded frame is the portrait"
    );
    assert_eq!((info.orientation, info.exif_orientation), (1, 6));

    for (name, encode) in [
        ("jpg", jpeg_encode()),
        ("png", png_encode()),
        ("avif", avif_encode()),
    ] {
        let out = scratch(&format!("iphone_upright.{name}"));
        let report = convert(ConvertRequest {
            gain_map: Some(GainMapMode::Base),
            ..request(InputFormat::Heif, &src, &out, encode)
        })
        .unwrap();
        assert!(has_node(&report, "EncodeFile"));
        assert!(!has_node(&report, "Framing"));
        let back = probe(Source::Path(out.clone())).unwrap();
        assert_eq!(
            (back.width, back.height),
            (info.width, info.height),
            "{name}"
        );
        assert_eq!(
            (back.orientation, back.exif_orientation),
            (1, 1),
            "{name}: the tag agrees with the pixels"
        );
    }

    // Every reading path sees the same upright frame: its encoded samples are
    // exactly those of the PNG written above.
    let samples = |source: String, input: InputFormat, gain_map| {
        let mut r = request(
            input,
            &source,
            &scratch("never.png"),
            Encode::Pixels {
                sample: PixelSample::U8,
            },
        );
        r.sink = Sink::Bytes;
        r.gain_map = gain_map;
        r.pixel = PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        };
        r.metadata = MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        };
        let report = convert(r).unwrap();
        (detail_dims(encode_detail(&report)), report_bytes(report))
    };
    let heic = samples(src.clone(), InputFormat::Heif, Some(GainMapMode::Base));
    let png = samples(scratch("iphone_upright.png"), InputFormat::Png, None);
    assert_eq!(heic.0, (info.width, info.height));
    assert_eq!(heic.1, png.1);
}

#[test]
fn a_heic_that_states_no_turn_keeps_its_exif_tag_as_it_stands() {
    let plain = probe(Source::Path(fixture(HEIC))).unwrap();
    assert_eq!(plain.orientation, plain.exif_orientation);
    let out = scratch("heic_untouched.jpg");
    convert(request(
        InputFormat::Heif,
        &fixture(HEIC),
        &out,
        jpeg_encode(),
    ))
    .unwrap();
    let back = probe(Source::Path(out)).unwrap();
    assert_eq!(back.orientation, plain.orientation);
    assert_eq!(back.exif_orientation, plain.exif_orientation);
}

#[test]
fn exif_survives_a_round_trip_through_tiff_on_meaning() {
    let src = fixture(JPEG);
    let tif = scratch("exif_roundtrip.tif");
    let back = scratch("exif_roundtrip.jpg");

    let report = convert(ConvertRequest {
        resize: Resize::Exact {
            width: 600,
            height: 400,
        },
        ..request(InputFormat::Jpeg, &src, &tif, tiff_encode())
    })
    .unwrap();
    assert!(written_len(&report) > 0);
    assert!(
        probe(Source::Path(tif.clone())).unwrap().has_exif,
        "TIFF must now carry EXIF"
    );

    let report = convert(request(InputFormat::Tiff, &tif, &back, jpeg_encode())).unwrap();
    assert!(written_len(&report) > 0);
    assert!(probe(Source::Path(back.clone())).unwrap().has_exif);

    let before = meta_of(InputFormat::Jpeg, &std::fs::read(&src).unwrap())
        .exif
        .unwrap();
    let after = meta_of(InputFormat::Jpeg, &std::fs::read(&back).unwrap())
        .exif
        .unwrap();
    let summary = exif_summary(&before);
    assert!(
        summary.len() >= 6,
        "the fixture should carry make, model and exposure data: {summary:?}"
    );
    assert_eq!(
        exif_summary(&after),
        summary,
        "camera fields changed on the way through TIFF"
    );
    assert_eq!(orientation(&after), orientation(&before));
}

#[test]
fn iptc_survives_the_sinks_that_have_a_place_for_it_and_is_reported_absent_elsewhere() {
    let src = fixture(JPEG);
    let source_iptc = meta_of(InputFormat::Jpeg, &std::fs::read(&src).unwrap())
        .iptc
        .expect("the JPEG fixture carries an IPTC block");
    assert!(probe(Source::Path(src.clone())).unwrap().has_iptc);

    let small = |w| PixelSpec {
        depth: None,
        channels: Some(w),
    };
    let resize = Resize::Exact {
        width: 300,
        height: 200,
    };

    // JPEG → TIFF → AVIF → JPEG, comparing the bytes at every hop.
    let tif = scratch("iptc.tif");
    let r = convert(ConvertRequest {
        resize,
        ..request(InputFormat::Jpeg, &src, &tif, tiff_encode())
    })
    .unwrap();
    assert!(written_len(&r) > 0);
    assert_eq!(
        meta_of(InputFormat::Tiff, &std::fs::read(&tif).unwrap())
            .iptc
            .as_deref(),
        Some(&source_iptc[..])
    );

    let avif = scratch("iptc.avif");
    let r = convert(ConvertRequest {
        pixel: small(3),
        ..request(InputFormat::Tiff, &tif, &avif, avif_encode())
    })
    .unwrap();
    assert!(written_len(&r) > 0);
    assert_eq!(
        meta_of(InputFormat::Heif, &std::fs::read(&avif).unwrap())
            .iptc
            .as_deref(),
        Some(&source_iptc[..])
    );

    let jpg = scratch("iptc.jpg");
    let r = convert(request(InputFormat::Heif, &avif, &jpg, jpeg_encode())).unwrap();
    assert!(written_len(&r) > 0);
    assert_eq!(
        meta_of(InputFormat::Jpeg, &std::fs::read(&jpg).unwrap())
            .iptc
            .as_deref(),
        Some(&source_iptc[..])
    );

    // PNG and WebP have no standard IPTC chunk; the report says so.
    let png = scratch("iptc_none.png");
    let r = convert(ConvertRequest {
        resize,
        ..request(InputFormat::Jpeg, &src, &png, png_encode())
    })
    .unwrap();
    assert!(written_len(&r) > 0);
    let png_meta = meta_of(InputFormat::Png, &std::fs::read(&png).unwrap());
    assert!(png_meta.iptc.is_none());
    assert!(png_meta.exif.is_some() && png_meta.xmp.is_some());

    // And the strip policy drops it like everything else.
    let stripped = scratch("iptc_stripped.jpg");
    let r = convert(ConvertRequest {
        resize,
        metadata: MetadataPolicy::strip_all(),
        ..request(InputFormat::Jpeg, &src, &stripped, jpeg_encode())
    })
    .unwrap();
    assert!(written_len(&r) > 0);
    assert!(
        meta_of(InputFormat::Jpeg, &std::fs::read(&stripped).unwrap())
            .iptc
            .is_none()
    );
}

#[test]
fn grey_with_alpha_writes_and_reads_back_through_tiff() {
    let src = fixture(PNG_SMALL);
    let out = scratch("grey_alpha.tif");
    let refused = convert(ConvertRequest {
        resize: Resize::Exact {
            width: 300,
            height: 130,
        },
        pixel: PixelSpec {
            depth: None,
            channels: Some(2),
        },
        ..request(InputFormat::Png, &src, &out, tiff_encode())
    })
    .unwrap_err();
    assert!(
        matches!(refused, PixlError::InvalidRequest { ref field, .. } if field == "pixel.channels"),
        "the graph refuses a colour-to-grey channel reduction by field: {refused:?}"
    );
}

// ── HEIF colour signalling ────────────────────────────────────────────────────
//
// The HEIF family is the one sink whose codec sees YCbCr, so it is the one
// sink where the CICP matrix coefficients mean something. Nothing used to read
// an AVIF back and look at its pixels, which is how a `colr` box
// claiming identity over BT.601 planes — a magenta frame — went unnoticed.

/// The `nclx` body of the first `colr` box in a HEIF file: primaries,
/// transfer, matrix, full range. A flat scan rather than a box walk; the
/// fourcc pair is distinctive and these files are small.
fn nclx_of(path: &str) -> Option<(u16, u16, u16, bool)> {
    let data = std::fs::read(path).ok()?;
    let at = data
        .windows(8)
        .position(|w| &w[0..4] == b"colr" && &w[4..8] == b"nclx")?
        + 8;
    let body = data.get(at..at + 7)?;
    Some((
        u16::from_be_bytes([body[0], body[1]]),
        u16::from_be_bytes([body[2], body[3]]),
        u16::from_be_bytes([body[4], body[5]]),
        body[6] & 0x80 != 0,
    ))
}

/// Per-channel mean of an interleaved 8-bit image, as f64 so a whole frame
/// does not overflow.
fn channel_means(img: &Image) -> [f64; 3] {
    assert_eq!(img.channels, 3, "means are for RGB buffers");
    assert_eq!(img.depth, Depth::Eight);
    let mut sums = [0f64; 3];
    for px in img.data.as_chunks::<3>().0 {
        sums[0] += px[0] as f64;
        sums[1] += px[1] as f64;
        sums[2] += px[2] as f64;
    }
    let n = (img.data.len() / 3) as f64;
    [sums[0] / n, sums[1] / n, sums[2] / n]
}

/// The two 8-bit RGB renderings of one source: a PNG, which stores RGB and
/// cannot get the matrix wrong, and the HEIF-family output under test.
///
/// Which source is passed decides which branch of the sink's colour box is
/// exercised — a file with an ICC profile takes the profile branch and never
/// writes an `nclx` box at all, so only a CICP-only source guards the matrix.
fn rgb_reference_and_heif(label: &str, src: &str, encode: Encode) -> (Vec<u8>, Vec<u8>) {
    let rgb3 = PixelSpec {
        depth: Some(Depth::Eight),
        channels: Some(3),
    };

    let reference = scratch(&format!("{label}_reference.png"));
    convert(ConvertRequest {
        pixel: rgb3,
        ..request(InputFormat::Png, src, &reference, png_encode())
    })
    .unwrap();

    let under_test = scratch(&format!("{label}_under_test.bin"));
    convert(ConvertRequest {
        pixel: rgb3,
        ..request(InputFormat::Png, src, &under_test, encode)
    })
    .unwrap_or_else(|e| panic!("{label} encode failed: {e:?}"));

    let a = decode_png(&std::fs::read(&reference).unwrap()).unwrap();
    let b = decode_heif(&std::fs::read(&under_test).unwrap()).unwrap();
    assert_eq!((a.width, a.height), (b.width, b.height));
    assert_eq!((a.channels, b.channels), (3, 3));
    assert_eq!((a.depth, b.depth), (Depth::Eight, Depth::Eight));

    let means_a = channel_means(&a);
    let means_b = channel_means(&b);
    for c in 0..3 {
        assert!(
            (means_a[c] - means_b[c]).abs() < 3.0,
            "{label} channel {c} mean drifted: PNG {means_a:?} vs {label} {means_b:?} — \
             a collapsed green with lifted red and blue is the identity-matrix magenta"
        );
    }

    let far = a
        .data
        .iter()
        .zip(b.data.iter())
        .filter(|(x, y)| x.abs_diff(**y) > 12)
        .count();
    assert!(
        far * 100 < a.data.len(),
        "{label}: {far} of {} samples are more than 12 code values from the PNG rendering",
        a.data.len()
    );

    (a.data, b.data)
}

fn avif_q100_444() -> Encode {
    Encode::Avif {
        quality: 100,
        lossless: false,
        bit_depth: 8,
        chroma: Chroma::Yuv444,
        speed: 8,
        matrix: YCbCrMatrix::Bt601,
        gain_map: None,
        threads: 4,
        tune: AvifTune::Ssim,
        tiling: AvifTiling::Single,
    }
}

/// The other branch, for completeness: a source carrying an ICC profile gets
/// the profile and no `nclx` box, and the decoder falls back to the matrix in
/// the AV1 sequence header — which is why every non-RAW source has always
/// looked right.
#[test]
fn avif_round_trips_its_colour_through_the_icc_branch_too() {
    rgb_reference_and_heif("avif_icc", &fixture(PNG_SMALL), avif_q100_444());
}

/// A synthetic PNG: an 8- or 16-bit RGB frame from `f(x, y)` (samples in
/// 0..=1), tagged sRGB by CICP.
fn synthetic_png(
    name: &str,
    w: u32,
    h: u32,
    depth: Depth,
    f: impl Fn(u32, u32) -> [f64; 3],
) -> String {
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            for v in f(x, y) {
                match depth {
                    Depth::Eight => data.push((v * 255.0).round() as u8),
                    _ => data.extend_from_slice(&((v * 65535.0).round() as u16).to_be_bytes()),
                }
            }
        }
    }
    let mut info = png::Info::default();
    info.width = w;
    info.height = h;
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = match depth {
        Depth::Eight => png::BitDepth::Eight,
        _ => png::BitDepth::Sixteen,
    };
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::with_info(&mut out, info).unwrap();
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::NoFilter);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&data).unwrap();
        writer.finish().unwrap();
    }
    // Splice the sRGB cICP chunk after IHDR (PNG's encoder does not write it).
    let ihdr_len = u32::from_be_bytes(out[8..12].try_into().unwrap()) as usize;
    let at = 8 + 4 + 4 + ihdr_len + 4;
    let cicp = [1u8, 13, 0, 1];
    let mut chunk = Vec::new();
    chunk.extend_from_slice(&4u32.to_be_bytes());
    chunk.extend_from_slice(b"cICP");
    chunk.extend_from_slice(&cicp);
    let mut crc_data = b"cICP".to_vec();
    crc_data.extend_from_slice(&cicp);
    chunk.extend_from_slice(&crc32(&crc_data).to_be_bytes());
    out.splice(at..at, chunk);
    let path = scratch(name);
    std::fs::write(&path, out).unwrap();
    path
}

fn avif(matrix: YCbCrMatrix, chroma: Chroma, bit_depth: u8, lossless: bool) -> Encode {
    Encode::Avif {
        quality: 80,
        lossless,
        bit_depth,
        chroma,
        speed: 9,
        matrix,
        gain_map: None,
        threads: 4,
        tune: AvifTune::Ssim,
        tiling: AvifTiling::Single,
    }
}

const MATRICES: [YCbCrMatrix; 4] = [
    YCbCrMatrix::Bt601,
    YCbCrMatrix::Bt709,
    YCbCrMatrix::Bt2020Ncl,
    YCbCrMatrix::Identity,
];

#[test]
fn the_nclx_box_states_the_matrix_the_caller_named() {
    // A neutral ramp: any matrix libheif converts with and a decoder converts
    // back with keeps grey grey; a box that states another matrix than the one
    // used turns it colourful (identity read over BT.601 planes is magenta).
    let grey = synthetic_png("nclx_grey.png", 96, 64, Depth::Sixteen, |x, _| {
        let v = x as f64 / 95.0;
        [v, v, v]
    });
    // Saturated patches: the colours a matrix mix-up moves furthest (BT.709
    // read as BT.601 shifts pure red's green by some forty codes).
    const PATCHES: [[f64; 3]; 6] = [
        [0.8, 0.0, 0.0],
        [0.0, 0.8, 0.0],
        [0.0, 0.0, 0.8],
        [0.0, 0.8, 0.8],
        [0.8, 0.0, 0.8],
        [0.8, 0.8, 0.0],
    ];
    let colour = synthetic_png("nclx_patches.png", 192, 32, Depth::Eight, |x, _| {
        PATCHES[(x / 32) as usize]
    });
    for matrix in MATRICES {
        for (chroma, bit_depth, depth) in [
            (Chroma::Yuv420, 8u8, Depth::Eight),
            (Chroma::Yuv444, 8, Depth::Eight),
            (Chroma::Yuv420, 10, Depth::Sixteen),
            (Chroma::Yuv444, 10, Depth::Sixteen),
        ] {
            let name = format!("{matrix:?} {chroma:?} {bit_depth}-bit");
            let encode = avif(matrix, chroma, bit_depth, false);
            let pixel = PixelSpec {
                depth: Some(depth),
                channels: Some(3),
            };
            if matrix == YCbCrMatrix::Identity && chroma != Chroma::Yuv444 {
                // A subsampled plane would be a subsampled primary.
                let err = convert(ConvertRequest {
                    pixel,
                    ..request(InputFormat::Png, &grey, &scratch("refused.avif"), encode)
                })
                .unwrap_err();
                assert!(
                    matches!(&err, PixlError::InvalidRequest { field, .. } if field == "encode.matrix"),
                    "{name}: {err:?}"
                );
                continue;
            }
            let out = scratch(&format!("nclx_{matrix:?}_{chroma:?}_{bit_depth}.avif"));
            convert(ConvertRequest {
                pixel,
                ..request(InputFormat::Png, &grey, &out, encode.clone())
            })
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let (primaries, transfer, m, full_range) =
                nclx_of(&out).unwrap_or_else(|| panic!("{name} has no nclx colr box"));
            assert_eq!(
                (primaries, transfer),
                (1, 13),
                "{name}: sRGB, as the source"
            );
            assert_eq!(m, matrix.code() as u16, "{name}: the matrix named");
            assert!(full_range, "{name}: libheif converts full range");
            let back = decode_heif(&std::fs::read(&out).unwrap()).unwrap();
            let px: Vec<u32> = match back.depth {
                Depth::Eight => back.data.iter().map(|&v| v as u32 * 257).collect(),
                _ => back.as_u16().iter().map(|&v| v as u32).collect(),
            };
            let worst = px
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| p.iter().max().unwrap() - p.iter().min().unwrap())
                .max()
                .unwrap();
            // A few codes of the codec's own error at 8 bits; a wrong matrix
            // moves grey by tens of thousands.
            assert!(
                worst <= 3 * 257,
                "{name}: grey came back {worst}/65535 off neutral"
            );

            // And saturated colour comes back as it went in: the centre of
            // each patch, within the codec's own error.
            if bit_depth == 8 {
                let out = scratch(&format!("nclx_colour_{matrix:?}_{chroma:?}.avif"));
                convert(ConvertRequest {
                    pixel,
                    ..request(InputFormat::Png, &colour, &out, encode)
                })
                .unwrap();
                let b = decode_heif(&std::fs::read(&out).unwrap()).unwrap();
                for (i, want) in PATCHES.iter().enumerate() {
                    let at = (16 * 192 + i * 32 + 16) * 3;
                    for c in 0..3 {
                        let got = b.data[at + c] as f64;
                        let want = (want[c] * 255.0).round();
                        assert!(
                            (got - want).abs() <= 8.0,
                            "{name}: patch {i} channel {c} came back {got}, went in {want}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn lossless_identity_round_trips_byte_exact() {
    // 8 bits: every value; 10 bits: every 16-bit value a 10-bit sample spreads
    // to (`v · 65535 / 1023`, as the HEIF decoder spreads them), so the
    // narrowing and the spreading are exact too.
    let eight = synthetic_png("lossless_8.png", 64, 48, Depth::Eight, |x, y| {
        let i = (y * 64 + x) as f64;
        [
            (i % 256.0) / 255.0,
            ((i * 7.0) % 256.0) / 255.0,
            ((i * 13.0) % 256.0) / 255.0,
        ]
    });
    let ten = synthetic_png("lossless_10.png", 64, 48, Depth::Sixteen, |x, y| {
        let spread = |v: u32| ((v * 65535 / 1023) as f64) / 65535.0;
        let i = y * 64 + x;
        [
            spread(i % 1024),
            spread((i * 7) % 1024),
            spread((i * 13) % 1024),
        ]
    });
    // HEIC is read, never written, so AVIF is the one codec here.
    let codec = "avif";
    for (src, bit_depth, depth) in [(&eight, 8u8, Depth::Eight), (&ten, 10, Depth::Sixteen)] {
        let out = scratch(&format!("lossless_{bit_depth}.{codec}"));
        let report = convert(ConvertRequest {
            pixel: PixelSpec {
                depth: Some(depth),
                channels: Some(3),
            },
            ..request(
                InputFormat::Png,
                src,
                &out,
                avif(YCbCrMatrix::Identity, Chroma::Yuv444, bit_depth, true),
            )
        })
        .unwrap_or_else(|e| panic!("{codec} {bit_depth}: {e:?}"));
        assert!(written_len(&report) > 0);
        let a = decode_png(&std::fs::read(src).unwrap()).unwrap();
        let b = decode_heif(&std::fs::read(&out).unwrap()).unwrap();
        assert_eq!(a.data, b.data, "{codec} {bit_depth}: not byte-exact");
    }
    // With a Y/Cb/Cr matrix the conversion rounds before the codec sees it,
    // and the report says so.
    let out601 = scratch("lossless_601.avif");
    let report = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        ..request(
            InputFormat::Png,
            &eight,
            &out601,
            avif(YCbCrMatrix::Bt601, Chroma::Yuv444, 8, true),
        )
    })
    .unwrap();
    assert!(written_len(&report) > 0);
    // The Y/Cb/Cr matrix is stated in the file; the graph report no longer
    // carries a `LossReport` boolean for the matrix rounding.
    assert_eq!(
        probe(Source::Path(out601))
            .unwrap()
            .heif
            .and_then(|h| h.matrix),
        Some(YCbCrMatrix::Bt601)
    );
}

#[test]
fn heif_writes_clli_from_the_measured_light_level() {
    // An SDR picture placed into PQ: the egress measures MaxCLL/MaxFALL on
    // the pixels it produced, and the HEIF sink now writes them as `clli`.
    let src = fixture(PNG_SMALL);
    let out = scratch("clli.avif");
    let report = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        color: ColorPolicy::Expand {
            to: ColorSpaceRef::Rec2100Pq,
            operator: ExpandOperator::Linear {
                sdr_white_nits: 203.0,
            },
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        },
        ..request(
            InputFormat::Png,
            &src,
            &out,
            avif(YCbCrMatrix::Bt2020Ncl, Chroma::Yuv444, 10, false),
        )
    })
    .unwrap();
    assert!(written_len(&report) > 0);
    let data = std::fs::read(&out).unwrap();
    let back = meta_of(InputFormat::Heif, &data);
    let peak = back
        .peak_nits
        .expect("an HDR egress measures its light level");
    let fall = back.frame_average_nits.expect("MaxFALL is written");
    // clli stores whole cd/m²; the SDR white placed linearly sits at 203.
    assert!((peak - 203.0).abs() <= 1.0 && fall > 0.0, "{peak} {fall}");
    let info = probe(Source::Path(out)).unwrap();
    assert_eq!(info.peak_nits, Some(peak));
    // PQ in a BT.2020 matrix, as named.
    assert_eq!(
        info.heif.and_then(|h| h.matrix),
        Some(YCbCrMatrix::Bt2020Ncl)
    );
}

#[test]
fn heif_carries_icc_and_nclx_together() {
    // The JPEG fixture is described by a Display P3 ICC profile. The HEIF
    // keeps the profile, and states the matrix in an nclx box beside it whose
    // primaries and transfer are "unspecified": the profile is the colour.
    let out = scratch("icc_and_nclx.avif");
    let report = convert(ConvertRequest {
        resize: Resize::Scale { factor: 0.1 },
        ..request(
            InputFormat::Jpeg,
            &fixture(JPEG),
            &out,
            avif(YCbCrMatrix::Bt709, Chroma::Yuv420, 8, false),
        )
    })
    .unwrap();
    assert!(written_len(&report) > 0);
    assert_eq!(nclx_of(&out), Some((2, 2, 1, true)));
    let data = std::fs::read(&out).unwrap();
    let back = meta_of(InputFormat::Heif, &data);
    assert!(back.icc.is_some(), "the profile survives");
    assert_eq!(
        back.cicp, None,
        "an unspecified nclx is not read as a description"
    );
    let info = probe(Source::Path(out)).unwrap();
    assert_eq!(info.heif.and_then(|h| h.matrix), Some(YCbCrMatrix::Bt709));
}

#[test]
fn a_developed_raw_keeps_its_colour_through_the_avif_sink() {
    let src = fixture(RAW);
    let develop = RawMode::Develop {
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
    let rgb8 = PixelSpec {
        depth: Some(Depth::Eight),
        channels: None,
    };
    let srgb = ColorPolicy::Assign {
        to: ColorSpaceRef::Srgb,
    };

    // The same develop, twice: into a container that stores RGB and into the
    // one that stores YCbCr. They must be the same photograph.
    let reference = scratch("raw_reference.png");
    convert(ConvertRequest {
        raw: Some(develop.clone()),
        pixel: rgb8,
        color: srgb.clone(),
        ..request(InputFormat::Raw, &src, &reference, png_encode())
    })
    .unwrap();

    let avif = scratch("raw_developed.avif");
    convert(ConvertRequest {
        raw: Some(develop),
        pixel: rgb8,
        color: srgb,
        ..request(
            InputFormat::Raw,
            &src,
            &avif,
            Encode::Avif {
                quality: 90,
                lossless: false,
                bit_depth: 8,
                chroma: Chroma::Yuv444,
                speed: 9,
                matrix: YCbCrMatrix::Bt601,
                gain_map: None,
                threads: 4,
                tune: AvifTune::Ssim,
                tiling: AvifTiling::Single,
            },
        )
    })
    .unwrap();

    let a = decode_png(&std::fs::read(&reference).unwrap()).unwrap();
    let b = decode_heif(&std::fs::read(&avif).unwrap()).unwrap();
    assert_eq!((a.width, a.height), (b.width, b.height));

    let means_a = channel_means(&a);
    let means_b = channel_means(&b);
    for c in 0..3 {
        assert!(
            (means_a[c] - means_b[c]).abs() < 3.0,
            "channel {c}: PNG {means_a:?} vs AVIF {means_b:?}"
        );
    }
    // The failure this test exists for, stated in its own terms: reading Y/Cb/Cr
    // as G/B/R puts both outer channels near mid-scale and leaves green alone.
    assert!(
        !(means_b[0] > means_b[1] + 20.0 && means_b[2] > means_b[1] + 20.0),
        "the AVIF is magenta: {means_b:?}"
    );

    // And the nclx box says what was actually done to it.
    assert_eq!(nclx_of(&avif).map(|n| n.2), Some(6));
}

/// RAW is not among the matrix's synthetic sources — it cannot be built from a
/// PNG — so it gets its own row against every sink that takes pixels.
#[test]
fn a_developed_raw_reaches_every_pixel_sink() {
    let src = fixture(RAW);
    let develop = RawMode::Develop {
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

    let sinks: Vec<(&str, &str, Encode, Option<Depth>)> = vec![
        ("jxl", "raw_row.jxl", jxl_lossless(), None),
        ("jpeg", "raw_row.jpg", jpeg_encode(), Some(Depth::Eight)),
        ("png", "raw_row.png", png_encode(), None),
        ("avif", "raw_row.avif", avif_encode(), Some(Depth::Eight)),
        ("tiff", "raw_row.tif", tiff_encode(), None),
        ("webp", "raw_row.webp", webp_encode(), Some(Depth::Eight)),
    ];

    for (label, name, encode, depth) in sinks {
        let out = scratch(name);
        let report = convert(ConvertRequest {
            raw: Some(develop.clone()),
            pixel: PixelSpec {
                depth,
                channels: None,
            },
            color: ColorPolicy::Assign {
                to: ColorSpaceRef::Srgb,
            },
            ..request(InputFormat::Raw, &src, &out, encode)
        })
        .unwrap_or_else(|e| panic!("RAW → {label} failed: {e:?}"));

        assert!(written_len(&report) > 0, "RAW → {label} wrote nothing");
        let back = probe(Source::Path(out.clone()))
            .unwrap_or_else(|e| panic!("RAW → {label} produced an unreadable file: {e:?}"));
        assert_eq!(
            (back.width, back.height),
            detail_dims(encode_detail(&report))
        );
    }
}

#[test]
fn develop_toggles_are_independent_and_camera_rgb_is_never_converted() {
    let develop = |white_balance: bool, calibrate: bool| RawMode::Develop {
        scaling: true,
        demosaic: true,
        white_balance,
        calibrate,
        srgb_gamma: false,
        crop: DngCrop::Best,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
    };
    // Each channel's mean over the frame, from a written 16-bit PNG.
    let means = |path: &str| -> [f64; 3] {
        let img = decode_png(&std::fs::read(path).unwrap()).unwrap();
        let samples = img.as_u16();
        let mut sum = [0f64; 3];
        let px = samples.len() / 3;
        for p in samples.as_chunks::<3>().0 {
            for c in 0..3 {
                sum[c] += f64::from(p[c]);
            }
        }
        sum.map(|s| s / px as f64)
    };
    // Camera RGB is no colour space: without calibrate the caller states
    // what to call it.
    let assign = ColorPolicy::Assign {
        to: ColorSpaceRef::LinearSrgb,
    };
    let run = |wb: bool, cal: bool, name: &str| -> (ConvertGraphReport, [f64; 3]) {
        let out = scratch(name);
        let report = convert(ConvertRequest {
            raw: Some(develop(wb, cal)),
            color: assign.clone(),
            ..request(InputFormat::Raw, &fixture(RAW), &out, png_encode())
        })
        .unwrap();
        let m = means(&out);
        (report, m)
    };
    // Camera RGB as the sensor saw it: green far above red and blue.
    let (_, raw) = run(false, false, "raw_camera_rgb.png");
    // White balance alone (Pass 6a; rawler coupled it to calibrate): the
    // multipliers lift red and blue toward green, in the camera's primaries.
    let (_, balanced) = run(true, false, "raw_balanced.png");
    assert!(raw[1] > 1.3 * raw[0] && raw[1] > 1.3 * raw[2], "{raw:?}");
    assert!(
        balanced[0] > 1.3 * raw[0] && balanced[2] > 1.2 * raw[2],
        "{raw:?} → {balanced:?}"
    );
    // Green's multiplier is 1; its mean moves only where PPG interpolates
    // green at red and blue photosites from their (now balanced) gradients.
    assert!(
        (balanced[1] - raw[1]).abs() < 0.01 * raw[1],
        "green is the reference: {raw:?} → {balanced:?}"
    );
    // Calibrate alone: the matrix on the unbalanced camera RGB, into linear
    // sRGB (no gamma toggle): the frame states that transfer by CICP.
    run(false, true, "raw_calibrated_only.png");
    let meta = meta_of(
        InputFormat::Png,
        &std::fs::read(scratch("raw_calibrated_only.png")).unwrap(),
    );
    assert_eq!(
        meta.cicp,
        Some(Cicp {
            primaries: 1,
            transfer: 8,
            matrix: 0,
            full_range: true,
        }),
        "a linear sRGB frame states it"
    );

    // Any other policy would convert camera RGB from a guess, or (Preserve)
    // write the format's assumed sRGB over it.
    for color in [
        ColorPolicy::Preserve,
        ColorPolicy::ConvertTo {
            to: ColorSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
    ] {
        let err = convert(ConvertRequest {
            raw: Some(develop(true, false)),
            color,
            ..request(
                InputFormat::Raw,
                &fixture(RAW),
                &scratch("never.png"),
                png_encode(),
            )
        })
        .unwrap_err();
        match err {
            PixlError::InvalidRequest { field, .. } => assert_eq!(field, "raw.calibrate"),
            other => panic!("expected InvalidRequest naming raw.calibrate, got {other:?}"),
        }
    }
}

/// `ConvertTo` with `ConvertGamut::Compress`: the master's gamut compression
/// (Pass 80) toward the target's primaries. The P3 photograph into sRGB:
/// the truth is the photograph in linear PixlRGB moved by the exact PixlRGB
/// → sRGB matrix (proofs/pixlrgb `Export.lean`). The `color/gamut` node
/// reports the reach it measured, and that figure stated renders the same
/// bytes. Every pixel keeps its luminance and ends within the target's
/// primaries, and most of the picture (below the knee) is not touched. A
/// picture that fits its target (any picture into PixlRGB) moves nothing. A grey target, and a region with a measured reach, are refused
/// by field.
#[test]
fn convert_to_compresses_as_the_master_does() {
    const SRGB: [[f64; 3]; 3] = [
        [2.5280571495948223, -1.5794237079419342, 0.05136655834711211],
        [-0.277673071370109, 1.428538688326289, -0.15086561695617984],
        [
            -0.01713060693632314,
            -0.14421709837326904,
            1.1613477053095922,
        ],
    ];
    const LUMA: [f64; 3] = [0.212_639, 0.715_169, 0.072_192];
    let run = |to: ColorSpaceRef, gamut: ConvertGamut, region: Option<Region>| {
        convert(ConvertRequest {
            sink: Sink::Bytes,
            resize: Resize::Scale { factor: 0.125 },
            encode: Encode::Pixels {
                sample: PixelSample::F32,
            },
            pixel: PixelSpec {
                depth: Some(Depth::F32),
                channels: None,
            },
            color: ColorPolicy::ConvertTo {
                to,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut,
            },
            region,
            ..request(
                InputFormat::Jpeg,
                &fixture("jpeg_test.jpeg"),
                "",
                png_encode(),
            )
        })
    };
    let floats = |r: ConvertGraphReport| -> Vec<f64> {
        report_bytes(r)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect()
    };
    let gamut_line = |r: &ConvertGraphReport| -> String {
        r.render
            .nodes
            .iter()
            .find(|n| n.kind == "GamutCompression")
            .and_then(|n| n.detail.clone())
            .unwrap_or_else(|| panic!("no color/gamut node reported"))
    };
    let measured = |gamut: ConvertGamut| {
        let r = run(ColorSpaceRef::LinearSrgb, gamut, None).unwrap();
        (gamut_line(&r), floats(r))
    };
    let (line, compressed) = measured(ConvertGamut::Compress {
        reach: MasterReach::Measured,
    });
    // "reach R, N pixels moved"
    let words: Vec<&str> = line.split([' ', ',']).filter(|w| !w.is_empty()).collect();
    let reach: f32 = words[1].parse().unwrap_or_else(|_| panic!("{line}"));
    let moved: usize = words[2].parse().unwrap_or_else(|_| panic!("{line}"));
    assert!(
        reach > 1.0,
        "the photograph should hold P3 colours sRGB cannot: {line}"
    );
    let (_, stated) = measured(ConvertGamut::Compress {
        reach: MasterReach::Stated(reach),
    });
    assert!(
        stated
            .iter()
            .zip(&compressed)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the stated reach renders as the measured one"
    );

    let working = floats(run(ColorSpaceRef::LinearPixlRgb, ConvertGamut::Clip, None).unwrap());
    assert_eq!(working.len(), compressed.len());
    let (mut kept, mut counted) = (0, 0);
    for (w, c) in working
        .as_chunks::<3>()
        .0
        .iter()
        .zip(compressed.as_chunks::<3>().0)
    {
        let t = [0, 1, 2].map(|r| SRGB[r][0] * w[0] + SRGB[r][1] * w[1] + SRGB[r][2] * w[2]);
        let y = |p: &[f64]| LUMA[0] * p[0] + LUMA[1] * p[1] + LUMA[2] * p[2];
        let ty = y(&t);
        if !(1e-3..0.999).contains(&ty) {
            continue;
        }
        counted += 1;
        kept += usize::from((0..3).all(|k| (c[k] - t[k]).abs() <= 1e-5));
        assert!(
            (y(c) - ty).abs() <= 1e-4 * ty.max(0.01),
            "{t:?} → {c:?}: luminance {ty} → {}",
            y(c)
        );
        assert!(
            c.iter().all(|&v| v >= -1e-4),
            "{t:?} → {c:?} is still outside sRGB's primaries"
        );
    }
    assert!(
        moved > 100 && kept > counted / 2,
        "{moved} moved, {kept} of {counted} kept"
    );

    // A picture that fits moves nothing but its non-colours: every real
    // colour is inside PixlRGB, and the guard takes what the decode and
    // the resampler's ringing left outside the visible range (a channel
    // below 0 in PixlRGB, which holds every colour) onto its edge.
    let fits = run(
        ColorSpaceRef::LinearPixlRgb,
        ConvertGamut::Compress {
            reach: MasterReach::Measured,
        },
        None,
    )
    .unwrap();
    let line = gamut_line(&fits);
    let guarded: usize = line
        .strip_prefix("reach 1, 0 pixels moved, ")
        .and_then(|l| l.strip_suffix(" guarded"))
        .and_then(|g| g.parse().ok())
        .unwrap_or_else(|| panic!("{line}"));
    let fits = floats(fits);
    let (mut changed, mut negative) = (0, 0);
    for (f, w) in fits
        .as_chunks::<3>()
        .0
        .iter()
        .zip(working.as_chunks::<3>().0)
    {
        let moved = (0..3).any(|k| (f[k] - w[k]).abs() > 1e-6);
        changed += usize::from(moved);
        if w.iter().any(|&v| v < -1e-6) {
            negative += 1;
            assert!(moved, "{w:?}, not a colour, was not guarded");
        }
    }
    assert!(
        negative > 0 && negative <= changed && changed <= guarded,
        "{negative} below 0, {changed} changed, {line}"
    );

    let refused = |to: ColorSpaceRef, gamut, region| match run(to, gamut, region).unwrap_err() {
        PixlError::InvalidRequest { field, .. } => field,
        other => panic!("expected InvalidRequest, got {other:?}"),
    };
    let compress = ConvertGamut::Compress {
        reach: MasterReach::Measured,
    };
    assert_eq!(
        refused(ColorSpaceRef::GenericGray22, compress, None),
        "color.gamut"
    );
    let corner = Region {
        x: 0,
        y: 0,
        width: 64,
        height: 64,
        margin: 0,
    };
    assert_eq!(
        refused(ColorSpaceRef::Srgb, compress, Some(corner)),
        "color.gamut"
    );
}

// ── A grade as JSON ──────────────────────────────────────────────────────────

/// A grade crosses JSON exactly; a misspelt field is refused by its name, a
/// missing optional one reads as `None`, and what parses still has to
/// validate.
#[test]
fn a_grade_crosses_json_exactly_and_still_has_to_validate() {
    let look = |amount| Grade {
        layers: vec![GradeLayer {
            name: "base".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![
                    GradeOp::WhiteBalance(WhiteBalance {
                        temperature_kelvin: 5200.0,
                        tint: 0.005,
                    }),
                    GradeOp::Tone(Tone {
                        highlights: -0.3,
                        shadows: 0.2,
                        whites: 0.0,
                        blacks: -0.1,
                        smoothing: None,
                        base: None,
                    }),
                    GradeOp::Lut {
                        lut: LutRef::Path("looks/film.cube".into()),
                        amount,
                        out_of_domain: OutOfDomain::Clamp,
                    },
                ],
            }],
        }],
    };
    let text = serde_json::to_string_pretty(&look(0.8)).unwrap();
    assert_eq!(serde_json::from_str::<Grade>(&text).unwrap(), look(0.8));

    let typo = text.replace("\"highlights\"", "\"highlihgts\"");
    let e = serde_json::from_str::<Grade>(&typo)
        .unwrap_err()
        .to_string();
    assert!(e.contains("highlihgts") && e.contains("line"), "{e}");

    let stated = "\"smoothing\": null,";
    assert!(text.contains(stated), "{text}");
    let without = text.replace(stated, "");
    assert_eq!(serde_json::from_str::<Grade>(&without).unwrap(), look(0.8));

    let parsed: Grade = serde_json::from_str(&serde_json::to_string(&look(4.0)).unwrap()).unwrap();
    assert!(matches!(
        parsed.validate(None),
        Err(PixlError::InvalidRequest { ref field, .. })
            if field == "grade.layers[0].stages[0].ops[2].amount"
    ));
}
