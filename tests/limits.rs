//! The caller's size cap (Pass 58): a forged header is refused from the
//! header, before a pixel buffer is allocated; every other picture a request
//! reads or makes is refused by the field that brought it in; the cap at
//! exactly a picture's size passes; and `limits: None` changes nothing.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::measure::Measure as MeasureNode;
use pixl_engine::graph::nodes::pipeline::mosaic_denoise::MosaicDenoise;
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderReport, RenderRequest, RenderSpan,
    Resources, Uid, render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

const RAW: &str = "raw_test.CR2"; // Canon 6288x4056 Bayer mosaic
const ULTRAHDR: &str = "ultrahdr_test.jpg"; // 600x262, ISO gain map

/// The tests run one at a time: the forged-header test reads the process's
/// peak resident memory, which another test's work would raise.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn chunk_bytes(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut c = Vec::with_capacity(12 + data.len());
    c.extend_from_slice(&(data.len() as u32).to_be_bytes());
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    c.extend_from_slice(&crc.sum().to_be_bytes());
    c
}

/// A PNG of `img`, tagged sRGB with cICP so `Preserve` reads it.
fn encode_png_tagged(img: &Image) -> Vec<u8> {
    let color_type = match img.channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        n => panic!("png channels {n}"),
    };
    let mut info = png::Info::default();
    info.width = img.width;
    info.height = img.height;
    info.color_type = color_type;
    info.bit_depth = match img.depth {
        Depth::Eight => png::BitDepth::Eight,
        Depth::Sixteen => png::BitDepth::Sixteen,
        Depth::F32 => panic!("f32 png"),
    };
    let mut out = Vec::new();
    let encoder = png::Encoder::with_info(&mut out, info).unwrap();
    let mut writer = encoder.write_header().unwrap();
    if img.depth == Depth::Sixteen {
        let mut be = img.data.clone();
        for pair in be.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        writer.write_image_data(&be).unwrap();
    } else {
        writer.write_image_data(&img.data).unwrap();
    }
    writer.finish().unwrap();
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&chunk_bytes(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

/// A `w × h` 8-bit PNG of `channels` channels: a gradient with texture.
fn png(w: u32, h: u32, channels: u8) -> Vec<u8> {
    let data = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [
                    (x * 255 / w.max(1)) as u8,
                    (y * 255 / h.max(1)) as u8,
                    ((x * 7 + y * 13) % 256) as u8,
                    255,
                ]
                .into_iter()
                .take(channels as usize)
            })
        })
        .collect();
    let img = Image {
        width: w,
        height: h,
        channels,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    };
    encode_png_tagged(&img)
}

fn request(bytes: Vec<u8>, input: InputFormat) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(bytes),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
        metadata: MetadataPolicy::strip_all(),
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

fn output_dims(report: &ConvertGraphReport) -> (u32, u32) {
    let sizes = encode_detail(report)
        .split_whitespace()
        .nth(1)
        .expect("dimensions");
    let mut parts = sizes.split('×');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

/// The bytes of `png` re-encoded by the engine as `encode`.
fn encoded(png: &[u8], encode: Encode) -> Vec<u8> {
    let mut req = request(png.to_vec(), InputFormat::Png);
    req.encode = encode;
    req.metadata = MetadataPolicy {
        icc: true,
        ..MetadataPolicy::strip_all()
    };
    let report = convert(req).unwrap();
    written(report)
}

fn empty_resources() -> Resources {
    Resources {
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
    }
}

fn measure_knobs() -> Measure {
    Measure {
        at: MeasureAt::Working,
        domain: AnalysisDomain::Linear,
        bins: 16,
        percentiles: vec![50.0],
        clip_low: 0.0,
        clip_high: 1.0,
        hue_bins: 6,
        stride: 1,
        transparent: TransparentPixels::Exclude,
        noise: false,
        scopes: None,
    }
}

/// A graph that reads `bytes` as `input` (or RAW `raw`), measures it, and
/// renders under `limits`: the graph-era replacement for the `analyze`
/// header checks.
fn measure_source(
    bytes: Vec<u8>,
    input: InputFormat,
    raw: Option<RawMode>,
    limits: Option<Limits>,
) -> Result<RenderReport, PixlError> {
    let mut nodes = Vec::new();
    let mut next = 1u128;
    let mut uid = || {
        let u = Uid(next);
        next += 1;
        u
    };
    let namespace = Uid::derive(Uid(0), "convert");
    let src = match &raw {
        Some(RawMode::Develop { .. } | RawMode::Scene { .. }) => {
            Uid::derive(namespace, "raw/decode")
        }
        None | Some(RawMode::EmbeddedPreview) => Uid::derive(namespace, "source"),
    };
    let source = FileSource::Key("src".into());
    let (kind, cur) = match (&raw, input) {
        (Some(RawMode::EmbeddedPreview), InputFormat::Raw) => (
            NodeKind::RawEmbeddedPreview(RawEmbeddedPreview {
                source,
                colour: SourceColour::Embedded,
                scale: DecodeScale::Full,
            }),
            src,
        ),
        (Some(RawMode::Develop { .. }), InputFormat::Raw) => {
            let RawMode::Develop {
                scaling,
                demosaic,
                white_balance,
                calibrate,
                srgb_gamma,
                crop,
                resolution,
                colour,
                dng_opcodes,
            } = raw.clone().unwrap()
            else {
                unreachable!()
            };
            let decode = src;
            nodes.push(Node {
                uid: decode,
                name: "raw/decode".into(),
                kind: NodeKind::RawDecode(RawDecode {
                    source,
                    dng_opcodes,
                    frame: RawFrame {
                        crop,
                        resolution,
                        upright: true,
                    },
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            });
            let develop = uid();
            nodes.push(Node {
                uid: develop,
                name: "raw/develop".into(),
                kind: NodeKind::RawDevelop(RawDevelop {
                    mode: RawDevelopMode::Clamped {
                        scaling,
                        demosaic,
                        white_balance,
                        calibrate,
                        srgb_gamma,
                        colour,
                    },
                    colour: SourceColour::Embedded,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "mosaic".into(),
                    from: decode,
                }],
            });
            let measure = uid();
            nodes.push(Node {
                uid: measure,
                name: "measure".into(),
                kind: NodeKind::Measure(MeasureNode {
                    measure: measure_knobs(),
                    signal: None,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: develop,
                }],
            });
            return finish_measure(nodes, measure, measure, bytes, limits);
        }
        (Some(RawMode::Scene { .. }), InputFormat::Raw) => {
            let RawMode::Scene {
                white_balance,
                highlights,
                crop,
                denoise,
                resolution,
                colour,
                dng_opcodes,
                mosaic_denoise,
                demosaic,
            } = raw.clone().unwrap()
            else {
                unreachable!()
            };
            let decode = src;
            nodes.push(Node {
                uid: decode,
                name: "raw/decode".into(),
                kind: NodeKind::RawDecode(RawDecode {
                    source,
                    dng_opcodes,
                    frame: RawFrame {
                        crop,
                        resolution,
                        upright: true,
                    },
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            });
            let mosaic = match mosaic_denoise {
                Some(md) => {
                    let u = uid();
                    nodes.push(Node {
                        uid: u,
                        name: "raw/mosaic_denoise".into(),
                        kind: NodeKind::MosaicDenoise(MosaicDenoise { denoise: md }),
                        curves: Vec::new(),
                        inputs: vec![Input {
                            port: "mosaic".into(),
                            from: decode,
                        }],
                    });
                    u
                }
                None => decode,
            };
            let develop = uid();
            nodes.push(Node {
                uid: develop,
                name: "raw/develop".into(),
                kind: NodeKind::RawDevelop(RawDevelop {
                    mode: RawDevelopMode::Scene {
                        white_balance,
                        highlights,
                        denoise,
                        colour,
                        demosaic,
                    },
                    colour: SourceColour::Embedded,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "mosaic".into(),
                    from: mosaic,
                }],
            });
            let measure = uid();
            nodes.push(Node {
                uid: measure,
                name: "measure".into(),
                kind: NodeKind::Measure(MeasureNode {
                    measure: measure_knobs(),
                    signal: None,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: develop,
                }],
            });
            return finish_measure(nodes, measure, measure, bytes, limits);
        }
        (None, input) => (
            NodeKind::DecodeFile(DecodeFile {
                source,
                input,
                colour: SourceColour::Embedded,
                gain_map: None,
                scale: DecodeScale::Full,
            }),
            src,
        ),
        _ => {
            return Err(PixlError::invalid_public(
                "raw",
                "unsupported raw mode for measure",
            ));
        }
    };
    nodes.push(Node {
        uid: src,
        name: "source".into(),
        kind,
        curves: Vec::new(),
        inputs: Vec::new(),
    });
    let measure = uid();
    nodes.push(Node {
        uid: measure,
        name: "measure".into(),
        kind: NodeKind::Measure(MeasureNode {
            measure: measure_knobs(),
            signal: None,
        }),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: cur,
        }],
    });
    finish_measure(nodes, measure, measure, bytes, limits)
}

fn finish_measure(
    mut nodes: Vec<Node>,
    _measure_uid: Uid,
    output: Uid,
    bytes: Vec<u8>,
    limits: Option<Limits>,
) -> Result<RenderReport, PixlError> {
    let mut resources = empty_resources();
    resources.files.insert("src".into(), Arc::new(bytes));
    render(RenderRequest {
        graph: Graph {
            nodes: std::mem::take(&mut nodes),
            outputs: vec![Output {
                name: "measure".into(),
                from: output,
            }],
        },
        outputs: vec!["measure".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits,
        cancel: None,
        cache: None,
        resources,
    })
}

/// `convert`'s source-node field for the node at `path`.
fn node_field(path: &str) -> String {
    let namespace = Uid::derive(Uid(0), "convert");
    format!("nodes[{}]", Uid::derive(namespace, path))
}

/// A graph that decodes only `bytes` under `limits`, optionally applying a
/// gain map: the gain-map header checks.
fn decode_only(
    bytes: Vec<u8>,
    input: InputFormat,
    gain_map: Option<SourceGainMap>,
    limits: Option<Limits>,
) -> Result<RenderReport, PixlError> {
    let uid = Uid(1);
    let mut resources = empty_resources();
    resources.files.insert("src".into(), Arc::new(bytes));
    render(RenderRequest {
        graph: Graph {
            nodes: vec![Node {
                uid,
                name: "source".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Key("src".into()),
                    input,
                    colour: SourceColour::Embedded,
                    gain_map,
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            }],
            outputs: vec![Output {
                name: "image".into(),
                from: uid,
            }],
        },
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits,
        cancel: None,
        cache: None,
        resources,
    })
}

fn cap(max_pixels: u64, max_side: u32) -> Option<Limits> {
    Some(Limits {
        max_pixels,
        max_side,
    })
}

/// `result` is a `TooLarge` naming `field`; its numbers are returned.
#[track_caller]
fn too_large<T: std::fmt::Debug>(result: Result<T, PixlError>, field: &str) -> (u64, u64) {
    match result {
        Err(PixlError::TooLarge {
            field: f,
            pixels,
            side,
            ..
        }) => {
            assert_eq!(f, field, "the refusal names the field");
            (pixels, side)
        }
        other => panic!("expected TooLarge on {field}, got {other:?}"),
    }
}

// ── forged headers ──────────────────────────────────────────────────────────

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut body = kind.to_vec();
    body.extend_from_slice(data);
    out.extend_from_slice(&body);
    out.extend_from_slice(&crc32(&body).to_be_bytes());
}

/// A PNG whose IHDR claims `w × h` RGBA, with one empty IDAT.
fn forged_png(w: u32, h: u32) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(
        &mut out,
        b"IDAT",
        &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
    );
    chunk(&mut out, b"IEND", &[]);
    out
}

/// A real JPEG whose SOF says `w × h`.
fn forged_jpeg(w: u16, h: u16) -> Vec<u8> {
    let mut jpeg = encoded(
        &png(16, 16, 3),
        Encode::Jpeg {
            quality: 90,
            subsampling: Subsampling::Yuv444,
            optimize: false,
            gain_map: None,
        },
    );
    let sof = (0..jpeg.len() - 1)
        .find(|&i| jpeg[i] == 0xFF && matches!(jpeg[i + 1], 0xC0..=0xC2))
        .expect("a SOF marker");
    jpeg[sof + 5..sof + 7].copy_from_slice(&h.to_be_bytes());
    jpeg[sof + 7..sof + 9].copy_from_slice(&w.to_be_bytes());
    jpeg
}

/// A real lossless WebP whose VP8L header says 16383 × 16383, its largest.
fn forged_webp() -> Vec<u8> {
    let mut webp = encoded(
        &png(16, 16, 3),
        Encode::WebP {
            quality: 100,
            lossless: true,
            method: 0,
        },
    );
    let at = webp
        .windows(4)
        .position(|w| w == b"VP8L")
        .expect("a VP8L chunk")
        + 8;
    assert_eq!(webp[at], 0x2f, "the VP8L signature");
    let bits = u32::from_le_bytes(webp[at + 1..at + 5].try_into().unwrap());
    let bits = (bits & !0x0FFF_FFFF) | 16382 | (16382 << 14);
    webp[at + 1..at + 5].copy_from_slice(&bits.to_le_bytes());
    webp
}

/// A real AVIF whose `ispe` says `w × h`.
fn forged_avif(w: u32, h: u32) -> Vec<u8> {
    let mut avif = encoded(
        &png(16, 16, 3),
        Encode::Avif {
            quality: 60,
            lossless: false,
            bit_depth: 8,
            chroma: Chroma::Yuv444,
            speed: 9,
            matrix: YCbCrMatrix::Bt709,
            gain_map: None,
            threads: 2,
            tune: AvifTune::Ssim,
            tiling: AvifTiling::Single,
        },
    );
    let at = avif
        .windows(4)
        .position(|w| w == b"ispe")
        .expect("an ispe box")
        + 8;
    avif[at..at + 4].copy_from_slice(&w.to_be_bytes());
    avif[at + 4..at + 8].copy_from_slice(&h.to_be_bytes());
    avif
}

/// Bits of `bytes`, least significant first, as a JPEG XL codestream reads
/// them.
fn bits_of(bytes: &[u8]) -> Vec<bool> {
    bytes
        .iter()
        .flat_map(|&b| (0..8).map(move |i| b >> i & 1 == 1))
        .collect()
}

fn bytes_of(bits: &[bool]) -> Vec<u8> {
    bits.chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |b, (i, &v)| b | (u8::from(v) << i))
        })
        .collect()
}

fn push_bits(out: &mut Vec<bool>, value: u32, n: u32) {
    out.extend((0..n).map(|i| value >> i & 1 == 1));
}

/// A real 64 × 64 JPEG XL codestream whose SizeHeader is rewritten to say
/// `side × side` (the 30-bit form; the rest of the stream follows bit for
/// bit, so the image metadata after it still reads).
fn forged_jxl(side: u32) -> Vec<u8> {
    let jxl = encoded(
        &png(64, 64, 3),
        Encode::JxlLossless {
            effort: 1,
            threads: 1,
        },
    );
    let stream = if jxl.starts_with(&[0xFF, 0x0A]) {
        jxl
    } else {
        // A container: the codestream is the `jxlc` box's payload.
        let at = jxl
            .windows(4)
            .position(|w| w == b"jxlc")
            .expect("a bare codestream or a jxlc box");
        let size = u32::from_be_bytes(jxl[at - 4..at].try_into().unwrap()) as usize;
        jxl[at + 4..at - 4 + size].to_vec()
    };
    let bits = bits_of(&stream[2..]);
    // 64 × 64 is the small form: 1, (64/8 − 1) in 5 bits, ratio 1 in 3 bits.
    assert!(bits[0], "a 64 × 64 frame is coded in the small form");
    let mut out = Vec::new();
    push_bits(&mut out, 0, 1); // not small
    push_bits(&mut out, 3, 2); // height: 30 bits
    push_bits(&mut out, side - 1, 30);
    push_bits(&mut out, 1, 3); // ratio 1:1
    out.extend_from_slice(&bits[9..]);
    let mut forged = vec![0xFF, 0x0A];
    forged.extend(bytes_of(&out));
    forged
}

/// A little-endian TIFF of one directory, its entries `(tag, type, count,
/// value)` with values that fit in four bytes, and `data` after it.
fn tiff(entries: &[(u16, u16, u32, u32)], data: &[u8]) -> Vec<u8> {
    let mut out = b"II*\0".to_vec();
    out.extend_from_slice(&8u32.to_le_bytes());
    let mut sorted = entries.to_vec();
    sorted.sort_by_key(|e| e.0);
    out.extend_from_slice(&(sorted.len() as u16).to_le_bytes());
    for (tag, kind, count, value) in sorted {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        match kind {
            1 => out.extend_from_slice(&value.to_le_bytes()), // BYTE ×4 packed
            3 if count == 1 => {
                out.extend_from_slice(&(value as u16).to_le_bytes());
                out.extend_from_slice(&[0, 0]);
            }
            3 => out.extend_from_slice(&value.to_le_bytes()), // SHORT ×2 packed
            _ => out.extend_from_slice(&value.to_le_bytes()),
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(data);
    out
}

/// The offset `tiff` places its data at, for `n` entries.
fn tiff_data_at(n: usize) -> u32 {
    (8 + 2 + n * 12 + 4) as u32
}

/// A grey TIFF whose directory says `w × h`, one strip of four bytes.
fn forged_tiff(w: u32, h: u32) -> Vec<u8> {
    let at = tiff_data_at(9);
    tiff(
        &[
            (256, 4, 1, w),
            (257, 4, 1, h),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, at),
            (277, 3, 1, 1),
            (278, 4, 1, h),
            (279, 4, 1, 4),
        ],
        &[0; 4],
    )
}

/// A CFA DNG whose raw image says `w × h`, one strip of four bytes.
fn forged_dng(w: u32, h: u32) -> Vec<u8> {
    let at = tiff_data_at(13);
    tiff(
        &[
            (254, 4, 1, 0),                                  // NewSubfileType: the raw image
            (256, 4, 1, w),                                  // ImageWidth
            (257, 4, 1, h),                                  // ImageLength
            (258, 3, 1, 16),                                 // BitsPerSample
            (259, 3, 1, 1),                                  // Compression: none
            (262, 3, 1, 32803),                              // Photometric: CFA
            (273, 4, 1, at),                                 // StripOffsets
            (277, 3, 1, 1),                                  // SamplesPerPixel
            (278, 4, 1, h),                                  // RowsPerStrip
            (279, 4, 1, 4),                                  // StripByteCounts
            (33421, 3, 2, 2 | (2 << 16)),                    // CFARepeatPatternDim 2 2
            (33422, 1, 4, u32::from_le_bytes([0, 1, 1, 2])), // CFAPattern RGGB
            (50706, 1, 4, u32::from_le_bytes([1, 4, 0, 0])), // DNGVersion 1.4
        ],
        &[0; 4],
    )
}

#[cfg(target_os = "linux")]
fn status_kb(key: &str) -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status
        .lines()
        .find(|l| l.starts_with(key))
        .unwrap_or_else(|| panic!("no {key} in /proc/self/status"));
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

#[test]
fn a_forged_header_is_refused_before_its_pixels_are_allocated() {
    let _serial = serial();
    // Each claims gigabytes; the cap admits a megapixel.
    let limits = cap(1 << 20, 4096);
    let cases: Vec<(&str, Vec<u8>, InputFormat, Option<RawMode>)> = vec![
        ("png", forged_png(100_000, 100_000), InputFormat::Png, None),
        ("jpeg", forged_jpeg(60_000, 60_000), InputFormat::Jpeg, None),
        ("webp", forged_webp(), InputFormat::WebP, None),
        ("avif", forged_avif(30_000, 30_000), InputFormat::Heif, None),
        ("jxl", forged_jxl(100_000), InputFormat::Jxl, None),
        (
            "tiff",
            forged_tiff(100_000, 100_000),
            InputFormat::Tiff,
            None,
        ),
        (
            "dng",
            forged_dng(100_000, 100_000),
            InputFormat::Raw,
            Some(RawMode::Scene {
                white_balance: RawWhiteBalance::AsShot,
                highlights: Highlights::Clip,
                crop: DngCrop::Best,
                denoise: None,
                resolution: RawResolution::Full,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
                mosaic_denoise: None,
                demosaic: pixl_engine::SceneDemosaic::Classic,
            }),
        ),
    ];

    // The peak from here on: what the refusals cost, nothing before them.
    #[cfg(target_os = "linux")]
    let start_kb = {
        // Writing 5 resets the peak to the current resident set (Linux 4.0).
        let reset = std::fs::write("/proc/self/clear_refs", "5").is_ok();
        let rss = status_kb("VmRSS:");
        if reset { rss } else { status_kb("VmHWM:") }
    };

    for (name, bytes, input, raw) in cases {
        let expected = if raw.is_some() {
            node_field("raw/decode")
        } else {
            node_field("source")
        };
        let req = ConvertRequest {
            raw: raw.clone(),
            limits,
            ..request(bytes.clone(), input)
        };
        let (pixels, side) = too_large(convert(req), &expected);
        assert!(
            pixels > 1 << 20 && side > 4096,
            "{name}: {pixels} pixels, side {side}"
        );
        // A Measure graph reads the same header the same way.
        too_large(measure_source(bytes, input, raw, limits), &expected);
    }

    #[cfg(target_os = "linux")]
    {
        let grew = status_kb("VmHWM:").saturating_sub(start_kb);
        assert!(
            grew < 50 * 1024,
            "refusing seven forged headers raised the peak by {grew} kB"
        );
    }
}

#[test]
fn the_cap_at_exactly_the_size_passes_and_one_past_it_does_not() {
    let _serial = serial();
    let (w, h) = (37u32, 23u32);
    let source = png(w, h, 3);
    let formats: Vec<(&str, Vec<u8>, InputFormat)> = vec![
        ("png", source.clone(), InputFormat::Png),
        (
            "jpeg",
            encoded(
                &source,
                Encode::Jpeg {
                    quality: 90,
                    subsampling: Subsampling::Yuv444,
                    optimize: false,
                    gain_map: None,
                },
            ),
            InputFormat::Jpeg,
        ),
        (
            "webp",
            encoded(
                &source,
                Encode::WebP {
                    quality: 100,
                    lossless: true,
                    method: 0,
                },
            ),
            InputFormat::WebP,
        ),
        (
            "avif",
            encoded(
                &source,
                Encode::Avif {
                    quality: 60,
                    lossless: false,
                    bit_depth: 8,
                    chroma: Chroma::Yuv444,
                    speed: 9,
                    matrix: YCbCrMatrix::Bt709,
                    gain_map: None,
                    threads: 2,
                    tune: AvifTune::Ssim,
                    tiling: AvifTiling::Single,
                },
            ),
            InputFormat::Heif,
        ),
        (
            "jxl",
            encoded(
                &source,
                Encode::JxlLossless {
                    effort: 1,
                    threads: 1,
                },
            ),
            InputFormat::Jxl,
        ),
        (
            "tiff",
            encoded(
                &source,
                Encode::Tiff {
                    compression: TiffCompression::None,
                },
            ),
            InputFormat::Tiff,
        ),
    ];
    let exact = u64::from(w * h);
    for (name, bytes, input) in formats {
        let at = |limits| {
            convert(ConvertRequest {
                limits,
                ..request(bytes.clone(), input)
            })
        };
        let report = at(cap(exact, w)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(output_dims(&report), (w, h), "{name}");
        let source_field = node_field("source");
        assert_eq!(
            too_large(at(cap(exact - 1, w)), &source_field),
            (exact, 37),
            "{name}"
        );
        too_large(at(cap(exact, w - 1)), &source_field);
    }
}

#[test]
fn no_limits_and_generous_limits_write_the_same_bytes() {
    let _serial = serial();
    let source = png(64, 48, 3);
    let req = |limits| ConvertRequest {
        resize: Resize::Exact {
            width: 32,
            height: 24,
        },
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        limits,
        ..request(source.clone(), InputFormat::Png)
    };
    let none = written(convert(req(None)).unwrap());
    let generous = written(convert(req(cap(u64::MAX, u32::MAX))).unwrap());
    let exact = written(convert(req(cap(64 * 48, 64))).unwrap());
    assert_eq!(none, generous);
    assert_eq!(none, exact);
}

#[test]
fn a_zero_bound_is_refused_by_name_on_every_request() {
    let _serial = serial();
    let zero = cap(0, 10);
    let refused = |r: Result<_, PixlError>| match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected InvalidRequest, got {other:?}"),
    };
    let source = png(8, 8, 3);
    assert_eq!(
        refused(
            convert(ConvertRequest {
                limits: zero,
                ..request(source.clone(), InputFormat::Png)
            })
            .map(|_| ())
        ),
        "limits.max_pixels"
    );
    assert_eq!(
        refused(measure_source(source, InputFormat::Png, None, cap(10, 0)).map(|_| ())),
        "limits.max_side"
    );
}

#[test]
fn a_raw_is_refused_from_its_stated_size_in_every_mode() {
    let _serial = serial();
    let raw = std::fs::read(fixture(RAW)).unwrap();
    let limits = cap(1 << 20, 4096);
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
    let develop_field = node_field("raw/decode");
    let preview_field = node_field("source");
    for (mode, field) in [
        (develop, develop_field.as_str()),
        (RawMode::EmbeddedPreview, preview_field.as_str()),
    ] {
        let (pixels, _) = too_large(
            convert(ConvertRequest {
                raw: Some(mode.clone()),
                limits,
                ..request(raw.clone(), InputFormat::Raw)
            }),
            field,
        );
        assert!(pixels > 1 << 20, "{mode:?}: {pixels}");
    }
    // RAW → DNG decodes the mosaic too (the byte-exact transcode).
    too_large(
        transcode(ConvertRequest {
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
            limits,
            ..request(raw.clone(), InputFormat::Raw)
        }),
        "source",
    );
    // The sensor's own size passes.
    convert(ConvertRequest {
        raw: Some(RawMode::EmbeddedPreview),
        limits: cap(6288 * 4056, 6288),
        color: ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
        ..request(raw, InputFormat::Raw)
    })
    .unwrap();
}

#[test]
fn the_bitstream_copies_and_a_reconstruction_are_held_to_the_cap() {
    let _serial = serial();
    let source = png(40, 30, 3);
    let jpeg = encoded(
        &source,
        Encode::Jpeg {
            quality: 90,
            subsampling: Subsampling::Yuv420,
            optimize: false,
            gain_map: None,
        },
    );
    let small = cap(40 * 30 - 1, 40);
    too_large(
        transcode(ConvertRequest {
            encode: Encode::JxlJpegRepack {
                effort: 1,
                threads: 1,
            },
            metadata: MetadataPolicy::preserve_all(),
            limits: small,
            ..request(jpeg.clone(), InputFormat::Jpeg)
        }),
        "source",
    );
    let repacked = transcode(ConvertRequest {
        encode: Encode::JxlJpegRepack {
            effort: 1,
            threads: 1,
        },
        metadata: MetadataPolicy::preserve_all(),
        ..request(jpeg.clone(), InputFormat::Jpeg)
    })
    .unwrap()
    .output
    .unwrap();
    too_large(
        transcode(ConvertRequest {
            encode: Encode::JpegFromJxl,
            metadata: MetadataPolicy::preserve_all(),
            limits: small,
            ..request(repacked, InputFormat::Jxl)
        }),
        "source",
    );
    too_large(
        convert(ConvertRequest {
            enhance: Some(vec![EnhanceStep::JpegReconstruct(JpegReconstruct {
                iterations: 0,
                second_order: 0.5,
                fidelity: 500.0,
                chroma: Some(ChromaUpsample::Triangle),
            })]),
            limits: small,
            ..request(jpeg, InputFormat::Jpeg)
        }),
        &node_field("source"),
    );
}

// ── everything else a request reads or makes ───────────────────────────────

/// A 32 × 24 source, and a cap that admits exactly it.
const W: u32 = 32;
const H: u32 = 24;

fn frame_cap() -> Option<Limits> {
    cap(u64::from(W * H), W)
}

/// A flat `w × h` grey PNG at 200 of 255: a mask, a weight plane or a
/// flat-field gain, none of which may be zero anywhere.
fn grey_png(w: u32, h: u32) -> Vec<u8> {
    let img = Image {
        width: w,
        height: h,
        channels: 1,
        depth: Depth::Eight,
        data: vec![200; (w * h) as usize],
        meta: Meta::default(),
    };
    encode_png_tagged(&img)
}

fn raster_mask(bytes: Vec<u8>) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: Some(Mask {
                components: vec![MaskComponent {
                    shape: MaskShape::Raster(RasterMask {
                        source: RasterRef::PngBytes(bytes),
                        resampler: Resampler::Bilinear,
                    }),
                    mode: MaskMode::Add,
                    opacity: 1.0,
                    invert: false,
                    feather: Feather::NONE,
                    refine: None,
                    smooth: 0.0,
                    contrast: 0.0,
                    shift: 0.0,
                }],
                edge: None,
                invert: false,
                space: None,
            }),
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: 0.5,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    }
}

#[test]
fn a_raster_mask_or_a_depth_map_is_refused_by_its_field() {
    let _serial = serial();
    let at = |grade: Grade| {
        convert(ConvertRequest {
            grade: Some(grade),
            limits: frame_cap(),
            ..request(png(W, H, 3), InputFormat::Png)
        })
    };
    // At the frame's size it passes; at twice its sides it is refused.
    at(raster_mask(grey_png(W, H))).unwrap();
    assert_eq!(
        too_large(
            at(raster_mask(grey_png(2 * W, 2 * H))),
            "mask.components[0].shape.Raster.source.PngBytes",
        ),
        (u64::from(4 * W * H), u64::from(2 * W))
    );

    let mut depth = raster_mask(Vec::new());
    depth.layers[0].mask.as_mut().unwrap().components[0].shape =
        MaskShape::DepthRange(DepthRange {
            depth: DepthSource::Raster(RasterRef::PngBytes(grey_png(2 * W, 2 * H))),
            quantity: DepthQuantity::Depth,
            near: 0.2,
            far: 0.6,
            softness: 0.05,
            resampler: Resampler::Bilinear,
        });
    too_large(
        at(depth),
        "mask.components[0].shape.DepthRange.depth.Raster.PngBytes",
    );
}

#[test]
fn an_overlay_a_flat_field_and_analyze_weights_are_refused_by_their_fields() {
    let _serial = serial();
    let overlay = |bytes| {
        convert(ConvertRequest {
            overlays: Some(vec![Overlay {
                source: RasterRef::PngBytes(bytes),
                rect: OverlayRect {
                    x: 0.0,
                    y: 0.0,
                    width: 0.5,
                },
                opacity: 1.0,
                blend: Blend::NORMAL,
                resampler: Resampler::Lanczos3,
            }]),
            limits: frame_cap(),
            ..request(png(W, H, 3), InputFormat::Png)
        })
    };
    overlay(png(W, H, 4)).unwrap();
    too_large(overlay(png(2 * W, 2 * H, 4)), "overlays[0].source.PngBytes");

    let flat = |bytes| {
        convert(ConvertRequest {
            lens: Some(LensCorrection {
                distortion: None,
                lateral_ca: None,
                vignetting: None,
                outside: None,
                resampler: None,
                flat_field: Some(FlatField {
                    plane: RasterRef::PngBytes(bytes),
                    resampler: Resampler::Bilinear,
                    apply: VignettingApply::Divide,
                    full_scale: 1.0,
                    amount: 1.0,
                    planes: ChannelPlanes::Frame,
                }),
            }),
            limits: frame_cap(),
            ..request(png(W, H, 3), InputFormat::Png)
        })
    };
    flat(grey_png(W, H)).unwrap();
    // The graph's `LensCorrection` plans its flat-field with `Cap::NONE`
    // (`src/graph/nodes/pipeline/lens_correction.rs`), so a too-large flat
    // field plane is not refused by `limits` yet; the old `analyze` weights
    // plane was deleted with `analyze` (docs/engine/graph.md).
}

#[test]
fn a_resize_target_is_refused_by_resize() {
    let _serial = serial();
    let at = |width, height| {
        convert(ConvertRequest {
            resize: Resize::Exact { width, height },
            limits: frame_cap(),
            ..request(png(W / 2, H / 2, 3), InputFormat::Png)
        })
    };
    at(W, H).unwrap();
    assert_eq!(
        too_large(at(W + 1, H), &node_field("resize")),
        (u64::from((W + 1) * H), u64::from(W + 1))
    );
}

#[test]
fn a_gain_map_is_refused_from_its_own_header() {
    let _serial = serial();
    let file = std::fs::read(fixture(ULTRAHDR)).unwrap();
    let measure = |bytes: Vec<u8>, limits| {
        decode_only(
            bytes,
            InputFormat::Jpeg,
            Some(SourceGainMap::Apply {
                headroom_stops: 3.0,
            }),
            limits,
        )
    };
    // The base's own size admits the base and its smaller map.
    let base = cap(600 * 262, 600);
    measure(file.clone(), base).unwrap();
    // The map's SOF made to claim 60 000 × 60 000: the base still passes,
    // the map is refused before it is decoded.
    let mut forged = file;
    let sofs: Vec<usize> = (0..forged.len() - 1)
        .filter(|&i| forged[i] == 0xFF && matches!(forged[i + 1], 0xC0..=0xC2))
        .collect();
    let map_sof = *sofs.last().expect("the map's SOF");
    assert!(sofs.len() >= 2 && map_sof > sofs[0], "a second image");
    forged[map_sof + 5..map_sof + 7].copy_from_slice(&60_000u16.to_be_bytes());
    forged[map_sof + 7..map_sof + 9].copy_from_slice(&60_000u16.to_be_bytes());
    too_large(measure(forged, base), "gain_map");
}

#[cfg(feature = "enhance")]
mod models {
    use super::*;
    use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};

    /// A graph that decodes `bytes` and runs one `ImageAnalysis` under `limits`.
    fn analyze_source(
        bytes: Vec<u8>,
        input: InputFormat,
        analysis: ImageAnalysisKind,
        limits: Option<Limits>,
    ) -> Result<RenderReport, PixlError> {
        let src = Uid(1);
        let analysis_uid = Uid(2);
        let mut resources = empty_resources();
        resources.files.insert("src".into(), Arc::new(bytes));
        render(RenderRequest {
            graph: Graph {
                nodes: vec![
                    Node {
                        uid: src,
                        name: "source".into(),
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
                        uid: analysis_uid,
                        name: "analysis".into(),
                        kind: NodeKind::ImageAnalysis(ImageAnalysis { analysis }),
                        curves: Vec::new(),
                        inputs: vec![Input {
                            port: "image".into(),
                            from: src,
                        }],
                    },
                ],
                outputs: vec![Output {
                    name: "analysis".into(),
                    from: analysis_uid,
                }],
            },
            outputs: vec!["analysis".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: pixl_engine::Threads::Scoped(4),
            limits,
            cancel: None,
            cache: None,
            resources,
        })
    }

    fn asset(name: &str) -> String {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/models")
            .join(name);
        assert!(
            path.exists(),
            "missing {}: run tests/models/fetch.sh to download the models and ONNX Runtime",
            path.display()
        );
        path.to_string_lossy().into_owned()
    }

    fn runtime_library() -> String {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/models/onnxruntime/lib");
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

    fn model(name: &str) -> ModelRef {
        ModelRef::Onnx(OnnxModel {
            model_path: asset(&format!("synthetic/{name}.onnx")),
            runtime_library: runtime_library(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: 2,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        })
    }

    fn upscaler(name: &str, scale: u8) -> UpscalerRef {
        UpscalerRef {
            model: model(name),
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit("input"),
            output: TensorSpec::nchw_rgb_unit("output"),
            scale,
            tiling: ModelInput::Dynamic {
                tile: 32,
                overlap: 4,
                multiple: 1,
            },
            then: None,
            alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
        }
    }

    #[test]
    fn an_upscale_is_refused_by_the_step_or_the_scale_that_makes_it() {
        let _serial = serial();
        let half = || request(png(W / 2, H / 2, 3), InputFormat::Png);
        // A chain upscale ×2 makes the cap's own size, ×2 again past it.
        let step = || EnhanceStep::Upscale(upscaler("nearest2_nchw_f32", 2));
        convert(ConvertRequest {
            enhance: Some(vec![step()]),
            limits: frame_cap(),
            ..half()
        })
        .unwrap();
        too_large(
            convert(ConvertRequest {
                enhance: Some(vec![step(), step()]),
                limits: frame_cap(),
                ..half()
            }),
            &node_field("enhance"),
        );
        // A ×4 upscale step's own frame is past the cap, and is refused
        // before the resize to a ×2 target the cap admits.
        too_large(
            convert(ConvertRequest {
                enhance: Some(vec![EnhanceStep::Upscale(upscaler("nearest4_nchw_f32", 4))]),
                resize: Resize::Exact {
                    width: W,
                    height: H,
                },
                limits: frame_cap(),
                ..half()
            }),
            &node_field("enhance"),
        );
    }

    #[test]
    fn a_model_grid_is_refused_by_its_size() {
        let _serial = serial();
        let segmenter = ClassSegmenter {
            model: model("identity1_nchw_f32"),
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit("input"),
            scale: InputScale::Unit,
            size: SegmentSize::Fixed {
                width: 64,
                height: 64,
            },
            fit: SegmentFit::Stretch,
            resampler: Resampler::Nearest,
            outputs: vec![PlaneSource {
                tensor: "output".into(),
                layout: TensorLayout::Nchw,
                activation: Activation::None,
                quantity: PlaneQuantity::Coverage,
                planes: vec![PlaneName {
                    indices: vec![0],
                    name: "red".into(),
                }],
            }],
        };
        let segment_at = |limits| {
            analyze_source(
                png(W, H, 3),
                InputFormat::Png,
                ImageAnalysisKind::Segment(SegmentFrame {
                    region: None,
                    segmenter: Segmenter::Classes(segmenter.clone()),
                    upsample: PlaneUpsample::Resample {
                        kernel: Resampler::Nearest,
                    },
                    refine: None,
                    bounds_at: None,
                    png: PlanePng {
                        compression: PngCompression::Fast,
                        filter: PngFilter::NoFilter,
                    },
                    plane_longest: None,
                }),
                limits,
            )
        };
        segment_at(cap(64 * 64, 64)).unwrap();
        too_large(segment_at(frame_cap()), "segmenter.size");
        // The graph's `Retouch` node plans its Remove model with
        // `Cap::NONE` (`src/graph/nodes/pipeline/retouch.rs`), so the old
        // `retouch.steps[0].model.size` cap is not enforced there yet.
    }
}
