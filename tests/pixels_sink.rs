//! `Encode::Pixels`: raw samples for a display surface, and their colour
//! description in the report instead of a container.
//!
//! Every sample layout is compared with what the same request writes into a
//! real container (PNG for the integers, a float TIFF for the floats), and
//! the description in `ConvertReport::pixels` with what that container
//! carries.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::encode_file::{
    EncodeFile, LinearSpace, OutputSignal, SdrSignal, SdrSpace,
};
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::*;
use pixl_engine::*;
use png as png_crate;
use std::path::PathBuf;

// ── Graph-era helpers ─────────────────────────────────────────────────────────

fn report_bytes(report: ConvertGraphReport) -> Vec<u8> {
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

fn detail_dims(detail: &str) -> (u32, u32, u8) {
    let sizes = detail.split_whitespace().nth(1).expect("dimensions");
    let mut parts = sizes.split('×');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

fn empty_resources() -> Resources {
    Resources {
        stills: Default::default(),
        plugins: Default::default(),
        frame_sources: Default::default(),
        audio_sources: Default::default(),
        files: Default::default(),
        model_sessions: Vec::new(),
        fonts: Default::default(),
        gpu_frames: Default::default(),
        meshes: Default::default(),
        pixels: Default::default(),
    }
}

fn render_one(graph: Graph, outputs: Vec<String>, resources: Resources) -> RenderReport {
    render(RenderRequest {
        graph,
        outputs,
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: graph::Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .unwrap()
}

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
    let mut resources = empty_resources();
    resources
        .files
        .insert("src".to_string(), std::sync::Arc::new(bytes.to_vec()));
    let report = render_one(graph, vec!["meta".into()], resources);
    match &report.outputs[0].1 {
        Value::Measurement(m) => m.downcast_ref::<Meta>().unwrap().clone(),
        other => panic!("expected Meta, got {other:?}"),
    }
}

/// Decode through the graph to encoded samples in the source's own space.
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
    let mut resources = empty_resources();
    resources
        .files
        .insert("src".to_string(), std::sync::Arc::new(bytes.to_vec()));
    let report = render_one(graph, vec!["file".into()], resources);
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

/// Write a PNG with exact encoded samples and `icc` (no colour conversion).
fn make_png(w: u32, h: u32, channels: u8, depth: Depth, native: &[u8], icc: &[u8]) -> Vec<u8> {
    let color_type = match channels {
        1 => png_crate::ColorType::Grayscale,
        2 => png_crate::ColorType::GrayscaleAlpha,
        3 => png_crate::ColorType::Rgb,
        4 => png_crate::ColorType::Rgba,
        n => panic!("channels {n}"),
    };
    let mut info = png_crate::Info::default();
    info.width = w;
    info.height = h;
    info.color_type = color_type;
    info.bit_depth = match depth {
        Depth::Eight => png_crate::BitDepth::Eight,
        _ => png_crate::BitDepth::Sixteen,
    };
    info.icc_profile = Some(std::borrow::Cow::Owned(icc.to_vec()));
    let mut data = native.to_vec();
    if depth == Depth::Sixteen && cfg!(target_endian = "little") {
        for pair in data.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    let mut out = Vec::new();
    {
        let mut enc = png_crate::Encoder::with_info(&mut out, info).unwrap();
        enc.set_compression(png_crate::Compression::Fast);
        enc.set_filter(png_crate::Filter::NoFilter);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&data).unwrap();
        writer.finish().unwrap();
    }
    out
}

/// PIXL's ICC profile for a stated space, extracted from a 1×1 graph-authored PNG.
fn pixl_icc(space: ColorSpaceRef, channels: u8) -> Vec<u8> {
    let px_uid = Uid(1);
    let enc_uid = Uid(2);
    let samples = match channels {
        1 => PixelSamples::U8(vec![128]),
        _ => PixelSamples::U8(vec![128, 128, 128]),
    };
    let graph = Graph {
        nodes: vec![
            Node {
                uid: px_uid,
                name: "px".into(),
                kind: NodeKind::PixelSource(PixelSource {
                    key: "px".into(),
                    colour: PixelColour::Space { space },
                    range: SignalRange::Full,
                    alpha: PixelAlpha::None,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: enc_uid,
                name: "enc".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Png {
                        compression: PngCompression::Fast,
                        filter: PngFilter::NoFilter,
                    },
                    signal: OutputSignal::Sdr(SdrSignal {
                        space: match channels {
                            1 => SdrSpace::GenericGray22,
                            _ => SdrSpace::Srgb,
                        },
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    }),
                    depth: Depth::Eight,
                    dither: Dither::None,
                    alpha: false,
                    metadata: MetadataPolicy {
                        exif: false,
                        icc: true,
                        xmp: false,
                        iptc: false,
                    },
                    reset_exif_orientation: false,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: px_uid,
                }],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: enc_uid,
        }],
    };
    let mut resources = empty_resources();
    resources.pixels.insert(
        "px".into(),
        std::sync::Arc::new(CallerPixels {
            width: 1,
            height: 1,
            channels,
            samples,
        }),
    );
    let report = render_one(graph, vec!["file".into()], resources);
    let bytes = match &report.outputs[0].1 {
        Value::Encoded(b) => b.clone(),
        other => panic!("expected encoded bytes, got {other:?}"),
    };
    meta_of(InputFormat::Png, &bytes)
        .icc
        .expect("graph egress writes a profile")
}

/// PIXL's linear PixlRGB profile, extracted from a graph-authored float TIFF.
fn linear_pixlrgb_icc() -> Vec<u8> {
    let px_uid = Uid(1);
    let enc_uid = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: px_uid,
                name: "px".into(),
                kind: NodeKind::PixelSource(PixelSource {
                    key: "px".into(),
                    colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
                    range: SignalRange::Full,
                    alpha: PixelAlpha::None,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: enc_uid,
                name: "enc".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Tiff {
                        compression: TiffCompression::None,
                    },
                    signal: OutputSignal::Linear {
                        space: LinearSpace::PixlRgb,
                    },
                    depth: Depth::F32,
                    dither: Dither::None,
                    alpha: false,
                    metadata: MetadataPolicy {
                        exif: false,
                        icc: true,
                        xmp: false,
                        iptc: false,
                    },
                    reset_exif_orientation: false,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: px_uid,
                }],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: enc_uid,
        }],
    };
    let mut resources = empty_resources();
    resources.pixels.insert(
        "px".into(),
        std::sync::Arc::new(CallerPixels {
            width: 1,
            height: 1,
            channels: 3,
            samples: PixelSamples::F32(vec![0.5, 0.5, 0.5]),
        }),
    );
    let report = render_one(graph, vec!["file".into()], resources);
    let bytes = match &report.outputs[0].1 {
        Value::Encoded(b) => b.clone(),
        other => panic!("expected encoded bytes, got {other:?}"),
    };
    meta_of(InputFormat::Tiff, &bytes)
        .icc
        .expect("linear egress writes a profile")
}

/// A float TIFF carrying `values` (RGB f32, native order) and PIXL's linear
/// PixlRGB profile.
fn write_float_tiff(w: u32, h: u32, values: &[f32]) -> Vec<u8> {
    use tiff::encoder::TiffEncoder;
    use tiff::tags::Tag;
    let icc = linear_pixlrgb_icc();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut out = std::io::Cursor::new(Vec::new());
    let mut tiff = TiffEncoder::new(&mut out).unwrap();
    let mut dir = tiff.image_directory().unwrap();
    let offset = dir.write_data(bytes.as_slice()).unwrap();
    dir.write_tag(Tag::ImageWidth, w).unwrap();
    dir.write_tag(Tag::ImageLength, h).unwrap();
    dir.write_tag(Tag::BitsPerSample, vec![32u16; 3].as_slice())
        .unwrap();
    dir.write_tag(Tag::Compression, 1u16).unwrap();
    dir.write_tag(Tag::PhotometricInterpretation, 2u16).unwrap();
    dir.write_tag(Tag::StripOffsets, [offset as u32].as_slice())
        .unwrap();
    dir.write_tag(Tag::SamplesPerPixel, 3u16).unwrap();
    dir.write_tag(Tag::RowsPerStrip, h).unwrap();
    dir.write_tag(Tag::StripByteCounts, [bytes.len() as u32].as_slice())
        .unwrap();
    dir.write_tag(Tag::PlanarConfiguration, 1u16).unwrap();
    dir.write_tag(Tag::SampleFormat, vec![3u16; 3].as_slice())
        .unwrap();
    let entry = dir
        .write_entry_bytes(tiff::tags::Type::UNDEFINED, &icc)
        .unwrap();
    dir.extend_from(&tiff::Directory::from_iter([(
        Tag::from_u16_exhaustive(34675),
        entry,
    )]));
    dir.finish().unwrap();
    out.into_inner()
}

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000, Display P3 ICC
const PQ: &str = "pq_test.heic"; // 1200x523 10-bit BT.2020 PQ

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn request(input: InputFormat, source: Source, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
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

fn png() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn pixels(sample: PixelSample) -> Encode {
    Encode::Pixels { sample }
}

fn depth(d: Depth) -> PixelSpec {
    PixelSpec {
        depth: Some(d),
        channels: None,
    }
}

/// The JPEG, a tenth of its size, as the sink receives it.
fn jpeg(encode: Encode, pixel: PixelSpec) -> ConvertGraphReport {
    convert(ConvertRequest {
        resize: Resize::Scale { factor: 0.1 },
        pixel,
        ..request(InputFormat::Jpeg, Source::Path(fixture(JPEG)), encode)
    })
    .unwrap()
}

#[test]
fn integer_samples_are_what_a_png_of_the_same_request_holds() {
    for (d, sample) in [
        (Depth::Eight, PixelSample::U8),
        (Depth::Sixteen, PixelSample::U16),
    ] {
        let png_report = jpeg(png(), depth(d));
        let raw = jpeg(pixels(sample), depth(d));
        let raw_detail = encode_detail(&raw).to_string();
        let decoded = decode_any(InputFormat::Png, &report_bytes(png_report)).unwrap();
        let raw_bytes = report_bytes(raw);
        let want: Vec<u8> = match d {
            Depth::Eight => decoded.data.clone(),
            _ => decoded
                .as_u16()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        };
        assert_eq!(raw_bytes, want, "{sample:?}: the samples are the PNG's");
        // The `EncodeFile` detail reports the output's geometry and depth;
        // `Encode::Pixels` carries no container metadata.
        assert_eq!(detail_dims(&raw_detail), (decoded.width, decoded.height, 3));
        assert!(raw_detail.starts_with("pixels "));
        let bytes_per_sample = if d == Depth::Eight { 1 } else { 2 };
        let row_bytes = u64::from(decoded.width) * 3 * bytes_per_sample;
        assert_eq!(
            raw_bytes.len() as u64,
            row_bytes * u64::from(decoded.height)
        );
        // The description is exactly what the PNG carries: the JPEG's profile.
        assert_eq!(
            decoded.meta.icc,
            meta_of(InputFormat::Jpeg, &std::fs::read(fixture(JPEG)).unwrap()).icc
        );
        assert!(decoded.meta.icc.is_some());
    }
}

/// A float TIFF with values an integer could not hold.
fn float_tiff() -> (Vec<u8>, Vec<f32>) {
    let values: Vec<f32> = (0..32 * 16 * 3).map(|i| i as f32 / 300.0 - 0.5).collect();
    let bytes = write_float_tiff(32, 16, &values);
    (bytes, values)
}

#[test]
fn float_samples_are_the_frame_as_it_stands_and_f16_rounds_it() {
    let (tiff, values) = float_tiff();
    let f32s = convert(request(
        InputFormat::Tiff,
        Source::Bytes(tiff.clone()),
        pixels(PixelSample::F32),
    ))
    .unwrap();
    let f32_detail = encode_detail(&f32s).to_string();
    let f32_bytes = report_bytes(f32s);
    let got: Vec<f32> = f32_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(got, values, "f32 is the frame, unbounded");
    assert_eq!(detail_dims(&f32_detail), (32, 16, 3));
    assert_eq!(f32_bytes.len(), 32 * 16 * 3 * 4);

    let f16s = convert(request(
        InputFormat::Tiff,
        Source::Bytes(tiff),
        pixels(PixelSample::F16),
    ))
    .unwrap();
    let f16_detail = encode_detail(&f16s).to_string();
    let f16_bytes = report_bytes(f16s);
    let halves: Vec<u8> = values
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    assert_eq!(f16_bytes, halves);
    assert_eq!(detail_dims(&f16_detail), (32, 16, 3));
    assert_eq!(f16_bytes.len(), 32 * 16 * 3 * 2);
}

/// A 32-bit float JPEG XL keeps every bit of the frame, negatives and values
/// above 1 included.
#[test]
fn lossless_jxl_holds_floats_bit_for_bit() {
    let (tiff, values) = float_tiff();
    let jxl = report_bytes(
        convert(ConvertRequest {
            pixel: depth(Depth::F32),
            ..request(
                InputFormat::Tiff,
                Source::Bytes(tiff),
                Encode::JxlLossless {
                    effort: 3,
                    threads: 1,
                },
            )
        })
        .unwrap(),
    );
    let back = report_bytes(
        convert(request(
            InputFormat::Jxl,
            Source::Bytes(jxl),
            pixels(PixelSample::F32),
        ))
        .unwrap(),
    );
    let want: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(back, want);
}

/// With the profile stripped a JPEG XL can only say sRGB, so other samples
/// are refused; sRGB ones are written.
#[test]
fn a_stripped_jpeg_xl_is_refused_unless_the_samples_are_srgb() {
    let stripped = |space: ColorSpaceRef| {
        let native: Vec<u8> = (0..4 * 4 * 3).map(|i| i as u8 * 5).collect();
        let srgb = make_png(
            4,
            4,
            3,
            Depth::Eight,
            &native,
            &pixl_icc(ColorSpaceRef::Srgb, 3),
        );
        let tagged = convert(ConvertRequest {
            color: ColorPolicy::Assign { to: space },
            ..request(
                InputFormat::Png,
                Source::Bytes(srgb),
                Encode::Png {
                    compression: PngCompression::Fast,
                    filter: PngFilter::NoFilter,
                },
            )
        })
        .unwrap();
        let Written::Bytes(tagged) = tagged.written else {
            panic!("a bytes sink returns bytes");
        };
        convert(ConvertRequest {
            metadata: MetadataPolicy::strip_all(),
            ..request(
                InputFormat::Png,
                Source::Bytes(tagged),
                Encode::JxlLossless {
                    effort: 3,
                    threads: 1,
                },
            )
        })
    };
    stripped(ColorSpaceRef::Srgb).unwrap();
    let e = stripped(ColorSpaceRef::DisplayP3).unwrap_err();
    assert!(
        matches!(&e, PixlError::InvalidRequest { field, .. } if field.ends_with("metadata.icc")),
        "{e:?}"
    );
}

#[test]
fn pq_samples_state_their_code_points_and_light_level() {
    let hdr = Some(HdrWorking {
        reference_white_nits: 203.0,
        peak_nits: 1000.0,
        limit: HdrLimit::Clip,
    });
    let grade = Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: 0.5,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    });
    let report = convert(ConvertRequest {
        hdr,
        grade,
        pixel: depth(Depth::F32),
        ..request(
            InputFormat::Heif,
            Source::Path(fixture(PQ)),
            pixels(PixelSample::F32),
        )
    })
    .unwrap();
    let source_meta = meta_of(InputFormat::Heif, &std::fs::read(fixture(PQ)).unwrap());
    // PQ has no ICC profile: the code points are its only description.
    assert_eq!(source_meta.icc, None);
    assert_eq!(
        source_meta.cicp.map(|c| (c.primaries, c.transfer)),
        Some((9, 16))
    );
    assert_eq!(detail_dims(encode_detail(&report)), (1200, 523, 3));
    // The PQ signal itself, as floats.
    let out_bytes = report_bytes(report);
    let signal: Vec<f32> = out_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!(signal.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(
        signal.iter().any(|&v| v > 0.6),
        "a highlight above 1000 cd/m²'s neighbourhood"
    );
}

#[test]
fn pixels_is_refused_by_name() {
    let field_of = |r: Result<ConvertGraphReport, PixlError>| match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected InvalidRequest, got {other:?}"),
    };
    let base = || ConvertRequest {
        resize: Resize::Scale { factor: 0.1 },
        pixel: depth(Depth::Eight),
        ..request(
            InputFormat::Jpeg,
            Source::Path(fixture(JPEG)),
            pixels(PixelSample::U8),
        )
    };
    // A file would outlive its description.
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).unwrap();
    assert_eq!(
        field_of(convert(ConvertRequest {
            sink: Sink::Path(dir.join("pixels.raw").to_string_lossy().into_owned()),
            ..base()
        })),
        "sink"
    );
    // The report is the only description; it must be kept.
    assert_eq!(
        field_of(convert(ConvertRequest {
            metadata: MetadataPolicy::strip_all(),
            ..base()
        })),
        "metadata.icc"
    );
    // A stated depth that is not the sample's.
    assert_eq!(
        field_of(convert(ConvertRequest {
            pixel: depth(Depth::Sixteen),
            ..base()
        })),
        "encode.sample"
    );
    // The source's own depth that is not the sample's, known only at run time.
    let got = field_of(convert(ConvertRequest {
        pixel: PixelSpec::keep(),
        encode: pixels(PixelSample::F16),
        ..base()
    }));
    assert!(
        got.starts_with("nodes[") && got.ends_with(".encode.sample"),
        "{got}"
    );
}

/// Playroom's E47 (a) and (c): `JxlLossless` writes a grey 8-bit and an
/// RGBA 16-bit picture as `pixel` states them (channels 1 and 4), and
/// `Encode::Pixels` reads each back as raw samples, bit for bit: the grey
/// plane as it was, the RGBA with its alpha straight (a transparent pixel
/// keeps its colour) and no colour conversion under `Preserve`.
#[test]
fn lossless_jxl_holds_grey_8_and_rgba_16_and_pixels_reads_them_back_exactly() {
    let (w, h) = (37u32, 23u32);
    let grey: Vec<u8> = (0..w * h).map(|i| (i * 7 % 256) as u8).collect();
    let rgba: Vec<u16> = (0..w * h)
        .flat_map(|i| {
            let alpha = if i % 5 == 0 {
                0
            } else {
                (i * 977 % 65536) as u16
            };
            [
                (i * 1031 % 65536) as u16,
                (i * 53 % 65536) as u16,
                65535 - (i * 211 % 65536) as u16,
                alpha,
            ]
        })
        .collect();
    let grey_icc = pixl_icc(ColorSpaceRef::GenericGray22, 1);
    let srgb_icc = pixl_icc(ColorSpaceRef::Srgb, 3);
    let cases = [
        (1u8, Depth::Eight, PixelSample::U8, grey.clone(), grey_icc),
        (
            4,
            Depth::Sixteen,
            PixelSample::U16,
            rgba.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            srgb_icc.clone(),
        ),
    ];
    for (channels, d, sample, native, icc) in cases {
        let source = make_png(w, h, channels, d, &native, &icc);
        // (a) The picture as JxlLossless, with the layout stated.
        let jxl_report = convert(ConvertRequest {
            pixel: PixelSpec {
                depth: Some(d),
                channels: Some(channels),
            },
            ..request(
                InputFormat::Png,
                Source::Bytes(source),
                Encode::JxlLossless {
                    effort: 3,
                    threads: 1,
                },
            )
        })
        .unwrap();
        assert_eq!(detail_dims(encode_detail(&jxl_report)), (w, h, channels));
        let jxl = report_bytes(jxl_report);
        let read = decode_any(InputFormat::Jxl, &jxl).unwrap();
        assert_eq!(
            (read.channels, read.depth),
            (channels, d),
            "the JPEG XL holds the stated layout"
        );
        assert_eq!(read.data, native, "{channels} channels: lossless");
        // (c) The JPEG XL back to raw samples.
        let raw = convert(request(
            InputFormat::Jxl,
            Source::Bytes(jxl),
            pixels(sample),
        ))
        .unwrap();
        let raw_detail = encode_detail(&raw).to_string();
        let raw_bytes = report_bytes(raw);
        let little: Vec<u8> = match d {
            Depth::Eight => native.clone(),
            _ => native
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|c| u16::from_ne_bytes([c[0], c[1]]).to_le_bytes())
                .collect(),
        };
        assert_eq!(
            raw_bytes, little,
            "{channels} channels: the samples, little-endian, straight alpha"
        );
        assert_eq!(detail_dims(&raw_detail), (w, h, channels));
        let bytes_per_sample = if d == Depth::Eight { 1 } else { 2 };
        assert_eq!(
            raw_bytes.len() as u64,
            u64::from(w) * u64::from(h) * u64::from(channels) * bytes_per_sample
        );
    }

    // A layout stated away from the source's: RGB 16-bit made RGBA (an
    // opaque alpha added) is accepted; reducing colour channels to grey is
    // refused by the graph by field.
    let rgb_native: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    let source = make_png(w, h, 3, Depth::Sixteen, &rgb_native, &srgb_icc);
    let report = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(4),
        },
        ..request(
            InputFormat::Png,
            Source::Bytes(source.clone()),
            Encode::JxlLossless {
                effort: 3,
                threads: 1,
            },
        )
    })
    .unwrap();
    let jxl = report_bytes(report);
    let read = decode_any(InputFormat::Jxl, &jxl).unwrap();
    assert_eq!((read.channels, read.depth), (4, Depth::Sixteen));
    let samples = read.as_u16();
    assert!(
        samples.as_chunks::<4>().0.iter().all(|p| p[3] == 65535),
        "an added alpha is opaque"
    );
    assert!(
        samples
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba.as_chunks::<4>().0)
            .all(|(a, b)| a[..3] == b[..3]),
        "the colour is the source's"
    );
    let refused = convert(ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(1),
        },
        ..request(
            InputFormat::Png,
            Source::Bytes(source),
            Encode::JxlLossless {
                effort: 3,
                threads: 1,
            },
        )
    })
    .unwrap_err();
    assert!(
        matches!(refused, PixlError::InvalidRequest { ref field, .. } if field == "pixel.channels"),
        "{refused:?}"
    );
}
