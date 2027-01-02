//! `Measure`: the render's own numbers, and the same numbers measured on the
//! written PNG.
//!
//! At `Working` the conversion's `Measure` node measures the float working
//! buffer just before the egress, in linear light; at `Output` the values that
//! go to the encoder, in the output's signal. Every number is the same
//! whatever the thread count, and every knob is refused by name under
//! `measure.…`.
//!
//! The sources are crops of the photograph in `tests/images/` written as
//! PNGs into the scratch directory, and the PQ fixture. A missing fixture
//! fails the test — it never silently skips.

use pixl_engine::graph::Placement;
use pixl_engine::graph::nodes::comp::luma_to_plane::LumaToPlane;
use pixl_engine::graph::nodes::multi::align_translation::AlignTranslation;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::measure::Measure as MeasureNode;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000, bare trees under a bright sky, behind a meadow
const PQ: &str = "pq_test.heic"; // sfsfs.png in PQ, SDR white at 203 cd/m²

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the measure tests run against real images, not synthetic ones",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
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

/// Encode a PNG tagged sRGB with cICP, the way `convert` reads a synthetic
/// source without guessing.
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
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

fn decode_jpeg_bytes(bytes: &[u8]) -> Image {
    let decoded = turbojpeg::decompress(bytes, turbojpeg::PixelFormat::RGB)
        .unwrap_or_else(|e| panic!("cannot decode jpeg: {e}"));
    let row = decoded.width * 3;
    let mut data = Vec::with_capacity(row * decoded.height);
    for y in 0..decoded.height {
        let start = y * decoded.pitch;
        data.extend_from_slice(&decoded.pixels[start..start + row]);
    }
    Image {
        width: decoded.width as u32,
        height: decoded.height as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    }
}

/// A 1200×800 crop of the photograph as an 8-bit RGBA PNG, with a
/// transparent band down its left side and a half-transparent one beside
/// it, so the alpha rules have something to do. Tagged sRGB with cICP.
fn scene_png() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = fixture(JPEG);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
        let photo = decode_jpeg_bytes(&bytes);
        let (x0, y0, w, h) = (1900u32, 1000u32, 1200u32, 800u32);
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                let i = ((y * photo.width + x) * 3) as usize;
                data.extend_from_slice(&photo.data[i..i + 3]);
                data.push(match x - x0 {
                    0..100 => 0,
                    100..200 => 128,
                    _ => 255,
                });
            }
        }
        let img = Image {
            width: w,
            height: h,
            channels: 4,
            depth: Depth::Eight,
            data,
            meta: Meta::default(),
        };
        let bytes = encode_png_tagged(&img);
        let out = scratch("measure_scene.png");
        std::fs::write(&out, bytes).expect("write the scene crop");
        out
    })
}

fn request(source: &str, sink: &str) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Path(sink.to_string()),
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Preserve,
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

fn measure(at: MeasureAt, domain: AnalysisDomain) -> Measure {
    Measure {
        at,
        domain,
        bins: 256,
        percentiles: vec![0.1, 1.0, 50.0, 99.0, 99.9],
        clip_low: 1.0 / 255.0,
        clip_high: 254.0 / 255.0,
        hue_bins: 36,
        stride: 1,
        transparent: TransparentPixels::Exclude,
        noise: true,
        scopes: None,
    }
}

fn working(domain: AnalysisDomain) -> Measure {
    Measure {
        at: MeasureAt::Working,
        ..measure(MeasureAt::Working, domain)
    }
}

fn bare_error(e: PixlError) -> PixlError {
    match e {
        PixlError::InvalidRequest { field, detail } => {
            let field = field
                .strip_prefix("nodes[")
                .and_then(|rest| rest.find("].").map(|i| rest[i + 2..].to_string()))
                .unwrap_or(field);
            PixlError::InvalidRequest { field, detail }
        }
        other => other,
    }
}

/// `Measure` over a decoded file or bytes, with the file's stated colour (or
/// sRGB for an untagged file, as the old `analyze` assumed).
fn measure_source(
    source: Source,
    input: InputFormat,
    m: &Measure,
    threads: u32,
) -> Result<ImageStats, PixlError> {
    let info = probe(source.clone())?;
    let mut resources = Resources::empty();
    let file = match source {
        Source::Path(p) => FileSource::Path(p),
        Source::Bytes(bytes) => {
            resources.files.insert("src".into(), Arc::new(bytes));
            FileSource::Key("src".into())
        }
    };
    let colour = if info.has_icc || info.has_cicp {
        SourceColour::Embedded
    } else {
        SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        }
    };
    let decode = Uid(1);
    let measure = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: decode,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: file,
                    input,
                    colour,
                    gain_map: None,
                    scale: DecodeScale::Full,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: measure,
                name: "measure".into(),
                kind: NodeKind::Measure(MeasureNode {
                    measure: Measure {
                        at: MeasureAt::Working,
                        domain: AnalysisDomain::Linear,
                        ..m.clone()
                    },
                    signal: None,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: decode,
                }],
            },
        ],
        outputs: vec![Output {
            name: "measure".into(),
            from: measure,
        }],
    };
    let report = render(RenderRequest {
        graph,
        outputs: vec!["measure".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .map_err(bare_error)?;
    stats_of(&report)
}

fn stats_of(report: &RenderReport) -> Result<ImageStats, PixlError> {
    match report
        .outputs
        .iter()
        .find(|(n, _)| n == "measure")
        .map(|(_, v)| v)
    {
        Some(Value::Measurement(m)) => {
            m.downcast_ref::<ImageStats>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not ImageStats".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("no measure output: {other:?}"),
        }),
    }
}

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn written_dims(report: &ConvertGraphReport) -> (u32, u32) {
    let info = probe(Source::Bytes(written_bytes(report))).unwrap();
    (info.width, info.height)
}

/// The numbers, without the clock.
fn numbers(mut s: ImageStats) -> ImageStats {
    s.analyze_ms = 0;
    s
}

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn look() -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: "look".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![
                GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Primary(Primary {
                        exposure: 0.6,
                        ..Primary::IDENTITY
                    })],
                },
                GradeStage {
                    space: srgb(),
                    ops: vec![GradeOp::Vibrance(Vibrance {
                        amount: 0.4,
                        skin_protection: 0.5,
                        smoothing: None,
                    })],
                },
            ],
        }],
    }
}

fn field_of(r: Result<ConvertGraphReport, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => operation,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

#[test]
fn measure_over_the_written_png_agrees_with_the_working_buffer() {
    // Graded, converted to P3 (so the output carries a profile PIXL built),
    // downscaled in linear light, 16 bits with alpha. The written file read
    // back through `DecodeFile` measures its linear light; the working
    // buffer is the same picture before the 16-bit egress round trip.
    let sink = scratch("measure_output_0.png");
    let m = working(AnalysisDomain::Linear);
    let report = convert(ConvertRequest {
        grade: Some(look()),
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: true,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        resize: Resize::Exact {
            width: 900,
            height: 600,
        },
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        measure: Some(m.clone()),
        ..request(scene_png(), &sink)
    })
    .unwrap();
    let working_stats = stats_of(&report.render).expect("measure asked for");
    let written = measure_source(Source::Path(sink), InputFormat::Png, &m, 3).unwrap();
    assert_eq!(
        (
            written.width,
            written.height,
            written.channels,
            written.depth
        ),
        (900, 600, 4, Depth::F32)
    );
    assert_eq!(working_stats.pixels_measured, written.pixels_measured);
    assert!(
        (working_stats.luma_mean - written.luma_mean).abs() < 1e-3,
        "{} vs {}",
        working_stats.luma_mean,
        written.luma_mean
    );
    for (a, b) in working_stats.channel_mean.iter().zip(&written.channel_mean) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }
}

#[test]
fn an_hdr_output_is_measured_in_linear_light_by_its_own_headroom() {
    let sink = scratch("measure_pq.png");
    let m = working(AnalysisDomain::Linear);
    let report = convert(ConvertRequest {
        input: InputFormat::Heif,
        hdr: Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        }),
        resize: Resize::Scale { factor: 0.5 },
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(&fixture(PQ), &sink)
    })
    .unwrap();
    let (w, h) = written_dims(&report);
    assert_eq!(
        probe(Source::Path(sink.clone())).unwrap().transfer,
        SignalTransfer::Pq
    );
    let stats = measure_source(Source::Path(sink.clone()), InputFormat::Png, &m, 3).unwrap();
    assert!(
        stats.space.contains("1.0 = 203 cd/m²"),
        "space: {}",
        stats.space
    );
    let headroom = probe(Source::Path(sink))
        .unwrap()
        .peak_nits
        .unwrap_or(10_000.0);
    assert!(
        (stats.range_max - headroom / 203.0).abs() < 1e-4,
        "range {} against headroom {headroom}",
        stats.range_max
    );
    assert_eq!((stats.width, stats.height), (w, h));

    // A PQ file with no stated peak is measured over the 10 000 cd/m² PQ
    // range; its linear light is available, unlike the deleted `analyze`'s
    // explicit `hdr` requirement. Measuring at `Working` in `Encoded` is
    // refused by `measure.domain`.
    let pq = fixture(PQ);
    let stats = measure_source(Source::Path(pq.clone()), InputFormat::Heif, &m, 3).unwrap();
    assert!(stats.space.contains("1.0 = 203 cd/m²"), "{}", stats.space);
    assert!(
        (stats.range_max - 10_000.0 / 203.0).abs() < 1e-3,
        "{}",
        stats.range_max
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            measure: Some(measure(MeasureAt::Working, AnalysisDomain::Encoded)),
            ..request(scene_png(), &scratch("measure_enc.png"))
        })),
        "measure.domain"
    );
}

#[test]
fn an_sdr_rendition_is_measured_as_the_sdr_it_writes_and_its_master_at_working() {
    // The output is the SDR rendition: measured in linear light it is an SDR
    // measurement (range 1).
    let hdr = Some(HdrWorking {
        reference_white_nits: 203.0,
        peak_nits: 1000.0,
        limit: HdrLimit::Clip,
    });
    let sdr = Some(SdrRendition {
        to: ColourSpaceRef::Srgb,
        operator: ToneMapOperator::Bt2390,
        mode: ToneMapMode::PerChannel,
        source_peak_nits: 1000.0,
        target_peak_nits: 203.0,
        gamut: GamutMap::Clip,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: true,
        grade: None,
    });
    let sink = scratch("measure_sdr.png");
    convert(ConvertRequest {
        input: InputFormat::Heif,
        hdr,
        sdr: sdr.clone(),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(&fixture(PQ), &sink)
    })
    .unwrap();
    let m = working(AnalysisDomain::Linear);
    let stats = measure_source(Source::Path(sink), InputFormat::Png, &m, 3).unwrap();
    assert_eq!(stats.range_max, 1.0, "an SDR output");
    assert_eq!(stats.space, "linear PixlRGB");
    // At Working the buffer is the master, in the master's own white (the
    // decoded PQ image's headroom).
    let report = convert(ConvertRequest {
        input: InputFormat::Heif,
        hdr,
        sdr,
        sink: Sink::Bytes,
        measure: Some(m),
        ..request(&fixture(PQ), "")
    })
    .unwrap();
    let stats = stats_of(&report.render).unwrap();
    assert!(stats.space.contains("1.0 = 203 cd/m²"), "{}", stats.space);
    assert!(stats.range_max > 1.0, "{}", stats.range_max);
}

#[test]
fn the_working_buffer_agrees_with_the_output_up_to_the_rounding() {
    // SDR: linear PixlRGB before the egress, and the 16-bit output read
    // back into linear light.
    let run = |at| -> ImageStats {
        let mut m = working(AnalysisDomain::Linear);
        m.at = at;
        let sink = scratch("measure_working.png");
        let req = ConvertRequest {
            grade: Some(look()),
            resize: Resize::Exact {
                width: 600,
                height: 400,
            },
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: None,
            },
            measure: (at == MeasureAt::Working).then_some(m.clone()),
            ..request(scene_png(), &sink)
        };
        let report = convert(req).unwrap();
        match at {
            MeasureAt::Working => stats_of(&report.render).unwrap(),
            MeasureAt::Output => {
                measure_source(Source::Path(sink), InputFormat::Png, &m, 3).unwrap()
            }
        }
    };
    let (working_stats, output_stats) = (run(MeasureAt::Working), run(MeasureAt::Output));
    assert_eq!(working_stats.space, "linear PixlRGB");
    assert_eq!((working_stats.width, working_stats.height), (600, 400));
    assert_eq!(working_stats.pixels_measured, output_stats.pixels_measured);
    assert!(
        (working_stats.luma_mean - output_stats.luma_mean).abs() < 1e-3,
        "{} vs {}",
        working_stats.luma_mean,
        output_stats.luma_mean
    );
    for (a, b) in working_stats
        .channel_mean
        .iter()
        .zip(&output_stats.channel_mean)
    {
        assert!((a - b).abs() < 2e-3, "{a} vs {b}");
    }

    // HDR: an SDR picture expanded into PQ. The working buffer speaks in
    // the expansion's white; the written PQ file in its own stated MaxCLL.
    let expand = |at| -> ImageStats {
        let mut m = working(AnalysisDomain::Linear);
        m.at = at;
        let sink = scratch("measure_expand.png");
        let req = ConvertRequest {
            colour: ColourPolicy::Expand {
                to: ColourSpaceRef::Rec2100Pq,
                operator: ExpandOperator::Linear {
                    sdr_white_nits: 203.0,
                },
                peak_nits: 1000.0,
                limit: HdrLimit::Clip,
            },
            grade: Some(look()),
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: None,
            },
            measure: (at == MeasureAt::Working).then_some(m.clone()),
            ..request(scene_png(), &sink)
        };
        let report = convert(req).unwrap();
        match at {
            MeasureAt::Working => stats_of(&report.render).unwrap(),
            MeasureAt::Output => {
                measure_source(Source::Path(sink), InputFormat::Png, &m, 3).unwrap()
            }
        }
    };
    let (working, output) = (expand(MeasureAt::Working), expand(MeasureAt::Output));
    assert!(
        working.space.contains("1.0 = 203 cd/m²"),
        "{}",
        working.space
    );
    assert!(output.space.contains("1.0 = 203 cd/m²"), "{}", output.space);
    assert!((working.range_max - 1000.0 / 203.0).abs() < 1e-5);
    assert!(
        (working.luma_mean - output.luma_mean).abs() < 2e-3,
        "{} vs {}",
        working.luma_mean,
        output.luma_mean
    );
}

#[test]
fn working_is_the_buffer_before_the_egress_and_is_resized_in_linear_light() {
    // The graph resamples in linear light before the egress, so the working
    // buffer is the resized frame (the old `linear_resample: false` path is
    // gone with the request field).
    let sink = scratch("measure_working_before.png");
    let report = convert(ConvertRequest {
        grade: Some(look()),
        resize: Resize::Exact {
            width: 600,
            height: 400,
        },
        measure: Some(working(AnalysisDomain::Linear)),
        ..request(scene_png(), &sink)
    })
    .unwrap();
    let stats = stats_of(&report.render).unwrap();
    assert_eq!((stats.width, stats.height), (600, 400));
    assert_eq!(written_dims(&report), (600, 400));
}

/// Half pure red, half sRGB code 128: the output's values are the codes, and
/// their luma BT.709's weights on them; the working buffer's is light.
#[test]
fn the_output_is_measured_in_its_codes_and_the_working_buffer_in_light() {
    let half = |left: [u8; 3]| {
        let data = (0..16 * 16).flat_map(|i| if i % 16 < 8 { left } else { [128; 3] });
        let img = Image {
            width: 16,
            height: 16,
            channels: 3,
            depth: Depth::Eight,
            data: data.collect(),
            meta: Meta::default(),
        };
        Source::Bytes(encode_png_tagged(&img))
    };
    let stats = |source: Source, at, domain| {
        let report = convert(ConvertRequest {
            source,
            sink: Sink::Bytes,
            measure: Some(measure(at, domain)),
            ..request("", "")
        });
        stats_of(&report.unwrap().render).unwrap()
    };
    let grey = 128.0 / 255.0;
    let close = |got: f32, want: f32, what: &str| {
        assert!((got - want).abs() < 1e-4, "{what}: {got}, not {want}");
    };

    let red = stats(
        half([255, 0, 0]),
        MeasureAt::Output,
        AnalysisDomain::Encoded,
    );
    assert_eq!((red.pixels_measured, red.range_max), (256, 1.0));
    close(red.luma_mean, (0.2126 + grey) / 2.0, "luma");
    for (c, first) in [1.0, 0.0, 0.0].into_iter().enumerate() {
        close(red.channel_mean[c], (first + grey) / 2.0, "a channel");
        let mut counts = vec![0u64; 256];
        counts[(first * 255.0) as usize] += 128;
        counts[128] += 128;
        assert_eq!(red.histograms[c].counts, counts, "channel {c}");
    }

    let flat = |at, domain| stats(half([128; 3]), at, domain).luma_mean;
    close(
        flat(MeasureAt::Output, AnalysisDomain::Encoded),
        grey,
        "mid-grey's code",
    );
    let light = ((grey + 0.055) / 1.055).powf(2.4);
    close(
        flat(MeasureAt::Working, AnalysisDomain::Linear),
        light,
        "mid-grey's light",
    );
}

#[test]
fn the_measurement_is_the_same_at_one_and_seven_threads() {
    for at in [MeasureAt::Output, MeasureAt::Working] {
        let domain = match at {
            MeasureAt::Output => AnalysisDomain::Encoded,
            MeasureAt::Working => AnalysisDomain::Linear,
        };
        let run = |threads: u32| {
            let report = convert(ConvertRequest {
                grade: Some(look()),
                resize: Resize::Exact {
                    width: 700,
                    height: 466,
                },
                threads,
                limits: None,
                measure: Some(measure(at, domain)),
                sink: Sink::Bytes,
                ..request(scene_png(), "")
            })
            .unwrap();
            let stats = stats_of(&report.render).unwrap();
            (written_bytes(&report), numbers(stats))
        };
        assert_eq!(run(1), run(7), "{at:?}");
    }
}

#[test]
fn every_measure_knob_is_refused_by_name() {
    let base = || request(scene_png(), &scratch("measure_refused.png"));
    let knobs = |f: fn(&mut Measure)| {
        let mut m = measure(MeasureAt::Output, AnalysisDomain::Encoded);
        f(&mut m);
        field_of(convert(ConvertRequest {
            measure: Some(m),
            ..base()
        }))
    };
    assert_eq!(knobs(|m| m.bins = 1), "measure.bins");
    assert_eq!(
        knobs(|m| m.percentiles = vec![50.0, 101.0]),
        "measure.percentiles[1]"
    );
    assert_eq!(knobs(|m| m.clip_low = -0.1), "measure.clip_low");
    assert_eq!(knobs(|m| m.clip_high = 1.5), "measure.clip_high");
    assert_eq!(knobs(|m| m.clip_low = 0.999), "measure.clip_low");
    assert_eq!(knobs(|m| m.hue_bins = 0), "measure.hue_bins");
    assert_eq!(knobs(|m| m.stride = 0), "measure.stride");
    assert_eq!(
        knobs(|m| m.at = MeasureAt::Working),
        "measure.domain",
        "the working buffer has no encoding"
    );

    // The working buffer exists for every graph image now; measuring a
    // plain conversion at Working in Linear is accepted.
    let report = convert(ConvertRequest {
        measure: Some(measure(MeasureAt::Working, AnalysisDomain::Linear)),
        sink: Sink::Bytes,
        ..base()
    })
    .unwrap();
    assert!(stats_of(&report.render).is_ok());
    // A bitstream copy never decodes pixels: the graph refuses it by
    // `encode` before any measurement.
    assert_eq!(
        field_of(convert(ConvertRequest {
            source: Source::Path(fixture(JPEG)),
            input: InputFormat::Jpeg,
            encode: Encode::JxlJpegRepack {
                effort: 1,
                threads: 1,
            },
            measure: Some(measure(MeasureAt::Working, AnalysisDomain::Linear)),
            ..base()
        })),
        "encode"
    );
    // A coverage plane has no light and no picture behind it.
    let inspect = |at, domain| {
        field_of(convert(ConvertRequest {
            grade: Some(Grade {
                layers: vec![GradeLayer {
                    mask: Some(Mask {
                        components: vec![MaskComponent {
                            shape: MaskShape::Polygon(Polygon {
                                contours: vec![Contour {
                                    points: vec![
                                        Point { x: 0.1, y: 0.1 },
                                        Point { x: 0.9, y: 0.1 },
                                        Point { x: 0.5, y: 0.9 },
                                    ],
                                }],
                                fill_rule: FillRule::NonZero,
                            }),
                            mode: MaskMode::Add,
                            opacity: 1.0,
                            invert: false,
                            feather: Feather {
                                radius: 0.0,
                                edge: FeatherEdge::Zero,
                            },
                            refine: None,
                            smooth: 0.0,
                            contrast: 0.0,
                            shift: 0.0,
                        }],
                        edge: None,
                        invert: false,
                        space: None,
                    }),
                    ..look().layers[0].clone()
                }],
            }),
            inspect: Some(Inspect::LayerMask { layer: 0 }),
            metadata: MetadataPolicy::strip_all(),
            measure: Some(measure(at, domain)),
            ..base()
        }))
    };
    assert_eq!(
        inspect(MeasureAt::Output, AnalysisDomain::Encoded),
        "measure.at"
    );
    assert_eq!(
        inspect(MeasureAt::Working, AnalysisDomain::Linear),
        "measure.at"
    );
}

/// E76's three scopes on grids the 900 × 600 render and the 1200 × 800 crop
/// both fit; the chromaticity only where the domain is light.
fn scopes(domain: AnalysisDomain) -> ScopeSpec {
    ScopeSpec {
        waveform: Some(WaveformSpec {
            columns: 300,
            levels: 128,
            planes: WaveformPlanes::LumaAndChannels,
        }),
        vectorscope: Some(VectorscopeSpec {
            size: 128,
            matrix: YCbCrMatrix::Bt709,
            extent: 0.5,
        }),
        chromaticity: (domain == AnalysisDomain::Linear).then_some(ChromaticitySpec { size: 128 }),
    }
}

#[test]
fn measured_scopes_are_the_written_pngs_scopes_and_thread_free() {
    // The written file's scopes through `DecodeFile` -> `Measure`.
    let sink = scratch("measure_scopes_0.png");
    convert(ConvertRequest {
        grade: Some(look()),
        resize: Resize::Exact {
            width: 900,
            height: 600,
        },
        ..request(scene_png(), &sink)
    })
    .unwrap();
    let m = Measure {
        scopes: Some(scopes(AnalysisDomain::Linear)),
        ..working(AnalysisDomain::Linear)
    };
    let stats = measure_source(Source::Path(sink), InputFormat::Png, &m, 3).unwrap();
    let scope_report = stats.scopes.expect("scopes asked for");
    let wf = scope_report.waveform.expect("waveform");
    assert_eq!((wf.columns, wf.levels), (300, 128));
    assert_eq!(scope_report.vectorscope.unwrap().size, 128);
    assert_eq!(scope_report.chromaticity.unwrap().size, 128);

    // At Working, the same at one and seven threads.
    let run = |threads: u32| {
        let report = convert(ConvertRequest {
            grade: Some(look()),
            threads,
            measure: Some(Measure {
                scopes: Some(scopes(AnalysisDomain::Linear)),
                ..working(AnalysisDomain::Linear)
            }),
            sink: Sink::Bytes,
            ..request(scene_png(), "")
        })
        .unwrap();
        stats_of(&report.render).unwrap().scopes.unwrap()
    };
    assert_eq!(run(1), run(7));
}

#[test]
fn measured_scopes_are_refused_under_measure() {
    // Every refusal comes from the plan, before the render: the sink is
    // never written.
    let sink = scratch("measure_scopes_refused.png");
    let field = |spec: ScopeSpec, resize: Resize| {
        let _ = std::fs::remove_file(&sink);
        let f = field_of(convert(ConvertRequest {
            measure: Some(Measure {
                scopes: Some(spec),
                ..working(AnalysisDomain::Linear)
            }),
            resize,
            ..request(scene_png(), &sink)
        }));
        let f = match f.strip_prefix("nodes[") {
            Some(rest) => match rest.find("].") {
                Some(i) => rest[i + 2..].to_string(),
                None => f,
            },
            None => f,
        };
        assert!(
            !std::path::Path::new(&sink).exists(),
            "a refused measurement left {sink} behind"
        );
        f
    };
    // Chromaticity in Encoded is refused by the request's knob validation.
    let mut linear = scopes(AnalysisDomain::Linear);
    let mut encoded = measure(MeasureAt::Output, AnalysisDomain::Encoded);
    encoded.scopes = Some(linear.clone());
    assert_eq!(
        field_of(convert(ConvertRequest {
            measure: Some(encoded),
            ..request(scene_png(), &sink)
        })),
        "measure.scopes.chromaticity"
    );
    linear.chromaticity = None;
    linear.waveform = Some(WaveformSpec {
        columns: 1201,
        levels: 16,
        planes: WaveformPlanes::Luma,
    });
    assert_eq!(
        field(linear.clone(), Resize::None),
        "measure.scopes.waveform.columns",
        "wider than the 1200-pixel frame"
    );
    // The output's width is the resize's, not the source's: 600 columns
    // fit the 1200-pixel source but not its 300-pixel output.
    linear.waveform = Some(WaveformSpec {
        columns: 600,
        levels: 16,
        planes: WaveformPlanes::Luma,
    });
    assert_eq!(
        field(
            linear,
            Resize::Exact {
                width: 300,
                height: 200
            }
        ),
        "measure.scopes.waveform.columns",
        "wider than the 300-pixel output"
    );
}

/// The waveform's width is the working buffer's: the graph resizes in
/// linear light before the working measurement, so the buffer is 300 px.
#[test]
fn measured_scopes_at_working_fit_the_buffer_measured() {
    let sink = scratch("measure_scopes_working.png");
    let run = |columns: u32| {
        let _ = std::fs::remove_file(&sink);
        convert(ConvertRequest {
            grade: Some(look()),
            resize: Resize::Exact {
                width: 300,
                height: 200,
            },
            measure: Some(Measure {
                scopes: Some(ScopeSpec {
                    waveform: Some(WaveformSpec {
                        columns,
                        levels: 16,
                        planes: WaveformPlanes::Luma,
                    }),
                    vectorscope: None,
                    chromaticity: None,
                }),
                ..working(AnalysisDomain::Linear)
            }),
            ..request(scene_png(), &sink)
        })
    };
    let report = run(300).unwrap();
    let wf = stats_of(&report.render)
        .unwrap()
        .scopes
        .unwrap()
        .waveform
        .unwrap();
    assert_eq!(wf.columns, 300, "the 300-pixel working buffer holds 300");
    let err = field_of(run(301));
    let err = match err.strip_prefix("nodes[") {
        Some(rest) => match rest.find("].") {
            Some(i) => rest[i + 2..].to_string(),
            None => err,
        },
        None => err,
    };
    assert_eq!(err, "measure.scopes.waveform.columns");
    assert!(!std::path::Path::new(&sink).exists());
}

// ── Weights and the region report ───────────────────────────────────────────

/// A `size` square of the opaque grey `value`.
fn grey_square(uid: u128, size: u32, value: f32) -> Node {
    Node {
        uid: Uid(uid),
        name: String::new(),
        kind: NodeKind::Solid(Solid {
            rect: Rect::new(0, 0, size, size),
            rgb: [value; 3],
            alpha: 1.0,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        })
        .into(),
        curves: Vec::new(),
        inputs: Vec::new(),
    }
}

/// A node reading `from` on the named ports.
fn reading(uid: u128, kind: NodeKind, from: &[(&str, u128)]) -> Node {
    Node {
        uid: Uid(uid),
        name: String::new(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: from
            .iter()
            .map(|&(port, from)| Input {
                port: port.into(),
                from: Uid(from),
            })
            .collect(),
    }
}

/// `nodes` rendered for the outputs named by `(name, uid)`.
fn made(
    nodes: Vec<Node>,
    outputs: &[(&str, u128)],
    roi: Option<Rect>,
    cache: Option<Arc<RenderCache>>,
) -> Result<RenderReport, PixlError> {
    render(RenderRequest {
        graph: Graph {
            nodes,
            outputs: outputs
                .iter()
                .map(|&(name, from)| Output {
                    name: name.into(),
                    from: Uid(from),
                })
                .collect(),
        },
        outputs: outputs.iter().map(|&(name, _)| name.into()).collect(),
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache,
        resources: Resources::empty(),
    })
}

/// A plane of 0.25 over a 100 × 100 picture: the weights sum to 2500 pixels,
/// and the mean of a flat picture is its value whatever the weights are.
#[test]
fn a_weights_plane_counts_pixels_by_weight_and_must_fit_the_image() {
    let graph = |plane_size: u32| {
        vec![
            grey_square(1, 100, 0.5),
            grey_square(2, plane_size, 0.25),
            reading(3, NodeKind::LumaToPlane(LumaToPlane {}), &[("image", 2)]),
            reading(
                4,
                NodeKind::Measure(MeasureNode {
                    measure: Measure {
                        noise: false,
                        ..working(AnalysisDomain::Linear)
                    },
                    signal: None,
                }),
                &[("image", 1), ("weights", 3)],
            ),
        ]
    };
    let report = made(graph(100), &[("measure", 4)], None, None).unwrap();
    let stats = stats_of(&report).unwrap();
    assert_eq!(stats.pixels_measured, 2500);
    assert!(
        (stats.luma_mean - 0.5).abs() < 1e-5,
        "{}",
        stats.luma_mean
    );
    match made(graph(50), &[("measure", 4)], None, None).map_err(bare_error) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "inputs"),
        other => panic!("{other:?}"),
    }
}

/// The alignment search measures what it sees, so a region that stands on it
/// names it; a plane beside it does not.
#[test]
fn a_region_render_names_the_measuring_nodes_it_stands_on() {
    let nodes = || {
        vec![
            grey_square(1, 64, 0.5),
            reading(
                2,
                NodeKind::AlignTranslation(AlignTranslation { max_shift: [2, 2] }),
                &[("reference", 1), ("moving", 1)],
            ),
            reading(3, NodeKind::LumaToPlane(LumaToPlane {}), &[("image", 1)]),
        ]
    };
    let roi = Some(Rect::new(8, 8, 16, 16));
    let cases: [(&str, &[(&str, u128)], Option<Rect>, Option<Vec<Uid>>); 4] = [
        ("no roi", &[("a", 2), ("p", 3)], None, None),
        ("on it", &[("a", 2), ("p", 3)], roi, Some(vec![Uid(2)])),
        ("beside it", &[("p", 3)], roi, Some(Vec::new())),
        ("only it", &[("a", 2)], roi, Some(vec![Uid(2)])),
    ];
    let cache = Arc::new(RenderCache::new(1 << 24));
    for (name, outputs, roi, want) in cases {
        // Twice: a value from the cache is named as one made.
        for _ in 0..2 {
            let report = made(nodes(), outputs, roi, Some(cache.clone())).unwrap();
            assert_eq!(report.region.map(|r| r.inexact), want, "{name}");
        }
    }
}

/// A flat picture has no edge, no motion and no frequency, through the node as
/// through the measures; a band out of order is refused by its field.
#[test]
fn the_culling_measures_answer_through_the_analysis_node() {
    let of = |analysis: ImageAnalysisKind| {
        let nodes = vec![
            grey_square(1, 64, 0.5),
            reading(
                2,
                NodeKind::ImageAnalysis(ImageAnalysis { analysis }),
                &[("image", 1)],
            ),
        ];
        made(nodes, &[("a", 2)], None, None).map(|r| match &r.outputs[0].1 {
            Value::Measurement(m) => m.clone(),
            other => panic!("{other:?}"),
        })
    };
    let focus = of(ImageAnalysisKind::Focus { band: [1.0, 4.0] }).unwrap();
    let focus = focus.downcast_ref::<FocusReport>().expect("focus");
    assert_eq!((focus.laplacian_variance, focus.band_energy), (0.0, 0.0));
    let motion = of(ImageAnalysisKind::MotionBlur { max_length: 16 }).unwrap();
    let motion = motion.downcast_ref::<MotionBlurReport>().expect("motion");
    assert_eq!(motion.estimate, None);
    let hash = of(ImageAnalysisKind::LookAlike).unwrap();
    let hash = hash.downcast_ref::<LookAlikeReport>().expect("hash");
    assert_eq!(hash.hash, [0, 0]);
    let refused = of(ImageAnalysisKind::Focus { band: [4.0, 1.0] }).map_err(bare_error);
    match refused {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "band"),
        other => panic!("{:?}", other.map(|_| "made")),
    }
}
